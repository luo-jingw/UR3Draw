"""Compare the 6-axis brush schemes on the same glyphs under ideal tracking (`BrushStepper`, the leaned brush).

Sets: hanzi `--hanzi` from `--hanzi-font` (default Ma Shan Zheng, the template's strokes registered onto its outline
by `GlyphSourceSet`), LXGW WenKai `--other` and `--pseudo` invented glyphs through the skeleton (`SkeletonGlyph`); an
empty `--other` or `--pseudo 0` drops the set.

Scheme A: the planner's rows (`PlannedGlyphBuilder`) with the orientation of each `--rule NAME=SPEC`
(`OrientationRules`), replayed (`PlanReplayController`); `A:vertical` (no lean, the planner's twist) is always
included. SPEC is comma-separated key:value pairs of `OrientationSettings`: lean (deg), mode (heading | fixed), rel
(deg), azimuth (deg), comp (0 | 1), centre (0 | 1), twist (plan | heading), window (rows); e.g.
`along10=lean:10,mode:heading,rel:0`.

Scheme B: per `--program NAME=PATTERN` the stroke program of each hanzi at PATTERN with `{font}` and `{char}` replaced
(`GlyphProgram`, e.g. an agent round's result), compiled (`ProgramCompiler`), its tips (`PlanInkReplay.tips_world`)
mapped to 6-axis canvas rows with the compiled twist, lean and azimuth (`PlannedGlyphBuilder.from_compiled`, as
`PlannedGlyphBuilder.build` maps the planner's tips) and replayed; glyphs without a program file are left out of that
variant.

Scheme C: per `--policy NAME=PATH` a plan-residual policy (`load_plan_controller`: the per-step or the velocity-field
residual) over the vertical planner's rows, closed loop.

Writes `--out/schemes.json` (per glyph and variant: IoU, precision, recall, inked pixels, mean lean of the pressed
commanded poses, rows over the lead limit for scheme A; per set and variant the means) and one sheet per set
(`schemes_<set>.png`, cells of `--tile` px, rows: variants, a blank cell where a variant has no program; target grey,
ink inside black, outside red).

Usage: .venv/bin/python scripts/brush_learning_schemes.py --out runs/brush_learning/six_axis/schemes_a \
    --hanzi 中国人 --other "" --pseudo 0 --rule along10=lean:10 \
    --program B:r3=runs/brush_learning/six_axis/agent/rounds/programs/{font}_{char}_r3.json \
    --policy C:step=runs/brush_learning/six_axis/policy/step/best_policy.pt
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.orientation_rules import OrientationRules, OrientationSettings
from ur3_draw.brush_learning.plan_rollout import PlanController, PlanReplayController, PlanRollout, load_plan_controller
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.pose6 import DEPTH, LEAN_X, LEAN_Y
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramCompiler
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
LABEL_PX = 150


def tile(mask: np.ndarray, target: np.ndarray, size: int) -> Image.Image:
    img = np.full((*target.shape, 3), 255, np.uint8)
    img[target] = (205, 205, 205)
    img[mask & target] = (20, 20, 20)
    img[mask & ~target] = (225, 50, 50)
    return Image.fromarray(img).resize((size, size))


def glyph_sets(args: argparse.Namespace, builder: PlannedGlyphBuilder, px: float) -> dict[str, list[PlannedGlyph]]:
    catalog = FontCatalog(args.glyph_data)
    sources = GlyphSourceSet(args.glyph_data, [args.hanzi_font], None)
    reader = catalog.reader("lxgw_wenkai")
    skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, px)
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, px, EM_MM, ORIGIN_MM)
    side = int(round(CANVAS_MM * px))
    em_px, o = int(round(EM_MM * px)), int(round(ORIGIN_MM * px))

    def from_mask(name: str, mask: np.ndarray) -> PlannedGlyph:
        return builder.build(skeleton.glyph(name, mask), name=name, target=mask)

    other = []
    for c in args.other:
        mask = np.zeros((side, side), dtype=bool)
        mask[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(reader.outline(c).rings)
        other.append(from_mask(f"lxgw_wenkai:{c}", mask))
    rng = np.random.default_rng(11)
    sets = {"hanzi": [builder.build(sources.glyph(args.hanzi_font, c)) for c in args.hanzi], "other": other,
            "pseudo": [from_mask(f"pseudo:{i}", pseudo.mask(rng)) for i in range(args.pseudo)]}
    return {k: v for k, v in sets.items() if v}


class ProgramRows:
    """Scheme B: a glyph's stroke program as the 6-axis canvas rows of `PlannedGlyphBuilder`."""

    def __init__(self, brush: BrushConfig, builder: PlannedGlyphBuilder) -> None:
        self.builder = builder
        cell = builder.cell
        self.compiler = ProgramCompiler(cell.canvas, brush, build_footprint_model(brush, INK_SUBSTEP_DT))
        self.replay = PlanInkReplay(cell.canvas, cell.frame)

    def planned(self, path: Path, glyph: PlannedGlyph) -> PlannedGlyph:
        plan = self.compiler.compile(GlyphProgram.load(path))
        cell = self.builder.cell
        world = self.replay.tips_world(plan)
        painter = cell.frame.to_painter(world)
        return self.builder.from_compiled(glyph.name, painter[:, :2], cell.paper_top - world[:, 2], plan.yaw,
                                          plan.lean, plan.azimuth, plan.stroke_index, glyph.target)


def rule_settings(spec: str) -> OrientationSettings:
    """`OrientationSettings` of a SPEC (module docstring)."""
    keys = {"lean": ("lean_deg", float), "mode": ("azimuth_mode", str), "rel": ("relative_deg", float),
            "azimuth": ("azimuth_deg", float), "comp": ("compensate", lambda v: bool(int(v))),
            "centre": ("centre", lambda v: bool(int(v))), "twist": ("twist_mode", str),
            "window": ("heading_window", int)}
    values: dict[str, object] = {}
    for item in filter(None, spec.split(",")):
        key, value = item.split(":", 1)
        if key not in keys:
            raise ValueError(f"rule key {key}, expected one of {sorted(keys)}")
        field, cast = keys[key]
        values[field] = cast(value)
    return OrientationSettings(**values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi", default="中国人文字书法学写画山水")
    parser.add_argument("--hanzi-font", default="ma_shan_zheng",
                        help="glyph source id (Kai: ma_shan_zheng, makemeahanzi)")
    parser.add_argument("--other", default="ABRSag&3ΩЖあク")
    parser.add_argument("--pseudo", type=int, default=8)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    parser.add_argument("--rule", action="append", default=[], help="NAME=SPEC, scheme A orientation")
    parser.add_argument("--program", action="append", default=[], help="NAME=PATTERN, scheme B programs")
    parser.add_argument("--policy", action="append", default=[], help="NAME=PATH, scheme C policy")
    parser.add_argument("--tile", type=int, default=200, help="sheet cell size, px")
    args = parser.parse_args()
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    sets = glyph_sets(args, builder, stepper.px_per_mm)
    replay = PlanReplayController(stepper.max_depth_mm)
    rules = {"A:vertical": OrientationRules(brush, OrientationSettings())}
    for spec in args.rule:
        name, body = spec.split("=", 1)
        rules[f"A:{name}"] = OrientationRules(brush, rule_settings(body))
    programs = {name: pattern for name, pattern in (spec.split("=", 1) for spec in args.program)}
    program_rows = ProgramRows(brush, builder)
    device = torch.device("cuda") if args.policy else torch.device("cpu")
    policies = {name: load_plan_controller(Path(path), device, stepper.px_per_mm, ORIGIN_MM, EM_MM)
                for name, path in (spec.split("=", 1) for spec in args.policy)}
    variants = list(rules) + list(programs) + list(policies)

    def variant_run(variant: str, g: PlannedGlyph) -> tuple[PlannedGlyph, PlanController, int] | None:
        """The plan, controller and scheme-A lead rows of a variant on glyph g; None without a program file."""
        if variant in rules:
            return rules[variant].apply(g), replay, rules[variant].lead_rows(g)
        if variant in programs:
            font, char = g.name.split(":", 1)
            path = Path(programs[variant].format(font=font, char=char))
            return (program_rows.planned(path, g), replay, 0) if path.exists() else None
        return g, policies[variant], 0

    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for set_name, glyphs in sets.items():
        sheet: dict[str, list[Image.Image]] = {}
        for g in glyphs:
            for variant in variants:
                run = variant_run(variant, g)
                if run is None:
                    sheet.setdefault(variant, []).append(Image.new("RGB", (args.tile, args.tile), "white"))
                    continue
                planned, controller, lead_rows = run
                rec = PlanRollout(stepper).run(planned, controller)
                pressed = rec.commanded[:, DEPTH] > 0.0
                lean = np.hypot(rec.commanded[pressed, LEAN_X], rec.commanded[pressed, LEAN_Y])
                row = {"set": set_name, "variant": variant, "glyph": g.name, "iou": rec.score.iou,
                       "precision": rec.score.precision, "recall": rec.score.recall,
                       "ink_px": int(rec.mask.sum()), "target_px": int(g.target.sum()),
                       "lean_deg_mean": float(math.degrees(lean.mean())) if len(lean) else 0.0,
                       "lead_rows": lead_rows, "pressed_rows": int(pressed.sum()), "rows": int(len(planned.rows))}
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                sheet.setdefault(variant, []).append(tile(rec.mask, g.target, args.tile))
        names = list(sheet)
        width = max(len(v) for v in sheet.values())
        image = Image.new("RGB", (LABEL_PX + args.tile * width, args.tile * len(names)), "white")
        draw = ImageDraw.Draw(image)
        for r, name in enumerate(names):
            draw.text((4, r * args.tile + args.tile // 2), name, fill=(0, 0, 0))
            for c, im in enumerate(sheet[name]):
                image.paste(im, (LABEL_PX + c * args.tile, r * args.tile))
        image.save(args.out / f"schemes_{set_name}.png")
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for set_name in sets:
        for variant in variants:
            sel = [r for r in rows if r["set"] == set_name and r["variant"] == variant]
            if not sel:
                continue
            summary.setdefault(set_name, {})[variant] = {
                k: float(np.mean([r[k] for r in sel])) for k in ("iou", "precision", "recall", "lean_deg_mean")}
            summary[set_name][variant]["ink_ratio"] = float(sum(r["ink_px"] for r in sel)
                                                            / max(1, sum(r["target_px"] for r in sel)))
            summary[set_name][variant]["lead_rows"] = float(sum(r["lead_rows"] for r in sel))
            print(set_name, variant, {k: round(v, 4) for k, v in summary[set_name][variant].items()})
    (args.out / "schemes.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                       "rules": {k: vars(v.settings) for k, v in rules.items()},
                                                       "programs": programs,
                                                       "policies": dict(spec.split("=", 1) for spec in args.policy),
                                                       "summary": summary, "rows": rows}, indent=1,
                                                      ensure_ascii=False))


if __name__ == "__main__":
    main()
