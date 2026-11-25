"""Evaluate the planner and plan-residual policies on the three glyph sets, under ideal tracking and on the arm.

Sets as `brush_learning_plan_check.py`: hanzi `--hanzi` from `--hanzi-font` (Make Me a Hanzi, or a registered font
of `GlyphSourceSet` such as Ma Shan Zheng, the template's strokes registered onto its outline); LXGW WenKai `--other`
and `--pseudo` invented glyphs through the skeleton; an empty `--other` or `--pseudo 0` drops the set.

Variants: `planner` (the plan replayed, `PlanReplayController`), one plan actor per `--actor NAME=PATH` (closed
loop) and, with `--optimise`, the plans optimised per glyph through the world model (`PlanOptimiser`,
`--world-model`) from the planner's plan (`opt_planner`) and from each actor's corrected plan (`opt_<actor>`),
replayed. Ideal tracking: `BrushStepper`; with `--arm`, also the UR3 (`ArmBrushStepper`, actions anchored at the
simulated tip, so a replayed plan runs open loop) on the first `--arm-per-set` glyphs of each set.

Writes `--out/plan_eval.json` (per glyph and variant: IoU, precision, recall, optimisation time; arm IoU and
tracking errors), one sheet per set and mode (`plan_<set>_<mode>.png`, cells of `--tile` px, rows: variants; target
grey, ink inside black, outside red) and the plans of every variant but the planner (`plans/<variant>/<glyph>.npy`,
canvas mm).

Usage: .venv/bin/python scripts/brush_learning_plan_eval.py --out runs/brush_learning/plan/eval_p1 \
    --actor p1=runs/brush_learning/plan/policy_p1/best_actor.pt [--arm]
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.source_set import GlyphSourceSet
from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.plan_optimiser import OptimiserSettings, PlanOptimiser
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanReplayController, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph
from ur3_draw.brush_learning.stroke_policy import load_actor
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
TILE = 150  # default sheet cell (px); `--tile` sets it
CAMERA = (64, 64)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi", default="中国人文字书法学写画山水")
    parser.add_argument("--hanzi-font", default="makemeahanzi",
                        help="glyph source id (Kai: makemeahanzi, ma_shan_zheng)")
    parser.add_argument("--other", default="ABRSag&3ΩЖあク")
    parser.add_argument("--pseudo", type=int, default=8)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--actor", action="append", default=[])
    parser.add_argument("--optimise", action="store_true")
    parser.add_argument("--world-model", type=Path, default=REPO / "runs/brush_learning/wm/parametric_v1/model.pt")
    parser.add_argument("--opt-iterations", type=int, default=40)
    parser.add_argument("--tile", type=int, default=TILE, help="sheet cell size, px")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--arm-per-set", type=int, default=5)
    args = parser.parse_args()
    device = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    ideal = BrushStepper(brush, CANVAS_MM)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    sets = glyph_sets(args, builder, ideal.px_per_mm)
    replay = PlanReplayController(ideal.max_depth_mm)
    actors = {}
    for spec in args.actor:
        name, path = spec.split("=", 1)
        actors[name] = PlanActorController(load_actor(Path(path), device), device)
    optimiser = None
    if args.optimise:
        saved = torch.load(args.world_model, map_location=device)
        model = BrushWorldModel(saved["max_depth_mm"], saved["decoder"]).to(device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        optimiser = PlanOptimiser(model, ideal, OptimiserSettings(iterations=args.opt_iterations), device)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    plans: dict[str, dict[str, PlannedGlyph]] = {}  # replayed variants: variant -> glyph -> plan

    def record(set_name: str, mode: str, variant: str, g: PlannedGlyph, rec_score: object, extra: dict) -> None:
        row = {"set": set_name, "mode": mode, "controller": variant, "glyph": g.name, "iou": rec_score.iou,
               "precision": rec_score.precision, "recall": rec_score.recall, "rows": int(len(g.rows)), **extra}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    sheets: dict[tuple[str, str], dict[str, list[Image.Image]]] = {}
    for set_name, glyphs in sets.items():
        sheet = sheets.setdefault((set_name, "ideal"), {})
        for g in glyphs:
            rec = PlanRollout(ideal).run(g, replay)
            record(set_name, "ideal", "planner", g, rec.score, {})
            sheet.setdefault("planner", []).append(tile(rec.mask, g.target, args.tile))
            plans.setdefault("planner", {})[g.name] = g
            starts = {"planner": g}
            for name, controller in actors.items():
                rec = PlanRollout(ideal).run(g, controller)
                record(set_name, "ideal", name, g, rec.score, {})
                sheet.setdefault(name, []).append(tile(rec.mask, g.target, args.tile))
                corrected = replace(g, rows=rec.commanded)
                starts[name] = corrected
                plans.setdefault(name, {})[g.name] = corrected
            if optimiser is not None:
                for start_name, start_plan in starts.items():
                    result = optimiser.optimise(start_plan)
                    variant = f"opt_{start_name}"
                    rec = PlanRollout(ideal).run(result.planned, replay)
                    record(set_name, "ideal", variant, g, rec.score,
                           {"opt_seconds": result.seconds, "opt_iterations": result.iterations,
                            "opt_accepted": result.accepted, "start_iou": result.initial.iou})
                    sheet.setdefault(variant, []).append(tile(rec.mask, g.target, args.tile))
                    plans.setdefault(variant, {})[g.name] = result.planned
    for variant, per in plans.items():
        if variant == "planner":
            continue
        folder = args.out / "plans" / variant
        folder.mkdir(parents=True, exist_ok=True)
        for glyph_name, plan in per.items():
            np.save(folder / f"{glyph_name.replace(':', '_')}.npy", plan.rows)
    if args.arm:
        cell = Workcell(REPO, brush)
        rig = DrawingRig.build(cell, 1, cell.backend_config(CAMERA, CAMERA, 0), "brush")
        arm = ArmBrushStepper(rig, cell, CANVAS_MM, "actual")
        for set_name, glyphs in sets.items():
            sheet = sheets.setdefault((set_name, "arm"), {})
            for g in glyphs[:args.arm_per_set]:
                for variant in plans:
                    if variant in actors:
                        controller, planned = actors[variant], g
                    else:
                        controller, planned = replay, plans[variant][g.name]
                    arm.errors = []
                    rec = PlanRollout(arm).run(planned, controller)
                    xy = np.array([e[0] for e in arm.errors]) if arm.errors else np.zeros(1)
                    record(set_name, "arm", variant, g, rec.score,
                           {"track_xy_mm_mean": float(xy.mean()), "track_xy_mm_p95": float(np.percentile(xy, 95))})
                    sheet.setdefault(variant, []).append(tile(rec.mask, g.target, args.tile))
    for (set_name, mode), per in sheets.items():
        names = list(per)
        width = max(len(v) for v in per.values())
        image = Image.new("RGB", (120 + args.tile * width, args.tile * len(names)), "white")
        draw = ImageDraw.Draw(image)
        for r, name in enumerate(names):
            draw.text((4, r * args.tile + args.tile // 2), name, fill=(0, 0, 0))
            for c, im in enumerate(per[name]):
                image.paste(im, (120 + c * args.tile, r * args.tile))
        image.save(args.out / f"plan_{set_name}_{mode}.png")
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for r in rows:
        key = f"{r['set']}/{r['mode']}"
        summary.setdefault(key, {}).setdefault(r["controller"], {})
    for key, per in summary.items():
        set_name, mode = key.split("/")
        for name in per:
            sel = [r for r in rows if r["set"] == set_name and r["mode"] == mode and r["controller"] == name]
            per[name] = {k: float(np.mean([r[k] for r in sel])) for k in ("iou", "precision", "recall")}
            if mode == "arm":
                per[name]["track_xy_mm_mean"] = float(np.mean([r.get("track_xy_mm_mean", 0.0) for r in sel]))
            print(key, name, {k: round(v, 4) for k, v in per[name].items()})
    (args.out / "plan_eval.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                         "summary": summary, "rows": rows}, indent=1,
                                                        ensure_ascii=False))


if __name__ == "__main__":
    main()
