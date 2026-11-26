"""Per-stroke IoU of the brush schemes on the evaluation glyphs (`stroke_score.py`), beside the whole-glyph IoU.

Variants: `A` the planner's rows; `B:<name>=PATTERN` stroke programs (`{font}`, `{char}`; hanzi only), their running
program strokes mapped to glyph strokes; `C:<name>=PATH` plan-residual policies (their commanded poses replayed);
`ES:<name>=DIR` saved rows (`DIR/<glyph>.npy`). Rows of the planner and of A, C and ES share the planner's stroke index
per row. Writes `--out/stroke_iou.json` (per glyph and variant: whole-glyph IoU; per stroke target area, intersection
and union; the mean IoU of the strokes of at least `MIN_STROKE_PX` pixels, its minimum, and the pooled IoU of all
strokes) and prints per set and variant the means over glyphs.

Usage: .venv/bin/python scripts/brush_learning_stroke_iou.py --out runs/brush_learning/six_axis/stroke_iou \\
    --variant "ES:planner7=runs/brush_learning/six_axis/rl/ceiling/planner7/rows"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_glyphs
from ur3_draw.brush_learning.ink_score import ink_score
from ur3_draw.brush_learning.plan_rollout import PlanRollout, load_plan_controller
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.stroke_score import MIN_STROKE_PX, StrokeInk, stroke_targets
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramCompiler
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi", default="中国人文字书法学写画山水")
    p.add_argument("--other", default="ABRSag&3ΩЖあク")
    p.add_argument("--pseudo", type=int, default=8)
    p.add_argument("--variant", action="append", default=[], help="B:name=PATTERN | C:name=PATH | ES:name=DIR")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    px = builder.tasks.px_per_mm
    sets = evaluation_glyphs(px, args.glyph_data, "ma_shan_zheng", args.hanzi, args.other, args.pseudo)
    ink = StrokeInk(brush, CANVAS_MM)
    stepper = BrushStepper(brush, CANVAS_MM)
    compiler = ProgramCompiler(builder.cell.canvas, brush, build_footprint_model(brush, INK_SUBSTEP_DT))
    tips = PlanInkReplay(builder.cell.canvas, builder.cell.frame)
    device = torch.device("cuda")
    variants = [("A", "", "")] + [tuple([v.split(":", 1)[0], *v.split(":", 1)[1].split("=", 1)]) for v in args.variant]
    controllers = {name: load_plan_controller(Path(path), device, px, ORIGIN_MM, EM_MM)
                   for kind, name, path in variants if kind == "C"}
    result: dict[str, dict[str, object]] = {}
    for set_name, items in sets.items():
        for glyph, mask in items:
            planned: PlannedGlyph = builder.build(glyph) if mask is None else builder.build(glyph, name=glyph.char,
                                                                                            target=mask)
            targets = stroke_targets(glyph, builder.tasks)
            for kind, name, path in variants:
                label = kind if kind == "A" else f"{kind}:{name}"
                rows, strokes_of_row = planned.rows, planned.stroke_index
                if kind == "B":
                    font, char = planned.name.split(":", 1)
                    prog = Path(path.format(font=font, char=char))
                    if not prog.exists():
                        continue
                    plan = compiler.compile(GlyphProgram.load(prog))
                    world = tips.tips_world(plan)
                    painter = builder.cell.frame.to_painter(world)
                    rows = builder.from_compiled(planned.name, painter[:, :2], builder.cell.paper_top - world[:, 2],
                                                 plan.yaw, plan.lean, plan.azimuth, plan.stroke_index,
                                                 planned.target).rows
                    running = np.asarray(plan.stroke_index)
                    strokes_of_row = np.where(running >= 0, np.array([plan.strokes[max(i, 0)].stroke
                                                                      for i in running]), -1)
                elif kind == "C":
                    rows = PlanRollout(stepper).run(planned, controllers[name]).commanded
                elif kind == "ES":
                    f = Path(path) / f"{planned.name.replace(':', '_')}.npy"
                    if not f.exists():
                        continue
                    rows = np.load(f)
                counts = ink.stroke_counts(rows, strokes_of_row, targets)
                whole = ink_score(ink.stepper.mask() > 0, planned.target).iou
                big = counts[:, 0] >= MIN_STROKE_PX
                ious = counts[big, 1] / np.maximum(counts[big, 2], 1)
                entry = {"set": set_name, "glyph": planned.name, "variant": label, "glyph_iou": whole,
                         "stroke_counts": counts.tolist(), "strokes_scored": int(big.sum()),
                         "stroke_iou_mean": float(ious.mean()), "stroke_iou_min": float(ious.min()),
                         "stroke_iou_pooled": float(counts[:, 1].sum() / max(counts[:, 2].sum(), 1))}
                result[f"{planned.name}|{label}"] = entry
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()
                       if k != "stroke_counts"},
                      flush=True)
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for e in result.values():
        keys = ("glyph_iou", "stroke_iou_mean", "stroke_iou_min", "stroke_iou_pooled")
        acc = summary.setdefault(str(e["set"]), {}).setdefault(str(e["variant"]), {"n": 0, **{k: 0.0 for k in keys}})
        acc["n"] += 1
        for k in keys:
            acc[k] += float(e[k])  # type: ignore[arg-type]
    for s, per in summary.items():
        for v, acc in per.items():
            n = acc["n"]
            for k in ("glyph_iou", "stroke_iou_mean", "stroke_iou_min", "stroke_iou_pooled"):
                acc[k] /= n
            print(s, v, {k: round(x, 4) for k, x in acc.items()}, flush=True)
    (args.out / "stroke_iou.json").write_text(json.dumps({"summary": summary, "glyphs": result}, indent=1,
                                                         ensure_ascii=False))


if __name__ == "__main__":
    main()
