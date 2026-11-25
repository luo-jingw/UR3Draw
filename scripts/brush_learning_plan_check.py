"""The glyph planner's plans replayed in the brush stepper, on the three evaluation sets: Make Me a Hanzi characters,
other scripts (LXGW WenKai outlines) and invented glyphs (`PseudoGlyphs`, seed 11), the last two split into strokes by
the skeleton and turned into stroke-segmented glyphs (`SkeletonGlyph`). Em box 70 mm at canvas offset 15 mm.

Per glyph: plan rows, IoU, precision and recall of the replay (`PlanReplayController`) and of a zero-residual plan
actor (`StrokeActor(base="plan")`, which must replay the plan), the planning time. Hanzi are compared with
`--planner-measures` (the replay IoU of `refine_glyphs.py prepare` with the same planner settings). Writes
`--out/plan_check.json` and one sheet per set, `--out/plan_<set>.png` (target grey, ink inside black, outside red).

Usage: .venv/bin/python scripts/brush_learning_plan_check.py --out runs/brush_learning/plan/check \
    --planner-measures runs/brush_learning/eval/planner_hanzi/measures.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanReplayController, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
TILE = 150


def tile(mask: np.ndarray, target: np.ndarray) -> Image.Image:
    img = np.full((*target.shape, 3), 255, np.uint8)
    img[target] = (205, 205, 205)
    img[mask & target] = (20, 20, 20)
    img[mask & ~target] = (225, 50, 50)
    return Image.fromarray(img).resize((TILE, TILE))


def other_mask(rings: tuple[np.ndarray, ...], side: int, px_per_mm: float) -> np.ndarray:
    em_px = int(round(EM_MM * px_per_mm))
    o = int(round(ORIGIN_MM * px_per_mm))
    out = np.zeros((side, side), dtype=bool)
    out[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(rings)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi", default="中国人文字书法学写画山水")
    parser.add_argument("--other", default="ABRSag&3ΩЖあク")
    parser.add_argument("--pseudo", type=int, default=8)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--planner-measures", type=Path, default=None)
    args = parser.parse_args()
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    side = stepper.mask().shape[0]
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, stepper.px_per_mm)
    catalog = FontCatalog(args.glyph_data)
    hanzi = MakeMeAHanziSource(catalog.path(catalog.template()))
    reader = catalog.reader("lxgw_wenkai")
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, stepper.px_per_mm, EM_MM, ORIGIN_MM)
    rng = np.random.default_rng(11)
    reference = {}
    if args.planner_measures is not None:
        reference = {json.loads(line)["char"]: json.loads(line)["iou"] for line in open(args.planner_measures)}
    device = torch.device("cuda")
    zero = PlanActorController(StrokeActor(base="plan", vector_dim=PLAN_VECTOR_DIM).to(device).eval(), device)
    rollout = PlanRollout(stepper)
    masks = {"other": [(f"lxgw_wenkai:{c}", other_mask(reader.outline(c).rings, side, stepper.px_per_mm))
                       for c in args.other],
             "pseudo": [(f"pseudo:{i}", pseudo.mask(rng)) for i in range(args.pseudo)]}
    results: dict[str, list[dict[str, object]]] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for set_name in ("hanzi", "other", "pseudo"):
        rows, tiles = [], []
        items: list[tuple[str, object]] = ([(c, None) for c in args.hanzi] if set_name == "hanzi"
                                           else masks[set_name])
        for name, mask in items:
            start = time.time()
            if mask is None:
                planned = builder.build(hanzi.glyph(name))
            else:
                glyph = skeleton.glyph(name, mask)
                planned = builder.build(glyph, name=name, target=mask)
            plan_s = time.time() - start
            rec = rollout.run(planned, PlanReplayController(stepper.max_depth_mm))
            rec_zero = rollout.run(planned, zero)
            row = {"glyph": planned.name, "rows": int(len(planned.rows)), "plan_s": plan_s,
                   "iou": rec.score.iou, "precision": rec.score.precision, "recall": rec.score.recall,
                   "zero_residual_iou": rec_zero.score.iou, "planner_scene_iou": reference.get(name)}
            rows.append(row)
            tiles.append(tile(rec.mask, planned.target))
            print(set_name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        results[set_name] = rows
        sheet = Image.new("RGB", (TILE * len(tiles), TILE), "white")
        for i, im in enumerate(tiles):
            sheet.paste(im, (i * TILE, 0))
        sheet.save(args.out / f"plan_{set_name}.png")
    summary = {s: {k: float(np.mean([r[k] for r in rows])) for k in ("iou", "precision", "recall", "zero_residual_iou")}
               for s, rows in results.items()}
    for s, v in summary.items():
        print(s, {k: round(x, 4) for k, x in v.items()})
    (args.out / "plan_check.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                          "summary": summary, "rows": results}, indent=1,
                                                         ensure_ascii=False))


if __name__ == "__main__":
    main()
