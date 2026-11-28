"""Write a saved `FoveaActor`'s commanded rows on the evaluation glyphs, for the scripts that score saved rows.

The glyphs of `evaluation_sets` (`--hanzi` of `--hanzi-font`, LXGW WenKai `--other`, `--pseudo` invented glyphs) are
written by the actor over the planner's rows in the GPU rollout (`fovea_rows` of `scripts/brush_learning_ceiling.py`,
`--batch` glyphs at a time); the commanded rows go to `--out/<glyph>.npy`, the names of
`scripts/brush_learning_stroke_iou.py` (`ES:<name>=DIR`) and `scripts/brush_learning_schemes.py` (`--rows NAME=DIR`).

Usage: .venv/bin/python scripts/brush_learning_fovea_rows.py \\
    --policy runs/brush_learning/six_axis/rl/ei_s1_dart/best_policy.pt \\
    --out runs/brush_learning/six_axis/rl/eval_rows/c2_dart/rows
"""

import argparse
from pathlib import Path

import numpy as np

from scripts.brush_learning_ceiling import fovea_rows
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi", default="中国人文字书法学写画山水")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    p.add_argument("--other", default="ABRSag&3ΩЖあク")
    p.add_argument("--pseudo", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    sets = evaluation_sets(builder, args.glyph_data, args.hanzi_font, args.hanzi, args.other, args.pseudo)
    glyphs = [g for v in sets.values() for g in v]
    args.out.mkdir(parents=True, exist_ok=True)
    for g, rows in zip(glyphs, fovea_rows(args.policy, brush, glyphs, args.batch)):
        np.save(args.out / f"{g.name.replace(':', '_')}.npy", rows)
    print(f"{len(glyphs)} glyphs written to {args.out}")


if __name__ == "__main__":
    main()
