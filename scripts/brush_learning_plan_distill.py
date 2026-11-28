"""Distil per-glyph teacher rows into scheme C's per-step residual (`PlanDistiller`: behaviour cloning with DAgger).

Teachers: the training-pool glyphs (`--pool`, `TrainingPool`) whose corrected rows exist in one of the `--teacher`
directories (the `rows/` of `scripts/brush_learning_ceiling.py --pool ...`, one `<name>.npy` per glyph; the first
directory that has a glyph wins). Validation: the evaluation glyphs
`--hanzi`, `--other`, `--pseudo` (none of them in the pool). The actor (`StrokeActor`, `--width`) starts from `--init`
(a `best_policy.pt`) or at zero. Writes `distill_log.jsonl`, `policy.pt` and `best_policy.pt` (best validation IoU) to
`--out` in the format `load_plan_controller` reads.

Usage: .venv/bin/python scripts/brush_learning_plan_distill.py --out runs/brush_learning/six_axis/rl/distill_small \\
    --teacher runs/brush_learning/six_axis/rl/teacher/rows
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.plan_distill import DistillSettings, PlanDistiller, TeacherGlyph
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", type=Path, nargs="+", required=True)
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=0.5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    pool = TrainingPool.load(args.pool)
    teachers = []
    for g in (g for s in SOURCES for g in pool[s]):
        paths = [d / f"{g.name.replace(':', '_')}.npy" for d in args.teacher]
        found = [q for q in paths if q.exists()]
        if found:
            teachers.append(TeacherGlyph(planned=g, rows=np.load(found[0])))
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    sets = evaluation_sets(builder, args.glyph_data, args.hanzi_font, args.hanzi, args.other, args.pseudo)
    val = [g for v in sets.values() for g in v]
    print(f"{len(teachers)} teacher glyphs, {len(val)} validation glyphs", flush=True)
    actor = StrokeActor(PLAN_VECTOR_DIM, args.width).to(device)
    if args.init is not None:
        saved = torch.load(args.init, map_location=device)
        actor.load_state_dict({k: v for k, v in saved["policy"].items() if k != "limit"})
    settings = DistillSettings(rounds=args.rounds, epochs=args.epochs, lr=args.lr, beta=args.beta)
    distiller = PlanDistiller(actor, stepper, teachers, val, settings, device)
    log = distiller.run()
    with open(args.out / "distill_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    meta = {"residual": "step", "vector_dim": PLAN_VECTOR_DIM, "width": args.width, "init": str(args.init),
            "teacher": [str(t) for t in args.teacher], "settings": asdict(settings),
            "teachers": [t.planned.name for t in teachers],
            "validation": [g.name for g in val]}
    torch.save({"policy": actor.state_dict(), **meta}, args.out / "policy.pt")
    torch.save({"policy": distiller.best_actor, "val_iou": distiller.best_iou, **meta}, args.out / "best_policy.pt")


if __name__ == "__main__":
    main()
