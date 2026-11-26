"""Train scheme C's per-step residual with teacher labels, the world-model gradient and PPO (`HybridTrainer`).

Glyphs: the training pool (`--pool`, `TrainingPool`); the last `--validation` glyphs of each source validate.
Teachers: the pool glyphs with rows in one of the `--teacher` directories (ES results, `brush_learning_ceiling.py`);
their supervised data (`TeacherDataset`, every `--stride`-th step) is cached at `--bc-data` and built when missing.
Signals: `--bc-weight` (labels), `--bptt-weight` with `--world-model` (imagined returns through the 6-axis world
model), `--ppo-every` (PPO updates in `--workers` batched steppers), `--dagger-every` (the actor's visited states
labelled by the teachers). The actor (`StrokeActor`, `--width`) starts from `--init` when its width matches, else at
zero. Writes `hybrid_log.jsonl`, `policy.pt` and `best_policy.pt` to `--out` (`load_plan_controller` format).

Usage: .venv/bin/python scripts/brush_learning_plan_hybrid.py --out runs/brush_learning/six_axis/rl/hybrid_bc \\
    --teacher runs/brush_learning/six_axis/rl/teacher_a/rows runs/brush_learning/six_axis/rl/ei/r1/rows
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.plan_bptt import PlanBpttSettings, PlanBpttTrainer
from ur3_draw.brush_learning.plan_distill import DistillSettings, PlanDistiller, TeacherGlyph
from ur3_draw.brush_learning.plan_hybrid import HybridSettings, HybridTrainer
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_pool import PlanPool
from ur3_draw.brush_learning.plan_ppo import GaussianResidual, PlanPpoSettings, PlanPpoTrainer, PlanValue
from ur3_draw.brush_learning.plan_rollout import PlanRollout
from ur3_draw.brush_learning.stepper_pool import PoolSettings, StepperPool
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.teacher_dataset import TeacherDataset
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", type=Path, nargs="+", required=True)
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--bc-data", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/bc_data.npz")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--world-model", type=Path,
                   default=REPO / "runs/brush_learning/six_axis/wm/parametric_v1/model.pt")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--iterations", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bc-weight", type=float, default=1.0)
    p.add_argument("--bptt-weight", type=float, default=0.0)
    p.add_argument("--ppo-every", type=int, default=0)
    p.add_argument("--ppo-lr", type=float, default=1e-5)
    p.add_argument("--dagger-every", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    pool = TrainingPool.load(args.pool)
    train = [g for s in SOURCES for g in pool[s][:-args.validation]]
    val = [g for s in SOURCES for g in pool[s][-args.validation:]]
    teachers = []
    for g in train:
        found = [d / f"{g.name.replace(':', '_')}.npy" for d in args.teacher]
        found = [q for q in found if q.exists()]
        if found:
            teachers.append(TeacherGlyph(planned=g, rows=np.load(found[0])))
    if args.bc_data.exists():
        data, names = TeacherDataset.load(args.bc_data)
    else:
        start = time.time()
        data = TeacherDataset.collect(teachers, args.brush, args.workers, args.stride)
        names = [t.planned.name for t in teachers]
        TeacherDataset.save(args.bc_data, data, names)
        print(f"supervised data: {len(data.label)} steps of {len(teachers)} teachers in {time.time() - start:.0f} s",
              flush=True)
    print(f"{len(train)} training glyphs, {len(teachers)} teachers ({len(names)} in the data, {len(data.label)} "
          f"steps), {len(val)} validation glyphs", flush=True)
    actor = StrokeActor(PLAN_VECTOR_DIM, args.width).to(device)
    if args.init is not None:
        saved = torch.load(args.init, map_location=device)
        if int(saved.get("width", 256)) == args.width:
            actor.load_state_dict({k: v for k, v in saved["policy"].items() if k != "limit"})
    bptt = None
    if args.bptt_weight > 0.0:
        model = BrushWorldModel.load(args.world_model, device)
        plan_pool = PlanPool(train, CanvasGrid(CANVAS_MM, device), stepper.px_per_mm, ORIGIN_MM, EM_MM, device)
        bptt = PlanBpttTrainer(actor, model, stepper, plan_pool, [], PlanBpttSettings(), device, ORIGIN_MM, EM_MM)
    ppo = envs = None
    if args.ppo_every > 0:
        envs = StepperPool(train, args.brush, PoolSettings(workers=args.workers, envs_per_worker=8))
        ppo = PlanPpoTrainer(GaussianResidual(actor, 0.05).to(device), PlanValue().to(device), envs, stepper, [],
                             PlanPpoSettings(actor_lr=args.ppo_lr, init_std=0.05), device)
    dagger = PlanDistiller(actor, stepper, teachers, [], DistillSettings(), device) if args.dagger_every else None
    settings = HybridSettings(iterations=args.iterations, lr=args.lr, bc_weight=args.bc_weight,
                              bptt_weight=args.bptt_weight, ppo_every=args.ppo_every, dagger_every=args.dagger_every,
                              eval_every=args.eval_every)
    trainer = HybridTrainer(actor, data, val, PlanRollout(stepper), settings, device, bptt, ppo, dagger)
    try:
        log = trainer.train()
    finally:
        if envs is not None:
            envs.close()
    with open(args.out / "hybrid_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    meta = {"residual": "step", "vector_dim": PLAN_VECTOR_DIM, "width": args.width, "init": str(args.init),
            "teacher": [str(t) for t in args.teacher], "settings": asdict(settings),
            "validation": [g.name for g in val], "teachers": len(teachers)}
    torch.save({"policy": actor.state_dict(), **meta}, args.out / "policy.pt")
    torch.save({"policy": trainer.best_actor, "val_iou": trainer.best_iou, **meta}, args.out / "best_policy.pt")


if __name__ == "__main__":
    main()
