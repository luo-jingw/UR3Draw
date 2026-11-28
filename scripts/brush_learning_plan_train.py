"""Train a plan-residual policy of scheme C by BPTT through the frozen 6-axis world model (`PlanBpttTrainer`) on a
pool of planned glyphs: `--residual step` the per-step residual (`StrokeActor`), `--residual field` the
velocity-field residual (`VelocityFieldResidual`).

Pool (`TrainingPool`): `--hanzi` characters of `--hanzi-font` (default Ma Shan Zheng), `--other` LXGW WenKai
characters and `--pseudo` invented glyphs, the evaluation characters excluded, planned by `--jobs` processes. The last
`--validation` of each source are the validation glyphs. Saves `policy.pt` (last), `best_policy.pt` (best validation
IoU) and `plan_log.jsonl` in `--out`.

Usage: .venv/bin/python scripts/brush_learning_plan_train.py --residual field \
    --world-model runs/brush_learning/six_axis/wm/parametric_v1/model.pt --out runs/brush_learning/six_axis/policy/field
"""

import argparse
import json
import time
from pathlib import Path

import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.plan_bptt import PlanBpttSettings, PlanBpttTrainer
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_pool import PlanPool
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.training_pool import PoolSpec, TrainingPool
from ur3_draw.brush_learning.velocity_field import VelocityFieldResidual
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--residual", choices=["step", "field"], required=True)
    parser.add_argument("--init", type=Path, default=None, help="initial policy (default: zero residual)")
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi-font", default="ma_shan_zheng")
    parser.add_argument("--validation", type=int, default=8)
    parser.add_argument("--hanzi", type=int, default=600)
    parser.add_argument("--other", type=int, default=400)
    parser.add_argument("--pseudo", type=int, default=400)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--initial-glyphs", type=int, default=40)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    start = time.time()
    planned = TrainingPool.build(REPO, args.brush, args.glyph_data,
                                 PoolSpec(hanzi=args.hanzi, other=args.other, pseudo=args.pseudo,
                                          hanzi_font=args.hanzi_font), args.jobs)
    print({k: len(v) for k, v in planned.items()}, f"planned in {time.time() - start:.1f} s", flush=True)
    train = [g for v in planned.values() for g in v[:-args.validation]]
    val = [g for v in planned.values() for g in v[-args.validation:]]
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    grid = CanvasGrid(CANVAS_MM, device)
    pool_t = PlanPool(train, grid, stepper.px_per_mm, ORIGIN_MM, EM_MM, device)
    model = BrushWorldModel.load(args.world_model, device)
    policy: StrokeActor | VelocityFieldResidual = (
        StrokeActor(PLAN_VECTOR_DIM) if args.residual == "step" else VelocityFieldResidual())
    policy = policy.to(device)
    if args.init is not None:
        policy.load_state_dict(torch.load(args.init, map_location=device)["policy"])
    settings = PlanBpttSettings(iterations=args.iterations, horizon=args.horizon, batch=args.batch,
                                actor_lr=args.lr)
    trainer = PlanBpttTrainer(policy, model, stepper, pool_t, val, settings, device, ORIGIN_MM, EM_MM)
    log = trainer.train(initial_glyphs=args.initial_glyphs)
    with open(args.out / "plan_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    meta = {"residual": args.residual, "vector_dim": PLAN_VECTOR_DIM, "world_model": str(args.world_model),
            "settings": {k: str(v) for k, v in vars(settings).items()},
            "pool": {k: len(v) for k, v in planned.items()}, "validation": [g.name for g in val]}
    torch.save({"policy": policy.state_dict(), **meta}, args.out / "policy.pt")
    torch.save({"policy": trainer.best_policy, "val_iou": trainer.best_iou, **meta}, args.out / "best_policy.pt")


if __name__ == "__main__":
    main()
