"""PPO for scheme C's per-step plan residual in the true brush stepper (`PlanPpoTrainer`, `StepperPool`).

Glyphs: with `--glyphs`, the evaluation glyphs named there train and validate at once (a per-glyph fit: `--hanzi`,
`--other`, `--pseudo` as in `brush_learning_schemes.py`); otherwise the training pool (`TrainingPool`, cached at
`--pool`, built when missing) trains and the last `--validation` glyphs of each source validate. The actor starts from
`--init` (a `best_policy.pt` of `brush_learning_plan_train.py --residual step`) or at zero (the planner).

Writes to `--out`: `rl_log.jsonl` (per update: steps, episode IoU of the noisy rollouts, reward, value loss, KL,
clipped share, std; validation IoU every `--eval-every` updates), `policy.pt` (last actor) and `best_policy.pt` (best
validation), both in the format `load_plan_controller` reads.

Usage: .venv/bin/python scripts/brush_learning_plan_rl.py --out runs/brush_learning/six_axis/rl/fit3 --glyphs \\
    --hanzi 中国人 --other AB --pseudo 2 --init runs/brush_learning/six_axis/policy/step/best_policy.pt
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_ppo import GaussianResidual, PlanPpoSettings, PlanPpoTrainer, PlanValue
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.stepper_pool import PoolSettings, StepperPool
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.training_pool import SOURCES, PoolSpec, TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    p.add_argument("--glyphs", action="store_true", help="fit the named evaluation glyphs")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--actor-lr", type=float, default=3e-5)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--init-std", type=float, default=0.2)
    p.add_argument("--value-warmup", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    brush = BrushConfig.load(args.brush)
    stepper = BrushStepper(brush, CANVAS_MM)
    if args.glyphs:
        builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
        sets = evaluation_sets(builder, args.glyph_data, args.hanzi_font, args.hanzi, args.other, args.pseudo)
        train = [g for v in sets.values() for g in v]
        val = train
    else:
        if not args.pool.exists():
            args.pool.parent.mkdir(parents=True, exist_ok=True)
            spec = PoolSpec(hanzi_font=args.hanzi_font)
            TrainingPool.save(args.pool, TrainingPool.build(REPO, args.brush, args.glyph_data, spec, args.jobs), spec)
        pool = TrainingPool.load(args.pool)
        train = [g for s in SOURCES for g in pool[s][:-args.validation]]
        val = [g for s in SOURCES for g in pool[s][-args.validation:]]
    print(f"{len(train)} training glyphs, {len(val)} validation glyphs", flush=True)
    actor = StrokeActor(PLAN_VECTOR_DIM).to(device)
    if args.init is not None:
        saved = torch.load(args.init, map_location=device)
        actor.load_state_dict({k: v for k, v in saved["policy"].items() if k != "limit"})
    policy = GaussianResidual(actor, args.init_std).to(device)
    value = PlanValue().to(device)
    pool_settings = PoolSettings(workers=args.workers, envs_per_worker=args.envs_per_worker)
    envs = StepperPool(train, args.brush, pool_settings)
    settings = PlanPpoSettings(updates=args.updates, rollout=args.rollout, actor_lr=args.actor_lr,
                               value_lr=args.value_lr, init_std=args.init_std, value_warmup=args.value_warmup,
                               eval_every=args.eval_every)
    trainer = PlanPpoTrainer(policy, value, envs, stepper, val, settings, device)
    meta = {"residual": "step", "vector_dim": PLAN_VECTOR_DIM, "init": str(args.init),
            "settings": asdict(settings), "pool": asdict(pool_settings), "train": [g.name for g in train],
            "validation": [g.name for g in val]}
    start = time.time()
    with open(args.out / "rl_log.jsonl", "w") as log:
        row = {"update": 0, "steps": 0, "seconds": 0.0, **trainer.evaluate()}
        log.write(json.dumps(row) + "\n")
        print(row, flush=True)
        try:
            for u in range(1, settings.updates + 1):
                row = trainer.update()
                if u % settings.eval_every == 0 or u == settings.updates:
                    row.update(trainer.evaluate())
                    torch.save({"policy": trainer.best_actor, "val_iou": trainer.best_iou, **meta},
                               args.out / "best_policy.pt")
                    torch.save({"policy": policy.actor.state_dict(), **meta}, args.out / "policy.pt")
                row["wall_s"] = time.time() - start
                log.write(json.dumps(row) + "\n")
                log.flush()
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        finally:
            envs.close()


if __name__ == "__main__":
    main()
