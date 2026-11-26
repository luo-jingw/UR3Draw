"""Exact one-step values and Jacobians of recorded training transitions (`JacobianSet`), for the world model fit.

Draws `--count` transitions of the shards of `--data` except the last `--held-out` ones and computes them with the
differentiable stepper (`StepJacobian`, the tension switch relaxed by `--relax`), `--batch` at a time; saves `--out`
(npz) and prints the time and size.

Usage: .venv/bin/python scripts/brush_learning_step_jacobians.py --data runs/brush_learning/six_axis/data/v2 \\
    --out runs/brush_learning/six_axis/wm/jacobians_v2.npz
"""

import argparse
import time
from pathlib import Path

import torch

from ur3_draw.brush_learning.jacobian_set import JacobianSet
from ur3_draw.brush_learning.step_jacobian import StepJacobian
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--held-out", type=int, default=3)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--count", type=int, default=262144)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    dev = torch.device("cuda")
    shards = sorted(args.data.glob("shard_*.npz"))[:-args.held_out]
    data = TransitionTensors.load(shards, dev)
    start = time.time()
    js = JacobianSet.build(StepJacobian(BrushConfig.load(args.brush), CANVAS_MM, dev, args.relax), data, args.count,
                           args.batch, args.seed)
    seconds = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    js.save(args.out)
    print(f"{len(js)} transitions of {len(data.actions)} from {len(shards)} shards in {seconds:.0f} s; NaN "
          f"{int(torch.isnan(js.jac).sum())}; {args.out.stat().st_size / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
