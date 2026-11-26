"""Check the exact one-step values and Jacobians (`StepJacobian`) and measure a world model's Jacobian error.

On `--count` random transitions of the last `--held-out` shards of `--data`:
- values with the exact switch (relax 0) against the recorded next states (contact offset, deflection, press level)
  and footprints (centre, radius, tip on the recorded valid sub-steps): max and mean absolute error, and the
  sub-steps whose validity differs;
- the Jacobian with the relaxed switch (`--relax`) along `--directions` random scaled input directions against the
  central difference with step `--eps` (`INPUT_SCALE` units), on the first `--fd-count` transitions: relative error
  of J v, pooled and its median;
- time and peak GPU memory of the Jacobian of the whole batch;
- with `--world-model DIR`, `WorldModelEvaluator.jacobian_errors` of that model against the exact Jacobians.
Writes `summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_step_jacobian.py --data runs/brush_learning/six_axis/data/v2 \\
    --out runs/brush_learning/six_axis/wm/jacobian_check --world-model runs/brush_learning/six_axis/wm/parametric_v1
"""

import argparse
import json
import time
from pathlib import Path

import torch

from ur3_draw.brush_learning.step_jacobian import INPUT_SCALE, StepJacobian
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import LEARNED_FOOTPRINT_DIM, BrushWorldModel
from ur3_draw.brush_learning.world_model_eval import WorldModelEvaluator
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
WM_TEMPERATURE_MM = 0.1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--held-out", type=int, default=3)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--fd-count", type=int, default=256)
    p.add_argument("--directions", type=int, default=4)
    p.add_argument("--eps", type=float, default=1e-4)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--world-model", type=Path, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    shards = sorted(args.data.glob("shard_*.npz"))[-args.held_out:]
    data = TransitionTensors.load(shards, dev)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    pick = torch.randint(len(data.actions), (args.count,), generator=g, device=dev)
    states, actions = data.states[pick], data.actions[pick]
    summary: dict[str, object] = {"shards": [s.name for s in shards], "count": args.count, "relax_mm": args.relax}

    exact = StepJacobian(brush, CANVAS_MM, dev, 0.0).values(states, actions)
    rec_valid = data.valid[pick]
    nxt_err = (exact.outputs[:, 0:5] - data.next_states[pick, 1:6].double()).abs()
    fp_pred = exact.outputs[:, 5:].reshape(args.count, -1, LEARNED_FOOTPRINT_DIM)
    fp_err = (fp_pred - data.footprints[pick, :, :LEARNED_FOOTPRINT_DIM].double()).abs()[rec_valid & exact.valid]
    summary["values"] = {"next_state_max_abs": nxt_err.amax(0).tolist(),
                         "next_state_mean_abs": nxt_err.mean(0).tolist(),
                         "footprint_max_abs": fp_err.amax(0).tolist(), "footprint_mean_abs": fp_err.mean(0).tolist(),
                         "validity_differs": int((rec_valid != exact.valid).sum()),
                         "pressing_substeps": int(rec_valid.sum())}
    print("values", summary["values"], flush=True)

    step = StepJacobian(brush, CANVAS_MM, dev, args.relax)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    truth = step.jacobian(states, actions)
    torch.cuda.synchronize()
    summary["jacobian_seconds"] = time.time() - t0
    summary["jacobian_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    summary["jacobian_nan"] = int(torch.isnan(truth.jac).sum())
    print(f"jacobian of {args.count}: {summary['jacobian_seconds']:.1f} s, peak {summary['jacobian_peak_gib']:.2f} "
          f"GiB, NaN {summary['jacobian_nan']}", flush=True)

    m = args.fd_count
    scale = torch.tensor(INPUT_SCALE, dtype=torch.float64, device=dev)
    errs, refs = [], []
    for _ in range(args.directions):
        v = torch.randn(m, 14, generator=g, device=dev, dtype=torch.float64) * scale
        x0 = torch.cat([states[:m, 1:9], actions[:m]], dim=1).double()
        plus = step.values(torch.cat([states[:m, 0:1].double(), (x0 + args.eps * v)[:, 0:8]], 1),
                           (x0 + args.eps * v)[:, 8:14]).outputs
        minus = step.values(torch.cat([states[:m, 0:1].double(), (x0 - args.eps * v)[:, 0:8]], 1),
                            (x0 - args.eps * v)[:, 8:14]).outputs
        fd = (plus - minus) / (2 * args.eps)
        jv = torch.einsum("boi,bi->bo", truth.jac[:m], v)
        errs.append(torch.linalg.norm(jv - fd, dim=-1))
        refs.append(torch.linalg.norm(fd, dim=-1))
    err, ref = torch.cat(errs), torch.cat(refs)
    rel = err / ref.clamp_min(1e-12)
    summary["finite_difference"] = {"pooled_rel": float(err.sum() / ref.sum()), "median_rel": float(rel.median()),
                                    "p90_rel": float(torch.quantile(rel, 0.9)), "eps": args.eps}
    print("finite difference", summary["finite_difference"], flush=True)

    summary["world_models"] = {}
    for wm in args.world_model:
        model = BrushWorldModel.load(wm / "model.pt", dev)
        res = WorldModelEvaluator(model, WM_TEMPERATURE_MM).jacobian_errors(states, actions, truth)
        summary["world_models"][str(wm)] = res
        print(wm.name, {k: round(v, 4) for k, v in res.items()}, flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
