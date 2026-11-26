"""Fit the brush world model on recorded transitions and evaluate it on held-out shards.

Trains `BrushWorldModel` with the given decoder (`--decoder parametric|implicit`) on the shards of `--data` except the
last `--held-out` ones, saves `model.pt` (state dict and settings) and `fit_log.jsonl` in `--out`, then evaluates on
the held-out shards: k-step window errors (`window_errors.json`, also per bin `LEAN_BINS_DEG` of the window's
largest lean) and whole-episode open-loop ink of `--episodes` episodes (`episode_ink.json`, also per bin of the
episode's largest lean; `episode_ink.png`: recorded ink black, predicted red, overlap dark red), and the one-step
Jacobian against the exact one on `--jacobian-count` held-out transitions (`jacobian_errors.json`,
`WorldModelEvaluator.jacobian_errors`, the tension switch relaxed by `--relax`). With `--jacobians PATH` (a
`JacobianSet` of training transitions, `brush_learning_step_jacobians.py`) the fit adds the exact value loss
(`--value-weight`) and the Jacobian loss (`--sobolev-weight`). The footprint geometry (`FootprintGeometry`) is that of
`--brush`.

Usage: .venv/bin/python scripts/brush_learning_fit_wm.py --data runs/brush_learning/six_axis/data/v1 \
    --out runs/brush_learning/six_axis/wm/parametric_v1 --decoder parametric
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ur3_draw.brush_learning.footprint_occupancy import FootprintGeometry
from ur3_draw.brush_learning.jacobian_set import JacobianSet
from ur3_draw.brush_learning.step_jacobian import StepJacobian
from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.brush_learning.world_model_eval import WorldModelEvaluator
from ur3_draw.brush_learning.world_model_fit import WorldModelFitSettings, WorldModelFitter
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
LEAN_BINS_DEG = [0.0, 0.5, 10.0, 20.0, 40.0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decoder", choices=["parametric", "implicit"], required=True)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    parser.add_argument("--held-out", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--width", type=int, default=256, help="hidden units of the transition and decoder MLPs")
    parser.add_argument("--k", type=int, default=8, help="steps per fitting window")
    parser.add_argument("--jacobians", type=Path, default=None)
    parser.add_argument("--value-weight", type=float, default=0.0)
    parser.add_argument("--sobolev-weight", type=float, default=0.0)
    parser.add_argument("--jacobian-count", type=int, default=4096)
    parser.add_argument("--relax", type=float, default=0.02)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    shards = sorted(args.data.glob("shard_*.npz"))
    train_paths, test_paths = shards[:-args.held_out], shards[-args.held_out:]
    brush = BrushConfig.load(args.brush)
    max_depth_mm = brush.max_depth * 1000.0
    t0 = time.time()
    train = TransitionTensors.load(train_paths, device)
    print(f"loaded {len(train.actions)} train steps in {time.time() - t0:.1f} s", flush=True)
    settings = WorldModelFitSettings(k=args.k, iterations=args.iterations, value_weight=args.value_weight,
                                     sobolev_weight=args.sobolev_weight)
    model = BrushWorldModel(max_depth_mm, args.decoder, FootprintGeometry.of(brush), args.width).to(device)
    jacobians = None if args.jacobians is None else JacobianSet.load(args.jacobians, device)
    log = WorldModelFitter(model, train, settings, jacobians).fit()
    del jacobians
    with open(args.out / "fit_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    torch.save({**model.checkpoint(), "settings": asdict(settings), "train_shards": [p.name for p in train_paths],
                "brush": str(args.brush)}, args.out / "model.pt")
    del train
    model.eval()
    test = TransitionTensors.load(test_paths, device)
    evaluator = WorldModelEvaluator(model, settings.temperature_mm)
    g = torch.Generator(device=device).manual_seed(2)
    pick = torch.randint(len(test.actions), (args.jacobian_count,), generator=g, device=device)
    truth = StepJacobian(brush, 100.0, device, args.relax).jacobian(test.states[pick], test.actions[pick])
    jac_errors = evaluator.jacobian_errors(test.states[pick], test.actions[pick], truth)
    (args.out / "jacobian_errors.json").write_text(json.dumps(jac_errors, indent=1))
    print({k: round(v, 4) for k, v in jac_errors.items() if "cos" in k or "rel_median" in k}, flush=True)
    windows = evaluator.window_errors(test, settings.k, 1024, seed=1, lean_bins=LEAN_BINS_DEG)
    (args.out / "window_errors.json").write_text(json.dumps(windows, indent=1))
    for row in windows:
        print({k: round(v, 4) for k, v in row.items()})
    episodes = TransitionShard.load(test_paths[-1])[:args.episodes]
    scores, tiles = [], []
    for e in episodes:
        score, pair = evaluator.episode_ink(e, device)
        max_lean = float(np.degrees(np.hypot(e.poses[:, 4], e.poses[:, 5]).max()))
        scores.append({**asdict(score), "max_lean_deg": max_lean})
        if len(tiles) < 24:
            truth, pred = pair
            img = np.full((*truth.shape, 3), 255, np.uint8)
            img[truth] = (40, 40, 40)
            img[pred & ~truth] = (230, 60, 60)
            img[pred & truth] = (130, 20, 20)
            tiles.append(Image.fromarray(img).resize((160, 160)))
    ious = np.array([s["iou"] for s in scores])
    summary = {"episodes": len(scores), "iou_mean": float(ious.mean()), "iou_median": float(np.median(ious)),
               "iou_p10": float(np.percentile(ious, 10)),
               "precision_mean": float(np.mean([s["precision"] for s in scores])),
               "recall_mean": float(np.mean([s["recall"] for s in scores])),
               "by_lean": {f"{lo:g}-{hi:g}": {"episodes": len(sel), "iou_mean": float(np.mean(sel)) if sel else 0.0}
                           for lo, hi in zip(LEAN_BINS_DEG[:-1], LEAN_BINS_DEG[1:])
                           for sel in [[s["iou"] for s in scores if lo <= s["max_lean_deg"] < hi]]},
               "gpu_max_mib": torch.cuda.max_memory_allocated() / 2**20, "rows": scores}
    (args.out / "episode_ink.json").write_text(json.dumps(summary, indent=1))
    sheet = Image.new("RGB", (160 * 6, 160 * 4), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 6) * 160, (i // 6) * 160))
    sheet.save(args.out / "episode_ink.png")
    print(f"episode ink IoU mean {summary['iou_mean']:.4f} median {summary['iou_median']:.4f} "
          f"p10 {summary['iou_p10']:.4f}; GPU max {summary['gpu_max_mib']:.0f} MiB")


if __name__ == "__main__":
    main()
