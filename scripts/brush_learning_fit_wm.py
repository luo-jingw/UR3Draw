"""Fit the brush world model on recorded transitions and evaluate it on held-out shards.

Trains `BrushWorldModel` with the given decoder (`--decoder parametric|implicit`) on the shards of `--data` except the
last `--held-out` ones, saves `model.pt` (state dict and settings) and `fit_log.jsonl` in `--out`, then evaluates on
the held-out shards: k-step window errors (`window_errors.json`) and whole-episode open-loop ink of `--episodes`
episodes (`episode_ink.json`, `episode_ink.png`: recorded ink black, predicted red, overlap dark red).

Usage: .venv/bin/python scripts/brush_learning_fit_wm.py --data runs/brush_learning/data/v1 \
    --out runs/brush_learning/wm/parametric_v1 --decoder parametric
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.brush_learning.world_model_eval import WorldModelEvaluator
from ur3_draw.brush_learning.world_model_fit import WorldModelFitSettings, WorldModelFitter
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decoder", choices=["parametric", "implicit"], required=True)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--held-out", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    shards = sorted(args.data.glob("shard_*.npz"))
    train_paths, test_paths = shards[:-args.held_out], shards[-args.held_out:]
    max_depth_mm = BrushConfig.load(args.brush).max_depth * 1000.0
    t0 = time.time()
    train = TransitionTensors.load(train_paths, device)
    print(f"loaded {len(train.actions)} train steps in {time.time() - t0:.1f} s", flush=True)
    settings = WorldModelFitSettings(iterations=args.iterations)
    model = BrushWorldModel(max_depth_mm, args.decoder).to(device)
    log = WorldModelFitter(model, train, settings).fit()
    with open(args.out / "fit_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    torch.save({"state_dict": model.state_dict(), "decoder": args.decoder, "max_depth_mm": max_depth_mm,
                "settings": asdict(settings), "train_shards": [p.name for p in train_paths]}, args.out / "model.pt")
    del train
    model.eval()
    test = TransitionTensors.load(test_paths, device)
    evaluator = WorldModelEvaluator(model, settings.temperature_mm)
    windows = evaluator.window_errors(test, settings.k, 1024, seed=1)
    (args.out / "window_errors.json").write_text(json.dumps(windows, indent=1))
    for row in windows:
        print({k: round(v, 4) for k, v in row.items()})
    episodes = TransitionShard.load(test_paths[-1])[:args.episodes]
    scores, tiles = [], []
    for e in episodes:
        score, pair = evaluator.episode_ink(e, device)
        scores.append(asdict(score))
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
