"""Evaluate stroke controllers on held-out hindsight strokes in the brush stepper.

Tasks: the first `--tasks` episodes of `--shard` (a shard no model was fitted on), as `StrokeTask.from_episode` with
the default start over the reference's first point (the oracle replays its program from the program start).
Controllers: `oracle` (the program), `naive` (`CentrelineFollower`, aim 4, 2 mm per step) and one `StrokeActor` per
`--actor NAME=PATH`. Writes `--out/strokes.json` (per-task IoU, precision, recall, steps per controller and their
means, medians and 10th percentiles) and `--out/strokes.png` (target grey, each controller's ink in its own panel row:
ink inside the target black, outside red).

Usage: .venv/bin/python scripts/brush_learning_eval_strokes.py --out runs/brush_learning/eval/strokes_bc_v1 \
    --actor bc=runs/brush_learning/policy/bc_v1/actor.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.policy_rollout import (ActorController, CentrelineFollower, ProgramController,
                                                    StrokeController, StrokeRollout)
from ur3_draw.brush_learning.stroke_policy import load_actor
from ur3_draw.brush_learning.stroke_task import StrokeTask
from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
TILE = 140
SHOWN = 10


def tile(mask: np.ndarray, target: np.ndarray, box: np.ndarray) -> Image.Image:
    pad = 40
    r0, c0 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
    r1, c1 = int(box[2]) + pad, int(box[3]) + pad
    m, t = mask[r0:r1, c0:c1], target[r0:r1, c0:c1]
    img = np.full((*m.shape, 3), 255, np.uint8)
    img[t] = (205, 205, 205)
    img[m & t] = (20, 20, 20)
    img[m & ~t] = (225, 50, 50)
    side = max(m.shape)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(Image.fromarray(img), (0, 0))
    return canvas.resize((TILE, TILE))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=REPO / "runs/brush_learning/data/v1")
    parser.add_argument("--shard", type=int, default=23)
    parser.add_argument("--tasks", type=int, default=300)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--actor", action="append", default=[])
    args = parser.parse_args()
    device = torch.device("cuda")
    stepper = BrushStepper(BrushConfig.load(args.brush), CANVAS_MM)
    rollout = StrokeRollout(stepper)
    episodes = TransitionShard.load(args.data / f"shard_{args.shard:04d}.npz")[:args.tasks]
    controllers: dict[str, StrokeController | None] = {"oracle": None, "naive": CentrelineFollower(stepper.px_per_mm,
                                                                                                    2.0, 4)}
    for spec in args.actor:
        name, path = spec.split("=", 1)
        controllers[name] = ActorController(load_actor(Path(path), device), device)
    results: dict[str, list[dict[str, float]]] = {name: [] for name in controllers}
    tiles: dict[str, list[Image.Image]] = {name: [] for name in controllers}
    for i, e in enumerate(episodes):
        for name, controller in controllers.items():
            if controller is None:
                task = StrokeTask.from_episode(e, program_start=True)
                rec = rollout.run(task, ProgramController(e.actions), max_steps=len(e.actions), stop_when_done=False)
            else:
                task = StrokeTask.from_episode(e, program_start=False)
                rec = rollout.run(task, controller)
            results[name].append({"task": i, "iou": rec.score.iou, "precision": rec.score.precision,
                                  "recall": rec.score.recall, "steps": int(len(rec.actions)),
                                  "length_mm": task.length_mm})
            if i < SHOWN:
                tiles[name].append(tile(rec.mask, task.target_canvas(rec.mask.shape), task.target_box))
    summary = {}
    for name, rows in results.items():
        iou = np.array([r["iou"] for r in rows])
        summary[name] = {"iou_mean": float(iou.mean()), "iou_median": float(np.median(iou)),
                         "iou_p10": float(np.percentile(iou, 10)),
                         "precision_mean": float(np.mean([r["precision"] for r in rows])),
                         "recall_mean": float(np.mean([r["recall"] for r in rows])),
                         "steps_mean": float(np.mean([r["steps"] for r in rows]))}
        print(name, {k: round(v, 3) for k, v in summary[name].items()})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "strokes.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                       "summary": summary, "rows": results}, indent=1))
    names = list(controllers)
    sheet = Image.new("RGB", (TILE * SHOWN + 80, TILE * len(names)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, name in enumerate(names):
        draw.text((4, r * TILE + TILE // 2), name, fill=(0, 0, 0))
        for c, im in enumerate(tiles[name]):
            sheet.paste(im, (80 + c * TILE, r * TILE))
    sheet.save(args.out / "strokes.png")


if __name__ == "__main__":
    main()
