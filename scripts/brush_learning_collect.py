"""Collect brush transitions of random 6-axis handle programs (`StrokeSampler`) in the brush stepper, in shards.

Shard s holds `--shard-episodes` episodes drawn with the generator seeded by (`--seed`, s); shards are written by
`--jobs` worker processes to `--out/shard_XXXX.npz` (`TransitionShard`). A share `--orientation-probability` of the
programs gets a random smooth twist (up to `--max-twist` rad) and lean (up to `--max-lean-deg`). `--out/summary.json`
records the arguments, the brush config, the sampler settings, the counts, the collection rate and histograms of
depth, speed, lean and episode length.

Usage: .venv/bin/python scripts/brush_learning_collect.py --out runs/brush_learning/six_axis/data/v1 --shards 24
"""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.stroke_sampler import StrokeSampler, StrokeSamplerSettings
from ur3_draw.brush_learning.transition_recorder import TransitionRecorder
from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]


def collect_shard(job: tuple[Path, Path, int, int, int, StrokeSamplerSettings]) -> dict[str, float]:
    brush, out, seed, shard, episodes, settings = job
    config = BrushConfig.load(brush)
    stepper = BrushStepper(config, settings.canvas_mm)
    recorder = TransitionRecorder(stepper)
    sampler = StrokeSampler(settings)
    rng = np.random.default_rng([seed, shard])
    start = time.time()
    recorded = [recorder.record(sampler.sample(rng)) for _ in range(episodes)]
    TransitionShard.save(out / f"shard_{shard:04d}.npz", recorded)
    steps = int(sum(len(e.actions) for e in recorded))
    return {"shard": shard, "episodes": episodes, "steps": steps, "seconds": time.time() - start}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    parser.add_argument("--shards", type=int, default=24)
    parser.add_argument("--shard-episodes", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--orientation-probability", type=float, default=0.7)
    parser.add_argument("--max-twist", type=float, default=0.6)
    parser.add_argument("--max-lean-deg", type=float, default=25.0)
    args = parser.parse_args()
    settings = StrokeSamplerSettings(orientation_probability=args.orientation_probability, max_twist=args.max_twist,
                                     max_lean_deg=args.max_lean_deg)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    jobs = [(args.brush, args.out, args.seed, s, args.shard_episodes, settings) for s in range(args.shards)]
    with get_context("spawn").Pool(args.jobs) as pool:
        shards = pool.map(collect_shard, jobs)
    wall = time.time() - start
    first = TransitionShard.load(args.out / "shard_0000.npz")
    depth = np.concatenate([e.states[:, 6] for e in first])
    speed = np.concatenate([np.linalg.norm(e.actions[:, :2], axis=1) for e in first])
    lengths = np.array([len(e.actions) for e in first])
    pressed = np.concatenate([e.states[:, 0] for e in first])
    lean = np.degrees(np.concatenate([np.hypot(e.states[:, 7], e.states[:, 8]) for e in first]))

    def hist(values: np.ndarray, edges: np.ndarray) -> dict[str, list[float]]:
        counts, _ = np.histogram(values, bins=edges)
        return {"edges": edges.tolist(), "counts": counts.tolist()}

    summary = {"args": {k: str(v) for k, v in vars(args).items()},
               "brush": json.loads(args.brush.read_text()), "sampler": vars(settings),
               "episodes": int(sum(s["episodes"] for s in shards)), "steps": int(sum(s["steps"] for s in shards)),
               "wall_s": wall, "steps_per_s": sum(s["steps"] for s in shards) / wall, "shards": shards,
               "shard0_pressed_share": float(pressed.mean()),
               "shard0_depth_mm": hist(depth, np.arange(-5.0, 14.5, 1.0)),
               "shard0_speed_mm_per_step": hist(speed, np.arange(0.0, 6.5, 0.5)),
               "shard0_lean_deg": hist(lean, np.arange(0.0, 37.5, 2.5)),
               "shard0_episode_steps": hist(lengths, np.arange(0, 260, 20))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['episodes']} episodes, {summary['steps']} steps in {wall:.1f} s "
          f"({summary['steps_per_s']:.0f} steps/s), pressed share {summary['shard0_pressed_share']:.2f}")


if __name__ == "__main__":
    main()
