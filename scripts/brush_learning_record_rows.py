"""Record brush transitions of saved glyph rows (e.g. ES teachers) for the world model, as shards beside other data.

Every `<glyph>.npy` of the `--rows` directories (the first directory that has a glyph wins) is replayed as one episode
(`HandleProgram`: start row 0, actions the row differences; `TransitionRecorder`) in the brush stepper, `--per-shard`
episodes per shard, `--jobs` processes; shards `--out/shard_r_XXXX.npz` (`TransitionShard`). With `--link DIR` the
shards of DIR are linked into `--out` too, its last `--held-out` ones as `shard_zz_<name>` so that they sort last and
stay the held-out shards of `brush_learning_fit_wm.py --data OUT`, which then fits on both.

Usage: .venv/bin/python scripts/brush_learning_record_rows.py --out runs/brush_learning/six_axis/data/v2 \\
    --rows runs/brush_learning/six_axis/rl/ei/r1/rows --link runs/brush_learning/six_axis/data/v1
"""

import argparse
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.stroke_sampler import HandleProgram
from ur3_draw.brush_learning.transition_recorder import TransitionRecorder
from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def record(job: tuple[Path, Path, list[Path]]) -> int:
    brush, out, files = job
    recorder = TransitionRecorder(BrushStepper(BrushConfig.load(brush), CANVAS_MM))
    episodes = []
    for f in files:
        rows = np.load(f)
        episodes.append(recorder.record(HandleProgram(start=rows[0].copy(), actions=np.diff(rows, axis=0))))
    TransitionShard.save(out, episodes)
    return int(sum(len(e.actions) for e in episodes))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=Path, nargs="+", required=True)
    p.add_argument("--link", type=Path, default=None)
    p.add_argument("--held-out", type=int, default=2)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--per-shard", type=int, default=40)
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, Path] = {}
    for d in args.rows:
        for f in sorted(d.glob("*.npy")):
            seen.setdefault(f.name, f)
    files = list(seen.values())
    chunks = [files[i:i + args.per_shard] for i in range(0, len(files), args.per_shard)]
    jobs = [(args.brush, args.out / f"shard_r_{i:04d}.npz", c) for i, c in enumerate(chunks)]
    start = time.time()
    with get_context("spawn").Pool(args.jobs) as pool:
        steps = pool.map(record, jobs)
    print(f"{len(files)} episodes, {sum(steps)} steps in {len(jobs)} shards, {time.time() - start:.0f} s", flush=True)
    if args.link is not None:
        shards = sorted(args.link.glob("shard_*.npz"))
        for i, s in enumerate(shards):
            name = s.name if i < len(shards) - args.held_out else f"shard_zz_{s.name}"
            target = args.out / name
            if not target.exists():
                target.symlink_to(s.resolve())


if __name__ == "__main__":
    main()
