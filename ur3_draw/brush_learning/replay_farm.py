"""Parallel plan replays in the brush stepper: `workers` processes score candidate rows of known glyphs.

`ReplayFarm(glyphs, brush_path, workers)` gives every worker all `glyphs` (their targets); `score(jobs)` takes
(glyph index, rows (T, 6)) pairs and returns the IoU (`ink_score`) of each rows' replay as `PlanReplayController` does
it: reset at row 0, then per row the action row t + 1 - the commanded pose.
"""

import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.ink_score import ink_score
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.config.brush_config import BrushConfig

CANVAS_MM: float = 100.0


def replay_iou(stepper: BrushStepper, rows: np.ndarray, target: np.ndarray) -> float:
    stepper.reset(rows[0])
    for t in range(len(rows) - 1):
        stepper.step(rows[t + 1] - stepper.pose())
    return ink_score(stepper.mask() > 0, target).iou


def _worker(conn: Connection, targets: list[np.ndarray], brush_path: Path) -> None:
    stepper = BrushStepper(BrushConfig.load(brush_path), CANVAS_MM)
    conn.send("ready")
    while True:
        job = conn.recv()
        if job is None:
            break
        out = [replay_iou(stepper, rows, targets[g]) for g, rows in job]
        conn.send(out)
    conn.close()


class ReplayFarm:
    def __init__(self, glyphs: list[PlannedGlyph], brush_path: Path, workers: int) -> None:
        ctx = mp.get_context("spawn")
        targets = [g.target for g in glyphs]
        self.conns: list[Connection] = []
        self.procs: list[mp.process.BaseProcess] = []
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, targets, brush_path), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        for c in self.conns:
            if c.recv() != "ready":
                raise RuntimeError("a replay worker failed to start")

    def score(self, jobs: list[tuple[int, np.ndarray]]) -> np.ndarray:
        n = len(self.conns)
        parts = [jobs[i::n] for i in range(n)]
        for c, part in zip(self.conns, parts):
            c.send(part)
        results = [c.recv() for c in self.conns]
        out = np.zeros(len(jobs))
        for i, res in enumerate(results):
            out[i::n] = res
        return out

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=10)
