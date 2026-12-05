"""The brush's footprint factors identified from the ink of a calibration pattern (`calibration_pattern.py`).

`BrushIdentifier(nominal, rows, workers)` keeps `workers` processes, each replaying the pattern's rows in a CPU
`BrushStepper` (100 mm canvas) as `replay_farm.replay_iou` replays rows: reset at row 0, then per row the action
row t + 1 - the commanded pose.
- `masks(factors)`: (N, F) factor vectors in the order of `MISMATCH_FIELDS` -> (N, H, W) bool, the pattern's ink
  written by `with_factors(nominal, ...)`.
- `fit(observed, bound, population, generations, seed, observe, limits)`: differential evolution (`scipy.optimize`,
  one generation's members replayed together) on the log factors, each within ±log(1 + `bound`) or, with `limits`,
  within its own (low, high) factor range in the order of `MISMATCH_FIELDS`, from a population that includes the
  nominal brush; minimises `mismatch(observe(mask), observed)`, the cells where the two readings differ
  over the observed reading's inked cells. `observe` maps (N, H, W) inks to (N, K) bool readings (e.g.
  `PatternCamera.read`); None: the ink itself. Returns `Identification`: the factors by field, the mismatch, the
  replays made, the best mismatch per generation, the seconds.
- `close()`: stops the workers.
"""

import math
import multiprocessing as mp
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection

import numpy as np
from scipy.optimize import differential_evolution

from ur3_draw.brush_learning.brush_mismatch import MISMATCH_FIELDS, with_factors
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.config.brush_config import BrushConfig

CANVAS_MM: float = 100.0


def mismatch(mask: np.ndarray, observed: np.ndarray) -> float:
    return float((mask ^ observed).sum() / max(int(observed.sum()), 1))


def _replay(config: BrushConfig, rows: np.ndarray) -> np.ndarray:
    stepper = BrushStepper(config, CANVAS_MM)
    stepper.reset(rows[0])
    for t in range(len(rows) - 1):
        stepper.step(rows[t + 1] - stepper.pose())
    return stepper.mask() > 0


def _worker(conn: Connection, nominal: BrushConfig, rows: np.ndarray) -> None:
    conn.send("ready")
    while True:
        job = conn.recv()
        if job is None:
            break
        out = []
        for factors in job:
            config = with_factors(nominal, dict(zip(MISMATCH_FIELDS, (float(f) for f in factors))))
            out.append(np.packbits(_replay(config, rows)))
        conn.send(out)
    conn.close()


@dataclass(frozen=True)
class Identification:
    factors: dict[str, float]
    mismatch: float
    replays: int
    history: list[float]
    seconds: float


class BrushIdentifier:
    def __init__(self, nominal: BrushConfig, rows: np.ndarray, workers: int) -> None:
        self.nominal = nominal
        self.rows = rows
        side = int(round(CANVAS_MM / 1000.0 * nominal.paper_px_per_m))
        self.shape = (side, side)
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[mp.process.BaseProcess] = []
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, nominal, rows), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        for c in self.conns:
            if c.recv() != "ready":
                raise RuntimeError("an identification worker failed to start")

    def masks(self, factors: np.ndarray) -> np.ndarray:
        factors = np.atleast_2d(np.asarray(factors, dtype=np.float64))
        n = len(self.conns)
        parts = [factors[i::n] for i in range(n)]
        for c, part in zip(self.conns, parts):
            c.send(list(part))
        results = [c.recv() for c in self.conns]
        size = self.shape[0] * self.shape[1]
        out = np.zeros((len(factors),) + self.shape, dtype=bool)
        for i, res in enumerate(results):
            for j, packed in enumerate(res):
                out[i + j * n] = np.unpackbits(packed)[:size].reshape(self.shape).astype(bool)
        return out

    def fit(self, observed: np.ndarray, bound: float, population: int, generations: int, seed: int,
            observe: Callable[[np.ndarray], np.ndarray] | None = None,
            limits: tuple[tuple[float, float], ...] | None = None) -> Identification:
        dim = len(MISMATCH_FIELDS)
        limit = math.log(1.0 + bound)
        box = [(-limit, limit)] * dim if limits is None else [(math.log(lo), math.log(hi)) for lo, hi in limits]
        history: list[float] = []
        replays = 0

        def objective(z: np.ndarray) -> np.ndarray:  # (dim, N) -> (N,)
            nonlocal replays
            masks = self.masks(np.exp(z.T))
            replays += len(masks)
            readings = masks if observe is None else observe(masks)
            return np.array([mismatch(m, observed) for m in readings])

        rng = np.random.default_rng(seed)
        low, high = np.array(box).T
        init = rng.uniform(low, high, (population * dim, dim))
        init[0] = 0.0
        t0 = time.time()
        result = differential_evolution(objective, box, init=init, maxiter=generations,
                                        vectorized=True, updating="deferred", polish=False, seed=seed, tol=0.0,
                                        callback=lambda intermediate_result: history.append(
                                            float(intermediate_result.fun)))
        factors = {name: float(math.exp(v)) for name, v in zip(MISMATCH_FIELDS, result.x)}
        return Identification(factors=factors, mismatch=float(result.fun), replays=replays, history=history,
                              seconds=time.time() - t0)

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=10)
