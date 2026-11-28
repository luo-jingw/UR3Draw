"""Batched brush steppers for RL on the plan residual: `workers` processes, each running `envs_per_worker` glyph
episodes in its own `BrushStepper`, exchanging observations and actions through shared memory.

An episode writes one planned glyph (`PlannedGlyph`, drawn uniformly from the worker's shard of the pool): reset at the
plan's first row, then one control step per row until the last (as `PlanRollout`). Before each step the env exposes
(`PoolObservation`): the plan vector (`plan_observation.plan_vector`), the ink and target patches around the handle
(`patch_window`, uint8 = value * 255), the ink and the target over the em box (`velocity_field.em_grid`, uint8), the
progress t / (T - 1) and the plan's next row. `step(actions)` applies one 6-axis action per env; the reward of a step
is (new ink inside the target - `overdraw` * new ink outside) / max(target area, `min_area_px`) in canvas pixels, so
an episode's rewards add up to recall - overdraw * (ink outside) / target area. An env whose episode ends reports its
final IoU (`ink_score`) and starts the next glyph at once (its next observation is the new episode's first).
"""

import multiprocessing as mp
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.ink_score import ink_score
from ur3_draw.brush_learning.patch_window import PATCH_PX, crop, pooled, window_origin
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM, plan_lookahead, plan_vector
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.velocity_field import FIELD_GRID, em_grid
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class PoolSettings:
    workers: int = 24
    envs_per_worker: int = 8
    overdraw: float = 1.0
    min_area_px: float = 800.0
    canvas_mm: float = 100.0
    origin_mm: float = 15.0
    em_mm: float = 70.0
    seed: int = 0


@dataclass(frozen=True)
class PoolObservation:
    vector: np.ndarray  # (E, PLAN_VECTOR_DIM) float32
    patches: np.ndarray  # (E, 2, PATCH_PX, PATCH_PX) uint8: ink, target
    em: np.ndarray  # (E, 2, FIELD_GRID, FIELD_GRID) uint8: ink, target over the em box
    progress: np.ndarray  # (E,) float32


@dataclass(frozen=True)
class PoolStep:
    reward: np.ndarray  # (E,) float32
    done: np.ndarray  # (E,) bool
    iou: np.ndarray  # (E,) float32, final IoU where done, NaN elsewhere


class _Layout:
    """Named float32 / uint8 arrays over shared-memory blocks, one row per env."""

    SPECS: dict[str, tuple[tuple[int, ...], type]] = {
        "vector": ((PLAN_VECTOR_DIM,), np.float32), "patches": ((2, PATCH_PX, PATCH_PX), np.uint8),
        "em": ((2, FIELD_GRID, FIELD_GRID), np.uint8), "progress": ((), np.float32),
        "action": ((POSE6_DIM,), np.float32),
        "reward": ((), np.float32), "done": ((), np.uint8), "iou": ((), np.float32)}

    def __init__(self, envs: int, names: dict[str, str] | None = None) -> None:
        self.blocks: dict[str, shared_memory.SharedMemory] = {}
        self.arrays: dict[str, np.ndarray] = {}
        for key, (shape, dtype) in self.SPECS.items():
            size = int(np.prod((envs, *shape))) * np.dtype(dtype).itemsize
            block = (shared_memory.SharedMemory(create=True, size=size) if names is None
                     else shared_memory.SharedMemory(name=names[key]))
            self.blocks[key] = block
            self.arrays[key] = np.ndarray((envs, *shape), dtype=dtype, buffer=block.buf)

    def names(self) -> dict[str, str]:
        return {k: b.name for k, b in self.blocks.items()}

    def close(self, unlink: bool) -> None:
        self.arrays.clear()
        for b in self.blocks.values():
            b.close()
            if unlink:
                b.unlink()


class _Env:
    def __init__(self, stepper: BrushStepper, glyphs: list[PlannedGlyph], settings: PoolSettings,
                 rng: np.random.Generator) -> None:
        self.st = stepper
        self.glyphs = glyphs
        self.s = settings
        self.rng = rng
        self.targets = [pooled(g.target, stepper.px_per_mm) for g in glyphs]
        self.target_em = [np.round(em_grid(g.target, stepper.px_per_mm, settings.origin_mm, settings.em_mm) * 255.0
                                   ).astype(np.uint8) for g in glyphs]
        self.start()

    def start(self) -> None:
        self.g = int(self.rng.integers(len(self.glyphs)))
        self.planned = self.glyphs[self.g]
        self.t = 0
        self.previous = np.zeros(POSE6_DIM)
        self.st.reset(self.planned.rows[0])
        self.area = max(float(self.planned.target.sum()), self.s.min_area_px)
        self.inside = 0.0
        self.outside = 0.0

    def observe(self, i: int, a: dict[str, np.ndarray]) -> None:
        st = self.st
        pose = st.pose()
        mask = st.mask() > 0
        origin = window_origin(pose[:2])
        a["vector"][i] = plan_vector(st.state_vector(), self.previous,
                                     plan_lookahead(self.planned.rows, self.t, pose, st.max_depth_mm))
        a["patches"][i, 0] = np.round(crop(pooled(mask, st.px_per_mm), origin) * 255.0)
        a["patches"][i, 1] = np.round(crop(self.targets[self.g], origin) * 255.0)
        a["em"][i, 0] = np.round(em_grid(mask, st.px_per_mm, self.s.origin_mm, self.s.em_mm) * 255.0)
        a["em"][i, 1] = self.target_em[self.g]
        a["progress"][i] = self.t / max(len(self.planned.rows) - 1, 1)

    def step(self, action: np.ndarray) -> tuple[float, bool, float]:
        st = self.st
        st.step(np.asarray(action, dtype=float))
        self.previous = np.asarray(action, dtype=float)
        self.t += 1
        mask = st.mask() > 0
        target = self.planned.target
        inside = float((mask & target).sum())
        outside = float(mask.sum()) - inside
        reward = ((inside - self.inside) - self.s.overdraw * (outside - self.outside)) / self.area
        self.inside, self.outside = inside, outside
        if self.t >= len(self.planned.rows) - 1:
            iou = ink_score(mask, target).iou
            self.start()
            return reward, True, iou
        return reward, False, float("nan")


def _worker(index: int, conn: Connection, names: dict[str, str], envs: int, glyphs: list[PlannedGlyph],
            brush_path: Path, settings: PoolSettings) -> None:
    layout = _Layout(settings.workers * settings.envs_per_worker, names)
    a = layout.arrays
    brush = BrushConfig.load(brush_path)
    rng = np.random.default_rng([settings.seed, index])
    lo = index * settings.envs_per_worker
    pool = [_Env(BrushStepper(brush, settings.canvas_mm), glyphs, settings, rng) for _ in range(envs)]
    for k, env in enumerate(pool):
        env.observe(lo + k, a)
    conn.send("ready")
    while True:
        command = conn.recv()
        if command == "step":
            for k, env in enumerate(pool):
                reward, done, iou = env.step(a["action"][lo + k])
                a["reward"][lo + k] = reward
                a["done"][lo + k] = done
                a["iou"][lo + k] = iou
                env.observe(lo + k, a)
            conn.send("done")
        elif command == "close":
            break
    layout.close(unlink=False)
    conn.close()


class StepperPool:
    def __init__(self, glyphs: list[PlannedGlyph], brush_path: Path, settings: PoolSettings) -> None:
        self.s = settings
        self.envs = settings.workers * settings.envs_per_worker
        self.layout = _Layout(self.envs)
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[mp.process.BaseProcess] = []
        order = np.random.default_rng(settings.seed).permutation(len(glyphs))
        for w in range(settings.workers):
            shard = [glyphs[int(i)] for i in order[w::settings.workers]] or [glyphs[w % len(glyphs)]]
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(w, child, self.layout.names(), settings.envs_per_worker, shard,
                                                     brush_path, settings), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        for c in self.conns:
            if c.recv() != "ready":
                raise RuntimeError("a stepper worker failed to start")

    def observation(self) -> PoolObservation:
        a = self.layout.arrays
        return PoolObservation(vector=a["vector"].copy(), patches=a["patches"].copy(), em=a["em"].copy(),
                               progress=a["progress"].copy())

    def step(self, actions: np.ndarray) -> PoolStep:
        a = self.layout.arrays
        a["action"][:] = np.asarray(actions, dtype=np.float32)
        for c in self.conns:
            c.send("step")
        for c in self.conns:
            if c.recv() != "done":
                raise RuntimeError("a stepper worker failed")
        return PoolStep(reward=a["reward"].copy(), done=a["done"].astype(bool), iou=a["iou"].copy())

    def close(self) -> None:
        for c in self.conns:
            c.send("close")
        for p in self.procs:
            p.join(timeout=10)
        self.layout.close(unlink=True)
