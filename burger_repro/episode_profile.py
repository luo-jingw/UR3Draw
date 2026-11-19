"""Profile of one pen-tip target sequence: length, pen-down share, z levels, step lengths, pen-down extent."""

from dataclasses import dataclass

import numpy as np
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD

from burger_repro.target_sequence import TargetSequence

Z_LEVEL_BIN: float = 1e-4  # m
Z_LEVEL_COUNT: int = 5


@dataclass(frozen=True)
class EpisodeProfile:
    steps: int
    pen_down_fraction: float  # targets z < 0.035 (BURGER TOUCH_Z_THRESHOLD)
    z_levels: tuple[float, ...]  # most frequent target z values, 0.1 mm bins, up to 5
    step_length_p50: float
    step_length_p95: float
    step_length_max: float
    pen_down_xy_min: tuple[float, float]
    pen_down_xy_max: tuple[float, float]
    start: tuple[float, float, float]
    end: tuple[float, float, float]


class EpisodeProfiler:
    def profile(self, sequence: TargetSequence) -> EpisodeProfile:
        targets = sequence.targets
        if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) < 2:
            raise ValueError(f"{sequence.source}: targets {targets.shape}, need (T >= 2, 3)")
        down = targets[:, 2] < TOUCH_Z_THRESHOLD
        if not down.any():
            raise ValueError(f"{sequence.source}: no pen-down target (z < {TOUCH_Z_THRESHOLD})")
        bins, counts = np.unique(np.round(targets[:, 2] / Z_LEVEL_BIN).astype(np.int64), return_counts=True)
        order = np.lexsort((bins, -counts))[:Z_LEVEL_COUNT]  # most frequent first, then lowest z
        steps = np.linalg.norm(np.diff(targets, axis=0), axis=1)
        down_xy = targets[down, :2]
        x0, y0 = down_xy.min(axis=0)
        x1, y1 = down_xy.max(axis=0)
        sx, sy, sz = targets[0]
        ex, ey, ez = targets[-1]
        return EpisodeProfile(
            steps=len(targets),
            pen_down_fraction=float(down.mean()),
            z_levels=tuple(float(bins[i] * Z_LEVEL_BIN) for i in order),
            step_length_p50=float(np.percentile(steps, 50)),
            step_length_p95=float(np.percentile(steps, 95)),
            step_length_max=float(steps.max()),
            pen_down_xy_min=(float(x0), float(y0)),
            pen_down_xy_max=(float(x1), float(y1)),
            start=(float(sx), float(sy), float(sz)),
            end=(float(ex), float(ey), float(ez)),
        )
