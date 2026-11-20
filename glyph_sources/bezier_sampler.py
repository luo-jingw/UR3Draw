"""Flattening of quadratic and cubic Bezier segments into polyline points.

A segment is split into n = max(1, ceil(L / max_step)) equal parameter steps, where L is the length of its control
polygon (an upper bound of the curve length). The returned points exclude the start point and include the end point,
so consecutive segments concatenate without duplicates.
"""

import math

import numpy as np


class BezierSampler:
    def __init__(self, max_step: float) -> None:
        if max_step <= 0.0:
            raise ValueError(f"max_step must be positive, got {max_step}")
        self.max_step = max_step

    def quadratic(self, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """(n, 2) points after p0 on the quadratic Bezier p0, p1, p2."""
        t = self._parameters(np.stack([p0, p1, p2]))
        u = 1.0 - t
        return (u * u) * p0 + (2.0 * u * t) * p1 + (t * t) * p2

    def cubic(self, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
        """(n, 2) points after p0 on the cubic Bezier p0, p1, p2, p3."""
        t = self._parameters(np.stack([p0, p1, p2, p3]))
        u = 1.0 - t
        return (u ** 3) * p0 + (3.0 * u * u * t) * p1 + (3.0 * u * t * t) * p2 + (t ** 3) * p3

    def _parameters(self, control: np.ndarray) -> np.ndarray:
        length = float(np.sum(np.linalg.norm(np.diff(control, axis=0), axis=1)))
        n = max(1, math.ceil(length / self.max_step))
        return (np.arange(1, n + 1, dtype=float) / n)[:, None]
