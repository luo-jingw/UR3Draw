"""Ink measures of a drawing in the plane of the paper.

- Coverage (BURGER's `ink_coverage`): the fraction of target points with at least one ink dot within `radius`
  (distance <= radius). Without targets the coverage is 0, as in BURGER.
- Chamfer distance: the symmetric mean nearest-neighbour distance between two point sets,
  (mean over a of min over b |a - b| + mean over b of min over a |a - b|) / 2, in the unit of the points.
"""

import numpy as np
from scipy.spatial import cKDTree


class InkMetrics:
    @staticmethod
    def coverage(target_xy: np.ndarray, ink_xy: np.ndarray, radius: float) -> float:
        """target_xy (N, 2), ink_xy (M, 2), radius in the same unit."""
        targets = InkMetrics._points(target_xy, "target_xy")
        ink = InkMetrics._points(ink_xy, "ink_xy")
        if len(targets) == 0 or len(ink) == 0:
            return 0.0
        distance, _ = cKDTree(ink).query(targets, k=1)
        return float(np.mean(distance <= radius))

    @staticmethod
    def chamfer(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
        """a_xy (N, 2), b_xy (M, 2), both nonempty."""
        a = InkMetrics._points(a_xy, "a_xy")
        b = InkMetrics._points(b_xy, "b_xy")
        if len(a) == 0 or len(b) == 0:
            raise ValueError(f"chamfer needs two nonempty point sets, got {len(a)} and {len(b)} points")
        a_to_b, _ = cKDTree(b).query(a, k=1)
        b_to_a, _ = cKDTree(a).query(b, k=1)
        return float(0.5 * (a_to_b.mean() + b_to_a.mean()))

    @staticmethod
    def _points(p: np.ndarray, name: str) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError(f"{name} has shape {p.shape}, expected (N, 2)")
        return p
