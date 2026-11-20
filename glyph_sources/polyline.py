"""Geometry of polylines and polygons given as (N, 2) arrays."""

import numpy as np


class Polyline:
    @staticmethod
    def length(points: np.ndarray) -> float:
        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

    @staticmethod
    def resample(points: np.ndarray, spacing: float) -> np.ndarray:
        """Points at equal arc-length steps of at most `spacing`, both end points kept; (K, 2) with K >= 2."""
        if spacing <= 0.0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        if len(points) < 2:
            raise ValueError(f"a polyline needs at least 2 points, got {len(points)}")
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(steps)])
        total = float(arc[-1])
        if total == 0.0:
            return np.stack([points[0], points[-1]])
        count = max(2, int(np.ceil(total / spacing)) + 1)
        s = np.linspace(0.0, total, count)
        return np.stack([np.interp(s, arc, points[:, 0]), np.interp(s, arc, points[:, 1])], axis=1)

    @staticmethod
    def polygon_area(polygon: np.ndarray) -> float:
        """Unsigned shoelace area of a closed polygon (last vertex connects to the first)."""
        x, y = polygon[:, 0], polygon[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
