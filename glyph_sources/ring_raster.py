"""Rasterisation of closed rings in the em box with the nonzero winding rule.

The raster has `size` x `size` pixels over the em box [0, 1]^2; pixel (row i, column j) has its centre at
em ((j + 0.5) / size, (i + 0.5) / size), so rows run along y (down) and columns along x. A pixel is inside when the
winding number of the rings around its centre is nonzero. Pixel coordinates of an em point p are p * size - 0.5.
"""

from collections.abc import Sequence

import numpy as np


class RingRasterizer:
    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        self.size = size

    def mask(self, rings: Sequence[np.ndarray]) -> np.ndarray:
        """(size, size) bool mask of the nonzero-winding fill of `rings` (each (N, 2), em box)."""
        n = self.size
        if len(rings) == 0:
            return np.zeros((n, n), dtype=bool)
        starts = np.concatenate([np.asarray(r, dtype=float) for r in rings], axis=0) * n
        ends = np.concatenate([np.roll(np.asarray(r, dtype=float), -1, axis=0) for r in rings], axis=0) * n
        y0, y1 = starts[:, 1], ends[:, 1]
        moving = y0 != y1
        starts, ends, y0, y1 = starts[moving], ends[moving], y0[moving], y1[moving]
        direction = np.where(y1 > y0, 1.0, -1.0)
        low, high = np.minimum(y0, y1), np.maximum(y0, y1)
        # Rows whose centre i + 0.5 lies in [low, high).
        row_start = np.clip(np.ceil(low - 0.5), 0, n).astype(np.int64)
        row_end = np.clip(np.ceil(high - 0.5), 0, n).astype(np.int64)
        counts = row_end - row_start
        total = int(counts.sum())
        if total == 0:
            return np.zeros((n, n), dtype=bool)
        edge = np.repeat(np.arange(len(counts)), counts)
        offsets = np.cumsum(counts) - counts
        rows = row_start[edge] + (np.arange(total) - offsets[edge])
        yc = rows + 0.5
        t = (yc - y0[edge]) / (y1[edge] - y0[edge])
        x = starts[edge, 0] + t * (ends[edge, 0] - starts[edge, 0])
        # Crossing at x counts for every pixel centre j + 0.5 >= x.
        cols = np.clip(np.ceil(x - 0.5), 0, n).astype(np.int64)
        winding = np.bincount(rows * (n + 1) + cols, weights=direction[edge], minlength=n * (n + 1))
        winding = np.cumsum(winding.reshape(n, n + 1), axis=1)[:, :n]
        return np.abs(winding) > 0.5
