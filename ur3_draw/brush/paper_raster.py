"""Paper ink mask in world coordinates: a raster over the paper rectangle, rows along world +x, columns along world +y.

The raster has round(size_x * px_per_m) rows and round(size_y * px_per_m) columns and covers the rectangle exactly:
pixel (i, j) is the cell [x0 + i / sx, x0 + (i + 1) / sx) x [y0 + j / sy, y0 + (j + 1) / sy), where (x0, y0) is the
corner with the smallest x and y and (sx, sy) = shape / size (px per m; equal to `px_per_m` when size * px_per_m is
an integer). `world_to_px` returns continuous (row, column) coordinates in which pixel (i, j) has its centre at
(i + 0.5, j + 0.5); `px_to_world` is its inverse.

`stamp` inks every pixel whose centre lies inside a convex polygon (boundary included). Ink outside the rectangle is
not recorded. Mask values: 0 paper, `INK` ink. `PaperRaster` owns the mask; `mask` returns a read-only view.
"""

import numpy as np

INK: int = 255


class PaperRaster:
    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float) -> None:
        """`centre_xy`, `size_xy`: (2,) world m."""
        size = np.asarray(size_xy, dtype=float).reshape(2)
        shape = (int(round(size[0] * px_per_m)), int(round(size[1] * px_per_m)))
        if min(shape) < 1:
            raise ValueError(f"paper raster of shape {shape}")
        self._origin = np.asarray(centre_xy, dtype=float).reshape(2) - size / 2.0
        self._scale = np.array(shape, dtype=float) / size
        self._mask = np.zeros(shape, dtype=np.uint8)
        self._view = self._mask.view()
        self._view.flags.writeable = False

    def reset(self) -> None:
        self._mask[:] = 0

    def stamp(self, polygon_xy: np.ndarray) -> None:
        """Inks the pixels whose centres lie inside the convex polygon `polygon_xy` (K, 2), world m, either
        orientation."""
        p = self.world_to_px(np.asarray(polygon_xy, dtype=float))
        rows, cols = self._mask.shape
        i0 = max(0, int(np.ceil(p[:, 0].min() - 0.5)))
        i1 = min(rows - 1, int(np.floor(p[:, 0].max() - 0.5)))
        if i1 < i0:
            return
        centres = np.arange(i0, i1 + 1, dtype=float)[:, None] + 0.5
        a, b = p, np.roll(p, -1, axis=0)
        rise = b[:, 0] - a[:, 0]
        sloped = rise != 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (centres - a[None, :, 0]) / np.where(sloped, rise, 1.0)[None, :]
        crossing = sloped[None, :] & (t >= 0.0) & (t <= 1.0)
        c = a[None, :, 1] + t * (b[:, 1] - a[:, 1])[None, :]
        c_min = np.where(crossing, c, np.inf).min(axis=1)
        c_max = np.where(crossing, c, -np.inf).max(axis=1)
        hit = np.isfinite(c_min)
        if not hit.any():
            return
        j0 = max(0, int(np.ceil(c_min[hit].min() - 0.5)))
        j1 = min(cols - 1, int(np.floor(c_max[hit].max() - 0.5)))
        if j1 < j0:
            return
        col_centres = np.arange(j0, j1 + 1, dtype=float)[None, :] + 0.5
        inside = (col_centres >= c_min[:, None]) & (col_centres <= c_max[:, None])
        self._mask[i0:i1 + 1, j0:j1 + 1][inside] = INK

    def mask(self) -> np.ndarray:
        """(H, W) uint8, rows along world +x, columns along world +y; a read-only view of the raster."""
        return self._view

    def px_to_world(self, px: np.ndarray) -> np.ndarray:
        """(2,) or (N, 2) continuous (row, column) -> world m; the inverse of `world_to_px`."""
        return np.asarray(px, dtype=float) / self._scale + self._origin

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        """(2,) or (N, 2) world m -> continuous (row, column); pixel (i, j) has its centre at (i + 0.5, j + 0.5)."""
        return (np.asarray(xy, dtype=float) - self._origin) * self._scale
