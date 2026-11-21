"""Graphite on the paper in world coordinates: graphite units per raster pixel, rows along world +x, columns along
world +y, on the grid of `PaperRaster`.

The raster has round(size_x * px_per_m) rows and round(size_y * px_per_m) columns and covers the rectangle exactly:
pixel (i, j) is the cell [x0 + i / sx, x0 + (i + 1) / sx) x [y0 + j / sy, y0 + (j + 1) / sy), (x0, y0) the corner with
the smallest x and y and (sx, sy) = shape / size (px per m). `world_to_px` returns continuous (row, column)
coordinates in which pixel (i, j) has its centre at (i + 0.5, j + 0.5).

`deposit(centre_xy, force, slide)` adds `wear_coefficient` * force * max(slide, `min_slide`) graphite units
(`PencilConfig`), spread evenly over the n pixels whose centres lie within `tip_radius` of `centre_xy` (distance in
metres, boundary included): each gains 1 / n of the deposit. n counts the disc's pixels off the paper as well, and
their share is not recorded, so a deposit at the paper edge loses the part beyond it. It returns the (rows, columns)
slices of the on-paper pixels it touched (empty slices when none).

Darkness of a pixel with g units: D = `max_darkness` * (1 - exp(-g / `saturation_graphite`)), float32 in
[0, `max_darkness`] (0 paper, 1 black); `tone_uint8` is round(255 * D) (half to even). `tone` and `tone_uint8` read a
window of rows and columns (the whole raster by default) and change nothing.

`GraphiteCanvas` owns the graphite field (float64); `deposit` is its only writer and `reset` clears it.
"""

import numpy as np

from ur3_draw.config.pencil_config import PencilConfig

WHOLE: slice = slice(None)
UINT8_MAX: float = 255.0


class GraphiteCanvas:
    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float, config: PencilConfig) -> None:
        """`centre_xy`, `size_xy`: (2,) world m."""
        size = np.asarray(size_xy, dtype=float).reshape(2)
        shape = (int(round(size[0] * px_per_m)), int(round(size[1] * px_per_m)))
        if min(shape) < 1:
            raise ValueError(f"graphite raster of shape {shape}")
        self._config = config
        self._origin = np.asarray(centre_xy, dtype=float).reshape(2) - size / 2.0
        self._scale = np.array(shape, dtype=float) / size
        self._graphite = np.zeros(shape, dtype=np.float64)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows along world +x, columns along world +y)."""
        rows, cols = self._graphite.shape
        return rows, cols

    def reset(self) -> None:
        self._graphite[:] = 0.0

    def deposit(self, centre_xy: np.ndarray, force: float, slide: float) -> tuple[slice, slice]:
        """Deposit of the tip at `centre_xy` (2,) world m with normal force `force` (N) after sliding `slide` (m)."""
        config = self._config
        p = self.world_to_px(np.asarray(centre_xy, dtype=float).reshape(2))
        reach = config.tip_radius * self._scale  # px along rows and columns
        i0 = int(np.ceil(p[0] - reach[0] - 0.5))
        i1 = int(np.floor(p[0] + reach[0] - 0.5))
        j0 = int(np.ceil(p[1] - reach[1] - 0.5))
        j1 = int(np.floor(p[1] + reach[1] - 0.5))
        if i1 < i0 or j1 < j0:
            return slice(0, 0), slice(0, 0)
        dx = (np.arange(i0, i1 + 1, dtype=float) + 0.5 - p[0]) / self._scale[0]  # m
        dy = (np.arange(j0, j1 + 1, dtype=float) + 0.5 - p[1]) / self._scale[1]
        inside = dx[:, None] ** 2 + dy[None, :] ** 2 <= config.tip_radius ** 2
        count = int(np.count_nonzero(inside))
        if count == 0:
            return slice(0, 0), slice(0, 0)
        share = config.wear_coefficient * force * max(slide, config.min_slide) / count
        rows, cols = self._graphite.shape
        r0, r1 = max(i0, 0), min(i1 + 1, rows)
        c0, c1 = max(j0, 0), min(j1 + 1, cols)
        if r1 <= r0 or c1 <= c0:
            return slice(0, 0), slice(0, 0)
        window = inside[r0 - i0:r1 - i0, c0 - j0:c1 - j0]
        self._graphite[r0:r1, c0:c1][window] += share
        return slice(r0, r1), slice(c0, c1)

    def tone(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray:
        """Darkness of the window, float32 in [0, `max_darkness`]."""
        config = self._config
        g = self._graphite[rows, cols]
        return (config.max_darkness * -np.expm1(-g / config.saturation_graphite)).astype(np.float32)

    def tone_uint8(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray:
        """round(255 * darkness) of the window, uint8."""
        return np.rint(UINT8_MAX * self.tone(rows, cols)).astype(np.uint8)

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        """(2,) or (N, 2) world m -> continuous (row, column); pixel (i, j) has its centre at (i + 0.5, j + 0.5)."""
        return (np.asarray(xy, dtype=float) - self._origin) * self._scale
