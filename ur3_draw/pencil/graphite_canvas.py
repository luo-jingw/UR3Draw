"""Graphite on the paper in world coordinates: graphite units per raster pixel, rows along world +x, columns along
world +y, on the grid of `PaperRaster`.

The raster has round(size_x * px_per_m) rows and round(size_y * px_per_m) columns and covers the rectangle exactly:
pixel (i, j) is the cell [x0 + i / sx, x0 + (i + 1) / sx) x [y0 + j / sy, y0 + (j + 1) / sy), (x0, y0) the corner with
the smallest x and y and (sx, sy) = shape / size (px per m). `world_to_px` returns continuous (row, column)
coordinates in which pixel (i, j) has its centre at (i + 0.5, j + 0.5).

`deposit(centre_xy, force, slide, grade, radius)` -> `Deposit`: the tip of a pencil of `grade` (`PencilGrade`) with
contact radius `radius` (m) adds G = `grade.wear_coefficient` * force * max(slide, `min_slide`) graphite units, spread
evenly over the n pixels whose centres lie within `radius` of `centre_xy` (distance in metres, boundary included):
each gains G / n. n counts the disc's pixels off the paper as well, and their share is not recorded, so a deposit at
the paper edge loses the part beyond it. `Deposit` holds the (rows, columns) slices of the on-paper pixels it touched
(empty slices when none) and G (0 when no pixel centre lies within the disc), the graphite that left the pencil.
`grade.saturation_graphite` must equal the canvas config's (`ValueError`).

Each pixel also holds its darkness limit M, `max_darkness` of the canvas config at the start: a deposit of g' units
of a grade with limit m on a pixel holding g units moves M to M + (m - M) g' / (g + g'), the graphite-weighted mean of
the grades' limits, so graphite of one grade keeps M exactly. Darkness of a pixel: D = M (1 - exp(-g /
`saturation_graphite`)), float32 in [0, M] (0 paper, 1 black); `tone_uint8` is round(255 * D) (half to even). `tone`
and `tone_uint8` read a window of rows and columns (the whole raster by default) and change nothing.

`GraphiteCanvas` owns the graphite field and the limits (float64); `deposit` is their only writer and `reset` clears
them.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade

WHOLE: slice = slice(None)
UINT8_MAX: float = 255.0
EMPTY: tuple[slice, slice] = (slice(0, 0), slice(0, 0))


@dataclass(frozen=True)
class Deposit:
    rows: slice
    cols: slice
    graphite: float  # units that left the pencil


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
        self._limit = np.full(shape, config.max_darkness, dtype=np.float64)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows along world +x, columns along world +y)."""
        rows, cols = self._graphite.shape
        return rows, cols

    def reset(self) -> None:
        self._graphite[:] = 0.0
        self._limit[:] = self._config.max_darkness

    def deposit(self, centre_xy: np.ndarray, force: float, slide: float, grade: PencilGrade,
                radius: float) -> Deposit:
        """Deposit of a tip of `grade` and contact radius `radius` (m) at `centre_xy` (2,) world m with normal force
        `force` (N) after sliding `slide` (m)."""
        config = self._config
        if grade.saturation_graphite != config.saturation_graphite:
            raise ValueError(f"grade {grade.name} saturation {grade.saturation_graphite}, canvas "
                             f"{config.saturation_graphite}")
        p = self.world_to_px(np.asarray(centre_xy, dtype=float).reshape(2))
        reach = radius * self._scale  # px along rows and columns
        i0 = int(np.ceil(p[0] - reach[0] - 0.5))
        i1 = int(np.floor(p[0] + reach[0] - 0.5))
        j0 = int(np.ceil(p[1] - reach[1] - 0.5))
        j1 = int(np.floor(p[1] + reach[1] - 0.5))
        if i1 < i0 or j1 < j0:
            return Deposit(*EMPTY, 0.0)
        dx = (np.arange(i0, i1 + 1, dtype=float) + 0.5 - p[0]) / self._scale[0]  # m
        dy = (np.arange(j0, j1 + 1, dtype=float) + 0.5 - p[1]) / self._scale[1]
        inside = dx[:, None] ** 2 + dy[None, :] ** 2 <= radius ** 2
        count = int(np.count_nonzero(inside))
        if count == 0:
            return Deposit(*EMPTY, 0.0)
        total = grade.wear_coefficient * force * max(slide, config.min_slide)
        if total <= 0.0:
            return Deposit(*EMPTY, 0.0)
        share = total / count
        rows, cols = self._graphite.shape
        r0, r1 = max(i0, 0), min(i1 + 1, rows)
        c0, c1 = max(j0, 0), min(j1 + 1, cols)
        if r1 <= r0 or c1 <= c0:
            return Deposit(*EMPTY, total)
        window = inside[r0 - i0:r1 - i0, c0 - j0:c1 - j0]
        held = self._graphite[r0:r1, c0:c1][window]
        limit = self._limit[r0:r1, c0:c1][window]
        self._limit[r0:r1, c0:c1][window] = limit + (grade.max_darkness - limit) * share / (held + share)
        self._graphite[r0:r1, c0:c1][window] = held + share
        return Deposit(slice(r0, r1), slice(c0, c1), total)

    def tone(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray:
        """Darkness of the window, float32 in [0, `max_darkness`]."""
        g = self._graphite[rows, cols]
        return (self._limit[rows, cols] * -np.expm1(-g / self._config.saturation_graphite)).astype(np.float32)

    def tone_uint8(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray:
        """round(255 * darkness) of the window, uint8."""
        return np.rint(UINT8_MAX * self.tone(rows, cols)).astype(np.uint8)

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        """(2,) or (N, 2) world m -> continuous (row, column); pixel (i, j) has its centre at (i + 0.5, j + 0.5)."""
        return (np.asarray(xy, dtype=float) - self._origin) * self._scale
