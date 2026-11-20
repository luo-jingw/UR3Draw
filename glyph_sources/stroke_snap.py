"""Translation of a mapped template stroke onto the target ink.

Works in target raster pixels (x = column, y = row). The stroke's median is resampled every `spacing_px`; among the
integer translations t with |t_x|, |t_y| <= radius_px the snapper picks the one that minimises
    mean_k O(m_k + t) + penalty_per_px2 * |t|^2,
with O the distance to the target ink (0 inside the ink). A median already inside the ink keeps t = 0.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from glyph_sources.polyline import Polyline


@dataclass(frozen=True)
class StrokeSnapConfig:
    radius_px: int
    spacing_px: float
    penalty_per_px2: float


class StrokeSnapper:
    def __init__(self, config: StrokeSnapConfig) -> None:
        self.config = config
        r = np.arange(-config.radius_px, config.radius_px + 1, dtype=float)
        dx, dy = np.meshgrid(r, r)
        self._shifts = np.stack([dx.ravel(), dy.ravel()], axis=1)          # (S, 2)
        self._penalty = config.penalty_per_px2 * np.sum(self._shifts ** 2, axis=1)

    def shift(self, median_px: np.ndarray, outside_distance: np.ndarray) -> np.ndarray:
        """(2,) translation in px for median_px (M, 2), with outside_distance (H, W) the distance to the ink."""
        points = Polyline.resample(median_px, self.config.spacing_px)
        moved = points[None, :, :] + self._shifts[:, None, :]              # (S, K, 2)
        distance = map_coordinates(outside_distance, np.stack([moved[..., 1], moved[..., 0]]), order=1,
                                   mode="nearest")
        cost = distance.mean(axis=1) + self._penalty
        return self._shifts[int(np.argmin(cost))]
