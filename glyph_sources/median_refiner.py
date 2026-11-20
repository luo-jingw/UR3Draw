"""Centring of a mapped template median on the target ink of its stroke.

Works in target raster pixel coordinates (x = column, y = row). The median is resampled every `spacing_px`; each
sample moves along its normal by the offset o in [-search_px, search_px] (steps of 0.5 px) that maximises the ink
distance transform at p + o * n among positions inside the stroke's own region. The offsets are then smoothed along
the median (median filter of `median_window` samples, then a Gaussian of `smooth_sigma` samples). A sample whose
normal segment does not meet the stroke region keeps offset 0 before smoothing.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

from glyph_sources.polyline import Polyline

OFFSET_STEP_PX: float = 0.5
CENTRE_PREFERENCE: float = 1e-3   # per pixel of |offset|: breaks distance-transform ties towards the mapped median


@dataclass(frozen=True)
class MedianRefinerConfig:
    spacing_px: float
    search_px: float
    median_window: int
    smooth_sigma: float


class MedianRefiner:
    def __init__(self, config: MedianRefinerConfig) -> None:
        self.config = config
        half = int(round(config.search_px / OFFSET_STEP_PX))
        self._offsets = np.arange(-half, half + 1, dtype=float) * OFFSET_STEP_PX

    def refine(self, median_px: np.ndarray, ink_distance: np.ndarray, region: np.ndarray) -> np.ndarray:
        """median_px (M, 2) mapped median, ink_distance (H, W) distance transform of the ink in px, region (H, W)
        bool stroke region. Returns the centred median (K, 2) in px."""
        cfg = self.config
        points = Polyline.resample(median_px, cfg.spacing_px)
        tangent = np.gradient(points, axis=0)
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        tangent = tangent / np.maximum(norm, 1e-12)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        candidates = points[:, None, :] + self._offsets[None, :, None] * normal[:, None, :]   # (K, O, 2)
        coords = np.stack([candidates[..., 1], candidates[..., 0]])                           # rows, cols
        distance = map_coordinates(ink_distance, coords, order=1, mode="constant", cval=0.0)
        inside = map_coordinates(region.astype(float), coords, order=0, mode="constant", cval=0.0) > 0.5
        score = np.where(inside, distance - CENTRE_PREFERENCE * np.abs(self._offsets)[None, :], -np.inf)
        best = self._offsets[np.argmax(score, axis=1)]
        best = np.where(np.any(inside, axis=1), best, 0.0)
        if len(best) >= cfg.median_window:
            best = median_filter(best, size=cfg.median_window, mode="nearest")
        best = gaussian_filter1d(best, cfg.smooth_sigma, mode="nearest")
        return points + best[:, None] * normal
