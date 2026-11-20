"""Partition of a target glyph's ink into stroke regions, given the template strokes mapped onto it.

Works in target raster pixels. Regions may overlap where strokes cross, as template stroke outlines do.

- Nearest assignment: every ink pixel belongs to the stroke(s) whose mapped template stroke mask is nearest
  (Euclidean distance to the mask, 0 inside); a pixel inside several mapped masks belongs to all of them.
- Tube: the union of discs centred on the stroke's centred median samples, with radius
  min(D(m), tube_cap * median_t D(m_t)), D the ink distance transform. A disc of radius D(m) lies in the ink, so the
  tube adds the full ink width of the stroke along its own direction, which covers crossings for both strokes.
- Region = ink AND (nearest OR tube).
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


class StrokePartitioner:
    def __init__(self, tube_cap: float) -> None:
        self.tube_cap = tube_cap

    def nearest(self, ink: np.ndarray, mapped_masks: np.ndarray) -> np.ndarray:
        """ink (H, W) bool, mapped_masks (S, H, W) bool -> (S, H, W) bool nearest-stroke regions."""
        distance = np.stack([distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf)
                             for mask in mapped_masks])
        closest = distance.min(axis=0)
        return ink[None, :, :] & (distance <= closest[None, :, :])

    def tube(self, median_px: np.ndarray, ink_distance: np.ndarray) -> np.ndarray:
        """(H, W) bool union of discs along median_px (K, 2), radii from ink_distance (H, W)."""
        height, width = ink_distance.shape
        radius = map_coordinates(ink_distance, np.stack([median_px[:, 1], median_px[:, 0]]), order=1,
                                 mode="constant", cval=0.0)
        radius = np.minimum(radius, self.tube_cap * float(np.median(radius)))
        out = np.zeros((height, width), dtype=bool)
        keep = radius > 0.0
        if not np.any(keep):
            return out
        centres, radius = median_px[keep], radius[keep]
        reach = float(radius.max())
        col0 = max(0, int(np.floor(centres[:, 0].min() - reach)))
        col1 = min(width, int(np.ceil(centres[:, 0].max() + reach)) + 1)
        row0 = max(0, int(np.floor(centres[:, 1].min() - reach)))
        row1 = min(height, int(np.ceil(centres[:, 1].max() + reach)) + 1)
        if col0 >= col1 or row0 >= row1:
            return out
        cols, rows = np.meshgrid(np.arange(col0, col1, dtype=float), np.arange(row0, row1, dtype=float))
        pixels = np.stack([cols.ravel(), rows.ravel()], axis=1)
        covered = np.zeros(len(pixels), dtype=bool)
        for start in range(0, len(centres), 64):
            c, r = centres[start:start + 64], radius[start:start + 64]
            d2 = np.sum((pixels[:, None, :] - c[None, :, :]) ** 2, axis=2)
            covered |= np.any(d2 <= (r * r)[None, :], axis=1)
        out[row0:row1, col0:col1] = covered.reshape(rows.shape)
        return out
