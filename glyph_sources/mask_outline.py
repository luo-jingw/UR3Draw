"""Outline polygon of a region mask in the em box.

The region is reduced to its largest 8-connected component and its holes are filled; the boundary is traced with
marching squares at level 0.5 and simplified with Douglas-Peucker at `tolerance_px`. Pixel convention as
`RingRasterizer`: pixel (i, j) has its centre at em ((j + 0.5) / size, (i + 0.5) / size).
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_fill_holes, label
from skimage.measure import approximate_polygon, find_contours

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class MaskOutline:
    component: np.ndarray      # (H, W) bool, the largest component with holes filled
    polygon: np.ndarray        # (N, 2) em closed polygon, N >= 3; empty (0, 2) when the mask is empty
    dropped_px: int            # region pixels outside the largest component


class MaskOutliner:
    def __init__(self, size: int, tolerance_px: float) -> None:
        self.size = size
        self.tolerance_px = tolerance_px

    def outline(self, mask: np.ndarray) -> MaskOutline:
        labels, count = label(mask, structure=EIGHT_CONNECTED)
        if count == 0:
            return MaskOutline(component=np.zeros_like(mask), polygon=np.zeros((0, 2)), dropped_px=0)
        sizes = np.bincount(labels.ravel())[1:]
        component = labels == (int(np.argmax(sizes)) + 1)
        dropped = int(mask.sum() - component.sum())
        component = binary_fill_holes(component)
        padded = np.pad(component.astype(float), 1)
        contours = find_contours(padded, 0.5)
        contour = max(contours, key=len)
        contour = approximate_polygon(contour, self.tolerance_px)
        if len(contour) > 1 and np.allclose(contour[0], contour[-1]):
            contour = contour[:-1]
        # padded (row, col) -> em (x, y)
        polygon = np.stack([(contour[:, 1] - 1.0 + 0.5) / self.size, (contour[:, 0] - 1.0 + 0.5) / self.size], axis=1)
        return MaskOutline(component=component, polygon=polygon, dropped_px=dropped)
