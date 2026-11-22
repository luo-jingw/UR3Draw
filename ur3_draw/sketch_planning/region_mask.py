"""Binary morphology of hatch regions with disks, edge-padded so that the image border continues a region instead of
cutting it.

- `RegionMask.disk(radius_px)`: (2r + 1, 2r + 1) bool, r = floor(radius_px), the pixels within `radius_px` of the
  centre (a single pixel for radius < 1).
- `RegionMask.open(mask, radius_px)` / `close(mask, radius_px)`: `scipy.ndimage.binary_opening` / `binary_closing`
  with that disk on the mask padded by edge replication (r + 1 px) and cropped back; radius < 1 returns the mask.
  Opening removes parts narrower than about 2 radius_px; closing fills holes narrower than about 2 radius_px.
"""

from collections.abc import Callable

import numpy as np
from scipy import ndimage


class RegionMask:
    @staticmethod
    def disk(radius_px: float) -> np.ndarray:
        r = max(0, int(np.floor(radius_px)))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        return x * x + y * y <= max(radius_px, 0.0) ** 2 + 1e-9

    @staticmethod
    def open(mask: np.ndarray, radius_px: float) -> np.ndarray:
        return RegionMask._padded(mask, radius_px, ndimage.binary_opening)

    @staticmethod
    def close(mask: np.ndarray, radius_px: float) -> np.ndarray:
        return RegionMask._padded(mask, radius_px, ndimage.binary_closing)

    @staticmethod
    def _padded(mask: np.ndarray, radius_px: float, operation: Callable[..., np.ndarray]) -> np.ndarray:
        region = np.asarray(mask, dtype=bool)
        structure = RegionMask.disk(radius_px)
        if structure.size <= 1:
            return region.copy()
        pad = structure.shape[0] // 2 + 1
        padded = np.pad(region, pad, mode="edge")
        return operation(padded, structure=structure)[pad:-pad, pad:-pad]
