"""The writer's input frame: a normalised glyph mask on the brush-learning canvas.

The canvas is `CANVAS_MM` square at `PX_PER_MM` (the brush raster's resolution); the em box is `EM_MM` square at
`ORIGIN_MM` from the canvas's top-left corner. `MaskNormaliser.normalise(mask)` takes a glyph mask of any size (rows
down) and scales its ink's bounding box so that the longer side fills the em box, centred on the canvas (nearest
sampling of the source mask at the canvas pixel centres). It returns the canvas mask and the map back to the source:
source pixel = (canvas pixel - `offset_px`) / `scale`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

CANVAS_MM: float = 100.0
EM_MM: float = 70.0
ORIGIN_MM: float = 15.0
PX_PER_MM: float = 4.0


@dataclass(frozen=True)
class NormMask:
    mask: np.ndarray  # (side, side) bool canvas raster
    scale: float  # canvas px per source px
    offset_px: np.ndarray  # (2,) canvas (row, col) of the source pixel (0, 0)


class MaskNormaliser:
    def __init__(self) -> None:
        self.side = int(round(CANVAS_MM * PX_PER_MM))
        self.em_px = EM_MM * PX_PER_MM

    def normalise(self, mask: np.ndarray) -> NormMask:
        ink = np.argwhere(mask)
        if len(ink) == 0:
            raise ValueError("empty mask")
        low, high = ink.min(axis=0).astype(float), ink.max(axis=0).astype(float) + 1.0
        scale = self.em_px / float((high - low).max())
        centre_src = (low + high) / 2.0
        offset = np.full(2, self.side / 2.0) - centre_src * scale
        rows, cols = np.indices((self.side, self.side)).astype(float)
        src = np.stack([(rows + 0.5 - offset[0]) / scale - 0.5, (cols + 0.5 - offset[1]) / scale - 0.5])
        out = map_coordinates(mask.astype(np.uint8), src, order=0, mode="constant", cval=0) > 0
        return NormMask(mask=out, scale=scale, offset_px=offset)
