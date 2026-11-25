"""Skeleton strokes of any glyph image as a stroke-segmented `Glyph` (outline and median per stroke, em box), so that
the glyph planner can plan it.

`SkeletonGlyph(em_mm, origin_mm, px_per_mm).glyph(name, mask)`: `SkeletonStrokes.decompose` on the canvas raster;
each stroke's outline is the longest contour of its region (`skimage.measure.find_contours` at level 0.5 on the
region padded by one pixel; contour coordinates are pixel indices, a pixel centre at index i lies at (i + 0.5) / px
per mm), its median the smoothed skeleton centreline; both mapped to the em box, em = (canvas mm - `origin_mm`) /
`em_mm`. Strokes whose region has no contour of at least 3 points are dropped.
"""

import numpy as np
from skimage.measure import find_contours

from glyph_sources.glyph import Glyph, GlyphStroke
from ur3_draw.brush_learning.skeleton_strokes import SkeletonSettings, SkeletonStrokes

SKELETON_FONT: str = "skeleton"


class SkeletonGlyph:
    def __init__(self, em_mm: float, origin_mm: float, px_per_mm: float) -> None:
        self.em_mm = em_mm
        self.origin_mm = origin_mm
        self.px_per_mm = px_per_mm
        self.skeleton = SkeletonStrokes(SkeletonSettings())

    def _em(self, mm: np.ndarray) -> np.ndarray:
        return (np.asarray(mm, dtype=float) - self.origin_mm) / self.em_mm

    def glyph(self, name: str, mask: np.ndarray) -> Glyph:
        strokes = []
        for s in self.skeleton.decompose(mask, self.px_per_mm):
            contours = find_contours(np.pad(s.region, 1).astype(float), 0.5)
            if not contours:
                continue
            ring = max(contours, key=len) - 1.0  # undo the padding
            if len(ring) < 3:
                continue
            outline_mm = (ring[:, ::-1] + 0.5) / self.px_per_mm  # (row, col) -> (x, y) mm
            strokes.append(GlyphStroke(outline=self._em(outline_mm[:-1]), median=self._em(s.centreline_mm)))
        return Glyph(char=name, font=SKELETON_FONT, strokes=tuple(strokes))
