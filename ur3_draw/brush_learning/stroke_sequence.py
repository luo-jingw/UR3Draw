"""The writer's per-stroke input: a glyph's strokes in writing order, each a mask and a direction line, normalised
together into the canvas frame of `norm_mask.py`.

`StrokeSequence.of(outlines, medians, em_mm)` takes each stroke's closed outline and its median in writing direction
(any common 2-D frame, y down) and scales the union of the outlines' bounding box so that its longer side fills the em
box (`em_mm`, by default `EM_MM`), centred on the canvas (`CANVAS_MM`). Each outline is filled (nonzero rule) on the canvas raster at
`PX_PER_MM`; the outlines and medians are mapped to canvas mm. `target` is the union of the stroke masks.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, EM_MM, PX_PER_MM


@dataclass(frozen=True)
class StrokeSequence:
    masks: np.ndarray  # (S, side, side) bool canvas rasters, writing order
    outlines_mm: tuple[np.ndarray, ...]  # (N, 2) canvas mm
    medians_mm: tuple[np.ndarray, ...]  # (M, 2) canvas mm (x, y), writing direction
    target: np.ndarray  # (side, side) bool, the union

    @staticmethod
    def of(outlines: list[np.ndarray], medians: list[np.ndarray], em_mm: float = EM_MM) -> "StrokeSequence":
        points = np.concatenate(outlines, axis=0)
        low, high = points.min(axis=0), points.max(axis=0)
        scale = em_mm / float((high - low).max())
        centre = (low + high) / 2.0

        def to_mm(p: np.ndarray) -> np.ndarray:
            return (p - centre) * scale + CANVAS_MM / 2.0

        side = int(round(CANVAS_MM * PX_PER_MM))
        raster = RingRasterizer(side)
        masks = np.stack([raster.mask([to_mm(o) / CANVAS_MM]) for o in outlines])
        return StrokeSequence(masks=masks, outlines_mm=tuple(to_mm(o) for o in outlines),
                              medians_mm=tuple(to_mm(m) for m in medians), target=masks.any(axis=0))
