"""Glyph tasks for the stroke policy: a glyph placed on the canvas as a sequence of stroke tasks and the whole-glyph
target.

Placement: the em box (x right, y down) maps to canvas mm as x = `origin_mm` + `em_mm` * x_em, y likewise; the canvas
raster is the brush stepper's (`px_per_mm`). Sources:
- `from_glyph(glyph)`: a stroke-segmented glyph (`glyph_sources.Glyph`, e.g. Make Me a Hanzi): each stroke's outline
  rasterised with the nonzero rule (`RingRasterizer` over the em box) is its target, its median its reference;
- `from_mask(name, mask)`: any glyph image on the canvas raster, split by `SkeletonStrokes`;
- `from_rings(name, rings)`: font outline rings in the em box, rasterised and split by `SkeletonStrokes`.
The glyph target is the union of the stroke targets.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph
from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.skeleton_strokes import SkeletonSettings, SkeletonStrokes
from ur3_draw.brush_learning.stroke_task import StrokeTask


@dataclass(frozen=True)
class GlyphTask:
    name: str
    strokes: tuple[StrokeTask, ...]
    target: np.ndarray  # canvas-sized bool


class GlyphTaskBuilder:
    def __init__(self, canvas_mm: float, px_per_mm: float, em_mm: float, origin_mm: float) -> None:
        self.side = int(round(canvas_mm * px_per_mm))
        self.px_per_mm = px_per_mm
        self.em_mm = em_mm
        self.origin_mm = origin_mm
        self.em_px = int(round(em_mm * px_per_mm))
        self.origin_px = int(round(origin_mm * px_per_mm))
        self.rasterizer = RingRasterizer(self.em_px)
        self.skeleton = SkeletonStrokes(SkeletonSettings())

    def em_to_mm(self, em: np.ndarray) -> np.ndarray:
        return self.origin_mm + self.em_mm * np.asarray(em, dtype=float)

    def _canvas(self, em_mask: np.ndarray) -> np.ndarray:
        out = np.zeros((self.side, self.side), dtype=bool)
        o, n = self.origin_px, self.em_px
        out[o:o + n, o:o + n] = em_mask
        return out

    @staticmethod
    def _task(region: np.ndarray, reference_mm: np.ndarray) -> StrokeTask | None:
        rows, cols = np.nonzero(region)
        if len(rows) == 0 or len(reference_mm) < 2:
            return None
        box = np.array([rows.min(), cols.min(), rows.max() + 1, cols.max() + 1])
        return StrokeTask.from_reference(region[box[0]:box[2], box[1]:box[3]], box, reference_mm)

    def from_glyph(self, glyph: Glyph) -> GlyphTask:
        tasks = []
        target = np.zeros((self.side, self.side), dtype=bool)
        for stroke in glyph.strokes:
            region = self._canvas(self.rasterizer.mask([stroke.outline]))
            target |= region
            task = self._task(region, self.em_to_mm(stroke.median))
            if task is not None:
                tasks.append(task)
        return GlyphTask(name=f"{glyph.font}:{glyph.char}", strokes=tuple(tasks), target=target)

    def from_mask(self, name: str, mask: np.ndarray) -> GlyphTask:
        tasks = []
        for s in self.skeleton.decompose(mask, self.px_per_mm):
            task = self._task(s.region, s.centreline_mm)
            if task is not None:
                tasks.append(task)
        return GlyphTask(name=name, strokes=tuple(tasks), target=mask.copy())

    def from_rings(self, name: str, rings: tuple[np.ndarray, ...]) -> GlyphTask:
        return self.from_mask(name, self._canvas(self.rasterizer.mask(rings)))
