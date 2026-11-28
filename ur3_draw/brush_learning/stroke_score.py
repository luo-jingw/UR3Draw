"""Per-stroke IoU of a replayed plan: each glyph stroke's own ink against its own outline.

Targets (`stroke_targets(glyph, tasks)`): every glyph stroke's outline rasterised on the canvas (nonzero rule over the
em box, as `GlyphTaskBuilder.from_glyph` rasterises it); strokes overlap where the glyph's strokes cross.

Ink (`StrokeInk.replay(rows, stroke_of_row)`): the rows replayed in a `BrushStepper` (reset at row 0, then per row the
action row t + 1 - the commanded pose, as `PlanReplayController`); every footprint the step towards row t + 1 stamps
also goes into the raster of the glyph stroke `stroke_of_row[t + 1]` (or `stroke_of_row[t]` where row t + 1 is in the
air, i.e. -1), so a stroke's ink is what the brush wrote while writing it, overlaps with other strokes included.
`stroke_counts` returns per stroke the target area, the intersection and the union of its ink with its target (px);
the per-stroke IoU is intersection / union. Skeleton glyphs have junction fragments of a few pixels as strokes, so
summaries take the strokes whose target has at least `MIN_STROKE_PX` pixels, or pool all strokes (sum of
intersections over sum of unions).
"""

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.brush_learning.glyph_strokes import GlyphTaskBuilder
from ur3_draw.config.brush_config import BrushConfig

MIN_STROKE_PX: int = 100  # 6.25 mm2 at 4 px/mm


def stroke_targets(glyph: Glyph, tasks: GlyphTaskBuilder) -> list[np.ndarray]:
    out = []
    for stroke in glyph.strokes:
        canvas = np.zeros((tasks.side, tasks.side), dtype=bool)
        o, n = tasks.origin_px, tasks.em_px
        canvas[o:o + n, o:o + n] = tasks.rasterizer.mask([stroke.outline])
        out.append(canvas)
    return out


class StrokeInk:
    def __init__(self, brush: BrushConfig, canvas_mm: float) -> None:
        self.stepper = BrushStepper(brush, canvas_mm)
        self.size = np.array([canvas_mm, canvas_mm]) / MM_PER_M
        self.px_per_m = brush.paper_px_per_m

    def replay(self, rows: np.ndarray, stroke_of_row: np.ndarray, strokes: int) -> list[np.ndarray]:
        """Per glyph stroke the canvas raster (bool) of its ink."""
        rasters = [PaperRaster(self.size / 2.0, self.size, self.px_per_m) for _ in range(strokes)]
        st = self.stepper
        st.reset(rows[0])
        for t in range(len(rows) - 1):
            rec = st.step(rows[t + 1] - st.pose())
            s = int(stroke_of_row[t + 1]) if stroke_of_row[t + 1] >= 0 else int(stroke_of_row[t])
            if s < 0 or s >= strokes:
                continue
            for fp in rec.footprints:
                if fp is not None:
                    rasters[s].stamp(CanvasFrame.to_world(fp.polygon_mm))
        return [r.mask() > 0 for r in rasters]

    def stroke_counts(self, rows: np.ndarray, stroke_of_row: np.ndarray, targets: list[np.ndarray]) -> np.ndarray:
        """(S, 3) int: target area, intersection, union per stroke."""
        inks = self.replay(rows, stroke_of_row, len(targets))
        return np.array([[int(t.sum()), int((i & t).sum()), int((i | t).sum())] for i, t in zip(inks, targets)])
