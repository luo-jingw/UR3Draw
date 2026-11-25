"""Stroke shapes (`draw_metrics/stroke_shape.py`) of every stroke of a placed glyph on the paper raster, for the glyph's
outline (the target) and for brush ink, measured alike so that the two can be compared part by part.

`GlyphStrokeShapes(raster, origin_xy, types)`:
- `inputs(glyph, placement)` -> `GlyphStrokeInputs`: the crop of the raster around the em box (`CROP_MARGIN_EM` em on
  every side) and per stroke (`StrokeInputs`): the median placed on the raster in the crop's continuous (row, column)
  coordinates, the body width w = 2 x the outline's body half-width (`StrokeEndAnalyzer` with
  `StrokeEndSettings.default()`) x px per em, the `LimbSegmenter` segmentation of the em median under the stroke's
  cnchar type (`StrokeTypeTable`; None for a character without types or with another stroke count) and whether every
  limb is within its direction range (True when untyped). These depend on the glyph and the placement only.
- `measure(inputs, glyph_mask, stroke_masks, ink)` -> one `MeasuredStrokeShape` per stroke: with `ink` None the mask of
  a stroke is its own outline raster; with an ink paper mask it is `own_stroke_ink(ink, glyph union, own outline)`
  (`draw_metrics/stroke_end_overlap.py`), the ink without the pixels inside another stroke's outline and outside the
  own outline. A stroke with a zero-length median or body width is not measured (`shape` None).

`glyph_mask` and `stroke_masks` are the rasters of `GlyphRasterizer.stroke_masks` on the same grid (`INK` / 0), e.g.
`BrushEpisodeMeasures.glyph_masks` or `GlyphDiagnostics.masks`. The raster's pixel size must be equal along rows and
columns.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.stroke_end_overlap import own_stroke_ink
from draw_metrics.stroke_shape import StrokeShape, stroke_shape
from glyph_sources.glyph import Glyph
from glyph_sources.limb_segmentation import LimbSegmentation, LimbSegmenter
from glyph_sources.stroke_types import StrokeTypeTable
from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer, StrokeEndSettings

CROP_MARGIN_EM: float = 0.15


@dataclass(frozen=True)
class StrokeInputs:
    stroke: int  # glyph stroke, 0-based
    code: str  # cnchar code; "" when untyped
    name: str  # chosen stroke-type name; "" when untyped
    in_range: bool  # every limb within its direction range (True when untyped)
    median_rc: np.ndarray  # (M, 2) continuous (row, column) in the crop
    body_width_px: float  # w
    segmentation: LimbSegmentation | None
    measured: bool  # False for a zero-length median or body width


@dataclass(frozen=True)
class GlyphStrokeInputs:
    rows: slice  # the crop in the raster
    cols: slice
    px_per_em: float
    strokes: tuple[StrokeInputs, ...]  # glyph stroke order


@dataclass(frozen=True)
class MeasuredStrokeShape:
    inputs: StrokeInputs
    mask: np.ndarray  # (h, w) uint8 crop that was measured
    shape: StrokeShape | None  # None when not measured


class GlyphStrokeShapes:
    def __init__(self, raster: PaperRaster, origin_xy: np.ndarray, types: StrokeTypeTable) -> None:
        """`origin_xy` (2,): the painter frame's origin in world xy (`DrawingFrame.origin_world[:2]`)."""
        self.raster = raster
        self.origin = np.asarray(origin_xy, dtype=float).reshape(1, 2)
        self.types = types
        self.segmenter = LimbSegmenter()
        self.analyzer = StrokeEndAnalyzer(StrokeEndSettings.default())

    def inputs(self, glyph: Glyph, placement: GlyphPlacement) -> GlyphStrokeInputs:
        raster = self.raster
        scale = raster.world_to_px(np.ones(2)) - raster.world_to_px(np.zeros(2))
        if abs(scale[0] - scale[1]) > 1e-9 * scale[0]:
            raise ValueError(f"raster scale {scale} differs between rows and columns")
        px_per_em = float(scale[0]) * placement.size
        corners = raster.world_to_px(placement.to_painter(np.array([[-CROP_MARGIN_EM, -CROP_MARGIN_EM],
                                                                     [1 + CROP_MARGIN_EM, 1 + CROP_MARGIN_EM]]))
                                     + self.origin)
        shape = raster.mask().shape
        r0, c0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
        r1, c1 = np.minimum(shape, np.ceil(corners.max(axis=0)).astype(int))
        offset = np.array([r0, c0], dtype=float)
        types = self.types.types(glyph.char, len(glyph.strokes))
        strokes = []
        for k, stroke in enumerate(glyph.strokes):
            median_rc = raster.world_to_px(placement.to_painter(stroke.median) + self.origin) - offset[None, :]
            segmentation = None
            code, name, in_range = "", "", True
            length = float(np.sum(np.linalg.norm(np.diff(stroke.median, axis=0), axis=1)))
            if types is not None and length > 0.0:
                segmentation = self.segmenter.segment(stroke.median, types[k])
                code, name, in_range = types[k].code, segmentation.name, segmentation.all_in_range()
            w = 2.0 * self.analyzer.analyze(stroke).body_half_width * px_per_em
            strokes.append(StrokeInputs(stroke=k, code=code, name=name, in_range=in_range, median_rc=median_rc,
                                        body_width_px=w, segmentation=segmentation,
                                        measured=length > 0.0 and w > 0.0))
        return GlyphStrokeInputs(rows=slice(int(r0), int(r1)), cols=slice(int(c0), int(c1)), px_per_em=px_per_em,
                                 strokes=tuple(strokes))

    @staticmethod
    def measure(inputs: GlyphStrokeInputs, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                ink: np.ndarray | None) -> tuple[MeasuredStrokeShape, ...]:
        if len(stroke_masks) != len(inputs.strokes):
            raise ValueError(f"{len(stroke_masks)} stroke masks for {len(inputs.strokes)} strokes")
        window = (inputs.rows, inputs.cols)
        union = glyph_mask[window]
        out = []
        for s in inputs.strokes:
            own = stroke_masks[s.stroke][window]
            mask = own if ink is None else own_stroke_ink(ink[window], union, own)
            shape = (stroke_shape(mask, s.median_rc, s.body_width_px, s.segmentation, inputs.px_per_em)
                     if s.measured else None)
            out.append(MeasuredStrokeShape(inputs=s, mask=mask, shape=shape))
        return tuple(out)
