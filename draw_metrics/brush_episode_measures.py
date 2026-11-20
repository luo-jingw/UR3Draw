"""Measures of one brush glyph episode against its glyph and its plan.

`BrushEpisodeMeasures(cell, brush)` works on the grid of the paper raster (`PaperRaster` over the paper at the brush's
`paper_px_per_m`, the grid of `arrays/paper_mask`):
- `glyph_masks(glyph, placement)`: the glyph raster (union of the stroke outlines, `INK` / 0) and one raster per
  stroke (`GlyphRasterizer`);
- `samples(plan, glyph_mask, stroke_masks, replay_mask, ink_mask)` -> `StrokeSampleTable`: per stroke sample of the
  plan, the heading's angle to the tip-set direction, the target width (2 x half-width), the planned depth and
  clipping, and the widths across the heading (`StrokeWidthProbe`, nearest inked run, `PROBE_STEP` up to
  `PROBE_REACH` on each side) of the stroke's own glyph outline, of the whole glyph, of the replay ink and of the
  episode ink (None without the arm), with the ink runs' lateral offsets;
- `width_summary(table, width, offset)` -> `WidthSummary`: ink run - own glyph run over the samples not at a crossing
  (the whole glyph's run longer than the own stroke's by more than `CROSSING_MARGIN`), and over the tip-set band
  (heading within `BAND_DEG` of the tip-set direction);
- `depth_summary(planned, actual)` -> `DepthSummary`: |press depth after the step - planned depth| over the rows with
  a planned depth, split at the planned depth rate `STEADY_RATE`.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.glyph_overlap import GlyphRasterizer
from draw_metrics.stroke_width import StrokeWidthProbe
from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.target_builder import BrushPlan
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import Workcell

PROBE_STEP: float = 0.00005  # m along the probe line
PROBE_REACH: float = 0.03  # m on each side of a sample
CROSSING_MARGIN: float = 0.0003  # m
BAND_DEG: float = 20.0
STEADY_RATE: float = 0.0005  # m per step


@dataclass(frozen=True)
class StrokeSampleTable:
    """One entry per stroke sample of a plan, strokes in drawing order; widths and offsets in m, NaN without ink
    within reach."""
    stroke: np.ndarray  # (N,) int, index into `BrushPlan.strokes`
    heading_tipset_deg: np.ndarray  # angle between the heading and the tip-set direction
    target_width: np.ndarray
    depth: np.ndarray  # planned press depth
    clipped: np.ndarray  # bool
    glyph_width: np.ndarray  # run of the stroke's own outline
    union_width: np.ndarray  # run of the whole glyph
    replay_width: np.ndarray
    replay_offset: np.ndarray
    ink_width: np.ndarray | None  # None without the arm
    ink_offset: np.ndarray | None

    def columns(self) -> dict[str, np.ndarray]:
        """Named columns of the non-None fields, in field order."""
        names = ("stroke", "heading_tipset_deg", "target_width", "depth", "clipped", "glyph_width", "union_width",
                 "replay_width", "replay_offset", "ink_width", "ink_offset")
        return {n: getattr(self, n) for n in names if getattr(self, n) is not None}


@dataclass(frozen=True)
class WidthSummary:
    samples: int  # samples not at a crossing
    crossing: int
    missed: int  # samples without ink within reach
    mean_error_mm: float  # ink run - own glyph run, signed
    mean_abs_error_mm: float
    p95_abs_error_mm: float
    mean_abs_offset_mm: float  # lateral offset of the ink run
    band_samples: int  # heading within BAND_DEG of the tip-set direction
    band_mean_abs_error_mm: float
    band_mean_error_mm: float


@dataclass(frozen=True)
class DepthSummary:
    pressed_rows: int  # planned depth > 0
    error_mean_mm: float  # |press depth after the step - planned depth|
    error_p95_mm: float
    steady_p95_mm: float  # planned depth rate <= STEADY_RATE
    transition_p95_mm: float


class BrushEpisodeMeasures:
    def __init__(self, cell: Workcell, brush: BrushConfig) -> None:
        self.frame = cell.frame
        self.raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
        self.rasterizer = GlyphRasterizer(cell.frame)
        self.probe = StrokeWidthProbe(self.raster, PROBE_STEP, PROBE_REACH)
        angle = np.radians(brush.tip_set_angle_deg)
        self.tip_set = np.array([-np.sin(angle), np.cos(angle)])

    def glyph_masks(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, list[np.ndarray]]:
        strokes = self.rasterizer.stroke_masks(glyph, placement, self.raster)
        union = np.zeros_like(strokes[0])
        for m in strokes:
            union |= m
        return np.where(union, INK, 0).astype(np.uint8), [np.where(m, INK, 0).astype(np.uint8) for m in strokes]

    def samples(self, plan: BrushPlan, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                replay_mask: np.ndarray, ink_mask: np.ndarray | None) -> StrokeSampleTable:
        parts: dict[str, list[np.ndarray]] = {}
        inks = {"replay": replay_mask} if ink_mask is None else {"replay": replay_mask, "ink": ink_mask}
        for n, stroke in enumerate(plan.strokes):
            xy = stroke.samples.xy + self.frame.origin_world[None, :2]
            h = stroke.profile.heading
            normal = np.stack([-h[:, 1], h[:, 0]], axis=1)
            own = self.probe.runs(stroke_masks[stroke.stroke], xy, normal)
            union = self.probe.runs(glyph_mask, xy, normal)
            row = dict(stroke=np.full(len(xy), n),
                       heading_tipset_deg=np.degrees(np.arccos(np.clip(h @ self.tip_set, -1.0, 1.0))),
                       target_width=stroke.profile.target_width, depth=stroke.profile.depth,
                       clipped=stroke.profile.clipped, glyph_width=own.width, union_width=union.width)
            for name, mask in inks.items():
                runs = self.probe.runs(mask, xy, normal)
                row[f"{name}_width"] = runs.width
                row[f"{name}_offset"] = runs.offset
            for key, value in row.items():
                parts.setdefault(key, []).append(np.asarray(value))
        c = {k: np.concatenate(v) for k, v in parts.items()}
        return StrokeSampleTable(stroke=c["stroke"], heading_tipset_deg=c["heading_tipset_deg"],
                                 target_width=c["target_width"], depth=c["depth"], clipped=c["clipped"],
                                 glyph_width=c["glyph_width"], union_width=c["union_width"],
                                 replay_width=c["replay_width"], replay_offset=c["replay_offset"],
                                 ink_width=c.get("ink_width"), ink_offset=c.get("ink_offset"))

    @staticmethod
    def width_summary(table: StrokeSampleTable, width: np.ndarray, offset: np.ndarray) -> WidthSummary:
        crossing = ~np.isfinite(table.glyph_width) | (table.union_width - table.glyph_width > CROSSING_MARGIN)
        free = ~crossing
        missed = free & ~np.isfinite(width)
        valid = free & np.isfinite(width)
        error = 1e3 * (width[valid] - table.glyph_width[valid])
        band = valid & (table.heading_tipset_deg <= BAND_DEG)
        band_error = 1e3 * (width[band] - table.glyph_width[band])
        mean = BrushEpisodeMeasures._mean
        return WidthSummary(samples=int(free.sum()), crossing=int(crossing.sum()), missed=int(missed.sum()),
                            mean_error_mm=mean(error), mean_abs_error_mm=mean(np.abs(error)),
                            p95_abs_error_mm=float(np.percentile(np.abs(error), 95)) if len(error) else float("nan"),
                            mean_abs_offset_mm=mean(1e3 * np.abs(offset[valid])),
                            band_samples=int(band.sum()), band_mean_abs_error_mm=mean(np.abs(band_error)),
                            band_mean_error_mm=mean(band_error))

    @staticmethod
    def depth_summary(planned: np.ndarray, actual: np.ndarray) -> DepthSummary:
        pressed = planned > 0.0
        rate = np.abs(np.diff(planned, prepend=planned[0]))
        error = 1e3 * np.abs(actual - planned)
        steady = pressed & (rate <= STEADY_RATE)
        transition = pressed & ~steady
        p95 = BrushEpisodeMeasures._p95
        return DepthSummary(pressed_rows=int(pressed.sum()), error_mean_mm=BrushEpisodeMeasures._mean(error[pressed]),
                            error_p95_mm=p95(error[pressed]), steady_p95_mm=p95(error[steady]),
                            transition_p95_mm=p95(error[transition]))

    @staticmethod
    def _mean(v: np.ndarray) -> float:
        return float(np.mean(v)) if len(v) else float("nan")

    @staticmethod
    def _p95(v: np.ndarray) -> float:
        return float(np.percentile(v, 95)) if len(v) else float("nan")
