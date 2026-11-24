"""Per-stroke diagnostics of a written glyph against its target, the overlay image an agent reads, and the automatic
correction that turns the diagnostics into the next round's `GlyphAdjustment`.

`GlyphDiagnostics(cell, brush, stations)` works on the grid of the paper raster (`PaperRaster` over the paper at the
brush's `paper_px_per_m`, the grid of `arrays/paper_mask`), as `BrushEpisodeMeasures`.

`measure(ink_mask, glyph, placement, plan)` -> one `StrokeDiagnostics` per glyph stroke:
- Probe lines: along each stroke's own median (the glyph's, placed with `placement`), at points evenly spaced in arc
  length at most `PROBE_SPACING` apart, across the median: the normal n = (-t_y, t_x) of the chord from arc length
  s - `PROBE_SPACING` to s + `PROBE_SPACING` (clipped to the median), the sign convention of
  `StrokeAdjustment.normals` (n points to the left of the writing direction in the top-down view). On each line
  `StrokeWidthProbe` (`PROBE_STEP`, `PROBE_REACH`) gives the nearest run of the stroke's own outline mask, of the whole
  glyph mask and of the ink.
- A line is counted when it crosses the own outline and the whole glyph's run is at most `CROSSING_MARGIN` longer
  than the own run (not at a crossing). On a counted line the ink lies on the stroke when the ink run overlaps the own
  run; the ink width is that run's length, else 0.
- Stations: K = `stations` points at the arc-length fractions j / (K - 1) of the median (the stations of
  `StrokeAdjustment`); each line belongs to the station nearest to it in arc fraction. Per station, over its counted
  lines: the target width (mean own run), the width error (mean ink width - own run) and, over the lines with ink on
  the stroke, the offset (mean centre of the ink run - centre of the own run, along n). NaN where no line counts.
- `abs_width_error_mm`: mean |ink width - own run| over the stroke's counted lines; `lines`, `inked_lines`: counts.
- Missing ink: pixels of the stroke's own outline mask (`GlyphRasterizer.stroke_masks`) that are not ink; a pixel of
  several strokes counts for each. Excess ink: ink pixels outside the glyph mask, each attributed to the stroke whose
  planned samples (`BrushPlan.strokes`) are nearest to its centre. `measure_paths(ink_mask, glyph, placement, paths)`
  is the same with the planned points given per glyph stroke (`StrokePath`), e.g. the written paths of a compiled
  stroke program (`ur3_draw/brush_planning/program_compiler.py`); `measure` passes the plan's samples.
- Head and tail overlap: `stroke_end_overlap` IoU of the ink against the whole glyph mask in a disc of radius
  `END_RADIUS_EM` em around the first and the last point of the stroke's own median.

`overlay(ink_mask, glyph, placement, title)` -> (H, W, 3) uint8: the em box (with a margin of `MARGIN_EM`) of the
raster, each pixel enlarged to `scale` x `scale` image pixels (`scale` so that the em box spans at least `BOX_PX`):
ink on the glyph dark grey, glyph pixels without ink orange (missing), ink outside the glyph blue (excess); each
stroke's own outline as a green line; each stroke's median as a thin red line with a dot at each station; each
stroke's number (1-based, writing order) in red at the head of its median. A header holds `title` and the legend.

`AutoCorrection(width_gain, offset_gain, hook_tips).adjust(previous, diagnostics, glyph, placement)` -> the next
round's record (`author` "auto", `round` + 1): per stroke and station with a measured target width and width error,
width scale s <- s (1 - g_w e / W) (e the width error, W the target width); with a measured offset o, normal offset <-
normal offset - g_o o, where g_o is `offset_gain` times `HookTipSettings.offset_factor` at the hook-tip stations of
`hook_tips` (`draw_metrics/hook_tips.py`, the glyph placed with `placement`) and `offset_gain` elsewhere; both clipped
to the bounds of `StrokeAdjustment` and rounded to `DIGITS` decimals. Stations without a measure, the extensions and
the kinds are kept; a stroke without an adjustment in `previous` starts from the neutral one. With `hook_tips` None
every station has `offset_gain` (the glyph and placement are not read) and the record's note is that of the
correction before hook tips existed; with hook tips the note also gives their settings and the strokes with a hook
tip.
"""

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from draw_metrics.glyph_overlap import GlyphRasterizer
from draw_metrics.hook_tips import HookTips
from draw_metrics.stroke_end_overlap import stroke_end_overlap
from draw_metrics.stroke_width import StrokeWidthProbe
from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.stroke_adjustment import (OFFSET_BOUND_MM, WIDTH_SCALE_BOUNDS, GlyphAdjustment,
                                                       StrokeAdjustment)
from ur3_draw.brush_planning.target_builder import BrushPlan
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import Workcell

PROBE_SPACING: float = 0.0005  # m between probe lines along the median
PROBE_STEP: float = 0.00005  # m along a probe line, as `BrushEpisodeMeasures`
PROBE_REACH: float = 0.01  # m on each side of the median
CROSSING_MARGIN: float = 0.0003  # m, as `BrushEpisodeMeasures`
END_RADIUS_EM: float = 0.04  # end disc radius, as `docs/ur3_brush.md` -> Measures
MARGIN_EM: float = 0.06
BOX_PX: int = 720
HEADER_PX: int = 64
MM_PER_M: float = 1e3
DIGITS: int = 4  # decimals of the width scales and offsets (mm) that `AutoCorrection` writes

INK_ON_GLYPH: tuple[int, int, int] = (70, 70, 70)
MISSING: tuple[int, int, int] = (245, 150, 30)
EXCESS: tuple[int, int, int] = (35, 110, 230)
OUTLINE: tuple[int, int, int] = (0, 150, 80)
MEDIAN: tuple[int, int, int] = (210, 0, 0)
WHITE: tuple[int, int, int] = (255, 255, 255)
BLACK: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class StrokePath:
    """Planned points of one glyph stroke's ink, to which excess ink is attributed."""
    stroke: int  # index in the glyph's stroke order
    xy: np.ndarray  # (N, 2) UR3 painter m


@dataclass(frozen=True)
class StrokeDiagnostics:
    stroke: int  # index in the glyph's stroke order
    target_width_mm: np.ndarray  # (K,) per station, mean run of the own outline; NaN without a counted line
    width_error_mm: np.ndarray  # (K,) per station, mean ink width - own run
    offset_mm: np.ndarray  # (K,) per station, ink run centre - own run centre, + left of the writing direction
    lines: np.ndarray  # (K,) int, counted probe lines per station
    inked_lines: np.ndarray  # (K,) int, counted lines with ink on the stroke
    abs_width_error_mm: float  # mean |ink width - own run| over the counted lines; NaN without one
    missing_px: int  # own outline pixels without ink
    excess_px: int  # ink pixels outside the glyph attributed to this stroke
    head_overlap: float  # IoU in the disc around the median's first point
    tail_overlap: float  # IoU in the disc around the median's last point

    def to_record(self) -> dict[str, object]:
        """JSON-ready values, NaN as None."""

        def values(a: np.ndarray) -> list[float | None]:
            return [float(v) if np.isfinite(v) else None for v in np.asarray(a, dtype=float)]

        return dict(stroke=self.stroke, target_width_mm=values(self.target_width_mm),
                    width_error_mm=values(self.width_error_mm), offset_mm=values(self.offset_mm),
                    lines=[int(v) for v in self.lines], inked_lines=[int(v) for v in self.inked_lines],
                    abs_width_error_mm=values(np.array([self.abs_width_error_mm]))[0], missing_px=self.missing_px,
                    excess_px=self.excess_px, head_overlap=self.head_overlap, tail_overlap=self.tail_overlap)


@dataclass(frozen=True)
class _StationMeasures:
    """The probe-line measures of one stroke (`StrokeDiagnostics` fields of the same names)."""
    target_width_mm: np.ndarray
    width_error_mm: np.ndarray
    offset_mm: np.ndarray
    lines: np.ndarray
    inked_lines: np.ndarray
    abs_width_error_mm: float


class GlyphDiagnostics:
    def __init__(self, cell: Workcell, brush: BrushConfig, stations: int) -> None:
        if stations < 1:
            raise ValueError(f"stations {stations}")
        self.frame = cell.frame
        self.px_per_m = brush.paper_px_per_m
        self.raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
        self.rasterizer = GlyphRasterizer(cell.frame)
        self.probe = StrokeWidthProbe(self.raster, PROBE_STEP, PROBE_REACH)
        self.stations = stations

    def masks(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, list[np.ndarray]]:
        """The glyph mask and the per-stroke masks (`INK` / 0) on the raster grid."""
        strokes = self.rasterizer.stroke_masks(glyph, placement, self.raster)
        union = np.zeros(self.raster.mask().shape, dtype=bool)
        for m in strokes:
            union |= m
        return np.where(union, INK, 0).astype(np.uint8), [np.where(m, INK, 0).astype(np.uint8) for m in strokes]

    def measure(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement,
                plan: BrushPlan) -> tuple[StrokeDiagnostics, ...]:
        return self.measure_paths(ink_mask, glyph, placement,
                                  tuple(StrokePath(stroke=p.stroke, xy=p.samples.xy) for p in plan.strokes))

    def measure_paths(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement,
                      paths: tuple[StrokePath, ...]) -> tuple[StrokeDiagnostics, ...]:
        glyph_mask, stroke_masks = self.masks(glyph, placement)
        ink = np.asarray(ink_mask) == INK
        excess = self._excess_by_stroke(ink & (glyph_mask != INK), paths, len(glyph.strokes))
        radius_px = END_RADIUS_EM * placement.size * self.px_per_m
        out = []
        for k, stroke in enumerate(glyph.strokes):
            median = self._world(placement.to_painter(stroke.median))
            ends = stroke_end_overlap(ink_mask, glyph_mask, self.raster.world_to_px(median[[0, -1]]), radius_px)
            m = self._stations(median, ink_mask, glyph_mask, stroke_masks[k])
            out.append(StrokeDiagnostics(
                stroke=k, target_width_mm=m.target_width_mm, width_error_mm=m.width_error_mm, offset_mm=m.offset_mm,
                lines=m.lines, inked_lines=m.inked_lines, abs_width_error_mm=m.abs_width_error_mm,
                missing_px=int(np.count_nonzero((stroke_masks[k] == INK) & ~ink)), excess_px=int(excess[k]),
                head_overlap=float(ends.iou[0]), tail_overlap=float(ends.iou[1])))
        return tuple(out)

    def _world(self, painter_xy: np.ndarray) -> np.ndarray:
        return np.asarray(painter_xy, dtype=float) + self.frame.origin_world[None, :2]

    def _stations(self, median: np.ndarray, ink_mask: np.ndarray, glyph_mask: np.ndarray,
                  stroke_mask: np.ndarray) -> _StationMeasures:
        """The probe-line measures of one stroke along its median `median` (M, 2) world m."""
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))]
        length = float(arc[-1])
        n = max(2, int(np.ceil(length / PROBE_SPACING - 1e-9)) + 1)
        s = np.linspace(0.0, length, n)

        def at(d: np.ndarray) -> np.ndarray:
            return np.stack([np.interp(d, arc, median[:, 0]), np.interp(d, arc, median[:, 1])], axis=1)

        chord = at(np.minimum(s + PROBE_SPACING, length)) - at(np.maximum(s - PROBE_SPACING, 0.0))
        norm = np.linalg.norm(chord, axis=1, keepdims=True)
        chord = chord / np.where(norm > 0.0, norm, 1.0)
        normal = np.stack([-chord[:, 1], chord[:, 0]], axis=1)
        points = at(s)
        own = self.probe.runs(stroke_mask, points, normal)
        union = self.probe.runs(glyph_mask, points, normal)
        inked = self.probe.runs(ink_mask, points, normal)
        counted = np.isfinite(own.width) & (norm[:, 0] > 0.0) & (union.width - own.width <= CROSSING_MARGIN)
        overlap = np.isfinite(inked.width) & np.isfinite(own.width) & (
            np.abs(inked.offset - own.offset) < 0.5 * (inked.width + own.width))
        on_stroke = counted & np.where(np.isfinite(inked.width), overlap, False)
        ink_width = np.where(on_stroke, inked.width, 0.0)
        error = MM_PER_M * (ink_width - own.width)
        offset = MM_PER_M * (inked.offset - own.offset)
        fraction = s / length if length > 0.0 else np.zeros(n)
        which = np.rint(fraction * (self.stations - 1)).astype(np.int64)
        k = self.stations
        target, width_error, centre = np.full(k, np.nan), np.full(k, np.nan), np.full(k, np.nan)
        lines, inked_lines = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.int64)
        for j in range(k):
            sel = counted & (which == j)
            lines[j] = int(sel.sum())
            inked_lines[j] = int((sel & on_stroke).sum())
            if lines[j]:
                target[j] = MM_PER_M * float(np.mean(own.width[sel]))
                width_error[j] = float(np.mean(error[sel]))
            if inked_lines[j]:
                centre[j] = float(np.mean(offset[sel & on_stroke]))
        return _StationMeasures(target_width_mm=target, width_error_mm=width_error, offset_mm=centre, lines=lines,
                                inked_lines=inked_lines,
                                abs_width_error_mm=float(np.mean(np.abs(error[counted]))) if counted.any()
                                else float("nan"))

    def _excess_by_stroke(self, excess: np.ndarray, paths: tuple[StrokePath, ...], stroke_count: int) -> np.ndarray:
        """(stroke_count,) int: excess pixels per glyph stroke of the nearest planned point."""
        counts = np.zeros(stroke_count, dtype=np.int64)
        rows, cols = np.nonzero(excess)
        if len(rows) == 0:
            return counts
        points = np.concatenate([self.raster.world_to_px(self._world(p.xy)) for p in paths])
        owner = np.concatenate([np.full(len(p.xy), p.stroke) for p in paths])
        _, nearest = cKDTree(points).query(np.stack([rows + 0.5, cols + 0.5], axis=1))
        np.add.at(counts, owner[nearest], 1)
        return counts

    def overlay(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement, title: str) -> np.ndarray:
        glyph_mask, _ = self.masks(glyph, placement)
        corners = self.raster.world_to_px(self._world(placement.to_painter(
            np.array([[-MARGIN_EM, -MARGIN_EM], [1.0 + MARGIN_EM, 1.0 + MARGIN_EM]]))))
        rows, cols = glyph_mask.shape
        r0, r1 = max(0, int(np.floor(corners[:, 0].min()))), min(rows, int(np.ceil(corners[:, 0].max())))
        c0, c1 = max(0, int(np.floor(corners[:, 1].min()))), min(cols, int(np.ceil(corners[:, 1].max())))
        ink = np.asarray(ink_mask)[r0:r1, c0:c1] == INK
        target = glyph_mask[r0:r1, c0:c1] == INK
        rgb = np.full(ink.shape + (3,), 255, dtype=np.uint8)
        rgb[ink & target] = INK_ON_GLYPH
        rgb[target & ~ink] = MISSING
        rgb[ink & ~target] = EXCESS
        box_px = placement.size * self.px_per_m
        scale = max(1, int(np.ceil(BOX_PX / box_px)))
        body = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
        image = Image.new("RGB", (body.shape[1], body.shape[0] + HEADER_PX), WHITE)
        image.paste(Image.fromarray(body), (0, HEADER_PX))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=14)
        number_font = ImageFont.load_default(size=max(14, int(round(0.035 * box_px * scale))))

        def px(painter_xy: np.ndarray) -> list[tuple[float, float]]:
            p = self.raster.world_to_px(self._world(painter_xy))
            return [(float((c - c0) * scale), float((r - r0) * scale + HEADER_PX)) for r, c in p]

        for stroke in glyph.strokes:
            outline = px(placement.to_painter(stroke.outline))
            draw.line(outline + outline[:1], fill=OUTLINE, width=2)
        for k, stroke in enumerate(glyph.strokes):
            median = placement.to_painter(stroke.median)
            draw.line(px(median), fill=MEDIAN, width=1)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))]
            s = np.linspace(0.0, float(arc[-1]), self.stations)
            dots = np.stack([np.interp(s, arc, median[:, 0]), np.interp(s, arc, median[:, 1])], axis=1)
            for x, y in px(dots):
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=MEDIAN)
            x, y = px(median[:1])[0]
            label = str(k + 1)
            box = draw.textbbox((x, y), label, font=number_font, anchor="mm")
            draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=WHITE, outline=MEDIAN)
            draw.text((x, y), label, fill=MEDIAN, font=number_font, anchor="mm")
        draw.text((6, 4), title, fill=BLACK, font=font)
        legend = (("ink on target", INK_ON_GLYPH), ("missing", MISSING), ("excess", EXCESS),
                  ("target outline", OUTLINE), ("median, stations, number at head", MEDIAN))
        x = 6
        for name, colour in legend:
            draw.rectangle((x, 26, x + 14, 40), fill=colour)
            draw.text((x + 18, 26), name, fill=BLACK, font=font)
            x += 26 + int(draw.textlength(name, font=font))
        draw.text((6, 45), "offset + = left of the writing direction (up for a stroke written left to right)",
                  fill=BLACK, font=font)
        return np.asarray(image)


class AutoCorrection:
    def __init__(self, width_gain: float, offset_gain: float, hook_tips: HookTips | None) -> None:
        """`hook_tips`: the hook-tip stations and their offset factor, or None (every station corrected alike)."""
        if not 0.0 < width_gain <= 1.0 or not 0.0 < offset_gain <= 1.0:
            raise ValueError(f"gains {width_gain}, {offset_gain}, expected in (0, 1]")
        self.width_gain = width_gain
        self.offset_gain = offset_gain
        self.hook_tips = hook_tips

    def adjust(self, previous: GlyphAdjustment, diagnostics: tuple[StrokeDiagnostics, ...], glyph: Glyph,
               placement: GlyphPlacement) -> GlyphAdjustment:
        corrected = {s.stroke: s for s in previous.strokes}
        low, high = WIDTH_SCALE_BOUNDS
        tips = None if self.hook_tips is None else self.hook_tips.stations(glyph, placement)
        tip_gain = None if self.hook_tips is None else self.offset_gain * self.hook_tips.settings.offset_factor
        if tips is not None and len(tips) != len(diagnostics):
            raise ValueError(f"{len(tips)} strokes with hook-tip stations, {len(diagnostics)} measured")
        for d in diagnostics:
            k = len(d.width_error_mm)
            before = previous.stroke(d.stroke)
            start = StrokeAdjustment.neutral(d.stroke, k) if before is None else before
            if len(start.width_scale) != k:
                raise ValueError(f"stroke {d.stroke}: {len(start.width_scale)} stations in the record, {k} measured")
            scale = np.asarray(start.width_scale, dtype=float)
            offset = np.asarray(start.normal_offset_mm, dtype=float)
            width = np.isfinite(d.width_error_mm) & np.isfinite(d.target_width_mm) & (d.target_width_mm > 0.0)
            scale[width] *= 1.0 - self.width_gain * d.width_error_mm[width] / d.target_width_mm[width]
            centre = np.isfinite(d.offset_mm)
            if tips is None or tip_gain is None:
                offset[centre] -= self.offset_gain * d.offset_mm[centre]
            else:
                if len(tips[d.stroke]) != k:
                    raise ValueError(f"stroke {d.stroke}: {len(tips[d.stroke])} hook-tip stations, {k} measured")
                gain = np.where(tips[d.stroke], tip_gain, self.offset_gain)
                offset[centre] -= gain[centre] * d.offset_mm[centre]
            scale = np.clip(scale, low, high)
            offset = np.clip(offset, -OFFSET_BOUND_MM, OFFSET_BOUND_MM)
            corrected[d.stroke] = replace(start, width_scale=tuple(round(float(v), DIGITS) for v in scale),
                                          normal_offset_mm=tuple(round(float(v), DIGITS) for v in offset))
        note = f"AutoCorrection(width_gain={self.width_gain}, offset_gain={self.offset_gain}) of round {previous.round}"
        if tips is not None and self.hook_tips is not None:
            h = self.hook_tips.settings
            strokes = [str(k + 1) for k, t in enumerate(tips) if t.any()]
            note = (f"AutoCorrection(width_gain={self.width_gain}, offset_gain={self.offset_gain}, hook tips: bend "
                    f"{np.degrees(h.bend_angle):g} deg over {h.bend_window * MM_PER_M:g} mm, offset factor "
                    f"{h.offset_factor:g}) of round {previous.round}; hook tips at strokes "
                    f"{', '.join(strokes) if strokes else 'none'}")
        return GlyphAdjustment(font=previous.font, char=previous.char, round=previous.round + 1, author="auto",
                               strokes=tuple(corrected[i] for i in sorted(corrected)), note=note)
