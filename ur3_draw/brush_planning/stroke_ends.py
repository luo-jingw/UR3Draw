"""Stroke ends of one glyph stroke: the median extended to the stroke's own outline, and the entry and exit kinds.

All quantities are in the em box (x right, y down, em units), as `GlyphStroke`.

End tangent (`head_tangent`, `tail_tangent`, at every end): the unit chord from the median point at arc length
`tangent_arc` from the end (clipped to the median length) to the end point, pointing out of the stroke; the chord spans
the short end segments where medians curl.

Extension (`StrokeEndAnalyzer.analyze`), at each median end (`ExtensionStatus`):
1. `ON_OUTLINE`: the end point lies within `ON_OUTLINE` of the outline; extension 0, no point added.
2. `OUTSIDE`: the end point lies outside the outline polygon (even-odd rule); not extended.
3. Otherwise the end point lies inside, and the ray from it along the end tangent leaves the polygon at its first
   outline crossing (a ray from an inside point always crosses the outline).
   - `EXTENDED`: the end point is the median point nearest to the hit point, i.e. the extension continues the median
     beyond its end. The hit point is prepended (head) or appended (tail) to the median; the extension is its
     distance from the end point.
   - `FOLDS_BACK`: some other median point is nearer to the hit point than the end point: the end tangent points
     back into the stroke (the median's end folds back) and the ray runs along the stroke. Not extended.

Widths: the extended median is resampled at most `profile_spacing` apart (`StrokeProfiler.resample`), and each sample
gets the half-width of `StrokeProfiler.outline_distance` (distance to the stroke's own outline). With s the arc length
from the extended head and L the extended median's length:
- body half-width b: the median half-width over s in [`body_span`[0] L, `body_span`[1] L];
- head half-width: the largest half-width over s <= `head_reach` b;
- tail half-width: the largest half-width over s >= L - `tail_reach` b.
The outline distance is 1-Lipschitz along the median and zero at an end on the outline, so within r b of such an end
it stays below r b. A blunt end (round or square, as wide as the body) reaches about b within a reach of 1.5 b; a tip
tapering at half-angle a reaches about 1.5 b sin(a); a pressed head (a knob wider than the body, radius up to about
2 b) reaches its own radius within 3 b.

Classification:
- entry `HIDDEN` (藏锋, a pressed head) when head / body > `hidden_ratio`, otherwise `EXPOSED` (露锋);
- exit `TAPERED` (出锋) when tail / body < `tapered_ratio`, otherwise `RETURNING` (回锋, a blunt or rounded end).

Defaults (`StrokeEndSettings.default`), from the distributions over GB2312 level 1 in Make Me a Hanzi and the three
registered main fonts (`scripts/report_stroke_ends.py`):
- `tangent_arc` 0.02 em: spans the short end segments where Make Me a Hanzi medians curl (angle between the chord and
  the end segment: heads p90 6, p99 22 degrees) and keeps the end segment's direction at tails (p90 0, p99 31 degrees);
  at 0.03 / 0.05 em the tail chord turns from the end segment by p90 7.7 / 17.4 degrees.
- `tail_reach` 1.5, `tapered_ratio` 0.7: the tail ratio density has a valley per source at 0.59-0.74 (pooled over the
  four sources: 0.69) between a tapered mode (0.41-0.51) and a blunt mode (0.86-1.04).
- `head_reach` 3, `hidden_ratio` 1.15: the head ratio density of Make Me a Hanzi and Noto Serif SC has a valley at 1.16
  between the plain-head mode (0.94-1.01) and the pressed-head mode (1.31-1.46); LXGW WenKai and Ma Shan Zheng show no
  second mode.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from glyph_sources.glyph import GlyphStroke
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler

ON_OUTLINE: float = 1e-9  # em, distance to the outline within which an end point lies on it
NEAREST_TOLERANCE: float = 1e-9  # em, margin by which another median point must be nearer to the hit to fold back
RAY_EPSILON: float = 1e-12  # em, smallest ray parameter accepted as a crossing (excludes the origin itself)
PARALLEL_EPSILON: float = 1e-15  # em^2, cross product below which an outline edge is parallel to the ray
EDGE_TOLERANCE: float = 1e-9  # edge parameter tolerance, so a ray through an outline vertex crosses its edges
MIN_CHORD: float = 1e-12  # em, chord length below which the end tangent is undefined
MIN_SEGMENT: float = 1e-30  # em^2, squared segment length below which a median segment is a point


class EntryKind(Enum):
    EXPOSED = "exposed"  # 露锋: the head is not wider than the body
    HIDDEN = "hidden"  # 藏锋: a pressed head wider than the body


class ExitKind(Enum):
    TAPERED = "tapered"  # 出锋: the outline narrows towards the tail tip
    RETURNING = "returning"  # 回锋: the tail ends blunt or rounded


class ExtensionStatus(Enum):
    EXTENDED = "extended"  # the end lay inside the outline; the outline hit point was added
    ON_OUTLINE = "on_outline"  # the end already lay on the outline; nothing added
    OUTSIDE = "outside"  # the end lies outside the outline; not extended
    FOLDS_BACK = "folds_back"  # the ray from the end runs back along the stroke; not extended


@dataclass(frozen=True)
class StrokeEndSettings:
    tangent_arc: float  # em, arc length from each median end over which the end tangent chord is taken
    profile_spacing: float  # em, largest spacing of the half-width samples along the extended median
    body_span: tuple[float, float]  # fractions of the extended median's arc length that define the body
    head_reach: float  # body half-widths of arc length from the extended head that define the head
    tail_reach: float  # body half-widths of arc length from the extended tail that define the tail
    hidden_ratio: float  # head / body half-width above which the entry is HIDDEN
    tapered_ratio: float  # tail / body half-width below which the exit is TAPERED

    @staticmethod
    def default() -> "StrokeEndSettings":
        return StrokeEndSettings(tangent_arc=0.02, profile_spacing=0.002, body_span=(0.25, 0.75), head_reach=3.0,
                                 tail_reach=1.5, hidden_ratio=1.15, tapered_ratio=0.7)


@dataclass(frozen=True)
class StrokeEnds:
    median: np.ndarray  # (M', 2) em, the median with the head and tail hit points added where EXTENDED
    head_extension: float  # em, distance from the original first median point to the added head point; 0 if none
    tail_extension: float  # em, distance from the original last median point to the added tail point; 0 if none
    head_status: ExtensionStatus
    tail_status: ExtensionStatus
    head_tangent: np.ndarray  # (2,) unit outward end tangent at the head (pointing away from the stroke), em axes
    tail_tangent: np.ndarray  # (2,) unit outward end tangent at the tail (pointing away from the stroke), em axes
    entry: EntryKind
    exit: ExitKind
    head_half_width: float  # em, largest outline distance within `head_reach` body half-widths of the head
    body_half_width: float  # em, median outline distance over `body_span`
    tail_half_width: float  # em, largest outline distance within `tail_reach` body half-widths of the tail


@dataclass(frozen=True)
class EndExtension:
    status: ExtensionStatus
    point: np.ndarray | None  # (2,) em, the outline hit point when EXTENDED, else None
    length: float  # em, distance from the end point to `point`; 0 when not EXTENDED


class StrokeEndAnalyzer:
    def __init__(self, settings: StrokeEndSettings) -> None:
        if settings.tangent_arc <= 0.0 or settings.profile_spacing <= 0.0:
            raise ValueError(f"tangent_arc and profile_spacing must be positive: {settings}")
        if not 0.0 <= settings.body_span[0] < settings.body_span[1] <= 1.0:
            raise ValueError(f"body_span {settings.body_span}")
        self.settings = settings

    def analyze(self, stroke: GlyphStroke) -> StrokeEnds:
        median = np.asarray(stroke.median, dtype=float)
        outline = np.asarray(stroke.outline, dtype=float)
        head_tangent = self._end_tangent(median, head=True)
        tail_tangent = self._end_tangent(median, head=False)
        head = StrokeEndAnalyzer._extension(median, outline, median[0], head_tangent)
        tail = StrokeEndAnalyzer._extension(median, outline, median[-1], tail_tangent)
        parts = [median]
        if head.point is not None:
            parts.insert(0, head.point[None])
        if tail.point is not None:
            parts.append(tail.point[None])
        extended = np.concatenate(parts, axis=0)
        head_w, body_w, tail_w = self._half_widths(extended, outline)
        s = self.settings
        entry = EntryKind.HIDDEN if head_w > s.hidden_ratio * body_w else EntryKind.EXPOSED
        exit_kind = ExitKind.TAPERED if tail_w < s.tapered_ratio * body_w else ExitKind.RETURNING
        return StrokeEnds(median=extended, head_extension=head.length, tail_extension=tail.length,
                          head_status=head.status, tail_status=tail.status, head_tangent=head_tangent,
                          tail_tangent=tail_tangent, entry=entry, exit=exit_kind,
                          head_half_width=head_w, body_half_width=body_w, tail_half_width=tail_w)

    @staticmethod
    def _extension(median: np.ndarray, outline: np.ndarray, end: np.ndarray, direction: np.ndarray) -> EndExtension:
        """The extension of the median end `end` along its outward end tangent `direction` to the outline."""
        if StrokeProfiler.outline_distance(end[None], outline)[0] <= ON_OUTLINE:
            return EndExtension(status=ExtensionStatus.ON_OUTLINE, point=None, length=0.0)
        if not StrokeEndAnalyzer._inside(end, outline):
            return EndExtension(status=ExtensionStatus.OUTSIDE, point=None, length=0.0)
        t = StrokeEndAnalyzer._ray_exit(end, direction, outline)
        hit = end + t * direction
        if StrokeEndAnalyzer._polyline_distance(hit, median) < t - NEAREST_TOLERANCE:
            return EndExtension(status=ExtensionStatus.FOLDS_BACK, point=None, length=0.0)
        return EndExtension(status=ExtensionStatus.EXTENDED, point=hit, length=t)

    def _end_tangent(self, median: np.ndarray, head: bool) -> np.ndarray:
        """(2,) unit outward tangent at the head (from the point `tangent_arc` along the median to the first point)
        or at the tail (from the point `tangent_arc` before the end to the last point)."""
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))]
        reach = min(self.settings.tangent_arc, float(arc[-1]))
        at = reach if head else float(arc[-1]) - reach
        inner = np.array([np.interp(at, arc, median[:, 0]), np.interp(at, arc, median[:, 1])])
        chord = (median[0] if head else median[-1]) - inner
        length = float(np.linalg.norm(chord))
        if length < MIN_CHORD:
            raise ValueError("stroke median has zero length at its end")
        return chord / length

    def _half_widths(self, extended: np.ndarray, outline: np.ndarray) -> tuple[float, float, float]:
        """(head, body, tail) half-widths in em along the extended median."""
        s = self.settings
        xy = StrokeProfiler.resample(extended, s.profile_spacing)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        total = float(arc[-1])
        w = StrokeProfiler.outline_distance(xy, outline)
        body_mask = (arc >= s.body_span[0] * total) & (arc <= s.body_span[1] * total)
        if not body_mask.any():
            raise ValueError(f"no half-width sample in the body span of a median of length {total} em")
        body = float(np.median(w[body_mask]))
        head = float(w[arc <= s.head_reach * body].max())
        tail = float(w[arc >= total - s.tail_reach * body].max())
        return head, body, tail

    @staticmethod
    def _polyline_distance(point: np.ndarray, polyline: np.ndarray) -> float:
        """Distance from `point` to the (M, 2) polyline."""
        a = polyline[:-1]
        ab = polyline[1:] - a
        length2 = np.maximum((ab * ab).sum(axis=1), MIN_SEGMENT)
        t = np.clip(((point - a) * ab).sum(axis=1) / length2, 0.0, 1.0)
        return float(np.linalg.norm(a + t[:, None] * ab - point, axis=1).min())

    @staticmethod
    def _inside(point: np.ndarray, outline: np.ndarray) -> bool:
        """Even-odd test of `point` against the closed polygon `outline` (K, 2)."""
        a = outline
        b = np.roll(outline, -1, axis=0)
        straddles = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
        dy = np.where(straddles, b[:, 1] - a[:, 1], 1.0)
        x_cross = a[:, 0] + (point[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy
        return bool(np.count_nonzero(straddles & (point[0] < x_cross)) % 2)

    @staticmethod
    def _ray_exit(origin: np.ndarray, direction: np.ndarray, outline: np.ndarray) -> float:
        """Smallest t > 0 with origin + t direction on the closed polygon `outline`; the origin lies inside it."""
        a = outline
        e = np.roll(outline, -1, axis=0) - a
        denom = direction[0] * e[:, 1] - direction[1] * e[:, 0]
        crossing = np.abs(denom) > PARALLEL_EPSILON
        safe = np.where(crossing, denom, 1.0)
        w = a - origin
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / safe
        u = (w[:, 0] * direction[1] - w[:, 1] * direction[0]) / safe
        hit = crossing & (t > RAY_EPSILON) & (u >= -EDGE_TOLERANCE) & (u <= 1.0 + EDGE_TOLERANCE)
        if not hit.any():
            raise ValueError("ray from a point inside the outline crosses no outline edge")
        return float(t[hit].min())
