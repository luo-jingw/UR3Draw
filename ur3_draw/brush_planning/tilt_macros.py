"""Tilted-brush techniques as keypoint generators for contact strokes of stroke programs
(`ur3_draw/brush_planning/stroke_program.py`), in the glyph frame (mm, x right and y down in the top-down view).

A body is the list of a stroke's keypoints written forward with the depths planned for the vertical handle, its path
the polyline through their positions (arc length s from the first keypoint). The heading of a keypoint is the
direction of the segment into it from the latest earlier keypoint at another position (the first keypoint: the
direction to the next keypoint at another position). The lean direction t of an azimuth phi is the glyph-frame vector
(sin phi, cos phi) (painter (cos phi, sin phi)); the handle's top leans towards t, so the bristle tip points away from
it (`docs/ur3_brush.md` -> Brush in the scene -> Lean). With the leaned footprint (`configs/brush_dragged_lean.json`)
a lean across the motion leaves a round belly edge on the side of t and the tip's sharp edge on the other side; a lean
along the motion (the top forward) lengthens the tip and widens the belly.

`LeanSpan` is a lean profile along the arc: 0 up to `start_mm`, rising linearly to `lean_deg` at `full_mm`, held to
`end_mm`, falling linearly to 0 at `stop_mm`, all towards `azimuth_deg`.

`TiltMacros`:
- `azimuth(direction_xy, relative_deg)`: the azimuth of the lean direction turned clockwise in the view by
  `relative_deg` from the motion direction: 0 the top leaning forward along the motion, +90 to the right of the
  motion (the tip on its left), -90 to its left; |relative| above 90 leans against the motion.
- `lean_span(body, span, rule, compensated, centre)`: the body with the profile applied. Keypoints are inserted where
  `start_mm`, `full_mm`, `end_mm` and `stop_mm` fall inside a segment, a boundary within `SNAP_MM` of a keypoint's arc
  length moved onto it (position and depth linear, the pose of the earlier keypoint, dwell 0, the step of the
  segment's end keypoint; positions and depths rounded to 1 um); every keypoint with start <= s <= stop takes the
  profile's lean and azimuth (the others keep theirs). A pressed keypoint (depth > 0) of the span whose lean leads the
  anchor against its heading by more than `MAX_LEAD` of the lag (`LeanDepthRule.anchor_lead`) is refused
  (`check_leans`): beyond the lag the contact runs ahead and the tip flips (ISSUE-061). Rows between keypoints are not
  checked. With `compensated`, `compensate` on the span's keypoints.
- `compensate(body, rule, centre, indices)`: every keypoint of `indices` (None: every keypoint) with a lean takes the
  depth of `LeanDepthRule.depth_mm` for its lean, azimuth and heading (its body depth taken as the vertical handle's),
  and with `centre` moves by minus `LeanDepthRule.band_shift_mm` along the left normal of its heading, so the steady
  band keeps the vertical handle's width and centre line.
- `side_entry(body, cut_xy, cut_mm, lean_deg, azimuth_deg, land_depth_mm, head_depth_mm, straighten_mm, step_mm, rule,
  compensated, centre, press_mm)`, 侧锋入笔 / 切锋 turning to 中锋: the brush lands leaned at L = A - `cut_mm` c (A
  the body's first keypoint, c the unit `cut_xy`) at `land_depth_mm`, cuts in along c to A pressing to
  `head_depth_mm` (`step_mm` per row, A's dwell kept; None: A's depth), turns into the body at A (a turn above the
  program's arc threshold gets the compiler's corner arc) and straightens to the vertical handle (中锋) over
  `straighten_mm` of the body's arc: the span (0, 0, `cut_mm`, `cut_mm` + `straighten_mm`) on the stroke L, A,
  body[1:]. `press_mm` (default 0) moves L, A and the straightening keypoints towards the lean side across the body's
  first heading, by `press_mm` up to A and fading to 0 where the straightening ends (a keypoint inserted there): the
  tip's touch-down spur, which points away from the lean, then lies on the body's edge and the belly presses beyond
  the other edge (the 横 head's press below with a flush top).
- `side_dot(body, lean_deg, azimuth_deg, straighten_mm, rule, compensated, centre)`, 侧点: the dot pressed leaned from
  its landing to its deepest keypoint (the first of the largest depth, the 顿 of the dot), straightening over
  `straighten_mm` after it while it lifts: the span (0, 0, s_p, s_p + `straighten_mm`).
- `spread_foot(body, ramp_mm, hold_mm, lean_deg, azimuth_deg, straighten_mm, rule, compensated, centre)`, 捺 铺毫:
  the lean rises over `ramp_mm` before the foot (the deepest keypoint, at s_f), holds `hold_mm` past it so the belly
  spreads, and falls to the vertical over `straighten_mm` through the 出锋, where the body lifts: the span
  (s_f - `ramp_mm`, s_f, s_f + `hold_mm`, s_f + `hold_mm` + `straighten_mm`). Without `compensated` the foot widens
  with the lean.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_planning.lean_depth import LeanDepthRule
from ur3_draw.brush_planning.stroke_program import ProgramKeypoint

SAME_POINT_MM: float = 1e-6  # mm, keypoints this close are at one position (a press in place)
SNAP_MM: float = 0.1  # mm, a span boundary this close in arc length to a keypoint is moved onto it
LEAN_DECIMALS: int = 3  # deg, rounding of the leans a span sets
BOUNDARY_MM: float = 1e-3  # mm, a keypoint this close in arc length to a span boundary lies on it (rounded positions)
MAX_LEAD: float = 0.5  # largest `LeanDepthRule.anchor_lead` of a lean a span sets (share of the lag)
POSITION_DECIMALS: int = 3  # mm, rounding of inserted and moved positions and of depths (1 um)


@dataclass(frozen=True)
class LeanSpan:
    start_mm: float  # arc length up to which the lean is 0
    full_mm: float  # arc length from which the lean is `lean_deg`
    end_mm: float  # arc length up to which the lean is `lean_deg`
    stop_mm: float  # arc length from which the lean is 0 again
    lean_deg: float
    azimuth_deg: float

    def __post_init__(self) -> None:
        if not self.start_mm <= self.full_mm <= self.end_mm <= self.stop_mm:
            raise ValueError(f"lean span {self}: expected start <= full <= end <= stop")
        if not 0.0 < self.lean_deg < 90.0:
            raise ValueError(f"lean {self.lean_deg} deg, expected in (0, 90)")

    def lean_at(self, s: float) -> float:
        """Lean (deg) at arc length `s` (mm)."""
        if s < self.start_mm or s > self.stop_mm:
            return 0.0
        if s < self.full_mm:
            return self.lean_deg * (s - self.start_mm) / (self.full_mm - self.start_mm)
        if s <= self.end_mm:
            return self.lean_deg
        return self.lean_deg * (self.stop_mm - s) / (self.stop_mm - self.end_mm)

    def boundaries(self) -> tuple[float, float, float, float]:
        return self.start_mm, self.full_mm, self.end_mm, self.stop_mm


class TiltMacros:
    @staticmethod
    def azimuth(direction_xy: np.ndarray, relative_deg: float) -> float:
        """Program azimuth (deg) of the lean direction turned clockwise in the view by `relative_deg` from the glyph-
        frame motion direction `direction_xy`."""
        m = np.asarray(direction_xy, dtype=float)
        m = m / np.linalg.norm(m)
        a = math.radians(relative_deg)
        t = np.array([math.cos(a) * m[0] - math.sin(a) * m[1], math.sin(a) * m[0] + math.cos(a) * m[1]])
        return math.degrees(math.atan2(t[0], t[1]))

    @staticmethod
    def arc_lengths(body: Sequence[ProgramKeypoint]) -> np.ndarray:
        """(K,) mm, arc length of each keypoint along the path from the first."""
        xy = np.array([k.xy_mm() for k in body])
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    @staticmethod
    def headings(body: Sequence[ProgramKeypoint]) -> np.ndarray:
        """(K, 2) unit heading of each keypoint (module docstring)."""
        xy = np.array([k.xy_mm() for k in body])
        out = np.zeros_like(xy)
        last = None
        for i in range(len(xy)):
            j = i - 1
            while j >= 0 and np.linalg.norm(xy[i] - xy[j]) <= SAME_POINT_MM:
                j -= 1
            if j >= 0:
                v = xy[i] - xy[j]
                out[i] = v / np.linalg.norm(v)
                last = out[i]
            elif last is not None:
                out[i] = last
            else:
                nxt = [q for q in xy[i + 1:] if np.linalg.norm(q - xy[i]) > SAME_POINT_MM]
                if not nxt:
                    raise ValueError("a body needs keypoints at two positions")
                v = nxt[0] - xy[i]
                out[i] = v / np.linalg.norm(v)
        return out

    @staticmethod
    def _insert(body: list[ProgramKeypoint], s: float) -> list[ProgramKeypoint]:
        """`body` with a keypoint at arc length `s` when `s` falls strictly inside a segment."""
        arc = TiltMacros.arc_lengths(body)
        if s <= SAME_POINT_MM or s >= float(arc[-1]) - SAME_POINT_MM:
            return body
        if np.min(np.abs(arc - s)) <= SAME_POINT_MM:
            return body
        j = int(np.searchsorted(arc, s)) - 1
        while float(arc[j + 1] - arc[j]) <= SAME_POINT_MM:
            j += 1
        a = (s - float(arc[j])) / float(arc[j + 1] - arc[j])
        p, q = body[j], body[j + 1]
        xy = (1.0 - a) * p.xy_mm() + a * q.xy_mm()
        depth = (1.0 - a) * float(p.depth_mm) + a * float(q.depth_mm)
        point = ProgramKeypoint.of(round(float(xy[0]), POSITION_DECIMALS), round(float(xy[1]), POSITION_DECIMALS),
                                   round(depth, POSITION_DECIMALS), twist_deg=p.twist_deg, lean_deg=p.lean_deg,
                                   azimuth_deg=p.azimuth_deg, dwell=0, step_mm=q.step_mm)
        return body[:j + 1] + [point] + body[j + 1:]

    @staticmethod
    def check_leans(body: Sequence[ProgramKeypoint], indices: Sequence[int], rule: LeanDepthRule) -> None:
        """Refuses a lean of the keypoints `indices` whose anchor lead exceeds `MAX_LEAD` (module docstring)."""
        heading = TiltMacros.headings(body)
        for i in indices:
            k = body[i]
            if k.lean_deg == 0.0 or float(k.depth_mm) <= 0.0:  # no contact at a lifted keypoint
                continue
            lead = rule.anchor_lead(float(k.depth_mm), k.lean_deg, k.azimuth_deg, heading[i])
            if lead > MAX_LEAD:
                raise ValueError(f"keypoint {i + 1}: lean {k.lean_deg} deg towards azimuth {k.azimuth_deg} deg leads "
                                 f"the anchor against the heading {heading[i].round(3).tolist()} by {lead:.2f} of the "
                                 f"lag (ISSUE-061)")

    @staticmethod
    def compensate(body: Sequence[ProgramKeypoint], rule: LeanDepthRule, centre: bool,
                   indices: Sequence[int] | None = None) -> list[ProgramKeypoint]:
        """The depth rule (and with `centre` the band's centre line) on the leaned keypoints `indices` (None: every
        keypoint with a lean); their depths are taken as the vertical handle's."""
        out = list(body)
        heading = TiltMacros.headings(out)
        chosen = range(len(out)) if indices is None else indices
        for i in chosen:
            k = out[i]
            if k.lean_deg == 0.0:
                continue
            m = heading[i]
            depth = rule.depth_mm(float(k.depth_mm), k.lean_deg, k.azimuth_deg, m)
            xy = k.xy_mm()
            if centre:
                left = np.array([m[1], -m[0]])
                xy = xy - rule.band_shift_mm(depth, k.lean_deg, k.azimuth_deg, m) * left
            out[i] = ProgramKeypoint.of(round(float(xy[0]), POSITION_DECIMALS),
                                        round(float(xy[1]), POSITION_DECIMALS), depth, twist_deg=k.twist_deg,
                                        lean_deg=k.lean_deg, azimuth_deg=k.azimuth_deg, dwell=k.dwell,
                                        step_mm=k.step_mm)
        return out

    @staticmethod
    def lean_span(body: Sequence[ProgramKeypoint], span: LeanSpan, rule: LeanDepthRule, compensated: bool,
                  centre: bool) -> list[ProgramKeypoint]:
        out = list(body)
        arc = TiltMacros.arc_lengths(out)
        snapped = [float(arc[int(np.argmin(np.abs(arc - b)))]) if float(np.min(np.abs(arc - b))) <= SNAP_MM else b
                   for b in span.boundaries()]
        span = LeanSpan(*snapped, lean_deg=span.lean_deg, azimuth_deg=span.azimuth_deg)
        for s in span.boundaries():
            out = TiltMacros._insert(out, s)
        arc = TiltMacros.arc_lengths(out)
        inside = []
        bounds = np.array(span.boundaries())
        for i, k in enumerate(out):
            s = float(arc[i])
            near = int(np.argmin(np.abs(bounds - s)))
            if abs(float(bounds[near]) - s) <= BOUNDARY_MM:  # an inserted boundary point, its position rounded
                s = float(bounds[near])
            if span.start_mm <= s <= span.stop_mm:
                lean = round(span.lean_at(s), LEAN_DECIMALS)
                out[i] = ProgramKeypoint(x_mm=k.x_mm, y_mm=k.y_mm, depth_mm=k.depth_mm, twist_deg=k.twist_deg,
                                         lean_deg=lean, azimuth_deg=span.azimuth_deg if lean > 0.0 else 0.0,
                                         dwell=k.dwell, step_mm=k.step_mm)
                inside.append(i)
        TiltMacros.check_leans(out, inside, rule)
        return TiltMacros.compensate(out, rule, centre, inside) if compensated else out

    @staticmethod
    def side_entry(body: Sequence[ProgramKeypoint], cut_xy: np.ndarray, cut_mm: float, lean_deg: float,
                   azimuth_deg: float, land_depth_mm: float, head_depth_mm: float | None, straighten_mm: float,
                   step_mm: float, rule: LeanDepthRule, compensated: bool, centre: bool,
                   press_mm: float = 0.0) -> list[ProgramKeypoint]:
        if cut_mm <= 0.0 or straighten_mm <= 0.0:
            raise ValueError(f"cut {cut_mm} mm, straighten {straighten_mm} mm: expected > 0")
        c = np.asarray(cut_xy, dtype=float)
        c = c / np.linalg.norm(c)
        a = body[0]
        land_xy = a.xy_mm() - cut_mm * c
        land = ProgramKeypoint.of(round(float(land_xy[0]), POSITION_DECIMALS),
                                  round(float(land_xy[1]), POSITION_DECIMALS), land_depth_mm, twist_deg=a.twist_deg,
                                  dwell=0, step_mm=None)
        head = a.depth_mm if head_depth_mm is None else head_depth_mm
        cut = ProgramKeypoint.of(a.x_mm, a.y_mm, head, twist_deg=a.twist_deg, dwell=a.dwell, step_mm=step_mm)
        stroke = [land, cut] + list(body[1:])
        cut_arc = float(np.linalg.norm(a.xy_mm() - land_xy))
        stop = cut_arc + straighten_mm
        if press_mm != 0.0:
            stroke = TiltMacros._pressed_aside(stroke, body, cut_arc, stop, press_mm, azimuth_deg)
        span = LeanSpan(start_mm=0.0, full_mm=0.0, end_mm=cut_arc, stop_mm=stop, lean_deg=lean_deg,
                        azimuth_deg=azimuth_deg)
        return TiltMacros.lean_span(stroke, span, rule, compensated, centre)

    @staticmethod
    def _pressed_aside(stroke: list[ProgramKeypoint], body: Sequence[ProgramKeypoint], cut_arc: float, stop: float,
                       press_mm: float, azimuth_deg: float) -> list[ProgramKeypoint]:
        """`side_entry`'s press offset: the landing, the head and the straightening keypoints moved towards the lean
        side across the body's first heading, by `press_mm` up to the head and fading linearly to 0 at `stop`."""
        m = TiltMacros.headings(body)[0]
        t = LeanDepthRule.lean_dir(azimuth_deg)
        across = t - float(t @ m) * m
        if float(np.linalg.norm(across)) < 1e-6:
            raise ValueError("a press offset needs a lean with a component across the body")
        across = across / float(np.linalg.norm(across))
        stroke = TiltMacros._insert(stroke, stop)
        arc = TiltMacros.arc_lengths(stroke)
        out = []
        for k, s in zip(stroke, arc):
            share = 1.0 if s <= cut_arc else max(0.0, (stop - float(s)) / (stop - cut_arc))
            if share <= 0.0:
                out.append(k)
                continue
            xy = k.xy_mm() + press_mm * share * across
            out.append(k.moved(round(float(xy[0]), POSITION_DECIMALS), round(float(xy[1]), POSITION_DECIMALS)))
        return out

    @staticmethod
    def deepest(body: Sequence[ProgramKeypoint]) -> int:
        """Index of the first keypoint of the largest depth."""
        depths = [float(k.depth_mm) for k in body]
        return int(np.argmax(depths))

    @staticmethod
    def side_dot(body: Sequence[ProgramKeypoint], lean_deg: float, azimuth_deg: float, straighten_mm: float,
                 rule: LeanDepthRule, compensated: bool, centre: bool) -> list[ProgramKeypoint]:
        s_p = float(TiltMacros.arc_lengths(body)[TiltMacros.deepest(body)])
        span = LeanSpan(start_mm=0.0, full_mm=0.0, end_mm=s_p, stop_mm=s_p + straighten_mm, lean_deg=lean_deg,
                        azimuth_deg=azimuth_deg)
        return TiltMacros.lean_span(body, span, rule, compensated, centre)

    @staticmethod
    def spread_foot(body: Sequence[ProgramKeypoint], ramp_mm: float, hold_mm: float, lean_deg: float,
                    azimuth_deg: float, straighten_mm: float, rule: LeanDepthRule, compensated: bool,
                    centre: bool) -> list[ProgramKeypoint]:
        s_f = float(TiltMacros.arc_lengths(body)[TiltMacros.deepest(body)])
        span = LeanSpan(start_mm=max(s_f - ramp_mm, 0.0), full_mm=s_f, end_mm=s_f + hold_mm,
                        stop_mm=s_f + hold_mm + straighten_mm, lean_deg=lean_deg, azimuth_deg=azimuth_deg)
        return TiltMacros.lean_span(body, span, rule, compensated, centre)
