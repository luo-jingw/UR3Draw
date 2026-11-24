"""Brush techniques as keypoint generators for stroke programs (`ur3_draw/brush_planning/stroke_program.py`), in the
glyph frame (mm).

A body is the list of a stroke's keypoints written forward, its path the polyline through their positions (arc length
s from the first keypoint A). A point of the path at arc length s is the keypoint itself when s lies within
`VERTEX_EPS_MM` of a keypoint's arc length, else the linear interpolation between the two keypoints around it (depth
included), with the pose of the earlier one.

`TechniqueMacros`:
- `hidden_entry(body, reverse_mm, depth_mm, step_mm, press_mm, press_step_mm, press_dwell)`, 逆锋入笔 / 藏锋: the
  keypoints before the body. The brush lands on the path at s = `reverse_mm` ahead of A (against the direction it
  then moves), at `depth_mm`; with `press_mm` it presses in place to that depth (`press_step_mm` per row, then
  `press_dwell` rows: GUO25's press before the back-move); then it moves back along the path to A at `depth_mm`
  through the body keypoints passed (`step_mm` per row), and the body follows forward from A. With today's
  `StrokeTechniquePlanner` values (`reverse_mm` the arc length of its touch-down sample, `depth_mm` = `contact_depth`,
  no press) and a body of every sample, the keypoints are its entry rows: the touch-down sample q, then q - 1 ... 1.
- `press(at, depth_mm, step_mm, dwell)`, 顿笔: a keypoint at the position of `at` that presses (or lifts) in place to
  `depth_mm` in rows of at most `step_mm` of depth, then holds `dwell` rows. After today's press sample p with
  d_h = min(head_factor d_p, max_depth), `press_step` and `head_dwell_rows`, its rows are the planner's press rows
  D_p + (d_h - D_p) j / n, j = 1 ... n = ceil(|d_h - D_p| / press_step), and the dwell.
- `return_exit(body, return_mm, step_mm)`, 回锋: the keypoints after the body: back along the path from its last
  keypoint by `return_mm` of arc while the brush lifts; the keypoints are the body keypoints passed and the point at
  s = L - `return_mm`, keypoint j of n at the path's depth there times (1 - j / n) (formed in metres, as the planner
  forms it), so the last lies at depth 0. With
  today's values (`return_mm` the arc length back to its last return sample) and a body of every sample, these are
  the planner's return rows.
- `fold_arc(corner, into_xy, out_xy, radius_mm, step_mm)`, 折笔 for handle positions: the handle swings about the
  planted contact `corner` on the circle of `radius_mm` (the dragged lag at its depth) from the incoming direction
  `into_xy` to the outgoing `out_xy` (unit vectors in the glyph frame, the shorter way), n = ceil(radius |turn| /
  step) keypoints at corner + radius R(turn j / n) into, at the corner's depth: the corner-arc rows of
  `ContactPathPlanner` in the glyph frame. In contact positions a turning keypoint whose turn exceeds the program's
  `arc_threshold_deg` gets these rows from the compiler.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_planning.program_frame import ProgramFrame
from ur3_draw.brush_planning.stroke_program import ProgramKeypoint

VERTEX_EPS_MM: float = 1e-6  # mm, a path point this close in arc length to a keypoint is that keypoint
ARC_EPS: float = 1e-9  # rows per arc length rounding tolerance (as `ContactPathPlanner`)


@dataclass(frozen=True)
class _PathPoint:
    keypoint: ProgramKeypoint
    vertex: int  # index of the body keypoint it is, -1 for an interpolated point


class TechniqueMacros:
    @staticmethod
    def arc_lengths(body: Sequence[ProgramKeypoint]) -> np.ndarray:
        """(K,) mm, arc length of each body keypoint along the path from the first."""
        xy = np.array([k.xy_mm() for k in body])
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    @staticmethod
    def point_at(body: Sequence[ProgramKeypoint], s: float) -> _PathPoint:
        """The path point at arc length `s` (mm, clipped to the path)."""
        arc = TechniqueMacros.arc_lengths(body)
        s = min(max(s, 0.0), float(arc[-1]))
        nearest = int(np.argmin(np.abs(arc - s)))
        if abs(float(arc[nearest]) - s) <= VERTEX_EPS_MM:
            return _PathPoint(keypoint=body[nearest], vertex=nearest)
        j = int(np.searchsorted(arc, s)) - 1
        a = (s - float(arc[j])) / float(arc[j + 1] - arc[j])
        p, q = body[j], body[j + 1]
        xy = (1.0 - a) * p.xy_mm() + a * q.xy_mm()
        depth = (1.0 - a) * float(p.depth_mm) + a * float(q.depth_mm)
        return _PathPoint(keypoint=p.moved(float(xy[0]), float(xy[1])).with_values(depth, p.dwell, p.step_mm),
                          vertex=-1)

    @staticmethod
    def hidden_entry(body: Sequence[ProgramKeypoint], reverse_mm: float, depth_mm: float, step_mm: float | None,
                     press_mm: float | None = None, press_step_mm: float | None = None,
                     press_dwell: int = 0) -> list[ProgramKeypoint]:
        if reverse_mm <= 0.0:
            raise ValueError(f"reverse length {reverse_mm} mm, expected > 0")
        arc = TechniqueMacros.arc_lengths(body)
        land = TechniqueMacros.point_at(body, reverse_mm)
        out = [land.keypoint.with_values(depth_mm, 0, step_mm)]
        if press_mm is not None:
            if press_step_mm is None:
                raise ValueError("a press at the landing needs its step")
            out.append(TechniqueMacros.press(out[0], press_mm, press_step_mm, press_dwell))
        last = land.vertex - 1 if land.vertex >= 0 else int(np.searchsorted(arc, reverse_mm)) - 1
        for j in range(last, 0, -1):
            out.append(body[j].with_values(depth_mm, 0, step_mm))
        return out

    @staticmethod
    def press(at: ProgramKeypoint, depth_mm: float, step_mm: float, dwell: int) -> ProgramKeypoint:
        return at.with_values(depth_mm, dwell, step_mm)

    @staticmethod
    def return_exit(body: Sequence[ProgramKeypoint], return_mm: float, step_mm: float | None) -> list[ProgramKeypoint]:
        if return_mm <= 0.0:
            raise ValueError(f"return length {return_mm} mm, expected > 0")
        arc = TechniqueMacros.arc_lengths(body)
        total = float(arc[-1])
        end = TechniqueMacros.point_at(body, total - return_mm)
        passed = [j for j in range(len(body) - 2, -1, -1) if float(arc[j]) > total - return_mm + VERTEX_EPS_MM]
        points = [body[j] for j in passed] + [end.keypoint]
        n = len(points)
        return [p.with_values(ProgramFrame.millimetres(ProgramFrame.metres(p.depth_mm) * (1.0 - j / n)), 0, step_mm)
                for j, p in enumerate(points, start=1)]

    @staticmethod
    def fold_arc(corner: ProgramKeypoint, into_xy: np.ndarray, out_xy: np.ndarray, radius_mm: float,
                 step_mm: float) -> list[ProgramKeypoint]:
        e_in = np.asarray(into_xy, dtype=float)
        e_out = np.asarray(out_xy, dtype=float)
        e_in = e_in / np.linalg.norm(e_in)
        e_out = e_out / np.linalg.norm(e_out)
        turn = float(np.arctan2(e_in[0] * e_out[1] - e_in[1] * e_out[0], float(np.dot(e_in, e_out))))
        rows = int(np.ceil(radius_mm * abs(turn) / step_mm - ARC_EPS))
        c = corner.xy_mm()
        out = []
        for j in range(1, rows + 1):
            angle = turn * j / rows
            cos, sin = np.cos(angle), np.sin(angle)
            direction = np.array([cos * e_in[0] - sin * e_in[1], sin * e_in[0] + cos * e_in[1]])
            p = c + radius_mm * direction
            out.append(corner.moved(float(p[0]), float(p[1])).with_values(corner.depth_mm, 0, step_mm))
        return out
