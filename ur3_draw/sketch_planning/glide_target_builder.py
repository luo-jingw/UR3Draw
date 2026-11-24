"""Pencil target rows in which strokes land and lift while moving and hops between strokes are arcs.

`GlideTargetBuilder(canvas, pencil, motion, force, glide).build(strokes)` -> `SketchPlan`, the rows of the strokes in
order in the UR3 painter frame (z = paper top - press depth, one row per control step), like `SketchTargetBuilder`
but without stationary vertical moves:
1. the first row is above the first stroke's start at `lift_height`; the tip goes straight down to the paper top,
   `approach_step` per row;
2. each stroke is first extended by `extend` beyond both ends along its end segments (the tails where the pencil
   lands and lifts lie outside the planned line when `extend` equals the entry and exit lengths); the extended
   stroke of length L is a list of knots (arc length s, point, depth): the start at depth 0; the point
   `entry_length` along at full depth; every vertex, and where the force changes the point `FORCE_RAMP` past the
   vertex (the depth moves over that stretch, as in `SketchTargetBuilder`); the point `exit_length` before the end at
   full depth; the end at depth 0. Full depth is `pencil.depth_for` of the segment's force (`SketchStroke.forces`,
   the builder's `force` when None); each knot's depth is that times clip(min(s / `entry_length`, (L - s) /
   `exit_length`), 0, 1), so a stroke shorter than `entry_length` + `exit_length` stays shallower. Between two knots,
   max(ceil(xy distance / `spacing`), ceil(|z change| / z step)) rows (at least one) equally spaced, depth linear;
   the z step is `plunge_step` going down and `rise_step` going up, the vertical speeds the arm tracks (at one row
   for a whole landing or lift the arm still pressed on 911 of 1,024 hop rows and drew hooks between lines). On a
   contour stroke (`SketchStroke.kind` CONTOUR) the xy step is `contour_spacing` instead of `spacing` when set, and
   the row where the stroke lands (its start at the paper top) and the row on each vertex of the stroke that turns
   by at least `corner_angle` are held for `corner_dwell` more rows: the arm lags the rows, and without the hold it
   lands while still moving the previous way and curves into the stroke, or cuts the corner;
3. from a stroke's end (at the paper top) to the next start (at the paper top) the tip passes the apex above the hop's
   middle at height h = clip(`hop_ratio` x hop length, `hop_min`, `hop_max`): two straight moves, each in
   max(ceil(xy distance / `travel_step`), ceil(h / z step)) rows (z step `rise_step` up, `approach_step` down);
4. after the last stroke the tip goes straight up to `lift_height`, `travel_step` per row;
5. station visits (`SketchStrokes.events`, `ToolEvent`): after stroke `after_stroke` (before the first stroke for -1)
   the tip rises straight up to `VISIT_CLEARANCE` above the higher of where it is and the event's touch point, moves
   across at that height, goes straight down onto the touch point, stays there `dwell_rows` + `EXTRA_DWELL` rows (the
   arm settles before the ink counts the dwell) and rises straight up again, each move at most `travel_step` in xy and
   the z steps; the next stroke's hop starts there. A plan that begins with a visit starts above its touch point at
   `lift_height`. Without events the rows are those of steps 1–4.
Planned depth, stroke index (the stroke whose knots a row interpolates while its depth is positive, `AIR` otherwise)
and the depth lead are as in `SketchTargetBuilder`. Yaw offsets: zeros, or with `follow_base` the base joint angle
of each row's tip minus that of the canvas centre, so that the round pencil turns with the base and the last wrist
joint does not counter-rotate. With the tool vertical the wrist axis lies `base_offset` beside the vertical plane of
the base joint, so the base angle of a tip at painter (x, y) (origin at the base, r = hypot(x, y)) is
atan2(y, x) + asin(`base_offset` / r) plus a constant. On the right arm's branch (`PenIK`) a fit of the base joint
against 9,559 rows of an arm copy gave `base_offset` −0.112 m with a residual of 0.00014 rad std, the UR3's d4
(0.11235 m); atan2 alone left 64 % of the wrist 3 travel.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.sketch_planner import CONTOUR, SketchStrokes
from ur3_draw.sketch_planning.sketch_target_builder import (AIR, FORCE_RAMP, ROW_EPS, SAME_POINT, SketchPlan,
                                                            SketchTargetBuilder)
from ur3_draw.sketch_planning.tool_events import ToolEvent

VISIT_CLEARANCE: float = 0.01  # m above the higher of the tip and the touch point while moving to a station
EXTRA_DWELL: int = 3  # rows on a station beyond the event's dwell rows


@dataclass(frozen=True)
class GlideSettings:
    entry_length: float  # m, the depth rises from 0 to the stroke's depth over this length from the start
    exit_length: float  # m, the depth falls to 0 over this length before the end
    hop_ratio: float  # hop height = clip(hop_ratio x hop length, hop_min, hop_max)
    hop_min: float  # m
    hop_max: float  # m
    follow_base: bool  # tool yaw follows the base angle of the tip (round pencil)
    extend: float  # m, each stroke is extended by this beyond both ends before the entry and exit are laid out
    base_offset: float  # m, signed offset of the wrist axis from the base joint's vertical plane (follow_base)
    contour_spacing: float | None  # m, xy step per row along contour strokes; None: the motion's spacing
    corner_dwell: int  # rows a contour stroke's row is held where it lands and on a vertex turning >= corner_angle
    corner_angle: float  # rad

    @staticmethod
    def default() -> "GlideSettings":
        return GlideSettings(entry_length=0.001, exit_length=0.001, hop_ratio=0.25, hop_min=0.001, hop_max=0.003,
                             follow_base=True, extend=0.001, base_offset=-0.11235, contour_spacing=0.001,
                             corner_dwell=6, corner_angle=0.5)


class GlideTargetBuilder(SketchTargetBuilder):
    def __init__(self, canvas: CanvasConfig, pencil: PencilConfig, motion: MotionSettings, force: float,
                 glide: GlideSettings) -> None:
        super().__init__(canvas, pencil, motion, force)
        g = glide
        if g.entry_length <= 0.0 or g.exit_length <= 0.0 or not 0.0 < g.hop_min <= g.hop_max or g.hop_ratio < 0.0:
            raise ValueError("entry_length > 0, exit_length > 0, 0 < hop_min <= hop_max, hop_ratio >= 0 required")
        if g.extend < 0.0:
            raise ValueError("extend must be non-negative")
        if (g.contour_spacing is not None and g.contour_spacing <= 0.0) or g.corner_dwell < 0:
            raise ValueError("contour_spacing > 0 (or None) and corner_dwell >= 0 required")
        self.glide = glide

    def build(self, strokes: SketchStrokes) -> SketchPlan:
        if not strokes.strokes:
            raise ValueError("no strokes to plan")
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        visits: dict[int, list[ToolEvent]] = {}
        for event in strokes.events:
            if event.after_stroke >= len(strokes.strokes):
                raise ValueError(f"event after stroke {event.after_stroke} of {len(strokes.strokes)}")
            visits.setdefault(event.after_stroke, []).append(event)
        first = self._extended(np.asarray(strokes.strokes[0].points, dtype=float))[0]
        rows: list[np.ndarray]
        owner: list[int] = [AIR]
        if -1 in visits:
            touch = np.asarray(visits[-1][0].touch, dtype=float)
            rows = [np.array([touch[0], touch[1], touch[2] + m.lift_height])]
            for event in visits[-1]:
                self._visit(rows, owner, event)
            self._hop(rows, owner, np.array([first[0], first[1], top]))
        else:
            rows = [np.array([first[0], first[1], top + m.lift_height])]
            self._go(rows, owner, AIR, np.array([first[0], first[1], top]), m.approach_step)
        g = self.glide
        for n, stroke in enumerate(strokes.strokes):
            xy = self._extended(np.asarray(stroke.points, dtype=float))
            if n > 0:
                self._hop(rows, owner, np.array([xy[0][0], xy[0][1], top]))
            contour = stroke.kind == CONTOUR
            spacing = g.contour_spacing if contour and g.contour_spacing is not None else m.spacing
            corners = self._corners(xy) if contour and g.corner_dwell > 0 else np.zeros((0, 2))
            if contour:
                for _ in range(g.corner_dwell):
                    rows.append(rows[-1].copy())
                    owner.append(AIR)
            for point, depth in self._knots(xy, stroke.forces)[1:]:
                self._move(rows, owner, n, np.array([point[0], point[1], top - depth]), spacing, m.plunge_step,
                           m.rise_step)
                if len(corners) and float(np.min(np.linalg.norm(corners - point, axis=1))) <= SAME_POINT:
                    for _ in range(g.corner_dwell):
                        rows.append(rows[-1].copy())
                        owner.append(n)
            for event in visits.get(n, []):
                self._visit(rows, owner, event)
        end = self._extended(np.asarray(strokes.strokes[-1].points, dtype=float))[-1]
        if len(strokes.strokes) - 1 in visits:
            end = rows[-1][:2]
        self._go(rows, owner, AIR, np.array([end[0], end[1], top + m.lift_height]), m.travel_step)
        painter = np.array(rows)
        depth = np.maximum(0.0, top - painter[:, 2])
        stroke_index = np.where(depth > 0.0, np.array(owner, dtype=np.int64), AIR)
        commanded = painter.copy()
        if m.depth_lead_steps > 0:
            lead = np.minimum(np.arange(len(painter)) + m.depth_lead_steps, len(painter) - 1)
            commanded[:, 2] = painter[lead, 2]
        yaw = self.yaw_of(painter)
        return SketchPlan(targets_burger=self.canvas.canvas_map.to_burger(commanded), depth=depth,
                          stroke_index=stroke_index, yaw=yaw, strokes=strokes)

    def yaw_of(self, painter: np.ndarray) -> np.ndarray:
        """(T,) yaw offsets of rows at painter positions (T, 3): zeros, or with `follow_base` the base angle of each
        row's tip minus that of the canvas centre."""
        painter = np.asarray(painter, dtype=float).reshape(-1, 3)
        if not self.glide.follow_base:
            return np.zeros(len(painter))
        cx, cy = self.canvas.canvas_map.ur3_centre_xy
        return self._base_angle(painter[:, 0], painter[:, 1]) - self._base_angle(np.array([cx]), np.array([cy]))[0]

    def transit(self, start: np.ndarray, target: np.ndarray) -> np.ndarray:
        """(n, 3) painter rows in the air from `start` (not included) to `target` (3,): straight up or down to the
        higher of the two heights, across, then straight to `target`, each row at most `travel_step` in xy and the z
        steps of the motion settings."""
        m = self.motion
        start = np.asarray(start, dtype=float)
        target = np.asarray(target, dtype=float)
        high = max(float(start[2]), float(target[2]))
        rows: list[np.ndarray] = [start]
        owner: list[int] = [AIR]
        for point in (np.array([start[0], start[1], high]), np.array([target[0], target[1], high]), target):
            self._move(rows, owner, AIR, point, m.travel_step, m.approach_step, m.rise_step)
        return np.array(rows[1:]).reshape(-1, 3)

    def _visit(self, rows: list[np.ndarray], owner: list[int], event: ToolEvent) -> None:
        """Rows of one station visit (module docstring, step 5)."""
        m = self.motion
        touch = np.asarray(event.touch, dtype=float)
        start = rows[-1]
        clear = max(float(start[2]), float(touch[2])) + VISIT_CLEARANCE
        for target in (np.array([start[0], start[1], clear]), np.array([touch[0], touch[1], clear]), touch):
            self._move(rows, owner, AIR, target, m.travel_step, m.approach_step, m.rise_step)
        for _ in range(event.dwell_rows + EXTRA_DWELL):
            rows.append(touch.copy())
            owner.append(AIR)
        self._move(rows, owner, AIR, np.array([touch[0], touch[1], clear]), m.travel_step, m.approach_step,
                   m.rise_step)

    def _base_angle(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Base joint angle (up to a constant) of tips at painter (x, y) with the tool vertical."""
        return np.arctan2(y, x) + np.arcsin(self.glide.base_offset / np.hypot(x, y))

    def _extended(self, xy: np.ndarray) -> np.ndarray:
        """`xy` (N, 2) with its first and last points moved `extend` outwards along the end segments."""
        out = xy.copy()
        d = self.glide.extend
        if d > 0.0:
            head = xy[0] - xy[1]
            tail = xy[-1] - xy[-2]
            out[0] = xy[0] + d * head / max(float(np.linalg.norm(head)), SAME_POINT)
            out[-1] = xy[-1] + d * tail / max(float(np.linalg.norm(tail)), SAME_POINT)
        return out

    def _knots(self, xy: np.ndarray, forces: tuple[float, ...] | None) -> list[tuple[np.ndarray, float]]:
        """(point, depth) knots of one stroke (step 2), in order along it."""
        g = self.glide
        if forces is None:
            presses = [self.press_depth] * (len(xy) - 1)
        else:
            if len(forces) != len(xy) - 1:
                raise ValueError(f"{len(forces)} forces for {len(xy) - 1} segments")
            presses = [self.pencil.depth_for(f) for f in forces]
        lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(lengths)]
        total = float(arc[-1])
        base: list[tuple[float, float]] = []  # (s, full depth) breakpoints, depth linear between them
        for j, press in enumerate(presses):
            if j == 0:
                base.append((0.0, press))
            elif press != presses[j - 1]:
                base.append((float(arc[j]), presses[j - 1]))
                base.append((float(min(arc[j] + FORCE_RAMP, arc[j + 1])), press))
        base.append((total, presses[-1]))
        marks = sorted({0.0, total, min(g.entry_length, total), max(total - g.exit_length, 0.0),
                        *(float(s) for s in arc), *(s for s, _ in base)})
        s_base = np.array([s for s, _ in base])
        d_base = np.array([d for _, d in base])
        knots = []
        for s in marks:
            full = float(np.interp(s, s_base, d_base))
            taper = float(np.clip(min(s / g.entry_length, (total - s) / g.exit_length), 0.0, 1.0))
            point = np.array([np.interp(s, arc, xy[:, 0]), np.interp(s, arc, xy[:, 1])])
            knots.append((point, full * taper))
        return knots

    def _corners(self, xy: np.ndarray) -> np.ndarray:
        """(K, 2) inner vertices of `xy` (N, 2) whose direction turns by at least `corner_angle` (step 2)."""
        if len(xy) < 3:
            return np.zeros((0, 2))
        a = np.diff(xy, axis=0)
        u, v = a[:-1], a[1:]
        cos = (u * v).sum(axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), SAME_POINT ** 2)
        turn = np.arccos(np.clip(cos, -1.0, 1.0))
        return xy[1:-1][turn >= self.glide.corner_angle]

    def _move(self, rows: list[np.ndarray], owner: list[int], stroke: int, target: np.ndarray, xy_step: float,
              down_step: float, up_step: float) -> None:
        """Rows to `target` (3,), each moving at most `xy_step` in xy and `down_step` / `up_step` in z, xyz linear."""
        start = rows[-1]
        if float(np.linalg.norm(target - start)) <= SAME_POINT:
            return
        dz = float(target[2] - start[2])
        n = max(1, int(np.ceil(float(np.linalg.norm(target[:2] - start[:2])) / xy_step - ROW_EPS)),
                int(np.ceil(abs(dz) / (up_step if dz > 0.0 else down_step) - ROW_EPS)))
        for k in range(1, n + 1):
            rows.append(start + (target - start) * k / n)
            owner.append(stroke)

    def _hop(self, rows: list[np.ndarray], owner: list[int], target: np.ndarray) -> None:
        """From the last row (a stroke's end at the paper top) through the arc's apex to `target` (step 3)."""
        g = self.glide
        start = rows[-1]
        length = float(np.linalg.norm(target[:2] - start[:2]))
        height = float(np.clip(g.hop_ratio * length, g.hop_min, g.hop_max))
        apex = np.r_[0.5 * (start[:2] + target[:2]), max(start[2], target[2]) + height]
        m = self.motion
        self._move(rows, owner, AIR, apex, m.travel_step, m.approach_step, m.rise_step)
        self._move(rows, owner, AIR, target, m.travel_step, m.approach_step, m.rise_step)
