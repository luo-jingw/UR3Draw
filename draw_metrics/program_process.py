"""Process diagnostics of a stroke-program run: per keypoint of each stroke, what the arm and the bristles did at the
row the keypoint compiles to, against what the program planned there.

`ProcessMeter(placement).measure(program, plan, planned, trace)` -> `ProgramProcess`:
- `program` (`GlyphProgram`) and `plan` (`ProgramPlan`, its compiled rows): `CompiledStroke.keypoint_rows` is the row at
  which each keypoint is reached (before its dwell rows), `first_row` .. `last_row` the rows the stroke emitted (air
  rows included);
- `planned` (`PlannedRows`): the rows the run was given: for the ideal replay the replay's tips (`PlanInkReplay`) and
  the plan's twist and lean (`PlannedRows.of_replay`); for an arm episode the commanded targets, planned depths, twist
  and lean stored in the episode (`PlannedRows.of_episode`);
- `trace` (`InkTrace`, `draw_metrics/ink_trace.py`): the executed tip given to the ink after each row and the ink
  model's state (contact, deflection, press level, belly radius, bristle reach, pose); for the replay the executed tip
  is the planned one.

All positions are glyph-frame millimetres (x right, y down in the top-down view, origin at the em box's top-left corner:
x_mm = 1000 (painter y - top-left y), y_mm = 1000 (painter x - top-left x)), as the program's keypoints. "Left" of a
direction m = (m_x, m_y) is (m_y, -m_x), the left of the writing direction in the top-down view (the sign of
`GlyphDiagnostics` offsets).

Per keypoint i of a program stroke, at its row r:
- `rows_from_previous`: r - (row of keypoint i - 1); None for the first keypoint;
- tip: planned tip P (the tip site of row r), executed tip E (the tip after step r; NaN for a row not traced); the
  planned motion m is the unit chord from the latest row of the stroke before r whose planned tip lies more than
  `MOVE_EPS` from P[r] (or, for none, to the first such row after r); `tip_lag_mm` = -(E - P) . m (> 0: behind the
  plan), `tip_cross_mm` = (E - P) . left(m);
- depth: planned and executed press depth after row r, and the executed depth when the brush leaves the keypoint,
  after its last held row r + dwell (`depth_leave_mm`; the depth at r without dwell rows);
- contact: the executed contact c (belly centre) after row r, against the keypoint position K. The contact direction
  m_c is, for a contact stroke, the unit direction from the latest earlier keypoint at another position to K (for the
  first, from K to the next keypoint at another position), for a handle stroke m. `contact_lag_mm` = -(c - K) . m_c,
  `contact_cross_mm` = (c - K) . left(m_c). `contact_miss_mm`: the closest approach to K of the executed contact
  path, the polyline through the contacts of consecutive rows (both with a contact) of the stroke within `WINDOW_ROWS`
  of r; `contact_late_rows` the (fractional) row at which the path first comes within `LATE_TOL_MM` of that closest
  approach, minus r (> 0: the contact arrives after the keypoint's row; a stationary contact arrives when it stops).
  For a handle stroke K is the handle position, so the contact error includes the dragged lag. A keypoint whose row
  has no planned depth (a lift-off or air keypoint) plans no contact: its contact lag, cross, miss and late are NaN;
- bristles: `bristle_deg` the angle of the deflection u from the trailing direction -m_c, positive when the bristle tip
  points to the left of m_c (0: trailing, 90: tip on the left, 180: tip leading); `press_level` p, and `press_leave`
  p after the last held row; `radius_mm` the belly radius; `reach_mm` the distance from the belly centre to the bristle
  tip;
- pose: planned and executed twist, lean and azimuth (deg) at row r.
Per stroke (`StrokeProcess`): the pressed rows (planned depth > 0) among its rows, the mean executed-to-planned tip
distance over its traced pressed rows, the largest tip lag, |cross-track error|, contact miss and |depth error| over
its keypoints, whether any of its rows has a planned twist or lean (`posed`), and the executed contact path over its
rows (NaN where lifted).
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.ink_trace import InkTrace
from draw_metrics.program_episode import ProgramEpisode
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramPlan
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.kinematics.painter_frame import PainterFrame

MOVE_EPS: float = 1e-6  # m, planned tip move below which a row does not set the direction of motion
SAME_POSITION_MM: float = 1e-6  # keypoints closer than this share a position (contact direction)
WINDOW_ROWS: int = 10  # rows on each side of a keypoint's row searched for the contact's closest approach
LATE_TOL_MM: float = 0.05  # the contact arrives where its path first comes this close to the closest approach
MM: float = 1e3


@dataclass(frozen=True)
class PlannedRows:
    tip_xyz: np.ndarray  # (T, 3) painter m, the tip site of each row as given to the run
    depth: np.ndarray  # (T,) m, planned press depth
    twist: np.ndarray  # (T,) rad, planned yaw offset from `CanvasConfig.pen_yaw`
    lean: np.ndarray  # (T,) rad
    azimuth: np.ndarray  # (T,) rad

    @staticmethod
    def of_replay(plan: ProgramPlan, replay: PlanInkReplay, frame: PainterFrame) -> "PlannedRows":
        """The rows of the ideal replay: the replay's tips (`PlanInkReplay.tips_world`) and the plan's pose."""
        return PlannedRows(tip_xyz=frame.to_painter(replay.tips_world(plan)), depth=plan.depth, twist=plan.yaw,
                           lean=plan.lean, azimuth=plan.azimuth)

    @staticmethod
    def of_episode(episode: ProgramEpisode, frame: PainterFrame, pen_yaw: float) -> "PlannedRows":
        """The commanded rows of an arm episode."""
        return PlannedRows(tip_xyz=frame.to_painter(episode.targets_world), depth=episode.depth_planned,
                           twist=episode.yaw_planned - pen_yaw, lean=episode.lean_planned,
                           azimuth=episode.azimuth_planned)


@dataclass(frozen=True)
class KeypointProcess:
    keypoint: int  # 0-based within the program stroke
    row: int
    rows_from_previous: int | None
    dwell: int
    position_mm: np.ndarray  # (2,) the keypoint position
    depth_planned_mm: float
    depth_mm: float
    depth_leave_mm: float  # executed depth after the keypoint's last held row
    tip_lag_mm: float
    tip_cross_mm: float
    contact_mm: np.ndarray  # (2,), NaN without a contact
    contact_lag_mm: float
    contact_cross_mm: float
    contact_miss_mm: float
    contact_late_rows: float  # NaN without a contact path in the window
    bristle_deg: float
    press_level: float
    press_leave: float  # press level after the keypoint's last held row
    radius_mm: float
    reach_mm: float
    tip_error_mm: np.ndarray  # (2,) executed - planned tip
    bristle_dir: np.ndarray  # (2,) unit u in the glyph frame, NaN without a contact
    twist_planned_deg: float
    twist_deg: float
    lean_planned_deg: float
    lean_deg: float
    azimuth_planned_deg: float
    azimuth_deg: float

    def to_record(self) -> dict[str, object]:
        v, vs = _Round.value, _Round.values
        return dict(keypoint=self.keypoint, row=self.row, rows_from_previous=self.rows_from_previous,
                    dwell=self.dwell, position_mm=vs(self.position_mm, 3),
                    depth_planned_mm=v(self.depth_planned_mm, 3), depth_mm=v(self.depth_mm, 3),
                    depth_leave_mm=v(self.depth_leave_mm, 3),
                    tip_lag_mm=v(self.tip_lag_mm, 3), tip_cross_mm=v(self.tip_cross_mm, 3),
                    tip_error_mm=vs(self.tip_error_mm, 3), contact_mm=vs(self.contact_mm, 3),
                    contact_lag_mm=v(self.contact_lag_mm, 3), contact_cross_mm=v(self.contact_cross_mm, 3),
                    contact_miss_mm=v(self.contact_miss_mm, 3), contact_late_rows=v(self.contact_late_rows, 1),
                    bristle_deg=v(self.bristle_deg, 1), bristle_dir=vs(self.bristle_dir, 4),
                    press_level=v(self.press_level, 3), press_leave=v(self.press_leave, 3),
                    radius_mm=v(self.radius_mm, 3),
                    reach_mm=v(self.reach_mm, 3), twist_planned_deg=v(self.twist_planned_deg, 2),
                    twist_deg=v(self.twist_deg, 2), lean_planned_deg=v(self.lean_planned_deg, 2),
                    lean_deg=v(self.lean_deg, 2), azimuth_planned_deg=v(self.azimuth_planned_deg, 1),
                    azimuth_deg=v(self.azimuth_deg, 1))


@dataclass(frozen=True)
class StrokeProcess:
    program_stroke: int  # index into the program's strokes
    stroke: int  # glyph stroke written
    positions: str  # "contact" | "handle"
    first_row: int
    last_row: int
    pressed_rows: int
    tip_error_mean_mm: float  # mean |E - P| over the traced pressed rows
    tip_lag_max_mm: float  # largest tip lag over the keypoints
    tip_cross_max_mm: float  # largest |tip cross-track error| over the keypoints
    contact_miss_max_mm: float  # largest contact miss over the keypoints
    depth_error_max_mm: float  # largest |executed - planned depth| over the keypoints
    posed: bool  # a row of the stroke has a planned twist or lean
    keypoints: tuple[KeypointProcess, ...]
    contact_path_mm: np.ndarray  # (first_row .. last_row, 2) executed contact, NaN where lifted

    def to_record(self) -> dict[str, object]:
        path = [None if not np.all(np.isfinite(p)) else [round(float(p[0]), 2), round(float(p[1]), 2)]
                for p in self.contact_path_mm]
        v = _Round.value
        return dict(program_stroke=self.program_stroke, stroke=self.stroke, positions=self.positions,
                    first_row=self.first_row, last_row=self.last_row, pressed_rows=self.pressed_rows,
                    tip_error_mean_mm=v(self.tip_error_mean_mm, 3), tip_lag_max_mm=v(self.tip_lag_max_mm, 3),
                    tip_cross_max_mm=v(self.tip_cross_max_mm, 3), contact_miss_max_mm=v(self.contact_miss_max_mm, 3),
                    depth_error_max_mm=v(self.depth_error_max_mm, 3), posed=self.posed,
                    keypoints=[k.to_record() for k in self.keypoints], contact_path_mm=path)


@dataclass(frozen=True)
class ProgramProcess:
    rows: int
    traced: int
    strokes: tuple[StrokeProcess, ...]  # in program order

    def to_record(self) -> dict[str, object]:
        return dict(rows=self.rows, traced=self.traced, strokes=[s.to_record() for s in self.strokes])


class ProcessMeter:
    def __init__(self, placement: GlyphPlacement) -> None:
        self.placement = placement

    def glyph_mm(self, painter_xy: np.ndarray) -> np.ndarray:
        """(N, 2) painter m -> (N, 2) glyph-frame mm (module docstring); NaN stays NaN."""
        p = np.asarray(painter_xy, dtype=float).reshape(-1, 2)
        corner = self.placement.top_left_xy
        return np.stack([MM * (p[:, 1] - corner[1]), MM * (p[:, 0] - corner[0])], axis=1)

    def measure(self, program: GlyphProgram, plan: ProgramPlan, planned: PlannedRows,
                trace: InkTrace) -> ProgramProcess:
        rows = len(plan.depth)
        if len(planned.depth) != rows or trace.rows != rows:
            raise ValueError(f"{rows} plan rows, {len(planned.depth)} planned, {trace.rows} traced rows")
        if len(program.strokes) != len(plan.strokes):
            raise ValueError(f"{len(program.strokes)} program strokes, {len(plan.strokes)} compiled")
        tips_planned = self.glyph_mm(planned.tip_xyz[:, :2])
        tips = self.glyph_mm(trace.tip_xyz[:, :2])
        contact = self.glyph_mm(trace.contact_xy)
        bristle = np.asarray(trace.bristle_dir, dtype=float)[:, ::-1]  # painter (x, y) -> glyph (y, x) axes
        strokes = []
        for stroke, compiled in zip(program.strokes, plan.strokes):
            first, last = compiled.first_row, compiled.last_row
            positions = np.array([k.xy_mm() for k in stroke.keypoints])
            out = []
            for i, k in enumerate(stroke.keypoints):
                r = int(compiled.keypoint_rows[i])
                m = self._motion(tips_planned, r, first, last)
                mc = self._contact_direction(positions, i) if compiled.positions == "contact" else m
                e = tips[r] - tips_planned[r]
                c = contact[r]
                ce = c - positions[i] if planned.depth[r] > 0.0 else np.full(2, np.nan)
                lo, hi = max(first, r - WINDOW_ROWS), min(last, r + WINDOW_ROWS)
                miss, late = self._approach(contact[lo:hi + 1], positions[i])
                late = late + lo - r
                if planned.depth[r] <= 0.0:
                    miss, late = float("nan"), float("nan")
                u = bristle[r]
                leave = min(r + k.dwell, rows - 1)
                left, left_c = ProcessMeter.left(m), ProcessMeter.left(mc)
                out.append(KeypointProcess(
                    keypoint=i, row=r, rows_from_previous=None if i == 0 else r - int(compiled.keypoint_rows[i - 1]),
                    dwell=k.dwell, position_mm=positions[i], depth_planned_mm=MM * float(planned.depth[r]),
                    depth_mm=MM * float(trace.depth[r]), depth_leave_mm=MM * float(trace.depth[leave]),
                    tip_lag_mm=-float(e @ m), tip_cross_mm=float(e @ left),
                    contact_mm=c, contact_lag_mm=-float(ce @ mc), contact_cross_mm=float(ce @ left_c),
                    contact_miss_mm=miss, contact_late_rows=late,
                    bristle_deg=float(np.degrees(np.arctan2(u @ left_c, -(u @ mc)))),
                    press_level=float(trace.press_level[r]), press_leave=float(trace.press_level[leave]),
                    radius_mm=MM * float(trace.radius[r]),
                    reach_mm=MM * float(trace.reach[r]), tip_error_mm=e, bristle_dir=u,
                    twist_planned_deg=float(np.degrees(planned.twist[r])), twist_deg=float(np.degrees(trace.twist[r])),
                    lean_planned_deg=float(np.degrees(planned.lean[r])), lean_deg=float(np.degrees(trace.lean[r])),
                    azimuth_planned_deg=float(np.degrees(planned.azimuth[r])),
                    azimuth_deg=float(np.degrees(trace.azimuth[r]))))
            span = slice(first, last + 1)
            pressed = planned.depth[span] > 0.0
            error = np.linalg.norm(tips[span] - tips_planned[span], axis=1)[pressed]
            error = error[np.isfinite(error)]
            strokes.append(StrokeProcess(
                program_stroke=compiled.program_stroke, stroke=compiled.stroke, positions=compiled.positions,
                first_row=first, last_row=last, pressed_rows=int(pressed.sum()),
                tip_error_mean_mm=float(error.mean()) if len(error) else float("nan"),
                tip_lag_max_mm=ProcessMeter.nanmax([kp.tip_lag_mm for kp in out]),
                tip_cross_max_mm=ProcessMeter.nanmax([abs(kp.tip_cross_mm) for kp in out]),
                contact_miss_max_mm=ProcessMeter.nanmax([kp.contact_miss_mm for kp in out]),
                depth_error_max_mm=ProcessMeter.nanmax([abs(kp.depth_mm - kp.depth_planned_mm) for kp in out]),
                posed=bool(np.any(planned.twist[span] != 0.0) or np.any(planned.lean[span] != 0.0)),
                keypoints=tuple(out), contact_path_mm=contact[span]))
        return ProgramProcess(rows=rows, traced=trace.traced, strokes=tuple(strokes))

    @staticmethod
    def left(m: np.ndarray) -> np.ndarray:
        """The left of the direction m (2,) in the glyph frame (module docstring)."""
        return np.array([m[1], -m[0]])

    @staticmethod
    def nanmax(values: list[float]) -> float:
        finite = [v for v in values if np.isfinite(v)]
        return float(max(finite)) if finite else float("nan")

    @staticmethod
    def _motion(tips: np.ndarray, r: int, first: int, last: int) -> np.ndarray:
        """Unit planned motion at row r (module docstring); NaN without a move in the stroke's rows."""
        for j in range(r - 1, first - 1, -1):
            d = tips[r] - tips[j]
            n = float(np.linalg.norm(d))
            if n > MOVE_EPS * MM:
                return d / n
        for j in range(r + 1, last + 1):
            d = tips[j] - tips[r]
            n = float(np.linalg.norm(d))
            if n > MOVE_EPS * MM:
                return d / n
        return np.full(2, np.nan)

    @staticmethod
    def _approach(path: np.ndarray, point: np.ndarray) -> tuple[float, float]:
        """Closest approach of the polyline through consecutive finite rows of `path` (N, 2) to `point` (2,), and the
        first fractional index within `LATE_TOL_MM` of it; NaN, NaN without a segment (a single finite row is a
        point)."""
        finite = np.all(np.isfinite(path), axis=1)
        distances: list[tuple[float, float]] = []
        for j in range(len(path)):
            if not finite[j]:
                continue
            if j + 1 < len(path) and finite[j + 1]:
                a, b = path[j], path[j + 1]
                ab = b - a
                length = float(ab @ ab)
                t = 0.0 if length == 0.0 else float(np.clip((point - a) @ ab / length, 0.0, 1.0))
                distances.append((float(np.linalg.norm(a + t * ab - point)), j + t))
            elif j == 0 or not finite[j - 1]:
                distances.append((float(np.linalg.norm(path[j] - point)), float(j)))
        if not distances:
            return float("nan"), float("nan")
        miss = min(d for d, _ in distances)
        return miss, next(at for d, at in distances if d <= miss + LATE_TOL_MM)

    @staticmethod
    def _contact_direction(positions: np.ndarray, i: int) -> np.ndarray:
        """Unit direction into keypoint i from the latest earlier keypoint at another position, or out of it."""
        for j in range(i - 1, -1, -1):
            d = positions[i] - positions[j]
            n = float(np.linalg.norm(d))
            if n > SAME_POSITION_MM:
                return d / n
        for j in range(i + 1, len(positions)):
            d = positions[j] - positions[i]
            n = float(np.linalg.norm(d))
            if n > SAME_POSITION_MM:
                return d / n
        return np.full(2, np.nan)


class _Round:
    """JSON values: rounded floats, NaN as None."""

    @staticmethod
    def value(v: float, digits: int) -> float | None:
        return round(float(v), digits) if np.isfinite(v) else None

    @staticmethod
    def values(a: np.ndarray, digits: int) -> list[float | None]:
        return [_Round.value(float(v), digits) for v in np.asarray(a, dtype=float)]
