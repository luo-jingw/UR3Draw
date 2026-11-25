"""Handle rows of a contact stroke of a stroke program: the keypoints are the dragged model's ink contact, and the
handle is placed so that the contact follows them (`ContactPathPlanner`, `ur3_draw/brush_planning/contact_path.py`).

`ContactStrokeLayout(brush, paper_top_z, plunge_step, rise_step, arcs).layout(points, kept, arc_margin)` ->
`ContactStroke`.

Inputs: the stroke's keypoints in the painter frame (`ContactPoint`: contact xy, depth, pose, dwell, step), in
writing order, all at depth >= 0, and `kept`, the unit deflection the brush keeps from the previous stroke.

1. Contact samples. Keypoint 0 is sample 0. The segment into keypoint i is split as `ProgramRows.segment` splits a
   handle segment: n = ceil(max(|xy move|, |depth change|) / step) parts (one with step None), linear in xy, depth
   and pose, the last exactly at the keypoint. A keypoint at the position of the previous one (xy move at most
   `SAME_POINT`) adds no sample: its n parts are rows held at the current sample, the depth going to the keypoint's
   (a press or a lift in place). A keypoint's `dwell` adds rows held at its sample at its depth.
2. Handle rows: `ContactPathPlanner.handle_rows` of the samples with their depths and the lag r(d) = lag_touch +
   k_lag min(d, max_depth), then the construction of `BrushTargetBuilder` with a contact path (`docs/ur3_brush.md` ->
   Contact path, steps 1-4): touch-down at h = c_0 - r(d_t) u (u = `kept`, d_t = min(`plunge_step`, d_0)), the swing
   about c_0 at d_t from -u to the lead t_0, the plunge to d_0 at `plunge_step` per row with the handle at
   c_0 + r(d) t_0; per sample its row (sample 0: the last plunge row), the rows held at it (handle at c_k + r(d') t_k)
   and its corner-arc rows; the rise in place from the last row's depth to 0 at `rise_step` per row with the handle at
   c + r(d) t of the last sample. A stroke whose first sample has depth 0 starts at its first row, without touch-down.
   The slow step of `ArmLagSettings` is not applied: a program sets the speed through its keypoints' steps.
   The corner arc of a sample swings at the depth of the sample's last row before it: the sample's depth, or the depth
   of its last held row when held rows change the depth (a press or a lift in place before the turn, 顿笔 or 提 then
   折), with the handle on the circle of the lag at that depth in the arc's directions and in that row's pose (a twist
   or lean set at the press or lift is kept through the turn). Without such held rows the arc rows are those of
   `ContactPathPlanner`, as in the builder. When the segment that made the sample has a step below
   the arc spacing, the move into each arc row is split into rows of at most that step (on the chord, inside the
   arc's circle), as the builder splits the arc rows of a sample at its slow step. `arc_margin` (m, >= 0, default 0)
   places every arc row at the lag of the arc's depth plus the margin from the planted contact, the handle outside
   the lag circle, so that the sub-steps between arc rows and a handle cutting the arc stay outside it; 0 gives the
   rows above, bit for bit.
3. Poses: the touch-down, swing and plunge rows take sample 0's pose, held rows their own, arc rows the pose of the
   row before the arc (the sample's, or its last held row's), the rise rows the pose of the stroke's last row.

Lean. The dragged model pursues the contact with the lean anchor A, where the handle axis meets the paper plane
(`DraggedFootprintModel`: A = h + t d tan(beta) for the tip site h at depth d, the top leaning by beta towards
t = (cos phi, sin phi)), so the rows above place A: `HandleRow.xyz` holds the anchor's xy and the tip site's z, which
for a vertical handle is the tip site itself. `ProgramCompiler` moves each pressed row's tip site to A - t d tan(beta).

`ContactStroke.kept` is the deflection the next stroke starts from, the model's deflection after the last pressed row
(it is kept in the air): -t of that row for a vertical handle there (as the builder); for a leaned one the direction
from the ferrule's xy F = A + t (L sin(beta) - d tan(beta)) (L the brush's `tuft_length`) to the contact, which then
lies at the last contact sample (the rise holds it there), the row's own lean, depth and anchor.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_planning.contact_path import ContactPathPlanner
from ur3_draw.brush_planning.program_rows import ROW_EPS, SAME_POINT, ProgramPose
from ur3_draw.config.brush_config import BrushConfig

NO_KEYPOINT: int = -1  # `HandleRow.keypoint` of a row that reaches no keypoint


@dataclass(frozen=True)
class ContactPoint:
    xy: np.ndarray  # (2,) painter m, the ink contact
    depth: float  # m, >= 0
    pose: ProgramPose
    dwell: int
    step: float | None  # m, largest xy move or depth change per part of the segment into the point; None: one part


@dataclass(frozen=True)
class HandleRow:
    xyz: np.ndarray  # (3,) painter m: xy of the handle axis at the paper plane (the lean anchor), z of the tip site
    pose: ProgramPose
    keypoint: int  # index of the keypoint this row reaches, `NO_KEYPOINT` otherwise


@dataclass(frozen=True)
class ContactStroke:
    rows: tuple[HandleRow, ...]  # in writing order, from the touch-down to the end of the rise
    contact_xy: np.ndarray  # (N, 2) painter m, the contact samples
    kept: np.ndarray  # (2,) unit deflection kept for the next stroke


@dataclass(frozen=True)
class _Held:
    depth: float
    pose: ProgramPose
    keypoint: int


class ContactStrokeLayout:
    def __init__(self, brush: BrushConfig, paper_top_z: float, plunge_step: float, rise_step: float,
                 arcs: ContactPathPlanner) -> None:
        if brush.dragged is None:
            raise ValueError("contact positions need the dragged model's lag (BrushConfig.dragged)")
        self.brush = brush
        self.top = paper_top_z
        self.plunge_step = plunge_step
        self.rise_step = rise_step
        self.arcs = arcs

    def lag(self, depth: np.ndarray | float) -> np.ndarray:
        """Dragged contact lag (m) at press depth `depth` (m): lag_touch + k_lag min(max(d, 0), max_depth)."""
        dragged = self.brush.dragged
        if dragged is None:
            raise ValueError("the lag needs the dragged model")
        d = np.clip(np.asarray(depth, dtype=float), 0.0, self.brush.max_depth)
        return dragged.lag_touch + dragged.k_lag * d

    def layout(self, points: list[ContactPoint], kept: np.ndarray, arc_margin: float = 0.0) -> ContactStroke:
        if not (np.isfinite(arc_margin) and arc_margin >= 0.0):
            raise ValueError(f"arc margin {arc_margin} m, expected >= 0")
        xy, depth, pose, held, sample_keypoint, sample_step = self._samples(points)
        cr = self.arcs.handle_rows(xy, depth, self.lag(depth))
        top = self.top
        lead = (cr.handle_xy - xy[cr.sample_of_row]) / self.lag(cr.depth)[:, None]
        rows: list[HandleRow] = []
        d0 = float(cr.depth[0])
        if d0 > 0.0:
            touch = min(self.plunge_step, d0)
            start = xy[0] - float(self.lag(touch)) * kept
            rows.append(HandleRow(np.array([start[0], start[1], top - touch]), pose[0], NO_KEYPOINT))
            radius = float(self.lag(touch))
            turn = ContactPathPlanner.signed_angle(-kept, lead[0])
            for direction in self.arcs.arc_directions(-kept, turn, radius):
                p = xy[0] + radius * direction
                rows.append(HandleRow(np.array([p[0], p[1], top - touch]), pose[0], NO_KEYPOINT))
            n = int(np.ceil((d0 - touch) / self.plunge_step - ROW_EPS))
            for j in range(1, n + 1):
                d = touch + (d0 - touch) * j / n
                p = xy[0] + float(self.lag(d)) * lead[0]
                rows.append(HandleRow(np.array([p[0], p[1], top - d]), pose[0], NO_KEYPOINT))
            last = rows[-1]
            rows[-1] = HandleRow(last.xyz, last.pose, sample_keypoint[0])
        else:
            h = cr.handle_xy[0]
            rows.append(HandleRow(np.array([h[0], h[1], top - d0]), pose[0], sample_keypoint[0]))
        pressed_lead = kept * -1.0
        for k in range(len(xy)):
            served = np.flatnonzero(cr.sample_of_row == k)
            main = int(served[0])
            if k > 0:
                h = cr.handle_xy[main]
                rows.append(HandleRow(np.array([h[0], h[1], top - cr.depth[main]]), pose[k], sample_keypoint[k]))
            if cr.depth[main] > 0.0:
                pressed_lead = lead[main]
            arc_depth = float(cr.depth[main])
            arc_pose = pose[k]
            for row in held[k]:
                p = xy[k] + float(self.lag(row.depth)) * lead[main]
                rows.append(HandleRow(np.array([p[0], p[1], top - row.depth]), row.pose, row.keypoint))
                arc_depth = row.depth
                arc_pose = row.pose
                if row.depth > 0.0:
                    pressed_lead = lead[main]
            for i in served[1:]:
                h = cr.handle_xy[i]
                if arc_depth != cr.depth[i] or arc_margin > 0.0:
                    h = xy[k] + (float(self.lag(arc_depth)) + arc_margin) * lead[i]
                arc_row = np.array([h[0], h[1], top - arc_depth])
                step = sample_step[k]
                if step is not None and step < self.arcs.spacing:
                    start = rows[-1].xyz
                    n = max(1, int(np.ceil(float(np.linalg.norm(arc_row[:2] - start[:2])) / step - ROW_EPS)))
                    for j in range(1, n):
                        rows.append(HandleRow(start + (arc_row - start) * j / n, arc_pose, NO_KEYPOINT))
                rows.append(HandleRow(arc_row, arc_pose, NO_KEYPOINT))
                if arc_depth > 0.0:
                    pressed_lead = lead[i]
        last_row = rows[-1]
        last_depth = max(0.0, top - float(last_row.xyz[2]))
        end = xy[cr.sample_of_row[-1]]
        end_lead = lead[-1]
        n = int(np.ceil(last_depth / self.rise_step - ROW_EPS))
        for j in range(1, n + 1):
            d = last_depth * (1.0 - j / n)
            p = end + float(self.lag(d)) * end_lead
            rows.append(HandleRow(np.array([p[0], p[1], top - d]), last_row.pose, NO_KEYPOINT))
        if n > 0:
            pressed_lead = end_lead
        return ContactStroke(rows=tuple(rows), contact_xy=xy, kept=self._kept(rows, end, -pressed_lead))

    def _kept(self, rows: list[HandleRow], contact: np.ndarray, vertical: np.ndarray) -> np.ndarray:
        """Deflection after the stroke (module docstring, Lean): `vertical` (-t of the last pressed row) when that row's
        handle is vertical, else the direction from its ferrule to `contact`."""
        pressed = [r for r in rows if self.top - float(r.xyz[2]) > 0.0]
        if not pressed or pressed[-1].pose.lean_deg == 0.0:
            return vertical
        last = pressed[-1]
        depth = min(self.top - float(last.xyz[2]), self.brush.max_depth)
        beta = float(np.radians(last.pose.lean_deg))
        phi = float(np.radians(last.pose.azimuth_deg))
        towards = np.array([np.cos(phi), np.sin(phi)])
        ferrule = last.xyz[:2] + (self.brush.tuft_length * np.sin(beta) - depth * np.tan(beta)) * towards
        trail = np.asarray(contact, dtype=float) - ferrule
        norm = float(np.linalg.norm(trail))
        return vertical if norm <= SAME_POINT else trail / norm

    @staticmethod
    def _samples(points: list[ContactPoint]) -> tuple[np.ndarray, np.ndarray, list[ProgramPose], list[list[_Held]],
                                                     list[int], list[float | None]]:
        """Contact samples (xy, depth, pose), the rows held at each, the keypoint each sample reaches and the step of
        the segment that made it (step 1; None for sample 0)."""
        first = points[0]
        xy: list[np.ndarray] = [np.asarray(first.xy, dtype=float)]
        depth: list[float] = [first.depth]
        pose: list[ProgramPose] = [first.pose]
        held: list[list[_Held]] = [[_Held(first.depth, first.pose, NO_KEYPOINT) for _ in range(first.dwell)]]
        keypoint: list[int] = [0]
        step: list[float | None] = [None]
        prev = first
        for i, point in enumerate(points[1:], start=1):
            move = float(np.linalg.norm(point.xy - prev.xy))
            n = 1
            if point.step is not None:
                n = max(1, int(np.ceil(max(move, abs(point.depth - prev.depth)) / point.step - ROW_EPS)))
            for j in range(1, n + 1):
                d = point.depth if j == n else prev.depth + (point.depth - prev.depth) * j / n
                p = point.pose if j == n else prev.pose.toward(point.pose, j / n)
                reached = i if j == n else NO_KEYPOINT
                if move <= SAME_POINT:
                    held[-1].append(_Held(d, p, reached))
                    continue
                xy.append(np.asarray(point.xy, dtype=float) if j == n else prev.xy + (point.xy - prev.xy) * j / n)
                depth.append(d)
                pose.append(p)
                held.append([])
                keypoint.append(reached)
                step.append(point.step)
            held[-1].extend(_Held(point.depth, point.pose, NO_KEYPOINT) for _ in range(point.dwell))
            prev = point
        return np.array(xy), np.array(depth), pose, held, keypoint, step
