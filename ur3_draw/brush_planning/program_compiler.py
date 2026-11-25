"""Compiler of stroke programs (`ur3_draw/brush_planning/stroke_program.py`) to arm rows.

`ProgramCompiler(canvas, brush, model).compile(program)` -> `ProgramPlan`, one row per control step in the UR3
painter frame (z = paper top - depth), converted to BURGER's painter frame as `BrushTargetBuilder` converts its rows,
so a `ProgramPlan` runs where a `BrushPlan` runs: `PlanInkReplay` (`targets_burger`, `depth`, `yaw`) and
`EpisodeRunner.run(sequence, index, yaw)`.

Placement: the em box of side `size_mm` centred on the canvas centre (`GlyphPlacement.centred`, as
`GlyphPlanner.placement`); positions and depths are converted exactly (`ProgramFrame`).

Strokes in program order. Each stroke becomes a list of targets (painter xyz, pose, dwell, step):
- handle positions: one target per keypoint, its position as given;
- contact positions: the handle rows of `ContactStrokeLayout` (`program_contact.py`), each one row, from the
  touch-down to the end of the rise in place, with the stroke's `arc_margin_mm`; the kept deflection u starts as the
  planning model's deflection after `reset` (the bristle direction of a touch-down footprint, as
  `BrushTargetBuilder`) and after each stroke is -t of its last pressed row (contact) or the reverse of the last
  pressed handle move (handle). A contact stroke with `air_twist_kept` takes u turned counter-clockwise by its first
  keypoint's twist minus the twist of the last row before it (the change the travel makes in the air, which turns
  the lifted bunch as `DraggedFootprintModel.set_yaw` does); without it u is used as kept.
Rows (`ProgramRows`), per stroke:
1. air "auto": travel at `lift_height` to above the first target (`travel_step` per row; the episode starts there),
   descent to `approach_height` (`travel_step`), then to the paper top (`approach_step`), or to the first target's
   height when it lies in the air, and `touch_dwell` rows held there; the pose goes to the first target's during the
   travel and is held through the descent. Air "explicit": nothing is added; the first target of the program starts
   the episode;
2. per target: the rows into it (`ProgramRows.segment`, its `step`; a first target that coincides with the end of an
   auto approach adds no row), then `dwell` rows held at it;
3. air "auto": rise from the last row to `approach_height` at `rise_step` per row, then to `lift_height` at
   `travel_step`, the last pose held.
These are the moves of `BrushTargetBuilder` (the same arithmetic), so a program written from a plan's rows compiles
to the same rows (`ProgramExporter`).

Per row: planned depth max(0, paper top - z); stroke index the running number of the program stroke that emitted the
row where the depth is positive, -1 (`AIR`) elsewhere; yaw = radians(twist), lean = radians(lean), azimuth =
radians(azimuth). Checks (`ValueError`): every keypoint depth at most the brush's `max_depth`; contact positions need
the dragged model.

Lean. The rows above place the handle axis where it meets the paper plane: the dragged model's lean anchor, which
the contact pursues (`program_contact.py`), and for a handle stroke the position its keypoints give. The tip site,
which the IK places, lies d tan(beta) from it against the lean: each row with a lean beta > 0 and a planned depth
d > 0 moves its xy by -t d tan(beta), t = (cos phi, sin phi) of its azimuth (d clipped to `max_depth`, as the model
clips it), so `painter` holds the tip site. Rows in the air (d = 0) and vertical rows are not moved, and a program
without a lean compiles to the rows it gave before leans were compensated, bit for bit. `CompiledStroke.path_xy` of a
handle stroke is the anchor path. The deflection kept after a contact stroke includes the lean
(`ContactStroke.kept`); the one after a handle stroke is the reverse of its last pressed anchor move at any lean.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.footprint_protocol import FootprintModel
from ur3_draw.brush_planning.contact_path import ContactPathPlanner
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.program_contact import NO_KEYPOINT, ContactPoint, ContactStrokeLayout
from ur3_draw.brush_planning.program_frame import ProgramFrame
from ur3_draw.brush_planning.program_rows import SAME_POINT, ProgramPose, ProgramRows
from ur3_draw.brush_planning.stroke_program import GlyphProgram, StrokeProgram
from ur3_draw.brush_planning.target_builder import AIR, DEFLECTION_PROBE
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig


@dataclass(frozen=True)
class CompiledStroke:
    program_stroke: int  # index into the program's strokes
    stroke: int  # glyph stroke written
    positions: str  # "contact" | "handle"
    first_row: int  # first row emitted for the stroke (air rows included)
    last_row: int  # last row emitted for the stroke
    keypoint_rows: np.ndarray  # (K,) int, row at which each keypoint is reached (before its dwell rows)
    path_xy: np.ndarray  # (P, 2) painter m: the contact samples (contact), the xy of the pressed rows (handle)


@dataclass(frozen=True)
class ProgramPlan:
    painter: np.ndarray  # (T, 3) UR3 painter m, planned rows
    targets_burger: np.ndarray  # (T, 3) BURGER painter frame
    depth: np.ndarray  # (T,) m, planned press depth, 0 in the air
    stroke_index: np.ndarray  # (T,) int, running program stroke number while pressed, -1 in the air
    yaw: np.ndarray  # (T,) rad, tool yaw offset from `CanvasConfig.pen_yaw` (the twist)
    lean: np.ndarray  # (T,) rad, handle lean from vertical
    azimuth: np.ndarray  # (T,) rad, direction of the lean in the painter xy plane from +x towards +y
    strokes: tuple[CompiledStroke, ...]  # in program order; `stroke_index` values index this tuple


@dataclass(frozen=True)
class _Target:
    xyz: np.ndarray  # (3,) painter m, handle
    pose: ProgramPose
    dwell: int
    step: float | None  # m
    keypoint: int  # keypoint reached at this target, `NO_KEYPOINT` otherwise


class ProgramCompiler:
    def __init__(self, canvas: CanvasConfig, brush: BrushConfig, model: FootprintModel) -> None:
        """`model`: the brush's planning footprint model (`build_footprint_model(brush, INK_SUBSTEP_DT)`), read for
        its deflection after `reset` (contact strokes)."""
        self.canvas = canvas
        self.brush = brush
        self.model = model

    def placement(self, program: GlyphProgram) -> GlyphPlacement:
        return GlyphPlacement.centred(np.asarray(self.canvas.canvas_map.ur3_centre_xy),
                                      ProgramFrame.metres(program.size_mm))

    def frame(self, program: GlyphProgram) -> ProgramFrame:
        return ProgramFrame(self.placement(program), self.canvas.canvas_map.paper_top_z)

    def compile(self, program: GlyphProgram) -> ProgramPlan:
        top = self.canvas.canvas_map.paper_top_z
        frame = self.frame(program)
        m = program.motion
        max_mm = self.brush.max_depth * 1e3
        deep = [(n, i) for n, s in enumerate(program.strokes) for i, k in enumerate(s.keypoints)
                if float(k.depth_mm) > max_mm]
        if deep:
            raise ValueError(f"keypoints (stroke, keypoint) {deep} deeper than the brush's {max_mm:g} mm")
        contact = any(s.positions == "contact" for s in program.strokes)
        layout = None
        kept = np.zeros(2)
        if contact:
            arcs = ContactPathPlanner(ProgramFrame.metres(m.arc_step_mm), m.arc_threshold_deg)
            layout = ContactStrokeLayout(self.brush, top, ProgramFrame.metres(m.plunge_step_mm),
                                         ProgramFrame.metres(m.rise_step_mm), arcs)
            kept = self._reset_deflection()
        rows = ProgramRows()
        compiled = []
        for n, stroke in enumerate(program.strokes):
            first_row = len(rows.xyz)
            if stroke.positions == "contact":
                if layout is None:
                    raise ValueError("no contact layout")
                points = [ContactPoint(xy=frame.painter_xy(k.x_mm, k.y_mm), depth=ProgramFrame.metres(k.depth_mm),
                                       pose=ProgramPose(k.twist_deg, k.lean_deg, k.azimuth_deg), dwell=k.dwell,
                                       step=None if k.step_mm is None else ProgramFrame.metres(k.step_mm))
                          for k in stroke.keypoints]
                if stroke.air_twist_kept and not rows.empty():
                    kept = self._turned(kept, stroke.keypoints[0].twist_deg - rows.pose[-1].twist_deg)
                laid = layout.layout(points, kept, ProgramFrame.metres(stroke.arc_margin_mm))
                targets = [_Target(r.xyz, r.pose, 0, None, r.keypoint) for r in laid.rows]
                path = laid.contact_xy
                kept = laid.kept
            else:
                targets = self._handle_targets(stroke, frame)
                path = None
            keypoint_rows = self._emit(rows, targets, stroke, n, program)
            last_row = len(rows.xyz) - 1
            span = np.array(rows.xyz[first_row:last_row + 1])
            pressed = span[top - span[:, 2] > 0.0]
            if path is None:
                path = pressed[:, :2] if len(pressed) else span[:, :2]
                kept = self._handle_deflection(pressed, kept)
            compiled.append(CompiledStroke(program_stroke=n, stroke=stroke.stroke, positions=stroke.positions,
                                           first_row=first_row, last_row=last_row,
                                           keypoint_rows=np.array(keypoint_rows, dtype=np.int64),
                                           path_xy=np.asarray(path, dtype=float)))
        painter = np.array(rows.xyz)
        depth = np.maximum(0.0, top - painter[:, 2])
        stroke_index = np.where(depth > 0.0, np.array(rows.stroke, dtype=np.int64), AIR)
        lean = np.radians(np.array([p.lean_deg for p in rows.pose], dtype=float))
        azimuth = np.radians(np.array([p.azimuth_deg for p in rows.pose], dtype=float))
        self._tip_sites(painter, depth, lean, azimuth)
        return ProgramPlan(painter=painter, targets_burger=self.canvas.canvas_map.to_burger(painter), depth=depth,
                           stroke_index=stroke_index,
                           yaw=np.radians(np.array([p.twist_deg for p in rows.pose], dtype=float)),
                           lean=lean, azimuth=azimuth, strokes=tuple(compiled))

    def _tip_sites(self, painter: np.ndarray, depth: np.ndarray, lean: np.ndarray, azimuth: np.ndarray) -> None:
        """Moves the xy of every pressed, leaned row of `painter` (T, 3) in place from the anchor to the tip site
        (module docstring, Lean)."""
        moved = (lean > 0.0) & (depth > 0.0)
        if not moved.any():
            return
        reach = np.minimum(depth[moved], self.brush.max_depth) * np.tan(lean[moved])
        towards = np.stack([np.cos(azimuth[moved]), np.sin(azimuth[moved])], axis=1)
        painter[moved, :2] -= reach[:, None] * towards

    @staticmethod
    def _handle_targets(stroke: StrokeProgram, frame: ProgramFrame) -> list[_Target]:
        out = []
        for i, k in enumerate(stroke.keypoints):
            xy = frame.painter_xy(k.x_mm, k.y_mm)
            out.append(_Target(xyz=np.array([xy[0], xy[1], frame.painter_z(k.depth_mm)]),
                               pose=ProgramPose(k.twist_deg, k.lean_deg, k.azimuth_deg), dwell=k.dwell,
                               step=None if k.step_mm is None else ProgramFrame.metres(k.step_mm), keypoint=i))
        return out

    def _emit(self, rows: ProgramRows, targets: list[_Target], stroke: StrokeProgram, n: int,
              program: GlyphProgram) -> list[int]:
        """Rows of one stroke (module docstring, steps 1-3); the row at which each keypoint is reached."""
        m = program.motion
        top = self.canvas.canvas_map.paper_top_z
        lift = ProgramFrame.metres(m.lift_height_mm)
        approach = ProgramFrame.metres(m.approach_height_mm)
        travel_step = ProgramFrame.metres(m.travel_step_mm)
        reached = [-1] * len(stroke.keypoints)
        first = targets[0]
        skip_first = False
        if stroke.air == "auto":
            xy = first.xyz[:2]
            end_z = max(top, float(first.xyz[2]))
            if rows.empty():
                rows.start(np.array([xy[0], xy[1], top + lift]), first.pose, n)
            rows.go(np.array([xy[0], xy[1], top + lift]), travel_step, first.pose, n)
            if end_z < top + approach:
                rows.go(np.array([xy[0], xy[1], top + approach]), travel_step, None, n)
                rows.go(np.array([xy[0], xy[1], end_z]), ProgramFrame.metres(m.approach_step_mm), None, n)
            else:
                rows.go(np.array([xy[0], xy[1], end_z]), travel_step, None, n)
            rows.hold(m.touch_dwell, n)
            skip_first = bool(np.all(rows.last() == first.xyz))
        elif rows.empty():
            rows.start(first.xyz, first.pose, n)
            skip_first = True
        for i, target in enumerate(targets):
            if i == 0 and skip_first:
                row = len(rows.xyz) - 1
            else:
                row = rows.segment(target.xyz, target.step, target.pose, n)
            if target.keypoint != NO_KEYPOINT and reached[target.keypoint] < 0:
                reached[target.keypoint] = row
            rows.hold(target.dwell, n)
        if stroke.air == "auto":
            last = rows.last()
            if last[2] < top + approach:
                rows.go(np.array([last[0], last[1], top + approach]), ProgramFrame.metres(m.rise_step_mm), None, n)
            rows.go(np.array([last[0], last[1], top + lift]), travel_step, None, n)
        return reached

    def _reset_deflection(self) -> np.ndarray:
        """(2,) unit deflection of the planning model after `reset` (as `BrushTargetBuilder`)."""
        self.model.reset()
        footprint = self.model.advance(np.zeros(2), DEFLECTION_PROBE)
        self.model.reset()
        if footprint is None:
            raise ValueError("the planning model gave no touch-down footprint")
        return np.asarray(footprint.bristle_dir, dtype=float)

    @staticmethod
    def _turned(kept: np.ndarray, degrees: float) -> np.ndarray:
        """(2,) the unit `kept` turned counter-clockwise by `degrees`."""
        a = float(np.radians(degrees))
        return np.array([np.cos(a) * kept[0] - np.sin(a) * kept[1], np.sin(a) * kept[0] + np.cos(a) * kept[1]])

    @staticmethod
    def _handle_deflection(pressed: np.ndarray, kept: np.ndarray) -> np.ndarray:
        """Deflection after a handle stroke: the reverse of its last pressed handle move, `kept` without one."""
        moves = np.diff(pressed[:, :2], axis=0) if len(pressed) > 1 else np.zeros((0, 2))
        length = np.linalg.norm(moves, axis=1)
        moving = np.flatnonzero(length > SAME_POINT)
        if len(moving) == 0:
            return kept
        last = moving[-1]
        return -moves[last] / length[last]
