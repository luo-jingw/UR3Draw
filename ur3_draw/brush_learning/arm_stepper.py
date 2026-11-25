"""The UR3 writing with the brush in MuJoCo, behind the stroke-stepper interface (`stroke_stepper.py`), for running
stroke controllers closed-loop on the arm.

Canvas placement: the square canvas (canvas mm, `canvas_frame.py`) is centred on the paper with its corner on a
paper-raster pixel corner, so the canvas raster is a crop of the scene's paper raster. Each control step: the
commanded pose (canvas mm) becomes the anchor plus the action (depth clipped as in `BrushStepper`), the anchor being
the previous commanded pose (`anchor="commanded"`) or the simulated tip (`anchor="actual"`, the meaning an action has
under ideal tracking, where the two coincide); its tip point (paper top minus
the depth) is solved by `PenIK` for the vertical tool at the pen yaw, warm-started, and `UR3DrawingEnv.step` runs the
arm and the brush ink. `reset(pose)` solves the pose from seeds and resets the environment there.

Observed: `pose()` is the simulated tip (x, y from the ink's last tip, depth = paper top - tip z, mm); the state
vector is the ink's dragged-contact state relative to that tip (`BrushInk.bristle_state`), with the simulated depth.
The commanded pose is kept separately (`commanded()`); the tracking errors |tip - commanded| (mm, xy and depth) of
every step are collected in `errors`.
"""

import numpy as np

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, STATE_DIM
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell


class ArmBrushStepper:
    def __init__(self, rig: DrawingRig, cell: Workcell, canvas_mm: float, anchor: str) -> None:
        if anchor not in ("commanded", "actual"):
            raise ValueError(f"anchor {anchor!r}, expected 'commanded' or 'actual'")
        self.anchor = anchor
        if not isinstance(rig.ink, BrushInk):
            raise ValueError("the arm stepper needs the brush scene")
        self.rig = rig
        self.ink: BrushInk = rig.ink
        self.cell = cell
        self.canvas_mm = float(canvas_mm)
        self.px_per_mm = cell.brush.paper_px_per_m / MM_PER_M
        self.max_depth_mm = cell.brush.max_depth * MM_PER_M
        paper_size = np.asarray(cell.canvas.paper.size_xy, dtype=float)
        self._paper_origin = cell.paper_centre - paper_size / 2.0
        size_px = int(round(self.canvas_mm * self.px_per_mm))
        raster_shape = (int(round(paper_size[0] * cell.brush.paper_px_per_m)),
                        int(round(paper_size[1] * cell.brush.paper_px_per_m)))
        self._offset_px = ((raster_shape[0] - size_px) // 2, (raster_shape[1] - size_px) // 2)
        self._origin = self._paper_origin + np.asarray(self._offset_px, dtype=float) / cell.brush.paper_px_per_m
        self._size_px = size_px
        self._quat = ToolOrientation(cell.canvas.pen_yaw, 0.0, 0.0).quat()
        self._cmd = np.zeros(3)
        self._warm: np.ndarray | None = None
        self.errors: list[tuple[float, float]] = []

    def _world(self, pose_mm: np.ndarray) -> np.ndarray:
        xy = self._origin + CanvasFrame.to_world(pose_mm[:2])
        return np.array([xy[0], xy[1], self.cell.paper_top - pose_mm[2] / MM_PER_M])

    def _clipped(self, pose: np.ndarray) -> np.ndarray:
        out = np.asarray(pose, dtype=float).copy()
        out[2] = min(max(out[2], -MAX_HEIGHT_MM), self.max_depth_mm)
        return out

    def reset(self, pose_mm: np.ndarray) -> np.ndarray:
        self._cmd = self._clipped(pose_mm)
        first = self.rig.ik.solve_from_seeds(self._world(self._cmd), self._quat)
        self.rig.env.reset(first.q)
        self._warm = first.q
        self.rig.env.step(first.q)
        self.errors = []
        return self.state_vector()

    def step(self, action_mm: np.ndarray) -> None:
        base = self._cmd if self.anchor == "commanded" else self.pose()
        self._command(base + np.asarray(action_mm, dtype=float))

    def goto(self, pose_mm: np.ndarray) -> None:
        self._command(np.asarray(pose_mm, dtype=float))

    def _command(self, pose_mm: np.ndarray) -> None:
        self._cmd = self._clipped(pose_mm)
        result = self.rig.ik.solve(self._world(self._cmd), self._quat, self._warm)
        self._warm = result.q
        self.rig.env.step(result.q)
        tip = self.pose()
        self.errors.append((float(np.linalg.norm(tip[:2] - self._cmd[:2])), float(abs(tip[2] - self._cmd[2]))))

    def commanded(self) -> np.ndarray:
        return self._cmd.copy()

    def pose(self) -> np.ndarray:
        last = self.ink.last_pose()
        if last is None:
            return self._cmd.copy()
        xy = CanvasFrame.to_canvas(last.xy - self._origin)
        return np.array([xy[0], xy[1], last.depth * MM_PER_M])

    def mask(self) -> np.ndarray:
        r0, c0 = self._offset_px
        full = self.ink.record().paper_mask
        return full[r0:r0 + self._size_px, c0:c0 + self._size_px]

    def contact_mm(self) -> np.ndarray | None:
        state = self.ink.bristle_state()
        if state is None or state.contact is None:
            return None
        return CanvasFrame.to_canvas(state.contact - self._origin)

    def state_vector(self) -> np.ndarray:
        state = self.ink.bristle_state()
        pose = self.pose()
        out = np.zeros(STATE_DIM)
        if state is None:
            out[6] = pose[2]
            return out
        if state.contact is not None:
            out[0] = 1.0
            out[1:3] = CanvasFrame.to_canvas(state.contact - self._origin) - pose[:2]
        out[3:5] = CanvasFrame.direction_to_canvas(state.deflection)
        out[5] = state.press
        out[6] = min(max(pose[2], -MAX_HEIGHT_MM), self.max_depth_mm)
        return out
