"""Brush stepper: the true environment of the brush-learning loop. A brush handle with a 6-axis pose (`pose6.py`),
tracked ideally, writes with the dragged-contact footprint model into a square paper raster.

Pose: tip site (x, y) and press depth d in canvas mm, twist and lean vector (`pose6.py`). Action: the pose change over
one control step (1 / `CONTROL_FREQ` s). `step(action)` moves the commanded pose by the action, clips it (depth to
[-`MAX_HEIGHT_MM`, max_depth], lean to `MAX_LEAN`) and runs the control step as `BrushInk` does: the move is split by
`InkSubsteps` into `INK_SUBSTEPS` footprint updates (one after `reset`), each sub-step sets the footprint model's yaw
(the twist; the first call after a reset sets the reference) and lean (|lean vector|, its world azimuth) and advances
it, and each footprint is stamped into the raster. With zero twist and lean the ink is that of a vertical handle; the
leaned footprint applies when the brush config has `lean_footprint` (`configs/brush_dragged_lean.json`).

State vector (`STATE_DIM` = 9, canvas mm and canvas directions, relative to the handle): pressed (0 / 1), contact -
handle (2), deflection (2), press level, depth (mm, the commanded depth after clipping, negative in the air), lean
vector (2, rad). Lifted, the contact offset is (0, 0).

`StepRecord` keeps the footprints of the step's sub-steps (`SubstepFootprint`: belly centre, belly radius, bristle tip
and the outline polygon in canvas mm, the sub-step's lean vector in the canvas frame; None for a lifted sub-step).

`BrushStepper` owns the footprint model, the raster and the commanded pose; `mask()` is a read-only view of the raster
(rows down the canvas, columns to the right, `paper_px_per_m` / 1000 px per mm).
"""

import math
from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.dragged_footprint import DraggedFootprintModel
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.brush_learning.pose6 import DEPTH, LEAN_X, LEAN_Y, POSE6_DIM, TWIST, clip_pose, world_lean_vector
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, INK_SUBSTEPS
from ur3_draw.runtime.ink_substeps import InkSubsteps, SubstepPose

STATE_DIM: int = 9
MAX_HEIGHT_MM: float = 5.0  # mm above the paper, the highest commanded handle


@dataclass(frozen=True)
class SubstepFootprint:
    centre_mm: np.ndarray  # (2,) canvas mm, belly centre
    radius_mm: float  # belly radius
    tip_mm: np.ndarray  # (2,) canvas mm, bristle tip
    polygon_mm: np.ndarray  # (K, 2) canvas mm, the stamped outline
    lean: np.ndarray  # (2,) rad, the sub-step's lean vector, canvas frame


@dataclass(frozen=True)
class StepRecord:
    pose_before: np.ndarray  # (6,)
    pose_after: np.ndarray  # (6,)
    footprints: tuple[SubstepFootprint | None, ...]  # one per sub-step
    state_after: np.ndarray  # (STATE_DIM,)


class BrushStepper:
    def __init__(self, config: BrushConfig, canvas_mm: float) -> None:
        model = build_footprint_model(config, INK_SUBSTEP_DT)
        if not isinstance(model, DraggedFootprintModel):
            raise ValueError("the brush stepper needs the dragged-contact model (BrushConfig.dragged)")
        self._model = model
        self.max_depth_mm = config.max_depth * MM_PER_M
        self.canvas_mm = float(canvas_mm)
        self.px_per_mm = config.paper_px_per_m / MM_PER_M
        size = np.array([canvas_mm, canvas_mm]) / MM_PER_M
        self._raster = PaperRaster(size / 2.0, size, config.paper_px_per_m)
        self._substeps = InkSubsteps(INK_SUBSTEPS)
        self._pose = np.zeros(POSE6_DIM)
        self._last: SubstepPose | None = None

    def reset(self, pose: np.ndarray) -> np.ndarray:
        """Clears the raster, lifts the brush and places the handle at the 6-axis `pose`; runs that pose as the first
        update (one sub-step) and returns the state vector."""
        self._raster.reset()
        self._model.reset()
        self._last = None
        self._pose = self._clipped(np.asarray(pose, dtype=float).reshape(POSE6_DIM))
        self._run(self._pose)
        return self.state_vector()

    def step(self, action: np.ndarray) -> StepRecord:
        """Moves the commanded pose by the 6-axis `action` and runs one control step (module docstring)."""
        before = self._pose.copy()
        self._pose = self._clipped(before + np.asarray(action, dtype=float).reshape(POSE6_DIM))
        footprints = self._run(self._pose)
        return StepRecord(pose_before=before, pose_after=self._pose.copy(), footprints=footprints,
                          state_after=self.state_vector())

    def goto(self, pose: np.ndarray) -> StepRecord:
        """One control step to the commanded 6-axis `pose`."""
        return self.step(np.asarray(pose, dtype=float) - self._pose)

    def pose(self) -> np.ndarray:
        return self._pose.copy()

    def commanded(self) -> np.ndarray:
        """The commanded pose, equal to `pose()` (ideal tracking)."""
        return self._pose.copy()

    def mask(self) -> np.ndarray:
        return self._raster.mask()

    def state_vector(self) -> np.ndarray:
        """(STATE_DIM,) module docstring."""
        state = self._model.state()
        handle = self._pose[:2]
        out = np.zeros(STATE_DIM)
        if state.contact is not None:
            out[0] = 1.0
            out[1:3] = CanvasFrame.to_canvas(state.contact) - handle
        out[3:5] = CanvasFrame.direction_to_canvas(state.deflection)
        out[5] = state.press
        out[6] = self._pose[DEPTH]
        out[7:9] = self._pose[LEAN_X:LEAN_Y + 1]
        return out

    def contact_mm(self) -> np.ndarray | None:
        """(2,) canvas mm, the belly centre; None while lifted."""
        contact = self._model.state().contact
        return None if contact is None else CanvasFrame.to_canvas(contact)

    def _clipped(self, pose: np.ndarray) -> np.ndarray:
        return clip_pose(pose, MAX_HEIGHT_MM, self.max_depth_mm)

    def _run(self, pose: np.ndarray) -> tuple[SubstepFootprint | None, ...]:
        current = SubstepPose(xy=CanvasFrame.to_world(pose[:2]), depth=pose[DEPTH] / MM_PER_M, yaw=float(pose[TWIST]),
                              lean=world_lean_vector(pose))
        footprints: list[SubstepFootprint | None] = []
        for sub in self._substeps.split(self._last, current):
            self._model.set_yaw(sub.yaw)
            self._model.set_lean(math.hypot(float(sub.lean[0]), float(sub.lean[1])),
                                 math.atan2(float(sub.lean[1]), float(sub.lean[0])))
            footprint = self._model.advance(sub.xy, sub.depth)
            if footprint is None:
                footprints.append(None)
                continue
            self._raster.stamp(footprint.polygon_xy)
            footprints.append(SubstepFootprint(centre_mm=CanvasFrame.to_canvas(footprint.centre_xy),
                                               radius_mm=footprint.radius * MM_PER_M,
                                               tip_mm=CanvasFrame.to_canvas(footprint.tip_xy),
                                               polygon_mm=CanvasFrame.to_canvas(footprint.polygon_xy),
                                               lean=np.array([float(sub.lean[1]), float(sub.lean[0])])))
        self._last = current
        return tuple(footprints)
