"""Brush stepper: the true environment of the brush-learning loop. A vertical brush handle, tracked ideally, writes
with the dragged-contact footprint model into a square paper raster.

Pose: the handle's tip site (x, y) in canvas mm (`canvas_frame.py`) and the press depth d in mm (paper top - tip z;
pressed when d > 0, a negative d is the height above the paper). Action: the pose change (dx, dy, dd) in mm over one
control step (1 / `CONTROL_FREQ` s). `step(action)` moves the commanded pose by the action, clips the depth to
[-`MAX_HEIGHT_MM`, max_depth] and runs the control step as `BrushInk` does: the move is split by `InkSubsteps` into
`INK_SUBSTEPS` footprint updates (one after `reset`), each footprint is stamped into the raster. The handle yaw is
never set and the handle is vertical, so twist and lean play no part.

State vector (`STATE_DIM` = 7, canvas mm and canvas directions, relative to the handle so that it does not depend on
where the handle is): pressed (0 / 1), contact - handle (2), deflection (2), press level, depth (mm, the commanded
depth after clipping, negative in the air). Lifted, the contact offset is (0, 0).

`StepRecord` keeps the footprints of the step's sub-steps (`SubstepFootprint`: belly centre, belly radius and bristle
tip in canvas mm, None for a lifted sub-step), from which the footprint outline is the convex hull of the belly disc
and the tip (the disc alone when the tip lies inside it), as in `DraggedFootprintModel`.

`BrushStepper` owns the footprint model, the raster and the commanded pose; `mask()` is a read-only view of the raster
(rows down the canvas, columns to the right, `paper_px_per_m` / 1000 px per mm).
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.dragged_footprint import DraggedFootprintModel
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, INK_SUBSTEPS
from ur3_draw.runtime.ink_substeps import InkSubsteps, SubstepPose

STATE_DIM: int = 7
MAX_HEIGHT_MM: float = 5.0  # mm above the paper, the highest commanded handle
POSE_DIM: int = 3


@dataclass(frozen=True)
class SubstepFootprint:
    centre_mm: np.ndarray  # (2,) canvas mm, belly centre
    radius_mm: float  # belly radius
    tip_mm: np.ndarray  # (2,) canvas mm, bristle tip


@dataclass(frozen=True)
class StepRecord:
    pose_before: np.ndarray  # (3,) x, y, depth mm
    pose_after: np.ndarray  # (3,)
    footprints: tuple[SubstepFootprint | None, ...]  # one per sub-step
    state_after: np.ndarray  # (STATE_DIM,)


class BrushStepper:
    def __init__(self, config: BrushConfig, canvas_mm: float) -> None:
        model = build_footprint_model(config, INK_SUBSTEP_DT)
        if not isinstance(model, DraggedFootprintModel):
            raise ValueError("the brush stepper needs the dragged-contact model (BrushConfig.dragged)")
        if config.dragged is not None and config.dragged.lean_footprint is not None:
            raise ValueError("the brush stepper writes with a vertical handle; use a config without lean_footprint")
        self._model = model
        self.max_depth_mm = config.max_depth * MM_PER_M
        self.canvas_mm = float(canvas_mm)
        self.px_per_mm = config.paper_px_per_m / MM_PER_M
        size = np.array([canvas_mm, canvas_mm]) / MM_PER_M
        self._raster = PaperRaster(size / 2.0, size, config.paper_px_per_m)
        self._substeps = InkSubsteps(INK_SUBSTEPS)
        self._pose = np.zeros(POSE_DIM)
        self._last: SubstepPose | None = None

    def reset(self, pose_mm: np.ndarray) -> np.ndarray:
        """Clears the raster, lifts the brush and places the handle at `pose_mm` (x, y, depth); runs that pose as the
        first update (one sub-step) and returns the state vector."""
        self._raster.reset()
        self._model.reset()
        self._last = None
        self._pose = self._clipped(np.asarray(pose_mm, dtype=float).reshape(POSE_DIM))
        self._run(self._pose)
        return self.state_vector()

    def step(self, action_mm: np.ndarray) -> StepRecord:
        """Moves the commanded pose by `action_mm` (dx, dy, dd) and runs one control step (module docstring)."""
        before = self._pose.copy()
        self._pose = self._clipped(before + np.asarray(action_mm, dtype=float).reshape(POSE_DIM))
        footprints = self._run(self._pose)
        return StepRecord(pose_before=before, pose_after=self._pose.copy(), footprints=footprints,
                          state_after=self.state_vector())

    def goto(self, pose_mm: np.ndarray) -> StepRecord:
        """One control step to the commanded pose `pose_mm` (x, y, depth)."""
        return self.step(np.asarray(pose_mm, dtype=float) - self._pose)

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
        out[6] = self._pose[2]
        return out

    def contact_mm(self) -> np.ndarray | None:
        """(2,) canvas mm, the belly centre; None while lifted."""
        contact = self._model.state().contact
        return None if contact is None else CanvasFrame.to_canvas(contact)

    def _clipped(self, pose: np.ndarray) -> np.ndarray:
        out = pose.copy()
        out[2] = min(max(out[2], -MAX_HEIGHT_MM), self.max_depth_mm)
        return out

    def _run(self, pose: np.ndarray) -> tuple[SubstepFootprint | None, ...]:
        current = SubstepPose(xy=CanvasFrame.to_world(pose[:2]), depth=pose[2] / MM_PER_M, yaw=0.0,
                              lean=np.zeros(2))
        footprints: list[SubstepFootprint | None] = []
        for sub in self._substeps.split(self._last, current):
            footprint = self._model.advance(sub.xy, sub.depth)
            if footprint is None:
                footprints.append(None)
                continue
            self._raster.stamp(footprint.polygon_xy)
            footprints.append(SubstepFootprint(centre_mm=CanvasFrame.to_canvas(footprint.centre_xy),
                                               radius_mm=footprint.radius * MM_PER_M,
                                               tip_mm=CanvasFrame.to_canvas(footprint.tip_xy)))
        self._last = current
        return tuple(footprints)
