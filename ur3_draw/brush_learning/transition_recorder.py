"""Transitions of one handle program run in the brush stepper, with the hindsight target it leaves.

Per control step t (T steps): the state vector before the step (`brush_stepper.STATE_DIM`), the 6-axis action, the
commanded pose before the step, and the step's `INK_SUBSTEPS` footprints (`footprint_occupancy.FOOTPRINT_DIM`: belly
centre x, y and tip x, y relative to the handle before the step, belly radius, in mm; the sub-step's lean vector,
rad; zeros where `valid` is False, a lifted sub-step). Per episode: the state after the
last step, the contact path (belly centres of the pressed sub-steps in order, canvas mm; the hindsight reference),
and the final ink as a crop of the canvas raster (`mask_box` = row0, col0, row1, col1 in canvas px, end-exclusive).
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.footprint_occupancy import FOOTPRINT_DIM
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.stroke_sampler import HandleProgram
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS


@dataclass(frozen=True)
class EpisodeTransitions:
    states: np.ndarray  # (T + 1, STATE_DIM)
    actions: np.ndarray  # (T, 6)
    poses: np.ndarray  # (T + 1, 6) commanded poses after clipping
    footprints: np.ndarray  # (T, INK_SUBSTEPS, FOOTPRINT_DIM) relative to poses[t, :2]
    valid: np.ndarray  # (T, INK_SUBSTEPS) bool
    contact_path: np.ndarray  # (M, 2) canvas mm
    mask_box: np.ndarray  # (4,) int
    mask: np.ndarray  # (row1 - row0, col1 - col0) bool


class TransitionRecorder:
    def __init__(self, stepper: BrushStepper) -> None:
        self.stepper = stepper

    def record(self, program: HandleProgram) -> EpisodeTransitions:
        st = self.stepper
        steps = len(program.actions)
        states = np.zeros((steps + 1, len(st.reset(program.start))))
        states[0] = st.state_vector()
        poses = np.zeros((steps + 1, POSE6_DIM))
        poses[0] = st.pose()
        footprints = np.zeros((steps, INK_SUBSTEPS, FOOTPRINT_DIM))
        valid = np.zeros((steps, INK_SUBSTEPS), dtype=bool)
        path: list[np.ndarray] = []
        for t, action in enumerate(program.actions):
            rec = st.step(action)
            if len(rec.footprints) != INK_SUBSTEPS:
                raise RuntimeError(f"step {t}: {len(rec.footprints)} sub-steps, expected {INK_SUBSTEPS}")
            handle = rec.pose_before[:2]
            for k, fp in enumerate(rec.footprints):
                if fp is None:
                    continue
                valid[t, k] = True
                footprints[t, k] = [*(fp.centre_mm - handle), fp.radius_mm, *(fp.tip_mm - handle), *fp.lean]
                path.append(fp.centre_mm)
            states[t + 1] = rec.state_after
            poses[t + 1] = rec.pose_after
        mask = st.mask() > 0
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            box = np.zeros(4, dtype=np.int64)
            crop = np.zeros((0, 0), dtype=bool)
        else:
            box = np.array([rows.min(), cols.min(), rows.max() + 1, cols.max() + 1], dtype=np.int64)
            crop = mask[box[0]:box[2], box[1]:box[3]].copy()
        contact_path = np.array(path).reshape(-1, 2)
        return EpisodeTransitions(states=states, actions=np.asarray(program.actions, dtype=float), poses=poses,
                                  footprints=footprints, valid=valid, contact_path=contact_path, mask_box=box,
                                  mask=crop)
