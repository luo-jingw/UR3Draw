"""Footprint updates of one control step: the rule that splits the tool's move from the previous control step to
this one into `count` sub-step poses, shared by `BrushInk` (`brush_ink.py`) and the learning loop's brush stepper
(`ur3_draw/brush_learning/brush_stepper.py`).

A pose is the tip xy (world m), the press depth d (m, paper top - tip z; pressed when d > 0), the yaw psi (rad about
world z) and the lean as the vector beta (cos phi, sin phi) (rad; `ToolOrientation`). `split(previous, current)`:
- no previous pose (the first update after a reset): one sub-step, the current pose;
- otherwise `count` sub-steps k = 1 ... count at a = k / count: the tip xy is interpolated linearly; the depth is
  interpolated while the brush is pressed at both ends, otherwise the sub-steps before the last have depth 0 and the
  last has the current depth (touch-down and lift happen at a step boundary); the yaw is psi_prev + a *
  remainder(psi - psi_prev, 2 pi); the lean vector is interpolated linearly, so a lean passing through vertical has no
  azimuth jump.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SubstepPose:
    xy: np.ndarray  # (2,) world m, tip site
    depth: float  # m, paper top - tip z
    yaw: float  # rad about world z
    lean: np.ndarray  # (2,) beta (cos phi, sin phi), rad


class InkSubsteps:
    def __init__(self, count: int) -> None:
        if count < 1:
            raise ValueError(f"sub-step count {count}, expected at least 1")
        self.count = count

    def split(self, previous: SubstepPose | None, current: SubstepPose) -> list[SubstepPose]:
        """Sub-step poses from `previous` to `current` (module docstring)."""
        if previous is None:
            return [current]
        pressed = previous.depth > 0.0 and current.depth > 0.0
        turn = math.remainder(current.yaw - previous.yaw, 2.0 * math.pi)
        steps = []
        for k in range(1, self.count + 1):
            a = k / self.count
            sub_xy = (1.0 - a) * previous.xy + a * current.xy
            if pressed:
                sub_depth = (1.0 - a) * previous.depth + a * current.depth
            else:
                sub_depth = current.depth if k == self.count else 0.0
            steps.append(SubstepPose(xy=sub_xy, depth=sub_depth, yaw=previous.yaw + a * turn,
                                     lean=(1.0 - a) * previous.lean + a * current.lean))
        return steps
