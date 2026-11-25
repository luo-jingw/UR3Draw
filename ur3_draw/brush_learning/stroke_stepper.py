"""Interface of the environments a stroke controller writes in: `BrushStepper` (ideal tracking, `brush_stepper.py`)
and `ArmBrushStepper` (the UR3 in MuJoCo, `arm_stepper.py`). Canvas mm and canvas raster as in `brush_stepper.py`.

- `reset(pose_mm)`: a new paper and a lifted brush with the handle at the pose (x, y, depth mm);
- `step(action_mm)`: one control step moving the commanded pose by the action;
- `goto(pose_mm)`: one control step commanding the pose itself (moves in the air between strokes);
- `pose()`: the handle's pose (x, y, depth mm) the controller observes;
- `commanded()`: the commanded pose (equal to `pose()` under ideal tracking);
- `mask()`: the canvas raster (rows down, columns right, `px_per_mm`);
- `state_vector()`: `STATE_DIM` values relative to `pose()`;
- `contact_mm()`: the belly centre (x, y mm), None while lifted.
"""

from typing import Protocol

import numpy as np


class StrokeStepper(Protocol):
    px_per_mm: float
    canvas_mm: float
    max_depth_mm: float

    def reset(self, pose_mm: np.ndarray) -> np.ndarray: ...

    def step(self, action_mm: np.ndarray) -> object: ...

    def goto(self, pose_mm: np.ndarray) -> object: ...

    def pose(self) -> np.ndarray: ...

    def commanded(self) -> np.ndarray: ...

    def mask(self) -> np.ndarray: ...

    def state_vector(self) -> np.ndarray: ...

    def contact_mm(self) -> np.ndarray | None: ...
