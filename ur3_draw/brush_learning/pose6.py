"""6-axis handle pose of the brush-learning loop and its change per control step.

Pose (`POSE6_DIM` = 6), canvas frame (`canvas_frame.py`: mm, x right, y down, the top view):
- 0, 1 `x`, `y`: the tip site (mm);
- 2 `depth`: press depth (mm, paper top - tip z; negative above the paper);
- 3 `twist`: the handle's rotation about its own axis (rad), the yaw offset from the pen yaw in the world frame, as
  `BrushPlan.yaw` and the stroke programs' twist;
- 4, 5 `lean_x`, `lean_y`: the lean as a canvas vector beta * t (rad), beta the lean of the handle axis from vertical
  and t the canvas direction towards which the handle's top leans (the bristle tip points away from it).
An action is the change of the six over one control step.

World orientation (`ToolOrientation`, the footprint model's `set_yaw` / `set_lean`): yaw = pen yaw + twist; lean
beta = |(lean_x, lean_y)|; the lean direction in world xy is (t_y, t_x) (`CanvasFrame`), so the world azimuth phi
(painter xy, from +x towards +y) has t = (sin phi, cos phi) on the canvas, as the stroke programs' azimuth
(`docs/ur3_brush.md` -> Tilt techniques). The lean is clipped to `MAX_LEAN` (the leaned footprint needs tip_gain *
beta < 1 and section * beta + atan(k_width) < pi / 2: below 52 degrees for `configs/brush_dragged_lean.json`).
"""

import math

import numpy as np

POSE6_DIM: int = 6
X, Y, DEPTH, TWIST, LEAN_X, LEAN_Y = range(POSE6_DIM)
MAX_LEAN: float = math.radians(35.0)


def world_lean_vector(pose: np.ndarray) -> np.ndarray:
    """(2,) the lean beta * t in world xy (rad)."""
    return np.array([pose[LEAN_Y], pose[LEAN_X]], dtype=float)


def canvas_lean_vector(lean: float, azimuth_world: float) -> np.ndarray:
    """(2,) canvas lean vector of a lean (rad) towards the world azimuth (rad)."""
    return float(lean) * np.array([math.sin(azimuth_world), math.cos(azimuth_world)])


def clip_pose(pose: np.ndarray, max_height_mm: float, max_depth_mm: float) -> np.ndarray:
    """The pose with the depth clipped to [-max_height_mm, max_depth_mm] and the lean to `MAX_LEAN`."""
    out = np.asarray(pose, dtype=float).copy()
    out[DEPTH] = min(max(out[DEPTH], -max_height_mm), max_depth_mm)
    lean = math.hypot(out[LEAN_X], out[LEAN_Y])
    if lean > MAX_LEAN:
        out[LEAN_X:LEAN_Y + 1] *= MAX_LEAN / lean
    return out


def vertical(xyd: np.ndarray) -> np.ndarray:
    """(..., 3) x, y, depth -> (..., 6) with zero twist and lean."""
    a = np.asarray(xyd, dtype=float)
    return np.concatenate([a, np.zeros(a.shape[:-1] + (3,))], axis=-1)
