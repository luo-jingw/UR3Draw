"""Orientation of the drawing tool's tip site: the twist (yaw) about the tool axis, the lean of the axis from vertical
and the lean's azimuth.

Convention (shared with the stroke program's rows): the lean beta (rad, >= 0, below pi / 2) is the angle of the tool
axis from vertical; the lean azimuth phi (rad) is the direction in the UR3 painter xy plane (the world axes) towards
which the handle's top, the axis end away from the tip (site -z), leans, from +x towards +y. beta = 0 is the vertical
tool whatever phi. The yaw is the twist of `PenIK.pen_down_quat`: the vertical tool's site y axis along
(cos yaw, sin yaw, 0), before the lean.

- `quat()`: the site orientation R = R_lean(beta, phi) R_down(yaw), with R_down the rotation of
  `PenIK.pen_down_quat(yaw)` (site z along world -z) and R_lean the rotation by beta about the horizontal axis
  (-sin phi, cos phi, 0), which takes world +z to (sin beta cos phi, sin beta sin phi, cos beta): the site's -z, the
  top of the tool, leans by beta towards (cos phi, sin phi). At beta = 0 the result is `PenIK.pen_down_quat(yaw)`
  itself, bit for bit.
- `from_rotation(R)`: the inverse for any site rotation matrix (columns: the site axes in world coordinates), a
  swing-twist split about world z: the top direction a = -R[:, 2] gives beta = atan2(|a_xy|, a_z) and
  phi = atan2(a_y, a_x) (0 when a_xy is zero); R_lean(beta, phi) is the smallest rotation taking +z to a, so
  R_lean(beta, phi)^T R takes the site z to world -z and its site y axis lies in world xy; the yaw is that axis's
  angle, in (-pi, pi]. For R = `quat()`'s rotation it returns the same angles up to rounding (the yaw and phi wrapped
  into (-pi, pi], phi 0 at beta 0).
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.kinematics.pen_ik import PenIK


@dataclass(frozen=True)
class ToolOrientation:
    yaw: float  # rad, twist about the tool axis: the vertical tool's site y axis angle in world xy
    lean: float  # rad, tool axis from vertical, [0, pi / 2)
    lean_azimuth: float  # rad, direction of the top's lean in painter xy, from +x towards +y

    def __post_init__(self) -> None:
        if not (math.isfinite(self.yaw) and math.isfinite(self.lean) and math.isfinite(self.lean_azimuth)):
            raise ValueError(f"tool orientation {self}, expected finite angles")
        if not 0.0 <= self.lean < 0.5 * math.pi:
            raise ValueError(f"lean {self.lean} rad, expected [0, pi / 2)")

    def quat(self) -> np.ndarray:
        """(4,) wxyz site orientation; `PenIK.pen_down_quat(yaw)` itself at lean 0."""
        down = PenIK.pen_down_quat(self.yaw)
        if self.lean == 0.0:
            return down
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, ToolOrientation.lean_quat(self.lean, self.lean_azimuth), down)
        return quat

    @staticmethod
    def lean_quat(lean: float, lean_azimuth: float) -> np.ndarray:
        """(4,) wxyz rotation by `lean` about (-sin lean_azimuth, cos lean_azimuth, 0): world +z to the leaned top."""
        half = 0.5 * lean
        s = math.sin(half)
        return np.array([math.cos(half), -s * math.sin(lean_azimuth), s * math.cos(lean_azimuth), 0.0])

    @staticmethod
    def from_rotation(rotation: np.ndarray) -> "ToolOrientation":
        """The orientation of a site rotation matrix (3, 3) or its row-major (9,) form (module docstring)."""
        r = np.asarray(rotation, dtype=float).reshape(3, 3)
        top = -r[:, 2]
        horizontal = math.hypot(float(top[0]), float(top[1]))
        lean = math.atan2(horizontal, float(top[2]))
        azimuth = math.atan2(float(top[1]), float(top[0])) if horizontal > 0.0 else 0.0
        lean_matrix = np.zeros(9)
        mujoco.mju_quat2Mat(lean_matrix, ToolOrientation.lean_quat(lean, azimuth))
        upright = lean_matrix.reshape(3, 3).T @ r
        yaw = math.atan2(float(upright[1, 1]), float(upright[0, 1]))
        return ToolOrientation(yaw=yaw, lean=lean, lean_azimuth=azimuth)
