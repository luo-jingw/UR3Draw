"""Add the brush of one arm to a MuJoCo spec that holds the workcell: the visual geoms "<arm>/brush_handle" and
"<arm>/brush_tuft" and the site "<arm>/pen_tip", all children of "<arm>/gripper/base_mount".

The brush axis is the pinch-site z axis (the gripper approach axis), as the pen's. Distances along the axis are
measured from the pinch site, positive towards the tip:
- tip site "<arm>/pen_tip": at `tip_offset`, with the pinch site's orientation (the pen's tip site, so IK, limits and
  the canvas fit apply unchanged);
- tuft: an ellipsoid with semi-axes (tuft_diameter / 2, tuft_diameter / 2, tuft_length / 2) along the axis, from the
  ferrule at `tip_offset - tuft_length` to the tip. `BrushInk` shortens and widens it at run time through
  `model.geom_size` and `model.geom_pos`;
- handle: a cylinder of `handle_diameter` from the ferrule back to `HANDLE_END` behind the pinch site, the end of the
  pen body between the finger arms.

The geoms have no collision (contype 0, conaffinity 0) and no mass (density 0), so the arm's dynamics are those of the
workcell without a tool.
"""

import mujoco
import numpy as np

from ur3_draw.config.brush_config import BrushConfig

TOOL_GEOM_GROUP: int = 2  # visual group of the arm model
TIP_SITE_GROUP: int = 5  # group of the gripper's pinch site, hidden by default
TIP_SITE_SIZE: float = 0.002  # m
TIP_SITE_RGBA: tuple[float, float, float, float] = (0.9, 0.1, 0.1, 1.0)
HANDLE_END: float = -0.08  # m along the axis from the pinch site: the pen body's end (configs/pen.json)
HANDLE_RGBA: tuple[float, float, float, float] = (0.62, 0.45, 0.24, 1.0)  # bamboo
TUFT_RGBA: tuple[float, float, float, float] = (0.11, 0.10, 0.09, 1.0)  # inked hair


def tuft_geom_name(arm: str) -> str:
    return f"{arm}/brush_tuft"


class BrushSpecBuilder:
    def __init__(self, arm: str, brush: BrushConfig) -> None:
        self._arm = arm
        self._brush = brush

    def apply(self, spec: mujoco.MjSpec) -> None:
        mount = spec.body(f"{self._arm}/gripper/base_mount")
        pinch = spec.site(f"{self._arm}/gripper/pinch")
        if pinch.parent.name != mount.name:
            raise ValueError(f"site {pinch.name} is a child of {pinch.parent.name}, expected {mount.name}")
        quat = np.asarray(pinch.quat, dtype=float)
        quat /= np.linalg.norm(quat)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, quat)
        axis = rotation.reshape(3, 3)[:, 2]
        pinch_pos = np.asarray(pinch.pos, dtype=float)
        brush = self._brush
        ferrule = brush.tip_offset - brush.tuft_length
        if ferrule <= HANDLE_END:
            raise ValueError(f"ferrule at {ferrule} m, behind the handle end {HANDLE_END} m")
        mount.add_geom(name=f"{self._arm}/brush_handle", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[brush.handle_diameter / 2, (ferrule - HANDLE_END) / 2, 0.0],
                       pos=pinch_pos + 0.5 * (ferrule + HANDLE_END) * axis, quat=quat, rgba=list(HANDLE_RGBA),
                       contype=0, conaffinity=0, group=TOOL_GEOM_GROUP, density=0.0)
        mount.add_geom(name=tuft_geom_name(self._arm), type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                       size=[brush.tuft_diameter / 2, brush.tuft_diameter / 2, brush.tuft_length / 2],
                       pos=pinch_pos + (brush.tip_offset - brush.tuft_length / 2) * axis, quat=quat,
                       rgba=list(TUFT_RGBA), contype=0, conaffinity=0, group=TOOL_GEOM_GROUP, density=0.0)
        mount.add_site(name=f"{self._arm}/pen_tip", pos=pinch_pos + brush.tip_offset * axis, quat=quat,
                       size=[TIP_SITE_SIZE, 0.0, 0.0], rgba=list(TIP_SITE_RGBA), group=TIP_SITE_GROUP)
