"""Add the pen of one arm to a MuJoCo spec that holds the workcell: a visual cylinder "<arm>/pen" and the site
"<arm>/pen_tip", both children of "<arm>/gripper/base_mount".

The pen axis is the pinch-site z axis (the gripper approach axis). The pen-tip site has the pinch site's orientation
and lies `tip_offset` beyond the pinch site along that axis; the cylinder extends `length` back from the tip. The
cylinder has no collision (contype 0, conaffinity 0) and no mass (density 0), so the arm's dynamics are those of the
workcell without the pen.
"""

import mujoco
import numpy as np

from ur3_draw.config.pen_config import PenConfig

PEN_GEOM_GROUP: int = 2  # visual group of the arm model
PEN_TIP_SITE_GROUP: int = 5  # group of the gripper's pinch site, hidden by default
PEN_TIP_SITE_SIZE: float = 0.002  # m
PEN_TIP_SITE_RGBA: tuple[float, float, float, float] = (0.9, 0.1, 0.1, 1.0)


class PenSpecBuilder:
    def __init__(self, arm: str, pen: PenConfig) -> None:
        self._arm = arm
        self._pen = pen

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
        pen = self._pen
        mount.add_geom(name=f"{self._arm}/pen", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[pen.diameter / 2, pen.length / 2, 0.0],
                       pos=pinch_pos + (pen.tip_offset - pen.length / 2) * axis, quat=quat, rgba=list(pen.rgba),
                       contype=0, conaffinity=0, group=PEN_GEOM_GROUP, density=0.0)
        mount.add_site(name=f"{self._arm}/pen_tip", pos=pinch_pos + pen.tip_offset * axis, quat=quat,
                       size=[PEN_TIP_SITE_SIZE, 0.0, 0.0], rgba=list(PEN_TIP_SITE_RGBA), group=PEN_TIP_SITE_GROUP)
