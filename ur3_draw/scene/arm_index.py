"""Model addresses of one UR3 + AG-105 arm attached with prefix "<arm>/" by `WorkcellSpecBuilder`."""

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


@dataclass(frozen=True)
class ArmIndex:
    qpos_adr: np.ndarray  # (6,) int, shoulder_pan .. wrist_3
    dof_adr: np.ndarray  # (6,) int
    actuator_ids: np.ndarray  # (6,) int, joint position servos
    gripper_actuator_id: int  # "<arm>/gripper/fingers_actuator"
    gripper_qpos_adr: int  # "<arm>/gripper/left_main_joint", the actuated finger joint
    pinch_site_id: int  # "<arm>/gripper/pinch"
    pen_tip_site_id: int  # "<arm>/pen_tip"; -1 on the arm without a pen
    base_body_id: int  # "<arm>/base"
    wrist_1_body_id: int  # "<arm>/wrist_1_link"
    geom_ids: np.ndarray  # (G,) int, collision geoms (contype or conaffinity nonzero) of the arm and gripper bodies


def build_arm_index(model: mujoco.MjModel, arm: str) -> ArmIndex:
    joints = [model.joint(f"{arm}/{name}_joint") for name in ARM_JOINTS]
    base = model.body(f"{arm}/base").id
    arm_geoms = [g for g in range(model.ngeom)
                 if model.body_rootid[model.geom_bodyid[g]] == base
                 and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
    return ArmIndex(
        qpos_adr=np.array([int(j.qposadr[0]) for j in joints], dtype=np.int64),
        dof_adr=np.array([int(j.dofadr[0]) for j in joints], dtype=np.int64),
        actuator_ids=np.array([model.actuator(f"{arm}/{name}").id for name in ARM_JOINTS], dtype=np.int64),
        gripper_actuator_id=model.actuator(f"{arm}/gripper/fingers_actuator").id,
        gripper_qpos_adr=int(model.joint(f"{arm}/gripper/left_main_joint").qposadr[0]),
        pinch_site_id=model.site(f"{arm}/gripper/pinch").id,
        pen_tip_site_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}/pen_tip"),
        base_body_id=base,
        wrist_1_body_id=model.body(f"{arm}/wrist_1_link").id,
        geom_ids=np.array(arm_geoms, dtype=np.int64),
    )
