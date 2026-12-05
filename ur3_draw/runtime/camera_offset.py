"""A camera moved off its modelled pose in the scene: the truth that the controller's camera poses do not know.

`CameraOffset(translation, rotation)`: in the camera's own frame (MuJoCo: x right, y up, looking along -z), a
translation (m) and a rotation vector (rad). `apply(model, camera)` moves the camera relative to its body
(`cam_pos`, `cam_quat`); `mj_kinematics` / `mj_camlight` then place it. `camera_world_pose(model, data, camera)`:
the camera's world rotation (3, 3) and position (3,) in the state.
"""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class CameraOffset:
    translation: tuple[float, float, float]
    rotation: tuple[float, float, float]

    def apply(self, model: mujoco.MjModel, camera: str) -> None:
        cam = model.camera(camera).id
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, model.cam_quat[cam])
        model.cam_pos[cam] = model.cam_pos[cam] + r.reshape(3, 3) @ np.asarray(self.translation, dtype=float)
        v = np.asarray(self.rotation, dtype=float)
        angle = float(np.linalg.norm(v))
        if angle == 0.0:
            return
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, v / angle, angle)
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, model.cam_quat[cam], dq)
        model.cam_quat[cam] = q


def camera_world_pose(model: mujoco.MjModel, data: mujoco.MjData, camera: str) -> tuple[np.ndarray, np.ndarray]:
    cam = model.camera(camera).id
    return data.cam_xmat[cam].reshape(3, 3).copy(), data.cam_xpos[cam].copy()
