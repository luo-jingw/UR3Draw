"""Add the dual-UR3 workcell of a `WorkcellLayout` to a MuJoCo spec: table (top and legs), mounting plates, both
arms attached at their mounts (prefixes "left/" and "right/" on frames "left_mount" / "right_mount"), the wrist-camera
turn, the D435i `cam_high` with its post, and the backdrop.

Elements, parameters and insertion order are those of `ur3_cloth_sim/ur3_cloth/workcell_spec.py`, so the compiled
model equals the one built there from the same layout and base scene. The table top collides (contype 1,
conaffinity 3, friction 0.6); legs, plates, post and backdrop are visual only.
"""

from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT, WorkcellLayout

D435I_MJCF: Path = REPOSITORY_ROOT / "assets" / "realsense_d435i" / "d435i.xml"
D435I_LENS: float = 0.0325  # m, RGB lens from the d435i body origin along its x axis
LEG: float = 0.045  # m, square leg section
LEG_INSET: float = 0.08  # m, leg centre from the table edges
POST_OFFSET_X: float = 0.035  # m, camera post centre behind the lens along x
TABLE_FRICTION: tuple[float, float, float] = (0.6, 0.005, 0.0001)
LEG_RGBA: tuple[float, float, float, float] = (0.25, 0.25, 0.27, 1.0)
PLATE_RGBA: tuple[float, float, float, float] = (0.7, 0.7, 0.72, 1.0)
POST_RGBA: tuple[float, float, float, float] = (0.15, 0.15, 0.15, 1.0)


class WorkcellSpecBuilder:
    def __init__(self, layout: WorkcellLayout) -> None:
        self._layout = layout

    def apply(self, spec: mujoco.MjSpec) -> None:
        self._add_table(spec)
        self._add_arms(spec)
        self._add_cam_high(spec)
        self._add_backdrop(spec)

    @staticmethod
    def _visual_box(spec: mujoco.MjSpec, pos: np.ndarray, half: np.ndarray,
                    rgba: tuple[float, float, float, float]) -> None:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, rgba=list(rgba), contype=0,
                                conaffinity=0)

    @staticmethod
    def _frame_quat(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(4,) wxyz quaternion of the frame with axes x, y and x cross y."""
        rotation = np.stack([x, y, np.cross(x, y)], axis=1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
        return quat

    def _add_table(self, spec: mujoco.MjSpec) -> None:
        table = self._layout.table
        cx, cy = table.centre_xy
        sx, sy, thickness = table.size
        body = spec.worldbody.add_body(name="table", pos=[cx, cy, table.top_z])
        body.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, thickness / 2],
                      pos=[0.0, 0.0, -thickness / 2], rgba=list(table.rgba), friction=list(TABLE_FRICTION),
                      conaffinity=3)
        leg_height = table.top_z - thickness
        for dx in (-1.0, 1.0):
            for dy in (-1.0, 1.0):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[LEG / 2, LEG / 2, leg_height / 2],
                              pos=[dx * (sx / 2 - LEG_INSET), dy * (sy / 2 - LEG_INSET), -thickness - leg_height / 2],
                              rgba=list(LEG_RGBA), contype=0, conaffinity=0)

    def _add_arms(self, spec: mujoco.MjSpec) -> None:
        px, py, pz = self._layout.mount_plate
        for arm, mount in (("left", self._layout.left), ("right", self._layout.right)):
            pos = np.asarray(mount.pos, dtype=float)
            frame = spec.worldbody.add_frame(name=f"{arm}_mount", pos=pos,
                                             quat=[np.cos(mount.yaw / 2), 0.0, 0.0, np.sin(mount.yaw / 2)])
            child = mujoco.MjSpec.from_file(str(self._layout.arm_mjcf))
            self._turn_wrist_camera(child, mount.wrist_camera_yaw)
            frame.attach_body(child.body("base"), f"{arm}/", "")
            if pz > 0:
                self._visual_box(spec, pos - [0.0, 0.0, pz / 2], np.array([px, py, pz]) / 2, PLATE_RGBA)

    @staticmethod
    def _turn_wrist_camera(arm: mujoco.MjSpec, yaw: float) -> None:
        """Rotate the D405 bracket and camera body (children of tool0) by `yaw` about the tool axis (tool0 z)."""
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        for element in (arm.geom("d405_bracket"), arm.body("d405")):
            element.pos = rz @ np.asarray(element.pos)
            turned = np.zeros(4)
            mujoco.mju_mulQuat(turned, q, np.asarray(element.quat, dtype=float))
            element.quat = turned

    def _add_cam_high(self, spec: mujoco.MjSpec) -> None:
        cam = self._layout.cam_high
        lens = np.asarray(cam.lens, dtype=float)
        right, up = cam.axes()
        frame = spec.worldbody.add_frame(name="cam_high_mount", pos=lens + D435I_LENS * right,
                                         quat=self._frame_quat(-right, up))
        frame.attach_body(mujoco.MjSpec.from_file(str(D435I_MJCF)).body("d435i"), "cam_high/", "")
        spec.worldbody.add_camera(name="cam_high", pos=lens, quat=self._frame_quat(right, up), fovy=cam.fovy_deg)
        z0 = self._layout.table.top_z
        post = np.array([lens[0] + POST_OFFSET_X, lens[1], 0.5 * (z0 + lens[2])])
        self._visual_box(spec, post, np.array([cam.post_size, cam.post_size, lens[2] - z0]) / 2, POST_RGBA)

    def _add_backdrop(self, spec: mujoco.MjSpec) -> None:
        backdrop = self._layout.backdrop
        if min(backdrop.size) > 0:
            self._visual_box(spec, np.asarray(backdrop.centre, dtype=float), np.asarray(backdrop.size) / 2,
                             backdrop.rgba)
