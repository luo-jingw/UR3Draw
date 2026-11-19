"""Workcell layout of the dual-UR3 rig, read from a layout JSON in `assets/workcell/` (each value carries its
provenance in the file): arm model, arm mounts, mounting plates, table, high camera, backdrop and the teleoperation
home joints.

Coordinates are the workcell frame: x across the table away from the robot bases, y towards the left arm, z up,
table top at `table.top_z`. Paths in the JSON are relative to the repository root.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MountLayout:
    pos: tuple[float, float, float]  # m, arm base origin
    yaw: float  # rad, base rotation about +z
    wrist_camera_yaw: float  # rad, D405 bracket and camera body turned about the tool axis (tool0 z)


@dataclass(frozen=True)
class TableLayout:
    centre_xy: tuple[float, float]  # m
    size: tuple[float, float, float]  # m: x, y, thickness
    top_z: float  # m
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class CameraLayout:
    lens: tuple[float, float, float]  # m, optical centre
    look_at: tuple[float, float, float]  # m, a point on the optical axis
    fovy_deg: float  # vertical field of view
    resolution: tuple[int, int]  # px: width, height
    post_size: float  # m, square section of the camera post

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """MuJoCo camera (right, up) unit vectors in the workcell frame; the camera looks along -(right x up)."""
        forward = np.asarray(self.look_at, dtype=float) - np.asarray(self.lens, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        return right, np.cross(right, forward)


@dataclass(frozen=True)
class BackdropLayout:
    centre: tuple[float, float, float]  # m
    size: tuple[float, float, float]  # m, full extents
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class WorkcellLayout:
    arm_mjcf: Path  # UR3 + AG-105 + D405 MJCF
    finger_lookup: Path  # AG-105 finger joints against the gripper command
    left: MountLayout
    right: MountLayout
    mount_plate: tuple[float, float, float]  # m, plate size under each base: x, y, thickness
    table: TableLayout
    cam_high: CameraLayout
    backdrop: BackdropLayout
    home_left: np.ndarray  # (6,) rad, teleoperation home
    home_right: np.ndarray  # (6,) rad

    @staticmethod
    def load(path: Path) -> "WorkcellLayout":
        raw = json.loads(path.read_text())
        robot, mounts, table = raw["robot"], raw["mounts"], raw["table"]
        cam, backdrop = raw["cam_high"], raw["backdrop"]
        home = np.array(raw["teleop_home"]["q"], dtype=float)
        if home.shape != (2, 6):
            raise ValueError(f"{path}: teleop_home.q has shape {home.shape}, expected (2, 6)")
        width, height = (int(v) for v in cam["resolution"])
        cx, cy = (float(v) for v in table["centre_xy"])
        return WorkcellLayout(
            arm_mjcf=REPOSITORY_ROOT / robot["arm_mjcf"],
            finger_lookup=REPOSITORY_ROOT / robot["finger_lookup"],
            left=WorkcellLayout._mount(mounts["left"]),
            right=WorkcellLayout._mount(mounts["right"]),
            mount_plate=WorkcellLayout._vec3(raw["mount_plate"]["size"]),
            table=TableLayout(centre_xy=(cx, cy), size=WorkcellLayout._vec3(table["size"]),
                              top_z=float(table["top_z"]), rgba=WorkcellLayout._rgba(table["rgba"])),
            cam_high=CameraLayout(lens=WorkcellLayout._vec3(cam["lens"]), look_at=WorkcellLayout._vec3(cam["look_at"]),
                                  fovy_deg=float(cam["fovy_deg"]), resolution=(width, height),
                                  post_size=float(cam["post_size"])),
            backdrop=BackdropLayout(centre=WorkcellLayout._vec3(backdrop["centre"]),
                                    size=WorkcellLayout._vec3(backdrop["size"]),
                                    rgba=WorkcellLayout._rgba(backdrop["rgba"])),
            home_left=home[0].copy(),
            home_right=home[1].copy(),
        )

    @staticmethod
    def _mount(raw: dict[str, Any]) -> MountLayout:
        return MountLayout(pos=WorkcellLayout._vec3(raw["pos"]), yaw=float(raw["yaw"]),
                           wrist_camera_yaw=float(raw["wrist_camera_yaw"]))

    @staticmethod
    def _vec3(values: list[float]) -> tuple[float, float, float]:
        x, y, z = (float(v) for v in values)
        return x, y, z

    @staticmethod
    def _rgba(values: list[float]) -> tuple[float, float, float, float]:
        r, g, b, a = (float(v) for v in values)
        return r, g, b, a
