"""Geometry of the wrist camera that models placing the camera from the tool pose need, stored in
`configs/wrist_geometry.npz` (`scripts/write_wrist_geometry.py`).

`WristGeometry(size, focal, tip_rotation, tip_position, self_mask)`: the image size (height, width), the focal length
(px, `WristView.focal`), the camera's pose relative to the tool-tip site (`WristView.tip_to_camera`: rotation (3, 3),
position (3,) m) and the self mask (`wrist_self_mask`, (H, W) bool). `of_scene(model, data, arm, size, dilation)`
reads them from a state with the gripper holding the tool at rest.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.runtime.wrist_mask import wrist_self_mask
from ur3_draw.runtime.wrist_view import WRIST_CAMERA, WristView


@dataclass(frozen=True)
class WristGeometry:
    size: tuple[int, int]  # px: height, width
    focal: float  # px
    tip_rotation: np.ndarray  # (3, 3) camera axes in the tip-site frame
    tip_position: np.ndarray  # (3,) m, camera position in the tip-site frame
    self_mask: np.ndarray  # (H, W) bool

    @staticmethod
    def of_scene(model: mujoco.MjModel, data: mujoco.MjData, arm: str, size: tuple[int, int],
                 dilation: int) -> "WristGeometry":
        camera = model.camera(f"{arm}/{WRIST_CAMERA}").id
        focal = 0.5 * size[0] / np.tan(np.radians(float(model.cam_fovy[camera])) / 2.0)
        rotation, position = WristView.tip_to_camera(model, data, arm)
        return WristGeometry(size=size, focal=float(focal), tip_rotation=rotation, tip_position=position,
                             self_mask=wrist_self_mask(model, data, arm, size, dilation))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, size=np.array(self.size), focal=np.array(self.focal),
                            tip_rotation=self.tip_rotation, tip_position=self.tip_position,
                            self_mask=np.packbits(self.self_mask, axis=None))

    @staticmethod
    def load(path: Path) -> "WristGeometry":
        z = np.load(path)
        size = (int(z["size"][0]), int(z["size"][1]))
        mask = np.unpackbits(z["self_mask"], count=size[0] * size[1]).astype(bool).reshape(size)
        return WristGeometry(size=size, focal=float(z["focal"]), tip_rotation=z["tip_rotation"],
                             tip_position=z["tip_position"], self_mask=mask)
