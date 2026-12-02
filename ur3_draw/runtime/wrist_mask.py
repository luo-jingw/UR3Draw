"""Self mask of the wrist camera: the image pixels that show the robot itself.

`wrist_self_mask(model, data, arm, size, dilation)`: a ray from the camera through every pixel centre
(`mj_multiRay`, every geom group, the camera body excluded); a pixel whose first hit is a geom of the arm's own tree
(arm links, D405 bracket, gripper, the held tool) is masked, then the mask is dilated by `dilation` pixels
(`scipy.ndimage.binary_dilation`, 3 x 3 structure). The camera is fixed to the flange, so the mask holds for every arm
pose as long as the tool keeps its shape: `data` should hold the tool at rest (the brush lifted).
"""

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation

from ur3_draw.runtime.wrist_view import WRIST_CAMERA

RAY_CUTOFF: float = 5.0  # m
ARM_BASE: str = "base"  # the arm's base body, whose tree holds the arm, the gripper and the tool


def wrist_self_mask(model: mujoco.MjModel, data: mujoco.MjData, arm: str, size: tuple[int, int],
                    dilation: int) -> np.ndarray:
    """(H, W) bool, image rows top-down."""
    height, width = size
    camera = model.camera(f"{arm}/{WRIST_CAMERA}").id
    focal = 0.5 * height / np.tan(np.radians(float(model.cam_fovy[camera])) / 2.0)
    rotation = data.cam_xmat[camera].reshape(3, 3)
    position = data.cam_xpos[camera].copy()
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    local = np.stack([(cols - 0.5 * width) / focal, -(rows - 0.5 * height) / focal, -np.ones_like(cols)], axis=-1)
    rays = local.reshape(-1, 3) @ rotation.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    count = len(rays)
    hit = np.full(count, -1, dtype=np.int32)
    distance = np.zeros(count, dtype=np.float64)
    mujoco.mj_multiRay(model, data, position, rays.reshape(-1).copy(), None, 1, int(model.cam_bodyid[camera]), hit,
                       distance, None, count, RAY_CUTOFF)
    root = model.body_rootid[model.body(f"{arm}/{ARM_BASE}").id]
    body = model.geom_bodyid[np.maximum(hit, 0)]
    mask = ((hit >= 0) & (model.body_rootid[body] == root)).reshape(height, width)
    return binary_dilation(mask, np.ones((3, 3), dtype=bool), iterations=dilation) if dilation > 0 else mask
