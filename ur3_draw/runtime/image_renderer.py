"""The interfaces of the images the pipeline's camera readers take: colour images of named model cameras, and the true
depth image of one camera.

`ImageRenderer` (`CameraRenderer`: MuJoCo; `IsaacCameraRenderer`: Isaac Sim):
- `render(data, camera)`: (H, W, 3) uint8 of camera `camera` in the state `data`, top row first, at the image size
  the renderer was made with for that camera;
- `upload_texture(texture_id)`: the current `model.tex_data` of texture `texture_id` is what the next `render` shows;
- `close()`.

`DepthSource` (`MujocoDepthSource`; `IsaacDepthSource`):
- `true_depth(data)`: (H, W) float64 m along the camera's optical axis, `far` where nothing was hit;
- `far`: m;
- `close()`.
"""

from typing import Protocol

import mujoco
import numpy as np


class ImageRenderer(Protocol):
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray: ...

    def upload_texture(self, texture_id: int) -> None: ...

    def close(self) -> None: ...


class DepthSource(Protocol):
    far: float

    def true_depth(self, data: mujoco.MjData) -> np.ndarray: ...

    def close(self) -> None: ...
