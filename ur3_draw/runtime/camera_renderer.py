"""Offscreen RGB rendering of named model cameras, one `mujoco.Renderer` per camera at a fixed image size.

Images are returned top-down (row 0 is the top of the image), the canonical `image_row_order`. Every geom of the
model fits in a renderer's scene (`max_geom` = model geoms + `SCENE_GEOM_MARGIN` for decorative elements).
Each renderer holds its own OpenGL context; `close` releases them while the context library is still loaded.
"""

import mujoco
import numpy as np

SCENE_GEOM_MARGIN: int = 100


class CameraRenderer:
    def __init__(self, model: mujoco.MjModel, sizes: dict[str, tuple[int, int]]) -> None:
        """`sizes`: camera name -> (height, width) in px."""
        self._renderers: dict[str, mujoco.Renderer] = {}
        for camera, (height, width) in sizes.items():
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                raise ValueError(f"model has no camera {camera!r}")
            self._renderers[camera] = mujoco.Renderer(model, height=height, width=width,
                                                      max_geom=model.ngeom + SCENE_GEOM_MARGIN)

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        """(H, W, 3) uint8, top-down rows."""
        renderer = self._renderers[camera]
        renderer.update_scene(data, camera=camera)
        return renderer.render()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
