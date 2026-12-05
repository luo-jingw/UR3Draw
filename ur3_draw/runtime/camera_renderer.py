"""Offscreen RGB rendering of named model cameras at fixed image sizes, with run-time texture upload: MuJoCo's
`ImageRenderer` (`image_renderer.py`).

Each camera has its own `CameraView`: an OpenGL context (`mujoco.GLContext`, the backend of `MUJOCO_GL`), an
`MjrContext` on it (font scale 150, offscreen buffer, depth map zero-far), an `MjvScene` that holds every geom of
the model (`max_geom` = model geoms + `SCENE_GEOM_MARGIN` for decorative elements), the default `MjvOption` and a
fixed `MjvCamera`. `render` runs the steps of `mujoco.Renderer`: `mjv_updateScene` with all categories and no
perturbation, `mjr_render`, `mjr_readPixels`, and a vertical flip, so images are top-down (row 0 is the top of the
image), the canonical `image_row_order`.

An `MjrContext` copies the model textures to the GPU when it is made. `upload_texture(texture_id)` copies the current
`model.tex_data` of one texture to every camera's context (`mjr_uploadTexture`), so the next `render` shows it.
`close` releases the contexts while the context library is still loaded.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

SCENE_GEOM_MARGIN: int = 100


@dataclass(frozen=True)
class CameraView:
    gl: mujoco.GLContext
    context: mujoco.MjrContext
    scene: mujoco.MjvScene
    option: mujoco.MjvOption
    camera: mujoco.MjvCamera
    rect: mujoco.MjrRect
    height: int
    width: int


class CameraRenderer:
    def __init__(self, model: mujoco.MjModel, sizes: dict[str, tuple[int, int]]) -> None:
        """`sizes`: camera name -> (height, width) in px."""
        self._model = model
        self._views: dict[str, CameraView] = {}
        for name, (height, width) in sizes.items():
            camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if camera_id < 0:
                raise ValueError(f"model has no camera {name!r}")
            if width > model.vis.global_.offwidth or height > model.vis.global_.offheight:
                raise ValueError(f"camera {name!r}: {width} x {height} exceeds the offscreen buffer "
                                 f"{model.vis.global_.offwidth} x {model.vis.global_.offheight}")
            scene = mujoco.MjvScene(model, maxgeom=model.ngeom + SCENE_GEOM_MARGIN)
            gl = mujoco.GLContext(width, height)
            gl.make_current()
            context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, context)
            context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = camera_id
            self._views[name] = CameraView(gl=gl, context=context, scene=scene, option=mujoco.MjvOption(),
                                           camera=camera, rect=mujoco.MjrRect(0, 0, width, height), height=height,
                                           width=width)

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        """(H, W, 3) uint8, top-down rows."""
        view = self._views[camera]
        mujoco.mjv_updateScene(self._model, data, view.option, None, view.camera, mujoco.mjtCatBit.mjCAT_ALL.value,
                               view.scene)
        view.gl.make_current()
        image = np.empty((view.height, view.width, 3), dtype=np.uint8)
        mujoco.mjr_render(view.rect, view.scene, view.context)
        mujoco.mjr_readPixels(image, None, view.rect, view.context)
        image[:] = np.flipud(image)
        return image

    def upload_texture(self, texture_id: int) -> None:
        """Copies texture `texture_id` of the model to every camera's context."""
        for view in self._views.values():
            view.gl.make_current()
            mujoco.mjr_uploadTexture(self._model, view.context, texture_id)

    def close(self) -> None:
        for view in self._views.values():
            view.context.free()
            view.gl.free()
        self._views.clear()
