"""Cameras of the Isaac Sim mirror and the one render product that images them: one USD camera per camera name, made
at its first request; the render product takes the requested camera and size before each image.

Import after the Kit app has started (`SimulationApp`): this module imports `omni` and `pxr`.

`RenderViews(stage, steps, config)` (`RenderConfig`) and `render(camera, height, width, fovy, rotation, position,
depth)`:
- the camera prim takes the world pose (rotation columns: the camera's x, y, z; it looks along -z with y up, as a
  MuJoCo camera) and a pinhole of vertical field of view `fovy`, square pixels and the principal point at the image
  centre: focal length `FOCAL_MM`, vertical aperture 2 f tan(fovy / 2), horizontal aperture that times width / height;
- the render product (made at the first request, with an "rgb" annotator, and a "distance_to_image_plane" annotator
  from the first depth request on) points at that camera and takes the size (`UsdRender.Product` camera relationship
  and resolution, in the session layer). Switching the updates of several products on and off instead ran the
  renderer out of resource descriptors after a few hundred switches;
- exposure: making the render product gives its first camera Replicator's exposure (the `OmniRtx` exposure schemas,
  f-stop 5, exposure time 0.02 s); every other camera gets the same schemas and attribute values (`EXPOSURE_KEYS`)
  before it is first used. A camera with USD's defaults (f-stop 1, 1 s) renders white. Then the camera's
  `exposure:time` is the config's `CameraLook.exposure_time_s` for its name, where given;
- `steps` Replicator steps that do not advance the timeline (`rep.orchestrator.step(delta_time=0)`): the annotators
  return the frame of the step before, so a change of the scene shows from the second step on;
- returns the "rgb" annotator's image without alpha and, with `depth`, the depth annotator's (m along the optical
  axis, inf where nothing was hit).
"""

import math
import re

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom, UsdRender

from ur3_draw.isaac_render.render_config import RenderConfig
from ur3_draw.isaac_render.render_messages import CLIP_FAR, CLIP_NEAR
from ur3_draw.isaac_render.scene_mirror import UsdPose

FOCAL_MM: float = 18.0
PRODUCT_NAME: str = "pipeline_camera"
EXPOSURE_KEYS: tuple[str, ...] = ("exposure", "omni:rtx:autoExposure")
EXPOSURE_TIME: str = "exposure:time"


class RenderViews:
    def __init__(self, stage: object, steps: int, config: RenderConfig) -> None:
        self.stage = stage
        self.steps = steps
        self.config = config
        self.cameras: dict[str, tuple[object, object]] = {}  # name -> (UsdGeom.Camera, transform op)
        self.product: object | None = None
        self.usd_product: UsdRender.Product | None = None
        self.rgb: object | None = None
        self.depth: object | None = None
        self.exposure: tuple[list[str], list[tuple[str, object, object]]] | None = None  # schemas, (name, type, value)
        self.exposed: set[str] = set()

    def _camera(self, name: str) -> tuple[object, object]:
        if name not in self.cameras:
            path = "/World/Cameras/" + re.sub(r"[^A-Za-z0-9_]", "_", name)
            cam = UsdGeom.Camera.Define(self.stage, path)
            cam.CreateFocalLengthAttr(FOCAL_MM)
            cam.CreateClippingRangeAttr(Gf.Vec2f(CLIP_NEAR, CLIP_FAR))
            op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
            self.cameras[name] = (cam, op)
        return self.cameras[name]

    def _expose(self, name: str, cam: object) -> None:
        prim = cam.GetPrim()
        path = str(prim.GetPath())
        if path in self.exposed:
            return
        if self.exposure is None:
            attrs = [(a.GetName(), a.GetTypeName(), a.Get()) for a in prim.GetAttributes()
                     if a.GetName().startswith(EXPOSURE_KEYS) and a.Get() is not None]
            self.exposure = (list(prim.GetAppliedSchemas()), attrs)
        schemas, attrs = self.exposure
        for schema in schemas:
            prim.AddAppliedSchema(schema)
        for attr, type_name, value in attrs:
            prim.CreateAttribute(attr, type_name).Set(value)
        exposure_time = self.config.camera(name).exposure_time_s
        if exposure_time is not None:
            prim.GetAttribute(EXPOSURE_TIME).Set(float(exposure_time))
        self.exposed.add(path)

    def _point(self, name: str, cam: object, height: int, width: int, depth: bool) -> None:
        if self.product is None:
            self.product = rep.create.render_product(str(cam.GetPath()), (width, height), force_new=True,
                                                     name=PRODUCT_NAME)
            self.usd_product = UsdRender.Product(self.stage.GetPrimAtPath(self.product.path))
            self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            self.rgb.attach([self.product])
        self._expose(name, cam)
        if depth and self.depth is None:
            self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth.attach([self.product])
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.usd_product.GetCameraRel().SetTargets([cam.GetPath()])
            self.usd_product.GetResolutionAttr().Set(Gf.Vec2i(width, height))

    def render(self, camera: str, height: int, width: int, fovy: float, rotation: np.ndarray, position: np.ndarray,
               depth: bool) -> tuple[np.ndarray, np.ndarray]:
        cam, op = self._camera(camera)
        vertical = 2.0 * FOCAL_MM * math.tan(math.radians(fovy) / 2.0)
        cam.GetVerticalApertureAttr().Set(vertical)
        cam.GetHorizontalApertureAttr().Set(vertical * width / height)
        op.Set(UsdPose.matrix(rotation, position))
        self._point(camera, cam, height, width, depth)
        for _ in range(self.steps):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        rgb = np.ascontiguousarray(np.asarray(self.rgb.get_data())[..., :3])
        if rgb.shape[:2] != (height, width):
            raise RuntimeError(f"camera {camera!r}: image {rgb.shape[:2]}, requested {(height, width)}")
        if not depth:
            return rgb, np.zeros((0, 0), dtype=np.float32)
        return rgb, np.ascontiguousarray(np.asarray(self.depth.get_data(), dtype=np.float32))
