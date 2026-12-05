"""The brush workcell of the sheet pipeline, built once: the rig on a paper that the camera locates, and the writer.

`SheetSession(root, brush, station, canvas, paper_offset, initial, frame_every, on_frame, camera_offsets, renderer,
render_log)`:
- scene: the brush config `brush` with the ink station `station` (both relative to `root`), the paper where `canvas`
  puts it; the scene's paper is `paper_offset` (m) thicker than the controller assumes (`Workcell.paper_offset`);
- the paper sheet at the `initial` pose (`SheetPose`) from its nominal one;
- `renderer` picks who renders the camera images (`ImageRenderer`): `MUJOCO_RENDERER` (MuJoCo, `CameraRenderer`) or
  `ISAAC_RENDERER` (Isaac Sim: `render_server`, an `IsaacRenderServer` started with `ISAAC_STEPS` steps per image,
  its output to `render_log`; MuJoCo keeps the physics, the brush and the ink);
  - `survey_renderer`: `cam_high` at `SURVEY_SIZE` and the wrist camera at `WRIST_SIZE`;
  - `video_renderer`: both at the video sizes `VIDEO_CAM`, `VIDEO_WRIST` (MuJoCo: the rig's own renderer);
  - `depth_source(camera, size)`: the true depth image of a camera (`DepthSource`);
  - `close()` stops the render server;
- `wrist_calibration`: the wrist camera's photometric calibration for the renderer (`WRIST_CALIBRATIONS`: the grey of
  paper and ink, and whether grey is read in linear intensity);
- `locator` (`PaperLocator`, `cam_high`), `wrist_view` (`WristView`, the wrist geometry's self mask, a unit
  calibration in the grey space of `wrist_calibration`: the locators and the height ladder read grey, not ink) and
  `wrist_locator` (`WristPaperLocator`), all on the paper top `paper_top` (the assumed one, `Workcell.paper_top`, at
  first); `set_paper_top(z)` rebuilds the three on another
  paper top (a calibrated one) and hands them to the writer;
- `writer` (`SheetWriter`), calling `on_frame(row)` every `frame_every` rows;
- the controller's camera poses: `cam_high_pose` (world rotation, position), `hand_eye` (the wrist camera in the
  flange frame, `WristView.hand_eye`) and `geometry` (`WristGeometry`: the wrist camera from the tool tip, its self
  mask), taken from the model and the wrist geometry file before `camera_offsets` (camera name -> `CameraOffset`)
  move the scene's cameras; the locators and `wrist_view` read these, never the scene's cameras.
  `set_cameras(cam_high_pose, hand_eye, geometry)` replaces them (a calibration) and rebuilds the locators.
`paper_size_uv` is the paper's size in its own frame (u, v) mm (`SheetLayout`).
"""

import json
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from ur3_draw.brush_pipeline.sheet_writer import SheetWriter
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.ink_station_config import InkStationConfig
from ur3_draw.runtime.camera_offset import CameraOffset, camera_world_pose
from ur3_draw.isaac_render.isaac_camera_renderer import IsaacCameraRenderer, IsaacDepthSource, IsaacRenderServer
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.depth_renderer import MujocoDepthSource
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.image_renderer import DepthSource, ImageRenderer
from ur3_draw.runtime.paper_locator import PaperLocator
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.paper_view import PaperView, PhotometricMap
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.runtime.wrist_paper_locator import WristPaperLocator
from ur3_draw.runtime.wrist_view import WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM

SURVEY_SIZE: tuple[int, int] = (1080, 1920)
WRIST_SIZE: tuple[int, int] = (720, 1280)  # the wrist geometry's image size
VIDEO_CAM: tuple[int, int] = (360, 640)
VIDEO_WRIST: tuple[int, int] = (360, 640)
PAPER_VIEW: str = "configs/paper_view.json"
GEOMETRY: str = "configs/wrist_geometry.npz"
MUJOCO_RENDERER: str = "mujoco"
ISAAC_RENDERER: str = "isaac"
RENDERERS: tuple[str, ...] = (MUJOCO_RENDERER, ISAAC_RENDERER)
WRIST_CALIBRATIONS: dict[str, str] = {MUJOCO_RENDERER: "configs/wrist_view.json",
                                      ISAAC_RENDERER: "configs/wrist_view_isaac.json"}
ISAAC_STEPS: int = 2


class SheetSession:
    def __init__(self, root: Path, brush: str, station: str, canvas: str, paper_offset: float, initial: SheetPose,
                 frame_every: int, on_frame: Callable[[int], None],
                 camera_offsets: dict[str, CameraOffset] | None = None, renderer: str = MUJOCO_RENDERER,
                 render_log: Path | None = None) -> None:
        if renderer not in RENDERERS:
            raise ValueError(f"renderer {renderer!r}, expected one of {RENDERERS}")
        if renderer == ISAAC_RENDERER and render_log is None:
            raise ValueError("the Isaac renderer needs render_log")
        self.brush = BrushConfig.load(root / brush)
        self.station = InkStationConfig.load(root / station)
        self.cell = Workcell(root, self.brush, ink_station=self.station, canvas=canvas, paper_offset=paper_offset)
        cell = self.cell
        self.rig = DrawingRig.build(cell, 1, cell.backend_config(VIDEO_CAM, VIDEO_WRIST), "brush")
        self.model, self.data = self.rig.scene.arm_scene.model, self.rig.env.data
        model = self.model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SURVEY_SIZE[1])
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), SURVEY_SIZE[0])
        paper_px = self.rig.ink.raster.mask().shape
        view = PaperView(CAM_HIGH, SURVEY_SIZE, PhotometricMap.load(root / PAPER_VIEW, CAM_HIGH, SURVEY_SIZE),
                         paper_px)
        self.view = view
        self.size_xy = np.asarray(cell.canvas.paper.size_xy, dtype=float)
        self.paper_size_uv = (self.size_xy[1] * 1000.0, self.size_xy[0] * 1000.0)
        self.geometry = WristGeometry.load(root / GEOMETRY)
        self.wrist_calibration = WristCalibration(**json.loads((root / WRIST_CALIBRATIONS[renderer]).read_text()))
        mujoco.mj_kinematics(model, self.data)
        mujoco.mj_camlight(model, self.data)
        self.cam_high_pose = camera_world_pose(model, self.data, CAM_HIGH)
        self.hand_eye = WristView.hand_eye_of(model, DRAWING_ARM)
        for name, offset in (camera_offsets or {}).items():
            offset.apply(model, name)
        mujoco.mj_kinematics(model, self.data)
        mujoco.mj_camlight(model, self.data)
        self._locators(cell.paper_top)
        self.sheet = self.rig.ink.sheet
        self.sheet.set_pose(initial)
        self.render_server: IsaacRenderServer | None = None
        self.survey_renderer: ImageRenderer
        self.video_renderer: ImageRenderer
        if renderer == ISAAC_RENDERER:
            self.render_server = IsaacRenderServer(model, self.brush, self.rig.ink, self.rig.scene.paper_texture_id,
                                                   self.rig.scene.tuft_geom_id, root, render_log, ISAAC_STEPS)
            self.survey_renderer = IsaacCameraRenderer(self.render_server,
                                                       {CAM_HIGH: SURVEY_SIZE, WRIST_CAMERA: WRIST_SIZE})
            self.video_renderer = IsaacCameraRenderer(self.render_server,
                                                      {CAM_HIGH: VIDEO_CAM, WRIST_CAMERA: VIDEO_WRIST})
        else:
            self.survey_renderer = CameraRenderer(model, {CAM_HIGH: SURVEY_SIZE, WRIST_CAMERA: WRIST_SIZE})
            self.video_renderer = self.rig.renderer
        self.writer = SheetWriter(self.rig, cell, self.locator, self.wrist_locator, self.survey_renderer, frame_every,
                                  on_frame)

    def _locators(self, paper_top: float) -> None:
        cell, model = self.cell, self.model
        self.paper_top = paper_top
        self.locator = PaperLocator(model, self.view, paper_top, cell.paper_centre, self.size_xy, self.cam_high_pose)
        unit = WristCalibration(1.0, 0.0, self.wrist_calibration.linear_light)
        self.wrist_view = WristView(model, DRAWING_ARM, WRIST_SIZE, paper_top, unit, self.geometry.self_mask,
                                    self.hand_eye)
        self.wrist_locator = WristPaperLocator(model, self.wrist_view, paper_top, cell.paper_centre, self.size_xy)

    def set_paper_top(self, paper_top: float) -> None:
        self._locators(paper_top)
        self.writer.locator = self.locator
        self.writer.wrist_locator = self.wrist_locator

    def depth_source(self, camera: str, size: tuple[int, int]) -> DepthSource:
        if self.render_server is not None:
            return IsaacDepthSource(self.render_server, camera, size)
        return MujocoDepthSource(self.model, camera, size)

    def close(self) -> None:
        if self.render_server is not None:
            self.render_server.close()

    def set_cameras(self, cam_high_pose: tuple[np.ndarray, np.ndarray], hand_eye: tuple[np.ndarray, np.ndarray],
                    geometry: WristGeometry) -> None:
        self.cam_high_pose, self.hand_eye, self.geometry = cam_high_pose, hand_eye, geometry
        self.set_paper_top(self.paper_top)
