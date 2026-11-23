"""Paper view of `cam_high` (`PaperView`, `ur3_draw/runtime/paper_view.py`): the survey pose of the right arm, the
photometric calibration of a camera mode, and the darkness read from rendered images of stored sketch episodes
against their graphite raster.

Usage (repository root; worktree: add `PYTHONPATH=<worktree>`):
  MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 1080 --width 1920 \
      --out-dir runs/sketch/camera
  MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 1080 --width 1920 \
      --out-dir runs/sketch/camera [--episodes still_012 camera ...] [--fractions 0.25 0.5 0.75 1.0]

Scene (`PaperScene`): the pencil scene (`DrawingRig.tool_scene`, `configs/pencil.json`) with the model's offscreen
buffer enlarged to the image size when it is smaller (`scenes/drawing_base.xml` has 1280 x 720), a `CameraRenderer`
of `cam_high` alone at (height, width), the scene's `PencilInk` and an `MjData` with the left arm at the
teleoperation home, the right arm at the survey pose and the other joints (finger joints) at the model's `qpos0`,
after `mj_forward`. The renderer is opened only when the device has at least `--min-free-mib` free (`nvidia-smi`).
The scene has no light besides the headlight, so nothing casts shadows.

Survey pose (`SurveyPose`): the pencil tip at painter xy `SURVEY_XY`, `SURVEY_HEIGHT` above the paper top, pencil
down at the canvas yaw (`PenIK.solve_from_seeds`, `PenIK.pen_down_quat(canvas.pen_yaw)`). Checked at the image size:
IK convergence and branch, the rig boundary margins (`LimitMonitor.margins`), contacts of the right arm's collision
geoms with the table top or the left arm, and a ray through every pixel centre from the camera (`mj_multiRay`, the
camera body excluded): pixels inside the projected paper whose first hit is not the paper (occluded), pixels whose
first hit belongs to the right arm other than its base link, and the distance of the nearest such pixel from the
projected paper (clearance, px).

Projected corners (`PinholeCamera`): the four top corners of the paper geom, projected with the camera's pose
(`cam_xpos`, `cam_xmat`), vertical field of view (`cam_fovy`), square pixels and the principal point at the image
centre, in the order of `PaperView.paper_corners`. The corner error in mm is the detected corner mapped to the paper
raster through the homography of the projected corners, minus the raster corner. `thickness_px` is the image shift
of each corner moved down by the paper thickness: the extent of the paper's side faces in the image.

calibrate: for each darkness level of `LEVELS` (and `max_darkness` at the largest force) the drawing box of a square
target at the canvas centre (10 cm, `SketchBox`) is filled by `PencilInk.update` with ideal tips: lines along the
raster columns through the centre of every raster row of the box, 1 mm per update (each sub-step one raster pixel),
alternately in opposite directions and joined pressed, at the force whose single pass gives that darkness
(F = -ln(1 - D / max_darkness) * saturation_graphite * paper_px_per_m / wear_coefficient, the uniform deposit of
lines one pixel apart); the texture is uploaded, the frame rendered and rectified onto the box grid. Per level: the
mean `paper_tone` / 255 and the mean rectified grey over the box without `CAL_BORDER` at each side. The map through
these pairs (`PhotometricMap.fit`) is written into `configs/paper_view.json`; the levels go to
`<out>/calibration_<W>x<H>.json` with the frames of three levels.

measure: per stored sketch episode (`data/generated/ur3/sketch_subject_v5/<name>.canonical.h5`, `ep_0`) the episode's
`PencilInk` is rebuilt row by row from `obs/pen_tip_world` as `scripts/sketch_episode_video.py` does (row t shows the
updates with the tips of rows 1 ... t) to the rows round(f * (T - 1)) for each fraction f; each state is rendered at
the survey pose and read by `PaperView.darkness` on the episode's drawing box (`SketchBox`). Measured per row: the
corners against the projected ones, and the view's darkness against the raster's (`paper_tone` / 255 on the box)
blurred by `SIGMAS` (`BlurredTone.compare`: MAE, Pearson r). Time per observation: `CameraRenderer.render`,
`PaperView.corners` and `PaperView.darkness` (median of `TIMING_REPEATS` on the last frame), and one texture upload;
GPU memory of this process (`GpuSampler.sample`) after the renders. Output: `<out>/measure_<W>x<H>.json`, the frame
of each episode's last row with the detected corners, and per episode a sheet of view darkness | raster darkness per
row.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.draw import polygon2mask

from draw_metrics.blurred_tone import BlurredTone
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, RigLimits
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH, TABLE_GEOM
from ur3_draw.runtime.drawing_rig import (BRUSH, IK_DAMPING, IK_ITERATIONS, IK_MAX_STEP, IK_TOL_POS, IK_TOL_ROT,
                                          PENCIL, DrawingRig, Workcell)
from ur3_draw.runtime.gpu_sampler import GpuSampler
from ur3_draw.runtime.paper_view import PaperView, PhotometricMap
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.scene.scene_factory import DrawingScene
from ur3_draw.scene.sheet_spec import PAPER_GEOM
from ur3_draw.sketch_planning.sketch_episode import TONE_SCALE, SketchBox

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
CALIBRATION: Path = REPOSITORY_ROOT / "configs" / "paper_view.json"
EPISODES: Path = REPOSITORY_ROOT / "data" / "generated" / "ur3" / "sketch_subject_v5"
EPISODE: str = "ep_0"
CAMERA_BODY: str = "cam_high/d435i"
SURVEY_XY: tuple[float, float] = (0.25, -0.19)  # m, painter frame: the pencil tip at the survey pose
SURVEY_HEIGHT: float = 0.10  # m, survey tip above the paper top
BOX_SIZE: float = 0.10  # m, the calibration box: drawing box of a square target at the canvas centre
LEVELS: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(17))  # darkness 0 ... 0.80
CAL_BORDER: float = 0.005  # m, excluded at each side of the calibration box
FILL_STEP_PX: int = 8  # raster px per ink update along a fill line (1 mm)
SIGMAS: tuple[float, float, float] = (0.001, 0.002, 0.004)  # m
FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
TEST_TARGETS: tuple[str, ...] = ("still_002", "still_012", "vermeer", "camera")
TIMING_REPEATS: int = 20
RAY_CUTOFF: float = 10.0  # m
SHEET_PANEL: int = 240  # px, side of a sheet panel
CORNER_MARK: float = 6.0  # px
CORNER_RGB: tuple[int, int, int] = (230, 30, 30)
PROJECTED_RGB: tuple[int, int, int] = (40, 120, 230)
PAPER_RGB: np.ndarray = np.array([246, 243, 236], dtype=np.float64)


@dataclass(frozen=True)
class SurveyCheck:
    q: list[float]  # rad, right arm joints
    tip_world: list[float]  # m
    tip_painter: list[float]  # m
    ik_converged: bool
    ik_pos_err_mm: float
    elbow_margin_deg: float
    wrist_axis_margin_m: float
    arm_contacts: int  # right-arm collision geoms against the table top or the left arm
    paper_pixels: int  # pixel centres inside the projected paper
    occluded_pixels: int  # of these, first hit not the paper
    arm_pixels: int  # pixels whose first hit is the right arm without its base link
    clearance_px: float  # nearest such pixel to the projected paper


@dataclass(frozen=True)
class CameraGeometry:
    focal_px: float
    projected_corners: list[list[float]]  # (4, 2) px
    distance_to_box_centre_m: float  # lens to the box centre on the paper top
    mm_per_px_rows: float  # paper mm per image px along the raster rows (world x) at the box centre
    mm_per_px_cols: float  # along the raster columns (world y)
    thickness_px: list[float]  # per corner: image shift of the corner moved down by the paper thickness


@dataclass(frozen=True)
class CornerErrors:
    detected: list[list[float]]  # (4, 2) px
    error_px: list[float]  # per corner, |detected - projected|
    error_mm: list[float]  # per corner, on the paper
    box_error_mm: float  # largest displacement of the box corners and centre between the two homographies


@dataclass(frozen=True)
class LevelRecord:
    target_darkness: float
    force_n: float
    raster_darkness: float  # mean paper_tone / 255 over the inner box
    raster_darkness_std: float
    grey: float  # mean rectified grey over the inner box
    grey_std: float
    mapped_darkness_mean: float  # the fitted map applied to the rectified inner box
    mapped_darkness_std: float
    corners: CornerErrors


@dataclass(frozen=True)
class RowRecord:
    episode: str
    fraction: float
    row: int
    rows: int
    corners: CornerErrors
    view_mean: float  # mean view darkness on the box
    raster_mean: float  # mean paper_tone / 255 on the box
    mae: list[float]  # per sigma of SIGMAS
    correlation: list[float]
    ssim: list[float]


@dataclass(frozen=True)
class Timing:
    render_ms: float  # median CameraRenderer.render
    corners_ms: float  # median PaperView.corners
    darkness_ms: float  # median PaperView.darkness (corners, homography, sampling, map)
    upload_ms: float  # one CameraRenderer.upload_texture of the paper texture
    gpu_mib: int  # this process in the nvidia-smi table
    device_free_mib: int


class PinholeCamera:
    """Projection and pixel rays of a model camera at one image size (module docstring)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, camera: str, size: tuple[int, int]) -> None:
        camera_id = model.camera(camera).id
        self.height, self.width = size
        self.position = data.cam_xpos[camera_id].copy()
        self.rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()  # columns: right, up, backwards
        self.focal = 0.5 * self.height / np.tan(0.5 * np.radians(float(model.cam_fovy[camera_id])))

    def project(self, world: np.ndarray) -> np.ndarray:
        """(N, 3) world m -> (N, 2) (x, y) px."""
        local = (np.asarray(world, dtype=float) - self.position) @ self.rotation
        depth = -local[:, 2]
        return np.column_stack([0.5 * self.width + self.focal * local[:, 0] / depth,
                                0.5 * self.height - self.focal * local[:, 1] / depth])

    def pixel_rays(self) -> np.ndarray:
        """(H * W, 3) unit world directions through the pixel centres, row-major."""
        y, x = np.mgrid[0:self.height, 0:self.width] + 0.5
        local = np.stack([(x - 0.5 * self.width) / self.focal, -(y - 0.5 * self.height) / self.focal,
                          -np.ones_like(x)], axis=-1).reshape(-1, 3)
        world = local @ self.rotation.T
        return world / np.linalg.norm(world, axis=1, keepdims=True)


class PaperScene:
    """The pencil scene, its ink and a `cam_high` renderer at one size, the right arm at the survey pose."""

    def __init__(self, cell: Workcell, size: tuple[int, int], min_free_mib: int) -> None:
        pencil = cell.pencil
        if pencil is None:
            raise ValueError("the paper scene needs a workcell with a pencil")
        self.cell = cell
        self.pencil = pencil
        self.size = size
        self.scene: DrawingScene = DrawingRig.tool_scene(cell, 1, "pencil")
        self.model = self.scene.arm_scene.model
        self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), size[0])
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), size[1])
        used, total, _ = GpuSampler.sample(set())
        if total - used < min_free_mib:
            raise SystemExit(f"GPU has {total - used} MiB free, below {min_free_mib} MiB: not opening a renderer")
        self.renderer = CameraRenderer(self.model, {CAM_HIGH: size})
        ink = DrawingRig.tool_ink(cell, self.scene, "pencil")
        if not isinstance(ink, PencilInk):
            raise TypeError(f"pencil tool ink is {type(ink).__name__}")
        self.ink = ink
        self.data = mujoco.MjData(self.model)
        self.survey = SurveyPose(self)
        self.camera = PinholeCamera(self.model, self.data, CAM_HIGH, size)
        self.raster_shape = (int(round(cell.canvas.paper.size_xy[0] * pencil.paper_px_per_m)),
                             int(round(cell.canvas.paper.size_xy[1] * pencil.paper_px_per_m)))

    def show(self) -> np.ndarray:
        """Uploads the paper texture and renders `cam_high`."""
        self.renderer.upload_texture(self.scene.paper_texture_id)
        return self.renderer.render(self.data, CAM_HIGH)

    def paper_corners_world(self) -> np.ndarray:
        """(4, 3) top corners of the paper geom in the order of `PaperView.paper_corners` (raster (0, 0), (0, C),
        (R, C), (R, 0): world (x min, y min), (x min, y max), (x max, y max), (x max, y min))."""
        geom = self.model.geom(PAPER_GEOM).id
        centre = self.data.geom_xpos[geom]
        axes = self.data.geom_xmat[geom].reshape(3, 3)
        half = self.model.geom_size[geom]
        signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        return np.array([centre + axes @ np.array([sx * half[0], sy * half[1], half[2]]) for sx, sy in signs])

    def raster_to_world(self, rc: np.ndarray) -> np.ndarray:
        """(N, 2) continuous raster (row, column) -> (N, 2) world xy m on the paper."""
        size = np.asarray(self.cell.canvas.paper.size_xy, dtype=float)
        corner = self.cell.paper_centre - size / 2.0
        return corner + np.asarray(rc, dtype=float) * size / np.asarray(self.raster_shape, dtype=float)

    def calibration_box(self) -> SketchBox:
        """The drawing box of a square target at the canvas centre."""
        centre = np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy, dtype=float)
        placement = GlyphPlacement(top_left_xy=centre - BOX_SIZE / 2.0, size=BOX_SIZE)
        return SketchBox(self.cell, self.pencil, placement, (1, 1))

    def geometry(self, projected: np.ndarray, box: SketchBox) -> CameraGeometry:
        camera = self.camera
        top = self.cell.paper_top
        centre_rc = np.array([[(box.rows.start + box.rows.stop) / 2, (box.cols.start + box.cols.stop) / 2]])
        x, y = self.raster_to_world(centre_rc)[0]
        mm = 1e-3
        world = np.array([[x, y, top], [x + mm, y, top], [x, y + mm, top]])
        px = camera.project(world)
        lower = self.paper_corners_world() - np.array([0.0, 0.0, self.cell.canvas.paper.thickness])
        return CameraGeometry(focal_px=float(camera.focal), projected_corners=projected.tolist(),
                              distance_to_box_centre_m=float(np.linalg.norm(world[0] - camera.position)),
                              mm_per_px_rows=float(1.0 / np.linalg.norm(px[1] - px[0])),
                              mm_per_px_cols=float(1.0 / np.linalg.norm(px[2] - px[0])),
                              thickness_px=np.linalg.norm(camera.project(lower) - projected, axis=1).tolist())

    def close(self) -> None:
        self.renderer.close()


class SurveyPose:
    """The right arm at the survey pose in the scene's `MjData` and its checks (module docstring)."""

    def __init__(self, paper: PaperScene) -> None:
        cell = paper.cell
        arm = paper.scene.arm_scene
        self.paper = paper
        ik = PenIK(arm, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.tip_painter = np.array([*SURVEY_XY, cell.canvas.canvas_map.paper_top_z + SURVEY_HEIGHT])
        self.tip_world = cell.frame.origin_world + self.tip_painter
        self.ik = ik.solve_from_seeds(self.tip_world, PenIK.pen_down_quat(cell.canvas.pen_yaw))
        self.monitor = LimitMonitor(arm, RigLimits())
        data = paper.data
        data.qpos[:] = paper.model.qpos0
        data.qpos[arm.left.qpos_adr] = cell.layout.home_left
        data.qpos[arm.right.qpos_adr] = self.ik.q
        mujoco.mj_forward(paper.model, data)

    def check(self, camera: PinholeCamera, projected: np.ndarray) -> SurveyCheck:
        paper = self.paper
        model, data = paper.model, paper.data
        arm = paper.scene.arm_scene
        margins = self.monitor.margins(self.ik.q)
        obstacles = np.concatenate([[model.geom(TABLE_GEOM).id], arm.left.geom_ids])
        pairs = data.contact.geom[:data.ncon]
        contacts = int(np.sum((np.isin(pairs[:, 0], arm.right.geom_ids) & np.isin(pairs[:, 1], obstacles))
                              | (np.isin(pairs[:, 1], arm.right.geom_ids) & np.isin(pairs[:, 0], obstacles))))
        rays = camera.pixel_rays()
        count = len(rays)
        hit = np.zeros(count, dtype=np.int32)
        distance = np.zeros(count, dtype=np.float64)
        mujoco.mj_multiRay(model, data, camera.position, rays.reshape(-1).copy(), None, 1,
                           model.body(CAMERA_BODY).id, hit, distance, None, count, RAY_CUTOFF)
        hit = hit.reshape(camera.height, camera.width)
        inside = polygon2mask((camera.height, camera.width), projected[:, ::-1] - 0.5)
        body = model.geom_bodyid[np.maximum(hit, 0)]
        right_root = model.body_rootid[arm.right.base_body_id]
        arm_px = (hit >= 0) & (model.body_rootid[body] == right_root) & (body != arm.right.base_body_id)
        clearance = distance_transform_edt(~inside)
        return SurveyCheck(
            q=[float(v) for v in self.ik.q], tip_world=[float(v) for v in self.tip_world],
            tip_painter=[float(v) for v in self.tip_painter], ik_converged=bool(self.ik.converged),
            ik_pos_err_mm=1e3 * float(self.ik.pos_err), elbow_margin_deg=float(margins.elbow_deg),
            wrist_axis_margin_m=float(margins.wrist_axis), arm_contacts=contacts, paper_pixels=int(inside.sum()),
            occluded_pixels=int(np.sum(inside & (hit != model.geom(PAPER_GEOM).id))), arm_pixels=int(arm_px.sum()),
            clearance_px=float(clearance[arm_px].min()) if arm_px.any() else float("inf"))


class CornerCheck:
    """Detected corners against the projected ones (module docstring)."""

    def __init__(self, view: PaperView, projected: np.ndarray, box: SketchBox, px_per_m: float) -> None:
        self.view = view
        self.projected = projected
        self.truth = view.homography(projected)
        self.px_per_m = px_per_m
        r0, r1, c0, c1 = box.rows.start, box.rows.stop, box.cols.start, box.cols.stop
        self.box_points = np.array([[r0, c0], [r0, c1], [r1, c1], [r1, c0], [(r0 + r1) / 2, (c0 + c1) / 2]],
                                   dtype=float)

    def measure(self, detected: np.ndarray) -> CornerErrors:
        error_px = np.linalg.norm(detected - self.projected, axis=1)
        on_paper = self.truth.inverse(detected) - self.view.paper_corners
        error_mm = 1e3 * np.linalg.norm(on_paper, axis=1) / self.px_per_m
        through_detected = self.truth.inverse(self.view.homography(detected)(self.box_points))
        box_mm = 1e3 * np.linalg.norm(through_detected - self.box_points, axis=1) / self.px_per_m
        return CornerErrors(detected=detected.tolist(), error_px=error_px.tolist(), error_mm=error_mm.tolist(),
                            box_error_mm=float(box_mm.max()))


class LevelFill:
    """Fills a drawing box of the raster with one darkness level through `PencilInk.update` (module docstring)."""

    def __init__(self, paper: PaperScene, box: SketchBox) -> None:
        self.paper = paper
        self.box = box
        pencil = paper.pencil
        self.graphite_per_newton = pencil.wear_coefficient / pencil.paper_px_per_m  # one pass, lines 1 px apart

    def force(self, darkness: float) -> float:
        pencil = self.paper.pencil
        return float(-np.log(1.0 - darkness / pencil.max_darkness) * pencil.saturation_graphite
                     / self.graphite_per_newton)

    def fill(self, force: float) -> None:
        paper = self.paper
        ink = paper.ink
        ink.reset()
        if force <= 0.0:
            return
        box = self.box
        z = paper.cell.paper_top - paper.pencil.depth_for(force)
        yaw = float(paper.cell.canvas.pen_yaw)
        steps = (box.cols.stop - box.cols.start) // FILL_STEP_PX
        cols = box.cols.start + 0.5 + FILL_STEP_PX * np.arange(steps + 1, dtype=float)
        for k, row in enumerate(range(box.rows.start, box.rows.stop)):
            line = cols if k % 2 == 0 else cols[::-1]
            xy = paper.raster_to_world(np.column_stack([np.full(len(line), row + 0.5), line]))
            for x, y in xy:
                ink.update(np.array([x, y, z]), yaw)


class StoredEpisode:
    """The tips, drawing box and final raster of one stored sketch episode."""

    def __init__(self, path: Path, cell: Workcell, pencil: PencilConfig) -> None:
        with h5py.File(path, "r") as f:
            record = json.loads(f.attrs["generation"])["pencil"]
            stored = PencilConfig(**{**record, "rgba": tuple(record["rgba"]),
                                     "graphite_rgb": tuple(record["graphite_rgb"])})
            if stored != pencil:
                raise ValueError(f"{path}: the episode's pencil differs from {PENCIL}")
            g = f["episodes"][EPISODE]
            self.tips = g["obs/pen_tip_world"][()]
            self.paper_tone = g["arrays/paper_tone"][()]
            shape = g["arrays/target_image"].shape
            placement = json.loads(g.attrs["placement"])
        self.name = path.name.split(".")[0]
        self.box = SketchBox(cell, pencil, GlyphPlacement(top_left_xy=np.asarray(placement["top_left_xy"], dtype=float),
                                                          size=float(placement["size"])), shape)


class SheetPainter:
    """Darkness panels (paper mixed with graphite by the darkness) in a grid with Pillow."""

    def __init__(self, pencil: PencilConfig) -> None:
        self.graphite = TONE_SCALE * np.asarray(pencil.graphite_rgb, dtype=np.float64)

    def panel(self, darkness: np.ndarray) -> Image.Image:
        d = np.clip(darkness, 0.0, 1.0)[:, :, None]
        image = Image.fromarray(np.rint(PAPER_RGB * (1.0 - d) + self.graphite * d).astype(np.uint8))
        scale = SHEET_PANEL / max(darkness.shape)
        return image.resize((max(1, round(darkness.shape[1] * scale)), max(1, round(darkness.shape[0] * scale))),
                            Image.LANCZOS)

    def sheet(self, rows: list[tuple[Image.Image, Image.Image]], path: Path) -> None:
        gap = 8
        sheet = Image.new("RGB", (2 * SHEET_PANEL + 3 * gap, len(rows) * (SHEET_PANEL + gap) + gap), (255, 255, 255))
        for k, (left, right) in enumerate(rows):
            sheet.paste(left, (gap, gap + k * (SHEET_PANEL + gap)))
            sheet.paste(right, (2 * gap + SHEET_PANEL, gap + k * (SHEET_PANEL + gap)))
        sheet.save(path)



    @staticmethod
    def mark_corners(image: np.ndarray, detected: np.ndarray, projected: np.ndarray, path: Path) -> None:
        """The frame with the projected (blue) and detected (red) corners circled."""
        frame = Image.fromarray(image)
        draw = ImageDraw.Draw(frame)
        for (x, y), colour in [(p, PROJECTED_RGB) for p in projected] + [(p, CORNER_RGB) for p in detected]:
            draw.ellipse([x - CORNER_MARK, y - CORNER_MARK, x + CORNER_MARK, y + CORNER_MARK], outline=colour,
                         width=2)
        frame.save(path)


class Calibration:
    """The `calibrate` command (module docstring)."""

    def __init__(self, paper: PaperScene, out: Path) -> None:
        self.paper = paper
        self.out = out

    @staticmethod
    def inner(box: SketchBox, px_per_m: float) -> tuple[slice, slice]:
        """Window slices of the box grid without `CAL_BORDER` at each side."""
        border = int(round(CAL_BORDER * px_per_m))
        rows, cols = box.rows.stop - box.rows.start, box.cols.stop - box.cols.start
        return slice(border, rows - border), slice(border, cols - border)

    def run(self) -> None:
        paper = self.paper
        pencil = paper.pencil
        size = paper.size
        tag = f"{size[1]}x{size[0]}"
        box = paper.calibration_box()
        projected = paper.camera.project(paper.paper_corners_world())
        survey = paper.survey.check(paper.camera, projected)
        provisional = PhotometricMap(camera=CAM_HIGH, size=size, grey=(0.0, 1.0), darkness=(1.0, 0.0))  # unused
        view = PaperView(CAM_HIGH, size, provisional, paper.raster_shape)  # rectify only: the map is not read
        corner_check = CornerCheck(view, projected, box, pencil.paper_px_per_m)
        fill = LevelFill(paper, box)
        rows, cols = Calibration.inner(box, pencil.paper_px_per_m)
        levels = [(d, fill.force(d)) for d in LEVELS]
        levels.append((pencil.max_darkness, pencil.holder_stiffness * pencil.max_depth))
        raster_levels, grey_levels, corners = [], [], []
        t0 = time.perf_counter()
        for k, (_, force) in enumerate(levels):
            fill.fill(force)
            tone = paper.ink.record().paper_tone
            if tone is None:
                raise TypeError("PencilInk records no paper tone")
            raster_levels.append(box.crop(tone)[rows, cols].astype(np.float64) / TONE_SCALE)
            image = paper.show()
            grey_levels.append(view.rectify(image, box)[rows, cols])
            corners.append(corner_check.measure(view.corners(image)))
            if k in (0, len(levels) // 2, len(levels) - 1):
                Image.fromarray(image).save(self.out / f"calibration_{tag}_level{k:02d}.png")
            print(f"level {k}: darkness {raster_levels[-1].mean():.4f} grey {grey_levels[-1].mean():.4f} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
        paper.ink.reset()
        fitted = PhotometricMap.fit(CAM_HIGH, size, np.array([g.mean() for g in grey_levels]),
                                    np.array([r.mean() for r in raster_levels]))
        fitted.save(CALIBRATION)
        records = []
        for (target, force), raster, grey, corner in zip(levels, raster_levels, grey_levels, corners):
            mapped = fitted.darkness_of(grey)
            records.append(LevelRecord(target_darkness=float(target), force_n=float(force),
                                       raster_darkness=float(raster.mean()), raster_darkness_std=float(raster.std()),
                                       grey=float(grey.mean()), grey_std=float(grey.std()),
                                       mapped_darkness_mean=float(mapped.mean()),
                                       mapped_darkness_std=float(mapped.std()), corners=corner))
        result = dict(size=list(size), survey=asdict(survey), geometry=asdict(paper.geometry(projected, box)),
                      box=dict(rows=[box.rows.start, box.rows.stop], cols=[box.cols.start, box.cols.stop]),
                      levels=[asdict(r) for r in records], map=asdict(fitted), seconds=time.perf_counter() - t0)
        path = self.out / f"calibration_{tag}.json"
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(dict(calibration=str(path), map=asdict(fitted), survey=asdict(survey))))


class Measurement:
    """The `measure` command (module docstring)."""

    def __init__(self, paper: PaperScene, out: Path) -> None:
        self.paper = paper
        self.out = out
        size = paper.size
        self.view = PaperView(CAM_HIGH, size, PhotometricMap.load(CALIBRATION, CAM_HIGH, size), paper.raster_shape)
        self.projected = paper.camera.project(paper.paper_corners_world())
        self.metric = BlurredTone(SIGMAS)
        self.painter = SheetPainter(paper.pencil)

    def run(self, episodes: list[str], fractions: list[float]) -> None:
        paper = self.paper
        size = paper.size
        tag = f"{size[1]}x{size[0]}"
        survey = paper.survey.check(paper.camera, self.projected)
        records: list[RowRecord] = []
        rebuilt: dict[str, int] = {}
        image = np.zeros((*size, 3), dtype=np.uint8)
        box = paper.calibration_box()
        for name in episodes:
            episode = StoredEpisode(EPISODES / f"{name}.canonical.h5", paper.cell, paper.pencil)
            box = episode.box
            sheet = []
            steps = len(episode.tips)
            paper.ink.reset()
            row = 0
            for fraction in sorted(fractions):
                target = int(round(fraction * (steps - 1)))
                while row < target:
                    row += 1
                    paper.ink.update(episode.tips[row], float(paper.cell.canvas.pen_yaw))
                image = paper.show()
                record, view, raster = self.row(episode, fraction, row, image)
                records.append(record)
                sheet.append((self.painter.panel(view), self.painter.panel(raster)))
                if row == steps - 1:
                    tone = paper.ink.record().paper_tone
                    if tone is None:
                        raise TypeError("PencilInk records no paper tone")
                    rebuilt[name] = int(np.count_nonzero(tone != episode.paper_tone))
                    SheetPainter.mark_corners(image, np.asarray(record.corners.detected), self.projected,
                                              self.out / f"frame_{tag}_{name}.png")
            self.painter.sheet(sheet, self.out / f"sheet_{tag}_{name}.png")
        timing = self.timing(image, box)
        result = dict(size=list(size), survey=asdict(survey),
                      geometry=asdict(paper.geometry(self.projected, paper.calibration_box())),
                      sigmas_m=list(SIGMAS), rows=[asdict(r) for r in records],
                      rebuilt_vs_stored_differing_px=rebuilt, timing=asdict(timing))
        path = self.out / f"measure_{tag}.json"
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(dict(measure=str(path), survey=asdict(survey), timing=asdict(timing),
                              rebuilt_vs_stored_differing_px=rebuilt)))

    def row(self, episode: StoredEpisode, fraction: float, row: int,
            image: np.ndarray) -> tuple[RowRecord, np.ndarray, np.ndarray]:
        """The record of one rendered row, the view's darkness and the raster's on the box."""
        paper = self.paper
        px_per_m = paper.pencil.paper_px_per_m
        tone = paper.ink.record().paper_tone
        if tone is None:
            raise TypeError("PencilInk records no paper tone")
        raster = episode.box.crop(tone).astype(np.float64) / TONE_SCALE
        corners = CornerCheck(self.view, self.projected, episode.box, px_per_m).measure(self.view.corners(image))
        view = self.view.darkness(image, episode.box)
        scores = self.metric.compare(view, raster, px_per_m).scales
        record = RowRecord(episode=episode.name, fraction=float(fraction), row=row, rows=len(episode.tips),
                           corners=corners, view_mean=float(view.mean()), raster_mean=float(raster.mean()),
                           mae=[s.mae for s in scores], correlation=[s.correlation for s in scores],
                           ssim=[s.ssim for s in scores])
        print(f"{episode.name} {fraction:.2f} row {row}: corner px {max(corners.error_px):.3f} r "
              + "/".join(f"{s.correlation:.3f}" for s in scores) + " mae "
              + "/".join(f"{s.mae:.4f}" for s in scores), flush=True)
        return record, view, raster

    def timing(self, image: np.ndarray, box: SketchBox) -> Timing:
        paper = self.paper
        render, corners, darkness = [], [], []
        for _ in range(TIMING_REPEATS):
            t0 = time.perf_counter()
            paper.renderer.render(paper.data, CAM_HIGH)
            t1 = time.perf_counter()
            self.view.corners(image)
            t2 = time.perf_counter()
            self.view.darkness(image, box)
            t3 = time.perf_counter()
            render.append(t1 - t0)
            corners.append(t2 - t1)
            darkness.append(t3 - t2)
        t0 = time.perf_counter()
        paper.renderer.upload_texture(paper.scene.paper_texture_id)
        upload = time.perf_counter() - t0
        used, total, per_pid = GpuSampler.sample({os.getpid()})
        return Timing(render_ms=1e3 * float(np.median(render)), corners_ms=1e3 * float(np.median(corners)),
                      darkness_ms=1e3 * float(np.median(darkness)), upload_ms=1e3 * upload,
                      gpu_mib=int(per_pid.get(os.getpid(), 0)), device_free_mib=int(total - used))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("calibrate", "measure"))
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", default=list(TEST_TARGETS))
    parser.add_argument("--fractions", nargs="+", type=float, default=list(FRACTIONS))
    parser.add_argument("--min-free-mib", type=int, default=2048, help="free device memory needed to open the renderer")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pencil = PencilConfig.load(REPOSITORY_ROOT / PENCIL)
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH), pencil)
    paper = PaperScene(cell, (args.height, args.width), args.min_free_mib)
    try:
        if args.command == "calibrate":
            Calibration(paper, args.out_dir).run()
        else:
            Measurement(paper, args.out_dir).run(args.episodes, args.fractions)
    finally:
        paper.close()


if __name__ == "__main__":
    main()
