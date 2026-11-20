"""Observations of the brush tool (plan Phase 1). Measured values are printed and written, nothing is asserted.

Sections (`check_brush.py <section> --out <dir>`; `all` runs the first three):
- `footprint` (CPU, `BrushFootprintModel` + `PaperRaster` only), for a centred brush (`tip_set_bias` 0) and the
  configured tip-set brush:
  - straight strokes of `LINE_LENGTH` in 8 view headings at constant depths `LINE_DEPTHS`, advanced in steps of
    `SUBSTEP_TRAVEL` (2 mm per control step / 8 ink sub-steps): the ink width is the inked area of a window of the
    band, `WINDOW` along the heading after the bristles have turned, divided by the window length, at
    `FINE_PX_PER_M` and at the scene's `paper_px_per_m`; against `swept_width(depth, heading, bristle_dir)` with the
    bristle direction of the window's footprints;
  - a circle of radius `CIRCLE_RADIUS` at depth `CIRCLE_DEPTH`, clockwise in the view, drawn twice (starting at
    view angle 0 and 180 deg): the ink extent along the radius at 16 polar angles, each read from the circle whose
    start is at least 90 deg away, against `swept_width` with the local heading and bristle direction.
- `texture` (GPU): the brush scene, the right arm raised out of the paper's view. `BrushInk.update` stamps touch-down
  footprints at `MARKERS` (world points relative to the paper centre, different depths). The textures are uploaded
  (`CameraRenderer.upload_texture`) and `cam_high` is rendered at 640 x 360 and 320 x 180; a top-down free camera
  (`mujoco.Renderer`, made after the stamping, arm and tool hidden) at 800 x 600. Ink pixels are those that differ
  from the render before the stamping; each connected ink region's centroid is compared with the projection of its
  footprint's area centroid. Also the tuft visual against press depth.
- `episodes` (GPU, one spawned process per tool, so GPU memory is attributed per tool): synthetic target sequences in
  the UR3 painter frame, converted to BURGER's painter frame: `lines` (8 headings radiating from the paper centre,
  depth ramp 1 -> 14 mm) and `circle` (constant depth 8 mm, clockwise), each with approach, plunge, stroke, rise and
  lift rows. Each is run `REPEATS` times per process through `EpisodeRunner`, in `ROUNDS` alternating pen and brush
  processes: steps/s of the episode
  loop, time per step in ink updates, texture uploads and rendering, uploads per step, the process's GPU MiB, limits,
  and for the
  brush the press-depth error against the target depth. Frame strips of both cameras, a top-down view of the
  final paper and the paper mask are saved.
- `pen-regression --before A --after B`: every dataset (dtype, shape, bytes) and every attribute of two canonical
  files.

Outputs under `--out` (default `runs/phase1_brush`): `footprint.json`, `footprint_lines.csv`, `footprint_circle.csv`,
`texture.json`, `texture_*.png`, `episodes.json`, `frames/`, `pen_regression.json`.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/check_brush.py all
  .venv/bin/python scripts/check_brush.py pen-regression --before data/generated/ur3/phase1_baseline/pen3.canonical.h5 \
      --after data/generated/ur3/phase1_after/pen3.canonical.h5
"""

import argparse
import csv
import json
import multiprocessing
import os
import subprocess
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import h5py
import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import LIFT_Z
from PIL import Image, ImageDraw
from scipy import ndimage

from burger_repro.target_sequence import TargetSequence, TargetSource
from ur3_draw.brush.footprint_model import BrushFootprint, BrushFootprintModel
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import BURGER_CANVAS_TOP_Z, CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, RigLimits
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA, UR3DrawingEnv
from ur3_draw.runtime.episode_runner import EpisodeMetrics, EpisodeRunner
from ur3_draw.runtime.ink_model import InkChange, InkModel, InkRecord
from ur3_draw.runtime.ink_pool import InkPool
from ur3_draw.scene.scene_factory import DrawingScene, SceneFactory
from ur3_draw.scene.workcell_layout import WorkcellLayout

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
LAYOUT: Path = REPOSITORY_ROOT / "assets/workcell/real_20261103.json"
PEN: Path = REPOSITORY_ROOT / "configs/pen.json"
BRUSH: Path = REPOSITORY_ROOT / "configs/brush.json"
CANVAS: Path = REPOSITORY_ROOT / "configs/canvas.json"
BASE_SCENE: Path = REPOSITORY_ROOT / "scenes/drawing_base.xml"
OUT: Path = REPOSITORY_ROOT / "runs/phase1_brush"
SUBSTEPS: int = 30  # physics steps per control step, as scripts/generate_ur3.py
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_ur3.py
WRIST_SIZE: tuple[int, int] = (240, 320)
IK_SETTINGS: tuple[int, float, float, float, float] = (200, 1e-4, 1e-3, 1e-4, 0.2)  # as scripts/generate_ur3.py
VIEW_HEADINGS_DEG: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
LINE_DEPTHS: tuple[float, ...] = (0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014)  # m
LINE_LENGTH: float = 0.06  # m
SUBSTEP_TRAVEL: float = 0.00025  # m, 2 mm per control step / 8 ink sub-steps
WINDOW: tuple[float, float] = (0.010, 0.020)  # m along the heading from the stroke centre
FINE_PX_PER_M: float = 20000.0
LINE_RASTER: float = 0.12  # m, square raster around a straight stroke
CIRCLE_RASTER: float = 0.14  # m, square raster around the circle
CIRCLE_RADIUS: float = 0.04  # m
CIRCLE_DEPTH: float = 0.008  # m
CIRCLE_BINS: int = 16
RAY_STEP: float = 0.00002  # m
MARKERS: tuple[tuple[float, float, float], ...] = (  # (x, y) m from the paper centre, depth m
    (-0.100, -0.070, 0.012), (-0.095, 0.065, 0.006), (0.000, 0.000, 0.010), (0.085, -0.060, 0.008),
    (0.110, 0.075, 0.014), (0.030, 0.040, 0.004))
RAISED_RIGHT_ARM: tuple[float, ...] = (0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0, 0.0)  # rad, arm upright
INK_DIFF_THRESHOLD: int = 60  # summed |RGB difference| of an ink pixel
TOP_VIEW_SIZE: tuple[int, int] = (600, 800)
TOP_VIEW_DISTANCE: float = 0.4  # m above the paper
PAPER_GEOM_GROUPS: tuple[int, ...] = (1, 1, 0, 0, 0, 0)  # floor, table, paper; arms and tools hidden
TUFT_DEPTHS: tuple[float, ...] = (0.0, 0.004, 0.008, 0.014, 0.02)  # m
APPROACH_HEIGHT: float = 0.008  # m above the paper
TRAVEL_STEP: float = 0.004  # m per control step in the air
PLUNGE_STEP: float = 0.0005  # m per control step from the approach height down to the stroke
DRAW_STEP: float = 0.002  # m per control step
STEADY_DEPTH_CHANGE: float = 0.0005  # m, target-depth change per step of a steady pressed row
LINE_RADII: tuple[float, float] = (0.015, 0.075)  # m from the paper centre
LINE_DEPTH_RAMP: tuple[float, float] = (0.001, 0.014)  # m
EPISODE_CIRCLE_RADIUS: float = 0.04  # m
FRAME_POINTS: int = 5
REPEATS: int = 3  # runs of each synthetic sequence per tool process
ROUNDS: int = 2  # alternating pen and brush processes, so both tools see the same machine load
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md)
SINGLE_THREAD_ENV: tuple[str, ...] = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")  # as generate_ur3


def view_to_world(angle_deg: float) -> np.ndarray:
    """Unit world xy of a top-down view angle (0 = view right = world +y, 90 = view up = world -x)."""
    a = np.radians(angle_deg)
    return np.array([-np.sin(a), np.cos(a)])


def world_to_view_deg(v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(-v[0], v[1])) % 360.0)


def texel_mismatches(model: mujoco.MjModel, texture_id: int, mask: np.ndarray, ink_rgb: tuple[float, float, float],
                     paper_rgb: np.ndarray) -> int:
    """Texels of `model.tex_data` that differ from the texture computed whole from the paper mask: texel (r, c) shows
    the mask pixel under its centre, raster row floor((c + 0.5) * rows / width), column
    floor((1 - (r + 0.5) / height) * cols)."""
    height, width = int(model.tex_height[texture_id]), int(model.tex_width[texture_id])
    start = int(model.tex_adr[texture_id])
    texels = model.tex_data[start:start + height * width * 3].reshape(height, width, 3)
    rows, cols = mask.shape
    i = np.floor((np.arange(width) + 0.5) * rows / width).astype(np.int64)
    j = np.floor((1.0 - (np.arange(height) + 0.5) / height) * cols).astype(np.int64)
    inked = mask[i[None, :], j[:, None]] == INK
    expected = np.where(inked[:, :, None], np.round(255.0 * np.asarray(ink_rgb)).astype(np.uint8), paper_rgb)
    return int(np.count_nonzero(np.any(texels != expected, axis=2)))


def polygon_centroid(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2.0
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6.0 * area)


class Workcell:
    """Configs, painter frame and scene factory."""

    def __init__(self) -> None:
        self.layout = WorkcellLayout.load(LAYOUT)
        self.pen = PenConfig.load(PEN)
        self.brush = BrushConfig.load(BRUSH)
        self.canvas = CanvasConfig.load(CANVAS)
        self.frame = PainterFrame(origin_world=np.asarray(self.layout.right.pos, dtype=float))
        self.factory = SceneFactory(self.layout, self.pen, BASE_SCENE)
        self.paper_top = float(self.frame.origin_world[2]) + self.canvas.canvas_map.paper_top_z
        self.paper_centre = self.frame.origin_world[:2] + np.asarray(self.canvas.paper.centre_xy)


# ----------------------------------------------------------------------------------------------------------- footprint

@dataclass(frozen=True)
class LineWidth:
    brush: str  # "centred" | "tip_set"
    heading_deg: float  # view angle
    depth_mm: float
    bristle_view_deg: float  # bristle direction in the window, view angle
    predicted_mm: float  # swept_width
    measured_fine_mm: float  # at FINE_PX_PER_M
    measured_scene_mm: float  # at paper_px_per_m


@dataclass(frozen=True)
class CircleWidth:
    brush: str
    polar_deg: float  # view angle of the ray from the circle centre
    heading_deg: float  # view angle of the motion
    bristle_view_deg: float
    predicted_mm: float
    measured_mm: float  # at FINE_PX_PER_M


class FootprintCheck:
    def __init__(self, config: BrushConfig) -> None:
        self._brushes = {"centred": replace(config, tip_set_bias=0.0), "tip_set": config}
        self._scene_px = config.paper_px_per_m

    def lines(self) -> list[LineWidth]:
        rows = []
        for name, config in self._brushes.items():
            for heading in VIEW_HEADINGS_DEG:
                for depth in LINE_DEPTHS:
                    fine, footprints = FootprintCheck._line(config, heading, depth, FINE_PX_PER_M)
                    scene, _ = FootprintCheck._line(config, heading, depth, self._scene_px)
                    h = view_to_world(heading)
                    in_window = [f for f in footprints if WINDOW[0] <= float(f.centre_xy @ h) <= WINDOW[1]]
                    u = in_window[-1].bristle_dir
                    model = BrushFootprintModel(config)
                    rows.append(LineWidth(brush=name, heading_deg=heading, depth_mm=1e3 * depth,
                                          bristle_view_deg=world_to_view_deg(u),
                                          predicted_mm=1e3 * model.swept_width(depth, h, u),
                                          measured_fine_mm=1e3 * fine, measured_scene_mm=1e3 * scene))
        return rows

    @staticmethod
    def _line(config: BrushConfig, heading_deg: float, depth: float,
              px_per_m: float) -> tuple[float, list[BrushFootprint]]:
        """Measured width (m) of a straight stroke through the origin and its footprints."""
        h = view_to_world(heading_deg)
        raster = PaperRaster(np.zeros(2), np.array([LINE_RASTER, LINE_RASTER]), px_per_m)
        model = BrushFootprintModel(config)
        steps = int(round(LINE_LENGTH / SUBSTEP_TRAVEL))
        footprints = []
        for k in range(steps + 1):
            footprint = model.advance((-LINE_LENGTH / 2 + k * SUBSTEP_TRAVEL) * h, depth)
            raster.stamp(footprint.polygon_xy)
            footprints.append(footprint)
        mask = raster.mask()
        x, y = FootprintCheck._pixel_centres(raster, mask.shape)
        along = x[:, None] * h[0] + y[None, :] * h[1]
        window = (along >= WINDOW[0]) & (along < WINDOW[1])
        inked = int(np.count_nonzero(mask[window] == INK))
        pixel_area = (LINE_RASTER / mask.shape[0]) * (LINE_RASTER / mask.shape[1])
        return inked * pixel_area / (WINDOW[1] - WINDOW[0]), footprints

    @staticmethod
    def _pixel_centres(raster: PaperRaster, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """World x of the pixel rows' centres (H,) and world y of the columns' centres (W,), from the raster's affine
        `world_to_px`."""
        origin = raster.world_to_px(np.zeros(2))
        scale = raster.world_to_px(np.ones(2)) - origin
        return ((np.arange(shape[0]) + 0.5 - origin[0]) / scale[0],
                (np.arange(shape[1]) + 0.5 - origin[1]) / scale[1])

    def circle(self) -> list[CircleWidth]:
        rows = []
        for name, config in self._brushes.items():
            runs = {start: FootprintCheck._circle(config, start) for start in (0.0, 180.0)}
            for b in range(CIRCLE_BINS):
                polar = 360.0 * b / CIRCLE_BINS
                start = 180.0 if min(abs(polar - 0.0), 360.0 - polar) < 90.0 else 0.0
                raster, footprints = runs[start]
                ray = view_to_world(polar)
                nearest = min(footprints, key=lambda f: float(np.linalg.norm(f.centre_xy - CIRCLE_RADIUS * ray)))
                heading = view_to_world(polar - 90.0)  # clockwise in the view
                model = BrushFootprintModel(config)
                rows.append(CircleWidth(brush=name, polar_deg=polar, heading_deg=world_to_view_deg(heading),
                                        bristle_view_deg=world_to_view_deg(nearest.bristle_dir),
                                        predicted_mm=1e3 * model.swept_width(CIRCLE_DEPTH, heading,
                                                                             nearest.bristle_dir),
                                        measured_mm=1e3 * FootprintCheck._ray_extent(raster, ray)))
        return rows

    @staticmethod
    def _circle(config: BrushConfig, start_deg: float) -> tuple[PaperRaster, list[BrushFootprint]]:
        raster = PaperRaster(np.zeros(2), np.array([CIRCLE_RASTER, CIRCLE_RASTER]), FINE_PX_PER_M)
        model = BrushFootprintModel(config)
        steps = int(round(2 * np.pi * CIRCLE_RADIUS / SUBSTEP_TRAVEL))
        footprints = []
        for k in range(steps + 1):
            angle = start_deg - 360.0 * k / steps  # clockwise in the view
            footprint = model.advance(CIRCLE_RADIUS * view_to_world(angle), CIRCLE_DEPTH)
            raster.stamp(footprint.polygon_xy)
            footprints.append(footprint)
        return raster, footprints

    @staticmethod
    def _ray_extent(raster: PaperRaster, ray: np.ndarray) -> float:
        radii = np.arange(CIRCLE_RADIUS - 0.02, CIRCLE_RADIUS + 0.02, RAY_STEP)
        px = np.floor(raster.world_to_px(radii[:, None] * ray[None, :])).astype(np.int64)
        inked = radii[raster.mask()[px[:, 0], px[:, 1]] == INK]
        return float(inked.max() - inked.min() + RAY_STEP) if len(inked) else 0.0


# ------------------------------------------------------------------------------------------------------------ cameras

@dataclass(frozen=True)
class PinholeCamera:
    pos: np.ndarray  # (3,) world
    right: np.ndarray  # (3,) unit, image right
    up: np.ndarray  # (3,) unit, image up
    forward: np.ndarray  # (3,) unit, viewing direction
    tan_half_fovy: float
    height: int
    width: int

    def project(self, p: np.ndarray) -> np.ndarray:
        """(N, 3) world -> (N, 2) continuous (row, column); pixel (i, j) has its centre at (i + 0.5, j + 0.5)."""
        q = np.asarray(p, dtype=float) - self.pos
        depth = q @ self.forward
        f = (self.height / 2.0) / self.tan_half_fovy
        return np.stack([self.height / 2.0 - f * (q @ self.up) / depth,
                         self.width / 2.0 + f * (q @ self.right) / depth], axis=1)

    @staticmethod
    def fixed(model: mujoco.MjModel, data: mujoco.MjData, camera: str, height: int, width: int) -> "PinholeCamera":
        c = model.camera(camera).id
        rotation = data.cam_xmat[c].reshape(3, 3)
        return PinholeCamera(pos=data.cam_xpos[c].copy(), right=rotation[:, 0].copy(), up=rotation[:, 1].copy(),
                             forward=-rotation[:, 2], tan_half_fovy=float(np.tan(np.radians(model.cam_fovy[c]) / 2)),
                             height=height, width=width)

    @staticmethod
    def of_scene(scene: mujoco.MjvScene, height: int, width: int) -> "PinholeCamera":
        """The camera `mjr_render` uses without stereo: the average of the scene's two eye cameras."""
        gl = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
        forward, up = np.array(gl.forward, dtype=float), np.array(gl.up, dtype=float)
        return PinholeCamera(pos=np.array(gl.pos, dtype=float), right=np.cross(forward, up), up=up, forward=forward,
                             tan_half_fovy=float(gl.frustum_top / gl.frustum_near), height=height, width=width)


class GpuMemory:
    @staticmethod
    def sample(pid: int) -> tuple[int, int, int]:
        """(MiB of process `pid` in the `nvidia-smi` process table, device used MiB, device total MiB)."""
        query = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True).stdout.split(",")
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout.splitlines()
        mib = 0
        in_table = False
        for line in table:
            in_table = in_table or "Processes:" in line
            parts = line.split()
            if in_table and len(parts) > 6 and parts[-1] == "|" and parts[-2].endswith("MiB") and parts[4].isdigit():
                if int(parts[4]) == pid:
                    mib += int(parts[-2][:-3])
        return mib, int(query[0]), int(query[1])

    @staticmethod
    def require_free() -> None:
        _, used, total = GpuMemory.sample(os.getpid())
        if total - used < MIN_FREE_MIB + 1024:
            raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} MiB must stay free plus this check's 1 GB")


# ------------------------------------------------------------------------------------------------------------ texture

@dataclass(frozen=True)
class MarkerResult:
    camera: str
    marker: int
    projected_rc: tuple[float, float]  # continuous (row, column)
    detected_rc: tuple[float, float]
    error_px: float
    ink_pixels: int
    mm_per_px: float  # paper distance of one pixel at the marker, along the image rows


@dataclass(frozen=True)
class TuftResult:
    depth_mm: float  # press depth of the tip site
    visible_length_mm: float  # tuft from its lower end to the ferrule, along the brush axis
    radius_mm: float
    lower_end_above_paper_mm: float  # world z of the tuft's lower end - paper top


@dataclass(frozen=True)
class TextureReport:
    raster_shape: tuple[int, int]
    texture_size: tuple[int, int]  # width, height texels
    markers: list[MarkerResult]
    unmatched_regions: dict[str, int]  # ink regions not matched to a marker, per camera
    error_px: dict[str, dict[str, float]]  # camera -> mean, max
    texel_mismatches: int  # texels written incrementally that differ from the texture computed from the final mask
    tuft: list[TuftResult]
    gpu_mib: int


class TextureCheck:
    def __init__(self, cell: Workcell, out: Path) -> None:
        self._cell = cell
        self._out = out

    def run(self) -> TextureReport:
        cell = self._cell
        scene = cell.factory.brush_scene(cell.canvas, cell.brush)
        model = scene.arm_scene.model
        data = mujoco.MjData(model)
        right = scene.arm_scene.right
        data.qpos[scene.arm_scene.left.qpos_adr] = cell.layout.home_left
        data.qpos[right.qpos_adr] = RAISED_RIGHT_ARM
        mujoco.mj_forward(model, data)
        t = scene.paper_texture_id
        paper_rgb = model.tex_data[int(model.tex_adr[t]):int(model.tex_adr[t]) + 3].copy()
        ink = BrushInk(model, scene.paper_texture_id, scene.tuft_geom_id, cell.canvas, cell.frame, cell.brush)
        sizes = {"cam_high_640": (360, 640), "cam_high_320": (180, 320)}
        renderers = {name: CameraRenderer(model, {CAM_HIGH: size}) for name, size in sizes.items()}
        self._upload(renderers, ink.reset())
        before = {name: r.render(data, CAM_HIGH) for name, r in renderers.items()}
        before["top_down"], top_camera = self._top_down(model, data)
        model_footprints = BrushFootprintModel(cell.brush)
        centroids = []
        for dx, dy, depth in MARKERS:
            xy = cell.paper_centre + np.array([dx, dy])
            self._upload(renderers, ink.update(np.array([*xy, cell.paper_top - depth])))
            self._upload(renderers, ink.update(np.array([*xy, cell.paper_top + 0.02])))
            footprint = model_footprints.advance(xy, depth)
            model_footprints.advance(xy, -0.02)
            centroids.append(np.array([*polygon_centroid(footprint.polygon_xy), cell.paper_top]))
        after = {name: r.render(data, CAM_HIGH) for name, r in renderers.items()}
        gpu_mib, _, _ = GpuMemory.sample(os.getpid())  # the two cam_high renderers
        after["top_down"], _ = self._top_down(model, data)
        cameras = {name: PinholeCamera.fixed(model, data, CAM_HIGH, *sizes[name]) for name in sizes}
        cameras["top_down"] = top_camera
        markers: list[MarkerResult] = []
        unmatched: dict[str, int] = {}
        for name, camera in cameras.items():
            found, extra = TextureCheck._match(name, camera, before[name], after[name], np.array(centroids))
            markers.extend(found)
            unmatched[name] = extra
            TextureCheck._save(after[name], camera.project(np.array(centroids)), self._out / f"texture_{name}.png")
        errors = {name: dict(mean=float(np.mean([m.error_px for m in markers if m.camera == name])),
                             max=float(np.max([m.error_px for m in markers if m.camera == name])))
                  for name in cameras}
        mask = ink.record().paper_mask
        mismatches = texel_mismatches(model, t, mask, cell.brush.ink_rgb, paper_rgb)
        tuft = TextureCheck._tuft(cell, scene, ink)
        for r in renderers.values():
            r.close()
        return TextureReport(raster_shape=mask.shape, texture_size=(int(model.tex_width[t]), int(model.tex_height[t])),
                             markers=markers, unmatched_regions=unmatched, error_px=errors,
                             texel_mismatches=mismatches, tuft=tuft, gpu_mib=gpu_mib)

    @staticmethod
    def _upload(renderers: dict[str, CameraRenderer], change: InkChange) -> None:
        if change.texture_id is not None:
            for r in renderers.values():
                r.upload_texture(change.texture_id)

    def _top_down(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, PinholeCamera]:
        """Top-down free camera over the paper centre, image right = world +y, image up = world -x; arms hidden.
        A new `mujoco.Renderer` copies the current textures."""
        height, width = TOP_VIEW_SIZE
        renderer = mujoco.Renderer(model, height, width)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [*self._cell.paper_centre, self._cell.paper_top]
        camera.distance = TOP_VIEW_DISTANCE
        camera.azimuth = 180.0
        camera.elevation = -90.0
        option = mujoco.MjvOption()
        option.geomgroup[:] = PAPER_GEOM_GROUPS
        renderer.update_scene(data, camera=camera, scene_option=option)
        pinhole = PinholeCamera.of_scene(renderer.scene, height, width)
        image = renderer.render()
        renderer.close()
        return image, pinhole

    @staticmethod
    def _match(name: str, camera: PinholeCamera, before: np.ndarray, after: np.ndarray,
               centroids: np.ndarray) -> tuple[list[MarkerResult], int]:
        diff = np.abs(after.astype(np.int32) - before.astype(np.int32)).sum(axis=2) > INK_DIFF_THRESHOLD
        labels, count = ndimage.label(diff)
        regions = [np.argwhere(labels == k + 1) for k in range(count)]
        region_centres = np.array([r.mean(axis=0) + 0.5 for r in regions]) if regions else np.zeros((0, 2))
        projected = camera.project(centroids)
        step = camera.project(centroids + np.array([0.001, 0.0, 0.0])) - projected
        results = []
        used = set()
        for k, p in enumerate(projected):
            if len(region_centres) == 0:
                continue
            nearest = int(np.argmin(np.linalg.norm(region_centres - p, axis=1)))
            used.add(nearest)
            results.append(MarkerResult(camera=name, marker=k, projected_rc=(float(p[0]), float(p[1])),
                                        detected_rc=(float(region_centres[nearest, 0]),
                                                     float(region_centres[nearest, 1])),
                                        error_px=float(np.linalg.norm(region_centres[nearest] - p)),
                                        ink_pixels=len(regions[nearest]),
                                        mm_per_px=float(1.0 / np.linalg.norm(step[k]))))
        return results, count - len(used)

    @staticmethod
    def _save(image: np.ndarray, projected: np.ndarray, path: Path) -> None:
        picture = Image.fromarray(image)
        draw = ImageDraw.Draw(picture)
        for r, c in projected:
            x, y = c - 0.5, r - 0.5
            draw.line([(x - 6, y), (x + 6, y)], fill=(220, 30, 30))
            draw.line([(x, y - 6), (x, y + 6)], fill=(220, 30, 30))
        picture.save(path)

    @staticmethod
    def _tuft(cell: Workcell, scene: DrawingScene, ink: BrushInk) -> list[TuftResult]:
        """Tip site placed at each press depth by IK, then `BrushInk.update` and the tuft geom in world."""
        model = scene.arm_scene.model
        data = mujoco.MjData(model)
        ik = PenIK(scene.arm_scene, *IK_SETTINGS)
        quat = PenIK.pen_down_quat(cell.canvas.pen_yaw)
        right = scene.arm_scene.right
        g = scene.tuft_geom_id
        results = []
        ink.reset()
        for depth in TUFT_DEPTHS:
            target = np.array([*cell.paper_centre, cell.paper_top - depth])
            data.qpos[right.qpos_adr] = ik.solve_from_seeds(target, quat).q
            mujoco.mj_forward(model, data)
            tip = data.site_xpos[right.pen_tip_site_id].copy()
            if ink.update(tip).kinematics:
                mujoco.mj_kinematics(model, data)
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2]  # from the ferrule towards the tip
            half = float(model.geom_size[g, 2])
            lower = data.geom_xpos[g] + half * axis
            results.append(TuftResult(depth_mm=1e3 * (cell.paper_top - tip[2]), visible_length_mm=2e3 * half,
                                      radius_mm=1e3 * float(model.geom_size[g, 0]),
                                      lower_end_above_paper_mm=1e3 * (float(lower[2]) - cell.paper_top)))
            ink.update(tip + np.array([0.0, 0.0, 0.05]))
        return results


# ----------------------------------------------------------------------------------------------------------- episodes

class TimedCameraRenderer(CameraRenderer):
    """`CameraRenderer` that accumulates the time spent in `render` and `upload_texture`."""

    def __init__(self, model: mujoco.MjModel, sizes: dict[str, tuple[int, int]]) -> None:
        super().__init__(model, sizes)
        self.render_s = 0.0
        self.upload_s = 0.0
        self.uploads = 0

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        t0 = time.perf_counter()
        image = super().render(data, camera)
        self.render_s += time.perf_counter() - t0
        return image

    def upload_texture(self, texture_id: int) -> None:
        t0 = time.perf_counter()
        super().upload_texture(texture_id)
        self.upload_s += time.perf_counter() - t0
        self.uploads += 1


class TimedInk:
    """`InkModel` that delegates to another and accumulates the time spent in `update`."""

    def __init__(self, inner: InkModel) -> None:
        self._inner = inner
        self.update_s = 0.0

    def reset(self) -> InkChange:
        return self._inner.reset()

    def update(self, tip_world: np.ndarray) -> InkChange:
        t0 = time.perf_counter()
        change = self._inner.update(tip_world)
        self.update_s += time.perf_counter() - t0
        return change

    def count(self) -> int:
        return self._inner.count()

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        return self._inner.coverage(pressed_targets_xy)

    def record(self) -> InkRecord:
        return self._inner.record()


class SequenceBuilder:
    """Tool-tip target rows in the UR3 painter frame, each segment split into steps of at most a given length."""

    def __init__(self, start: np.ndarray) -> None:
        self._rows: list[np.ndarray] = [np.asarray(start, dtype=float)]

    def go(self, point: np.ndarray, step: float) -> None:
        start = self._rows[-1]
        n = max(1, int(np.ceil(np.linalg.norm(point - start) / step - 1e-9)))
        for k in range(1, n + 1):
            self._rows.append(start + (point - start) * k / n)

    def rows(self) -> np.ndarray:
        return np.array(self._rows)


class SyntheticSequences:
    """`lines` and `circle` in the UR3 painter frame, as BURGER painter-frame `TargetSequence`s."""

    def __init__(self, canvas: CanvasConfig) -> None:
        self._canvas = canvas
        self._centre = np.asarray(canvas.paper.centre_xy, dtype=float)
        self._top = canvas.canvas_map.paper_top_z
        self._lift = self._top + canvas.canvas_map.scale * (LIFT_Z - BURGER_CANVAS_TOP_Z)

    def lines(self) -> TargetSequence:
        builder = SequenceBuilder(np.array([*self._centre, self._lift]))
        for heading in VIEW_HEADINGS_DEG:
            h = view_to_world(heading)
            count = int(round((LINE_RADII[1] - LINE_RADII[0]) / DRAW_STEP))
            points = [self._centre + (LINE_RADII[0] + (LINE_RADII[1] - LINE_RADII[0]) * k / count) * h
                      for k in range(count + 1)]
            depths = np.linspace(LINE_DEPTH_RAMP[0], LINE_DEPTH_RAMP[1], count + 1)
            self._stroke(builder, points, depths)
        return self._sequence(builder.rows(), "lines", "draw eight brush lines")

    def circle(self) -> TargetSequence:
        builder = SequenceBuilder(np.array([*self._centre, self._lift]))
        count = int(np.ceil(2 * np.pi * EPISODE_CIRCLE_RADIUS / DRAW_STEP))
        points = [self._centre + EPISODE_CIRCLE_RADIUS * view_to_world(-360.0 * k / count) for k in range(count + 1)]
        self._stroke(builder, points, np.full(count + 1, CIRCLE_DEPTH))
        return self._sequence(builder.rows(), "circle", "draw a brush circle")

    def _stroke(self, builder: SequenceBuilder, points: list[np.ndarray], depths: np.ndarray) -> None:
        builder.go(np.array([*points[0], self._lift]), TRAVEL_STEP)
        builder.go(np.array([*points[0], self._top + APPROACH_HEIGHT]), TRAVEL_STEP)
        builder.go(np.array([*points[0], self._top - depths[0]]), PLUNGE_STEP)
        for p, d in zip(points[1:], depths[1:]):
            builder.go(np.array([*p, self._top - d]), DRAW_STEP)
        builder.go(np.array([*points[-1], self._top + APPROACH_HEIGHT]), DRAW_STEP)
        builder.go(np.array([*points[-1], self._lift]), TRAVEL_STEP)

    def _sequence(self, painter: np.ndarray, name: str, language: str) -> TargetSequence:
        return TargetSequence(targets=self._canvas.canvas_map.to_burger(painter), language=language,
                              source=TargetSource(kind="svg", path=f"synthetic:{name}", episode_index=-1,
                                                  trimmed_rows=0))


@dataclass(frozen=True)
class EpisodeResult:
    tool: str
    sequence: str
    repeat: int
    steps: int
    run_s: float
    steps_per_s: float
    ink_update_ms_per_step: float
    upload_ms_per_step: float
    uploads_per_step: float
    upload_ms_per_upload: float
    render_ms_per_step: float  # both cameras
    ink_count: int
    ink_coverage: float
    tip_error_mean_mm: float
    tip_error_p95_mm: float
    ik_nonconverged: int
    contact_steps: int
    joint_speed_violations: int
    tip_speed_violations: int
    elbow_below_min: int
    elbow_in_band: int
    wrist_axis_below_min: int
    wrist_axis_in_band: int
    max_joint_speed: float
    min_elbow_deg: float
    pressed_target_steps: int  # brush: target depth > 0
    depth_error_mean_mm: float  # brush: |press depth after step t - target depth t| over pressed targets
    depth_error_p95_mm: float
    depth_error_steady_p95_mm: float  # brush: pressed targets whose depth changes by at most STEADY_DEPTH_CHANGE
    depth_error_transition_p95_mm: float  # brush: the other pressed targets (plunge, rise)
    max_press_depth_mm: float
    inked_pixels: int  # brush: paper mask


@dataclass(frozen=True)
class ToolReport:
    tool: str
    setup_s: float
    gpu_mib: int
    device_used_mib: int
    device_total_mib: int
    episodes: list[EpisodeResult]


class EpisodeCheck:
    @staticmethod
    def run_tool(tool: str, out: str) -> ToolReport:
        """Both synthetic sequences with one tool, in this process."""
        out_dir = Path(out)
        cell = Workcell()
        sequences = SyntheticSequences(cell.canvas)
        jobs = {"lines": sequences.lines(), "circle": sequences.circle()}
        capacity = max(len(s.targets) for s in jobs.values())
        t0 = time.perf_counter()
        scene = cell.factory.drawing_scene(cell.canvas, capacity) if tool == "pen" else \
            cell.factory.brush_scene(cell.canvas, cell.brush)
        model = scene.arm_scene.model
        renderer = TimedCameraRenderer(model, {CAM_HIGH: CAM_HIGH_SIZE, WRIST_CAMERA: WRIST_SIZE})
        inner: InkModel = InkPool(model, scene.ink_geom_ids, cell.canvas, cell.frame) if tool == "pen" else \
            BrushInk(model, scene.paper_texture_id, scene.tuft_geom_id, cell.canvas, cell.frame, cell.brush)
        ink = TimedInk(inner)
        env = UR3DrawingEnv(scene, renderer, ink, SUBSTEPS, cell.layout.home_left)
        ik = PenIK(scene.arm_scene, *IK_SETTINGS)
        runner = EpisodeRunner(env, ik, LimitMonitor(scene.arm_scene, RigLimits()), cell.canvas, cell.frame, ink)
        setup_s = time.perf_counter() - t0
        results = []
        gpu_mib = used = total = 0
        for name, sequence in jobs.items():
            for repeat in range(REPEATS):
                renderer.render_s = renderer.upload_s = ink.update_s = 0.0
                renderer.uploads = 0
                t0 = time.perf_counter()
                episode, metrics = runner.run(sequence, 0)
                run_s = time.perf_counter() - t0
                sample = GpuMemory.sample(os.getpid())  # the episode's two renderers only
                gpu_mib, used, total = max(gpu_mib, sample[0]), max(used, sample[1]), sample[2]
                results.append(EpisodeCheck._result(tool, name, repeat, episode.arrays, metrics, run_s, renderer, ink,
                                                    cell))
            EpisodeCheck._frames(f"{tool}_{name}", episode.obs, out_dir / "frames")
            if tool == "brush":
                Image.fromarray(episode.arrays["paper_mask"]).save(out_dir / "frames" / f"brush_{name}_paper_mask.png")
                EpisodeCheck._paper_view(cell, model, out_dir / "frames" / f"brush_{name}_paper_top_down.png")
        renderer.close()
        return ToolReport(tool=tool, setup_s=setup_s, gpu_mib=gpu_mib, device_used_mib=used, device_total_mib=total,
                          episodes=results)

    @staticmethod
    def _result(tool: str, name: str, repeat: int, arrays: dict[str, np.ndarray], metrics: EpisodeMetrics,
                run_s: float, renderer: TimedCameraRenderer, ink: TimedInk, cell: Workcell) -> EpisodeResult:
        steps = len(arrays["targets_world"])
        target_depth = cell.paper_top - arrays["targets_world"][:, 2]
        pressed = target_depth > 0.0
        if tool == "brush":
            error = np.abs(arrays["press_depth"] - target_depth)
            steady = pressed & (np.abs(np.diff(target_depth, prepend=target_depth[0])) <= STEADY_DEPTH_CHANGE)
            transition = pressed & ~steady
            depth = (float(1e3 * error[pressed].mean()), float(1e3 * np.percentile(error[pressed], 95)),
                     float(1e3 * arrays["press_depth"].max()), int(np.count_nonzero(arrays["paper_mask"] == INK)),
                     float(1e3 * np.percentile(error[steady], 95)), float(1e3 * np.percentile(error[transition], 95)))
        else:
            depth = (0.0, 0.0, 0.0, 0, 0.0, 0.0)
        lim = metrics.limits
        return EpisodeResult(
            tool=tool, sequence=name, repeat=repeat, steps=steps, run_s=run_s, steps_per_s=steps / run_s,
            ink_update_ms_per_step=1e3 * ink.update_s / steps, upload_ms_per_step=1e3 * renderer.upload_s / steps,
            uploads_per_step=renderer.uploads / steps,
            upload_ms_per_upload=1e3 * renderer.upload_s / renderer.uploads if renderer.uploads else 0.0,
            render_ms_per_step=1e3 * renderer.render_s / steps, ink_count=metrics.ink_count,
            ink_coverage=metrics.ink_coverage, tip_error_mean_mm=1e3 * metrics.tip_error_mean,
            tip_error_p95_mm=1e3 * metrics.tip_error_p95, ik_nonconverged=metrics.ik_nonconverged,
            contact_steps=metrics.contact_steps, joint_speed_violations=lim.joint_speed_violations,
            tip_speed_violations=lim.tip_speed_violations, elbow_below_min=lim.elbow_below_min,
            elbow_in_band=lim.elbow_in_band, wrist_axis_below_min=lim.wrist_axis_below_min,
            wrist_axis_in_band=lim.wrist_axis_in_band, max_joint_speed=lim.max_joint_speed,
            min_elbow_deg=lim.min_elbow_deg, pressed_target_steps=int(pressed.sum()), depth_error_mean_mm=depth[0],
            depth_error_p95_mm=depth[1], depth_error_steady_p95_mm=depth[4], depth_error_transition_p95_mm=depth[5],
            max_press_depth_mm=depth[2], inked_pixels=depth[3])

    @staticmethod
    def _frames(label: str, obs: dict[str, np.ndarray], out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        steps = len(obs["agentview_rgb"])
        rows = [round(k * (steps - 1) / (FRAME_POINTS - 1)) for k in range(FRAME_POINTS)]
        for key, camera in (("agentview_rgb", "cam_high"), ("eye_in_hand_rgb", "wrist")):
            Image.fromarray(np.concatenate([obs[key][r] for r in rows], axis=1)).save(
                out_dir / f"{label}_{camera}.png")

    @staticmethod
    def _paper_view(cell: Workcell, model: mujoco.MjModel, path: Path) -> None:
        """The final paper from above, arms and tools hidden; a new renderer copies the current texture."""
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        height, width = TOP_VIEW_SIZE
        renderer = mujoco.Renderer(model, height, width)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [*cell.paper_centre, cell.paper_top]
        camera.distance = TOP_VIEW_DISTANCE
        camera.azimuth = 180.0
        camera.elevation = -90.0
        option = mujoco.MjvOption()
        option.geomgroup[:] = PAPER_GEOM_GROUPS
        renderer.update_scene(data, camera=camera, scene_option=option)
        Image.fromarray(renderer.render()).save(path)
        renderer.close()


# ----------------------------------------------------------------------------------------------------- pen regression

@dataclass(frozen=True)
class RegressionReport:
    before: str
    after: str
    datasets_compared: int
    attributes_compared: int
    differences: list[str]


class PenRegression:
    @staticmethod
    def compare(before: Path, after: Path) -> RegressionReport:
        differences: list[str] = []
        counts = [0, 0]
        with h5py.File(before, "r") as a, h5py.File(after, "r") as b:
            PenRegression._attributes(a, b, "/", differences, counts)

            def visit(name: str, obj: h5py.HLObject) -> None:
                other = b.get(name)
                if other is None:
                    differences.append(f"{name}: missing after")
                    return
                PenRegression._attributes(obj, other, name, differences, counts)
                if isinstance(obj, h5py.Dataset):
                    counts[0] += 1
                    x, y = obj[()], other[()]
                    if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                        differences.append(f"{name}: {x.dtype}{x.shape} vs {y.dtype}{y.shape} or bytes differ")

            a.visititems(visit)
            b.visititems(lambda name, obj: differences.append(f"{name}: missing before") if a.get(name) is None
                         else None)
        return RegressionReport(before=str(before), after=str(after), datasets_compared=counts[0],
                                attributes_compared=counts[1], differences=differences)

    @staticmethod
    def _attributes(x: h5py.HLObject, y: h5py.HLObject, where: str, differences: list[str], counts: list[int]) -> None:
        keys_x, keys_y = set(x.attrs), set(y.attrs)
        for key in sorted(keys_x ^ keys_y):
            differences.append(f"{where}@{key}: present on one side only")
        for key in sorted(keys_x & keys_y):
            counts[1] += 1
            if not np.array_equal(np.asarray(x.attrs[key]), np.asarray(y.attrs[key])):
                differences.append(f"{where}@{key}: differs")


# ---------------------------------------------------------------------------------------------------------------- main

class Report:
    @staticmethod
    def write_csv(rows: list[LineWidth] | list[CircleWidth], path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([field.name for field in fields(rows[0])])
            for row in rows:
                writer.writerow(list(asdict(row).values()))

    @staticmethod
    def footprint(out: Path) -> None:
        check = FootprintCheck(BrushConfig.load(BRUSH))
        t0 = time.perf_counter()
        lines = check.lines()
        circle = check.circle()
        Report.write_csv(lines, out / "footprint_lines.csv")
        Report.write_csv(circle, out / "footprint_circle.csv")
        fine = np.array([r.measured_fine_mm - r.predicted_mm for r in lines])
        scene = np.array([r.measured_scene_mm - r.predicted_mm for r in lines])
        ring = np.array([r.measured_mm - r.predicted_mm for r in circle])
        summary = dict(seconds=time.perf_counter() - t0,
                       line_error_fine_mm=dict(mean=float(fine.mean()), min=float(fine.min()), max=float(fine.max())),
                       line_error_scene_mm=dict(mean=float(scene.mean()), min=float(scene.min()),
                                                max=float(scene.max())),
                       circle_error_mm=dict(mean=float(ring.mean()), min=float(ring.min()), max=float(ring.max())))
        (out / "footprint.json").write_text(json.dumps(summary, indent=2) + "\n")
        for brush in ("centred", "tip_set"):
            print(f"\nstraight strokes, {brush}: measured width (mm, {FINE_PX_PER_M / 1000:.0f} px/mm) / swept_width")
            print("heading | " + " | ".join(f"{1e3 * d:.0f} mm" for d in LINE_DEPTHS) + " | bristle (view deg)")
            for heading in VIEW_HEADINGS_DEG:
                cells = [r for r in lines if r.brush == brush and r.heading_deg == heading]
                print(f"{heading:5.0f} | " + " | ".join(f"{r.measured_fine_mm:5.2f}/{r.predicted_mm:5.2f}"
                                                        for r in cells) + f" | {cells[-1].bristle_view_deg:5.1f}")
        print(f"\ncircle R {1e3 * CIRCLE_RADIUS:.0f} mm, depth {1e3 * CIRCLE_DEPTH:.0f} mm, clockwise: "
              "heading (view deg) | centred measured/predicted | tip_set measured/predicted (mm)")
        for b in range(CIRCLE_BINS):
            c, t = circle[b], circle[CIRCLE_BINS + b]
            print(f"{c.heading_deg:6.1f} | {c.measured_mm:5.2f}/{c.predicted_mm:5.2f} | "
                  f"{t.measured_mm:5.2f}/{t.predicted_mm:5.2f}")
        print(json.dumps(summary, indent=2))

    @staticmethod
    def texture(out: Path) -> None:
        GpuMemory.require_free()
        report = TextureCheck(Workcell(), out).run()
        (out / "texture.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
        for m in report.markers:
            print(f"{m.camera:13s} marker {m.marker}: projected ({m.projected_rc[0]:7.2f}, {m.projected_rc[1]:7.2f}) "
                  f"detected ({m.detected_rc[0]:7.2f}, {m.detected_rc[1]:7.2f}) error {m.error_px:.2f} px, "
                  f"{m.ink_pixels} px, {m.mm_per_px:.2f} mm/px")
        print(json.dumps(dict(error_px=report.error_px, unmatched=report.unmatched_regions, gpu_mib=report.gpu_mib,
                              raster=report.raster_shape, texture=report.texture_size,
                              texel_mismatches=report.texel_mismatches), indent=2))
        for t in report.tuft:
            print(f"tuft at depth {t.depth_mm:6.2f} mm: visible {t.visible_length_mm:6.2f} mm, radius "
                  f"{t.radius_mm:5.2f} mm, lower end {t.lower_end_above_paper_mm:+.4f} mm above the paper")

    @staticmethod
    def episodes(out: Path) -> None:
        reports = []
        ctx = multiprocessing.get_context("spawn")
        for _ in range(ROUNDS):
            for tool in ("pen", "brush"):
                GpuMemory.require_free()
                with ctx.Pool(1) as pool:
                    reports.append(pool.apply(EpisodeCheck.run_tool, (tool, str(out))))
        (out / "episodes.json").write_text(json.dumps([asdict(r) for r in reports], indent=2) + "\n")
        for r in reports:
            print(f"\n{r.tool}: setup {r.setup_s:.2f} s, GPU {r.gpu_mib} MiB (device {r.device_used_mib} / "
                  f"{r.device_total_mib} MiB)")
            for e in r.episodes:
                print(json.dumps(asdict(e)))
        for tool in ("pen", "brush"):
            for name in ("lines", "circle"):
                runs = [e for r in reports if r.tool == tool for e in r.episodes if e.sequence == name]
                print(f"{tool} {name}: steps/s median {np.median([e.steps_per_s for e in runs]):.1f} "
                      f"(min {np.min([e.steps_per_s for e in runs]):.1f}, max {np.max([e.steps_per_s for e in runs]):.1f})"
                      f" over {len(runs)} runs; ms per step median: ink "
                      f"{np.median([e.ink_update_ms_per_step for e in runs]):.3f}, upload "
                      f"{np.median([e.upload_ms_per_step for e in runs]):.3f}, render "
                      f"{np.median([e.render_ms_per_step for e in runs]):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("section", choices=("footprint", "texture", "episodes", "pen-regression", "all"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--before", type=Path, help="pen-regression: canonical file before the change")
    parser.add_argument("--after", type=Path, help="pen-regression: canonical file after the change")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.section in ("texture", "episodes", "all") and os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("set MUJOCO_GL=egl")
    for key in SINGLE_THREAD_ENV:
        os.environ[key] = "1"
    if args.section in ("footprint", "all"):
        Report.footprint(out)
    if args.section in ("texture", "all"):
        Report.texture(out)
    if args.section in ("episodes", "all"):
        Report.episodes(out)
    if args.section == "pen-regression":
        if args.before is None or args.after is None:
            raise SystemExit("pen-regression needs --before and --after")
        report = PenRegression.compare(args.before, args.after)
        (out / "pen_regression.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
        print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
