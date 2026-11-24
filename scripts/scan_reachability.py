"""Reachability scan of the UR3 drawing arm, canvas fit at the pen yaw, and their observations.

1. Scan: `ReachabilityScan.run` over the painter-frame grid x 0.03 ... 0.55 m, y -0.55 ... 0.55 m (0.01 m steps), 24
   pen yaws (15 deg steps), heights paper top, paper top + 0.045 m (BURGER's lift height at s_max = 0.5) and paper
   top + 0.115 m (the painter-libero-single-v6 end-ramp top at s_max); one worker process per yaw. Output
   `reachability.npz` (grid, ok, margins).
2. Fit: `CanvasFit.yaw_fits` (every yaw's fit and the tie with the best fit) and `CanvasFit.fit` at `--yaw-deg`
   (default 90, the right hand's yaw at the teleoperation home) on `configs/burger_region.json`, then
   `CanvasConfig.save(configs/canvas.json)`. When the fitted scale is below `MIN_SCALE` the config is written to
   `canvas_candidate.json` under `--out` only, and the script exits with status 2.
3. Observations, written to `scan_reachability.json` and PNGs under `--out`:
   - per yaw: ok cells, cells converged at all three heights, cells within the boundary, cells failing on contacts
     only, the yaw's fit (scale, score, tie); maps of ok, elbow margin and wrist-axis margin (`map_ok.png`,
     `map_elbow_margin.png`, `map_wrist_margin.png`);
   - seeded IK at the fitted yaw over every grid point, single process: convergence on the branch, time per
     `solve_from_seeds`, the seed that converged;
   - the fit: yaw, scale, centre, paper, minimum margins over the region box, region corners in the `cam_high`
     image, paper clearance to the table edges and to the mounting plates;
   - the camera model of `CanvasFit.project` against a segmentation render (left pinch site at the teleoperation
     home);
   - the pen-tip distance and pen-axis angle from the wrist_3 axis, and per yaw with the pen tip at the region centre:
     wrist_3, pen pixels in `cam_high` and the visible samples on the lowest 15 mm of the pen axis;
   - `cam_high_region.png` and `wrist_cam_region.png`: the arm scene with the pen tip at the region centre at the
     paper top, the left arm at the teleoperation home, both grippers at the pen closure, the region and paper outlines
     drawn; `cam_high` at the layout resolution, `right/wrist_cam` at 320 x 240, with the pen tip, region and paper in
     the wrist-camera image;
   - target sequences through the fitted canvas map (the 132 SVG samples and the `painter-libero-single-v6` episodes
     of the 10 categories): `solve_from_seeds` on the first target, then `solve` warm-started from the previous
     step's solution; per sequence the convergence, time per solve, `LimitMonitor.measure` on the solutions (dt
     0.05 s), the wrist_3 range, the targets outside ok cells, and the steps above BURGER's lift height, which are the
     end ramp (`trajectories.csv`).

Usage: MUJOCO_GL=egl PYTHONPATH=<repository> .venv/bin/python scripts/scan_reachability.py [--workers 12]
       [--yaw-deg 90] [--reuse-scan]
"""

import argparse
import csv
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD
from PIL import Image, ImageDraw

from burger_repro.published_dataset import PublishedDatasetReader
from burger_repro.target_sequence import (
    PublishedActionLayout,
    SvgWaypointSettings,
    TargetSequence,
    TargetSequenceFactory,
)
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.kinematics.canvas_fit import ISO_SHEETS, MARGIN_TIE, PAPER_THICKNESS, BurgerRegion, CanvasFit
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.reachability import ReachabilityMap, ReachabilityScan, ScanGrid
from ur3_draw.kinematics.rig_limits import LimitMonitor, LimitReport, RigLimits
from ur3_draw.scene.scene_factory import ArmScene, SceneFactory
from ur3_draw.scene.workcell_layout import WorkcellLayout

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
LAYOUT: Path = REPOSITORY_ROOT / "assets/workcell/real_20261103.json"
PEN: Path = REPOSITORY_ROOT / "configs/pen.json"
BASE_SCENE: Path = REPOSITORY_ROOT / "scenes/drawing_base.xml"
REGION: Path = REPOSITORY_ROOT / "configs/burger_region.json"
LIBERO: str = "painter-libero-single-v6"
GRID_STEP: float = 0.01  # m
GRID_X: tuple[float, float] = (0.03, 0.55)  # m, painter frame; 0.03 is the first grid point on the table
GRID_Y: tuple[float, float] = (-0.55, 0.55)
YAW_STEP_DEG: float = 15.0
LIFT_ABOVE_PAPER: float = 0.045  # m, BURGER's 0.09 m lift above the canvas top at s_max = 0.5
RAMP_ABOVE_PAPER: float = 0.115  # m, the end-ramp top 0.23 m above the canvas top at s_max = 0.5
DEFAULT_YAW_DEG: float = 90.0  # the right hand's yaw at the teleoperation home: pinch y along world +y
WRIST_CAMERA: str = "right/wrist_cam"
WRIST_SIZE: tuple[int, int] = (320, 240)  # px: width, height
IK_ITERATIONS: int = 200  # ur3_cloth_sim/ur3_cloth/arm_ik.py defaults
IK_TOL_POS: float = 1e-4  # m
IK_TOL_ROT: float = 1e-3  # rad
IK_DAMPING: float = 1e-4
IK_MAX_STEP: float = 0.2  # rad
MIN_SCALE: float = 0.2  # Phase 5 stop rule
CONTROL_DT: float = 0.05  # s, 20 Hz
LIBERO_RAMP_TOP_Z: float = 0.25  # m, BURGER painter frame: top of the end ramp of painter-libero-single-v6 episodes
PLATE_ARMS: tuple[str, ...] = ("left", "right")
TIP_SAMPLES: int = 12
TIP_SAMPLE_LENGTH: float = 0.015  # m, pen-axis length above the tip sampled for visibility
MAP_CELL_PX: int = 4
MAP_COLUMNS: int = 6
# Reference palette of the dataviz method: categorical slots 1-2, neutral, diverging blue <-> red with a gray midpoint.
COLOUR_OK: tuple[int, int, int] = (0x2A, 0x78, 0xD6)
COLOUR_REACHED: tuple[int, int, int] = (0xEB, 0x68, 0x34)
COLOUR_FAILED: tuple[int, int, int] = (0xE0, 0xDF, 0xDC)
COLOUR_SURFACE: tuple[int, int, int] = (0xFC, 0xFC, 0xFB)
COLOUR_INK: tuple[int, int, int] = (0x0B, 0x0B, 0x0B)
COLOUR_MID: tuple[int, int, int] = (0xF0, 0xEF, 0xEC)
COLOUR_POSITIVE: tuple[int, int, int] = (0x10, 0x42, 0x81)
COLOUR_NEGATIVE: tuple[int, int, int] = (0xD0, 0x3B, 0x3B)


@dataclass(frozen=True)
class ScanJob:
    yaw_index: int
    grid: ScanGrid


@dataclass(frozen=True)
class ScanPart:
    yaw_index: int
    ok: np.ndarray  # (n_x, n_y)
    elbow_margin: np.ndarray
    wrist_margin: np.ndarray
    wall_s: float


@dataclass(frozen=True)
class SequenceSpec:
    kind: str  # "svg" | "published"
    path: str  # SVG file or published dataset directory
    category: str
    episode_index: int  # -1 for an SVG


@dataclass(frozen=True)
class TrajectoryJob:
    specs: tuple[SequenceSpec, ...]
    canvas: CanvasConfig
    reach_path: str  # reachability.npz


@dataclass(frozen=True)
class TrajectoryRow:
    kind: str
    category: str
    episode_index: int
    steps: int
    seeded_converged: bool
    seeded_solve_ms: float
    nonconverged: int  # warm-started steps not converged
    off_branch: int  # converged steps off the branch
    max_pos_err: float  # m
    solve_ms_mean: float
    solve_ms_p95: float
    solve_ms_max: float
    pen_down_targets: int  # BURGER z < 0.035
    pen_down_outside_ok: int  # pen-down targets whose nearest grid point at the fitted yaw is not ok
    targets_outside_ok: int  # targets of any height whose nearest grid point at the fitted yaw is not ok
    targets_outside_grid: int
    max_target_z: float  # m, UR3 painter frame
    wrist_3_min: float  # rad, over the solutions
    wrist_3_max: float
    ramp_steps: int  # targets above the scanned lift height: the end ramp
    ramp_nonconverged: int
    ramp_elbow_below_min: int  # ramp steps whose elbow bend is below the rig minimum
    limits: LimitReport


@dataclass(frozen=True)
class SeedSample:
    cells: int
    converged: int
    solve_ms_converged_mean: float
    solve_ms_converged_p95: float
    solve_ms_failed_mean: float
    first_seed_counts: tuple[int, ...]  # cells whose first converging seed (on the branch) is seed k
    wrist_3_range: tuple[float, float]  # rad, over converged solutions


class Workcell:
    """Scene, IK, monitor and painter frame built from the repository files."""

    def __init__(self) -> None:
        self.layout = WorkcellLayout.load(LAYOUT)
        self.scene: ArmScene = SceneFactory(self.layout, PenConfig.load(PEN), BASE_SCENE).arm_scene()
        self.frame = PainterFrame(origin_world=np.asarray(self.layout.right.pos, dtype=float))
        self.limits = RigLimits()
        self.ik = PenIK(self.scene, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.monitor = LimitMonitor(self.scene, self.limits)

    def paper_top_z(self) -> float:
        return self.layout.table.top_z + PAPER_THICKNESS - float(self.frame.origin_world[2])

    def grid(self) -> ScanGrid:
        x = np.round(np.arange(round(GRID_X[0] / GRID_STEP), round(GRID_X[1] / GRID_STEP) + 1) * GRID_STEP, 6)
        y = np.round(np.arange(round(GRID_Y[0] / GRID_STEP), round(GRID_Y[1] / GRID_STEP) + 1) * GRID_STEP, 6)
        z = self.paper_top_z()
        return ScanGrid(x=x, y=y, z_draw=z, z_lift=z + LIFT_ABOVE_PAPER, z_ramp=z + RAMP_ABOVE_PAPER,
                        yaws=np.radians(np.arange(0.0, 360.0, YAW_STEP_DEG)))


class ScanWorker:
    @staticmethod
    def run(job: ScanJob) -> ScanPart:
        cell = Workcell()
        scan = ReachabilityScan(cell.scene, cell.ik, cell.monitor, cell.frame, cell.layout.home_left)
        grid = job.grid
        one = ScanGrid(x=grid.x, y=grid.y, z_draw=grid.z_draw, z_lift=grid.z_lift, z_ramp=grid.z_ramp,
                       yaws=grid.yaws[job.yaw_index:job.yaw_index + 1])
        t0 = time.perf_counter()
        part = scan.run(one)
        return ScanPart(yaw_index=job.yaw_index, ok=part.ok[0], elbow_margin=part.elbow_margin[0],
                        wrist_margin=part.wrist_margin[0], wall_s=time.perf_counter() - t0)


class ScanStore:
    @staticmethod
    def save(path: Path, reach: ReachabilityMap) -> None:
        g = reach.grid
        np.savez_compressed(path, x=g.x, y=g.y, z_draw=g.z_draw, z_lift=g.z_lift, z_ramp=g.z_ramp, yaws=g.yaws,
                            ok=reach.ok,
                            elbow_margin=reach.elbow_margin, wrist_margin=reach.wrist_margin)

    @staticmethod
    def load(path: Path) -> ReachabilityMap:
        z = np.load(path)
        grid = ScanGrid(x=z["x"], y=z["y"], z_draw=float(z["z_draw"]), z_lift=float(z["z_lift"]),
                        z_ramp=float(z["z_ramp"]), yaws=z["yaws"])
        return ReachabilityMap(grid=grid, ok=z["ok"], elbow_margin=z["elbow_margin"], wrist_margin=z["wrist_margin"])


class TrajectoryWorker:
    @staticmethod
    def run(job: TrajectoryJob) -> list[TrajectoryRow]:
        cell = Workcell()
        reach = ScanStore.load(Path(job.reach_path))
        grid = reach.grid
        k = int(np.argmin(np.abs(grid.yaws - job.canvas.pen_yaw)))
        quat = PenIK.pen_down_quat(job.canvas.pen_yaw)
        factory = TargetSequenceFactory()
        rows = []
        for spec in job.specs:
            sequence = TrajectoryWorker._sequence(factory, spec)
            painter = job.canvas.canvas_map.to_ur3(sequence.targets)
            world = cell.frame.to_world(painter)
            t0 = time.perf_counter()
            first = cell.ik.solve_from_seeds(world[0], quat)
            seeded_ms = 1e3 * (time.perf_counter() - t0)
            q_prev = first.q
            qs = np.zeros((len(world), 6))
            converged = np.zeros(len(world), dtype=bool)
            on_branch = np.zeros(len(world), dtype=bool)
            pos_err = np.zeros(len(world))
            solve_ms = np.zeros(len(world))
            for t, target in enumerate(world):
                t0 = time.perf_counter()
                result = cell.ik.solve(target, quat, q_prev)
                solve_ms[t] = 1e3 * (time.perf_counter() - t0)
                qs[t], converged[t], pos_err[t] = result.q, result.converged, result.pos_err
                on_branch[t] = cell.ik.on_branch(result.q)
                q_prev = result.q
            ix = np.rint((painter[:, 0] - grid.x[0]) / (grid.x[1] - grid.x[0])).astype(int)
            iy = np.rint((painter[:, 1] - grid.y[0]) / (grid.y[1] - grid.y[0])).astype(int)
            inside = (ix >= 0) & (ix < len(grid.x)) & (iy >= 0) & (iy < len(grid.y))
            ok = np.zeros(len(world), dtype=bool)
            ok[inside] = reach.ok[k, ix[inside], iy[inside]]
            pen_down = sequence.targets[:, 2] < TOUCH_Z_THRESHOLD
            ramp = painter[:, 2] > grid.z_lift + 1e-9
            ramp_elbow = [cell.monitor.elbow_bend_deg(qs[t]) for t in np.nonzero(ramp)[0]]
            rows.append(TrajectoryRow(
                kind=spec.kind, category=spec.category, episode_index=spec.episode_index, steps=len(world),
                seeded_converged=first.converged, seeded_solve_ms=seeded_ms,
                nonconverged=int(np.sum(~converged)), off_branch=int(np.sum(converged & ~on_branch)),
                max_pos_err=float(pos_err.max()), solve_ms_mean=float(solve_ms.mean()),
                solve_ms_p95=float(np.percentile(solve_ms, 95)), solve_ms_max=float(solve_ms.max()),
                pen_down_targets=int(pen_down.sum()), pen_down_outside_ok=int(np.sum(pen_down & ~ok)),
                targets_outside_ok=int(np.sum(~ok)), targets_outside_grid=int(np.sum(~inside)),
                max_target_z=float(painter[:, 2].max()), wrist_3_min=float(qs[:, 5].min()),
                wrist_3_max=float(qs[:, 5].max()),
                ramp_steps=int(ramp.sum()), ramp_nonconverged=int(np.sum(ramp & ~converged)),
                ramp_elbow_below_min=int(np.sum(np.array(ramp_elbow) < cell.limits.elbow_min_deg)),
                limits=cell.monitor.measure(qs, world, CONTROL_DT)))
        return rows

    @staticmethod
    def _sequence(factory: TargetSequenceFactory, spec: SequenceSpec) -> TargetSequence:
        if spec.kind == "svg":
            return factory.from_svg(Path(spec.path), f"draw a {spec.category.replace('_', ' ')}", SvgWaypointSettings())
        reader = PublishedDatasetReader(Path(spec.path), LIBERO, spec.category)
        return factory.from_published(reader.load(spec.episode_index), Path(spec.path),
                                      PublishedActionLayout.PAINTER_TARGET_8D)


class SeedProbe:
    """Seeded IK at one yaw over every grid point at the draw height, single process."""

    @staticmethod
    def run(cell: Workcell, grid: ScanGrid, yaw: float) -> SeedSample:
        quat = PenIK.pen_down_quat(yaw)
        ok_ms, failed_ms, wrist_3 = [], [], []
        first = np.zeros(len(cell.ik.seeds()), dtype=int)
        for x in grid.x:
            for y in grid.y:
                target = cell.frame.to_world(np.array([x, y, grid.z_draw]))
                t0 = time.perf_counter()
                result = cell.ik.solve_from_seeds(target, quat)
                dt = 1e3 * (time.perf_counter() - t0)
                if not result.converged:
                    failed_ms.append(dt)
                    continue
                ok_ms.append(dt)
                wrist_3.append(float(result.q[5]))
                for s, seed in enumerate(cell.ik.seeds()):
                    attempt = cell.ik.solve(target, quat, seed)
                    if attempt.converged and cell.ik.on_branch(attempt.q):
                        first[s] += 1
                        break
        return SeedSample(cells=len(grid.x) * len(grid.y), converged=len(ok_ms),
                          solve_ms_converged_mean=float(np.mean(ok_ms)),
                          solve_ms_converged_p95=float(np.percentile(ok_ms, 95)),
                          solve_ms_failed_mean=float(np.mean(failed_ms)) if failed_ms else 0.0,
                          first_seed_counts=tuple(int(c) for c in first),
                          wrist_3_range=(float(min(wrist_3)), float(max(wrist_3))))


class MapFigure:
    """Per-yaw panels of one scan quantity; rows of a panel run along -x (far side up), columns along -y (left arm
    on the left), as seen from above."""

    def __init__(self, reach: ReachabilityMap, fitted_yaw: int, region_box: tuple[int, int, int, int]) -> None:
        self._reach = reach
        self._fitted = fitted_yaw
        self._box = region_box

    def ok(self, path: Path) -> None:
        r = self._reach
        colours = np.zeros(r.ok.shape + (3,), dtype=np.uint8)
        colours[:] = COLOUR_FAILED
        colours[np.isfinite(r.elbow_margin)] = COLOUR_REACHED
        colours[r.ok] = COLOUR_OK
        self._save(path, colours, "ok cells: blue ok, orange converged but outside the boundary or in contact, "
                                  "gray IK failed", [int(v) for v in r.ok.sum(axis=(1, 2))])

    def margin(self, path: Path, values: np.ndarray, unit: str, span: float) -> None:
        colours = np.zeros(values.shape + (3,), dtype=np.uint8)
        colours[:] = COLOUR_SURFACE
        finite = np.isfinite(values)
        t = np.clip(np.where(finite, values, 0.0) / span, -1.0, 1.0)[..., None]
        mid, pos, neg = (np.array(c, dtype=float) for c in (COLOUR_MID, COLOUR_POSITIVE, COLOUR_NEGATIVE))
        blend = np.where(t >= 0, mid + t * (pos - mid), mid - t * (neg - mid))
        colours[finite] = blend[finite].astype(np.uint8)
        minimum = [float(np.nanmin(v)) if np.isfinite(v).any() else float("nan") for v in values]
        self._save(path, colours, f"margin ({unit}): gray 0, blue +{span:g} or more, red -{span:g} or less, white IK "
                                  "failed", [f"min {m:.3g}" for m in minimum])

    def _save(self, path: Path, colours: np.ndarray, title: str, labels: list[object]) -> None:
        r = self._reach
        n_yaw, n_x, n_y = r.ok.shape
        pw, ph = n_y * MAP_CELL_PX, n_x * MAP_CELL_PX
        label_h, title_h, gap = 14, 20, 8
        rows = (n_yaw + MAP_COLUMNS - 1) // MAP_COLUMNS
        image = Image.new("RGB", (MAP_COLUMNS * (pw + gap) + gap, title_h + rows * (ph + label_h + gap) + gap),
                          COLOUR_SURFACE)
        draw = ImageDraw.Draw(image)
        draw.text((gap, 4), title + "; panel: x up (0.55 m top), y left (+0.55 m left); black box: fitted region",
                  fill=COLOUR_INK)
        for k in range(n_yaw):
            panel = colours[k][::-1, ::-1].repeat(MAP_CELL_PX, axis=0).repeat(MAP_CELL_PX, axis=1)
            left = gap + (k % MAP_COLUMNS) * (pw + gap)
            top = title_h + (k // MAP_COLUMNS) * (ph + label_h + gap)
            draw.text((left, top), f"yaw {np.degrees(r.grid.yaws[k]):.0f} deg: {labels[k]}", fill=COLOUR_INK)
            image.paste(Image.fromarray(np.ascontiguousarray(panel)), (left, top + label_h))
            if k == self._fitted:
                i0, i1, j0, j1 = self._box
                x0 = left + (n_y - 1 - j1) * MAP_CELL_PX
                x1 = left + (n_y - j0) * MAP_CELL_PX - 1
                y0 = top + label_h + (n_x - 1 - i1) * MAP_CELL_PX
                y1 = top + label_h + (n_x - i0) * MAP_CELL_PX - 1
                draw.rectangle((x0, y0, x1, y1), outline=COLOUR_INK, width=2)
        image.save(path)


class SceneRender:
    """`cam_high` render of the arm scene and the camera-model check."""

    def __init__(self, cell: Workcell) -> None:
        self._cell = cell
        self._model = cell.scene.model
        self._data = mujoco.MjData(self._model)
        lookup = np.load(cell.layout.finger_lookup)
        closure = cell.scene.gripper_pen_ctrl / float(
            self._model.actuator_ctrlrange[cell.scene.right.gripper_actuator_id, 1])
        fingers = np.array([np.interp(closure, lookup["command"], lookup["table"][:, c])
                            for c in range(lookup["table"].shape[1])])
        for arm in PLATE_ARMS:
            for name, value in zip(lookup["names"], fingers):
                self._data.qpos[self._model.joint(f"{arm}/gripper/{name}").qposadr[0]] = value
        self._data.qpos[cell.scene.left.qpos_adr] = cell.layout.home_left

    def pose(self, q_right: np.ndarray) -> np.ndarray:
        """Right arm at q_right; returns the pen-tip position (3,) world."""
        self._data.qpos[self._cell.scene.right.qpos_adr] = q_right
        mujoco.mj_forward(self._model, self._data)
        return self._data.site_xpos[self._cell.scene.right.pen_tip_site_id].copy()

    def rgb(self) -> np.ndarray:
        width, height = self._cell.layout.cam_high.resolution
        with mujoco.Renderer(self._model, height=height, width=width) as renderer:
            renderer.update_scene(self._data, camera="cam_high")
            return renderer.render().copy()

    def camera_images(self, camera: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """RGB (H, W, 3) and segmentation (H, W, 2) of a model camera."""
        with mujoco.Renderer(self._model, height=height, width=width) as renderer:
            renderer.update_scene(self._data, camera=camera)
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self._data, camera=camera)
            return rgb, renderer.render().copy()

    def project_camera(self, camera: str, width: int, height: int, world: np.ndarray) -> np.ndarray:
        """(..., 3) world -> (..., 3): u, v px (origin top left), depth along the optical axis, for a model camera
        at the current pose (pinhole with the camera's vertical field of view, square pixels)."""
        cam = self._model.camera(camera).id
        axes = self._data.cam_xmat[cam].reshape(3, 3)  # columns: right, up, backward
        focal = 0.5 * height / np.tan(0.5 * np.radians(self._model.cam_fovy[cam]))
        d = np.asarray(world, dtype=float) - self._data.cam_xpos[cam]
        depth = -(d @ axes[:, 2])
        return np.stack([0.5 * width + focal * (d @ axes[:, 0]) / depth,
                         0.5 * height - focal * (d @ axes[:, 1]) / depth, depth], axis=-1)

    def segmentation(self) -> np.ndarray:
        """(H, W, 2) object id and type per pixel of `cam_high`."""
        width, height = self._cell.layout.cam_high.resolution
        with mujoco.Renderer(self._model, height=height, width=width) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self._data, camera="cam_high")
            return renderer.render().copy()

    def site_pixel(self, site: int) -> tuple[float, float, int]:
        """Centroid (u, v) of a site's pixels in a segmentation render with every site group shown, and the pixel
        count."""
        width, height = self._cell.layout.cam_high.resolution
        option = mujoco.MjvOption()
        option.sitegroup[:] = 1
        with mujoco.Renderer(self._model, height=height, width=width) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self._data, camera="cam_high", scene_option=option)
            seg = renderer.render()
        mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_SITE)) & (seg[..., 0] == site)
        rows, cols = np.nonzero(mask)
        return float(cols.mean() + 0.5), float(rows.mean() + 0.5), int(mask.sum())

    def pen_geom(self) -> int:
        return self._model.geom("right/pen").id

    def site_world(self, site: int) -> np.ndarray:
        return self._data.site_xpos[site].copy()


@dataclass(frozen=True)
class YawView:
    yaw_deg: float
    wrist_3: float  # rad, solve_from_seeds at the region centre
    pen_pixels: int  # pen geom pixels in the cam_high segmentation render
    tip_samples_visible: int  # of TIP_SAMPLES points on the lowest TIP_SAMPLE_LENGTH of the pen axis


class YawProbe:
    """Pen axis against the wrist_3 axis, and the pen in `cam_high` per yaw with the pen tip at the region centre."""

    @staticmethod
    def axis_offset(cell: Workcell) -> dict[str, float]:
        model = cell.scene.model
        data = mujoco.MjData(model)
        data.qpos[cell.scene.right.qpos_adr] = cell.layout.home_right
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        joint = model.joint("right/wrist_3_joint").id
        axis = data.xaxis[joint]
        offset = data.site_xpos[cell.scene.right.pen_tip_site_id] - data.xanchor[joint]
        pen_axis = data.site_xmat[cell.scene.right.pen_tip_site_id].reshape(3, 3)[:, 2]
        return dict(tip_from_wrist_3_axis=float(np.linalg.norm(offset - (offset @ axis) * axis)),
                    pen_to_wrist_3_axis_deg=float(np.degrees(np.arccos(min(1.0, abs(float(pen_axis @ axis)))))))

    @staticmethod
    def views(cell: Workcell, render: "SceneRender", fit: CanvasFit, grid: ScanGrid,
              centre_world: np.ndarray) -> list[YawView]:
        pen = cell.scene.model.geom("right/pen").id
        rows = []
        for yaw in grid.yaws:
            solution = cell.ik.solve_from_seeds(centre_world, PenIK.pen_down_quat(float(yaw)))
            tip = render.pose(solution.q)
            seg = render.segmentation()
            mask = (seg[..., 0] == pen) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            points = fit.project(tip + np.outer(np.linspace(0.0, TIP_SAMPLE_LENGTH, TIP_SAMPLES + 1)[1:], [0, 0, 1]))
            visible = sum(bool(mask[int(v), int(u)]) for u, v, _ in points)
            rows.append(YawView(yaw_deg=float(np.degrees(yaw)), wrist_3=float(solution.q[5]),
                                pen_pixels=int(mask.sum()), tip_samples_visible=int(visible)))
        return rows


class WristView:
    """`right/wrist_cam` image at the current pose with the region and paper outlines and the pen tip drawn."""

    @staticmethod
    def render(render: SceneRender, tip: np.ndarray, region_corners: np.ndarray, paper_corners: np.ndarray,
               path: Path) -> dict[str, object]:
        width, height = WRIST_SIZE
        rgb, seg = render.camera_images(WRIST_CAMERA, width, height)
        region = render.project_camera(WRIST_CAMERA, width, height, region_corners)
        paper = render.project_camera(WRIST_CAMERA, width, height, paper_corners)
        tip_px = render.project_camera(WRIST_CAMERA, width, height, tip)
        samples = render.project_camera(WRIST_CAMERA, width, height,
                                        tip + np.outer(np.linspace(0.0, TIP_SAMPLE_LENGTH, TIP_SAMPLES + 1)[1:],
                                                       [0.0, 0.0, 1.0]))
        pen_mask = (seg[..., 0] == render.pen_geom()) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        visible = sum(bool(pen_mask[int(v), int(u)]) for u, v, _ in samples if 0 <= u < width and 0 <= v < height)
        polygon = Image.new("L", (width, height), 0)
        ImageDraw.Draw(polygon).polygon([tuple(p[:2]) for p in paper], fill=1)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.polygon([tuple(p[:2]) for p in paper], outline=COLOUR_SURFACE, width=1)
        draw.polygon([tuple(p[:2]) for p in region], outline=COLOUR_OK, width=2)
        draw.ellipse((tip_px[0] - 4, tip_px[1] - 4, tip_px[0] + 4, tip_px[1] + 4), outline=COLOUR_REACHED, width=2)
        image.save(path)
        return dict(size=[width, height], tip_pixel=tip_px[:2].tolist(), tip_depth=float(tip_px[2]),
                    tip_in_image=bool(WristView._inside(tip_px)), tip_samples_visible=int(visible),
                    pen_pixels=int(pen_mask.sum()), region_corners_in_image=int(WristView._inside(region).sum()),
                    paper_corners_in_image=int(WristView._inside(paper).sum()),
                    paper_image_fraction=float(np.asarray(polygon, dtype=bool).mean()),
                    region_corners_pixel=region[:, :2].tolist(), paper_corners_pixel=paper[:, :2].tolist())

    @staticmethod
    def _inside(p: np.ndarray) -> np.ndarray:
        width, height = WRIST_SIZE
        return (p[..., 2] > 0) & (p[..., 0] >= 0) & (p[..., 0] <= width) & (p[..., 1] >= 0) & (p[..., 1] <= height)


class PaperClearance:
    """Paper rectangle against the table top and the mounting plates, painter frame."""

    @staticmethod
    def measure(cell: Workcell, canvas: CanvasConfig) -> dict[str, float]:
        o = cell.frame.origin_world
        cx, cy = canvas.paper.centre_xy
        sx, sy = canvas.paper.size_xy
        paper = np.array([cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2])
        t = cell.layout.table
        table = np.array([t.centre_xy[0] - t.size[0] / 2 - o[0], t.centre_xy[0] + t.size[0] / 2 - o[0],
                          t.centre_xy[1] - t.size[1] / 2 - o[1], t.centre_xy[1] + t.size[1] / 2 - o[1]])
        result = dict(table_x_min_clearance=float(paper[0] - table[0]),
                      table_x_max_clearance=float(table[1] - paper[1]),
                      table_y_min_clearance=float(paper[2] - table[2]),
                      table_y_max_clearance=float(table[3] - paper[3]))
        px, py, _ = cell.layout.mount_plate
        for arm in PLATE_ARMS:
            mount = {"left": cell.layout.left, "right": cell.layout.right}[arm].pos
            plate = np.array([mount[0] - px / 2 - o[0], mount[0] + px / 2 - o[0],
                              mount[1] - py / 2 - o[1], mount[1] + py / 2 - o[1]])
            gap_x = max(plate[0] - paper[1], paper[0] - plate[1])
            gap_y = max(plate[2] - paper[3], paper[2] - plate[3])
            result[f"{arm}_plate_gap"] = float(max(gap_x, gap_y))  # > 0: separated along x or y; <= 0: overlap
        return result


class Observations:
    @staticmethod
    def per_yaw(reach: ReachabilityMap, part_wall: dict[int, float]) -> list[dict[str, float]]:
        rows = []
        for k, yaw in enumerate(reach.grid.yaws):
            finite = np.isfinite(reach.elbow_margin[k])
            within = finite & (np.nan_to_num(reach.elbow_margin[k], nan=-1.0) >= 0) & \
                (np.nan_to_num(reach.wrist_margin[k], nan=-1.0) >= 0)
            rows.append(dict(yaw_deg=round(float(np.degrees(yaw)), 3), ok=int(reach.ok[k].sum()),
                             converged_all_heights=int(finite.sum()), within_boundary=int(within.sum()),
                             contact_only=int(np.sum(within & ~reach.ok[k])),
                             elbow_below_boundary=int(np.sum(finite & (np.nan_to_num(reach.elbow_margin[k]) < 0))),
                             wrist_below_boundary=int(np.sum(finite & (np.nan_to_num(reach.wrist_margin[k]) < 0))),
                             wall_s=round(part_wall.get(k, float("nan")), 2)))
        return rows

    @staticmethod
    def trajectories(rows: list[TrajectoryRow]) -> dict[str, object]:
        def summary(selected: list[TrajectoryRow]) -> dict[str, object]:
            steps = sum(r.steps for r in selected)
            return dict(
                sequences=len(selected), steps=steps,
                seeded_converged=sum(r.seeded_converged for r in selected),
                seeded_solve_ms_mean=float(np.mean([r.seeded_solve_ms for r in selected])),
                nonconverged_steps=sum(r.nonconverged for r in selected),
                sequences_with_nonconverged=sum(r.nonconverged > 0 for r in selected),
                off_branch_steps=sum(r.off_branch for r in selected),
                max_pos_err=max(r.max_pos_err for r in selected),
                solve_ms_mean=float(np.sum([r.solve_ms_mean * r.steps for r in selected]) / steps),
                solve_ms_p95_max=max(r.solve_ms_p95 for r in selected),
                solve_ms_max=max(r.solve_ms_max for r in selected),
                pen_down_targets=sum(r.pen_down_targets for r in selected),
                pen_down_outside_ok=sum(r.pen_down_outside_ok for r in selected),
                sequences_with_pen_down_outside_ok=sum(r.pen_down_outside_ok > 0 for r in selected),
                targets_outside_ok=sum(r.targets_outside_ok for r in selected),
                targets_outside_grid=sum(r.targets_outside_grid for r in selected),
                max_target_z=max(r.max_target_z for r in selected),
                wrist_3_min=min(r.wrist_3_min for r in selected),
                wrist_3_max=max(r.wrist_3_max for r in selected),
                ramp_steps=sum(r.ramp_steps for r in selected),
                ramp_nonconverged=sum(r.ramp_nonconverged for r in selected),
                ramp_elbow_below_min=sum(r.ramp_elbow_below_min for r in selected),
                sequences_with_elbow_below_min=sum(r.limits.elbow_below_min > 0 for r in selected),
                sequences_with_joint_speed_violations=sum(r.limits.joint_speed_violations > 0 for r in selected),
                max_joint_speed=max(r.limits.max_joint_speed for r in selected),
                joint_speed_violations=sum(r.limits.joint_speed_violations for r in selected),
                max_tip_speed=max(r.limits.max_tip_speed for r in selected),
                tip_speed_violations=sum(r.limits.tip_speed_violations for r in selected),
                min_elbow_deg=min(r.limits.min_elbow_deg for r in selected),
                elbow_below_min=sum(r.limits.elbow_below_min for r in selected),
                elbow_in_band=sum(r.limits.elbow_in_band for r in selected),
                min_wrist_axis=min(r.limits.min_wrist_axis for r in selected),
                wrist_axis_below_min=sum(r.limits.wrist_axis_below_min for r in selected),
                wrist_axis_in_band=sum(r.limits.wrist_axis_in_band for r in selected))
        return {kind: summary([r for r in rows if r.kind == kind]) for kind in ("svg", "published")}

    @staticmethod
    def write_csv(path: Path, rows: list[TrajectoryRow]) -> None:
        base = [f.name for f in fields(TrajectoryRow) if f.name != "limits"]
        limit_names = [f.name for f in fields(LimitReport)]
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(base + [f"limits_{n}" for n in limit_names])
            for r in rows:
                writer.writerow([getattr(r, n) for n in base] + [getattr(r.limits, n) for n in limit_names])


class Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._out: Path = args.out
        self._cell = Workcell()
        self._context = multiprocessing.get_context("spawn")

    def scan(self) -> tuple[ReachabilityMap, dict[int, float], float]:
        grid = self._cell.grid()
        path = self._out / "reachability.npz"
        if self._args.reuse_scan:
            return ScanStore.load(path), {}, 0.0
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=self._args.workers, mp_context=self._context) as pool:
            parts = list(pool.map(ScanWorker.run, [ScanJob(k, grid) for k in range(len(grid.yaws))]))
        wall = time.perf_counter() - t0
        parts.sort(key=lambda p: p.yaw_index)
        reach = ReachabilityMap(grid=grid, ok=np.stack([p.ok for p in parts]),
                                elbow_margin=np.stack([p.elbow_margin for p in parts]),
                                wrist_margin=np.stack([p.wrist_margin for p in parts]))
        ScanStore.save(path, reach)
        return reach, {p.yaw_index: p.wall_s for p in parts}, wall

    def trajectories(self, canvas: CanvasConfig) -> list[TrajectoryRow]:
        data: Path = self._args.data
        specs = [SequenceSpec("svg", str(f), f.parent.name, -1)
                 for f in sorted((data / "svg_samples/single").glob("*/*.svg"))]
        for directory in sorted(p for p in (data / LIBERO).iterdir() if p.is_dir()):
            reader = PublishedDatasetReader(directory, LIBERO, directory.name)
            specs += [SequenceSpec("published", str(directory), directory.name, i) for i in reader.episode_indices()]
        batches = [tuple(specs[i::self._args.workers * 4]) for i in range(self._args.workers * 4)]
        jobs = [TrajectoryJob(b, canvas, str(self._out / "reachability.npz")) for b in batches if b]
        with ProcessPoolExecutor(max_workers=self._args.workers, mp_context=self._context) as pool:
            rows = [r for part in pool.map(TrajectoryWorker.run, jobs) for r in part]
        rows.sort(key=lambda r: (r.kind, r.category, r.episode_index))
        return rows

    def run(self) -> int:
        cell, out = self._cell, self._out
        report: dict[str, object] = {}
        base = mujoco.MjData(cell.scene.model)
        mujoco.mj_kinematics(cell.scene.model, base)
        report["painter_origin_world"] = cell.frame.origin_world.tolist()
        report["right_base_body_world"] = base.xpos[cell.scene.right.base_body_id].tolist()
        report["paper_top_z_painter"] = cell.paper_top_z()
        report["paper_top_z_world"] = cell.paper_top_z() + float(cell.frame.origin_world[2])
        report["ik_settings"] = dict(iterations=IK_ITERATIONS, tol_pos=IK_TOL_POS, tol_rot=IK_TOL_ROT,
                                     damping=IK_DAMPING, max_step=IK_MAX_STEP,
                                     seeds=[s.tolist() for s in cell.ik.seeds()])
        report["rig_limits"] = asdict(cell.limits)

        reach, part_wall, scan_wall = self.scan()
        grid = reach.grid
        cells = reach.ok.size
        report["scan"] = dict(
            grid=dict(x=[float(grid.x[0]), float(grid.x[-1]), len(grid.x)], y=[float(grid.y[0]), float(grid.y[-1]),
                      len(grid.y)], z_draw=grid.z_draw, z_lift=grid.z_lift, z_ramp=grid.z_ramp,
                      yaws=len(grid.yaws)),
            cells=cells, workers=self._args.workers, wall_s=round(scan_wall, 1),
            converged_all_heights=int(np.isfinite(reach.elbow_margin).sum()), ok=int(reach.ok.sum()),
            worker_ms_per_cell=round(1e3 * sum(part_wall.values()) / cells, 3) if part_wall else None,
            per_yaw=Observations.per_yaw(reach, part_wall))

        region = BurgerRegion.load(REGION)
        fit = CanvasFit(reach, cell.layout.cam_high, cell.frame, cell.limits)
        yaw_fits = fit.yaw_fits(region, cell.paper_top_z())
        for row, yaw_fit in zip(report["scan"]["per_yaw"], yaw_fits):
            row.update(fit_scale=yaw_fit.scale, fit_score=yaw_fit.score, tied=yaw_fit.tied)
        best = max(yaw_fits, key=lambda f: (f.scale, f.score))
        report["yaw_fits"] = dict(best_yaw_deg=float(np.degrees(best.yaw)), best_scale=best.scale,
                                  best_score=best.score, tied_yaws=sum(f.tied for f in yaw_fits),
                                  margin_tie=MARGIN_TIE)
        canvas = fit.fit(region, cell.paper_top_z(), float(np.radians(self._args.yaw_deg)))
        k = int(np.argmin(np.abs(grid.yaws - canvas.pen_yaw)))
        box = fit.region_box(region, canvas.canvas_map)
        assert box is not None
        sl = (k, slice(box.i0, box.i1 + 1), slice(box.j0, box.j1 + 1))
        corners = fit.region_corners(region, canvas.canvas_map)
        pixels = fit.project(corners)
        sheet = next(name for name, short, long in ISO_SHEETS if sorted(canvas.paper.size_xy) == [short, long])
        hx, hy = region.half_size_xy()
        report["fit"] = dict(
            canvas=asdict(canvas), pen_yaw_deg=float(np.degrees(canvas.pen_yaw)), sheet=sheet,
            region_burger=asdict(region), region_ur3_size=[2 * canvas.canvas_map.scale * hx,
                                                           2 * canvas.canvas_map.scale * hy],
            region_box=dict(x=[float(grid.x[box.i0]), float(grid.x[box.i1])],
                            y=[float(grid.y[box.j0]), float(grid.y[box.j1])], points=int(reach.ok[sl].size),
                            ok=int(reach.ok[sl].sum())),
            min_elbow_margin_deg=float(reach.elbow_margin[sl].min()),
            min_wrist_margin=float(reach.wrist_margin[sl].min()),
            score=float(min(reach.elbow_margin[sl].min() / cell.limits.elbow_band_deg,
                            reach.wrist_margin[sl].min() / cell.limits.wrist_axis_band)),
            tied=bool(yaw_fits[k].tied),
            corners_world=corners.tolist(), corners_pixel=pixels[:, :2].tolist(),
            corners_depth=pixels[:, 2].tolist(), paper_clearance=PaperClearance.measure(cell, canvas),
            lift_ramp_z_burger=LIBERO_RAMP_TOP_Z,
            lift_ramp_z_ur3_painter=float(canvas.canvas_map.to_ur3(np.array([[0.0, 0.0, LIBERO_RAMP_TOP_Z]]))[0, 2]))
        if canvas.canvas_map.scale < MIN_SCALE:
            canvas.save(out / "canvas_candidate.json")
            (out / "scan_reachability.json").write_text(json.dumps(report, indent=1) + "\n")
            print(f"fitted scale {canvas.canvas_map.scale} below {MIN_SCALE}: canvas not written", file=sys.stderr)
            return 2
        canvas.save(self._args.canvas)
        if CanvasConfig.load(self._args.canvas) != canvas:
            raise ValueError(f"{self._args.canvas}: reloaded config differs from the fitted one")

        figure = MapFigure(reach, k, (box.i0, box.i1, box.j0, box.j1))
        figure.ok(out / "map_ok.png")
        figure.margin(out / "map_elbow_margin.png", reach.elbow_margin, "deg", 100.0)
        figure.margin(out / "map_wrist_margin.png", reach.wrist_margin, "m", 0.35)

        render = SceneRender(cell)
        render.pose(cell.layout.home_right)
        site = cell.scene.left.pinch_site_id
        u, v, count = render.site_pixel(site)
        projected = fit.project(render.site_world(site))
        report["camera_check"] = dict(site="left/gripper/pinch at the teleoperation home", segmentation_uv=[u, v],
                                      segmentation_pixels=count, projected_uv=projected[:2].tolist(),
                                      difference_px=float(np.hypot(u - projected[0], v - projected[1])))
        centre = np.array([*canvas.canvas_map.ur3_centre_xy, canvas.canvas_map.paper_top_z])
        quat = PenIK.pen_down_quat(canvas.pen_yaw)
        solution = cell.ik.solve_from_seeds(cell.frame.to_world(centre), quat)
        tip = render.pose(solution.q)
        image = Image.fromarray(render.rgb())
        draw = ImageDraw.Draw(image)
        draw.polygon([tuple(p) for p in pixels[:, :2]], outline=COLOUR_OK, width=2)
        pcx, pcy = canvas.paper.centre_xy
        psx, psy = canvas.paper.size_xy
        paper = cell.frame.to_world(np.array([[pcx + a * psx / 2, pcy + b * psy / 2, canvas.canvas_map.paper_top_z]
                                              for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        draw.polygon([tuple(p) for p in fit.project(paper)[:, :2]], outline=COLOUR_SURFACE, width=1)
        tip_px = fit.project(tip)
        draw.ellipse((tip_px[0] - 4, tip_px[1] - 4, tip_px[0] + 4, tip_px[1] + 4), outline=COLOUR_REACHED, width=2)
        image.save(out / "cam_high_region.png")
        report["render"] = dict(q_right=solution.q.tolist(), converged=solution.converged, pos_err=solution.pos_err,
                                pen_tip_world=tip.tolist(), pen_tip_painter=cell.frame.to_painter(tip).tolist(),
                                pen_tip_pixel=tip_px[:2].tolist(), margins=asdict(cell.monitor.margins(solution.q)),
                                contacts=ReachabilityScan(cell.scene, cell.ik, cell.monitor, cell.frame,
                                                          cell.layout.home_left).contacts(solution.q))
        report["wrist_render"] = WristView.render(render, tip, corners, paper, out / "wrist_cam_region.png")

        report["yaw_probe"] = dict(axis=YawProbe.axis_offset(cell),
                                   views=[asdict(v) for v in YawProbe.views(cell, render, fit, grid,
                                                                             cell.frame.to_world(centre))])
        t0 = time.perf_counter()
        report["seed_probe"] = asdict(SeedProbe.run(cell, grid, canvas.pen_yaw))
        report["seed_probe"]["wall_s"] = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()
        rows = self.trajectories(canvas)
        Observations.write_csv(out / "trajectories.csv", rows)
        report["trajectories"] = Observations.trajectories(rows)
        report["trajectories"]["wall_s"] = round(time.perf_counter() - t0, 1)
        (out / "scan_reachability.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(dict(fit=report["fit"], camera_check=report["camera_check"], render=report["render"],
                              wrist_render=report["wrist_render"], yaw_fits=report["yaw_fits"],
                              yaw_probe=report["yaw_probe"], seed_probe=report["seed_probe"],
                              trajectories=report["trajectories"]), indent=1))
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs/burger/reachability_p8")
    parser.add_argument("--canvas", type=Path, default=REPOSITORY_ROOT / "configs/canvas.json")
    parser.add_argument("--data", type=Path, default=REPOSITORY_ROOT / "data/burger_hf")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--yaw-deg", type=float, default=DEFAULT_YAW_DEG, help="pen yaw of the fit, a scan yaw")
    parser.add_argument("--reuse-scan", action="store_true",
                        help="load reachability.npz from --out instead of scanning")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.exit(Pipeline(args).run())


if __name__ == "__main__":
    main()
