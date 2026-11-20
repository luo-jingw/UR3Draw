"""UR3 drawing generator: pen-tip target sequences in BURGER's painter frame -> canonical HDF5 -> LeRobot v2.1.

Sources (one canonical file holds one language):
- `svg`: the SVG samples `<svg-root>/<category>/<category>_001.svg`, sorted by file name; the position in that order
  is `svg_index` (`alarm_clock` 0 ... `zebra` 131, as in BURGER's runs). `TargetSequenceFactory.from_svg` with
  `SvgWaypointSettings` defaults (BURGER generate defaults) and the instruction `--language`.
- `published`: episodes of one `painter-libero-single-v6` category directory, read whole
  (`PublishedActionLayout.PAINTER_TARGET_8D`); the episode index is the `svg_index` attribute (the merge order key)
  and the episode task is the language.

Tools (`--tool`, one per canonical file): `pen` (default; `SceneFactory.drawing_scene` with `InkPool`) or `brush`
(`SceneFactory.brush_scene` with `BrushInk` and `configs/brush.json`; press depth = paper top - tip-site z).

Run:
1. Ink capacity of the pen: the longest sequence of the run (at most one dot per control step).
2. `--hold-check`: the drawing scene of the tool holds the teleoperation home of both arms for `HOLD_SECONDS`; joint
   errors and the right pinch-site and tip displacement (`hold.json`).
3. `--workers` processes (spawn) take sequences from a shared queue, longest first, so each sequence is drawn by
   exactly one worker. Each worker builds the tool's drawing scene, `CameraRenderer`, the tool's `InkModel`,
   `UR3DrawingEnv`, `PenIK`, `LimitMonitor`, `EpisodeRunner` and writes its part through `UR3CanonicalOutput`
   (`parts/part_<rank>.canonical.h5`). Per episode it logs the step count, the run and write times and the
   `EpisodeMetrics` (`worker_<rank>.jsonl`); at the end its peak RSS (`worker_<rank>.json`).
4. While the workers run, `nvidia-smi` is sampled every second (`gpu_samples.csv`): device memory and the memory of
   each worker and of the main process in the process table, which lists their EGL contexts. The run stops when free device memory
   falls below `MIN_FREE_MIB` or the workers together exceed `RUN_MAX_MIB`.
5. `merge_parts(order_key="svg_index")` into `data/generated/ur3/<run>/<name>.canonical.h5`, then
   `validate_file(require_painter=True)`; the parts are removed.
6. `--export`: BURGER's LeRobot export (`.venv-lerobot-export`, `python -m burger.data.exporters.export`) to
   `data/generated/ur3/<run>/lerobot/<name>/`, then `burger check --lerobot` (every numeric row against the canonical
   file, three frames per episode decoded) and the export's `meta/info.json`.
7. Disk: bytes of the canonical file and of the export; per episode the stored bytes of its datasets (images and the
   rest).
8. `--frames <category,...>`: `cam_high` and wrist frames of those categories at rows 0, T/4, T/2, 3T/4, T-1, as one PNG
   strip per camera.

Outputs under `--obs-dir`: `generate_summary.json`, `episodes.csv`, `episode_bytes.csv`, `gpu_samples.csv`,
`worker_<rank>.jsonl`, `worker_<rank>.json`, `hold.json`, `export.log`, `check.json`, `frames/`.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --run svg_samples --name svg_samples --workers 9 \
      --obs-dir runs/phase6 --hold-check --export --frames alarm_clock,guitar,train
  MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py published \
      --dataset-dir data/burger_hf/painter-libero-single-v6/guitar --category guitar --episodes 100 \
      --run real10 --name guitar --workers 9 --obs-dir runs/phase7/guitar --export
"""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import h5py
import mujoco
import numpy as np
from burger.data.canonical import merge_parts, read_info, validate_file
from PIL import Image

from burger_repro.published_dataset import PublishedDatasetReader
from burger_repro.target_sequence import (
    PublishedActionLayout,
    SvgWaypointSettings,
    TargetSequence,
    TargetSequenceFactory,
)
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, LimitReport, RigLimits
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.canonical_output import UR3BackendConfig, UR3CanonicalOutput
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA, UR3DrawingEnv
from ur3_draw.runtime.episode_runner import CONTROL_FREQ, EpisodeMetrics, EpisodeRunner
from ur3_draw.runtime.ink_model import InkModel
from ur3_draw.runtime.ink_pool import InkPool
from ur3_draw.scene.scene_factory import DrawingScene, SceneFactory
from ur3_draw.scene.workcell_layout import WorkcellLayout

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
LAYOUT: str = "assets/workcell/real_20261103.json"  # relative to the repository root
PEN: Path = REPOSITORY_ROOT / "configs/pen.json"
BRUSH: Path = REPOSITORY_ROOT / "configs/brush.json"
TOOLS: tuple[str, str] = ("pen", "brush")
CANVAS: Path = REPOSITORY_ROOT / "configs/canvas.json"
BASE_SCENE: Path = REPOSITORY_ROOT / "scenes/drawing_base.xml"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
SVG_ROOT: Path = REPOSITORY_ROOT / "data/burger_hf/svg_samples/single"
LIBERO: str = "painter-libero-single-v6"
EXPORT_PYTHON: Path = REPOSITORY_ROOT / "third_party/BURGER/.venv-lerobot-export/bin/python"
SUBSTEPS: int = 30  # physics steps of 1/600 s per 20 Hz control step
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # px: height, width; half of the real 640 x 360
WRIST_SIZE: tuple[int, int] = (240, 320)  # px: height, width; half of the real 640 x 480
IK_ITERATIONS: int = 200  # ur3_cloth_sim/ur3_cloth/arm_ik.py defaults
IK_TOL_POS: float = 1e-4  # m
IK_TOL_ROT: float = 1e-3  # rad
IK_DAMPING: float = 1e-4
IK_MAX_STEP: float = 0.2  # rad
HOLD_SECONDS: float = 1.0
MIN_FREE_MIB: int = 12288  # GPU budget: device memory that stays free
RUN_MAX_MIB: int = 4096  # GPU budget: this project's GPU jobs together
GPU_SAMPLE_S: float = 1.0
FRAME_POINTS: int = 5
SINGLE_THREAD_ENV: tuple[str, ...] = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@dataclass(frozen=True)
class SequenceJob:
    index: int  # svg_index attribute: SVG position or published episode index
    kind: str  # "svg" | "published"
    path: str  # SVG file or published dataset directory
    category: str
    episode_index: int  # -1 for an SVG
    language: str
    steps: int


@dataclass(frozen=True)
class WorkerConfig:
    rank: int
    capacity: int
    part: str
    log: str
    summary: str
    backend: UR3BackendConfig
    language: str
    tool: str  # "pen" | "brush"


@dataclass(frozen=True)
class EpisodeLog:
    index: int
    category: str
    steps: int
    run_s: float
    write_s: float
    metrics: EpisodeMetrics


@dataclass(frozen=True)
class WorkerSummary:
    rank: int
    pid: int
    episodes: int
    steps: int
    setup_s: float
    run_s: float  # sum of EpisodeRunner.run times
    write_s: float  # sum of UR3CanonicalOutput.add times
    wall_s: float
    peak_rss_mib: float


@dataclass(frozen=True)
class HoldResult:
    seconds: float
    left_max_joint_error: float  # rad, arm joints
    right_max_joint_error: float
    left_closure_error: float  # lookup command
    right_closure_error: float
    right_pinch_displacement: float  # m
    right_pen_tip_displacement: float  # m
    max_joint_error_per_step: list[float]  # rad, both arms, after each control step


class Workcell:
    """Layout, configs, painter frame and the scene factory of the repository."""

    def __init__(self) -> None:
        self.layout = WorkcellLayout.load(REPOSITORY_ROOT / LAYOUT)
        self.pen = PenConfig.load(PEN)
        self.brush = BrushConfig.load(BRUSH)
        self.canvas = CanvasConfig.load(CANVAS)
        self.frame = PainterFrame(origin_world=np.asarray(self.layout.right.pos, dtype=float))
        self.factory = SceneFactory(self.layout, self.pen, BASE_SCENE)

    def backend_config(self, cam_high: tuple[int, int], wrist: tuple[int, int]) -> UR3BackendConfig:
        return UR3BackendConfig(
            layout_path=LAYOUT, layout_sha256=hashlib.sha256((REPOSITORY_ROOT / LAYOUT).read_bytes()).hexdigest(),
            pen=self.pen, canvas=self.canvas, mujoco_version=mujoco.__version__, substeps=SUBSTEPS,
            cam_high_size=cam_high, wrist_size=wrist, ik_iterations=IK_ITERATIONS, ik_tol_pos=IK_TOL_POS,
            ik_tol_rot=IK_TOL_ROT, ik_damping=IK_DAMPING, ik_max_step=IK_MAX_STEP)


class DrawingRig:
    """Drawing scene of one tool with its renderer, ink model, environment, IK, monitor and episode runner.
    `capacity`: the pen's ink pool (unused by the brush)."""

    def __init__(self, cell: Workcell, capacity: int, backend: UR3BackendConfig, tool: str) -> None:
        if tool not in TOOLS:
            raise ValueError(f"tool {tool!r}, expected one of {TOOLS}")
        if tool == "pen":
            self.scene: DrawingScene = cell.factory.drawing_scene(cell.canvas, capacity)
        else:
            self.scene = cell.factory.brush_scene(cell.canvas, cell.brush)
        model = self.scene.arm_scene.model
        if abs(SUBSTEPS * model.opt.timestep - 1.0 / CONTROL_FREQ) > 1e-12:
            raise ValueError(f"{SUBSTEPS} substeps of {model.opt.timestep} s do not make 1 / {CONTROL_FREQ} s")
        self.renderer = CameraRenderer(model, {CAM_HIGH: backend.cam_high_size, WRIST_CAMERA: backend.wrist_size})
        if tool == "pen":
            self.ink: InkModel = InkPool(model, self.scene.ink_geom_ids, cell.canvas, cell.frame)
        else:
            self.ink = BrushInk(model, self.scene.paper_texture_id, self.scene.tuft_geom_id, cell.canvas, cell.frame,
                                cell.brush)
        self.env = UR3DrawingEnv(self.scene, self.renderer, self.ink, SUBSTEPS, cell.layout.home_left)
        self.ik = PenIK(self.scene.arm_scene, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.monitor = LimitMonitor(self.scene.arm_scene, RigLimits())
        self.runner = EpisodeRunner(self.env, self.ik, self.monitor, cell.canvas, cell.frame, self.ink)

    def close(self) -> None:
        self.renderer.close()


class JobCatalog:
    @staticmethod
    def svg(root: Path, language: str) -> list[SequenceJob]:
        files = sorted(root.glob("*/*_001.svg"), key=lambda p: p.name)
        factory = TargetSequenceFactory()
        return [SequenceJob(index=i, kind="svg", path=str(f), category=f.parent.name, episode_index=-1,
                            language=language,
                            steps=len(factory.from_svg(f, language, SvgWaypointSettings()).targets))
                for i, f in enumerate(files)]

    @staticmethod
    def published(dataset_dir: Path, category: str, episodes: int) -> list[SequenceJob]:
        reader = PublishedDatasetReader(dataset_dir, LIBERO, category)
        jobs = []
        for e in reader.episode_indices()[:episodes]:
            sequence = JobCatalog._published_sequence(reader, dataset_dir, e)
            jobs.append(SequenceJob(index=e, kind="published", path=str(dataset_dir), category=category,
                                    episode_index=e, language=sequence.language, steps=len(sequence.targets)))
        return jobs

    @staticmethod
    def sequence(job: SequenceJob) -> TargetSequence:
        if job.kind == "svg":
            return TargetSequenceFactory().from_svg(Path(job.path), job.language, SvgWaypointSettings())
        reader = PublishedDatasetReader(Path(job.path), LIBERO, job.category)
        return JobCatalog._published_sequence(reader, Path(job.path), job.episode_index)

    @staticmethod
    def _published_sequence(reader: PublishedDatasetReader, dataset_dir: Path, episode: int) -> TargetSequence:
        return TargetSequenceFactory().from_published(reader.load(episode), dataset_dir,
                                                      PublishedActionLayout.PAINTER_TARGET_8D)


class Worker:
    @staticmethod
    def run(config: WorkerConfig, jobs: list[SequenceJob], todo: "multiprocessing.Queue[int]") -> None:
        """Draws the jobs at the positions taken from `todo` until it yields -1."""
        t_start = time.perf_counter()
        cell = Workcell()
        rig = DrawingRig(cell, config.capacity, config.backend, config.tool)
        output = UR3CanonicalOutput(Path(config.part), config.language, config.backend,
                                    cell.brush if config.tool == "brush" else None)
        setup_s = time.perf_counter() - t_start
        episodes = steps = 0
        run_s = write_s = 0.0
        with open(config.log, "w") as log:
            while True:
                position = todo.get()
                if position < 0:
                    break
                job = jobs[position]
                sequence = JobCatalog.sequence(job)
                if sequence.language != config.language:
                    raise ValueError(f"sequence {job.index}: language {sequence.language!r}, file {config.language!r}")
                t0 = time.perf_counter()
                episode, metrics = rig.runner.run(sequence, job.index)
                t1 = time.perf_counter()
                output.add(episode)
                t2 = time.perf_counter()
                episodes += 1
                steps += episode.num_steps
                run_s += t1 - t0
                write_s += t2 - t1
                entry = EpisodeLog(index=job.index, category=job.category, steps=episode.num_steps, run_s=t1 - t0,
                                   write_s=t2 - t1, metrics=metrics)
                log.write(json.dumps(asdict(entry)) + "\n")
                log.flush()
                del episode
        output.close()
        rig.close()
        summary = WorkerSummary(rank=config.rank, pid=os.getpid(), episodes=episodes, steps=steps, setup_s=setup_s,
                                run_s=run_s, write_s=write_s, wall_s=time.perf_counter() - t_start,
                                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        Path(config.summary).write_text(json.dumps(asdict(summary), indent=2) + "\n")


class GpuSampler:
    """`nvidia-smi` every `GPU_SAMPLE_S`: device memory and the memory of the watched processes. Sets `violation` and
    terminates the processes when the GPU budget is broken."""

    def __init__(self, csv_path: Path) -> None:
        self._csv_path = csv_path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._processes: list[multiprocessing.Process] = []
        self.violation = ""
        self.peak_run_mib = 0
        self.peak_device_mib = 0
        self.min_free_mib = 1 << 30
        self.peak_per_pid: dict[int, int] = {}

    def start(self, processes: list[multiprocessing.Process]) -> None:
        """Watches `processes` and this process, which rendered the hold check."""
        self._processes = processes
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        with open(self._csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["unix_s", "device_used_mib", "device_total_mib", "run_used_mib", "run_processes",
                             "per_pid_mib"])
            while not self._stop.is_set():
                pids = {os.getpid(), *(p.pid for p in self._processes if p.pid is not None)}
                used, total, per_pid = GpuSampler.sample(pids)
                run = sum(per_pid.values())
                writer.writerow([f"{time.time():.3f}", used, total, run, len(per_pid), json.dumps(per_pid)])
                f.flush()
                self.peak_run_mib = max(self.peak_run_mib, run)
                self.peak_device_mib = max(self.peak_device_mib, used)
                self.min_free_mib = min(self.min_free_mib, total - used)
                for pid, mib in per_pid.items():
                    self.peak_per_pid[pid] = max(self.peak_per_pid.get(pid, 0), mib)
                if total - used < MIN_FREE_MIB or run > RUN_MAX_MIB:
                    self.violation = f"free {total - used} MiB (minimum {MIN_FREE_MIB}), run {run} MiB (maximum {RUN_MAX_MIB})"
                    for p in self._processes:
                        if p.is_alive():
                            p.terminate()
                    return
                self._stop.wait(GPU_SAMPLE_S)

    @staticmethod
    def sample(pids: set[int]) -> tuple[int, int, dict[int, int]]:
        """Device used and total MiB, and MiB per listed process of the `nvidia-smi` process table."""
        query = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True).stdout.split(",")
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout.splitlines()
        per_pid: dict[int, int] = {}
        in_table = False
        for line in table:
            in_table = in_table or "Processes:" in line
            parts = line.split()
            if in_table and len(parts) > 6 and parts[-1] == "|" and parts[-2].endswith("MiB") and parts[4].isdigit():
                pid = int(parts[4])
                if pid in pids:
                    per_pid[pid] = per_pid.get(pid, 0) + int(parts[-2][:-3])
        return int(query[0]), int(query[1]), per_pid


class HoldCheck:
    """Both arms hold the teleoperation home in the drawing scene: servo targets at home, grippers at the pen closure,
    starting at rest at home."""

    @staticmethod
    def run(cell: Workcell, backend: UR3BackendConfig, tool: str) -> HoldResult:
        rig = DrawingRig(cell, 1, backend, tool)
        home = np.concatenate([cell.layout.home_left, [0.0], cell.layout.home_right, [0.0]])
        arm_joints = np.r_[0:6, 7:13]
        rig.env.reset(cell.layout.home_right)
        start = rig.env.observe()
        closure = rig.env.command(cell.layout.home_right)[[6, 13]]
        series = []
        for _ in range(round(HOLD_SECONDS * CONTROL_FREQ)):
            rig.env.step(cell.layout.home_right)
            series.append(float(np.abs(rig.env.observe().joint_state[arm_joints] - home[arm_joints]).max()))
        end = rig.env.observe()
        error = np.abs(end.joint_state - home)
        rig.close()
        return HoldResult(seconds=HOLD_SECONDS, left_max_joint_error=float(error[0:6].max()),
                          right_max_joint_error=float(error[7:13].max()),
                          left_closure_error=float(abs(end.joint_state[6] - closure[0])),
                          right_closure_error=float(abs(end.joint_state[13] - closure[1])),
                          right_pinch_displacement=float(np.linalg.norm(end.eef_pos - start.eef_pos)),
                          right_pen_tip_displacement=float(np.linalg.norm(end.pen_tip_world - start.pen_tip_world)),
                          max_joint_error_per_step=series)


class Export:
    """BURGER's LeRobot export and `burger check` in the export environment."""

    @staticmethod
    def run(canonical: Path, out_dir: Path, name: str, episodes: int, obs_dir: Path) -> dict:
        t0 = time.perf_counter()
        with open(obs_dir / "export.log", "w") as log:
            subprocess.run([str(EXPORT_PYTHON), "-m", "burger.data.exporters.export", "--canonical", str(canonical),
                            "--format", "lerobot", "--out_dir", str(out_dir), "--lerobot_repo_name", name,
                            "--overwrite"], check=True, stdout=log, stderr=subprocess.STDOUT)
        export_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        check = subprocess.run([str(EXPORT_PYTHON), "-m", "burger", "check", "--canonical", str(canonical),
                                "--expected_episodes", str(episodes), "--lerobot", str(out_dir / name)],
                               check=True, capture_output=True, text=True)
        check_s = time.perf_counter() - t0
        (obs_dir / "check.json").write_text(check.stdout)
        report = json.loads(check.stdout)
        info = json.loads((out_dir / name / "meta/info.json").read_text())
        return dict(export_s=export_s, check_s=check_s, lerobot_readback=report["lerobot_readback"],
                    total_episodes=info["total_episodes"], total_frames=info["total_frames"], fps=info["fps"],
                    robot_type=info["robot_type"],
                    features={k: dict(dtype=v["dtype"], shape=v["shape"], names=v.get("names"))
                              for k, v in info["features"].items()},
                    bytes=DiskUsage.tree_bytes(out_dir / name))


class DiskUsage:
    @staticmethod
    def tree_bytes(root: Path) -> int:
        return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

    @staticmethod
    def episodes(canonical: Path, csv_path: Path) -> dict:
        """Stored bytes per episode (sum of its datasets' storage sizes), split into images and the rest."""
        rows = []
        with h5py.File(canonical, "r") as f:
            for name in sorted(f["episodes"], key=lambda s: int(s.split("_")[1])):
                g = f["episodes"][name]
                sizes: dict[str, int] = {}
                g.visititems(lambda key, obj: sizes.update({key: obj.id.get_storage_size()})
                             if isinstance(obj, h5py.Dataset) else None)
                images = sum(v for k, v in sizes.items() if k.endswith("_rgb"))
                rows.append(dict(episode=name, svg_index=int(g.attrs["svg_index"]), steps=int(g.attrs["num_steps"]),
                                 bytes=sum(sizes.values()), image_bytes=images, other_bytes=sum(sizes.values()) - images,
                                 raw_image_bytes=sum(int(np.prod(g[k].shape)) for k in sizes if k.endswith("_rgb"))))
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        total = np.array([r["bytes"] for r in rows], dtype=float)
        steps = np.array([r["steps"] for r in rows], dtype=float)
        raw = np.array([r["raw_image_bytes"] for r in rows], dtype=float)
        images = np.array([r["image_bytes"] for r in rows], dtype=float)
        return dict(file_bytes=canonical.stat().st_size, episode_bytes_sum=int(total.sum()),
                    bytes_per_episode=Stats.of(total), bytes_per_row=Stats.of(total / steps),
                    bytes_per_row_pooled=float(total.sum() / steps.sum()),
                    image_compression_ratio_pooled=float(raw.sum() / images.sum()))


class FrameStrips:
    @staticmethod
    def write(canonical: Path, categories: list[str], out_dir: Path) -> dict[str, list[int]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, list[int]] = {}
        with h5py.File(canonical, "r") as f:
            for name in f["episodes"]:
                g = f["episodes"][name]
                category = Path(json.loads(g.attrs["source"])["path"]).parent.name
                if category not in categories:
                    continue
                steps = int(g.attrs["num_steps"])
                rows = [round(k * (steps - 1) / (FRAME_POINTS - 1)) for k in range(FRAME_POINTS)]
                for key, label in (("obs/agentview_rgb", "cam_high"), ("obs/eye_in_hand_rgb", "wrist")):
                    strip = np.concatenate([g[key][r] for r in rows], axis=1)
                    Image.fromarray(strip).save(out_dir / f"{category}_{label}.png")
                written[category] = rows
        return written


class Stats:
    @staticmethod
    def of(values: np.ndarray) -> dict[str, float]:
        v = np.asarray(values, dtype=float)
        return dict(min=float(v.min()), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)),
                    max=float(v.max()), mean=float(v.mean()))


class EpisodeTable:
    @staticmethod
    def write(logs: list[dict], csv_path: Path) -> None:
        limit_names = [f.name for f in fields(LimitReport)]
        metric_names = [f.name for f in fields(EpisodeMetrics) if f.name != "limits"]
        with open(csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["index", "category", "steps", "run_s", "write_s", *metric_names,
                             *[f"limits_{n}" for n in limit_names]])
            for entry in sorted(logs, key=lambda e: e["index"]):
                m = entry["metrics"]
                writer.writerow([entry["index"], entry["category"], entry["steps"], entry["run_s"], entry["write_s"],
                                 *[m[n] for n in metric_names], *[m["limits"][n] for n in limit_names]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("svg", "published"))
    parser.add_argument("--svg-root", type=Path, default=SVG_ROOT)
    parser.add_argument("--language", default="draw the sketch", help="svg: instruction of every episode")
    parser.add_argument("--dataset-dir", type=Path, help="published: a painter-libero-single-v6/<category> directory")
    parser.add_argument("--category", help="published: the category of --dataset-dir")
    parser.add_argument("--episodes", type=int, help="published: the first N episode indices (default all)")
    parser.add_argument("--limit", type=int, help="draw only the first N sequences of the source order")
    parser.add_argument("--run", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tool", choices=TOOLS, default="pen")
    parser.add_argument("--obs-dir", type=Path, required=True)
    parser.add_argument("--cam-high-size", type=int, nargs=2, default=CAM_HIGH_SIZE, metavar=("H", "W"))
    parser.add_argument("--wrist-size", type=int, nargs=2, default=WRIST_SIZE, metavar=("H", "W"))
    parser.add_argument("--hold-check", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--frames", default="", help="comma-separated categories")
    args = parser.parse_args()
    if os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("set MUJOCO_GL=egl")
    for key in SINGLE_THREAD_ENV:
        os.environ[key] = "1"
    obs_dir = args.obs_dir.resolve()
    obs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = OUTPUT_ROOT / args.run
    canonical = run_dir / f"{args.name}.canonical.h5"
    parts_dir = run_dir / "parts" / args.name
    parts_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    if args.source == "svg":
        jobs = JobCatalog.svg(args.svg_root, args.language)
    else:
        if args.dataset_dir is None or args.category is None:
            raise SystemExit("published needs --dataset-dir and --category")
        jobs = JobCatalog.published(args.dataset_dir, args.category,
                                    args.episodes if args.episodes is not None else 1 << 30)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    languages = sorted({job.language for job in jobs})
    if len(languages) != 1:
        raise SystemExit(f"one language per canonical file, the sequences have {languages}")
    capacity = max(job.steps for job in jobs)
    cell = Workcell()
    backend = cell.backend_config((args.cam_high_size[0], args.cam_high_size[1]),
                                  (args.wrist_size[0], args.wrist_size[1]))
    catalog_s = time.perf_counter() - t_start

    hold = HoldCheck.run(cell, backend, args.tool) if args.hold_check else None
    if hold is not None:
        (obs_dir / "hold.json").write_text(json.dumps(asdict(hold), indent=2) + "\n")

    ctx = multiprocessing.get_context("spawn")
    todo = ctx.Queue()
    workers = min(args.workers, len(jobs))
    for position in sorted(range(len(jobs)), key=lambda k: -jobs[k].steps):
        todo.put(position)
    for _ in range(workers):
        todo.put(-1)
    configs = [WorkerConfig(rank=r, capacity=capacity, part=str(parts_dir / f"part_{r}.canonical.h5"),
                            log=str(obs_dir / f"worker_{r}.jsonl"), summary=str(obs_dir / f"worker_{r}.json"),
                            backend=backend, language=languages[0], tool=args.tool) for r in range(workers)]
    processes = [ctx.Process(target=Worker.run, args=(c, jobs, todo)) for c in configs]
    sampler = GpuSampler(obs_dir / "gpu_samples.csv")
    t_gen = time.perf_counter()
    for p in processes:
        p.start()
    sampler.start(processes)
    for p in processes:
        p.join()
    sampler.stop()
    generate_s = time.perf_counter() - t_gen
    if sampler.violation:
        raise SystemExit(f"GPU budget broken, workers stopped: {sampler.violation}")
    failed = [c.rank for c, p in zip(configs, processes) if p.exitcode != 0]
    if failed:
        raise SystemExit(f"workers {failed} failed")

    t0 = time.perf_counter()
    parts = [Path(c.part) for c in configs]
    merge_parts(parts, canonical, read_info(parts[0]), order_key="svg_index")
    validation = validate_file(canonical, require_painter=True)
    if validation["num_episodes"] != len(jobs):
        raise SystemExit(f"{validation['num_episodes']} episodes merged, {len(jobs)} sequences")
    for part in parts:
        part.unlink()
    parts_dir.rmdir()
    if not any(parts_dir.parent.iterdir()):
        parts_dir.parent.rmdir()
    merge_s = time.perf_counter() - t0

    logs = [json.loads(line) for c in configs for line in Path(c.log).read_text().splitlines()]
    EpisodeTable.write(logs, obs_dir / "episodes.csv")
    summaries = [json.loads(Path(c.summary).read_text()) for c in configs]
    disk = DiskUsage.episodes(canonical, obs_dir / "episode_bytes.csv")
    export = Export.run(canonical, run_dir / "lerobot", args.name, len(jobs), obs_dir) if args.export else None
    frames = FrameStrips.write(canonical, [c for c in args.frames.split(",") if c], obs_dir / "frames")
    total_steps = int(validation["total_steps"])
    run_s = np.array([e["run_s"] for e in logs])
    steps = np.array([e["steps"] for e in logs])
    summary = dict(
        source=args.source, tool=args.tool, canonical=str(canonical), language=languages[0], sequences=len(jobs),
        workers=workers,
        ink_capacity=capacity, validate_file=dict(num_episodes=int(validation["num_episodes"]),
                                                  total_steps=total_steps, cameras=validation["cameras"]),
        wall_s=dict(catalog=catalog_s, generate=generate_s, merge_and_validate=merge_s,
                    total=time.perf_counter() - t_start),
        steps_per_s=dict(run=total_steps / generate_s, per_episode_run_only=Stats.of(steps / run_s),
                         per_worker_run_only=[s["steps"] / s["run_s"] for s in summaries],
                         per_worker_wall=[s["steps"] / s["wall_s"] for s in summaries]),
        workers_detail=summaries,
        gpu=dict(peak_run_mib=sampler.peak_run_mib, peak_device_used_mib=sampler.peak_device_mib,
                 min_free_mib=sampler.min_free_mib,
                 peak_per_worker_mib={str(pid): mib for pid, mib in sampler.peak_per_pid.items()}),
        hold=asdict(hold) if hold is not None else None, disk=disk, export=export, frames=frames,
        backend_config=asdict(backend))
    (obs_dir / "generate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("validate_file", "wall_s", "steps_per_s", "gpu")}, indent=2))


if __name__ == "__main__":
    main()
