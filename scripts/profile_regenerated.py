"""Profiles the BURGER episodes regenerated from the 132 SVG samples and compares them with the published episodes.

Inputs:
- `data/generated/burger/<backend>/svg_samples/<backend>/svg_samples.canonical.h5` for maniskill and libero, read with
  `burger.data.canonical.iter_episodes`, and the run records of `scripts/regenerate_svg_samples.sh` in
  `runs/burger/regenerated/<backend>/` (generation_summary.json, gpu_samples.csv, time_generate.txt, check.json, disk_usage.tsv);
- the published `painter-libero-single-v6` and `maniskill/single` episodes of the 10 downloaded categories, read through
  `burger_repro` as in Phase 2, and `maniskill/single/manifest.json` for all 132 categories.

Frames: the painter frame of a regenerated episode is its robot-base frame; the base is `pen_tip_world[0] -
pen_tip_painter[0]`, as in BURGER's LeRobot exporter. A published state row holds the pen tip in the painter frame
shifted by `MANISKILL_ROBOT_BASE` (−0.615, 0, 0).

Observations (Phase 3):
1. Per backend: wall time and steps/s (`generation_summary.json`), GPU memory peak,
   `validate_file(require_painter=True)`, BURGER's LeRobot readback, disk usage, canonical keys and shapes.
2. Per regenerated episode: `EpisodeProfile` of `arrays/targets_world` in the painter frame; rows beyond the SVG
   waypoints; ink count (attribute, `obs/ink_count`, and the number of observed post-step pen-tip heights below the
   touch threshold); tip errors from the episode attributes and the after-step tracking error recomputed from
   `obs/pen_tip_painter`.
3. Per category: regenerated values against the published p5 / p50 / p95 and the fraction of published episodes at or
   below the regenerated value (10 categories); regenerated step count against the `maniskill/single` manifest mean
   trimmed length (132 categories).
4. LIBERO episode 0 of the 10 categories (the `<category>_001.svg` drawing) against the regenerated LIBERO episode of
   that SVG: targets row by row, observed pen tip, ink count, tracking error.
5. Ink dots rebuilt from `obs/pen_tip_world` at the rows where `obs/ink_count` increases, against the LIBERO
   `arrays/ink_dots_xyz`.
6. First and last `agentview_rgb` and `eye_in_hand_rgb` frames of 5 categories per backend, as PNG.

Usage: .venv/bin/python scripts/profile_regenerated.py [--generated data/generated/burger] [--data data/burger_hf]
                                                        [--out runs/burger/regenerated] [--backends maniskill libero]
"""

import argparse
import csv
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from burger.data import canonical as C
from burger.data.exporters.writers import MANISKILL_ROBOT_BASE
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD
from PIL import Image

from burger_repro.episode_profile import EpisodeProfile, EpisodeProfiler
from burger_repro.published_dataset import PublishedDatasetReader, PublishedEpisode
from burger_repro.target_sequence import (
    MANISKILL_TERMINAL_ROWS,
    PublishedActionLayout,
    TargetSequence,
    TargetSequenceFactory,
    TargetSource,
)

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
BACKENDS: tuple[str, ...] = ("maniskill", "libero")
OBJECT_NAME: str = "svg_samples"
LIBERO: str = "painter-libero-single-v6"
MANISKILL: str = "maniskill/single"
COLLECTIONS: tuple[str, ...] = (LIBERO, MANISKILL)
REAL_TASKS: str = "painter-real/real_10class_100/meta/tasks.jsonl"
SVG_COUNT: int = 132
SUMMARY_PERCENTILES: tuple[float, ...] = (0.0, 5.0, 50.0, 95.0, 100.0)
PUBLISHED_PERCENTILES: tuple[float, ...] = (5.0, 50.0, 95.0)
FRAME_CATEGORIES: tuple[str, ...] = ("alarm_clock", "bicycle", "butterfly", "guitar", "train")
FRAME_SCALE: int = 3  # nearest-neighbour upscaling of the 128 x 128 frames in the PNG montage
FRAME_GAP: int = 4  # px between montage panels
SVG_NAME: re.Pattern[str] = re.compile(r"(?P<category>.+)_(?P<number>\d{3})")
# Fields compared per category with the published episodes (`RegeneratedEpisode` / `PublishedMeasure` names).
COMPARED_FIELDS: tuple[str, ...] = (
    "steps", "pen_down_fraction", "step_length_p50", "step_length_p95", "step_length_max", "pen_down_xy_min_x",
    "pen_down_xy_min_y", "pen_down_xy_max_x", "pen_down_xy_max_y", "ink_rows_below_threshold",
    "tracking_error_mean", "tracking_error_p95")


@dataclass(frozen=True)
class RegeneratedEpisode:
    backend: str
    svg_index: int
    category: str
    svg_file: str
    steps: int  # rows of arrays/targets_world
    svg_steps: int  # rows of arrays/waypoints_painter
    waypoints_max_abs_diff: float  # max |targets_painter[:svg_steps] - waypoints_painter|, m
    last_row_minus_last_waypoint: float  # |targets_painter[-1] - waypoints_painter[-1]|, m
    pen_down_fraction: float
    z_levels: str  # EpisodeProfile.z_levels, ";"-joined, m
    step_length_p50: float
    step_length_p95: float
    step_length_max: float
    pen_down_xy_min_x: float
    pen_down_xy_min_y: float
    pen_down_xy_max_x: float
    pen_down_xy_max_y: float
    start_z: float
    end_z: float
    ink_count: int  # attribute
    ink_count_obs_last: int  # obs/ink_count[-1]: dots placed before the last recorded row
    ink_count_max_increment: int  # max of diff(obs/ink_count)
    ink_rows_below_threshold: int  # rows t >= 1 with pen_tip_painter z < TOUCH_Z_THRESHOLD
    ink_rows_mismatch: int  # rows t >= 1 where (ink_count increases) != (pen tip below the threshold)
    tip_error_mean: float  # attribute, m
    tip_error_p95: float  # attribute, m
    tip_error_max: float  # attribute, m; NaN when the backend does not record it
    tip_error_pen_down_mean: float  # attribute, m; NaN when the backend does not record it
    ink_coverage: float  # attribute; NaN when the backend does not record it
    tracking_error_mean: float  # |pen_tip_painter[t + 1] - targets_painter[t]|, t < T - 1, m
    tracking_error_p95: float
    first_tip_x: float  # pen_tip_painter[0], m
    first_tip_y: float
    first_tip_z: float
    ink_dots_rebuilt_max_abs_diff_xy: float  # LIBERO: rebuilt dots against arrays/ink_dots_xyz; NaN otherwise
    ink_dots_not_rebuilt: int  # dots placed after the last recorded row


@dataclass(frozen=True)
class PublishedMeasure:
    collection: str
    category: str
    episode_index: int
    steps: int  # target-sequence rows (trimmed for maniskill/single)
    pen_down_fraction: float
    step_length_p50: float
    step_length_p95: float
    step_length_max: float
    pen_down_xy_min_x: float
    pen_down_xy_min_y: float
    pen_down_xy_max_x: float
    pen_down_xy_max_y: float
    ink_rows_below_threshold: int  # state rows 1 .. min(steps, T - 1) with z < TOUCH_Z_THRESHOLD
    tracking_error_mean: float  # |state[t + 1] - base - target[t]| over target rows with a next state, m
    tracking_error_p95: float


@dataclass(frozen=True)
class CategoryComparison:
    category: str
    backend: str
    collection: str
    field: str
    regenerated: float
    published_episodes: int
    published_p5: float
    published_p50: float
    published_p95: float
    published_fraction_at_or_below: float


@dataclass(frozen=True)
class EpisodeZeroComparison:
    category: str
    svg_index: int
    regenerated_steps: int
    published_steps: int
    published_extra_rows: int
    target_rows_equal_float32: int  # regenerated targets_painter against published action[:T, :3]
    target_max_abs_diff: float  # m
    waypoint_rows_equal_float32: int  # regenerated arrays/waypoints_painter against published action[:T, :3]
    tip_first_row_distance: float  # |exported state - published state| at row 0, m
    tip_distance_mean: float  # over the regenerated rows, m
    tip_distance_p95: float
    tip_distance_max: float
    tip_rows_equal_float32: int
    regenerated_ink_count: int
    regenerated_ink_rows_below_threshold: int
    published_ink_rows_below_threshold: int  # state rows 1 .. T - 1 of the regenerated length
    published_ink_rows_below_threshold_all: int  # state rows 1 .. T_published - 1
    regenerated_tracking_error_mean: float
    published_tracking_error_mean: float  # first regenerated-length rows
    regenerated_tracking_error_p95: float
    published_tracking_error_p95: float


class Percentiles:
    @staticmethod
    def of(values: np.ndarray, qs: tuple[float, ...]) -> list[float]:
        return [float(v) for v in np.percentile(values, qs)]


class SvgName:
    @staticmethod
    def category(svg_file: str) -> str:
        match = SVG_NAME.fullmatch(Path(svg_file).stem)
        if match is None:
            raise ValueError(f"{svg_file}: name is not <category>_<NNN>.svg")
        return match.group("category")


class TrackingError:
    """After-step error: the observed pen tip of row t + 1 against the target of row t."""

    @staticmethod
    def after_step(tip_painter: np.ndarray, targets_painter: np.ndarray) -> np.ndarray:
        rows = min(len(targets_painter), len(tip_painter) - 1)
        return np.linalg.norm(tip_painter[1:rows + 1] - targets_painter[:rows], axis=1)


class InkRows:
    @staticmethod
    def below_threshold(tip_z: np.ndarray) -> np.ndarray:
        """Rows t >= 1 whose observed pen tip (after step t - 1) is below the touch threshold."""
        return tip_z[1:] < TOUCH_Z_THRESHOLD

    @staticmethod
    def rebuilt_dots(tip_world: np.ndarray, ink_count: np.ndarray) -> np.ndarray:
        """Pen-tip positions of the rows where obs/ink_count increases: the dot placed after the previous step."""
        return tip_world[1:][np.diff(ink_count) > 0]


class RegeneratedEpisodeReader:
    def __init__(self, backend: str, language: str) -> None:
        self._backend = backend
        self._language = language
        self._profiler = EpisodeProfiler()

    def read(self, episode: C.Episode) -> RegeneratedEpisode:
        meta = episode.meta
        tip_painter = np.asarray(episode.obs["pen_tip_painter"], dtype=np.float64)
        tip_world = np.asarray(episode.obs["pen_tip_world"], dtype=np.float64)
        base = tip_world[0] - tip_painter[0]
        targets = np.asarray(episode.arrays["targets_world"], dtype=np.float64) - base
        waypoints = np.asarray(episode.arrays["waypoints_painter"], dtype=np.float64)
        svg_file = str(meta["svg_file"])
        source = TargetSource(kind="svg", path=svg_file, episode_index=-1, trimmed_rows=0)
        profile = self._profiler.profile(TargetSequence(targets=targets, language=self._language, source=source))
        ink_obs = np.asarray(episode.obs["ink_count"], dtype=np.int64)
        increments = np.diff(ink_obs)
        below = InkRows.below_threshold(tip_painter[:, 2])
        tracking = TrackingError.after_step(tip_painter, targets)
        rebuilt = InkRows.rebuilt_dots(tip_world, ink_obs)
        dots_diff = float("nan")
        if "ink_dots_xyz" in episode.arrays:
            dots = np.asarray(episode.arrays["ink_dots_xyz"], dtype=np.float64)
            dots_diff = float(np.abs(dots[:len(rebuilt), :2] - rebuilt[:, :2]).max()) if len(rebuilt) else 0.0
        if self._backend == "maniskill":
            tip_mean, tip_p95 = meta["tip_error_after_step_mean_m"], meta["tip_error_after_step_p95_m"]
        else:
            tip_mean, tip_p95 = meta["tip_error_mean_m"], meta["tip_error_p95_m"]
        return RegeneratedEpisode(
            backend=self._backend, svg_index=int(meta["svg_index"]), category=SvgName.category(svg_file),
            svg_file=svg_file, steps=profile.steps, svg_steps=len(waypoints),
            waypoints_max_abs_diff=float(np.abs(targets[:len(waypoints)] - waypoints).max()),
            last_row_minus_last_waypoint=float(np.linalg.norm(targets[-1] - waypoints[-1])),
            pen_down_fraction=profile.pen_down_fraction, z_levels=";".join(f"{z:.4f}" for z in profile.z_levels),
            step_length_p50=profile.step_length_p50, step_length_p95=profile.step_length_p95,
            step_length_max=profile.step_length_max, pen_down_xy_min_x=profile.pen_down_xy_min[0],
            pen_down_xy_min_y=profile.pen_down_xy_min[1], pen_down_xy_max_x=profile.pen_down_xy_max[0],
            pen_down_xy_max_y=profile.pen_down_xy_max[1], start_z=profile.start[2], end_z=profile.end[2],
            ink_count=int(meta["ink_count"]), ink_count_obs_last=int(ink_obs[-1]),
            ink_count_max_increment=int(increments.max()) if len(increments) else 0,
            ink_rows_below_threshold=int(below.sum()), ink_rows_mismatch=int(((increments > 0) != below).sum()),
            tip_error_mean=float(tip_mean), tip_error_p95=float(tip_p95),
            tip_error_max=float(meta.get("tip_error_max_m", float("nan"))),
            tip_error_pen_down_mean=float(meta.get("tip_error_pen_down_mean_m", float("nan"))),
            ink_coverage=float(meta.get("ink_coverage", float("nan"))),
            tracking_error_mean=float(tracking.mean()), tracking_error_p95=float(np.percentile(tracking, 95)),
            first_tip_x=float(tip_painter[0, 0]), first_tip_y=float(tip_painter[0, 1]), first_tip_z=float(tip_painter[0, 2]),
            ink_dots_rebuilt_max_abs_diff_xy=dots_diff, ink_dots_not_rebuilt=int(meta["ink_count"]) - int(ink_obs[-1]))


class PublishedMeasurer:
    def __init__(self) -> None:
        self._factory = TargetSequenceFactory()
        self._profiler = EpisodeProfiler()

    @staticmethod
    def tip_painter(episode: PublishedEpisode) -> np.ndarray:
        return episode.state[:, :3] - MANISKILL_ROBOT_BASE

    def measure(self, episode: PublishedEpisode, dataset_dir: Path) -> PublishedMeasure | None:
        layout = PublishedActionLayout.for_collection(episode.collection)
        try:
            sequence = self._factory.from_published(episode, dataset_dir, layout)
        except ValueError:
            if episode.collection != MANISKILL:
                raise
            return None  # maniskill/single episode without the exact hold row (Phase 2: 153 of 1,086)
        profile: EpisodeProfile = self._profiler.profile(sequence)
        tip = self.tip_painter(episode)
        rows = min(len(sequence.targets), len(tip) - 1)
        tracking = TrackingError.after_step(tip, sequence.targets)
        return PublishedMeasure(
            collection=episode.collection, category=episode.category, episode_index=episode.episode_index,
            steps=profile.steps, pen_down_fraction=profile.pen_down_fraction,
            step_length_p50=profile.step_length_p50, step_length_p95=profile.step_length_p95,
            step_length_max=profile.step_length_max, pen_down_xy_min_x=profile.pen_down_xy_min[0],
            pen_down_xy_min_y=profile.pen_down_xy_min[1], pen_down_xy_max_x=profile.pen_down_xy_max[0],
            pen_down_xy_max_y=profile.pen_down_xy_max[1],
            ink_rows_below_threshold=int((tip[1:rows + 1, 2] < TOUCH_Z_THRESHOLD).sum()),
            tracking_error_mean=float(tracking.mean()), tracking_error_p95=float(np.percentile(tracking, 95)))


class EpisodeZeroComparer:
    """Regenerated LIBERO episode of `<category>_001.svg` against published LIBERO episode 0, in float32."""

    @staticmethod
    def compare(regenerated: RegeneratedEpisode, episode: C.Episode, published: PublishedEpisode) -> EpisodeZeroComparison:
        tip_painter = np.asarray(episode.obs["pen_tip_painter"], dtype=np.float64)
        base = np.asarray(episode.obs["pen_tip_world"], dtype=np.float64)[0] - tip_painter[0]
        targets = np.asarray(episode.arrays["targets_world"], dtype=np.float64) - base
        waypoints = np.asarray(episode.arrays["waypoints_painter"], dtype=np.float64)
        steps = len(targets)
        published_targets = published.action[:steps, :3].astype(np.float32)
        exported_state = (tip_painter + MANISKILL_ROBOT_BASE).astype(np.float32)
        published_state = published.state[:steps, :3].astype(np.float32)
        tip_distance = np.linalg.norm(exported_state.astype(np.float64) - published_state.astype(np.float64), axis=1)
        published_tip = PublishedMeasurer.tip_painter(published)
        published_tracking = TrackingError.after_step(published_tip[:steps], published.action[:steps, :3])
        return EpisodeZeroComparison(
            category=regenerated.category, svg_index=regenerated.svg_index, regenerated_steps=steps,
            published_steps=len(published.action), published_extra_rows=len(published.action) - steps,
            target_rows_equal_float32=int(np.all(targets.astype(np.float32) == published_targets, axis=1).sum()),
            target_max_abs_diff=float(np.abs(targets - published.action[:steps, :3]).max()),
            waypoint_rows_equal_float32=int(np.all(waypoints.astype(np.float32) == published_targets, axis=1).sum()),
            tip_first_row_distance=float(tip_distance[0]), tip_distance_mean=float(tip_distance.mean()),
            tip_distance_p95=float(np.percentile(tip_distance, 95)), tip_distance_max=float(tip_distance.max()),
            tip_rows_equal_float32=int(np.all(exported_state == published_state, axis=1).sum()),
            regenerated_ink_count=regenerated.ink_count,
            regenerated_ink_rows_below_threshold=regenerated.ink_rows_below_threshold,
            published_ink_rows_below_threshold=int((published_tip[1:steps, 2] < TOUCH_Z_THRESHOLD).sum()),
            published_ink_rows_below_threshold_all=int((published_tip[1:, 2] < TOUCH_Z_THRESHOLD).sum()),
            regenerated_tracking_error_mean=regenerated.tracking_error_mean,
            published_tracking_error_mean=float(published_tracking.mean()),
            regenerated_tracking_error_p95=regenerated.tracking_error_p95,
            published_tracking_error_p95=float(np.percentile(published_tracking, 95)))


class FrameMontage:
    """First and last agentview and wrist frames side by side: [agent first | agent last | wrist first | wrist last]."""

    @staticmethod
    def write(episode: C.Episode, path: Path) -> list[str]:
        panels = [episode.obs[key][index] for key in C.IMAGE_KEYS if key in episode.obs for index in (0, -1)]
        scaled = [np.kron(p, np.ones((FRAME_SCALE, FRAME_SCALE, 1), dtype=np.uint8)) for p in panels]
        height = max(p.shape[0] for p in scaled)
        width = sum(p.shape[1] for p in scaled) + FRAME_GAP * (len(scaled) - 1)
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        x = 0
        for p in scaled:
            canvas[:p.shape[0], x:x + p.shape[1]] = p
            x += p.shape[1] + FRAME_GAP
        Image.fromarray(canvas).save(path)
        return [f"{key}[{index}]" for key in C.IMAGE_KEYS if key in episode.obs for index in (0, -1)]


class RunRecord:
    """Measurements written by scripts/regenerate_svg_samples.sh for one backend."""

    @staticmethod
    def gpu(path: Path) -> dict[str, float]:
        rows = list(csv.DictReader(path.open()))
        device = np.array([float(r["device_used_mib"]) for r in rows])
        run = np.array([float(r["run_used_mib"]) for r in rows])
        total = float(rows[0]["device_total_mib"])
        return dict(samples=len(rows), seconds=float(rows[-1]["unix_s"]) - float(rows[0]["unix_s"]),
                    run_peak_mib=float(run.max()), run_p50_mib=float(np.median(run)),
                    device_first_mib=float(device[0]), device_peak_mib=float(device.max()),
                    device_min_free_mib=float(total - device.max()), device_total_mib=total)

    @staticmethod
    def gnu_time(path: Path) -> dict[str, str]:
        out = {}
        for line in path.read_text().splitlines():
            key, _, value = line.strip().rpartition(": ")
            if key in ("Elapsed (wall clock) time (h:mm:ss or m:ss)", "Maximum resident set size (kbytes)",
                       "Percent of CPU this job got", "Exit status"):
                out[key] = value
        return out

    @staticmethod
    def disk(path: Path) -> dict[str, int]:
        out = {}
        for line in path.read_text().splitlines():
            size, name = line.split("\t")
            out[name] = int(size)
        return out

    @staticmethod
    def check(path: Path) -> dict[str, object]:
        report = json.loads(path.read_text())
        return dict(num_episodes=report["num_episodes"], total_steps=report["total_steps"],
                    cameras=report["cameras"], lerobot_readback=report.get("lerobot_readback", ""),
                    lerobot_num_episodes=report.get("export_metadata", {}).get("num_episodes"),
                    lerobot_total_steps=report.get("export_metadata", {}).get("total_steps"),
                    lerobot_write_time_s=report.get("export_metadata", {}).get("write_time_s"))


class CanonicalLayout:
    @staticmethod
    def of(episode: C.Episode) -> dict[str, object]:
        def describe(arrays: dict[str, np.ndarray]) -> dict[str, list[object]]:
            return {k: [list(np.asarray(v).shape), str(np.asarray(v).dtype)] for k, v in sorted(arrays.items())}
        return dict(obs=describe(episode.obs), actions=[list(episode.actions.shape), str(episode.actions.dtype)],
                    arrays=describe(episode.arrays), attributes=sorted(episode.meta))


class CsvTable:
    @staticmethod
    def write(path: Path, rows: list[object]) -> None:
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([f.name for f in fields(rows[0])])
            for row in rows:
                writer.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in asdict(row).values()])


class Summary:
    @staticmethod
    def numeric(rows: list[RegeneratedEpisode]) -> dict[str, list[float]]:
        out = {}
        for f in fields(RegeneratedEpisode):
            values = np.array([getattr(r, f.name) for r in rows])
            if values.dtype.kind in "if" and f.name != "svg_index" and not np.isnan(values.astype(float)).all():
                out[f.name] = Percentiles.of(values.astype(float), SUMMARY_PERCENTILES)
        return out

    @staticmethod
    def categorical(rows: list[RegeneratedEpisode]) -> dict[str, list[list[object]]]:
        return dict(
            z_levels=[[k, v] for k, v in Counter(r.z_levels for r in rows).most_common()],
            start_z=[[k, v] for k, v in Counter(round(r.start_z, 4) for r in rows).most_common()],
            end_z=[[k, v] for k, v in Counter(round(r.end_z, 4) for r in rows).most_common()],
            extra_rows=[[k, v] for k, v in Counter(r.steps - r.svg_steps for r in rows).most_common()],
            ink_count_minus_obs_last=[[k, v] for k, v in Counter(r.ink_dots_not_rebuilt for r in rows).most_common()],
            ink_rows_mismatch=[[k, v] for k, v in Counter(r.ink_rows_mismatch for r in rows).most_common()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generated", type=Path, default=REPOSITORY_ROOT / "data/generated/burger")
    parser.add_argument("--data", type=Path, default=REPOSITORY_ROOT / "data/burger_hf")
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs/burger/regenerated")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    args = parser.parse_args()
    t0 = time.time()
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    categories = [json.loads(line)["task"] for line in (args.data / REAL_TASKS).read_text().splitlines()]
    categories = [re.sub(r"^(a|an) ", "", t).replace(" ", "_") for t in categories]

    # Published episodes of the 10 categories.
    measurer = PublishedMeasurer()
    published: list[PublishedMeasure] = []
    episode_zero: dict[str, PublishedEpisode] = {}
    for collection in COLLECTIONS:
        for category in categories:
            directory = args.data / collection / category
            reader = PublishedDatasetReader(directory, collection, category)
            for index in reader.episode_indices():
                episode = reader.load(index)
                if collection == LIBERO and index == 0:
                    episode_zero[category] = episode
                measure = measurer.measure(episode, directory)
                if measure is not None:
                    published.append(measure)
    manifest = json.loads((args.data / MANISKILL / "manifest.json").read_text())
    manifest_trimmed = {d["path"].split("/")[-1]: d["frames"] / d["episodes"] - MANISKILL_TERMINAL_ROWS
                        for d in manifest["datasets"]}

    # Regenerated episodes.
    runs: dict[str, dict[str, object]] = {}
    regenerated: list[RegeneratedEpisode] = []
    episode_zero_rows: list[EpisodeZeroComparison] = []
    frames: list[dict[str, object]] = []
    for backend in args.backends:
        canonical = args.generated / backend / OBJECT_NAME / backend / f"{OBJECT_NAME}.canonical.h5"
        record_dir = args.out / backend
        t_validate = time.time()
        validated = C.validate_file(canonical, require_painter=True)
        validate_s = time.time() - t_validate
        info = C.read_info(canonical)
        reader = RegeneratedEpisodeReader(backend, info.language)
        layout: dict[str, object] = {}
        for name, episode in C.iter_episodes(canonical):
            row = reader.read(episode)
            if not layout:
                layout = CanonicalLayout.of(episode)
            regenerated.append(row)
            if backend == "libero" and row.category in episode_zero:
                episode_zero_rows.append(EpisodeZeroComparer.compare(row, episode, episode_zero[row.category]))
            if row.category in FRAME_CATEGORIES:
                path = frames_dir / f"{backend}_{row.category}.png"
                panels = FrameMontage.write(episode, path)
                frames.append(dict(backend=backend, category=row.category, episode=name, steps=row.steps,
                                   path=str(path.relative_to(args.out)), panels=panels))
        rows = [r for r in regenerated if r.backend == backend]
        runs[backend] = dict(
            canonical=str(canonical), canonical_bytes=canonical.stat().st_size,
            validate_file=dict(validated, wall_s=round(validate_s, 1)), language=info.language, robot=info.robot,
            control_freq=info.control_freq, action_space=info.action_space,
            generation=json.loads((record_dir / "generation_summary.json").read_text()),
            gpu=RunRecord.gpu(record_dir / "gpu_samples.csv"),
            gnu_time_generate=RunRecord.gnu_time(record_dir / "time_generate.txt"),
            check=RunRecord.check(record_dir / "check.json"), disk_bytes=RunRecord.disk(record_dir / "disk_usage.tsv"),
            canonical_layout_ep_0=layout, summary=Summary.numeric(rows), categorical=Summary.categorical(rows),
            svg_index_in_order=[r.svg_index for r in rows] == list(range(SVG_COUNT)))
        for key in ("steps_per_episode", "config"):
            runs[backend]["generation"].pop(key, None)

    # svg_index <-> category, identical across backends.
    index_maps = {b: [(r.svg_index, r.category) for r in regenerated if r.backend == b] for b in args.backends}
    if any(index_maps[b] != index_maps[args.backends[0]] for b in args.backends):
        raise ValueError("svg_index -> category differs between the backends")

    # Per-category comparison (10 categories).
    comparisons: list[CategoryComparison] = []
    for row in regenerated:
        if row.category not in categories:
            continue
        for collection in COLLECTIONS:
            pool = [p for p in published if p.collection == collection and p.category == row.category]
            for name in COMPARED_FIELDS:
                values = np.array([getattr(p, name) for p in pool], dtype=float)
                value = float(getattr(row, name))
                p5, p50, p95 = Percentiles.of(values, PUBLISHED_PERCENTILES)
                comparisons.append(CategoryComparison(
                    category=row.category, backend=row.backend, collection=collection, field=name, regenerated=value,
                    published_episodes=len(values), published_p5=p5, published_p50=p50, published_p95=p95,
                    published_fraction_at_or_below=float((values <= value).mean())))

    # Steps against the maniskill/single manifest (132 categories).
    manifest_ratio = {}
    for backend in args.backends:
        rows = [r for r in regenerated if r.backend == backend]
        manifest_ratio[backend] = dict(
            steps=Percentiles.of(np.array([r.steps / manifest_trimmed[r.category] for r in rows]), SUMMARY_PERCENTILES),
            svg_steps=Percentiles.of(np.array([r.svg_steps / manifest_trimmed[r.category] for r in rows]),
                                     SUMMARY_PERCENTILES))

    # Published per-category summaries.
    published_summary: dict[str, dict[str, dict[str, list[float]]]] = {}
    for collection in COLLECTIONS:
        published_summary[collection] = {}
        for category in categories:
            pool = [p for p in published if p.collection == collection and p.category == category]
            published_summary[collection][category] = {
                name: Percentiles.of(np.array([getattr(p, name) for p in pool], dtype=float), PUBLISHED_PERCENTILES)
                for name in COMPARED_FIELDS}
            published_summary[collection][category]["episodes"] = [float(len(pool))]

    # Outputs.
    CsvTable.write(args.out / "regenerated_episodes.csv", regenerated)
    CsvTable.write(args.out / "published_measures.csv", published)
    CsvTable.write(args.out / "category_comparison.csv", comparisons)
    CsvTable.write(args.out / "libero_episode0_comparison.csv", episode_zero_rows)
    with (args.out / "svg_index.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["svg_index", "category", *[f"svg_file_{b}" for b in args.backends]])
        for index, category in index_maps[args.backends[0]]:
            files = {r.backend: r.svg_file for r in regenerated if r.svg_index == index}
            writer.writerow([index, category, *[files[b] for b in args.backends]])
    report = dict(
        categories=categories, runs=runs, manifest_ratio=manifest_ratio, published_summary=published_summary,
        published_episodes={c: sum(p.collection == c for p in published) for c in COLLECTIONS},
        libero_episode0=[asdict(r) for r in episode_zero_rows], frames=frames, wall_s=round(time.time() - t0, 1))
    (args.out / "profile_regenerated.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(dict(
        validate_file={b: runs[b]["validate_file"] for b in args.backends},
        gpu_run_peak_mib={b: runs[b]["gpu"]["run_peak_mib"] for b in args.backends},
        episodes={b: sum(r.backend == b for r in regenerated) for b in args.backends},
        published_episodes=report["published_episodes"], wall_s=report["wall_s"]), indent=1))


if __name__ == "__main__":
    main()
