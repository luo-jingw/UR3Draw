"""Pencil sketches of target images: targets x optimisation choices at one planner setting -> pencil canonical
episodes, one target each.

Settings of a run:
- planner (`--planner`): `loop` (the default, `LoopPlanner`, `docs/sketch_planning.md` → Loop planner) with
  `LoopSettings.default()` and the steps `--steps`, the first and last line spacing `--spacing-max`, `--spacing-min`
  (m), the contours' XDoG threshold `--edge-epsilon`, the budget `--max-strokes` (its default when not given),
  `--max-mark-diameter`, and the motion: row sample spacing along a stroke `--spacing`, row step in the air
  `--travel-step` and of the plunge and rise `--press-step` (m) and the depth lead `--depth-lead` (rows; each the
  planner's own `LoopSettings` motion when not given), `--follow-base on|off` (`GlideSettings.follow_base`: the round
  pencil's yaw turns with the arm's base; the planner's when not given) and the stop rule `--min-gain` (darkness,
  `LoopSettings.min_gain`: a hatched area whose group lowered the step's deficit by less takes no more lines; 0.01
  by default, 0 turns it off); or `level` (`SketchPlanner`), described next.
- level planner: `SketchSettings.default()` with the first `--levels` tone thresholds and the hatch layers of those levels,
  every layer spacing `--layer-spacing` (m), the stroke budget `--max-strokes`, `--max-mark-diameter` (m), the
  spread of the hatch line gaps `--gap-spread` (`Hatching`), the layers' turns `--turns` (degrees, comma-separated),
  the direction zones `--direction-sigma` (m), `--direction-min-weight` (mm), `--direction-bin` (degrees),
  `--background-deg` and `--min-zone-area` (m^2) (`HatchDirections`), and the row sample spacing along a stroke
  `--spacing` (the level planner's when not given; `--travel-step` and `--press-step` apply to the loop planner only)
  (m, `MotionSettings.spacing`); the defaults are those of
  `SketchSettings.default()`. The planner refuses a pencil mark (2 `tip_radius`) above `--max-mark-diameter` and a
  layer spacing below `min_spacing_factor` (2) times the mark (`SketchPlanner`).
- grade set `--grade-set` (`GRADE_SETS`, `GradeSet`): the plain pencil, the grades, their layer tables and the table
  the loop planner is calibrated on. `default`: today's pencils, `configs/pencil.json`, `configs/pencil_grades.json`,
  `configs/pencil_layers.json`, calibrated on `LayerTable.reference()`; `reference`: the JIS-fitted pencils,
  `configs/pencil_reference.json` (the reference HB), `configs/pencil_grades_reference.json`,
  `configs/pencil_layers_reference.json`, calibrated on its HB table (`LoopSettings.layer_tables`,
  `LoopSettings.calibration`). The level planner is calibrated on today's pencil and refuses a set other than
  `default`.
- pencil: the grade set's plain pencil with `--tip-radius` (m), `--holder-stiffness` (N/m) and `--wear-model
  graphite|archard` (`PencilConfig.wear_model`, how worn tips grow) when given; the canonical file's `generation`
  attribute records the pencil used.
- forces (loop planner, `--force-rule`): `scaled` (the default) scales the planner's forces for the grade set's
  calibration table (`ForceRule.scaled` with today's table as the anchor; the default set keeps its forces), `fixed`
  keeps the forces of `LoopSettings.default()` with any set.
- pencil setup (`PencilSetup`): `--grades` (loop planner; the first is held at the start), `--wear on|off`,
  `--stations on|off` (on by default with grades or sharpening) and `--sharpen-radius` (m, loop planner), with the
  grades of the grade set. `--sharpen-shortening` (m) replaces every grade's `sharpen_shortening` when given.
- arm: `--command-delay` (control steps, default 0) delays every joint command of the arm (`UR3DrawingEnv`): the
  command of step t becomes the servo setpoint at step t + d; the canonical file's `backend_config` records it.
- sensing (`docs/force_sensor.md`): `--force-loop on|off` (default `on`) closes the arm's press depth on the wrist
  force sensor (`ForceLoop`, `ForceLoopSettings()` defaults); `--length-known on|off` (default `off`): with `off` the
  controller keeps the configured pencil length after a sharpening (`PencilSetup.length_known`); `--paper-offset` (m,
  default 0) makes the scene's paper that much thicker than the controller assumes (`Workcell.paper_offset`: the
  arm, the replays and the camera see the thicker paper, the planners and IK the assumed one).
- optimisation, per job: `--optimize off` (the default: rule-based strokes, `docs/sketch_level_planner.md` → Chosen
  defaults), `on` or `off,on`. `on` draws the strokes of `StrokeOptimizer` with
  `OptimizerSettings.default()`, its `min_gap` set to the planner's minimum gap (`min_spacing_factor` x mark
  diameter) and its `builder_force` to the planner's force.
Jobs: the targets of `--target-set` (`TargetSet`, `data/sketch_targets/<set>/`; `--targets` selects names) in set
order, each with every optimisation choice in the order given; the episode index is the job's position. The drawing
box is `--size` (m) at the canvas centre.

Per job, in one process: `SketchEpisodeFactory.make` (`ur3_draw/sketch_planning/sketch_episode.py`): plan, optional
optimisation, rows, ideal-tracking replay on the pencil's `PencilInk`, and without `--replay-only` the arm episode on
the pencil `DrawingRig` with `arrays/paper_tone`, `press_depth`, `press_depth_planned`, `stroke_index`,
`target_image` and the attributes `target`, `placement`, `sketch_settings`, `optimizer_settings`, `blurred_scores`
and `replay_scores`. With `--replay-only` the arm is not run and no canonical file is written.

Measures, one `episodes.jsonl` line per job (`SketchLog`):
- strokes: count, contours, hatch strokes, spacing scale, dropped contours, drawn lengths, hatch stroke length
  percentiles, mean hatch force (rule-based strokes: the planner's force), largest planned depth;
- rows: all, in the air (planned depth 0);
- tone of the replay and of the arm on the drawing box (`ToneSummary`): the soft IoU (`ToneOverlap`, the drawing
  blurred at each of `OVERLAP_SIGMAS`, percentiles `OVERLAP_PCT`), the missing and excess shares of the residual at
  the first of them (`SHARE_THRESHOLD`), the dark-interior detail r and gain (`DarkDetail`, `DARK`); `BlurredTone`
  scores at `SIGMAS` against the
  target resampled to the box, drawn mean darkness, coverage (share of box pixels darker than `COVERED`) and the
  light-ink share: the share of the drawn darkness (sum over pixels) on pixels where the target blurred at
  `LIGHT_SIGMA` is below `LIGHT_TARGET`; the target's own mean and light-ink share (`TargetSummary`) for reference;
- line character (`LineSummary`): near-coincident hatch pairs, i.e. pairs of hatch strokes whose directions differ
  by at most `PAIR_ANGLE_DEG` (as lines) and of which at least `PAIR_SHARE` of the `PAIR_SAMPLES` samples of the
  shorter one lie within one mark diameter, or within the minimum gap, of the other, and the strokes in such pairs;
  and the outside share: the share of the hatch length (cells of `OUTSIDE_STEP`, at their centres) where the
  target blurred as the planner blurs it (`Hatching.tone`, bilinear) is below the threshold of the stroke's layer
  level, i.e. drawn outside the tone region the layer was planned for (level planner; NaN with the loop planner, and
  the near-coincident pairs use the mark diameter as the minimum gap);
- the optimiser's loss before the first and after the last step and its wall time;
- loop planner: the backdrop strokes (layer = number of steps) and the hatch layers over the subject's darkest
  goal pixels (`LayerCount.scores` above the `DARK_LAYER_PCT` percentile of the goal inside the subject:
  `LayerScores`);
- with the arm: `DepthSummary` (|executed - planned| press depth), the signed executed - planned depth percentiles
  over the pressed rows (`SignedDepth`) and over the in-stroke rows (`in_stroke_depth`: rows whose planned depth
  differs from a pressed neighbour of the same stroke, i.e. a force change along a stroke, and the
  `IN_STROKE_AFTER` rows after each; None without such rows), `EpisodeMetrics` (tip error, IK, contacts, limits);
- wall times: plan, optimise, replay, run, measure, write.
`summary.json`: jobs, settings, pencil, optimiser settings, setup and wall time, peak GPU memory of the process
(`GpuSampler`), peak RSS, the canonical file's validation, size and stored bytes per episode. `png/`: per target
`<target>_target.png` (the target on the box's raster pixels) and per job `<index>_<target>_replay.png` and
`_arm.png`, 8-bit grey of 255 - round(255 D), paper white. With `--feedback camera`, per job
`<index>_<target>_feedback.jsonl` (one line per reading of the loop: `FeedbackReading` without its arrays) and
`_feedback.npz` (`camera`: (readings, H, W) int16 round(255 x the reading handed to the planner), `ink`: uint8 the
same of the ink, on the target's grid). With the force loop, per job `<index>_<target>_force.npz`: per row the planned
normal force, the measured one (the tared reading's world z), the loop's depth offset (m) and the true normal force
(the holder force of the executed press depth).

Camera sensor (`--sensor`, with `--feedback camera`, where it defaults to `on`): `off` reads the ideal render with the map of
`PAPER_VIEW`; `on` passes each feedback image through the sensor model (`SENSOR`, `SensorModel` seeded
`FEEDBACK_SEED` per episode) and reads it with the flat field `SENSOR_FLAT_IMAGE` and the map of flat-corrected grey
`SENSOR_FLAT_MAP`, both written by `scripts/check_paper_view.py calibrate --sensor on` (`docs/paper_view.md` → Sensor
model). `summary.json` records the sensor settings (`sensor`, None when off). Reading (`--reading`, with `--feedback
camera`; `ArmCameraSource` `reading`): `signed` (the default) hands the planner the camera's darkness on the target's
grid as sampled, `clip` the same clipped to [0, 1] (`ur3_draw/sketch_planning/camera_source.py`).

GPU: without `--replay-only`, the run stops before building the rig when the device has less than `MIN_FREE_MIB` +
`PROCESS_MIB` (+ `FEEDBACK_MIB` with `--feedback camera`) free (`PROJECT.md`).

Outputs: `data/generated/ur3/<run>/<name>.canonical.h5`; under `--obs-dir`: `episodes.jsonl`, `summary.json`,
`png/`.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --targets still_life_003,still_life_012 \
      --optimize off,on --run sketch_demo --name demo --obs-dir runs/sketch/demo
  OMP_NUM_THREADS=1 .venv/bin/python scripts/write_sketches.py --replay-only --max-strokes 300 \
      --obs-dir runs/sketch/replay_b300
"""

import argparse
import dataclasses
import json
import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from draw_metrics.blurred_tone import BlurredTone, ScaleScores
from draw_metrics.brush_episode_measures import DepthSummary
from draw_metrics.dark_detail import DarkDetail
from draw_metrics.tone_overlap import ToneOverlap
from scipy.ndimage import map_coordinates

from sketch_targets.target_image import TargetImage
from sketch_targets.target_set import TargetSet
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import WEAR_MODELS, PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade
from ur3_draw.config.station_config import StationLayout
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import (BRUSH, PENCIL, PENCIL_GRADES, PENCIL_GRADES_REFERENCE, PENCIL_LAYERS,
                                          PENCIL_LAYERS_REFERENCE, PENCIL_REFERENCE, STATIONS, DrawingRig, Workcell)
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.runtime.episode_runner import EpisodeMetrics
from ur3_draw.runtime.force_loop import ForceLoopSettings
from ur3_draw.runtime.gpu_sampler import GpuSampler
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.sketch_planning.sketch_episode import (LANGUAGE, SIGMAS, TONE_SCALE, SketchEpisode,
                                                     SketchEpisodeFactory, SketchJob)
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.force_rule import ForceRule
from ur3_draw.sketch_planning.layer_count import LayerCount, LayerScores
from ur3_draw.sketch_planning.loop_planner import LoopPlanner, LoopSettings
from ur3_draw.sketch_planning.pencil_layer import LayerTable
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchPlanner, SketchSettings, SketchStrokes
from ur3_draw.sketch_planning.stroke_planner import StrokePlanner
from ur3_draw.sketch_planning.sketch_target_builder import SketchTargetBuilder
from ur3_draw.sketch_planning.stroke_optimizer import OptimizerSettings, StrokeOptimizer
from ur3_draw.runtime.drawing_env import CAM_HIGH
from ur3_draw.runtime.paper_view import PaperView, PhotometricMap
from ur3_draw.runtime.sensor_model import SensorSettings
from ur3_draw.sketch_planning.camera_source import FEEDBACK_SIZE, READINGS, SIGNED, ArmCameraSource
from ur3_draw.sketch_planning.drawing_source import DrawingSource, ReplaySource
from ur3_draw.sketch_planning.tool_events import EXCHANGE, SHARPEN

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
TARGET_ROOT: Path = REPOSITORY_ROOT / "data/sketch_targets"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_ur3.py
WRIST_SIZE: tuple[int, int] = (240, 320)
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md)
PAPER_VIEW: str = "configs/paper_view.json"  # photometric calibration of the feedback camera
SENSOR: str = "configs/sensor.json"  # sensor model of the feedback camera (--sensor on)
SENSOR_FLAT_MAP: str = "configs/paper_view_sensor_flat.json"  # its calibration of flat-corrected grey
SENSOR_FLAT_IMAGE: str = "configs/paper_view_sensor_flat_1920x1080.png"  # its flat field
FEEDBACK_SEED: int = 4  # sensor noise seed of the feedback images (calibration frames use 1 to 3)
CAMERA_CAPACITY: int = 20000  # rows the camera-fed episode reserves at the start
PROCESS_MIB: int = 512  # GPU memory of one pencil rendering process, rounded up
FEEDBACK_MIB: int = 384  # GPU memory of the 1080 x 1920 feedback renderer (`docs/paper_view.md`), rounded up
OPTIMIZE_CHOICES: dict[str, bool] = {"off": False, "on": True}
COVERED: float = 0.05  # darkness above which a box pixel counts as covered
OVERLAP_SIGMAS: tuple[float, ...] = (0.001, 0.002)  # m, drawing blur of the soft IoU (`ToneOverlap`)
OVERLAP_PCT: tuple[float, float] = (0.5, 99.5)  # normalisation percentiles
SHARE_THRESHOLD: float = 0.2  # residual of the missing / excess shares
DARK: DarkDetail = DarkDetail(fine_sigma=0.0006, coarse_sigma=0.0025, mask_sigma=0.003, dark_level=0.7, erode=0.002)
DARK_LAYER_PCT: float = 90.0  # percentile of the goal inside the subject above which the layers are reported
IN_STROKE_AFTER: int = 2  # rows after an in-stroke force change counted with it (the depth lead is one row)
LIGHT_SIGMA: float = 0.002  # m, blur of the target that defines the light areas
LIGHT_TARGET: float = 0.15  # blurred target darkness below which a pixel is a light area
PAIR_ANGLE_DEG: float = 15.0  # hatch pairs of nearly parallel strokes only
PAIR_SAMPLES: int = 21  # samples along the shorter stroke of a pair
PAIR_SHARE: float = 0.5  # share of the shorter stroke's samples within the distance of the other
OUTSIDE_STEP: float = 0.00025  # m, cell length along a hatch stroke for the outside share
PIXEL_CENTRE: float = 0.5  # px, offset of a target pixel centre from its corner
PERCENTILES: tuple[float, float, float] = (10.0, 50.0, 90.0)


@dataclass(frozen=True)
class GradeSet:
    pencil: str  # the plain pencil (`PencilConfig.load`), relative to the repository root
    grades: str  # grade parameters (`PencilGrade.load_all`)
    layers: str  # the loop planner's layer tables of those grades (`LayerTable.load_all`)
    calibration: str | None  # table in `layers` of the plain pencil (`LoopSettings.calibration`); None: today's


DEFAULT_SET: str = "default"
FORCE_RULES: tuple[str, str] = ("scaled", "fixed")
GRADE_SETS: dict[str, GradeSet] = {
    DEFAULT_SET: GradeSet(pencil=PENCIL, grades=PENCIL_GRADES, layers=PENCIL_LAYERS, calibration=None),
    "reference": GradeSet(pencil=PENCIL_REFERENCE, grades=PENCIL_GRADES_REFERENCE, layers=PENCIL_LAYERS_REFERENCE,
                          calibration="HB")}


@dataclass(frozen=True)
class StrokeSummary:
    strokes: int
    contours: int
    hatch: int
    spacing_scale: float
    dropped_contours: int
    contour_length_m: float
    hatch_length_m: float
    hatch_length_mm: tuple[float, float, float]  # p10, p50, p90 of the hatch stroke lengths
    hatch_force_mean: float  # N, mean over hatch strokes of each stroke's length-weighted force (own or the planner's)
    max_depth_mm: float  # largest planned press depth


@dataclass(frozen=True)
class ToneSummary:
    scores: tuple[ScaleScores, ...]  # per sigma of SIGMAS
    drawn_mean: float  # mean darkness over the drawing box
    coverage: float  # share of box pixels darker than COVERED
    light_ink_share: float  # share of the drawn darkness on the light areas of the target
    soft_iou: tuple[float, ...]  # `ToneOverlap` soft IoU per sigma of OVERLAP_SIGMAS
    missing_share: float  # residual at OVERLAP_SIGMAS[0] >= SHARE_THRESHOLD (tone missing)
    excess_share: float  # residual <= -SHARE_THRESHOLD (tone where the target is light)
    dark_r: float  # `DarkDetail` r inside the dark areas (DARK)
    dark_gain: float


@dataclass(frozen=True)
class TargetSummary:
    mean: float  # mean target darkness over the drawing box
    light_area_share: float  # share of box pixels in the light areas
    light_ink_share: float  # share of the target darkness on its light areas


@dataclass(frozen=True)
class LineSummary:
    pairs_within_mark: int  # near-coincident hatch pairs within one mark diameter
    strokes_within_mark: int
    pairs_within_gap: int  # within the planner's minimum gap
    strokes_within_gap: int
    outside_share: float  # share of the hatch length outside the tone region of its layer


@dataclass(frozen=True)
class OptimizerSummary:
    loss_start: float
    loss_end: float
    penalty_end: float
    seconds: float


@dataclass(frozen=True)
class SignedDepth:
    mean_mm: float  # executed - planned press depth over the pressed rows
    p5_mm: float
    p50_mm: float
    p95_mm: float


@dataclass(frozen=True)
class SketchLog:
    job: SketchJob
    rows: int
    air_rows: int
    strokes: StrokeSummary
    target: TargetSummary
    replay: ToneSummary
    arm: ToneSummary | None
    lines: LineSummary
    optimizer: OptimizerSummary | None
    depth: DepthSummary | None
    signed_depth: SignedDepth | None
    in_stroke_depth: SignedDepth | None
    backdrop_strokes: int | None
    layers: LayerScores | None
    metrics: EpisodeMetrics | None
    plan_s: float
    optimize_s: float
    replay_s: float
    run_s: float
    measure_s: float
    write_s: float
    feedback_images: int  # camera feedback: images taken
    feedback_rows: int  # camera feedback: rows of transits to and from the survey pose and of settling
    exchanges: int  # tool events of the plan (loop planner with grades)
    sharpenings: int
    grade_strokes: tuple[tuple[str, int], ...]  # strokes per grade, in the order of `--grades`


class SketchMeasures:
    """The `episodes.jsonl` measures of one sketch episode (module docstring)."""

    def __init__(self, level_planner: SketchPlanner | None, mark_diameter: float, min_gap: float, force: float,
                 px_per_m: float) -> None:
        """`level_planner`: the level planner whose tone regions give the outside share (None: NaN)."""
        self.planner = level_planner
        self.mark_diameter = mark_diameter
        self.min_gap = min_gap
        self.force = force
        self.px_per_m = px_per_m

    def light_mask(self, target_box: np.ndarray) -> np.ndarray:
        return BlurredTone.blur(target_box, LIGHT_SIGMA, self.px_per_m) < LIGHT_TARGET

    def target(self, target_box: np.ndarray, light: np.ndarray) -> TargetSummary:
        return TargetSummary(mean=float(target_box.mean()), light_area_share=float(light.mean()),
                             light_ink_share=SketchMeasures._share(target_box, light))

    def tone(self, tone: np.ndarray, scores: tuple[ScaleScores, ...], light: np.ndarray,
             target_box: np.ndarray) -> ToneSummary:
        drawn = tone.astype(np.float64) / TONE_SCALE
        overlaps = [ToneOverlap(s, OVERLAP_PCT[0], OVERLAP_PCT[1], ()) for s in OVERLAP_SIGMAS]
        missing, excess = ToneOverlap.share(overlaps[0].residual(drawn, target_box, self.px_per_m), SHARE_THRESHOLD)
        dark = DARK.compare(drawn, target_box, self.px_per_m)
        return ToneSummary(scores=scores, drawn_mean=float(drawn.mean()), coverage=float(np.mean(drawn > COVERED)),
                           light_ink_share=SketchMeasures._share(drawn, light),
                           soft_iou=tuple(o.compare(drawn, target_box, self.px_per_m).soft_iou for o in overlaps),
                           missing_share=missing, excess_share=excess, dark_r=dark.r_dark, dark_gain=dark.gain_dark)

    def strokes(self, strokes: SketchStrokes, max_depth: float) -> StrokeSummary:
        contours = [s for s in strokes.strokes if s.kind != HATCH]
        hatch = [s for s in strokes.strokes if s.kind == HATCH]
        hatch_lengths = np.array([SketchMeasures._length(s.points) for s in hatch])
        segments = [np.linalg.norm(np.diff(s.points, axis=0), axis=1) for s in hatch]
        forces = np.array([np.sum(length * (self.force if s.forces is None else np.asarray(s.forces)))
                           / max(float(np.sum(length)), 1e-12) for s, length in zip(hatch, segments)])
        pct = np.percentile(hatch_lengths * 1e3, PERCENTILES) if len(hatch) else np.full(3, np.nan)
        return StrokeSummary(strokes=len(strokes.strokes), contours=len(contours), hatch=len(hatch),
                             spacing_scale=strokes.spacing_scale, dropped_contours=strokes.dropped_contours,
                             contour_length_m=float(sum(SketchMeasures._length(s.points) for s in contours)),
                             hatch_length_m=float(hatch_lengths.sum()),
                             hatch_length_mm=(float(pct[0]), float(pct[1]), float(pct[2])),
                             hatch_force_mean=float(forces.mean()) if len(hatch) else float("nan"),
                             max_depth_mm=1e3 * max_depth)

    def lines(self, strokes: SketchStrokes, target: TargetImage, placement: GlyphPlacement) -> LineSummary:
        segments = np.array([s.points[[0, -1]] for s in strokes.strokes if s.kind == HATCH]).reshape(-1, 2, 2)
        pairs_mark, strokes_mark = SketchMeasures._coincident(segments, self.mark_diameter)
        pairs_gap, strokes_gap = SketchMeasures._coincident(segments, self.min_gap)
        return LineSummary(pairs_within_mark=pairs_mark, strokes_within_mark=strokes_mark,
                           pairs_within_gap=pairs_gap, strokes_within_gap=strokes_gap,
                           outside_share=self._outside_share(strokes, target, placement))

    def _outside_share(self, strokes: SketchStrokes, target: TargetImage, placement: GlyphPlacement) -> float:
        if self.planner is None:
            return float("nan")
        tone = self.planner.hatching.tone(target, placement)
        side = float(max(target.shape))
        settings = self.planner.settings
        outside = total = 0.0
        for stroke in strokes.strokes:
            if stroke.kind != HATCH:
                continue
            threshold = settings.tone_thresholds[settings.layers[stroke.layer].level]
            for a, b in zip(stroke.points[:-1], stroke.points[1:]):
                length = float(np.linalg.norm(b - a))
                cells = int(np.ceil(length / OUTSIDE_STEP))
                if cells == 0:
                    continue
                t = (np.arange(cells) + 0.5) / cells
                painter = a[None, :] + t[:, None] * (b - a)[None, :]
                # painter x -> image row, painter y -> image column (GlyphPlacement)
                rows = (painter[:, 0] - placement.top_left_xy[0]) / placement.size * side - PIXEL_CENTRE
                cols = (painter[:, 1] - placement.top_left_xy[1]) / placement.size * side - PIXEL_CENTRE
                inside = map_coordinates(tone, np.vstack([rows, cols]), order=1, mode="nearest") >= threshold
                outside += length * float(np.mean(~inside))
                total += length
        return outside / total if total > 0.0 else float("nan")

    @staticmethod
    def signed_depth(planned: np.ndarray, executed: np.ndarray) -> SignedDepth:
        error = 1e3 * (executed - planned)[planned > 0.0]
        p5, p50, p95 = (float(v) for v in np.percentile(error, (5.0, 50.0, 95.0)))
        return SignedDepth(mean_mm=float(error.mean()), p5_mm=p5, p50_mm=p50, p95_mm=p95)

    @staticmethod
    def in_stroke_depth(planned: np.ndarray, stroke: np.ndarray, executed: np.ndarray) -> SignedDepth | None:
        prev_p, next_p = np.r_[0.0, planned[:-1]], np.r_[planned[1:], 0.0]
        same_prev = (np.r_[-1, stroke[:-1]] == stroke) & (prev_p > 0.0)
        same_next = (np.r_[stroke[1:], -1] == stroke) & (next_p > 0.0)
        pressed = planned > 0.0
        change = pressed & ((same_prev & (planned != prev_p)) | (same_next & (planned != next_p)))
        rows = change.copy()
        for k in range(1, IN_STROKE_AFTER + 1):
            rows[k:] |= change[:-k]
        rows &= pressed & same_prev & same_next
        if not rows.any():
            return None
        error = 1e3 * (executed - planned)[rows]
        p5, p50, p95 = (float(v) for v in np.percentile(error, (5.0, 50.0, 95.0)))
        return SignedDepth(mean_mm=float(error.mean()), p5_mm=p5, p50_mm=p50, p95_mm=p95)

    @staticmethod
    def _share(darkness: np.ndarray, mask: np.ndarray) -> float:
        total = float(darkness.sum())
        return float(darkness[mask].sum()) / total if total > 0.0 else float("nan")

    @staticmethod
    def _length(points: np.ndarray) -> float:
        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

    @staticmethod
    def _coincident(segments: np.ndarray, distance: float) -> tuple[int, int]:
        """Near-coincident pairs among (K, 2, 2) segments and the number of segments in them."""
        k = len(segments)
        d = segments[:, 1] - segments[:, 0]
        lengths = np.linalg.norm(d, axis=1)
        unit = d / np.maximum(lengths, 1e-30)[:, None]
        s = np.linspace(0.0, 1.0, PAIR_SAMPLES)
        samples = segments[:, 0][:, None, :] + s[None, :, None] * d[:, None, :]
        cos_limit = np.cos(np.radians(PAIR_ANGLE_DEG))
        pairs = 0
        involved = np.zeros(k, dtype=bool)
        for i in range(k - 1):
            j = np.arange(i + 1, k)
            j = j[np.abs(unit[j] @ unit[i]) >= cos_limit]
            if len(j) == 0:
                continue
            short_is_i = lengths[i] <= lengths[j]
            points = np.where(short_is_i[:, None, None], samples[i][None, :, :], samples[j])
            a = np.where(short_is_i[:, None], segments[j, 0], segments[i, 0][None, :])
            b = np.where(short_is_i[:, None], segments[j, 1], segments[i, 1][None, :])
            within = np.mean(SketchMeasures._segment_distance(points, a[:, None, :], b[:, None, :]) <= distance,
                             axis=1)
            hit = within >= PAIR_SHARE
            pairs += int(np.count_nonzero(hit))
            if np.any(hit):
                involved[i] = True
                involved[j[hit]] = True
        return pairs, int(np.count_nonzero(involved))

    @staticmethod
    def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Distance of points p (..., 2) to segments a-b (..., 2)."""
        d = b - a
        t = np.clip(np.sum((p - a) * d, axis=-1) / np.maximum(np.sum(d * d, axis=-1), 1e-30), 0.0, 1.0)
        return np.linalg.norm(p - (a + t[..., None] * d), axis=-1)


def sketch_settings(args: argparse.Namespace) -> SketchSettings:
    base = SketchSettings.default()
    if not 1 <= args.levels <= len(base.tone_thresholds):
        raise SystemExit(f"--levels {args.levels}, expected 1 ... {len(base.tone_thresholds)}")
    turns = [float(v) for v in args.turns.split(",")] if args.turns else [layer.turn_deg for layer in base.layers]
    if len(turns) != len(base.layers):
        raise SystemExit(f"--turns needs {len(base.layers)} values, got {len(turns)}")
    layers = tuple(dataclasses.replace(layer, spacing=args.layer_spacing, turn_deg=turn)
                   for layer, turn in zip(base.layers, turns) if layer.level < args.levels)
    return dataclasses.replace(base, tone_thresholds=base.tone_thresholds[:args.levels], layers=layers,
                               max_strokes=base.max_strokes if args.max_strokes is None else args.max_strokes,
                               max_mark_diameter=args.max_mark_diameter,
                               hatch_gap_spread=args.gap_spread, direction_sigma=args.direction_sigma,
                               direction_min_weight=args.direction_min_weight,
                               direction_bin_deg=args.direction_bin, background_deg=args.background_deg,
                               min_zone_area=args.min_zone_area,
                               motion=dataclasses.replace(
                                   base.motion, spacing=base.motion.spacing if args.spacing is None else args.spacing))


def loop_settings_of(args: argparse.Namespace) -> LoopSettings:
    """`LoopSettings.default()` with the options of the module docstring; with `--force-rule scaled` its forces scaled
    for the grade set's calibration table."""
    base = LoopSettings.default()
    grade_set = GRADE_SETS[args.grade_set]
    settings = dataclasses.replace(base, steps=args.steps, spacing_max=args.spacing_max, spacing_min=args.spacing_min,
                                   line_map=dataclasses.replace(base.line_map, epsilon=args.edge_epsilon),
                                   max_strokes=base.max_strokes if args.max_strokes is None else args.max_strokes,
                                   max_mark_diameter=args.max_mark_diameter, motion=loop_motion(base.motion, args),
                                   glide=dataclasses.replace(
                                       base.glide,
                                       follow_base=base.glide.follow_base if args.follow_base is None
                                       else args.follow_base == "on",
                                       contour_spacing=base.glide.contour_spacing if args.contour_spacing is None
                                       else args.contour_spacing,
                                       corner_dwell=base.glide.corner_dwell if args.corner_dwell is None
                                       else args.corner_dwell),
                                   grades=grades_of(args), layer_tables=grade_set.layers,
                                   calibration=grade_set.calibration, sharpen_radius=args.sharpen_radius,
                                   min_gain=args.min_gain)
    if args.force_rule == "fixed":
        return settings
    return ForceRule(LayerTable.reference()).scaled(settings, settings.calibration_table(REPOSITORY_ROOT))


def grades_of(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(g for g in args.grades.split(",") if g)


def pencil_setup_of(args: argparse.Namespace) -> PencilSetup:
    """`--grades` (the first is held at the start), `--wear` and `--stations` (on by default with grades or sharpening);
    `PencilSetup.plain()` without any of them. The grades are those of `--grade-set`; `--sharpen-shortening` replaces
    every grade's `sharpen_shortening`."""
    grades = grades_of(args)
    stations = args.stations == "on" or (args.stations is None and (bool(grades) or args.sharpen_radius > 0.0))
    if not grades and args.wear == "off" and not stations:
        return dataclasses.replace(PencilSetup.plain(), length_known=args.length_known == "on")
    loaded = PencilGrade.load_all(REPOSITORY_ROOT / GRADE_SETS[args.grade_set].grades)
    if args.sharpen_shortening is not None:
        loaded = {name: dataclasses.replace(grade, sharpen_shortening=args.sharpen_shortening)
                  for name, grade in loaded.items()}
    return PencilSetup(held=grades[0] if grades else None, wear=args.wear == "on",
                       stations=StationLayout.load(REPOSITORY_ROOT / STATIONS) if stations else None,
                       grades=loaded, length_known=args.length_known == "on")


def loop_motion(base: MotionSettings, args: argparse.Namespace) -> MotionSettings:
    """The loop planner's motion with `--spacing`, `--travel-step`, `--press-step` and `--depth-lead` where given."""
    motion = base
    if args.spacing is not None:
        motion = dataclasses.replace(motion, spacing=args.spacing)
    if args.travel_step is not None:
        motion = dataclasses.replace(motion, travel_step=args.travel_step)
    if args.press_step is not None:
        motion = dataclasses.replace(motion, plunge_step=args.press_step, rise_step=args.press_step)
    if args.depth_lead is not None:
        motion = dataclasses.replace(motion, depth_lead_steps=args.depth_lead)
    return motion


def pencil_of(args: argparse.Namespace) -> PencilConfig:
    """The grade set's plain pencil with `--tip-radius`, `--holder-stiffness` and `--wear-model` where given."""
    pencil = PencilConfig.load(REPOSITORY_ROOT / GRADE_SETS[args.grade_set].pencil)
    if args.tip_radius is not None:
        pencil = dataclasses.replace(pencil, tip_radius=args.tip_radius)
    if args.holder_stiffness is not None:
        pencil = dataclasses.replace(pencil, holder_stiffness=args.holder_stiffness)
    if args.wear_model is not None:
        pencil = dataclasses.replace(pencil, wear_model=args.wear_model)
    return pencil


def jobs_of(targets: list[TargetImage], optimize: list[bool], size: float) -> list[SketchJob]:
    jobs = []
    for target in targets:
        for choice in optimize:
            jobs.append(SketchJob(index=len(jobs), target=target.name, size=size, optimize=choice))
    return jobs


def episode_bytes(path: Path) -> dict[str, int]:
    """Stored bytes of the datasets of each episode group."""
    sizes: dict[str, int] = {}
    with h5py.File(path, "r") as f:
        for name, group in f["episodes"].items():
            total = 0

            def add(_: str, item: object) -> None:
                nonlocal total
                if isinstance(item, h5py.Dataset):
                    total += item.id.get_storage_size()

            group.visititems(add)
            sizes[name] = total
    return sizes


def save_png(path: Path, tone: np.ndarray) -> None:
    """uint8 darkness -> 8-bit grey 255 - tone (paper white)."""
    Image.fromarray((255 - tone).astype(np.uint8), mode="L").save(path)


def main() -> None:
    defaults = SketchSettings.default()
    loop_defaults = LoopSettings.default()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-set", default="still_life_v1")
    parser.add_argument("--targets", default="", help="comma-separated target names; all of the set when empty")
    parser.add_argument("--size", type=float, default=0.1, help="m, side of the drawing box")
    parser.add_argument("--levels", type=int, default=len(defaults.tone_thresholds))
    parser.add_argument("--planner", default="loop", choices=("loop", "level"))
    parser.add_argument("--max-strokes", type=int, help="the planner's default when not given")
    parser.add_argument("--steps", type=int, default=loop_defaults.steps, help="loop planner: k")
    parser.add_argument("--spacing-max", type=float, default=loop_defaults.spacing_max, help="m, loop planner")
    parser.add_argument("--spacing-min", type=float, default=loop_defaults.spacing_min, help="m, loop planner")
    parser.add_argument("--edge-epsilon", type=float, default=loop_defaults.line_map.epsilon,
                        help="loop planner: XDoG threshold of the contours")
    parser.add_argument("--layer-spacing", type=float, default=defaults.layers[0].spacing, help="m")
    parser.add_argument("--max-mark-diameter", type=float, default=defaults.max_mark_diameter, help="m")
    parser.add_argument("--spacing", type=float, help="m, row spacing along a stroke; the planner's when not given")
    parser.add_argument("--travel-step", type=float, help="m, loop planner: row step in the air")
    parser.add_argument("--press-step", type=float, help="m, loop planner: row step of the plunge and the rise")
    parser.add_argument("--follow-base", choices=("on", "off"), help="loop planner: pencil yaw turns with the base")
    parser.add_argument("--contour-spacing", type=float, help="m, loop planner: xy step per row along contours")
    parser.add_argument("--corner-dwell", type=int, help="loop planner: rows held on a sharp contour corner")
    parser.add_argument("--depth-lead", type=int, help="loop planner: rows by which the commanded z leads the plan")
    parser.add_argument("--gap-spread", type=float, default=defaults.hatch_gap_spread,
                        help="hatch line gaps are 1 to 1 + this times the layer spacing")
    parser.add_argument("--turns", default="", help="comma-separated turn_deg of the layers; defaults when empty")
    parser.add_argument("--direction-sigma", type=float, default=defaults.direction_sigma, help="m")
    parser.add_argument("--direction-min-weight", type=float, default=defaults.direction_min_weight, help="mm")
    parser.add_argument("--direction-bin", type=float, default=defaults.direction_bin_deg, help="degrees")
    parser.add_argument("--background-deg", type=float, default=defaults.background_deg)
    parser.add_argument("--min-zone-area", type=float, default=defaults.min_zone_area, help="m^2")
    parser.add_argument("--tip-radius", type=float, help="m; configs/pencil.json when not given")
    parser.add_argument("--holder-stiffness", type=float, help="N/m; configs/pencil.json when not given")
    parser.add_argument("--command-delay", type=int, default=0,
                        help="control steps from a joint command to its servo setpoint on the arm")
    parser.add_argument("--grades", default="", help="loop planner: comma-separated pencil grades (first held); none")
    parser.add_argument("--grade-set", choices=tuple(GRADE_SETS), default=DEFAULT_SET,
                        help="plain pencil, grades, layer tables and the loop planner's calibration")
    parser.add_argument("--force-rule", choices=FORCE_RULES, default=FORCE_RULES[0],
                        help="loop planner: forces scaled for the grade set's calibration table, or fixed")
    parser.add_argument("--wear", choices=("on", "off"), default="off", help="pencil tips dull as they deposit")
    parser.add_argument("--wear-model", choices=WEAR_MODELS,
                        help="how worn tips grow; the plain pencil's when not given")
    parser.add_argument("--sharpen-shortening", type=float,
                        help="m per sharpening, every grade; the grade set's when not given")
    parser.add_argument("--stations", choices=("on", "off"), help="tray and sharpening pad (on with grades or sharpening)")
    parser.add_argument("--sharpen-radius", type=float, default=0.0, help="m, loop planner: sharpen above it; 0 never")
    parser.add_argument("--min-gain", type=float, default=loop_defaults.min_gain,
                        help="darkness, loop planner stop rule: hatched areas whose group gained less stall; 0 off")
    parser.add_argument("--feedback", choices=("replay", "camera"),
                        help="loop planner: drawing read from an ideal replay, or drawn on the arm and read by "
                             "cam_high; camera with the loop planner on the arm, else replay")
    parser.add_argument("--force-loop", choices=("on", "off"), default="on",
                        help="arm: press depth closed on the wrist force sensor")
    parser.add_argument("--length-known", choices=("on", "off"), default="off",
                        help="the controller knows the pencil's length after a sharpening")
    parser.add_argument("--paper-offset", type=float, default=0.0,
                        help="m: the scene's paper this much thicker than the controller assumes")
    parser.add_argument("--sensor", choices=("off", "on"),
                        help="feedback images through the sensor model, read with its flat field; default on with "
                             "--feedback camera, else off")
    parser.add_argument("--reading", choices=READINGS,
                        help="camera feedback: the camera's darkness on the target grid as sampled (signed) or "
                             f"clipped to [0, 1]; {SIGNED} when not given")
    parser.add_argument("--optimize", default="off", help="comma-separated choices of off, on")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--run", help="output run directory (not with --replay-only)")
    parser.add_argument("--name", help="canonical file name (not with --replay-only)")
    parser.add_argument("--obs-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.replay_only and (args.run is None or args.name is None or os.environ.get("MUJOCO_GL") != "egl"):
        raise SystemExit("episodes need --run, --name and MUJOCO_GL=egl")
    if args.feedback is None:
        args.feedback = "camera" if args.planner == "loop" and not args.replay_only else "replay"
    if args.sensor is None:
        args.sensor = "on" if args.feedback == "camera" else "off"
    if args.sensor == "on" and args.feedback != "camera":
        raise SystemExit("--sensor on needs --feedback camera")
    if args.reading is not None and args.feedback != "camera":
        raise SystemExit("--reading needs --feedback camera")
    if args.reading is None and args.feedback == "camera":
        args.reading = SIGNED
    if args.planner == "level" and args.grade_set != DEFAULT_SET:
        raise SystemExit(f"--planner level is calibrated on today's pencil: --grade-set {DEFAULT_SET} required")
    choices = [c for c in args.optimize.split(",") if c]
    if not choices or any(c not in OPTIMIZE_CHOICES for c in choices):
        raise SystemExit(f"--optimize {args.optimize!r}, expected choices of {sorted(OPTIMIZE_CHOICES)}")
    optimize = [OPTIMIZE_CHOICES[c] for c in choices]
    obs_dir = args.obs_dir.resolve()
    (obs_dir / "png").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    targets = TargetSet(TARGET_ROOT).load(args.target_set)
    if args.targets:
        names = [n for n in args.targets.split(",") if n]
        by_name = {t.name: t for t in targets}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit(f"targets not in {args.target_set}: {missing}")
        targets = [t for t in targets if t.name in set(names)]
    jobs = jobs_of(targets, optimize, args.size)
    by_target = {t.name: t for t in targets}

    pencil = pencil_of(args)
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH), pencil, pencil_setup_of(args),
                    args.paper_offset)
    planner: StrokePlanner
    if args.planner == "level":
        settings = sketch_settings(args)
        level = SketchPlanner(settings, pencil)
        planner = level
        builder = SketchTargetBuilder(cell.canvas, pencil, settings.motion, settings.force)
        measures = SketchMeasures(level, level.mark_diameter, level.min_gap, settings.force, pencil.paper_px_per_m)
    else:
        if any(optimize):
            raise SystemExit("--optimize on needs --planner level")
        loop_settings = loop_settings_of(args)
        builder = GlideTargetBuilder(cell.canvas, pencil, loop_settings.motion, loop_settings.contour_force,
                                     loop_settings.glide)
        mark = 2.0 * pencil.tip_radius
        measures = SketchMeasures(None, mark, mark, loop_settings.contour_force, pencil.paper_px_per_m)
    optimizer = None
    if any(optimize):
        optimizer = StrokeOptimizer(dataclasses.replace(OptimizerSettings.default(), min_gap=level.min_gap,
                                                        builder_force=settings.force), pencil)
    if args.replay_only:
        replay_ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "pencil"), "pencil")
        rig = None
        output = None
        canonical = None
    else:
        used, total, _ = GpuSampler.sample(set())
        process = PROCESS_MIB + (FEEDBACK_MIB if args.feedback == "camera" else 0)
        if total - used < MIN_FREE_MIB + process:
            raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} + {process} MiB needed")
        backend = cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE, args.command_delay)
        rig = DrawingRig.build(cell, 1, backend, "pencil",
                               ForceLoopSettings() if args.force_loop == "on" else None)
        replay_ink = rig.ink
        run_dir = OUTPUT_ROOT / args.run
        run_dir.mkdir(parents=True, exist_ok=True)
        canonical = run_dir / f"{args.name}.canonical.h5"
        output = UR3CanonicalOutput(canonical, LANGUAGE, backend, None, pencil=pencil)
    if not isinstance(replay_ink, PencilInk):
        raise TypeError("the pencil rig has no PencilInk")
    camera: ArmCameraSource | None = None
    sensor: SensorSettings | None = None
    if args.planner == "loop":
        source: DrawingSource
        if args.feedback == "camera":
            if rig is None:
                raise SystemExit("--feedback camera needs the arm (not --replay-only)")
            if args.sensor == "on":
                sensor = SensorSettings.load(REPOSITORY_ROOT / SENSOR)
                flat = np.asarray(Image.open(REPOSITORY_ROOT / SENSOR_FLAT_IMAGE).convert("RGB"))
                view = PaperView(CAM_HIGH, FEEDBACK_SIZE, PhotometricMap.load(REPOSITORY_ROOT / SENSOR_FLAT_MAP,
                                                                             CAM_HIGH, FEEDBACK_SIZE),
                                 replay_ink.raster_shape(), flat)
            else:
                view = PaperView(CAM_HIGH, FEEDBACK_SIZE, PhotometricMap.load(REPOSITORY_ROOT / PAPER_VIEW, CAM_HIGH,
                                                                             FEEDBACK_SIZE), replay_ink.raster_shape())
            camera = ArmCameraSource(rig, cell, builder, view, CAMERA_CAPACITY, sensor, FEEDBACK_SEED, args.reading)
            source = camera
        else:
            source = ReplaySource(cell)
        planner = LoopPlanner(loop_settings, pencil, cell, source)
    elif args.feedback == "camera":
        raise SystemExit("--feedback camera needs --planner loop")
    factory = SketchEpisodeFactory(cell, planner, builder, replay_ink, rig, optimizer, camera)
    setup_s = time.perf_counter() - t_start

    gpu_mib = 0
    written_targets: set[str] = set()
    with open(obs_dir / "episodes.jsonl", "w") as log:
        for job in jobs:
            result: SketchEpisode = factory.make(job, by_target[job.target])
            t0 = time.perf_counter()
            light = measures.light_mask(result.target_box)
            drawn = result.plan.strokes
            arm = None
            if result.tone is not None and result.scores is not None:
                arm = measures.tone(result.tone, result.scores.scales, light, result.target_box)
            signed = in_stroke = None
            if result.episode is not None:
                signed = SketchMeasures.signed_depth(result.plan.depth, result.episode.arrays["press_depth"])
                in_stroke = SketchMeasures.in_stroke_depth(result.plan.depth, result.plan.stroke_index,
                                                           result.episode.arrays["press_depth"])
            backdrop = layer_scores = None
            if isinstance(planner, LoopPlanner):
                target = by_target[job.target]
                spacings = tuple(step.spacing for step in planner.settings.schedule())
                backdrop = sum(1 for stroke in drawn.strokes if stroke.layer == len(spacings))
                goal = planner.tone_goal.goal(target, max(target.shape) / result.placement.size, planner.ceiling())
                counts = LayerCount.counts(drawn, spacings, target.shape, result.placement)
                layer_scores = LayerCount.scores(counts, goal, target.subject, DARK_LAYER_PCT)
            opt = None
            if result.optimized is not None:
                o = result.optimized
                opt = OptimizerSummary(loss_start=float(o.loss[0]), loss_end=float(o.loss[-1]),
                                       penalty_end=float(o.penalty[-1]), seconds=o.seconds)
            stroke_summary = measures.strokes(drawn, float(result.plan.depth.max()))
            target_summary = measures.target(result.target_box, light)
            replay = measures.tone(result.replay_tone, result.replay_scores.scales, light, result.target_box)
            lines = measures.lines(drawn, by_target[job.target], result.placement)
            if job.target not in written_targets:
                save_png(obs_dir / "png" / f"{job.target}_target.png",
                         np.rint(result.target_box * TONE_SCALE).astype(np.uint8))
                written_targets.add(job.target)
            save_png(obs_dir / "png" / f"{job.index:03d}_{job.target}_replay.png", result.replay_tone)
            if result.tone is not None:
                save_png(obs_dir / "png" / f"{job.index:03d}_{job.target}_arm.png", result.tone)
            if camera is not None:
                readings = camera.readings()
                with open(obs_dir / f"{job.index:03d}_{job.target}_feedback.jsonl", "w") as fb:
                    for r in readings:
                        fb.write(json.dumps({"image": r.image, "camera_mean": r.camera_mean, "ink_mean": r.ink_mean,
                                             "mae": r.mae, "correlation": r.correlation,
                                             "dark_bias": r.dark_bias}) + "\n")
                np.savez_compressed(obs_dir / f"{job.index:03d}_{job.target}_feedback.npz",
                                    camera=np.stack([r.camera for r in readings]),
                                    ink=np.stack([r.ink for r in readings]))
            if rig is not None and rig.runner.force_loop is not None and result.episode is not None:
                loop_log = np.array(rig.runner.force_loop.log, dtype=float).reshape(-1, 3)
                depth = np.asarray(result.episode.arrays["press_depth"], dtype=float)
                np.savez_compressed(obs_dir / f"{job.index:03d}_{job.target}_force.npz", planned=loop_log[:, 0],
                                    measured=loop_log[:, 1], offset=loop_log[:, 2],
                                    true=pencil.holder_stiffness * np.clip(depth, 0.0, pencil.max_depth))
            t1 = time.perf_counter()
            if result.episode is not None and output is not None:
                output.add(result.episode)
                gpu_mib = max(gpu_mib, sum(GpuSampler.sample({os.getpid()})[2].values()))
            t2 = time.perf_counter()
            entry = SketchLog(job=job, rows=len(result.plan.depth),
                              air_rows=int(np.count_nonzero(result.plan.depth <= 0.0)), strokes=stroke_summary,
                              target=target_summary, replay=replay, arm=arm, lines=lines, optimizer=opt,
                              depth=result.depth, signed_depth=signed, in_stroke_depth=in_stroke,
                              backdrop_strokes=backdrop, layers=layer_scores, metrics=result.metrics,
                              plan_s=result.plan_s,
                              optimize_s=result.optimize_s, replay_s=result.replay_s, run_s=result.run_s,
                              measure_s=result.measure_s + (t1 - t0), write_s=t2 - t1,
                              feedback_images=0 if camera is None else camera.images(),
                              feedback_rows=0 if camera is None else camera.transit_rows(),
                              exchanges=sum(1 for e in drawn.events if e.kind == EXCHANGE),
                              sharpenings=sum(1 for e in drawn.events if e.kind == SHARPEN),
                              grade_strokes=tuple((g, sum(1 for st in drawn.strokes if st.grade == g))
                                                  for g in grades_of(args)))
            log.write(json.dumps(asdict(entry)) + "\n")
            log.flush()
            print(json.dumps(dict(job=asdict(job), rows=entry.rows, strokes=entry.strokes.strokes,
                                  replay=[(round(s.mae, 4), round(s.correlation, 4)) for s in entry.replay.scores],
                                  replay_soft_iou=[round(v, 4) for v in entry.replay.soft_iou],
                                  replay_dark_r=round(entry.replay.dark_r, 3),
                                  backdrop=backdrop, layers=None if layer_scores is None else asdict(layer_scores),
                                  exchanges=entry.exchanges, sharpenings=entry.sharpenings,
                                  feedback_images=entry.feedback_images, feedback_rows=entry.feedback_rows,
                                  grade_strokes=entry.grade_strokes,
                                  arm=None if arm is None else [(round(s.mae, 4), round(s.correlation, 4))
                                                                for s in arm.scores],
                                  optimize_s=round(result.optimize_s, 1), run_s=round(result.run_s, 1))),
                  flush=True)
            del result
    validation = output.close() if output is not None else None
    if rig is not None:
        rig.close()
    sizes = episode_bytes(canonical) if canonical is not None else None
    summary = dict(jobs=len(jobs), setup_s=setup_s, wall_s=time.perf_counter() - t_start, gpu_mib=gpu_mib,
                   max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, validation=validation,
                   canonical=None if canonical is None else str(canonical.relative_to(REPOSITORY_ROOT)),
                   file_bytes=None if canonical is None else canonical.stat().st_size, episode_bytes=sizes,
                   sketch_settings=planner.settings_record(), pencil=asdict(pencil),
                   optimizer_settings=None if optimizer is None else asdict(optimizer.settings),
                   mark_diameter=measures.mark_diameter, min_gap=measures.min_gap, sigmas=list(SIGMAS),
                   sensor=None if sensor is None else asdict(sensor), args={k: str(v) for k, v in vars(args).items()})
    (obs_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("jobs", "setup_s", "wall_s", "gpu_mib", "max_rss_mib", "validation",
                                              "file_bytes")}, indent=2))


if __name__ == "__main__":
    main()
