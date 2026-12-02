"""One pencil sketch episode of one target, the episode construction of `scripts/write_sketches.py`.

`SketchEpisodeFactory(cell, planner, builder, replay_ink, rig, optimizer=None).make(job, target)` -> `SketchEpisode`:
1. Placement (`placement(size, shape)`): the drawing box of side `job.size`; the target's longer side spans it and
   its rectangle (H, W) is centred on `CanvasMap.ur3_centre_xy`; image x -> painter +y, image y -> painter +x.
2. `planner.plan` (`StrokePlanner`: the level planner `SketchPlanner` or the loop planner `LoopPlanner`) -> the
   planned strokes (`plan_s`).
3. With `job.optimize`: `StrokeOptimizer.optimize` from the planned strokes (`optimize_s`), and the optimised strokes
   are drawn; otherwise the planned strokes are. A job with `optimize` set needs a factory with an optimiser
   (`ValueError`).
4. `SketchTargetBuilder.build` of the drawn strokes -> `SketchPlan` (in `plan_s`).
5. Ideal-tracking tone: `PlanInkReplay` on `replay_ink` (no arm, the planned tips) (`replay_s`).
6. With a rig: the plan's targets as a `TargetSequence` (language `LANGUAGE`, source `{"kind": "svg", "path":
   "sketch:<target name>"}`), `EpisodeRunner.run` with the plan's yaw offsets (zeros) (`run_s`).
7. Measures (`measure_s`): the paper tone of the replay and of the episode (`arrays/paper_tone`) cropped to the
   drawing box and the target resampled to the box's raster pixels (`SketchBox`), `BlurredTone(SIGMAS).compare` of
   each; with a rig, the press-depth summary of `arrays/press_depth` against the planned depth
   (`BrushEpisodeMeasures.depth_summary`: |executed - planned| over the rows with a planned depth).
8. With a rig, the episode gets `arrays/press_depth_planned` (the plan's depth per row, m), `arrays/stroke_index`
   (the plan's), `arrays/target_image` ((H, W) uint8, `TargetImage.darkness_uint8()`: the target as stored, 0 paper,
   255 black) and the attributes `target` (the target name), `placement` (top-left painter xy and size of the drawing
   box), `sketch_settings` (`StrokePlanner.settings_record()`: the planner kind and its settings), `optimizer_settings` (the `OptimizerSettings` of an
   optimised episode, JSON null otherwise), `blurred_scores` (the episode's tone) and `replay_scores`, each a list of
   the `ScaleScores` fields per sigma of `SIGMAS`.

`SketchBox(cell, pencil, placement, shape)` is the target's rectangle inside the drawing box on the pencil's paper
raster (`GraphiteCanvas` over the paper at `paper_px_per_m`, the grid of `arrays/paper_tone`): rows and columns from
the rectangle corners' (`extent`: painter x spans H / max(H, W) of the box, y spans W / max(H, W))
`GraphiteCanvas.world_to_px` rounded to the nearest integer; `crop(tone)` is that window; `resample(darkness)` is a
target darkness image bilinear at the window's raster pixel centres (`scipy.ndimage.map_coordinates`, order 1, nearest
beyond the outer target pixel centres, image pixel (r, c) centred at (c + 0.5, r + 0.5) of the box's
max(H, W) pixels), clipped to [0, 1]. A 10 cm box at the canvas centre is raster rows 788-1588 and columns
440-1240 (800 x 800 px at 0.125 mm).

The replay ink may be the rig's own `PencilInk`: the episode run resets it. The factory holds only its parts; the
strokes, rows and tones it returns are new objects.
"""

import json
import time
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from burger.data.canonical import Episode
from scipy.ndimage import map_coordinates

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.blurred_tone import BlurredScores, BlurredTone
from draw_metrics.brush_episode_measures import BrushEpisodeMeasures, DepthSummary
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.sketch_planning.press_force import press_force
from ur3_draw.sketch_planning.sketch_planner import SketchStrokes
from ur3_draw.sketch_planning.sketch_target_builder import SketchPlan, SketchTargetBuilder
from ur3_draw.sketch_planning.stroke_optimizer import OptimizedStrokes, StrokeOptimizer
from ur3_draw.sketch_planning.stroke_planner import StrokePlanner

LANGUAGE: str = "copy the picture with a pencil"
SIGMAS: tuple[float, float, float] = (0.002, 0.004, 0.008)  # m, blur sigmas of the stored scores
TONE_SCALE: float = 255.0  # uint8 tone of darkness 1


@dataclass(frozen=True)
class SketchJob:
    index: int  # episode index (svg_index attribute)
    target: str  # target name (`TargetImage.name`)
    size: float  # m, side of the drawing box
    optimize: bool  # draw the factory's `StrokeOptimizer` result instead of the planned strokes


@dataclass(frozen=True)
class SketchEpisode:
    placement: GlyphPlacement
    planned: SketchStrokes  # the planner's strokes
    optimized: OptimizedStrokes | None  # None when the job does not optimise
    plan: SketchPlan  # rows of the drawn strokes (the optimised ones when the job optimises)
    target_box: np.ndarray  # (n, n) float64 target darkness at the drawing box's raster pixel centres
    replay_tone: np.ndarray  # (n, n) uint8 ideal-tracking replay tone on the drawing box
    replay_scores: BlurredScores  # replay tone against `target_box`
    tone: np.ndarray | None  # (n, n) uint8 `arrays/paper_tone` on the drawing box; None without a rig
    scores: BlurredScores | None  # episode tone against `target_box`; None without a rig
    depth: DepthSummary | None  # executed against planned press depth; None without a rig
    metrics: EpisodeMetrics | None  # None without a rig
    episode: Episode | None  # canonical episode with the sketch arrays and attributes; None without a rig
    plan_s: float
    optimize_s: float
    replay_s: float
    run_s: float
    measure_s: float


class SketchBox:
    """The drawing box on the pencil's paper raster (module docstring)."""

    def __init__(self, cell: Workcell, pencil: PencilConfig, placement: GlyphPlacement, shape: tuple[int, int]) -> None:
        """`shape`: (H, W) of the target; the window covers the target's rectangle inside the box."""
        size_xy = np.asarray(cell.canvas.paper.size_xy, dtype=float)
        raster = GraphiteCanvas(cell.paper_centre, size_xy, pencil.paper_px_per_m, pencil)
        origin = cell.frame.origin_world[:2]
        extent = SketchBox.extent(placement, shape)
        p0 = raster.world_to_px(origin + placement.top_left_xy)
        p1 = raster.world_to_px(origin + placement.top_left_xy + extent)
        r0, c0, r1, c1 = (int(round(float(v))) for v in (p0[0], p0[1], p1[0], p1[1]))
        self.rows = slice(r0, r1)
        self.cols = slice(c0, c1)
        self.px_per_m = pencil.paper_px_per_m
        self.placement = placement
        px_per_m_xy = np.array(raster.shape, dtype=float) / size_xy
        paper_corner = cell.paper_centre - size_xy / 2.0
        # painter x of the window's row centres and painter y of its column centres
        self._x = paper_corner[0] + (np.arange(r0, r1) + 0.5) / px_per_m_xy[0] - origin[0]
        self._y = paper_corner[1] + (np.arange(c0, c1) + 0.5) / px_per_m_xy[1] - origin[1]

    @staticmethod
    def extent(placement: GlyphPlacement, shape: tuple[int, int]) -> np.ndarray:
        """(2,) painter m of the target's rectangle (H, W) inside the box: painter x spans the rows, y the columns."""
        side = float(max(shape))
        return placement.size * np.array([shape[0] / side, shape[1] / side])

    def crop(self, tone: np.ndarray) -> np.ndarray:
        """The drawing box window of a raster-sized array."""
        return tone[self.rows, self.cols]

    def resample(self, darkness: np.ndarray) -> np.ndarray:
        """(H, W) target darkness (`TargetImage.darkness`) -> float64 at the window's raster pixel centres, in [0, 1]."""
        side = float(max(darkness.shape))
        p = self.placement
        image_row = (self._x - p.top_left_xy[0]) / p.size * side - 0.5
        image_col = (self._y - p.top_left_xy[1]) / p.size * side - 0.5
        rr, cc = np.meshgrid(image_row, image_col, indexing="ij")
        values = map_coordinates(np.asarray(darkness, dtype=np.float64), [rr, cc], order=1, mode="nearest")
        return np.clip(values, 0.0, 1.0)


class ExecutedEpisode(Protocol):
    """A drawing source that ran the episode on the arm while the planner planned (`ArmCameraSource`)."""

    def finish(self, source: TargetSource, index: int,
               strokes: SketchStrokes) -> tuple[Episode, EpisodeMetrics, SketchPlan]: ...


class SketchEpisodeFactory:
    def __init__(self, cell: Workcell, planner: StrokePlanner, builder: SketchTargetBuilder, replay_ink: PencilInk,
                 rig: DrawingRig | None, optimizer: StrokeOptimizer | None = None,
                 executed: ExecutedEpisode | None = None) -> None:
        self.cell = cell
        self.planner = planner
        self.builder = builder
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.replay_ink = replay_ink
        self.rig = rig
        self.optimizer = optimizer
        self.executed = executed
        self.metric = BlurredTone(SIGMAS)

    def placement(self, size: float, shape: tuple[int, int]) -> GlyphPlacement:
        """The drawing box of side `size` m whose part holding a target of `shape` (H, W) (the longer side spanning
        the box) is centred on the canvas centre; for a square target the box itself is centred."""
        centre = np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy, dtype=float)
        probe = GlyphPlacement(top_left_xy=np.zeros(2), size=size)
        return GlyphPlacement(top_left_xy=centre - SketchBox.extent(probe, shape) / 2.0, size=float(size))

    def make(self, job: SketchJob, target: TargetImage) -> SketchEpisode:
        if job.target != target.name:
            raise ValueError(f"job target {job.target!r}, target {target.name!r}")
        if job.optimize and self.optimizer is None:
            raise ValueError("an optimising job needs a factory with a StrokeOptimizer")
        t0 = time.perf_counter()
        placement = self.placement(job.size, target.shape)
        planned = self.planner.plan(target, placement)
        t1 = time.perf_counter()
        optimized = None
        drawn = planned
        if job.optimize and self.optimizer is not None:
            optimized = self.optimizer.optimize(planned, target, placement)
            drawn = optimized.strokes
        t2 = time.perf_counter()
        source = TargetSource(kind="svg", path=f"sketch:{target.name}", episode_index=-1, trimmed_rows=0)
        episode = metrics = None
        if self.executed is not None:
            episode, metrics, plan = self.executed.finish(source, job.index, drawn)
        else:
            plan = self.builder.build(drawn)
        t3 = time.perf_counter()
        replay = self.replay.replay(plan, self.replay_ink).paper_tone
        if replay is None:
            raise TypeError("the replay ink records no paper tone")
        t4 = time.perf_counter()
        if self.rig is not None and self.executed is None:
            sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE, source=source)
            episode, metrics = self.rig.runner.run(sequence, job.index, plan.yaw,
                                                   press_force=press_force(self.cell, plan.depth))
        t5 = time.perf_counter()
        box = SketchBox(self.cell, self.planner.pencil, placement, target.shape)
        target_box = box.resample(target.darkness)
        replay_tone = box.crop(replay).copy()
        replay_scores = self.compare(replay_tone, target_box, box.px_per_m)
        tone = scores = depth = None
        if episode is not None:
            tone = box.crop(episode.arrays["paper_tone"]).copy()
            scores = self.compare(tone, target_box, box.px_per_m)
            depth = BrushEpisodeMeasures.depth_summary(plan.depth, episode.arrays["press_depth"])
            episode.arrays["press_depth_planned"] = plan.depth
            episode.arrays["stroke_index"] = plan.stroke_index
            episode.arrays["target_image"] = target.darkness_uint8()
            optimizer_settings = (asdict(self.optimizer.settings) if optimized is not None and
                                  self.optimizer is not None else json.dumps(None))
            episode.meta.update(target=target.name,
                                placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                                sketch_settings=self.planner.settings_record(), optimizer_settings=optimizer_settings,
                                blurred_scores=[asdict(s) for s in scores.scales],
                                replay_scores=[asdict(s) for s in replay_scores.scales])
        t6 = time.perf_counter()
        return SketchEpisode(placement=placement, planned=planned, optimized=optimized, plan=plan,
                             target_box=target_box, replay_tone=replay_tone, replay_scores=replay_scores, tone=tone,
                             scores=scores, depth=depth, metrics=metrics, episode=episode, plan_s=(t1 - t0) + (t3 - t2),
                             optimize_s=t2 - t1, replay_s=t4 - t3, run_s=t5 - t4, measure_s=t6 - t5)

    def compare(self, tone: np.ndarray, target_box: np.ndarray, px_per_m: float) -> BlurredScores:
        """`BlurredTone(SIGMAS)` of a uint8 tone window against the target on the same window."""
        return self.metric.compare(tone.astype(np.float64) / TONE_SCALE, target_box, px_per_m)
