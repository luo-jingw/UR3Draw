"""One brush episode of one glyph, shared by `scripts/write_glyphs.py` and `scripts/generate_glyph_batch.py`.

`GlyphEpisodeFactory(planner, replay_ink, rig).make(job, glyph)` -> `GlyphEpisode`:
1. `GlyphPlanner.placement` with the job's em box size, centred on the canvas centre.
2. `GlyphPlanner.plan` -> `BrushPlan` (`plan_s`).
3. Ideal-tracking ink: `PlanInkReplay` on `replay_ink` (no arm, the planned tips and yaw), its paper mask
   (`replay_s`).
4. With a rig: the plan's targets as a `TargetSequence` (language `LANGUAGE`, source
   `{"kind": "svg", "path": "glyph:<font>:<char>"}`), `EpisodeRunner.run` with the plan's yaw offsets (`run_s`).
5. Measures (`BrushEpisodeMeasures`, `measure_s`): the glyph raster, the per-sample table, the clipped share of the
   samples, the glyph overlap of the replay mask and of `arrays/paper_mask`, the width summaries and the press-depth
   summary.
6. With a rig, the episode gets `arrays/press_depth_planned` (the plan's depth per row), `arrays/yaw_planned` (the
   planned tool yaw per row, pen_yaw + `BrushPlan.yaw`, rad about world z) and `arrays/stroke_index`, and the
   attributes `char`, `font`, `placement` (top-left painter xy and size), `planner`, `motion`
   (`GlyphPlanner.motion_record`: the motion settings, the technique and its settings), `glyph_overlap`,
   `replay_overlap`, `clipped_share` and `width_error`.

The replay ink may be the rig's own `BrushInk`: the episode run resets it.
"""

import time
from dataclasses import asdict, dataclass

import numpy as np
from burger.data.canonical import Episode

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.brush_episode_measures import (BrushEpisodeMeasures, DepthSummary, StrokeSampleTable,
                                                  WidthSummary)
from draw_metrics.glyph_overlap import GlyphOverlap, glyph_overlap
from glyph_sources.glyph import Glyph
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_planner import GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.target_builder import BrushPlan
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_rig import DrawingRig
from ur3_draw.runtime.episode_runner import EpisodeMetrics

LANGUAGE: str = "write the character with a brush"


@dataclass(frozen=True)
class GlyphJob:
    index: int  # episode index (svg_index attribute)
    char: str
    font: str
    size: float  # m, em box side


@dataclass(frozen=True)
class GlyphEpisode:
    placement: GlyphPlacement
    plan: BrushPlan
    samples: StrokeSampleTable
    clipped_share: float  # share of the stroke samples whose depth was clipped
    replay_overlap: GlyphOverlap
    replay_width: WidthSummary
    overlap: GlyphOverlap | None  # None without a rig
    width: WidthSummary | None
    depth: DepthSummary | None
    metrics: EpisodeMetrics | None
    episode: Episode | None  # canonical episode with the glyph arrays and attributes
    plan_s: float
    replay_s: float
    run_s: float
    measure_s: float


class GlyphEpisodeFactory:
    def __init__(self, planner: GlyphPlanner, replay_ink: BrushInk, rig: DrawingRig | None) -> None:
        cell = planner.cell
        self.planner = planner
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.replay_ink = replay_ink
        self.rig = rig
        self.measures = BrushEpisodeMeasures(cell, cell.brush)

    def make(self, job: GlyphJob, glyph: Glyph) -> GlyphEpisode:
        t0 = time.perf_counter()
        placement = self.planner.placement(job.size)
        plan = self.planner.plan(glyph, placement)
        t1 = time.perf_counter()
        replay_mask = self.replay.replay(plan, self.replay_ink).paper_mask
        t2 = time.perf_counter()
        episode = metrics = None
        if self.rig is not None:
            sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE,
                                      source=TargetSource(kind="svg", path=f"glyph:{job.font}:{job.char}",
                                                          episode_index=-1, trimmed_rows=0))
            episode, metrics = self.rig.runner.run(sequence, job.index, plan.yaw)
        t3 = time.perf_counter()
        glyph_mask, stroke_masks = self.measures.glyph_masks(glyph, placement)
        ink_mask = episode.arrays["paper_mask"] if episode is not None else None
        samples = self.measures.samples(plan, glyph_mask, stroke_masks, replay_mask, ink_mask)
        clipped_share = float(np.mean(samples.clipped))
        replay_overlap = glyph_overlap(replay_mask, glyph_mask)
        replay_width = BrushEpisodeMeasures.width_summary(samples, samples.replay_width, samples.replay_offset)
        overlap = width = depth = None
        if episode is not None and samples.ink_width is not None and samples.ink_offset is not None:
            overlap = glyph_overlap(episode.arrays["paper_mask"], glyph_mask)
            width = BrushEpisodeMeasures.width_summary(samples, samples.ink_width, samples.ink_offset)
            depth = BrushEpisodeMeasures.depth_summary(plan.depth, episode.arrays["press_depth"])
            episode.arrays["press_depth_planned"] = plan.depth
            episode.arrays["yaw_planned"] = self.replay.yaws(plan)
            episode.arrays["stroke_index"] = plan.stroke_index
            episode.meta.update(char=job.char, font=job.font,
                                placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                                planner=self.planner.planner_record, motion=self.planner.motion_record,
                                glyph_overlap=asdict(overlap), replay_overlap=asdict(replay_overlap),
                                clipped_share=clipped_share, width_error=asdict(width))
        t4 = time.perf_counter()
        return GlyphEpisode(placement=placement, plan=plan, samples=samples, clipped_share=clipped_share,
                            replay_overlap=replay_overlap, replay_width=replay_width, overlap=overlap, width=width,
                            depth=depth, metrics=metrics, episode=episode, plan_s=t1 - t0, replay_s=t2 - t1,
                            run_s=t3 - t2, measure_s=t4 - t3)
