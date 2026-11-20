"""Brush target rows for one episode: glyph strokes -> press depths -> tool-tip targets in BURGER's painter frame.

`BrushTargetBuilder.build(glyphs)` plans the glyphs' strokes in order, each stroke as (UR3 painter frame, z = paper
top - press depth, one row per control step):
1. travel at `lift_height` above the paper to above the stroke's first sample, `travel_step` per row (the episode
   starts there);
2. descend to `approach_height`, `travel_step` per row; then to the paper top, `approach_step` per row (the slow final
   approach);
3. plunge from the paper top to the first sample's depth, `plunge_step` per row;
4. hold the first sample `dwell_steps` rows;
5. one row per further sample (`spacing` apart, so the brush moves at most `spacing` per control step);
6. rise from the last sample to `approach_height`, `rise_step` per row, then to `lift_height`, `travel_step` per row.

Planned depth of a row = max(0, paper top - row z); its stroke index is the stroke's when the depth is positive,
otherwise -1. `depth_lead_steps` > 0 shifts the commanded z (not xy) earlier by that many rows: row t is commanded
the z of planned row t + lead (the last row's beyond the end), a lag-aware target for the position servo (ISSUE-012).
`BrushPlan.depth` stays the planned depth of each row.

The rows are converted with `CanvasMap.to_burger`, so `EpisodeRunner` maps them back to the UR3 painter frame.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.press_planner import PressPlanner, PressProfile
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler, StrokeSamples
from ur3_draw.config.canvas_config import CanvasConfig

AIR: int = -1
SAME_POINT: float = 1e-12  # m, a segment shorter than this adds no row


@dataclass(frozen=True)
class MotionSettings:
    spacing: float  # m between stroke samples, one control step each
    travel_step: float  # m per row in the air above `approach_height`
    lift_height: float  # m above the paper top between strokes
    approach_height: float  # m above the paper top where the slow final approach starts
    approach_step: float  # m per row from `approach_height` down to the paper top
    plunge_step: float  # m per row from the paper top down to the first sample's depth
    rise_step: float  # m per row from the last sample's depth up to `approach_height`
    dwell_steps: int  # rows held at the first sample after the plunge
    depth_lead_steps: int  # rows by which the commanded z leads the planned depth


@dataclass(frozen=True)
class PlannedStroke:
    glyph: int  # index into the built glyph list
    stroke: int  # stroke index within its glyph
    samples: StrokeSamples
    profile: PressProfile
    rows: np.ndarray  # (N,) int, row of each sample in the plan


@dataclass(frozen=True)
class BrushPlan:
    targets_burger: np.ndarray  # (T, 3) BURGER painter frame
    depth: np.ndarray  # (T,) m, planned press depth, 0 in the air
    stroke_index: np.ndarray  # (T,) int, running stroke number over the plan, -1 in the air
    strokes: tuple[PlannedStroke, ...]  # in drawing order; `stroke_index` values index this tuple


class _Rows:
    """UR3 painter-frame rows, each segment split into rows of at most a given length."""

    def __init__(self, start: np.ndarray) -> None:
        self.rows: list[np.ndarray] = [np.asarray(start, dtype=float)]

    def go(self, point: np.ndarray, step: float) -> None:
        """Rows towards `point`, the last one at it; none when the last row is already there."""
        start = self.rows[-1]
        distance = float(np.linalg.norm(point - start))
        if distance <= SAME_POINT:
            return
        n = max(1, int(np.ceil(distance / step - 1e-9)))
        for k in range(1, n + 1):
            self.rows.append(start + (point - start) * k / n)

    def add(self, point: np.ndarray) -> int:
        self.rows.append(np.asarray(point, dtype=float))
        return len(self.rows) - 1


class BrushTargetBuilder:
    def __init__(self, profiler: StrokeProfiler, planner: PressPlanner, model: BrushFootprintModel,
                 canvas: CanvasConfig, motion: MotionSettings) -> None:
        self.profiler = profiler
        self.planner = planner
        self.model = model
        self.canvas = canvas
        self.motion = motion

    def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]]) -> BrushPlan:
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        planned: list[tuple[int, int, StrokeSamples, PressProfile]] = []
        for g, (glyph, placement) in enumerate(glyphs):
            for s, stroke in enumerate(glyph.strokes):
                samples = self.profiler.samples(stroke, placement, m.spacing)
                planned.append((g, s, samples, self.planner.profile(samples, self.model)))
        if not planned:
            raise ValueError("no strokes to plan")
        first = planned[0][2].xy[0]
        rows = _Rows(np.array([first[0], first[1], top + m.lift_height]))
        strokes = []
        for g, s, samples, profile in planned:
            xy, depth = samples.xy, profile.depth
            rows.go(np.array([xy[0, 0], xy[0, 1], top + m.lift_height]), m.travel_step)
            rows.go(np.array([xy[0, 0], xy[0, 1], top + m.approach_height]), m.travel_step)
            rows.go(np.array([xy[0, 0], xy[0, 1], top]), m.approach_step)
            rows.go(np.array([xy[0, 0], xy[0, 1], top - depth[0]]), m.plunge_step)
            sample_rows = [len(rows.rows) - 1]
            for _ in range(m.dwell_steps):
                rows.add(rows.rows[-1].copy())
            for k in range(1, len(xy)):
                sample_rows.append(rows.add(np.array([xy[k, 0], xy[k, 1], top - depth[k]])))
            rows.go(np.array([xy[-1, 0], xy[-1, 1], top + m.approach_height]), m.rise_step)
            rows.go(np.array([xy[-1, 0], xy[-1, 1], top + m.lift_height]), m.travel_step)
            strokes.append(PlannedStroke(glyph=g, stroke=s, samples=samples, profile=profile,
                                         rows=np.array(sample_rows, dtype=np.int64)))
        painter = np.array(rows.rows)
        planned_depth = np.maximum(0.0, top - painter[:, 2])
        stroke_index = np.full(len(painter), AIR, dtype=np.int64)
        for n, stroke in enumerate(strokes):
            first_row = int(stroke.rows[0])
            last_row = int(stroke.rows[-1])
            span = np.arange(first_row, last_row + 1)
            stroke_index[span] = n
            before = first_row - 1
            while before >= 0 and planned_depth[before] > 0.0:
                stroke_index[before] = n
                before -= 1
            after = last_row + 1
            while after < len(painter) and planned_depth[after] > 0.0:
                stroke_index[after] = n
                after += 1
        stroke_index[planned_depth <= 0.0] = AIR
        commanded = painter.copy()
        if m.depth_lead_steps > 0:
            lead = np.minimum(np.arange(len(painter)) + m.depth_lead_steps, len(painter) - 1)
            commanded[:, 2] = painter[lead, 2]
        return BrushPlan(targets_burger=self.canvas.canvas_map.to_burger(commanded), depth=planned_depth,
                         stroke_index=stroke_index, strokes=tuple(strokes))
