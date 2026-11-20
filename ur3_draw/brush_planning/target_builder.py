"""Brush target rows for one episode: glyph strokes -> press depths -> tool-tip targets in BURGER's painter frame.

The press depths are `PressPlanner.profile` of the stroke samples with the builder's `FootprintModel` (the brush's
model, `build_footprint_model`).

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

With a technique (`technique` and `ends` given, `StrokeTechniquePlanner`, `docs/ur3_brush.md` -> Brush planning), each
stroke is planned over its extended median (`StrokeEndAnalyzer.analyze`, `StrokeEnds.median`), and its contact rows are
the technique's entry, body and exit rows (`StrokeTechnique`). Steps 1-2 and 6 are as above with the first and last
contact rows in place of the first and last samples, step 3 plunges to the first contact row's depth, and steps 4-5
are replaced by the further contact rows (`dwell_steps` is not used). Without a technique (both None) the strokes are
planned as steps 1-6 over the glyph's own medians.

Planned depth of a row = max(0, paper top - row z); its stroke index is the stroke's when the depth is positive,
otherwise -1. `depth_lead_steps` > 0 shifts the commanded z (not xy) earlier by that many rows: row t is commanded
the z of planned row t + lead (the last row's beyond the end), a lag-aware target for the position servo (ISSUE-012).
`BrushPlan.depth` stays the planned depth of each row.

The rows are converted with `CanvasMap.to_burger`, so `EpisodeRunner` maps them back to the UR3 painter frame.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph, GlyphStroke
from ur3_draw.brush.footprint_protocol import FootprintModel
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.press_planner import PressPlanner, PressProfile
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler, StrokeSamples
from ur3_draw.brush_planning.stroke_technique import StrokeTechnique, StrokeTechniquePlanner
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
    samples: StrokeSamples  # the samples written forward, one row each (with a technique: the body samples)
    profile: PressProfile  # their profile; `depth` is the planned depth of their rows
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


@dataclass(frozen=True)
class _StrokePlan:
    """One stroke before its rows are laid out; `technique` is None without a technique."""
    glyph: int
    stroke: int
    samples: StrokeSamples
    profile: PressProfile
    technique: StrokeTechnique | None


class BrushTargetBuilder:
    def __init__(self, profiler: StrokeProfiler, planner: PressPlanner, model: FootprintModel,
                 canvas: CanvasConfig, motion: MotionSettings, technique: StrokeTechniquePlanner | None = None,
                 ends: StrokeEndAnalyzer | None = None) -> None:
        """`technique` and `ends`: both given (stroke-end technique) or both None (no technique)."""
        if (technique is None) != (ends is None):
            raise ValueError("technique and ends are given together or not at all")
        self.profiler = profiler
        self.planner = planner
        self.model = model
        self.canvas = canvas
        self.motion = motion
        self.technique = technique
        self.ends = ends

    def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]]) -> BrushPlan:
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        planned = [self._plan_stroke(g, s, stroke, placement)
                   for g, (glyph, placement) in enumerate(glyphs) for s, stroke in enumerate(glyph.strokes)]
        if not planned:
            raise ValueError("no strokes to plan")
        first = planned[0].samples.xy[0] if planned[0].technique is None else self._contact(planned[0])[0][0]
        rows = _Rows(np.array([first[0], first[1], top + m.lift_height]))
        strokes = []
        for p in planned:
            if p.technique is None:
                sample_rows = self._lay_out(rows, p.samples, p.profile)
            else:
                sample_rows = self._lay_out_technique(rows, p)
            strokes.append(PlannedStroke(glyph=p.glyph, stroke=p.stroke, samples=p.samples, profile=p.profile,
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

    def _plan_stroke(self, g: int, s: int, stroke: GlyphStroke, placement: GlyphPlacement) -> _StrokePlan:
        spacing = self.motion.spacing
        if self.technique is None or self.ends is None:
            samples = self.profiler.samples(stroke, placement, spacing)
            return _StrokePlan(glyph=g, stroke=s, samples=samples, profile=self.planner.profile(samples, self.model),
                               technique=None)
        ends = self.ends.analyze(stroke)
        extended = self.profiler.samples(GlyphStroke(outline=stroke.outline, median=ends.median), placement, spacing)
        technique = self.technique.plan(extended, ends, placement.size, self.planner, self.model)
        return _StrokePlan(glyph=g, stroke=s, samples=technique.samples, profile=technique.profile,
                           technique=technique)

    def _lay_out(self, rows: _Rows, samples: StrokeSamples, profile: PressProfile) -> list[int]:
        """Steps 1-6 of one stroke without a technique; the row of each sample."""
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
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
        return sample_rows

    def _lay_out_technique(self, rows: _Rows, p: _StrokePlan) -> list[int]:
        """One stroke with a technique: travel and approach to above the first contact row, plunge to its depth, the
        further contact rows, rise from the last one; the row of each body sample."""
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        xy, depth, body = self._contact(p)
        rows.go(np.array([xy[0, 0], xy[0, 1], top + m.lift_height]), m.travel_step)
        rows.go(np.array([xy[0, 0], xy[0, 1], top + m.approach_height]), m.travel_step)
        rows.go(np.array([xy[0, 0], xy[0, 1], top]), m.approach_step)
        rows.go(np.array([xy[0, 0], xy[0, 1], top - depth[0]]), m.plunge_step)
        contact_rows = [len(rows.rows) - 1]
        for k in range(1, len(xy)):
            contact_rows.append(rows.add(np.array([xy[k, 0], xy[k, 1], top - depth[k]])))
        rows.go(np.array([xy[-1, 0], xy[-1, 1], top + m.approach_height]), m.rise_step)
        rows.go(np.array([xy[-1, 0], xy[-1, 1], top + m.lift_height]), m.travel_step)
        return [contact_rows[int(k)] for k in body]

    @staticmethod
    def _contact(p: _StrokePlan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(K, 2) xy and (K,) depth of a technique stroke's contact rows (entry, body, exit) and the positions of the
        body samples' rows among them."""
        t = p.technique
        if t is None:
            raise ValueError("a stroke without a technique has no contact rows")
        xy = np.concatenate([t.entry.xy, t.body.xy, t.exit.xy])
        depth = np.concatenate([t.entry.depth, t.body.depth, t.exit.depth])
        return xy, depth, len(t.entry.depth) + t.sample_rows
