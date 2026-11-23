"""Brush target rows for one episode: glyph strokes -> press depths -> tool-tip targets in BURGER's painter frame.

The press depths are `PressPlanner.profile` of the stroke samples with the builder's `FootprintModel` (the brush's
model, `build_footprint_model`).

`BrushTargetBuilder.build(glyphs, adjustments)` plans the glyphs' strokes in order, each stroke as (UR3 painter frame,
z = paper top - press depth, one row per control step):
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

With a contact path (`contact_path` given, the dragged model only: `BrushConfig.dragged` sets the lag), the rows of
step 5 (and the technique's contact rows) place the handle so that the dragged contact follows the samples
(`ContactPathPlanner`, `ur3_draw/brush_planning/contact_path.py`). The contact samples of a stroke are its written
samples: without a technique the samples, with a technique the entry samples, the body samples and the exit samples
(the rows of `StrokeTechnique` that move); the rows held at a sample (the dwell of step 4; the technique's press,
dwell and hold rows) follow that sample's row. Lag at depth d: r(d) = lag_touch + k_lag min(d, max_depth) (d >= 0).
Per stroke, with u the deflection the brush keeps from the previous stroke (the planning model's deflection after
`reset` for the first stroke of the plan) and t_0 the lead direction of the first contact sample c_0 at depth d_0:
1. travel and approach (steps 1-2) to above the touch-down point h = c_0 - r(d_t) u, d_t = min(`plunge_step`, d_0),
   and one row down to depth d_t there: the contact touches down on c_0 (`DraggedFootprintModel` step 2);
2. at d_t the handle swings about c_0 on the circle of radius r(d_t) from -u to t_0 (`ContactPathPlanner
   .arc_directions`, the shorter way), then plunges to d_0 at `plunge_step` per row with the handle at
   c_0 + r(d) t_0, so the contact stays planted while the lag grows; the last plunge row is the first contact row;
3. per contact sample: its `ContactRows` row, the rows held at it (depth d' at c_k + r(d') t_k, t_k the lead
   direction of its row), then its arc rows;
4. rise: from the last row's depth d_L to 0 at `rise_step` per row with the handle at c + r(d) t (c and t of the last
   contact sample), so the contact stays planted while the lag shrinks; then up to `approach_height` at `rise_step`
   and to `lift_height` at `travel_step` per row. The kept deflection for the next stroke is -t of the last pressed
   row.
A stroke whose first contact sample has depth 0 skips steps 1-2 (approach to above its first row; the brush touches
down at the first pressed row with the kept deflection).

Adjustments (`adjustments`, one `GlyphAdjustment` or None per glyph, `ur3_draw/brush_planning/stroke_adjustment.py`;
None for the whole list: no glyph is adjusted): each record is checked against its glyph (`check_glyph`), and stroke s
of a glyph with a record is planned with the record's adjustment of stroke s, by its index s in the glyph's stroke
order: its `StrokeEnds` are `GlyphAdjustment.ends(s, ...)` of the analyser's (the kinds the technique plans), and its
samples (over the extended median with a technique, over the glyph's median without) are `GlyphAdjustment.apply(s,
...)` of the profiler's, before the press planner inverts their widths. A glyph without a record, a record without
strokes or one of neutral adjustments gives the rows of no record.

Planned depth of a row = max(0, paper top - row z); its stroke index is the stroke's when the depth is positive,
otherwise -1. `depth_lead_steps` > 0 shifts the commanded z (not xy) earlier by that many rows: row t is commanded
the z of planned row t + lead (the last row's beyond the end), a lag-aware target for the position servo (ISSUE-012).
`BrushPlan.depth` stays the planned depth of each row.

`BrushPlan.yaw` is the tool's yaw offset per row (rad, about the vertical brush axis, counter-clockwise in world xy)
from `CanvasConfig.pen_yaw`: the episode runner's IK target of row t is `PenIK.pen_down_quat(pen_yaw + yaw[t])` and
the ideal-tracking replay gives the footprint model the yaw pen_yaw + yaw[t] (`PlanInkReplay`). `build` plans no
twist: the yaw offset is 0 on every row.

The rows are converted with `CanvasMap.to_burger`, so `EpisodeRunner` maps them back to the UR3 painter frame.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph, GlyphStroke
from ur3_draw.brush.footprint_protocol import FootprintModel
from ur3_draw.brush_planning.contact_path import ContactPathPlanner, ContactRows
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.press_planner import PressPlanner, PressProfile
from ur3_draw.brush_planning.stroke_adjustment import GlyphAdjustment
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler, StrokeSamples
from ur3_draw.brush_planning.stroke_technique import StrokeTechnique, StrokeTechniquePlanner
from ur3_draw.config.canvas_config import CanvasConfig

AIR: int = -1
SAME_POINT: float = 1e-12  # m, a segment shorter than this adds no row
ROW_EPS: float = 1e-9  # rounding tolerance of row counts
DEFLECTION_PROBE: float = 0.001  # m, depth of the touch-down that reads the planning model's deflection after reset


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
    yaw: np.ndarray  # (T,) rad, tool yaw offset from `CanvasConfig.pen_yaw` per row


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
class _ContactPath:
    """The contact samples of one stroke and their handle rows (with a contact path)."""
    xy: np.ndarray  # (K, 2) painter m, the written samples: entry, body, exit
    held: tuple[np.ndarray, ...]  # (K,) depths (m) of the rows held at each contact sample after its row
    body: np.ndarray  # (N,) int, position of each body sample among the contact samples
    rows: ContactRows


@dataclass(frozen=True)
class _StrokePlan:
    """One stroke before its rows are laid out; `technique` is None without a technique, `contact` without a contact
    path."""
    glyph: int
    stroke: int
    samples: StrokeSamples
    profile: PressProfile
    technique: StrokeTechnique | None
    contact: _ContactPath | None


class BrushTargetBuilder:
    def __init__(self, profiler: StrokeProfiler, planner: PressPlanner, model: FootprintModel,
                 canvas: CanvasConfig, motion: MotionSettings, technique: StrokeTechniquePlanner | None = None,
                 ends: StrokeEndAnalyzer | None = None, contact_path: ContactPathPlanner | None = None) -> None:
        """`technique` and `ends`: both given (stroke-end technique) or both None (no technique). `contact_path`: the
        handle rows of the dragged model (`planner.config.dragged` must be set), or None (rows on the samples)."""
        if (technique is None) != (ends is None):
            raise ValueError("technique and ends are given together or not at all")
        if contact_path is not None and planner.config.dragged is None:
            raise ValueError("a contact path needs the dragged model's lag (BrushConfig.dragged)")
        self.profiler = profiler
        self.planner = planner
        self.model = model
        self.canvas = canvas
        self.motion = motion
        self.technique = technique
        self.ends = ends
        self.contact_path = contact_path

    def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]],
              adjustments: list[GlyphAdjustment | None] | None = None) -> BrushPlan:
        """`adjustments`: one record or None per glyph of `glyphs`; None: no glyph is adjusted."""
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        records: list[GlyphAdjustment | None] = [None] * len(glyphs) if adjustments is None else list(adjustments)
        if len(records) != len(glyphs):
            raise ValueError(f"{len(records)} adjustments for {len(glyphs)} glyphs")
        for (glyph, _), record in zip(glyphs, records):
            if record is not None:
                record.check_glyph(glyph.font, glyph.char, len(glyph.strokes))
        planned = [self._plan_stroke(g, s, stroke, placement, record)
                   for g, ((glyph, placement), record) in enumerate(zip(glyphs, records))
                   for s, stroke in enumerate(glyph.strokes)]
        if not planned:
            raise ValueError("no strokes to plan")
        kept = self._reset_deflection() if self.contact_path is not None else np.zeros(2)
        if planned[0].contact is not None:
            first = self._touch_down(planned[0].contact, kept)[0]
        elif planned[0].technique is None:
            first = planned[0].samples.xy[0]
        else:
            first = self._contact(planned[0])[0][0]
        rows = _Rows(np.array([first[0], first[1], top + m.lift_height]))
        strokes = []
        for p in planned:
            if p.contact is not None:
                sample_rows, kept = self._lay_out_contact(rows, p.contact, kept)
            elif p.technique is None:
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
                         stroke_index=stroke_index, strokes=tuple(strokes), yaw=np.zeros(len(painter)))

    def _plan_stroke(self, g: int, s: int, stroke: GlyphStroke, placement: GlyphPlacement,
                     adjustment: GlyphAdjustment | None) -> _StrokePlan:
        """Stroke `s` of glyph `g`, with `adjustment`'s edits of stroke index `s` when a record is given."""
        spacing = self.motion.spacing
        if self.technique is None or self.ends is None:
            samples = self.profiler.samples(stroke, placement, spacing)
            if adjustment is not None:
                samples = adjustment.apply(s, samples, spacing)
            profile = self.planner.profile(samples, self.model)
            contact = None
            if self.contact_path is not None:
                held = [np.zeros(0) for _ in range(len(samples.xy))]
                held[0] = np.full(self.motion.dwell_steps, profile.depth[0])
                contact = self._contact_path_of(samples.xy, profile.depth, held,
                                                np.arange(len(samples.xy), dtype=np.int64))
            return _StrokePlan(glyph=g, stroke=s, samples=samples, profile=profile, technique=None, contact=contact)
        ends = self.ends.analyze(stroke)
        if adjustment is not None:
            ends = adjustment.ends(s, ends)
        extended = self.profiler.samples(GlyphStroke(outline=stroke.outline, median=ends.median), placement, spacing)
        if adjustment is not None:
            extended = adjustment.apply(s, extended, spacing)
        technique = self.technique.plan(extended, ends, placement.size, self.planner, self.model)
        contact = None
        if self.contact_path is not None:
            t = technique
            entry, body, exit_rows = len(t.entry.depth), len(t.sample_rows), len(t.exit.depth)
            stop = np.r_[t.sample_rows[1:], len(t.body.depth)]
            held = ([np.zeros(0) for _ in range(entry)]
                    + [t.body.depth[a + 1:b] for a, b in zip(t.sample_rows, stop)]
                    + [np.zeros(0) for _ in range(exit_rows)])
            contact = self._contact_path_of(
                np.concatenate([t.entry.xy, t.body.xy[t.sample_rows], t.exit.xy]),
                np.concatenate([t.entry.depth, t.body.depth[t.sample_rows], t.exit.depth]), held,
                entry + np.arange(body, dtype=np.int64))
        return _StrokePlan(glyph=g, stroke=s, samples=technique.samples, profile=technique.profile,
                           technique=technique, contact=contact)

    def _contact_path_of(self, xy: np.ndarray, depth: np.ndarray, held: list[np.ndarray],
                         body: np.ndarray) -> _ContactPath:
        if self.contact_path is None:
            raise ValueError("no contact path planner")
        return _ContactPath(xy=np.asarray(xy, dtype=float), held=tuple(held), body=body,
                            rows=self.contact_path.handle_rows(xy, depth, self._lag(depth)))

    def _lag(self, depth: np.ndarray | float) -> np.ndarray:
        """Dragged contact lag (m) at press depth `depth` (m): lag_touch + k_lag min(max(d, 0), max_depth)."""
        config = self.planner.config
        dragged = config.dragged
        if dragged is None:
            raise ValueError("the lag needs the dragged model (BrushConfig.dragged)")
        d = np.clip(np.asarray(depth, dtype=float), 0.0, config.max_depth)
        return dragged.lag_touch + dragged.k_lag * d

    def _reset_deflection(self) -> np.ndarray:
        """(2,) unit deflection of the planning model after `reset`: the bristle direction of a touch-down footprint
        (the dragged model touches down along its kept deflection). The model is reset again afterwards."""
        self.model.reset()
        footprint = self.model.advance(np.zeros(2), DEFLECTION_PROBE)
        self.model.reset()
        if footprint is None:
            raise ValueError("the planning model gave no touch-down footprint")
        return np.asarray(footprint.bristle_dir, dtype=float)

    def _touch_down(self, path: _ContactPath, kept: np.ndarray) -> tuple[np.ndarray, float]:
        """Handle xy (2,) above which a contact path's stroke starts, and the touch-down depth: with the kept
        deflection `kept` the contact lands on the first contact sample at depth min(`plunge_step`, d_0); with
        d_0 = 0 the stroke starts above its first row and the depth is 0."""
        d0 = float(path.rows.depth[0])
        if d0 <= 0.0:
            return path.rows.handle_xy[0].copy(), 0.0
        touch = min(self.motion.plunge_step, d0)
        return path.xy[0] - float(self._lag(touch)) * kept, touch

    def _lay_out_contact(self, rows: _Rows, path: _ContactPath, kept: np.ndarray) -> tuple[list[int], np.ndarray]:
        """One stroke with a contact path (module docstring, steps 1-4); the row of each body sample and the
        deflection kept for the next stroke."""
        if self.contact_path is None:
            raise ValueError("no contact path planner")
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        cr = path.rows
        c = path.xy
        lead = (cr.handle_xy - c[cr.sample_of_row]) / self._lag(cr.depth)[:, None]
        d0 = float(cr.depth[0])
        start, touch = self._touch_down(path, kept)
        rows.go(np.array([start[0], start[1], top + m.lift_height]), m.travel_step)
        rows.go(np.array([start[0], start[1], top + m.approach_height]), m.travel_step)
        rows.go(np.array([start[0], start[1], top]), m.approach_step)
        if d0 > 0.0:
            rows.add(np.array([start[0], start[1], top - touch]))
            radius = float(self._lag(touch))
            turn = ContactPathPlanner.signed_angle(-kept, lead[0])
            for direction in self.contact_path.arc_directions(-kept, turn, radius):
                xy = c[0] + radius * direction
                rows.add(np.array([xy[0], xy[1], top - touch]))
            n = int(np.ceil((d0 - touch) / m.plunge_step - ROW_EPS))
            for j in range(1, n + 1):
                d = touch + (d0 - touch) * j / n
                xy = c[0] + float(self._lag(d)) * lead[0]
                rows.add(np.array([xy[0], xy[1], top - d]))
        contact_rows = []
        pressed_lead = kept * -1.0
        for k in range(len(c)):
            served = np.flatnonzero(cr.sample_of_row == k)
            main = int(served[0])
            if k > 0:
                rows.add(np.array([cr.handle_xy[main, 0], cr.handle_xy[main, 1], top - cr.depth[main]]))
            contact_rows.append(len(rows.rows) - 1)
            if cr.depth[main] > 0.0:
                pressed_lead = lead[main]
            for d in path.held[k]:
                xy = c[k] + float(self._lag(d)) * lead[main]
                rows.add(np.array([xy[0], xy[1], top - d]))
                if d > 0.0:
                    pressed_lead = lead[main]
            for i in served[1:]:
                rows.add(np.array([cr.handle_xy[i, 0], cr.handle_xy[i, 1], top - cr.depth[i]]))
                if cr.depth[i] > 0.0:
                    pressed_lead = lead[i]
        last = rows.rows[-1]
        last_depth = max(0.0, top - float(last[2]))
        end = c[cr.sample_of_row[-1]]
        end_lead = lead[-1]
        n = int(np.ceil(last_depth / m.rise_step - ROW_EPS))
        for j in range(1, n + 1):
            d = last_depth * (1.0 - j / n)
            xy = end + float(self._lag(d)) * end_lead
            rows.add(np.array([xy[0], xy[1], top - d]))
        if n > 0:
            pressed_lead = end_lead
        final = rows.rows[-1]
        rows.go(np.array([final[0], final[1], top + m.approach_height]), m.rise_step)
        rows.go(np.array([final[0], final[1], top + m.lift_height]), m.travel_step)
        return [contact_rows[int(k)] for k in path.body], -pressed_lead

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
