"""Placement and brush plan of one glyph on the canvas.

`GlyphPlanner(cell, motion, planner_mode, technique, contact_path)`:
- `placement(size)`: `GlyphPlacement.centred` on the canvas centre (`configs/canvas.json` `ur3_centre_xy`) with an em
  box of side `size` (m);
- `plan(glyph, placement, adjustment)`: `BrushTargetBuilder` with `StrokeProfiler`, `PressPlanner` (`planner_mode`
  "naive" or "direction", `INK_SUBSTEPS` footprint updates per sample interval, as `BrushInk`), the brush's footprint
  model (`build_footprint_model(cell.brush, INK_SUBSTEP_DT)`, the model `BrushInk` stamps) and `motion` ->
  `BrushPlan`. With `technique` settings (technique "ends"), the builder also gets `StrokeTechniquePlanner(technique)`
  and `StrokeEndAnalyzer(StrokeEndSettings.default())`; with None (technique "none") neither. With `contact_path`
  settings (the dragged model only), the builder also gets `ContactPathPlanner(motion.spacing,
  contact_path.arc_threshold_deg)`: the handle leads the dragged contact along the samples
  (`ur3_draw/brush_planning/contact_path.py`); with None the handle runs on the samples;
- with an `adjustment` (`GlyphAdjustment`, `ur3_draw/brush_planning/stroke_adjustment.py`) of the glyph, the plan is
  built by a builder with the same components except the profiler and the end analyser, which are replaced by
  `AdjustedProfiler` and `AdjustedEndAnalyzer`: the profiler returns `GlyphAdjustment.apply` of each stroke's samples
  (before the press planner inverts their widths), the analyser `GlyphAdjustment.ends` of each stroke's ends. The
  builder passes a stroke to both as a `GlyphStroke` carrying the glyph stroke's own outline array (`target_builder.py`
  `_plan_stroke`); the adapters take the stroke index from that array's identity among the glyph's strokes and raise
  `ValueError` when it is not exactly one of them. With None the planner's own builder plans the glyph; a record
  without strokes or with neutral adjustments only gives the same arrays;
- `planner_record`: the planner's mode and substeps, the `planner` episode attribute;
- `motion_record`: the `motion` episode attribute: the `MotionSettings` fields, `technique` ("none" or "ends"), and
  `technique_settings` and `end_settings` (the `TechniqueSettings` and `StrokeEndSettings` fields; None for "none");
  with a contact path also `contact_path` (the `ContactPathSettings` fields), absent without one, so plans without a
  contact path keep their record.

`ADOPTED_MOTION` is the motion adopted from the Phase 4 measurements (`docs/ur3_brush.md` → Brush planning): samples
2 mm apart (4 cm/s), travel 4 mm per row at a lift height of 45 mm, slow approach from 8 mm at 2 mm per row, plunge and
rise 0.5 mm per row, a dwell of 2 rows at the first sample, no depth lead.
"""

from dataclasses import asdict

import numpy as np

from glyph_sources.glyph import Glyph, GlyphStroke
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_planning.contact_path import ContactPathPlanner, ContactPathSettings
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.press_planner import PressPlanner
from ur3_draw.brush_planning.stroke_adjustment import GlyphAdjustment
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer, StrokeEndSettings, StrokeEnds
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler, StrokeSamples
from ur3_draw.brush_planning.stroke_technique import StrokeTechniquePlanner, TechniqueSettings
from ur3_draw.brush_planning.target_builder import BrushPlan, BrushTargetBuilder, MotionSettings
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, INK_SUBSTEPS
from ur3_draw.runtime.drawing_rig import Workcell

PLANNER_MODES: tuple[str, str] = ("naive", "direction")
ADOPTED_MOTION: MotionSettings = MotionSettings(spacing=0.002, travel_step=0.004, lift_height=0.045,
                                                approach_height=0.008, approach_step=0.002, plunge_step=0.0005,
                                                rise_step=0.0005, dwell_steps=2, depth_lead_steps=0)


def stroke_index(glyph: Glyph, stroke: GlyphStroke) -> int:
    """Index of the glyph stroke whose outline array is `stroke.outline` (the same object)."""
    found = [k for k, s in enumerate(glyph.strokes) if s.outline is stroke.outline]
    if len(found) != 1:
        raise ValueError(f"stroke outline matches {len(found)} strokes of {glyph.font}:{glyph.char}, expected 1")
    return found[0]


class AdjustedProfiler(StrokeProfiler):
    """`StrokeProfiler` whose samples of a stroke of `glyph` are adjusted by `adjustment`."""

    def __init__(self, glyph: Glyph, adjustment: GlyphAdjustment) -> None:
        self.glyph = glyph
        self.adjustment = adjustment

    def samples(self, stroke: GlyphStroke, placement: GlyphPlacement, spacing: float) -> StrokeSamples:
        samples = super().samples(stroke, placement, spacing)
        return self.adjustment.apply(stroke_index(self.glyph, stroke), samples, spacing)


class AdjustedEndAnalyzer(StrokeEndAnalyzer):
    """`StrokeEndAnalyzer` whose entry and exit kinds of a stroke of `glyph` are overridden by `adjustment`."""

    def __init__(self, settings: StrokeEndSettings, glyph: Glyph, adjustment: GlyphAdjustment) -> None:
        super().__init__(settings)
        self.glyph = glyph
        self.adjustment = adjustment

    def analyze(self, stroke: GlyphStroke) -> StrokeEnds:
        return self.adjustment.ends(stroke_index(self.glyph, stroke), super().analyze(stroke))


class GlyphPlanner:
    def __init__(self, cell: Workcell, motion: MotionSettings, planner_mode: str,
                 technique: TechniqueSettings | None = None,
                 contact_path: ContactPathSettings | None = None) -> None:
        if planner_mode not in PLANNER_MODES:
            raise ValueError(f"planner {planner_mode!r}, expected one of {PLANNER_MODES}")
        self.cell = cell
        self.motion = motion
        self.planner_record: dict[str, str | int] = dict(mode=planner_mode, substeps=INK_SUBSTEPS)
        end_settings = StrokeEndSettings.default()
        self.motion_record: dict[str, object] = dict(
            **asdict(motion), technique="none" if technique is None else "ends",
            technique_settings=None if technique is None else asdict(technique),
            end_settings=None if technique is None else asdict(end_settings))
        if contact_path is not None:
            self.motion_record["contact_path"] = asdict(contact_path)
        planner = PressPlanner(cell.brush, direction=planner_mode == "direction", substeps=INK_SUBSTEPS)
        self.builder = BrushTargetBuilder(
            StrokeProfiler(), planner, build_footprint_model(cell.brush, INK_SUBSTEP_DT), cell.canvas, motion,
            None if technique is None else StrokeTechniquePlanner(technique),
            None if technique is None else StrokeEndAnalyzer(end_settings),
            None if contact_path is None else ContactPathPlanner(motion.spacing, contact_path.arc_threshold_deg))

    def placement(self, size: float) -> GlyphPlacement:
        return GlyphPlacement.centred(np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy), size)

    def plan(self, glyph: Glyph, placement: GlyphPlacement, adjustment: GlyphAdjustment | None = None) -> BrushPlan:
        if adjustment is None:
            return self.builder.build([(glyph, placement)])
        adjustment.check_glyph(glyph.font, glyph.char, len(glyph.strokes))
        b = self.builder
        ends = None if b.ends is None else AdjustedEndAnalyzer(b.ends.settings, glyph, adjustment)
        builder = BrushTargetBuilder(AdjustedProfiler(glyph, adjustment), b.planner, b.model, b.canvas, b.motion,
                                     b.technique, ends, b.contact_path)
        return builder.build([(glyph, placement)])
