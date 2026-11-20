"""Placement and brush plan of one glyph on the canvas.

`GlyphPlanner(cell, motion, planner_mode)`:
- `placement(size)`: `GlyphPlacement.centred` on the canvas centre (`configs/canvas.json` `ur3_centre_xy`) with an em
  box of side `size` (m);
- `plan(glyph, placement)`: `BrushTargetBuilder` with `StrokeProfiler`, `PressPlanner` (`planner_mode` "naive" or
  "direction", `INK_SUBSTEPS` footprint updates per sample interval, as `BrushInk`), the brush's
  `BrushFootprintModel` and `motion` -> `BrushPlan`;
- `planner_record`: the planner's mode and substeps, the `planner` episode attribute.

`ADOPTED_MOTION` is the motion adopted from the Phase 4 measurements (`docs/ur3_brush.md` → Brush planning): samples
2 mm apart (4 cm/s), travel 4 mm per row at a lift height of 45 mm, slow approach from 8 mm at 2 mm per row, plunge and
rise 0.5 mm per row, a dwell of 2 rows at the first sample, no depth lead.
"""

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.press_planner import PressPlanner
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler
from ur3_draw.brush_planning.target_builder import BrushPlan, BrushTargetBuilder, MotionSettings
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS
from ur3_draw.runtime.drawing_rig import Workcell

PLANNER_MODES: tuple[str, str] = ("naive", "direction")
ADOPTED_MOTION: MotionSettings = MotionSettings(spacing=0.002, travel_step=0.004, lift_height=0.045,
                                                approach_height=0.008, approach_step=0.002, plunge_step=0.0005,
                                                rise_step=0.0005, dwell_steps=2, depth_lead_steps=0)


class GlyphPlanner:
    def __init__(self, cell: Workcell, motion: MotionSettings, planner_mode: str) -> None:
        if planner_mode not in PLANNER_MODES:
            raise ValueError(f"planner {planner_mode!r}, expected one of {PLANNER_MODES}")
        self.cell = cell
        self.motion = motion
        self.planner_record: dict[str, str | int] = dict(mode=planner_mode, substeps=INK_SUBSTEPS)
        planner = PressPlanner(cell.brush, direction=planner_mode == "direction", substeps=INK_SUBSTEPS)
        self.builder = BrushTargetBuilder(StrokeProfiler(), planner, BrushFootprintModel(cell.brush), cell.canvas,
                                          motion)

    def placement(self, size: float) -> GlyphPlacement:
        return GlyphPlacement.centred(np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy), size)

    def plan(self, glyph: Glyph, placement: GlyphPlacement) -> BrushPlan:
        return self.builder.build([(glyph, placement)])
