"""The glyph planner's plan of a glyph in the brush-learning canvas frame.

`PlannedGlyphBuilder(root, brush, settings)` builds the planner of `scripts/refine_glyphs.py prepare`
(`GlyphPlanner` with `ADOPTED_MOTION`, `PlannerSettings`: the press planner mode, the stroke-end technique "ends" with
`TechniqueSettings.default()` except reverse and return lengths and head factor, the contact path; no arm-lag rows,
no adjustment). The defaults are the settings of `runs/realism/round1/replay_fix/brush_after` (direction planner,
reverse and return 1.0, head factor 1.2, contact path). `build(glyph)`:
1. the plan (`GlyphPlanner.plan`) with the em box of `em_mm` placed by `GlyphPlanner.placement`;
2. the rows' tips (`PlanInkReplay.tips_world`: pressed rows at paper top - depth, air rows at their commanded
   height) mapped back to the em box through the placement (painter x = top-left x + size * em y, painter y =
   top-left y + size * em x) and on to the canvas (x = `origin_mm` + `em_mm` * em x, y likewise), the depth in mm
   (paper top - tip z; negative in the air);
3. the glyph target: the given raster (`target`, e.g. the image a skeleton glyph came from) or the union of the
   strokes' outlines on the canvas raster (`GlyphTaskBuilder.from_glyph`).
The plans have no yaw changes (the stepper's handle does not twist); `build` refuses a plan with one.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush_learning.canvas_frame import MM_PER_M
from ur3_draw.brush_learning.glyph_strokes import GlyphTaskBuilder
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import Workcell


@dataclass(frozen=True)
class PlannerSettings:
    mode: str = "direction"
    reverse_length: float = 1.0
    return_length: float = 1.0
    head_factor: float = 1.2
    contact_path: bool = True


@dataclass(frozen=True)
class PlannedGlyph:
    name: str
    rows: np.ndarray  # (T, 3) canvas x, y mm and depth mm (negative in the air)
    stroke_index: np.ndarray  # (T,) the plan's stroke index, -1 in the air
    target: np.ndarray  # canvas raster, bool


class PlannedGlyphBuilder:
    def __init__(self, root: Path, brush: BrushConfig, settings: PlannerSettings, canvas_mm: float, em_mm: float,
                 origin_mm: float) -> None:
        cell = Workcell(root, brush)
        self.cell = cell
        technique = replace(TechniqueSettings.default(), reverse_length=settings.reverse_length,
                            return_length=settings.return_length, head_factor=settings.head_factor)
        contact = ContactPathSettings.default() if settings.contact_path else None
        self.planner = GlyphPlanner(cell, ADOPTED_MOTION, settings.mode, technique, contact, None)
        self.placement = self.planner.placement(em_mm / MM_PER_M)
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.tasks = GlyphTaskBuilder(canvas_mm, brush.paper_px_per_m / MM_PER_M, em_mm, origin_mm)
        self.em_mm = em_mm
        self.origin_mm = origin_mm

    def build(self, glyph: Glyph, name: str | None = None, target: np.ndarray | None = None) -> PlannedGlyph:
        plan = self.planner.plan(glyph, self.placement, None)
        if np.any(plan.yaw != 0.0):
            raise ValueError(f"{glyph.char}: the plan twists the handle; the stepper does not")
        world = self.replay.tips_world(plan)
        painter = self.cell.frame.to_painter(world)
        top_left = self.placement.top_left_xy
        em_y = (painter[:, 0] - top_left[0]) / self.placement.size
        em_x = (painter[:, 1] - top_left[1]) / self.placement.size
        rows = np.stack([self.origin_mm + self.em_mm * em_x, self.origin_mm + self.em_mm * em_y,
                         (self.cell.paper_top - world[:, 2]) * MM_PER_M], axis=1)
        if target is None:
            target = self.tasks.from_glyph(glyph).target
        return PlannedGlyph(name=name or f"{glyph.font}:{glyph.char}", rows=rows,
                            stroke_index=np.asarray(plan.stroke_index), target=target)
