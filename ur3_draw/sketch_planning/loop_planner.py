"""Loop planner: a pencil sketch of a target's subject built in k steps that each look at the drawing so far and
hatch where it is still lighter than the goal, coarse to fine.

`LoopPlanner(settings, pencil, cell).plan(target, placement)` -> `SketchStrokes`; the target must have a subject
(`TargetImage.subject`, `ValueError` otherwise):
0. Ceiling and goal: top = `PencilLayer.stacked(max(forces), spacings of the first dark_layers steps)` / the goal's
   `base_gain`, so that the goal's flat darkest areas (`base_gain` x top) take `dark_layers` layers at the largest
   force; goal = `ToneGoal(settings.goal).goal(target, px_per_m, top)` (0 outside the subject). The remapped target
   T' = top x `ToneGoal.mapped(target)` (the whole image) gives the contours (`ContourLines` with `line_map`,
   `contour_tolerance`, `min_contour_length`), of which the pieces within `contour_reach` of the subject at least
   `min_contour_length` long are kept (sampled every `CONTOUR_SAMPLE` to cut them, then simplified again with
   Ramer-Douglas-Peucker at `contour_tolerance`, so a piece has the vertices of a traced contour, not one every
   sample; the longest `max_strokes` when there are more), and the direction zones (`HatchDirections` with the
   direction settings) from those pieces. Contours are drawn first, in `StrokeOrder` order improved by 2-opt, at
   `contour_force` (`SketchStroke.forces` None: the row builder's force).
1. Steps: `LoopSchedule.geometric(steps, scale_max, scale_min, spacing_max, spacing_min, turns)`. For step s:
   a. drawing: the planner's own `PencilInk` holds the graphite of the strokes so far (fed the rows of each new group
      of strokes, `GlideTargetBuilder` with `glide` and `PlanInkReplay.tips_world` / `yaws`; the pencil deposits only
      while pressed, so feeding the groups one after the other gives the graphite of replaying them together); its paper
      tone on the target's window (`SketchBox`), blurred with `SAMPLE_SIGMA` against aliasing and sampled bilinearly
      at the target's pixel centres;
   b. region and force bands: `ForceRegions(forces, margin, detail_area, detail_delta, compare_eps).regions(step,
      goal, drawing)` (the comparison at the step's scale is done there);
   c. lines: `RegionLines(max_hatch_gap, tip_radius, coverage_area, min_line).lines(step, regions, zones, T',
      placement)`, each line a hatch stroke with `layer` = s whose segments take their bands' forces (the force
      changes along the stroke where the line crosses a band border);
   d. budget: when the step's lines exceed what is left of `max_strokes`, the lines with the largest deficit
      (`StepRegions.deficit` at the line's midpoint) are kept up to the budget and the loop ends after this step;
   e. the step's strokes in `StrokeOrder` order from the last stroke drawn, improved by `StrokeOrder.improve`
      (2-opt with reversal; a reversed stroke keeps each segment's force).
2. Backdrop: `BackdropHatching(backdrop).strokes(subject, ToneGoal.whole(target, px_per_m, top), spacing of step 0,
   forces, min_line, placement, layer k)` in improved `StrokeOrder` order from the last stroke, up to what is left of
   `max_strokes`; drawn after the steps, not compared with the goal.
The plan is a deterministic function of the target, the placement, the settings, the pencil and the workcell.
`SketchStrokes.spacing_scale` is 1 (spacings are the schedule's); `dropped_contours` as `SketchPlanner`.

`LoopSettings.default()` holds the defaults (`docs/sketch_planning.md` → Loop planner); its motion is the level
planner's with `MOTION_SPACING` along a stroke and `MOTION_TRAVEL_STEP` in the air. The pencil's mark diameter
(2 `tip_radius`) must not exceed `max_mark_diameter` and the smallest spacing must exceed the mark diameter
(`ValueError` when the planner is made).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.measure import approximate_polygon

from draw_metrics.blurred_tone import BlurredTone
from sketch_targets.line_map import LineMapSettings
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.sketch_planning.backdrop_hatching import BackdropHatching, BackdropSettings
from ur3_draw.sketch_planning.glide_target_builder import GlideSettings, GlideTargetBuilder
from ur3_draw.sketch_planning.contour_lines import ContourLines
from ur3_draw.sketch_planning.force_regions import ForceRegions
from ur3_draw.sketch_planning.hatch_directions import HatchDirections
from ur3_draw.sketch_planning.loop_schedule import TURNS, LoopSchedule, LoopStep
from ur3_draw.sketch_planning.pencil_layer import PencilLayer
from ur3_draw.sketch_planning.region_lines import RegionLines
from ur3_draw.sketch_planning.sketch_episode import TONE_SCALE, SketchBox
from ur3_draw.sketch_planning.sketch_planner import (CONTOUR, CONTOUR_LAYER, HATCH, SketchSettings, SketchStroke,
                                                     SketchStrokes)
from ur3_draw.sketch_planning.stroke_order import StrokeOrder
from ur3_draw.sketch_planning.tone_goal import ToneGoal, ToneGoalSettings

KIND: str = "loop"
SAMPLE_SIGMA: float = 0.00025  # m, blur of the drawing before it is sampled on the target grid
CONTOUR_SAMPLE: float = 0.00025  # m, sample step along a contour when it is clipped to the subject
MOTION_SPACING: float = 0.002  # m per row along a stroke (4 cm/s at 20 Hz; docs/sketch_planning.md → Arm speed)
MOTION_TRAVEL_STEP: float = 0.01  # m per row in the air (20 cm/s)


@dataclass(frozen=True)
class LoopSettings:
    line_map: LineMapSettings  # contour source (`LineMap`)
    contour_tolerance: float  # m, Ramer-Douglas-Peucker tolerance of the contours
    min_contour_length: float  # m
    contour_force: float  # N, force of the contour strokes (the row builder's force)
    contour_reach: float  # m, contours are kept within this distance of the subject
    goal: ToneGoalSettings
    dark_layers: int  # layers at the largest force that make the goal's flat darkest areas
    steps: int  # k
    scale_max: float  # m, comparison and cleaning scale of the first step
    scale_min: float  # m, of the last step
    spacing_max: float  # m, line spacing of the first step
    spacing_min: float  # m, of the last step
    turns: tuple[float, ...]  # degrees, step directions relative to the zone angle, cycled
    forces: tuple[float, ...]  # N, ascending; the forces a region can take (`ForceRegions`)
    margin: float  # darkness (`ForceRegions`)
    detail_area: float  # m^2 (`ForceRegions`)
    detail_delta: float  # goal darkness (`ForceRegions`)
    compare_eps: float  # darkness^2, guided-filter regulariser of the comparison (`ForceRegions`)
    coverage_area: float  # m^2 (`RegionLines`)
    min_line: float  # m, shortest hatch line (`RegionLines`)
    direction_sigma: float  # m (`HatchDirections`)
    direction_min_weight: float  # mm
    background_deg: float
    direction_bin_deg: float
    min_zone_area: float  # m^2
    direction_grid_step: int  # px
    max_hatch_gap: float  # m (`RegionLines`)
    max_strokes: int
    backdrop: BackdropSettings
    glide: GlideSettings  # rows: landing and lifting in motion, arc hops (`GlideTargetBuilder`)
    max_mark_diameter: float  # m
    motion: MotionSettings

    @staticmethod
    def default() -> "LoopSettings":
        level = SketchSettings.default()
        return LoopSettings(
            line_map=LineMapSettings(epsilon=-0.005), contour_tolerance=level.contour_tolerance,
            min_contour_length=level.min_contour_length, contour_force=level.force, contour_reach=0.001,
            goal=ToneGoalSettings.default(), dark_layers=4, steps=16, scale_max=0.003, scale_min=0.0006,
            spacing_max=0.0012, spacing_min=0.00084, turns=TURNS, forces=(2.5, 4.0, 6.0), margin=0.03,
            detail_area=4e-6, detail_delta=0.03, compare_eps=0.0025,
            coverage_area=5e-7, min_line=0.002, direction_sigma=level.direction_sigma,
            direction_min_weight=level.direction_min_weight, background_deg=level.background_deg,
            direction_bin_deg=level.direction_bin_deg, min_zone_area=level.min_zone_area,
            direction_grid_step=level.direction_grid_step, max_hatch_gap=level.max_hatch_gap, max_strokes=4000,
            backdrop=BackdropSettings.default(), glide=GlideSettings.default(),
            max_mark_diameter=level.max_mark_diameter,
            motion=dataclasses.replace(level.motion, spacing=MOTION_SPACING, travel_step=MOTION_TRAVEL_STEP))

    def schedule(self) -> tuple[LoopStep, ...]:
        return LoopSchedule.geometric(self.steps, self.scale_max, self.scale_min, self.spacing_max, self.spacing_min,
                                      self.turns)


class LoopPlanner:
    def __init__(self, settings: LoopSettings, pencil: PencilConfig, cell: Workcell) -> None:
        mark = 2.0 * pencil.tip_radius
        if mark > settings.max_mark_diameter:
            raise ValueError(f"pencil mark diameter {mark} m exceeds max_mark_diameter {settings.max_mark_diameter} m")
        if settings.spacing_min <= mark:
            raise ValueError(f"spacing_min {settings.spacing_min} m must exceed the mark diameter {mark} m")
        if settings.max_strokes < 1:
            raise ValueError("max_strokes must be at least 1")
        if not 1 <= settings.dark_layers <= settings.steps or settings.contour_reach < 0.0:
            raise ValueError("1 <= dark_layers <= steps and contour_reach >= 0 required")
        pencil.depth_for(settings.contour_force)
        for force in settings.forces:
            pencil.depth_for(force)  # raises when the holder cannot give the force
        self.settings = settings
        self.pencil = pencil
        self.cell = cell
        self.tone_goal = ToneGoal(settings.goal)
        self.contours = ContourLines(settings.line_map, settings.contour_tolerance, settings.min_contour_length)
        self.directions = HatchDirections(settings.direction_sigma, settings.direction_min_weight,
                                          settings.background_deg, settings.direction_bin_deg, settings.min_zone_area,
                                          settings.direction_grid_step)
        self.regions = ForceRegions(settings.forces, settings.margin, settings.detail_area, settings.detail_delta,
                                    settings.compare_eps)
        self.lines = RegionLines(settings.max_hatch_gap, pencil.tip_radius, settings.coverage_area, settings.min_line)
        self.backdrop = BackdropHatching(settings.backdrop)
        self.builder = GlideTargetBuilder(cell.canvas, pencil, settings.motion, settings.contour_force, settings.glide)
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "pencil"), "pencil")

    def ceiling(self) -> float:
        """The goal's ceiling `top` (step 0): `dark_layers` layers at the largest force / the goal's base gain."""
        s = self.settings
        spacings = tuple(step.spacing for step in s.schedule()[:s.dark_layers])
        top = PencilLayer.stacked(max(s.forces), spacings) / s.goal.base_gain
        if top > 1.0:
            raise ValueError(f"ceiling {top:.3f} of {s.dark_layers} layers exceeds darkness 1")
        return top

    def settings_record(self) -> dict[str, object]:
        return dict(planner=KIND, **dataclasses.asdict(self.settings))

    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes:
        s = self.settings
        if target.subject is None:
            raise ValueError(f"target {target.name} has no subject")
        px_per_m = max(target.shape) / placement.size
        schedule = s.schedule()
        top = self.ceiling()
        goal = self.tone_goal.goal(target, px_per_m, top)
        remapped = dataclasses.replace(target, darkness=(top * self.tone_goal.mapped(target)).astype(np.float32))
        contours = self._clipped(self.contours.trace(remapped, placement), target.subject, placement, px_per_m)
        dropped = max(0, len(contours) - s.max_strokes)
        if dropped:
            lengths = [float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))) for c in contours]
            keep = sorted(sorted(range(len(contours)), key=lambda i: -lengths[i])[:s.max_strokes])
            contours = tuple(contours[i] for i in keep)
        zones = self.directions.zones(contours, remapped, placement)
        box = SketchBox(self.cell, self.pencil, placement, target.shape)
        strokes: list[SketchStroke] = []
        position: np.ndarray | None = None
        for stroke in self._ordered([SketchStroke(kind=CONTOUR, layer=CONTOUR_LAYER, points=c) for c in contours],
                                    position):
            strokes.append(stroke)
            position = stroke.points[-1]
        self.ink.reset()
        self._feed(strokes)
        for index, step in enumerate(schedule):
            drawn = self._drawn_on_grid(box, target.shape)
            regions = self.regions.regions(step, goal, drawn, px_per_m)
            lines = list(self.lines.lines(step, regions, zones, remapped, placement)) if regions.region.any() else []
            left = s.max_strokes - len(strokes)
            full = len(lines) > left
            if full:
                lines = sorted(lines, key=lambda line: -self._deficit_at(line.points, regions.deficit, placement,
                                                                          px_per_m))[:max(left, 0)]
            taken = [SketchStroke(kind=HATCH, layer=index, points=line.points,
                                  forces=tuple(regions.forces[b] for b in line.bands)) for line in lines]
            ordered = self._ordered(taken, position)
            strokes += ordered
            if ordered:
                position = ordered[-1].points[-1]
            self._feed(ordered)
            if full:
                break
        backdrop = self.backdrop.strokes(target.subject, self.tone_goal.whole(target, px_per_m, top),
                                         schedule[0].spacing, s.forces, s.min_line, placement, len(schedule))
        strokes += self._ordered(list(backdrop), position)[:max(0, s.max_strokes - len(strokes))]
        return SketchStrokes(strokes=tuple(strokes), max_strokes=s.max_strokes, spacing_scale=1.0,
                             dropped_contours=dropped)

    def _clipped(self, contours: tuple[np.ndarray, ...], subject: np.ndarray, placement: GlyphPlacement,
                 px_per_m: float) -> tuple[np.ndarray, ...]:
        """Pieces of `contours` within `contour_reach` of `subject`, at least `min_contour_length` long, simplified at
        `contour_tolerance` (step 0)."""
        near = distance_transform_edt(~subject) <= self.settings.contour_reach * px_per_m
        out = []
        for contour in contours:
            dense = [contour[0]]
            for a, b in zip(contour[:-1], contour[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / CONTOUR_SAMPLE)))
                dense += list(a + np.outer(np.arange(1, n + 1) / n, b - a))
            dense = np.array(dense)
            rows = np.clip(np.floor((dense[:, 0] - placement.top_left_xy[0]) * px_per_m).astype(np.int64), 0,
                           near.shape[0] - 1)
            cols = np.clip(np.floor((dense[:, 1] - placement.top_left_xy[1]) * px_per_m).astype(np.int64), 0,
                           near.shape[1] - 1)
            inside = near[rows, cols]
            edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
            for i0, i1 in zip(edges[0::2], edges[1::2]):
                piece = dense[i0:i1]
                if len(piece) >= 2 and float(np.sum(np.linalg.norm(np.diff(piece, axis=0), axis=1))) >= \
                        self.settings.min_contour_length:
                    out.append(approximate_polygon(piece, self.settings.contour_tolerance))
        return tuple(out)

    def _feed(self, strokes: list[SketchStroke]) -> None:
        """Updates the planner's ink with the rows of `strokes` (step 1a)."""
        if not strokes:
            return
        plan = self.builder.build(SketchStrokes(strokes=tuple(strokes), max_strokes=len(strokes), spacing_scale=1.0,
                                                dropped_contours=0))
        for tip, yaw in zip(self.replay.tips_world(plan), self.replay.yaws(plan)):
            self.ink.update(tip, float(yaw))

    def _drawn_on_grid(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        """The drawing's darkness on the target's window, blurred at `SAMPLE_SIGMA`, at the target's pixel centres."""
        tone = self.ink.record().paper_tone
        if tone is None:
            raise TypeError("the planner's ink records no paper tone")
        window = box.crop(tone).astype(np.float64) / TONE_SCALE
        blurred = BlurredTone.blur(window, SAMPLE_SIGMA, box.px_per_m)
        rows = (np.arange(shape[0]) + 0.5) * window.shape[0] / shape[0] - 0.5
        cols = (np.arange(shape[1]) + 0.5) * window.shape[1] / shape[1] - 0.5
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        return map_coordinates(blurred, [rr, cc], order=1, mode="nearest")

    @staticmethod
    def _deficit_at(points: np.ndarray, deficit: np.ndarray, placement: GlyphPlacement, px_per_m: float) -> float:
        mid = 0.5 * (points[0] + points[-1])
        row = int(np.clip(np.floor((mid[0] - placement.top_left_xy[0]) * px_per_m), 0, deficit.shape[0] - 1))
        col = int(np.clip(np.floor((mid[1] - placement.top_left_xy[1]) * px_per_m), 0, deficit.shape[1] - 1))
        return float(deficit[row, col])

    @staticmethod
    def _ordered(strokes: list[SketchStroke], start: np.ndarray | None) -> list[SketchStroke]:
        """The strokes in `StrokeOrder.order` order and direction, then shortened by `StrokeOrder.improve`, each keeping
        its kind, layer and segment forces (reversed with the stroke)."""
        if not strokes:
            return []
        left: dict[tuple[float, ...], list[int]] = {}
        for i, stroke in enumerate(strokes):
            left.setdefault(LoopPlanner._ends(stroke.points), []).append(i)
        out = []
        for points in StrokeOrder.order(tuple(s.points for s in strokes), start):
            key, back = LoopPlanner._ends(points), LoopPlanner._ends(points[::-1])
            forward = bool(left.get(key))
            i = (left[key] if forward else left[back]).pop()
            forces = strokes[i].forces
            if forces is not None and not forward:
                forces = forces[::-1]
            out.append(dataclasses.replace(strokes[i], points=points, forces=forces))
        better = []
        for k, reverse in StrokeOrder.improve([s.points for s in out], start):
            stroke = out[k]
            if reverse:
                stroke = dataclasses.replace(stroke, points=stroke.points[::-1].copy(),
                                             forces=None if stroke.forces is None else stroke.forces[::-1])
            better.append(stroke)
        return better

    @staticmethod
    def _ends(points: np.ndarray) -> tuple[float, ...]:
        return tuple(np.round(np.r_[points[0], points[-1]], 12))
