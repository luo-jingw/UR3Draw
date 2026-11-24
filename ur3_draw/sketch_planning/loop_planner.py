"""Loop planner: a pencil sketch of a target's subject built in k steps that each look at the drawing so far and
hatch where it is still lighter than the goal, coarse to fine.

`LoopPlanner(settings, pencil, cell, source).plan(target, placement)` -> `SketchStrokes`; the target must have a subject
(`TargetImage.subject`, `ValueError` otherwise):
0. Ceiling and goal: the plan is calibrated on the layer table of `calibration` (`LoopSettings.calibration_table`:
   the plain pencil of the grade set, `LayerTable.reference()` for today's pencil); top = `PencilLayer.stacked(
   max(forces), spacings of the first dark_layers steps)` of that table / the goal's `base_gain`, so that the goal's
   flat darkest areas (`base_gain` x top) take `dark_layers` layers of that pencil at the largest force; goal = `ToneGoal(settings.goal).goal(target, px_per_m, top)` (0 outside the subject). The remapped target
   T' = top x `ToneGoal.mapped(target)` (the whole image) gives the contours (`ContourLines` with `line_map`,
   `contour_tolerance`, `min_contour_length`), of which the pieces within `contour_reach` of the subject at least
   `min_contour_length` long are kept (sampled every `CONTOUR_SAMPLE` to cut them, then simplified again with
   Ramer-Douglas-Peucker at `contour_tolerance`, so a piece has the vertices of a traced contour, not one every
   sample; the longest `max_strokes` when there are more), and the direction zones (`HatchDirections` with the
   direction settings) from those pieces. Contours are drawn first, in `StrokeOrder` order improved by 2-opt, at
   `contour_force` (`SketchStroke.forces` None: the row builder's force).
1. Steps: `LoopSchedule.geometric(steps, scale_max, scale_min, spacing_max, spacing_min, turns)`. For step s:
   a. drawing: the planner hands each new group of strokes to its `DrawingSource` as rows (`GlideTargetBuilder`
      with `glide`) and reads the drawing back on the target's grid (`DrawingSource.drawn`: the darkness on the
      target's window, blurred with `SAMPLE_SIGMA` against aliasing and sampled bilinearly at the target's pixel
      centres); `ReplaySource` replays the rows with ideal tracking (`drawing_source.py`);
   b. region and force bands: `ForceRegions(forces, margin, detail_area, detail_delta, compare_eps).regions(step,
      goal, drawing, ..., layer, stalled)` (the comparison at the step's scale is done there), without the stalled
      pixels of the stop rule (f); `layer` is the step's grade's table with grades, the calibration table without;
   c. lines: `RegionLines(max_hatch_gap, tip_radius, coverage_area, min_line).lines(step, regions, zones, T',
      placement)`, each line a hatch stroke with `layer` = s whose segments take their bands' forces (the force
      changes along the stroke where the line crosses a band border);
   d. budget: when the step's lines exceed what is left of `max_strokes`, the lines with the largest deficit
      (`StepRegions.deficit` at the line's midpoint) are kept up to the budget and the loop ends after this step;
   e. the step's strokes in `StrokeOrder` order from the last stroke drawn, improved by `StrokeOrder.improve`
      (2-opt with reversal; a reversed stroke keeps each segment's force).
   f. stop rule (`min_gain` > 0; 0 turns it off): the area a group hatched is the part of its step's region within
      half the step's spacing of the group's lines (`LayerCount.counts`); at the next reading, its pixels where
      `ForceRegions.gain` (how much the group lowered the step's deficit, at the step's scale) is below `min_gain`
      become stalled and stay out of the regions of every later step. The stalled mask is local to one `plan`.
2. Backdrop: `BackdropHatching(backdrop).strokes(subject, ToneGoal.whole(target, px_per_m, top), spacing of step 0,
   forces, min_line, placement, layer k, the first grade's table or the calibration table)` in improved `StrokeOrder` order from the last stroke, up to what is left of
   `max_strokes`; drawn after the steps, not compared with the goal.
The plan is a deterministic function of the target, the placement, the settings, the pencil and the workcell.
`SketchStrokes.spacing_scale` is 1 (spacings are the schedule's); `dropped_contours` as `SketchPlanner`.

`LoopSettings.default()` holds the defaults (`docs/sketch_planning.md` → Loop planner); its motion is the level
planner's with `MOTION_SPACING` along a stroke and `MOTION_TRAVEL_STEP` in the air; its forces are those chosen for
today's pencil, and `ForceRule.scaled` (`force_rule.py`) scales them for the pencil of another calibration table. The
pencil's mark diameter (2 `tip_radius`) must not exceed `max_mark_diameter`, the smallest spacing must exceed the mark
diameter and the forces must lie within the calibration table's (`ValueError` when the planner is made).
"""

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import approximate_polygon

from sketch_targets.line_map import LineMapSettings
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.runtime.drawing_rig import PENCIL_LAYERS, Workcell
from ur3_draw.sketch_planning.backdrop_hatching import BackdropHatching, BackdropSettings
from ur3_draw.sketch_planning.glide_target_builder import GlideSettings, GlideTargetBuilder
from ur3_draw.sketch_planning.contour_lines import ContourLines
from ur3_draw.sketch_planning.drawing_source import DrawingSource
from ur3_draw.sketch_planning.force_regions import ForceRegions
from ur3_draw.sketch_planning.hatch_directions import HatchDirections
from ur3_draw.sketch_planning.layer_count import LayerCount
from ur3_draw.sketch_planning.loop_schedule import TURNS, LoopSchedule, LoopStep
from ur3_draw.sketch_planning.pencil_layer import LayerTable, PencilLayer
from ur3_draw.sketch_planning.region_lines import RegionLines
from ur3_draw.sketch_planning.sketch_episode import SketchBox
from ur3_draw.sketch_planning.sketch_planner import (CONTOUR, CONTOUR_LAYER, HATCH, SketchSettings, SketchStroke,
                                                     SketchStrokes)
from ur3_draw.sketch_planning.stroke_order import StrokeOrder
from ur3_draw.sketch_planning.tool_events import EXCHANGE, SHARPEN, ToolEvent
from ur3_draw.sketch_planning.tone_goal import ToneGoal, ToneGoalSettings

KIND: str = "loop"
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
    grades: tuple[str, ...]  # pencil grades a step may take (tables in `layer_tables`); () one pencil, no visits
    layer_tables: str  # the grades' layer tables (`LayerTable.load_all`), relative to the workcell root
    calibration: str | None  # table in `layer_tables` of the plain pencil the plan is calibrated on (ceiling, bands
    # without grades, grade choice, backdrop without grades); None: today's pencil (`LayerTable.reference()`)
    sharpen_radius: float  # m, the held tip is sharpened before a group when its radius exceeds this; 0: never
    min_gain: float  # darkness, stop rule (step 1f): hatched pixels whose group lowered the deficit less stall; 0: off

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
            motion=dataclasses.replace(level.motion, spacing=MOTION_SPACING, travel_step=MOTION_TRAVEL_STEP),
            grades=(), layer_tables=PENCIL_LAYERS, calibration=None, sharpen_radius=0.0, min_gain=0.01)

    def schedule(self) -> tuple[LoopStep, ...]:
        return LoopSchedule.geometric(self.steps, self.scale_max, self.scale_min, self.spacing_max, self.spacing_min,
                                      self.turns)

    def calibration_table(self, root: Path) -> LayerTable:
        """The layer table the plan is calibrated on: `calibration` in `layer_tables` (relative to `root`), or
        `LayerTable.reference()` when `calibration` is None."""
        if self.calibration is None:
            return LayerTable.reference()
        tables = LayerTable.load_all(root / self.layer_tables)
        if self.calibration not in tables:
            raise ValueError(f"calibration table {self.calibration} not in {self.layer_tables}")
        return tables[self.calibration]


class LoopPlanner:
    def __init__(self, settings: LoopSettings, pencil: PencilConfig, cell: Workcell, source: DrawingSource) -> None:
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
        self.source = source
        self.base = PencilLayer(settings.calibration_table(cell.root))
        for force in settings.forces:
            self.base.line_integral(force)  # raises outside the calibration table's forces
        self.layers: dict[str, PencilLayer] = {}
        if settings.grades:
            tables = LayerTable.load_all(cell.root / settings.layer_tables)
            missing = set(settings.grades) - set(tables)
            if missing:
                raise ValueError(f"grades {sorted(missing)} have no layer table in {settings.layer_tables}")
            self.layers = {g: PencilLayer(tables[g]) for g in settings.grades}
        if settings.sharpen_radius < 0.0 or settings.min_gain < 0.0:
            raise ValueError("sharpen_radius and min_gain must be non-negative")
        self.stations = cell.pencil_setup.stations
        if (settings.grades or settings.sharpen_radius > 0.0) and self.stations is None:
            raise ValueError("grades or sharpening need the pencil setup's stations")

    def ceiling(self) -> float:
        """The goal's ceiling `top` (step 0): `dark_layers` layers of the calibration table at the largest force / the
        goal's base gain."""
        s = self.settings
        spacings = tuple(step.spacing for step in s.schedule()[:s.dark_layers])
        top = self.base.stacked(max(s.forces), spacings) / s.goal.base_gain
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
        events: list[ToolEvent] = []
        position: np.ndarray | None = None
        first = s.grades[0] if s.grades else None
        for stroke in self._ordered([SketchStroke(kind=CONTOUR, layer=CONTOUR_LAYER, points=c, grade=first)
                                     for c in contours], position):
            strokes.append(stroke)
            position = stroke.points[-1]
        self.source.reset()
        self._feed(strokes, self._visits(first), -1, events)
        stalled = np.zeros(target.shape, dtype=bool) if s.min_gain > 0.0 else None
        judged: tuple[LoopStep, np.ndarray, np.ndarray] | None = None  # last group: step, hatched area, reading before
        for index, step in enumerate(schedule):
            drawn = self.source.drawn(box, target.shape)
            if stalled is not None and judged is not None:
                last, hatched, before = judged
                stalled |= hatched & (self.regions.gain(last, goal, before, drawn, px_per_m) < s.min_gain)
            grade = self._grade(step, goal, drawn, px_per_m, stalled)
            layer = self.base if grade is None else self.layers[grade]
            regions = self.regions.regions(step, goal, drawn, px_per_m, layer, stalled)
            lines = list(self.lines.lines(step, regions, zones, remapped, placement)) if regions.region.any() else []
            left = s.max_strokes - len(strokes)
            full = len(lines) > left
            if full:
                lines = sorted(lines, key=lambda line: -self._deficit_at(line.points, regions.deficit, placement,
                                                                          px_per_m))[:max(left, 0)]
            taken = [SketchStroke(kind=HATCH, layer=index, points=line.points,
                                  forces=tuple(regions.forces[b] for b in line.bands), grade=grade) for line in lines]
            ordered = self._ordered(taken, position)
            if ordered:
                self._feed(ordered, self._visits(grade), len(strokes) - 1, events)
                position = ordered[-1].points[-1]
            judged = None
            if stalled is not None and ordered:
                judged = (step, regions.region & self._hatched(ordered, schedule, target.shape, placement), drawn)
            strokes += ordered
            if full:
                break
        backdrop_layer = self.base if first is None else self.layers[first]
        backdrop = [dataclasses.replace(b, grade=first) for b in self.backdrop.strokes(
            target.subject, self.tone_goal.whole(target, px_per_m, top), schedule[0].spacing, s.forces, s.min_line,
            placement, len(schedule), backdrop_layer)]
        backdrop = self._ordered(backdrop, position)[:max(0, s.max_strokes - len(strokes))]
        self._feed(backdrop, self._visits(first), len(strokes) - 1, events)
        strokes += backdrop
        return SketchStrokes(strokes=tuple(strokes), max_strokes=s.max_strokes, spacing_scale=1.0,
                             dropped_contours=dropped, events=tuple(events))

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

    def _feed(self, strokes: list[SketchStroke], visits: list[ToolEvent], after: int,
              events: list[ToolEvent]) -> None:
        """Hands the rows of `strokes`, preceded by the station `visits`, to the drawing source (step 1a), and records
        the visits in `events` after stroke `after` of the whole plan."""
        if not strokes:
            return
        self.source.add(self.builder.build(SketchStrokes(strokes=tuple(strokes), max_strokes=len(strokes),
                                                         spacing_scale=1.0, dropped_contours=0,
                                                         events=tuple(visits))))
        events += [dataclasses.replace(visit, after_stroke=after) for visit in visits]

    def _grade(self, step: LoopStep, goal: np.ndarray, drawn: np.ndarray, px_per_m: float,
               stalled: np.ndarray | None) -> str | None:
        """The step's grade (step 1, grades): the grade whose middle-force layer at the step's spacing is nearest to
        the median deficit of the step's region (without `stalled`) of the calibration table; the held grade when that
        region is empty; None without grades."""
        s = self.settings
        if not s.grades:
            return None
        held = self.source.held().grade
        regions = self.regions.regions(step, goal, drawn, px_per_m, self.base, stalled)
        if not regions.region.any():
            return held if held in self.layers else s.grades[0]
        need = float(np.median(regions.deficit[regions.region]))
        middle = s.forces[len(s.forces) // 2]
        darkness = [self.layers[g].line_integral(middle) / step.spacing for g in s.grades]
        return s.grades[int(np.argmin([abs(d - need) for d in darkness]))]

    def _visits(self, grade: str | None) -> list[ToolEvent]:
        """Station visits before a group drawn with `grade`: an exchange when the held pencil is of another grade, then
        a sharpening when the pencil to draw with is blunter than `sharpen_radius` (after_stroke set by the caller)."""
        stations = self.stations
        if stations is None:
            return []
        held = self.source.held()
        radius = held.radius
        visits = []
        if grade is not None and held.grade != grade:
            tray = self.source.tray()
            slot = next((i for i, t in enumerate(tray) if t is not None and t.grade == grade), None)
            if slot is None:
                raise ValueError(f"no pencil of grade {grade} in the tray")
            x, y = stations.slots[slot].centre_xy
            visits.append(ToolEvent(after_stroke=-1, kind=EXCHANGE, touch=(x, y, stations.tray_top_z),
                                    dwell_rows=stations.dwell_rows, grade=grade))
            radius = tray[slot].radius
        if self.settings.sharpen_radius > 0.0 and radius > self.settings.sharpen_radius:
            x, y = stations.sharpener_xy
            visits.append(ToolEvent(after_stroke=-1, kind=SHARPEN, touch=(x, y, stations.sharpener_top_z),
                                    dwell_rows=stations.dwell_rows, grade=None))
        return visits

    @staticmethod
    def _hatched(group: list[SketchStroke], schedule: tuple[LoopStep, ...], shape: tuple[int, int],
                 placement: GlyphPlacement) -> np.ndarray:
        """Pixels within half its step's spacing of a line of `group` (one step's hatch strokes, step 1f)."""
        strokes = SketchStrokes(strokes=tuple(group), max_strokes=len(group), spacing_scale=1.0, dropped_contours=0)
        return LayerCount.counts(strokes, tuple(step.spacing for step in schedule), shape, placement) > 0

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
