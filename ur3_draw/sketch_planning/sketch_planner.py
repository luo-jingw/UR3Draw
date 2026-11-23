"""Sketch planner: the strokes of a pencil sketch of a target image, contours first, then hatch layers light to dark,
within a stroke budget.

`SketchPlanner(settings, pencil).plan(target, placement)` -> `SketchStrokes`:
1. Contours (`ContourLines`): the line map's skeleton (`settings.line_map`) traced into polylines, simplified with
   tolerance `contour_tolerance` to long straight segments; polylines shorter than `min_contour_length` dropped.
2. Direction zones (`HatchDirections`): the traced contours give every target pixel a base direction (their
   length- and distance-weighted mean orientation, distance scale `direction_sigma`), or `background_deg` where the
   contour weight is below `direction_min_weight`; zones are the connected pixels whose base directions fall in the
   same `direction_bin_deg` bin, zones below `min_zone_area` joined to a neighbour.
3. Hatching (`Hatching`): the target darkness blurred with `tone_sigma`, split into the levels `tone_thresholds`;
   in every zone, every `HatchLayer` of `layers` is straight parallel lines at the zone's base angle plus the layer's
   `turn_deg`, at its spacing and offset, clipped to the zone and the region of its level; gaps up to `max_hatch_gap`
   bridged, runs shorter than `min_hatch_length` dropped, run ends shortened by the pencil's `tip_radius`.
4. Stroke budget: a plan holds at most `max_strokes` strokes (each contour polyline and each hatch run is one pen-down
   stroke). Contours have priority: when there are more than `max_strokes` of them, the longest `max_strokes` are
   kept (the shortest dropped first; equal lengths keep tracing order) and there is no hatching. Otherwise the
   hatching gets the rest of the budget, and every layer spacing is multiplied by the smallest
   s = `SPACING_SCALE_STEP` ** j (integer j >= 0) for which the hatch runs fit the budget; s = 1 when the hatching
   fits as set. A common factor thins every layer alike, so each layer's blurred darkness falls by about the same
   factor and the order of the tone levels is kept. When no s up to the one that spaces the narrowest layer's lines a
   box diagonal apart fits, `plan` raises `ValueError`.
5. Order (`StrokeOrder`): the contours, then the layers in ascending level (layers of one level in `layers` order);
   within each group nearest neighbour with reversal, continuing from the end of the previous group.
The plan is a deterministic function of the target, the placement, the settings and the pencil.

Mark limits, checked when the planner is made (`ValueError`): the pencil's mark diameter 2 `tip_radius` (the
constant-radius contact disc of `GraphiteCanvas`) must not exceed `max_mark_diameter`, and every layer spacing must
be at least the minimum gap `min_spacing_factor` times that mark diameter, so neighbouring lines of a layer stay
apart; the spacing scale of step 4 is at least 1, so every gap stays at or above it.

A `SketchStroke` is a polyline drawn with the pencil down from its first to its last point: `kind` "contour" or
"hatch", `layer` the index into `settings.layers` (-1 for a contour), `points` (N >= 2, 2) painter m, and `forces`
the stroke's own pencil force per segment (N - 1 values, N; the force may change along the stroke), or None to draw
every segment with the row builder's force. The planner sets no stroke forces: every planned stroke is drawn with the
one force `settings.force` (`SketchTargetBuilder`); `StrokeOptimizer` gives hatch strokes their own forces. `settings.motion` is the row motion. `SketchStrokes` records the budget, the spacing
scale used and the contours dropped.

`SketchSettings.default()` holds the defaults chosen in `docs/sketch_level_planner.md`.
"""

from dataclasses import asdict, dataclass

import numpy as np

from sketch_targets.line_map import LineMapSettings
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.contour_lines import ContourLines
from ur3_draw.sketch_planning.hatch_directions import DirectionZones, HatchDirections
from ur3_draw.sketch_planning.hatching import HatchLayer, Hatching
from ur3_draw.sketch_planning.stroke_order import StrokeOrder
from ur3_draw.sketch_planning.tool_events import ToolEvent

CONTOUR: str = "contour"
HATCH: str = "hatch"
CONTOUR_LAYER: int = -1
KIND: str = "level"  # `settings_record` planner kind
SPACING_SCALE_STEP: float = 1.05  # ratio between consecutive spacing scales tried under the stroke budget


@dataclass(frozen=True)
class SketchSettings:
    line_map: LineMapSettings  # contour source (`LineMap`)
    contour_tolerance: float  # m, Ramer-Douglas-Peucker tolerance of the contour polylines
    min_contour_length: float  # m, shorter contour polylines are dropped
    tone_sigma: float  # m, blur of the target darkness before it is split into levels
    tone_thresholds: tuple[float, ...]  # ascending blurred darkness at which each level starts
    layers: tuple[HatchLayer, ...]  # hatch layers; `HatchLayer.level` indexes `tone_thresholds`
    direction_sigma: float  # m, distance scale of the contour direction field (`HatchDirections`)
    direction_min_weight: float  # mm of contour length; weaker field is background (`HatchDirections`)
    background_deg: float  # view angle of the background zones (`HatchDirections`)
    direction_bin_deg: float  # width of the direction bins that split zones (`HatchDirections`)
    min_zone_area: float  # m^2, smaller zones join a neighbour (`HatchDirections`)
    direction_grid_step: int  # target px per cell of the direction field (`HatchDirections`)
    min_hatch_length: float  # m, shorter hatch runs are dropped
    max_hatch_gap: float  # m, gaps along a hatch line up to this length are bridged
    hatch_gap_spread: float  # line gaps of a hatch layer are 1 to 1 + this times its spacing (`Hatching`)
    hatch_gap_seed: int  # seed of the gap draws (`Hatching`)
    max_strokes: int  # largest number of strokes (contours + hatch runs) of a plan
    max_mark_diameter: float  # m, largest pencil mark diameter the settings accept
    min_spacing_factor: float  # smallest layer spacing as a multiple of the pencil's mark diameter
    force: float  # N, pencil force of every planned stroke (`SketchTargetBuilder`)
    motion: MotionSettings  # rows of the strokes (`SketchTargetBuilder`)

    @staticmethod
    def default() -> "SketchSettings":
        return SketchSettings(
            line_map=LineMapSettings(), contour_tolerance=0.0005, min_contour_length=0.003,
            tone_sigma=0.001, tone_thresholds=(0.083, 0.231, 0.351, 0.448, 0.526, 0.588, 0.639, 0.680),
            layers=(HatchLayer(level=0, turn_deg=0.0, spacing=0.0012, offset=0.5),
                    HatchLayer(level=1, turn_deg=25.0, spacing=0.0012, offset=0.882),
                    HatchLayer(level=2, turn_deg=-25.0, spacing=0.0012, offset=0.264),
                    HatchLayer(level=3, turn_deg=12.5, spacing=0.0012, offset=0.646),
                    HatchLayer(level=4, turn_deg=-12.5, spacing=0.0012, offset=0.028),
                    HatchLayer(level=5, turn_deg=20.0, spacing=0.0012, offset=0.41),
                    HatchLayer(level=6, turn_deg=-20.0, spacing=0.0012, offset=0.792),
                    HatchLayer(level=7, turn_deg=6.0, spacing=0.0012, offset=0.174)),
            direction_sigma=0.002, direction_min_weight=4.0, background_deg=45.0, direction_bin_deg=60.0,
            min_zone_area=4e-4, direction_grid_step=4,
            min_hatch_length=0.002, max_hatch_gap=0.001, hatch_gap_spread=0.0, hatch_gap_seed=0, max_strokes=1500, max_mark_diameter=0.000625,
            min_spacing_factor=2.0, force=8.0,
            motion=MotionSettings(spacing=0.001, travel_step=0.004, lift_height=0.003, approach_height=0.001,
                                  approach_step=0.001, plunge_step=0.001, rise_step=0.001, dwell_steps=0,
                                  depth_lead_steps=1))


@dataclass(frozen=True)
class SketchStroke:
    kind: str  # CONTOUR or HATCH
    layer: int  # index into `SketchSettings.layers`; CONTOUR_LAYER for a contour
    points: np.ndarray  # (N >= 2, 2) painter m, in drawing order
    forces: tuple[float, ...] | None = None  # N per segment (len(points) - 1); None: the row builder's force
    grade: str | None = None  # pencil grade the stroke is planned for; None: the held pencil, no grades


@dataclass(frozen=True)
class SketchStrokes:
    strokes: tuple[SketchStroke, ...]  # in drawing order; len(strokes) <= max_strokes
    max_strokes: int  # the stroke budget of the plan
    spacing_scale: float  # factor applied to every layer spacing to fit the budget (1: as set)
    dropped_contours: int  # contour polylines dropped, shortest first, to fit the budget
    events: tuple[ToolEvent, ...] = ()  # station visits between strokes (`ToolEvent.after_stroke`)


class SketchPlanner:
    def __init__(self, settings: SketchSettings, pencil: PencilConfig) -> None:
        pencil.depth_for(settings.force)  # raises when the holder cannot give the force
        mark = 2.0 * pencil.tip_radius
        if mark > settings.max_mark_diameter:
            raise ValueError(f"pencil mark diameter {mark} m exceeds max_mark_diameter {settings.max_mark_diameter} m")
        for layer in settings.layers:
            if layer.spacing < settings.min_spacing_factor * mark:
                raise ValueError(f"layer {layer}: spacing below {settings.min_spacing_factor} x the mark diameter "
                                 f"{mark} m")
        if settings.max_strokes < 1:
            raise ValueError(f"max_strokes {settings.max_strokes} must be at least 1")
        self.settings = settings
        self.pencil = pencil
        self.mark_diameter = mark
        self.contours = ContourLines(settings.line_map, settings.contour_tolerance, settings.min_contour_length)
        self.min_gap = settings.min_spacing_factor * mark
        self.hatching = Hatching(settings.tone_sigma, settings.tone_thresholds, settings.layers,
                                 settings.min_hatch_length, settings.max_hatch_gap, pencil.tip_radius,
                                 settings.hatch_gap_spread, settings.hatch_gap_seed)
        self.directions = HatchDirections(settings.direction_sigma, settings.direction_min_weight,
                                          settings.background_deg, settings.direction_bin_deg,
                                          settings.min_zone_area, settings.direction_grid_step)

    def settings_record(self) -> dict[str, object]:
        """The planner's kind ("level") and settings, stored as the episode's `sketch_settings` (`StrokePlanner`)."""
        return dict(planner=KIND, **asdict(self.settings))

    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes:
        budget = self.settings.max_strokes
        contours = self.contours.trace(target, placement)
        dropped = max(0, len(contours) - budget)
        if dropped:
            lengths = [float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))) for c in contours]
            keep = sorted(sorted(range(len(contours)), key=lambda i: -lengths[i])[:budget])
            contours = tuple(contours[i] for i in keep)
        zones = self.directions.zones(contours, target, placement)
        scale, layer_runs = self._fit_hatching(target, placement, budget - len(contours), zones)
        strokes: list[SketchStroke] = []
        position: np.ndarray | None = None
        for points in StrokeOrder.order(contours, position):
            strokes.append(SketchStroke(kind=CONTOUR, layer=CONTOUR_LAYER, points=points))
            position = points[-1]
        for index in sorted(range(len(self.settings.layers)), key=lambda i: (self.settings.layers[i].level, i)):
            for points in StrokeOrder.order(layer_runs[index], position):
                strokes.append(SketchStroke(kind=HATCH, layer=index, points=points))
                position = points[-1]
        return SketchStrokes(strokes=tuple(strokes), max_strokes=budget, spacing_scale=scale,
                             dropped_contours=dropped)

    def _fit_hatching(self, target: TargetImage, placement: GlyphPlacement, budget: int,
                      zones: DirectionZones) -> tuple[float, tuple[tuple[np.ndarray, ...], ...]]:
        """The smallest spacing scale of the sequence whose hatch runs number at most `budget`, and those runs (module
        docstring, step 4)."""
        layers = self.settings.layers
        if not layers:
            return 1.0, ()
        if budget <= 0:
            return 1.0, tuple(() for _ in layers)
        narrowest = min(layer.spacing for layer in layers)
        limit = np.sqrt(2.0) * placement.size / narrowest
        j = 0
        while True:
            scale = SPACING_SCALE_STEP ** j
            runs = self.hatching.lines(target, placement, scale, zones)
            if sum(len(r) for r in runs) <= budget:
                return scale, runs
            if scale >= limit:
                raise ValueError(f"no spacing scale up to {scale:.1f} fits {budget} hatch strokes")
            j += 1
