# Sketch Planning

The sketch planner turns a target image (`sketch_targets`, `docs/sketch_targets.md`) into pencil strokes in the way a
pencil sketch is built: long straight lines block in the contours, then layers of straight parallel hatch lines build
light and shade, each tone level adding one layer at its own direction, clipped to the region of the blurred target
at or above that level. The number of strokes is capped by a stroke budget and hatch lines of a layer never come closer
than twice the pencil's mark diameter; the strokes are a deterministic function of the target and the settings. The row
builder turns the strokes into one tool-tip target per control step for the pencil (`docs/ur3_pencil.md`). Drawing
and target are compared after Gaussian blurring each (`BlurredTone`, `docs/blurred_tone.md`). Under a stroke budget
the stroke optimiser (section Stroke optimiser) moves the planned hatch strokes along and across their lines and gives
each its own force so that the multi-scale blurred error against the target falls, with the number of strokes fixed.
The episode factory (section Episodes) runs plan, optional optimisation, rows, replay and the arm episode of one
target and stores the target and the scores with the episode.

Two planners share this interface (`StrokePlanner`): the level planner described first (`SketchPlanner`: absolute
tone levels, one layer per level, planned at once) and the loop planner (section Loop planner: k steps that compare
the drawing so far with a relative-tone goal and hatch the remaining deficit with one force per area), the default of
`scripts/write_sketches.py`.

Files: `ur3_draw/sketch_planning/contour_lines.py` (`ContourLines`), `hatching.py` (`Hatching`, `HatchLayer`),
`stroke_order.py` (`StrokeOrder`), `sketch_planner.py` (`SketchSettings`, `SketchStroke`, `SketchStrokes`,
`SketchPlanner`), `sketch_target_builder.py` (`SketchTargetBuilder`, `SketchPlan`),
`stroke_optimizer.py` (`OptimizerSettings`, `StrokeOptimizer`, `OptimizedStrokes`), `sketch_episode.py` (`SketchJob`,
`SketchEpisode`, `SketchBox`, `SketchEpisodeFactory`), `__init__.py` (exports); `ur3_draw/brush_planning/plan_replay.py`
(`RowPlan`, `PlanInkReplay`); `scripts/write_sketches.py`, `scripts/sketch_episode_video.py`.

## Interfaces

```python
# ur3_draw/sketch_planning/sketch_planner.py
SketchSettings(line_map, contour_tolerance, min_contour_length, tone_sigma, tone_thresholds, layers,
               min_hatch_length, max_hatch_gap, max_strokes, max_mark_diameter, min_spacing_factor, force,
               motion)   # frozen; default() below
SketchStroke(kind, layer, points, force=None)  # "contour" | "hatch"; index into layers (-1: contour);
                                               # (N >= 2, 2) painter m; N, the stroke's own force (None: builder's)
SketchStrokes(strokes, max_strokes, spacing_scale, dropped_contours)
class SketchPlanner:
    def __init__(self, settings: SketchSettings, pencil: PencilConfig) -> None: ...
    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes: ...

# ur3_draw/sketch_planning/sketch_target_builder.py
SketchPlan(targets_burger, depth, stroke_index, yaw, strokes)   # (T, 3), (T,) m, (T,) int, (T,) zeros, SketchStrokes
class SketchTargetBuilder:
    def __init__(self, canvas: CanvasConfig, pencil: PencilConfig, motion: MotionSettings, force: float) -> None: ...
    def build(self, strokes: SketchStrokes) -> SketchPlan: ...

# ur3_draw/sketch_planning/stroke_optimizer.py
OptimizerSettings(sigmas, weights, iterations, position_step, force_step, final_step_fraction, min_force, max_force,
                  min_length, min_gap, spacing_weight, builder_force, grid_px_per_m)   # frozen; default() below
OptimizedStrokes(strokes, loss, scale_loss, penalty, darkness, grid_px_per_m, seconds)
class StrokeOptimizer:
    def __init__(self, settings: OptimizerSettings, pencil: PencilConfig) -> None: ...
    def optimize(self, strokes: SketchStrokes, target: TargetImage, placement: GlyphPlacement) -> OptimizedStrokes: ...
    def predict(self, strokes: SketchStrokes, placement: GlyphPlacement) -> np.ndarray: ...  # (n, n) working grid

# ur3_draw/sketch_planning/hatching.py
HatchLayer(level, angle_deg, spacing, offset)
class Hatching:
    def __init__(self, sigma, thresholds, layers, min_length, max_gap, inset) -> None: ...
    def tone(self, target, placement) -> np.ndarray: ...       # (H, W) blurred darkness
    def levels(self, target, placement) -> np.ndarray: ...     # (H, W) int, thresholds at or below the tone
    def lines(self, target, placement, spacing_scale) -> tuple[tuple[np.ndarray, ...], ...]: ...  # runs per layer

# ur3_draw/sketch_planning/contour_lines.py
class ContourLines:
    def __init__(self, line_map: LineMapSettings, tolerance: float, min_length: float) -> None: ...
    def trace(self, target, placement) -> tuple[np.ndarray, ...]: ...   # polylines, painter m

# ur3_draw/sketch_planning/stroke_order.py
StrokeOrder.order(strokes: tuple[np.ndarray, ...], start: np.ndarray | None) -> list[np.ndarray]

# ur3_draw/brush_planning/plan_replay.py
class RowPlan(Protocol):                   # targets_burger (T, 3), depth (T,), yaw (T,): BrushPlan and SketchPlan
class PlanInkReplay:
    def replay(self, plan: RowPlan, ink: InkModel) -> InkRecord: ...

# ur3_draw/sketch_planning/sketch_episode.py
LANGUAGE: str = "copy the picture with a pencil"
SIGMAS: tuple[float, float, float] = (0.002, 0.004, 0.008)   # m, blur sigmas of the stored scores
SketchJob(index, target, size, optimize)   # episode index, target name, m drawing box side, draw optimised strokes
SketchEpisode(placement, planned, optimized, plan, target_box, replay_tone, replay_scores, tone, scores, depth,
              metrics, episode, plan_s, optimize_s, replay_s, run_s, measure_s)   # tone .. episode None without a rig
class SketchBox:                           # rows, cols: the drawing box window of the paper raster
    def __init__(self, cell: Workcell, pencil: PencilConfig, placement: GlyphPlacement) -> None: ...
    def crop(self, tone: np.ndarray) -> np.ndarray: ...
    def resample(self, darkness: np.ndarray) -> np.ndarray: ...   # (n, n) float64 at the window's pixel centres
class SketchEpisodeFactory:
    def __init__(self, cell: Workcell, planner: SketchPlanner, builder: SketchTargetBuilder, replay_ink: PencilInk,
                 rig: DrawingRig | None, optimizer: StrokeOptimizer | None = None) -> None: ...
    def placement(self, size: float) -> GlyphPlacement: ...
    def make(self, job: SketchJob, target: TargetImage) -> SketchEpisode: ...
```

`ur3_draw/sketch_planning/__init__.py` exports `ContourLines`, `HatchLayer`, `Hatching`, `OptimizedStrokes`,
`OptimizerSettings`, `SketchBox`, `SketchEpisode`, `SketchEpisodeFactory`, `SketchJob`, `SketchPlan`, `SketchPlanner`,
`SketchSettings`, `SketchStroke`, `SketchStrokes`, `SketchTargetBuilder`, `StrokeOptimizer` and `StrokeOrder`.
`sketch_episode.py` imports `ur3_draw.runtime.drawing_rig` and `draw_metrics.brush_episode_measures`; nothing in the
cycle runtime → `draw_metrics` → `brush_planning` → runtime imports `sketch_planning`, so the package can export the
episode classes (unlike `glyph_episode`). Importing the package and then `ur3_draw.runtime`, `draw_metrics` and
`ur3_draw.brush_planning` succeeds when the first import is the package itself or any of `draw_metrics`,
`draw_metrics.blurred_tone`, `draw_metrics.brush_episode_measures`, `ur3_draw.runtime`, `ur3_draw.runtime.drawing_rig`,
`ur3_draw.runtime.canonical_output`, `ur3_draw.runtime.pencil_ink`, `ur3_draw.brush_planning`,
`ur3_draw.brush_planning.plan_replay`, `ur3_draw.brush_planning.glyph_episode`, `sketch_targets`, `ur3_draw.pencil`,
`ur3_draw.config.pencil_config`, `burger_repro.target_sequence` or one of the package's modules.

State ownership: `SketchStrokes` holds the planned strokes, `SketchPlan` the rows; the planner, the builder and the
optimiser hold only their settings (the optimiser returns new strokes). The target darkness stays with `TargetImage`.
`SketchEpisodeFactory` holds only its parts; `SketchEpisode` holds the results of one `make`.

Calling sequence (a whole still life in a 10 cm box at the canvas centre, ideal-tracking replay):

```python
pencil = PencilConfig.load(root / PENCIL)
cell = Workcell(root, BrushConfig.load(root / BRUSH), pencil)
placement = GlyphPlacement.centred(np.asarray(cell.canvas.canvas_map.ur3_centre_xy), 0.1)
settings = SketchSettings.default()
strokes = SketchPlanner(settings, pencil).plan(target, placement)
plan = SketchTargetBuilder(cell.canvas, pencil, settings.motion, settings.force).build(strokes)
scene = DrawingRig.tool_scene(cell, 1, "pencil")
tone = PlanInkReplay(cell.canvas, cell.frame).replay(plan, DrawingRig.tool_ink(cell, scene, "pencil")).paper_tone
```

For `still_life_003` this gives 448 strokes (budget 450, spacing scale 1.98), 21,432 rows, planned depth 4 mm,
18,490 pressed rows; the process takes 3.1 s wall time from start to the replayed tone.

## Planner

### Geometry

The target's longer side spans the placement's box; one target pixel is `placement.size` / max(H, W) m and image
point (x, y) px is the em point (x, y) / max(H, W) of `GlyphPlacement.to_painter` (image x → painter +y, image y →
painter +x), so the drawing appears upright in the top-down view. Pixel (r, c) is centred at image (c + 0.5,
r + 0.5). Hatch angles are view angles, counter-clockwise from view right (painter +y; view up is painter −x), the
convention of the hatch calibration (`docs/ur3_pencil.md`). At a 10 cm box a 512 px target pixel is 0.195 mm.

### Contours

`ContourLines.trace`: the fine `LineMap` skeleton is split into pixel paths. Two skeleton pixels are adjacent when
they are 4-neighbours, or diagonal neighbours neither of whose shared 4-neighbours is a skeleton pixel (m-adjacency,
so a staircase step is one path); pixels with other than two adjacent pixels are nodes (ends, junctions), and each
path runs from a node to the next node through pixels with two adjacent pixels; closed loops of such pixels are
closed paths. Each path through the pixel centres is simplified with Ramer–Douglas–Peucker (every traced pixel
centre within `contour_tolerance` of the result) and dropped when its simplified length is below
`min_contour_length`. Each remaining polyline is one stroke, drawn with the pencil down through its corners.

### Direction zones

`HatchDirections.zones` (`hatch_directions.py`) turns the traced contours into hatch directions:

1. Every contour segment (painter m mapped to target px) has a view angle a and a length L. On cells of
   `direction_grid_step` px the field sums L exp(−d² / 2σ²) (cos 2a, sin 2a) over the segments, d the distance (mm)
   from the cell centre to the segment, σ = `direction_sigma`, and the weight W the same sum without the vector;
   doubled angles make a and a + 180° equal. Cell values are interpolated bilinearly to the pixel centres.
2. Pixels with W below `direction_min_weight` (mm of contour) are background and take `background_deg`; the others
   take half the angle of their summed vector, the local mean contour direction.
3. Directions are binned by `direction_bin_deg`; zones are 4-connected pixels of one bin (background is its own bin).
   Zones below `min_zone_area` join the neighbouring zone holding most of their one-pixel ring, smallest first,
   until none is smaller.
4. A zone's angle is half the angle of the sum of its pixels' vectors (background zones: `background_deg`).

### Hatching

`Hatching.lines`:

1. The target darkness is blurred with σ = `tone_sigma` (`BlurredTone.blur`, normalised, nothing assumed beyond the
   image) and level k is the region where the blurred darkness is at least `tone_thresholds[k]`.
2. Layer lines, per direction zone z: lines at the zone's angle plus the layer's `turn_deg` through the points
   (s_k + `offset`) w from the box centre across the lines, w = `spacing` × spacing scale, clipped to the zone's
   bounding box. s_0 = 0 and each gap s_k − s_(k−1) is 1 + `hatch_gap_spread` u, u in [0, 1) drawn by
   `numpy.random.default_rng((hatch_gap_seed, layer index, z, side))` (side 0 for k > 0, 1 for k < 0), so
   consecutive lines are w to (1 + `hatch_gap_spread`) w apart and never closer than w; the draws do not depend on
   w, so the spacing scale moves every line in proportion. Within a zone, two layers cross at the difference of
   their turns; lines of different zones do not overlap. With spread 0 a layer is periodic (s_k = k); with fixed
   view angles at multiples of 22.5° for all zones (the planner before contour-tied zones) eight periodic layers
   superposed into a regular lattice of star-shaped crossings in the dark regions (Gap spread and 1,500 strokes).
3. Runs: each line is sampled every 0.1 mm; a sample is inside when the bilinear blurred darkness is at least the layer
   level's threshold and the sample's pixel belongs to the zone; maximal inside stretches are runs. Gaps up to
   `max_hatch_gap` are bridged, runs shorter than `min_hatch_length` dropped, and a run is shortened by the pencil's
   `tip_radius` (the mark of a line extends that far beyond its end points) at each end where it leaves its tone
   region or meets the image box; at its zone's border it keeps its full length, so neighbouring zones' lines meet.

The runs are a deterministic function of the target and the settings (Measurements → Determinism).

### Mark limits and stroke budget

- The pencil's mark diameter is 2 `tip_radius` = 0.6 mm (the contact disc of `GraphiteCanvas`; on the 0.125 mm
  raster a line is 5 px = 0.625 mm wide). `SketchPlanner` raises `ValueError` when it exceeds `max_mark_diameter`, or
  when a layer spacing is below the minimum gap g_min = `min_spacing_factor` × mark diameter = 1.2 mm.
- Budget: a plan holds at most `max_strokes` strokes, each contour polyline and each hatch run counting once.
  Contours have priority: with more contour polylines than the budget, the longest are kept and there is no
  hatching. Otherwise the hatching gets the remaining strokes, and every layer spacing is multiplied by the smallest
  s = 1.05^j (j = 0, 1, …) for which the runs fit; with s ≥ 1 every gap stays at least g_min. One common factor
  thins all layers alike: each layer's blurred darkness falls by about 1 / s and the order of the tone levels is
  kept. `plan` raises `ValueError` when no s up to the one spacing the narrowest layer's lines a box diagonal apart
  fits.
- `SketchStrokes` records `max_strokes`, the `spacing_scale` used and `dropped_contours`.

### Order

`StrokeOrder.order` per group: the contours, then the layers in ascending level; within a group greedy nearest
neighbour with reversal, continuing from the last point of the previous group (the first group starts with its first
stroke as given). At the defaults, 92.4 % of consecutive hatch strokes of one layer are drawn in opposite directions
(10,132 pairs over the 24 targets), the pen-up move between them has a median of 3.2 mm, p90 7.7 mm, maximum
104 mm.

## Row builder

`SketchTargetBuilder(canvas, pencil, motion, force).build(strokes)`, per stroke in the UR3 painter frame with the
press depth of segment j d_j = `pencil.depth_for(F_j)`, F_j the stroke's own force of that segment
(`SketchStroke.forces`, one per segment) or, when they are None, the builder's `force` (4 mm at 8 N):

1. travel at `lift_height` to above the first point, `travel_step` per row;
2. descend to `approach_height` (`travel_step`), then to the paper top (`approach_step`);
3. plunge to depth d_0 (`plunge_step`); hold `dwell_steps` rows;
4. along each polyline segment j: where d_j differs from the last row's depth, first `FORCE_RAMP` (1 mm) along the
   segment to depth d_j (the depth changes while the pencil moves on, `spacing` per row); then ceil(rest /
   `spacing`) equal rows at d_j, the last on the segment end; a stroke of one force gets constant-depth rows;
5. rise to `approach_height` (`rise_step`), then to `lift_height` (`travel_step`).

Each move is split into the fewest equal rows of at most its step. Planned depth = max(0, paper top − z); the stroke
index is the stroke's index in `strokes.strokes` while pressed, −1 in the air. With `depth_lead_steps` the commanded z
of row t is the planned z of row t + lead (the last row's beyond the end), as `BrushTargetBuilder`; `depth` stays the
planned depth. `yaw` is zero. Rows are converted with `CanvasMap.to_burger`.

`PlanInkReplay` reads only `targets_burger`, `depth` and `yaw` (`RowPlan`), so it replays a `SketchPlan` with
`PencilInk` as it replays a `BrushPlan` with `BrushInk`: tips at the paper top minus the planned depth, the commanded
z unused.

## Defaults

`SketchSettings.default()` (Episode measurements → Chosen defaults):

| Setting | Value | Choice |
|---|---|---|
| `line_map` | `LineMapSettings()` (fine) | outer contours, box edges, cast-shadow outlines and the table–backdrop line (`docs/sketch_targets.md`) |
| `contour_tolerance`, `min_contour_length` | 0.5 mm, 3 mm | 3–19 contour polylines per target; segments median 4.6 mm (p10 2.6, p90 14.1, max 99.8 mm), median 2 and at most 27 segments per polyline |
| `tone_sigma` | 1 mm | |
| `tone_thresholds` | 0.083, 0.231, 0.351, 0.448, 0.526, 0.588, 0.639, 0.680 | midpoints between the level darknesses below |
| `layers` | 8 layers, level k = layer k, spacing 1.2 mm each, turns 0°, 25°, −25°, 12.5°, −12.5°, 20°, −20°, 6°, offsets 0.5, 0.882, 0.264, 0.646, 0.028, 0.41, 0.792, 0.174 | crossings within a zone at most 50° (Contour-tied directions) |
| `direction_sigma`, `direction_min_weight`, `background_deg` | 2 mm, 4 mm, 45° | contour influence and background (Contour-tied directions) |
| `direction_bin_deg`, `min_zone_area`, `direction_grid_step` | 60°, 4 cm², 4 px | zone size (Contour-tied directions → Budget 1,500 and larger zones) |
| `min_hatch_length`, `max_hatch_gap` | 2 mm, 1 mm | |
| `hatch_gap_spread`, `hatch_gap_seed` | 0, 0 | equal line gaps within a zone (Contour-tied directions → Gap spread with zones) |
| `max_strokes` | 1,500 | 18 of the 24 still lifes stop at the minimum gap below it (Budget 1,500 and larger zones) |
| `max_mark_diameter`, `min_spacing_factor` | 0.625 mm, 2 | minimum gap 1.2 mm |
| `force` | 8 N | depth 4 mm, one force for all planned strokes |
| `motion` | spacing 1 mm, travel 4 mm per row, lift 3 mm, approach from 1 mm at 1 mm per row, plunge and rise 1 mm per row, no dwell, depth lead 1 row | |

Offsets are frac(0.5 + i (3 − √5) / 2) for layer i, rounded to 3 decimals.

The layer design and the level table below were measured with periodic layers at fixed view angles (gap spread 0). Layer design.
Graphite of crossing layers adds per pixel and darkness saturates as 0.85 (1 − e^−g), so for layers
at different angles the blurred darkness of layers with single-layer darknesses d_i is about
0.85 (1 − Π (1 − d_i / 0.85)): the hatch calibration at 8 N gives 0.350 / 0.466 / 0.556 for 2 / 3 / 4 layers at
1 mm from d = 0.198, against the measured 0.350 / 0.469 / 0.560 (`docs/ur3_pencil.md`). A single layer at spacing s
(1–4 mm) gives d = 0.1975 mm / s. With every spacing at least the minimum gap of 1.2 mm a layer gives at most
d = 0.165, and 8 directions reach 0.698. Over a random sample of 400,000 of the pooled pixels of the 24 targets
blurred at 1 mm, the L1 quantisation error of the level darknesses (paper below the first threshold, thresholds at
midpoints) is:

| Design | Level darknesses | Quantisation MAE |
|---|---|---|
| 8 layers at 1.2 mm, level k adds layer k (default) | 0.165, 0.297, 0.404, 0.491, 0.560, 0.616, 0.662, 0.698 | 0.0411 |
| 8 levels of one layer each, spacings ≥ 1.2 mm optimised (L1 Lloyd iteration, 40 starts) | 0.165, 0.294, 0.392, 0.455, 0.531, 0.588, 0.639, 0.680 | 0.0413 |
| 8 layers at 1.4 mm / 1.6 mm | up to 0.651 / 0.608 | 0.0443 / 0.0475 |
| 6 layers at 1.2 mm | up to 0.616 | 0.0536 |

With the budget unlimited, the blurred (2 mm) replay darkness in the interior of each level
region (pixels at least 3 mm from another level) follows these values (pooled over the 24 targets):

| Level | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Design darkness | 0 | 0.165 | 0.297 | 0.404 | 0.491 | 0.560 | 0.616 | 0.662 | 0.698 |
| Replay, interior mean | 0.010 | 0.169 | 0.304 | 0.412 | 0.496 | 0.566 | 0.621 | 0.666 | 0.702 |
| Target, interior mean | 0.010 | 0.217 | 0.293 | 0.389 | 0.495 | 0.558 | 0.603 | 0.659 | 0.801 |
| Share of the pixels | 2.7 % | 9.9 % | 24.2 % | 31.0 % | 4.7 % | 5.7 % | 4.4 % | 2.6 % | 14.9 % |

The replay's MAE at 2 mm (0.0388) is within 0.0006 of the MAE of the level darknesses themselves (each level region
painted with its replay mean, then blurred: 0.0382); 0.017 of it comes from level 8 (shadows and the darkest
backdrops, target 0.80, drawn 0.70).

## Measurements

Code at the commit of this document, `.venv` (MuJoCo 3.17.0), CPU only. Targets `still_life_v1` (24, 512 px) in a
10 cm box centred on the canvas centre. Replay: `PlanInkReplay` on the episodes' own `PencilInk` (pencil scene of
`DrawingRig.tool_scene`, `configs/pencil.json`), the paper tone cropped to the box (raster rows 788–1588, columns
440–1240, 800 × 800 px at 0.125 mm), the target resampled bilinearly to the raster pixel centres, and
`BlurredTone((0.002, 0.004, 0.008)).compare(drawn, target, 8000)`. Coverage is the share of box pixels with
darkness > 0.05. Rows in the air are rows with planned depth 0; travel share is their share of all rows. Raw output:
`runs/sketch/deterministic/phase4/` (scratch tools in `runs/sketch/phase4/scripts/` and
`runs/sketch/deterministic/scripts/`, gitignored).

### Stroke budget

Means over the 24 targets (MAE / r at σ 2, 4, 8 mm of contours and hatching together; target mean darkness 0.433;
"unlimited" is `max_strokes` 1,000,000):

| Budget | Strokes used | Spacing scale | Coverage | Drawn length (m) | Rows | Air rows | Travel share | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unlimited | 933.9 | 1.00 | 0.816 | 29.94 | 42,821 | 5,868 | 0.137 | 0.424 | 0.039 / 0.035 / 0.031 | 0.968 / 0.972 / 0.974 | 0.984 |
| 600 | 584.1 | 1.61 | 0.666 | 18.93 | 27,119 | 3,803 | 0.141 | 0.306 | 0.130 / 0.130 / 0.130 | 0.975 / 0.979 / 0.983 | 0.917 |
| **450 (default)** | 441.1 | 2.15 | 0.566 | 14.31 | 20,593 | 2,970 | 0.145 | 0.244 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 |
| 300 | 294.2 | 3.25 | 0.430 | 9.58 | 13,994 | 2,191 | 0.158 | 0.173 | 0.259 / 0.259 / 0.259 | 0.972 / 0.979 / 0.984 | 0.664 |
| 150 | 146.0 | 6.86 | 0.246 | 4.77 | 7,179 | 1,299 | 0.183 | 0.092 | 0.341 / 0.341 / 0.341 | 0.867 / 0.956 / 0.967 | 0.383 |

- Every run kept all contours (10.9 per target, 0.38 m); the budget is spent on hatch runs. Contours alone (567 rows,
  air share 0.144): drawn mean 0.008, MAE 0.425, r 0.181 / 0.155 / 0.138, SSIM 0.041 at 2 / 4 / 8 mm, the same in
  every run. Hatching alone has an MAE 0.004–0.007 higher than contours and hatching together from 600 down to 150
  strokes (the contours add darkness) and within 0.0008 of it at the unlimited budget; its correlation at 2 mm differs
  from theirs by at most 0.004 down to 300 strokes and is 0.013 higher at 150 strokes (0.020 at 4 mm).
- MAE grows almost linearly as the budget falls, because the drawing gets lighter as a whole (drawn mean 0.42 →
  0.09); the correlation stays at 0.968–0.976 at 2 mm from the unlimited budget down to 300 strokes and drops to 0.867
  at 150, where the lines are 8 mm apart and σ = 2 mm no longer smooths them (σ / spacing 0.24).
- The smallest distance between runs on neighbouring lines of one layer (exact segment distance, all targets) is
  1.459 mm at 450 strokes and 1.200 mm, the minimum gap, at the unlimited budget.
- In the native-resolution crops (`budget_sheets/raw_sheet_*.png`, 320 × 320 raster px = 40 mm at 1 px per raster
  pixel), the unlimited budget fills the darkest regions: 8 directions at 1.2 mm leave almost no paper (coverage
  0.82). At 600 strokes the dark regions are a dense mesh with small holes, at 450 a mesh of lines with visible paper
  between them, at 300 and 150 single lines with large gaps, where the eight directions cross in star-like knots; table
  and backdrop are open cross-hatching from 600 strokes down.

Default budget 450: of the budgets measured, the largest at which the darkest regions remain distinguishable lines
in the native-resolution crops; it keeps the correlation of 600 strokes (0.976 / 0.981 / 0.985 at 2 / 4 / 8 mm against
0.975 / 0.979 / 0.983) and the lines it leaves are 2.6 mm apart on average (σ / spacing 0.78 at 2 mm, so the blurred
image shows no line pattern), with 20,593 rows (24 % fewer than 600 strokes). Its cost is tone: MAE 0.188 against
0.130 at 600 strokes, drawn mean 0.244 against the target's 0.433.

### Default plans, per target

Default settings (budget 450). Hatch lines per layer L0–L7; strokes = pen lifts; drawn length of contours and
hatching:

| Target | Contours | Hatch lines L0–L7 | Strokes | Scale | Drawn (m) | Rows | Travel share | Coverage | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 000 | 7 | 74 / 89 / 75 / 79 / 25 / 32 / 27 / 32 | 440 | 1.71 | 17.08 | 23,198 | 0.122 | 0.673 | 0.162 / 0.162 / 0.162 | 0.982 / 0.988 / 0.987 | 0.903 |
| 001 | 13 | 58 / 82 / 72 / 75 / 59 / 30 / 34 / 21 | 444 | 2.08 | 15.14 | 21,428 | 0.137 | 0.617 | 0.181 / 0.181 / 0.181 | 0.973 / 0.974 / 0.972 | 0.866 |
| 002 | 8 | 110 / 114 / 57 / 29 / 40 / 26 / 30 / 26 | 440 | 1.22 | 17.71 | 23,829 | 0.118 | 0.698 | 0.032 / 0.031 / 0.031 | 0.979 / 0.987 / 0.995 | 0.983 |
| 003 | 13 | 75 / 82 / 78 / 72 / 54 / 25 / 28 / 21 | 448 | 1.98 | 15.10 | 21,432 | 0.137 | 0.603 | 0.155 / 0.155 / 0.155 | 0.980 / 0.981 / 0.979 | 0.891 |
| 004 | 9 | 52 / 67 / 56 / 60 / 46 / 62 / 61 / 37 | 450 | 2.41 | 16.10 | 22,639 | 0.139 | 0.612 | 0.225 / 0.225 / 0.225 | 0.983 / 0.988 / 0.992 | 0.831 |
| 005 | 15 | 56 / 60 / 38 / 63 / 48 / 62 / 63 / 41 | 446 | 2.93 | 12.41 | 18,983 | 0.170 | 0.491 | 0.295 / 0.295 / 0.295 | 0.982 / 0.988 / 0.992 | 0.674 |
| 006 | 11 | 55 / 62 / 53 / 61 / 39 / 60 / 54 / 42 | 437 | 2.53 | 14.44 | 20,766 | 0.145 | 0.575 | 0.230 / 0.230 / 0.231 | 0.962 / 0.972 / 0.984 | 0.793 |
| 007 | 5 | 75 / 77 / 29 / 66 / 42 / 62 / 63 / 13 | 432 | 1.89 | 14.76 | 20,891 | 0.137 | 0.563 | 0.136 / 0.136 / 0.136 | 0.979 / 0.984 / 0.990 | 0.895 |
| 008 | 18 | 47 / 65 / 60 / 58 / 49 / 55 / 57 / 37 | 446 | 2.79 | 14.30 | 20,813 | 0.152 | 0.561 | 0.265 / 0.265 / 0.265 | 0.979 / 0.984 / 0.987 | 0.758 |
| 009 | 10 | 57 / 60 / 54 / 62 / 47 / 61 / 58 / 41 | 450 | 2.65 | 14.60 | 21,190 | 0.150 | 0.568 | 0.272 / 0.272 / 0.272 | 0.992 / 0.996 / 0.998 | 0.767 |
| 010 | 13 | 56 / 77 / 61 / 73 / 40 / 74 / 27 / 29 | 450 | 2.29 | 14.73 | 21,157 | 0.144 | 0.597 | 0.229 / 0.229 / 0.229 | 0.958 / 0.961 / 0.965 | 0.804 |
| 011 | 4 | 68 / 73 / 34 / 66 / 43 / 65 / 62 / 21 | 436 | 2.08 | 14.51 | 20,713 | 0.141 | 0.554 | 0.150 / 0.150 / 0.150 | 0.982 / 0.984 / 0.985 | 0.890 |
| 012 | 18 | 68 / 70 / 33 / 63 / 44 / 59 / 56 / 38 | 449 | 2.18 | 11.70 | 18,072 | 0.168 | 0.427 | 0.207 / 0.207 / 0.206 | 0.992 / 0.995 / 0.996 | 0.718 |
| 013 | 12 | 64 / 73 / 64 / 71 / 52 / 34 / 27 / 33 | 430 | 2.29 | 13.95 | 20,069 | 0.143 | 0.581 | 0.226 / 0.226 / 0.226 | 0.981 / 0.986 / 0.986 | 0.804 |
| 014 | 6 | 95 / 87 / 37 / 86 / 53 / 25 / 25 / 15 | 429 | 1.48 | 12.26 | 18,286 | 0.154 | 0.488 | 0.103 / 0.103 / 0.103 | 0.980 / 0.986 / 0.994 | 0.878 |
| 015 | 16 | 52 / 59 / 53 / 52 / 48 / 51 / 58 / 42 | 431 | 3.07 | 12.26 | 18,654 | 0.168 | 0.514 | 0.294 / 0.294 / 0.293 | 0.971 / 0.979 / 0.986 | 0.687 |
| 016 | 9 | 65 / 72 / 59 / 71 / 48 / 69 / 21 / 22 | 436 | 2.18 | 15.10 | 21,275 | 0.136 | 0.602 | 0.195 / 0.195 / 0.195 | 0.966 / 0.968 / 0.971 | 0.848 |
| 017 | 12 | 73 / 82 / 47 / 75 / 52 / 38 / 28 / 35 | 442 | 2.08 | 12.45 | 18,764 | 0.158 | 0.520 | 0.158 / 0.158 / 0.158 | 0.991 / 0.995 / 0.997 | 0.856 |
| 018 | 6 | 71 / 72 / 34 / 63 / 44 / 60 / 57 / 42 | 449 | 1.98 | 15.13 | 21,432 | 0.137 | 0.558 | 0.185 / 0.185 / 0.184 | 0.976 / 0.984 / 0.995 | 0.827 |
| 019 | 19 | 78 / 79 / 41 / 71 / 50 / 65 / 29 / 17 | 449 | 2.08 | 11.28 | 17,638 | 0.169 | 0.441 | 0.163 / 0.163 / 0.163 | 0.980 / 0.984 / 0.989 | 0.774 |
| 020 | 13 | 69 / 81 / 40 / 68 / 46 / 69 / 21 / 28 | 435 | 2.18 | 12.92 | 19,112 | 0.154 | 0.523 | 0.196 / 0.196 / 0.196 | 0.959 / 0.962 / 0.967 | 0.801 |
| 021 | 3 | 68 / 64 / 54 / 61 / 40 / 50 / 57 / 36 | 433 | 2.18 | 16.61 | 22,698 | 0.125 | 0.623 | 0.217 / 0.217 / 0.217 | 0.946 / 0.954 / 0.972 | 0.833 |
| 022 | 17 | 74 / 80 / 51 / 77 / 45 / 34 / 40 / 25 | 443 | 1.98 | 12.73 | 18,986 | 0.155 | 0.535 | 0.183 / 0.183 / 0.183 | 0.975 / 0.980 / 0.982 | 0.823 |
| 023 | 5 | 104 / 107 / 47 / 91 / 22 / 24 / 20 / 21 | 441 | 1.34 | 16.06 | 22,203 | 0.128 | 0.655 | 0.061 / 0.061 / 0.061 | 0.971 / 0.974 / 0.982 | 0.975 |
| mean | 10.9 | 69.3 / 76.4 / 51.1 / 67.2 / 44.8 / 49.7 / 41.8 / 29.8 | 441.1 | 2.15 | 14.31 | 20,593 | 0.145 | 0.566 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 |

Rows range 17,638–23,829; about 14.3 rows per stroke beyond the drawn length (1 mm per row), of which 6.7 in the air.

### Determinism

The hatching is a deterministic function of the target and the settings (the line gaps are draws of generators
with the fixed `hatch_gap_seed`), and so is the whole plan: two planning processes of the 24 targets at budgets 150,
300, 450, 600 and unlimited give bitwise equal strokes (kind, layer, force, points), `SketchStrokes` records and
`SketchPlan` arrays (`runs/sketch/deterministic/scripts/plan_dump.py`), with gap spread 0 (planner of `fab74ee`) and
with gap spread 0.5 (53,832 arrays, `runs/sketch/image_copy/gap_spread_plans.npz`).

At the default budget (means over the 24 targets), a seeded perturbation of the hatching (gaps between consecutive
lines varied by up to ±15 %, runs turned by up to 2.5°, run ends moved by up to 1.5 mm) lowered the correlation on
every target (by 0.0002–0.0119 at 2 mm, mean 0.0047), raised the mean MAE and drew 0.94 % of the hatch length outside
its layer's tone region (outside share, Episodes → `scripts/write_sketches.py`: 0.0094 against 0.0000):

| Hatching | Strokes | Spacing scale | Coverage | Rows | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 / 4 / 8 |
|---|---|---|---|---|---|---|---|
| deterministic | 441.1 | 2.15 | 0.566 | 20,593 | 0.1883 / 0.1883 / 0.1883 | 0.9759 / 0.9806 / 0.9851 | 0.828 / 0.836 / 0.841 |
| seeded perturbation | 441.1 | 2.14 | 0.564 | 20,548 | 0.1892 / 0.1890 / 0.1889 | 0.9712 / 0.9791 / 0.9847 | 0.826 / 0.835 / 0.841 |

### Observations from the sheets

`default/sheet_*.png` (target | replay | both blurred at 2 mm | contours only | hatching only), `default/overlays/`
(target | contours over the faded target | hatch runs coloured by layer), `default/crops/` (target and replay at
800 px):

- The blurred replays show each target's masses in the target's order: backdrop darker than the table, cast shadows
  and shade sides darkest, lit faces of spheres, cylinders and box tops white; the whole drawing is lighter than the
  target (drawn mean 0.24 against 0.43), most of all in the shadows and the dark backdrops of 005, 009 and 012.
- Smooth shading on spheres and cylinders is split into level bands whose borders show as steps after the blur.
- Contours: object outlines, box edges, cast-shadow outlines and the table–backdrop line as polylines of straight
  segments. Where the line map misses the outline between an object's shade side and its cast shadow (ISSUE-043), one
  contour runs around the object and its shadow together (the capsule and its shadow in `still_life_001`), and only
  the hatching separates the shade side from the lit side.

### Timing

Default plans, 24 targets, 6 processes while 16 other replay processes ran (32 threads): planning 0.53–3.11 s per
target (mean 1.64 s, of which the budget's scale search is most: 0.21 s without a budget), row building 0.09 s,
replay 1.6–7.5 s (20,593 rows on average), `BlurredTone.compare` 0.95 s; 65 s wall time for the 24 targets × 3
replays. A single process plans, builds and replays `still_life_003` in 3.1 s including imports and the scene build.

### Brush plans after the `RowPlan` change

`PlanInkReplay` takes a `RowPlan`; it no longer imports `BrushPlan`. `write_glyphs.py --replay-only --chars 永我口
--fonts lxgw_wenkai --sizes 0.07 --planner naive --technique ends --cache-dir data/generated/ur3/phase5_glyph_cache`
with `configs/brush_dragged.json --contact-path` and with `configs/brush.json`, before (clean tree at `810ec27`) and
after: `samples.npz`, `ends.npz` and `failures.json` byte-identical, `episodes.jsonl` and `summary.json` equal apart
from wall times. The plans of the same 6 glyphs and their `PlanInkReplay` records (156 arrays: `targets_burger`,
`depth`, `stroke_index`, `yaw`, tips and yaws, per-stroke samples, rows and depths, replay `press_depth`,
`bristle_dir`, `footprint_radius`, `paper_mask`, `yaw`) are bitwise equal.

## Stroke optimiser

`StrokeOptimizer(settings, pencil).optimize(strokes, target, placement)` (`stroke_optimizer.py`) starts from the
planner's strokes at a budget and changes only the hatch strokes. Each hatch stroke stays one straight segment with
its planned direction; its two ends slide along its line, the line moves across, and the stroke gets its own force.
The number of strokes, their order, kinds and layers and the contours stay as planned. The result goes to
`SketchTargetBuilder` unchanged: a stroke with its own force is pressed to `pencil.depth_for(force)`.

### Method

- Parameters: per hatch stroke, in the frame of its planned midpoint m, unit direction e (start to end) and normal n,
  the start m + c n + a0 e, the end m + c n + a1 e and the force F; at the start a0 = −l/2, a1 = l/2, c = 0 and F the
  stroke's force or `builder_force`.
- Constraints, applied as a projection after every step: F in [`min_force`, `max_force`]; when the line at offset c
  crosses the box along less than `min_length`, c moves towards the offset of the box centre until it does
  (bisection); a0 and a1 clipped to the line's stretch inside the box; a stroke shorter than `min_length` extended
  about its midpoint within that stretch. The direction never changes.
- Objective J = L + R on a working grid of `grid_px_per_m` over the drawing box (pixel centres at painter top-left +
  ((i + 0.5) h, (j + 0.5) h), h = box / n):
  - L = Σ_σ w_σ · mean((B_σ D − B_σ T)²), B_σ the edge-normalised Gaussian blur of `BlurredTone` (the same
    `gaussian_filter` kernel, truncated at 4 σ, divided by the blur of ones), T the target bilinear at the pixel
    centres (nearest beyond the outer target pixel centres), D = `max_darkness` (1 − exp(−G / `saturation_graphite`))
    and G the graphite of contours and hatch strokes added per pixel, in units per pencil raster pixel.
  - Soft line: the disc deposit of `GraphiteCanvas` is replaced by an isotropic Gaussian with the disc's per-axis
    standard deviation s = `tip_radius` / 2 = 0.15 mm swept along the segment: g(x) = wear · F / `paper_px_per_m`² ·
    N(u; s) · (Φ(t / s) − Φ((t − l) / s)), t and u along and across the segment from its start. g integrates to the
    deposit wear · F · l of the disc model. Graphite is rendered within 4 s of a segment; contours are rendered once
    at `builder_force`, segment by segment. The stationary deposits of the plunge and the rise are not modelled.
  - Spacing penalty R = `spacing_weight` · h / (2 √π r) · Σ_layers Σ_x ((Σ_strokes m)² − Σ m²), the pairwise overlap
    of soft masks m = exp(−u² / 2r²) (Φ(t / r) − Φ((t − l) / r)) of hatch strokes of the same `layer`,
    r = `min_gap` / (2 √3) = 0.35 mm. Two parallel strokes of one layer overlapping along O metres add
    `spacing_weight` · O · exp(−d² / 4r²) at distance d: `spacing_weight` · O when they coincide, e^−3 of it at
    d = `min_gap`.
- Gradient: dL/dD = Σ_σ w_σ (2 / n²) K_σ((B_σ D − B_σ T) / K_σ 1) (K_σ the unnormalised blur, symmetric and therefore
  its own adjoint); dL/dG = dL/dD · (`max_darkness` / `saturation_graphite`) exp(−G / `saturation_graphite`);
  dR/dm = `spacing_weight` · h / (√π r) · (Σ layer masks − m). Each stroke's gradient with respect to a0, a1, c and F
  is the sum over the pixels of its band of these fields times the analytic derivatives of its g and m.
- Steps: Adam (β 0.9 / 0.999, ε 1e−8) on J divided by its start value, step sizes `position_step` for a0, a1, c and
  `force_step` for F, decayed by a cosine from 1 to `final_step_fraction`.
- `OptimizedStrokes`: the strokes, L per sigma and weighted and R before every step and after the last, the
  predicted darkness D of the result on the working grid, the wall time. `predict(strokes, placement)` is the same
  renderer for any strokes (force None at `builder_force`).

`OptimizerSettings.default()`:

| Setting | Value | Choice |
|---|---|---|
| `sigmas`, `weights` | 2, 4, 8 mm; 1, 1, 1 | the scales of the blurred scores |
| `iterations` | 300 | L(250) / L(300) is at most 1.021 over the 72 runs below, L(200) / L(300) at most 1.090 |
| `position_step`, `force_step`, `final_step_fraction` | 0.5 mm, 0.3 N, 0.05 | Design trials |
| `min_force`, `max_force` | 2 N, 16 N | the pencil's four levels between 2 and 16 N (`docs/ur3_pencil.md`); 16 N is 8 mm of depth |
| `min_length` | 3 mm | |
| `min_gap`, `spacing_weight` | 1.2 mm, 0.3 per m | the planner's minimum gap; Design trials |
| `builder_force` | 8 N | `SketchSettings.default().force`, the force the builder gives the contours |
| `grid_px_per_m` | 4000 (0.25 mm) | Renderer checks |

### Renderer checks

- Cross integral of darkness of one straight line (mm), continuous disc model against the soft line with
  s = `tip_radius` / 2 (the probe's raster values in `docs/ur3_pencil.md` are 0.032, 0.062, 0.117, 0.205, 0.274,
  0.326 at 1, 2, 4, 8, 12, 16 N):

| Force (N) | 1 | 2 | 4 | 8 | 12 | 16 | 32 (16 N, 2 passes) |
|---|---|---|---|---|---|---|---|
| Disc | 0.0321 | 0.0620 | 0.1158 | 0.2035 | 0.2702 | 0.3210 | 0.4313 |
| Soft line | 0.0320 | 0.0618 | 0.1153 | 0.2025 | 0.2693 | 0.3214 | 0.4461 |

  The best single s for 2–16 N with 1 and 2 passes is 0.146 mm; the peak-matched s = 0.188 mm overestimates 16 N by
  9 %.
- Sampling: the cross sum of the soft line's darkness on a grid of pitch 0.25 mm varies with the line's sub-pixel
  position by ±0.2 % (2 N) to ±0.7–0.8 % (8–32 N); at 0.5 mm by −31 % to +30 % (2 N).
- Gradient against central differences (12 strokes of two layers, 2 × 2 cm box, spacing penalty on): largest
  deviation 2.7e−9 of the largest gradient component per parameter.
- Penalty of two parallel 30 mm strokes of one layer (`spacing_weight` 1): 0.0296 / 0.0140 / 0.00147 at 0 / 0.6 /
  1.2 mm apart against 0.0300 / 0.0142 / 0.00149 from the formula above (the soft ends shorten the overlap).
- Predicted against replayed: `predict` of each stroke set blurred on the working grid against the `PencilInk` replay
  blurred on the raster and averaged 2 × 2 onto the working grid, means over the 24 targets:

| Budget | Strokes | Mean signed (predicted − replay) 2 / 4 / 8 mm | Mean absolute 2 / 4 / 8 | Largest absolute 2 / 4 / 8 |
|---|---|---|---|---|
| 150 | rule-based | −0.0008 / −0.0008 / −0.0008 | 0.0010 / 0.0008 / 0.0008 | 0.0103 / 0.0052 / 0.0028 |
| 150 | optimised | +0.0025 / +0.0025 / +0.0025 | 0.0030 / 0.0027 / 0.0026 | 0.0121 / 0.0076 / 0.0053 |
| 300 | rule-based | −0.0014 / −0.0014 / −0.0014 | 0.0016 / 0.0015 / 0.0014 | 0.0169 / 0.0094 / 0.0052 |
| 300 | optimised | +0.0020 / +0.0020 / +0.0020 | 0.0034 / 0.0028 / 0.0023 | 0.0152 / 0.0081 / 0.0054 |
| 450 | rule-based | −0.0018 / −0.0018 / −0.0018 | 0.0021 / 0.0019 / 0.0018 | 0.0218 / 0.0118 / 0.0065 |
| 450 | optimised | +0.0006 / +0.0006 / +0.0006 | 0.0032 / 0.0025 / 0.0019 | 0.0200 / 0.0106 / 0.0057 |

  One 30 mm stroke replayed alone is darker than predicted: total darkness (sum × pixel area) 6.215 against
  6.117 mm² at 8 N and 9.974 against 9.720 mm² at 16 N, over its middle 20 mm 4.098 against 4.072 mm² and 6.529
  against 6.461 mm². At 8 N the middle difference scaled to the 30 mm line is 0.039 mm² and the remaining 0.058 mm²
  lies at the two ends, where the plunge and the rise deposit (`runs/sketch/phase5/scripts/cap_check.py`).

### Design trials

`still_life_003`, `005` and `012` at budgets 450 and 150, replayed as below; means over the three targets (pairs:
nearly parallel hatch strokes, directions within 15°, with at least half of the shorter one within the distance of
the other; per target):

| Variant | Budget | MAE 2 / 8 | r 2 / 8 | L end / start | Pairs ≤ 0.6 mm | Pairs ≤ 1.2 mm | Turn median / max | Optimise (s) |
|---|---|---|---|---|---|---|---|---|
| ends free in painter x, y (direction free), step 0.2 mm, no penalty | 450 | 0.058 / 0.036 | 0.971 / 0.992 | 0.074 | 17.3 | 124.7 | 7.1° / 62.3° | 25 |
| same | 150 | 0.208 / 0.198 | 0.765 / 0.831 | 0.359 | 0.0 | 15.0 | 12.2° / 61.8° | 21 |
| direction fixed, step 0.2 mm, no penalty | 450 | 0.076 / 0.051 | 0.941 / 0.970 | 0.129 | 19.0 | 72.3 | 0 | 24 |
| same | 150 | 0.235 / 0.219 | 0.587 / 0.608 | 0.466 | 0.0 | 13.3 | 0 | 21 |
| direction fixed, step 0.5 mm, no penalty | 450 | 0.060 / 0.036 | 0.960 / 0.982 | 0.092 | 43.0 | 146.7 | 0 | 26 |
| same | 150 | 0.188 / 0.164 | 0.619 / 0.651 | 0.324 | 0.0 | 15.0 | 0 | 22 |
| direction fixed, step 0.2 mm, `spacing_weight` 0.3 | 450 | 0.081 / 0.056 | 0.935 / 0.974 | 0.145 | 0.0 | 0.0 | 0 | 61 |
| same | 150 | 0.239 / 0.224 | 0.587 / 0.607 | 0.481 | 0.0 | 0.0 | 0 | 45 |
| **direction fixed, step 0.5 mm, `spacing_weight` 0.3 (default)** | 450 | 0.069 / 0.043 | 0.949 / 0.985 | 0.120 | 0.0 | 0.0 | 0 | 66 |
| same | 150 | 0.190 / 0.168 | 0.618 / 0.629 | 0.335 | 0.0 | 0.0 | 0 | 46 |
| direction fixed, step 0.2 mm, `spacing_weight` 3 | 450 | 0.084 / 0.058 | 0.931 / 0.974 | 0.154 | 0.0 | 0.0 | 0 | 61 |
| same | 150 | 0.241 / 0.226 | 0.571 / 0.604 | 0.490 | 0.0 | 0.0 | 0 | 38 |
| direction fixed, step 0.5 mm, `spacing_weight` 3 | 450 | 0.075 / 0.047 | 0.941 / 0.984 | 0.135 | 0.0 | 0.0 | 0 | 62 |
| same | 150 | 0.197 / 0.176 | 0.605 / 0.618 | 0.355 | 0.0 | 0.0 | 0 | 52 |

Times are with 6–12 runs in parallel on 32 threads. The rule-based plans have no such pairs at any budget. The two
direction-free rows were measured with an optimiser variant in which both ends moved freely in painter x, y; that
variant is not part of the code base, and it ran on the plans of the planner at `d52d871`. The direction-fixed rows
run on the plans of the current planner (`runs/sketch/deterministic/phase5/grid1/`).

- Free directions score best, but in the native-resolution crops the strokes turn by up to 62° and radiate from the
  dark regions at arbitrary angles: the parallel layers are gone. The optimiser therefore keeps every stroke's
  planned direction.
- With fixed directions and no penalty, strokes of one layer slide onto each other in the dark regions: bundles of
  parallel lines within one mark diameter (43.0 pairs per target at 450 strokes and step 0.5 mm). `spacing_weight`
  0.3 removes them and keeps the lines of a layer apart; 3 does the same at a higher loss. The crops at 0.3 and 3 look
  alike: the dark regions become dense cross-hatching of the eight directions.
- The larger step lowers L at both budgets. With 0.2 mm a coordinate moves at most 31.5 mm over the 300 decayed
  steps; at 150 strokes the default run moves the ends by 33.4 mm (median, p90 57.3 mm).

### Measurements

Code at the commit of this document. The 24 targets `still_life_v1` in a 10 cm box at the canvas centre;
`SketchPlanner` with `SketchSettings.default()` at `max_strokes` 150, 300 and 450 (rule-based), then
`StrokeOptimizer(OptimizerSettings.default(), pencil).optimize` (optimised); both built with
`SketchTargetBuilder(..., settings.force)` and replayed with `PlanInkReplay` on `PencilInk`, scored as in the planner
measurements above (box crop, target bilinear on the raster, `BlurredTone` at 2 / 4 / 8 mm, coverage = share of box
pixels darker than 0.05). Target mean darkness 0.433. Raw output: `runs/sketch/deterministic/phase5/` (scratch tools
in `runs/sketch/phase5/scripts/`, gitignored).

Means over the 24 targets:

| Budget | Strokes | Kind | Mean force (N) | Hatch length (m) | Rows | Air rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 / 4 / 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 146.0 | rule-based | 8.00 | 4.39 | 7,179 | 1,299 | 0.246 | 0.092 | 0.341 / 0.341 / 0.341 | 0.867 / 0.956 / 0.967 | 0.383 / 0.396 / 0.402 |
| 150 | 146.0 | optimised | 16.00 | 10.30 | 14,593 | 1,720 | 0.478 | 0.282 | 0.166 / 0.155 / 0.149 | 0.614 / 0.654 / 0.639 | 0.819 / 0.883 / 0.906 |
| 300 | 294.2 | rule-based | 8.00 | 9.20 | 13,994 | 2,191 | 0.430 | 0.173 | 0.259 / 0.259 / 0.259 | 0.972 / 0.979 / 0.984 | 0.664 / 0.673 / 0.680 |
| 300 | 294.2 | optimised | 15.95 | 14.71 | 22,027 | 2,459 | 0.603 | 0.371 | 0.085 / 0.069 / 0.061 | 0.856 / 0.894 / 0.896 | 0.930 / 0.971 / 0.983 |
| 450 | 441.1 | rule-based | 8.00 | 13.92 | 20,593 | 2,970 | 0.566 | 0.244 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 / 0.836 / 0.841 |
| 450 | 441.1 | optimised | 15.73 | 17.03 | 27,310 | 3,232 | 0.646 | 0.405 | 0.048 / 0.034 / 0.028 | 0.947 / 0.974 / 0.983 | 0.965 / 0.990 / 0.996 |

- MAE falls at every budget and on every target (at 2 mm by 0.008–0.205 at 450 strokes, 0.099–0.222 at 300,
  0.139–0.200 at 150), mostly by darkening: the drawn mean rises to 0.405 of the target's 0.433 at 450 strokes.
- Correlation falls as the budget falls. At 450 strokes r at 2 mm changes by −0.098 to +0.006 (mean −0.029) and r at
  8 mm by −0.066 to +0.029 (mean −0.002); at 300 by −0.214 to −0.005 at 2 mm and −0.311 to +0.011 at 8 mm; at 150 by
  −0.340 to −0.171 at 2 mm and −0.594 to −0.117 at 8 mm (lower on all 24 targets).
- Rows grow with the drawn length: 33 % more at 450 strokes, 57 % at 300 and 103 % at 150. Strokes get longer
  (hatch length p10 / median 5.8 / 23.0 mm rule-based, 14.5 / 31.6 mm optimised at 450; 43.4 / 76.4 mm at 150); 178
  of the 10,324 optimised strokes at 450 end at `min_length`, none at 150.
- Forces go to the top of the range: share of the optimised hatch strokes at 16 N 1.000 / 0.980 / 0.923 at
  150 / 300 / 450 strokes, mean 16.00 / 15.95 / 15.73 N; at 450, 4.3 % lie between 2 and 14 N. Every optimised plan
  presses to 8 mm.
- L end / start, means: 0.271 / 0.125 / 0.083 at 150 / 300 / 450. The end points move by 33.4 / 12.7 / 5.0 mm
  (median; p90 57.3 / 33.9 / 18.5 mm). The loss falls with rebounds of at most 0.6 % except for `still_life_002` at
  450 (start 0.0098, 0.0062 at step 6, 0.0076 at step 18, end 0.0029).
- Near-coincident pairs as in Design trials, per target: with the default penalty none at any budget. Without it
  (`spacing_weight` 0, otherwise the defaults): 0.7 / 12.0 / 48.3 pairs within 0.6 mm over half the shorter stroke
  (0.5 / 10.0 / 43.6 over 90 %), involving 1.2 / 21.6 / 82.1 strokes, and 22.5 / 70.5 / 153.2 pairs within 1.2 mm
  (39.0 / 111.0 / 221.6 strokes) at 150 / 300 / 450. The penalty costs score: without it MAE 0.039 / 0.027 / 0.021
  and r 0.963 / 0.981 / 0.986 at 450 strokes, drawn mean 0.412.

Per target at 450 strokes (rule-based → optimised):

| Target | Target mean | Drawn mean | MAE 2 / 8 | r 2 / 8 | Coverage | Rows | Optimise (s) |
|---|---|---|---|---|---|---|---|
| 000 | 0.454 | 0.292 → 0.439 | 0.162 / 0.162 → 0.029 / 0.016 | 0.982 / 0.987 → 0.938 / 0.989 | 0.673 → 0.696 | 23,198 → 28,302 | 54 |
| 001 | 0.445 | 0.263 → 0.423 | 0.181 / 0.181 → 0.039 / 0.021 | 0.973 / 0.972 → 0.929 / 0.977 | 0.617 → 0.675 | 21,428 → 27,686 | 51 |
| 002 | 0.332 | 0.301 → 0.326 | 0.032 / 0.031 → 0.024 / 0.008 | 0.979 / 0.995 → 0.962 / 0.995 | 0.698 → 0.563 | 23,829 → 22,968 | 81 |
| 003 | 0.417 | 0.261 → 0.406 | 0.155 / 0.155 → 0.024 / 0.011 | 0.980 / 0.979 → 0.964 / 0.996 | 0.603 → 0.653 | 21,432 → 26,791 | 71 |
| 004 | 0.495 | 0.270 → 0.449 | 0.225 / 0.225 → 0.070 / 0.047 | 0.983 / 0.992 → 0.945 / 0.986 | 0.612 → 0.699 | 22,639 → 30,126 | 106 |
| 005 | 0.508 | 0.212 → 0.435 | 0.295 / 0.295 → 0.112 / 0.073 | 0.982 / 0.992 → 0.912 / 0.965 | 0.491 → 0.677 | 18,983 → 29,763 | 128 |
| 006 | 0.478 | 0.248 → 0.451 | 0.230 / 0.231 → 0.046 / 0.026 | 0.962 / 0.984 → 0.943 / 0.990 | 0.575 → 0.705 | 20,766 → 29,619 | 79 |
| 007 | 0.384 | 0.248 → 0.375 | 0.136 / 0.136 → 0.021 / 0.009 | 0.979 / 0.990 → 0.980 / 0.999 | 0.563 → 0.603 | 20,891 → 25,682 | 87 |
| 008 | 0.509 | 0.244 → 0.454 | 0.265 / 0.265 → 0.084 / 0.055 | 0.979 / 0.987 → 0.924 / 0.979 | 0.561 → 0.708 | 20,813 → 30,274 | 114 |
| 009 | 0.520 | 0.248 → 0.448 | 0.272 / 0.272 → 0.105 / 0.071 | 0.992 / 0.998 → 0.914 / 0.970 | 0.568 → 0.697 | 21,190 → 30,066 | 115 |
| 010 | 0.484 | 0.254 → 0.452 | 0.229 / 0.229 → 0.054 / 0.031 | 0.958 / 0.965 → 0.917 / 0.971 | 0.597 → 0.709 | 21,157 → 29,559 | 55 |
| 011 | 0.393 | 0.243 → 0.372 | 0.150 / 0.150 → 0.041 / 0.022 | 0.982 / 0.985 → 0.975 / 0.997 | 0.554 → 0.590 | 20,713 → 26,032 | 48 |
| 012 | 0.398 | 0.192 → 0.352 | 0.207 / 0.206 → 0.072 / 0.047 | 0.992 / 0.996 → 0.971 / 0.993 | 0.427 → 0.557 | 18,072 → 25,636 | 79 |
| 013 | 0.470 | 0.244 → 0.435 | 0.226 / 0.226 → 0.054 / 0.034 | 0.981 / 0.986 → 0.903 / 0.945 | 0.581 → 0.688 | 20,069 → 28,373 | 93 |
| 014 | 0.311 | 0.208 → 0.308 | 0.103 / 0.103 → 0.014 / 0.004 | 0.980 / 0.994 → 0.986 / 0.999 | 0.488 → 0.521 | 18,286 → 22,268 | 87 |
| 015 | 0.509 | 0.215 → 0.447 | 0.294 / 0.293 → 0.089 / 0.061 | 0.971 / 0.986 → 0.873 / 0.920 | 0.514 → 0.702 | 18,654 → 29,471 | 94 |
| 016 | 0.456 | 0.260 → 0.436 | 0.195 / 0.195 → 0.037 / 0.019 | 0.966 / 0.971 → 0.950 / 0.993 | 0.602 → 0.688 | 21,275 → 28,440 | 78 |
| 017 | 0.376 | 0.218 → 0.359 | 0.158 / 0.158 → 0.037 / 0.017 | 0.991 / 0.997 → 0.967 / 0.993 | 0.520 → 0.581 | 18,764 → 24,854 | 45 |
| 018 | 0.434 | 0.249 → 0.419 | 0.185 / 0.184 → 0.029 / 0.014 | 0.976 / 0.995 → 0.979 / 0.998 | 0.558 → 0.657 | 21,432 → 28,652 | 69 |
| 019 | 0.355 | 0.191 → 0.339 | 0.163 / 0.163 → 0.036 / 0.016 | 0.980 / 0.989 → 0.981 / 0.998 | 0.441 → 0.546 | 17,638 → 24,419 | 63 |
| 020 | 0.419 | 0.223 → 0.400 | 0.196 / 0.196 → 0.038 / 0.019 | 0.959 / 0.967 → 0.957 / 0.995 | 0.523 → 0.638 | 19,112 → 26,853 | 75 |
| 021 | 0.495 | 0.277 → 0.469 | 0.217 / 0.217 → 0.041 / 0.025 | 0.946 / 0.972 → 0.943 / 0.986 | 0.623 → 0.725 | 22,698 → 30,495 | 73 |
| 022 | 0.407 | 0.223 → 0.386 | 0.183 / 0.183 → 0.039 / 0.021 | 0.975 / 0.982 → 0.945 / 0.964 | 0.535 → 0.625 | 18,986 → 25,873 | 47 |
| 023 | 0.340 | 0.279 → 0.338 | 0.061 / 0.061 → 0.014 / 0.003 | 0.971 / 0.982 → 0.977 / 0.999 | 0.655 → 0.589 | 22,203 → 23,228 | 48 |

Timing: one process (`OMP_NUM_THREADS=1`, otherwise idle machine) optimises `still_life_003` at 450 strokes in
38.2 s; under the profiler (38.6 s, 128 ms per step) 54 ms of a step are the six blurs and 49 ms the spacing penalty
(23.7 s without it), the rest the soft lines and their gradient; planning takes 0.5 s, building and replaying the
optimised plan 2.5 s. With 12 runs in parallel the optimisation takes 32–59 s per target at 150 strokes, 42–93 s at
300 and 45–128 s at 450 (450 s wall time for the 72 runs, including the replays).

Sheets (`runs/sketch/deterministic/phase5/final/sheets/`: `raw_b<budget>.png`, 320 × 320 raster pixels at native resolution
centred on the box, and `blur_b<budget>.png`, the whole box blurred at 2 mm; target | rule-based | optimised for
`still_life_003`, `005`, `012`, `014`); loss curves `plots/loss_b<budget>.png`; force histogram
`plots/force_hist.png`:

- 450 strokes, blurred: the optimised drawings carry the target's masses at the target's darkness: the dark
  backdrop bands, cast shadows and shade sides dark, the lit faces of the spheres and boxes white. In `still_life_005`
  the box, its shadow and the neighbouring shadows merge into one dark mass, and faint streaks of long lines cross the
  lit table of `012` and `014` towards the shadows.
- 450 strokes, raw: the lines of each layer stay parallel and apart; the dark regions are dense cross-hatching of the
  eight directions with star-like knots where they cross; light regions keep open hatching of one or two layers.
- 300 strokes: the masses are readable; long lines run across the table and the highlights towards the shadows, and
  the darkest shadows hold dense radial knots.
- 150 strokes: the strokes become long lines (median 76 mm) crossing the whole box; in the blurred images the
  backdrop bands of `012` and `014` are gone and the drawing is a web of streaks converging on the shadows, while the
  rule-based drawing keeps the layout at a much lighter tone.

Calling sequence (one target, optimised strokes, ideal-tracking replay; for the arm the same `plan` goes to
`EpisodeRunner.run` as in `runs/sketch/video/copy_episode.py`):

```python
pencil = PencilConfig.load(root / PENCIL)
cell = Workcell(root, BrushConfig.load(root / BRUSH), pencil)
placement = GlyphPlacement.centred(np.asarray(cell.canvas.canvas_map.ur3_centre_xy), 0.1)
settings = SketchSettings.default()
strokes = SketchPlanner(settings, pencil).plan(target, placement)
optimized = StrokeOptimizer(OptimizerSettings.default(), pencil).optimize(strokes, target, placement)
plan = SketchTargetBuilder(cell.canvas, pencil, settings.motion, settings.force).build(optimized.strokes)
scene = DrawingRig.tool_scene(cell, 1, "pencil")
tone = PlanInkReplay(cell.canvas, cell.frame).replay(plan, DrawingRig.tool_ink(cell, scene, "pencil")).paper_tone
```

For `still_life_003` this gives 448 strokes, 26,791 rows, planned depth up to 8 mm, L 0.0802 → 0.0025, replay MAE
0.024 / 0.015 / 0.011 and r 0.964 / 0.989 / 0.996 at 2 / 4 / 8 mm.

### Rule-based plans

`SketchStroke.forces` defaults to None and the builder presses such strokes to the depth of its own force as before:
the strokes and the `SketchPlan` arrays (`targets_burger`, `depth`, `stroke_index`, `yaw`) of the 24 targets at
budgets 150, 300 and 450 (998,796 rows) are bitwise equal before (`d52d871`) and after the change. With per-stroke
forces each stroke's largest planned depth equals `depth_for` of its force (largest difference 3.5e−18 m).

## Loop planner

`LoopPlanner(settings, pencil, cell).plan(target, placement)` (`loop_planner.py`, `LoopSettings`) sketches a target's
subject (`TargetImage.subject`, `docs/sketch_targets.md` → Subjects) in k steps that each look at the drawing so far
and hatch where it is still lighter than a goal, coarse to fine, then hatches a backdrop around the subject. It is the
default planner of `scripts/write_sketches.py` (`--planner loop`); the level planner of the sections above is
`--planner level`. A target without a subject raises `ValueError`.

Files: `ur3_draw/sketch_planning/tone_goal.py` (`ToneGoalSettings`, `ToneGoal`), `pencil_layer.py` (`PencilLayer`),
`loop_schedule.py` (`LoopStep`, `LoopSchedule`), `guided_filter.py` (`GuidedFilter`), `region_mask.py`
(`RegionMask`), `force_regions.py` (`ForceRegions`, `StepRegions`), `region_lines.py` (`RegionLines`, `RegionLine`),
`backdrop_hatching.py` (`BackdropSettings`, `BackdropHatching`), `layer_count.py` (`LayerCount`, `LayerScores`),
`loop_planner.py` (`LoopSettings`, `LoopPlanner`), `stroke_planner.py` (`StrokePlanner`); metrics
`draw_metrics/tone_overlap.py` and `dark_detail.py` (`docs/blurred_tone.md` → Normalised overlap and dark detail).

### Flow

1. Ceiling: top = the darkness of `dark_layers` (4) layers at the largest force (6 N) laid at the spacings of the
   first four steps (`PencilLayer.stacked`, 0.4264) / the goal's base gain 0.85 = 0.5016, so that the goal's flat
   darkest areas take four layers.
2. Goal (`ToneGoal.goal`, 0 outside the subject): the whole image mapped to [0, 1] by its 0.5th and 99.5th
   percentiles (W); the subject's own curve S, its darkness mapped through its 15th / 50th / 95th percentiles to
   0 / 0.3 / 1; M = clip(G * W + 1.8 (S − G * S), 0, 1), G a 4 mm Gaussian: the whole image's grey levels at the
   scale of 4 mm (a dark coat stays dark) plus the subject's own contrast below it (folds, features). Then the
   detail step: M compressed pointwise by 0.85, plus its detail (M − guided-filter base, radius 3 mm, eps 0.05)
   amplified by up to 2 more where the base is dark, the extra gain fading as exp(−(detail / 0.06)²) so that strong
   edges are not amplified (→ Goal halos); times top; blurred 0.25 mm.
3. Contours: XDoG line map (`epsilon` −0.005; the level planner's −0.01 drops the nose, the lips and strands of hair)
   of the whole remapped target, traced and simplified as `ContourLines`; the pieces within 1 mm of the subject and
   at least `min_contour_length` long are kept and drawn first at 8 N; direction zones (`HatchDirections`) from
   them.
4. k steps (`LoopSchedule.geometric`): scale from 3 to 0.6 mm (geometric), line spacing from 1.2 to 0.84 mm
   (linear; the mark is 0.625 mm wide), one direction per step (zone angle + 0, 25, −25, 12.5, −12.5, 20, −20, 6
   degrees, cycled), offsets in golden-ratio steps. Each step, the same procedure:
   a. the drawing so far from the planner's own `PencilInk`, fed only the rows of the new strokes (the pencil
      deposits only while pressed, so this equals replaying all strokes: 0 differing raster pixels on the targets
      below);
   b. `ForceRegions`: goal and drawing smoothed at the step's scale by a guided filter whose guide is the goal
      (`GuidedFilter`, eps 0.0025): each side of a goal edge is averaged only with itself. A Gaussian of the drawing
      alone made the contour lines and shadows count as tone on the light side, which stayed light (white halos of
      2–3 mm around the still-life objects); a Gaussian of both made the light side near an edge count as lacking
      tone, which was then drawn dark (the Vermeer target's light tones, goal < 0.1, drawn at 0.25). The step's region
      is where the lightest layer (2.5 N at the step's spacing) brings the drawing closer than 0.03 to the smoothed
      goal (saturation taken into account, `PencilLayer.darkness`), opened at scale / 2 and closed at scale / 4;
      components below 4 mm² are kept only where the goal is darker than its surroundings (detail, not specks).
      Inside it each pixel takes the force (2.5, 4 or 6 N) whose layer darkness is nearest to the need: one force
      per area, so dark areas are built from several crossing layers. A force per line, from the line's own mean
      deficit, made neighbouring lines differ (dark-interior r 0.29 → 0.20 on the Vermeer target in the experiments
      of `runs/sketch/steps`).
   c. `RegionLines`: the step's lines on each zone's lattice inside the region; a band border cuts the lattice line
      into pieces without shortening, and the pieces of one straight line are joined again into one stroke whose
      segments keep their bands' forces (the force changes along the stroke, → Joined lines); lines shorter than
      `min_line` (2 mm) are dropped; narrow components get lines along their long axis. No stroke turns.
   d. budget: `max_strokes` (4,000) counts all strokes; when a step's lines exceed what is left, its lines with the
      largest deficit are kept and the loop ends. There is no per-step cap: with caps of 2 × (remaining budget /
      steps left), spacings below 1.2 mm were widened up to 9× (experiments), and with half the steps gated to target
      detail flat dark areas stayed unfilled.
5. Backdrop (`BackdropHatching`, after the steps, not compared with the goal): the outline of the subject's parts at
   least 3 mm wide (opened with a 3 mm disk; components of at least 1 % of the image) simplified into straight
   edges (0.8 mm tolerance, edges ≥ 2.5 mm); outside each edge, lines parallel to it at offsets 0.6 mm, then gaps
   growing ×1.3 up to 10 mm; each line 0.92 × the previous one's length, the first 1.3 × the edge's length, all
   shortened by up to 15 % and shifted along the edge by up to 10 % of its length (seeded); a line is kept where it
   is outside the subject, at about its own offset from it (so lines of neighbouring edges do not run into each
   other at concave corners) and where the background's tone (`ToneGoal.whole`, at most one 6 N layer, fading
   linearly to 0 at 10 mm) is at least half a 2.5 N layer; its force follows that tone every 1 mm. Thin parts (a
   tripod's legs) get no lines of their own, and lines stop at them.
6. Order: contours, then step by step, then the backdrop, each in `StrokeOrder` from the last stroke.

The plan is deterministic (two plans of each test target are equal). Planning takes 2–4 s per target.

### Defaults

| Setting | Value |
|---|---|
| `goal` | whole-image percentiles 0.5 / 99.5; subject percentiles 15 / 50 / 95 → 0 / 0.3 / 1; mix Gaussian 4 mm, detail factor 1.8; guided radius 3 mm, eps 0.05, base gain 0.85, detail gain up to 3, detail limit 0.06; noise blur 0.25 mm |
| `dark_layers` | 4 (ceiling 0.5016 at the defaults) |
| `line_map`, `contour_reach` | XDoG `epsilon` −0.005, other values of `LineMapSettings()`; 1 mm |
| `steps`, `scale_max`, `scale_min` | 16, 3 mm, 0.6 mm |
| `spacing_max`, `spacing_min` | 1.2 mm, 0.84 mm |
| `forces`, `contour_force` | 2.5, 4, 6 N; 8 N |
| `margin`, `detail_area`, `detail_delta`, `compare_eps`, `coverage_area` | 0.03, 4 mm², 0.03, 0.0025, 0.5 mm² |
| `min_line` | 2 mm |
| `backdrop` | band 10 mm, parts ≥ 1 % of the image and ≥ 3 mm wide, outline smooth 1.5 px, tolerance 0.8 mm, edges ≥ 2.5 mm, first offset 0.6 mm, gap growth 1.3, shrink 0.92, overhang 0.15, length jitter 0.15, shift jitter 0.1, seed 7 |
| `max_strokes` | 4,000 |
| zones, gaps, motion | those of `SketchSettings.default()` |

### Subject sketch

Replays at the defaults on the four test targets (`runs/sketch/consolidate/subject_sheet.py`, sheet and PNGs in
`runs/sketch/consolidate/p4/`; layers: `LayerCount` over the subject's darkest 10 % of the goal, mean / max):

| Target | Strokes | Contours / steps / backdrop | Rows | Layers, darkest 10 % |
|---|---|---|---|---|
| still_life_012 | 328 | 17 / 195 / 116 | 8,666 | 4.01 / 5 |
| still_life_002 | 329 | 7 / 187 / 135 | 8,588 | 4.09 / 5 |
| Vermeer (whole) | 670 | 68 / 497 / 105 | 18,640 | 4.15 / 7 |
| camera | 793 | 78 / 565 / 150 | 22,661 | 4.09 / 6 |

With detail factor 1.5 instead of 1.8 the step strokes are 0–46 fewer (Vermeer 451, camera 535) and the darkest
areas take the same layers. Against the whole-image copies with joined lines (→ Joined lines: 20,910 / 15,712 /
32,145 / 23,355 rows) the subject sketches take 41 / 55 / 58 / 97 % of the rows: the camera's subject (the man and the
tripod) is a third of the image and mostly the dark coat, which now takes four layers. Giving every part of the
outline a backdrop, including the 1–2 mm tripod legs, put parallel lines on both sides of each leg; parts thinner
than 3 mm get none (`backdrop_zoom.png`).

Arm (`MUJOCO_GL=egl scripts/write_sketches.py --run sketch_subject --target-set <set> --targets <target> --name
<name>`, one process at a time; `data/generated/ur3/sketch_subject/`, 2.3 GB; logs `runs/sketch/consolidate/p6/`):

| Target | Strokes (backdrop) | Rows | Episode / wall | Peak RSS | File | Tip error mean / p95 | Layers, darkest 10 % |
|---|---|---|---|---|---|---|---|
| still_life_002 | 329 (135) | 8,588 | 26.7 / 35 s | 4.6 GiB | 335 MB | 1.12 / 1.91 mm | 4.09 / 5 |
| still_life_012 | 328 (116) | 8,666 | 28.0 / 37 s | 4.6 GiB | 338 MB | 1.08 / 1.94 mm | 4.01 / 5 |
| Vermeer (whole) | 670 (105) | 18,640 | 61.8 / 76 s | 8.4 GiB | 745 MB | 1.19 / 2.09 mm | 4.15 / 7 |
| camera | 793 (150) | 22,661 | 79.0 / 97 s | 9.9 GiB | 918 MB | 1.26 / 2.16 mm | 4.09 / 6 |

None has IK non-convergence, contacts, speed violations or limit-band entries. Executed − planned depth p5 / median
/ p95 over all pressed rows −0.50 to −0.56 / −0.01 to −0.03 / +0.05 to +0.12 mm, over the in-stroke rows (`write_sketches.py`
`in_stroke_depth`) −0.65 to −0.77 / −0.15 to −0.20 / +0.03 to +0.10 mm (ISSUE-046). Arm against ideal replay
(blurred 2 mm, box raster): r 0.9985–0.9991, MAE 0.0028 (still lifes) and 0.0061–0.0063 (Vermeer, camera), the arm
lighter by 0.003–0.006 in mean darkness. The soft IoU and r against the whole target in the summaries (0.18–0.28
soft IoU for the still lifes) measure the white background, not the subject.

Videos (`scripts/sketch_episode_video.py <canonical> ep_0 ... --plain`, `--every` 6 for the still lifes (12×) and 10
for the Vermeer painting (`--original`) and camera (20×); `runs/sketch/consolidate/p6/video/`): 1,593 / 1,606 / 2,025
/ 2,427 frames, 1.3 / 1.3 / 2.6 / 2.8 MB; every rebuild equals the stored `paper_tone` (0 differing pixels). The six
`image_copy_v2` targets at the defaults (replay, `runs/sketch/consolidate/any_image_sheet.py`): Vermeer 670, chelsea
1,023, coffee 552, camera 793, astronaut 1,171, rocket 71 strokes; darkest-area layers 4.0–4.15, except chelsea 3.72
and rocket 1.78 (a white rocket on a dark sky: its subject has almost no dark tone).

### Goal halos

The first goal compressed the guided-filter base instead of the mapped tone and amplified every detail,
I' = 0.85 B + g (I − B). Where a strong edge leaks into B, the light side gets I − B < 0, multiplied by g up to 3:
the goal was lighter than the flat tone beside every shadow, and the planner left a white rim there (the blank
areas around the still-life objects). The current goal is 0.85 I + (g − 1) exp(−(d / 0.06)²) d, d = I − B: the
flat tone is compressed pointwise and only small detail (folds, strands; |d| a few hundredths) is amplified.

On the light side of strong edges (I < 0.6, 0.25–3 mm from I > 0.8), the goal minus 0.62 × 0.85 I (`runs/sketch/loop/
goal_halo_measure.py`, 10 cm box):

| Target | Old p1 / min | Current p1 / min |
|---|---|---|
| still_life_012 | −0.069 / −0.090 | −0.015 / −0.020 |
| still_life_002 | −0.075 / −0.113 | −0.014 / −0.016 |
| Vermeer (whole) | −0.133 / −0.181 | −0.018 / −0.020 |

Replays at the loop defaults with the current goal (`runs/sketch/loop/check_loop_planner.py`; deterministic,
incremental feeding equal to a whole replay) against the old goal's replays of the Arm section:

| Target | Strokes, old → current | Rows, old → current | Soft IoU 1 / 2 mm, old → current | Dark r, old → current |
|---|---|---|---|---|
| still_life_012 | 1,370 → 1,338 | 32,461 → 31,494 | 0.908 / 0.898 → 0.926 / 0.889 | 0.437 → 0.479 |
| still_life_002 | 877 → 793 | 21,694 → 20,292 | 0.917 / 0.909 → 0.931 / 0.907 | 0.765 → 0.651 |
| Vermeer (whole) | 2,272 → 1,814 | 47,554 → 41,534 | 0.925 / 0.918 → 0.924 / 0.908 | 0.612 → 0.511 |

The replay measurements below and the arm copies were made with the old goal.

### Joined lines

A band border used to end a hatch stroke: one lattice line crossing light and dark areas was drawn as several
strokes, each with its own plunge and rise. `RegionLines` now joins the pieces of one straight line into one stroke
whose segments keep their forces (`SketchStroke.forces`), and the row builder changes the depth within the first
1 mm of a segment at another force; pieces that overlap (a band's run bridging a short stretch of another band) are
trimmed so that no stretch is drawn twice, and lines shorter than 2 mm are dropped. The level planner's and the
optimiser's rows of still_life_012 are identical before and after the change (44,294 and 49,640 rows,
`runs/sketch/consolidate/plan_snapshot.py`).

Replays of the whole targets at the loop settings of the time (forces up to 13 N, spacing 1.0 → 0.7 mm, ceiling
0.62), before → after (`check_loop_planner.py`; deterministic, incremental feeding equal to a whole replay):

| Target | Strokes | Rows | Soft IoU 1 / 2 mm |
|---|---|---|---|
| still_life_012 | 1,338 → 431 | 31,494 → 20,910 | 0.926 / 0.889 → 0.922 / 0.882 |
| still_life_002 | 793 → 319 | 20,292 → 15,712 | 0.931 / 0.907 → 0.928 / 0.902 |
| Vermeer (whole) | 1,814 → 908 | 41,534 → 32,145 | 0.924 / 0.908 → 0.916 / 0.903 |
| camera | 1,707 → 572 | 36,826 → 23,355 | 0.883 / 0.873 → 0.884 / 0.873 |

The white specks where a line used to stop at a band border are gone (`runs/sketch/consolidate/p3/`).

Arm, still_life_012 at those settings (`write_sketches.py --run sketch_consolidate --name still_012_p3`): 431 strokes, 20,910 rows,
episode 71.6 s (87 s wall), peak RSS 9.3 GiB; tip error mean 1.35 mm, p95 1.56 mm; no IK non-convergence, contacts,
speed or limit events; soft IoU replay 0.922 / 0.882, arm 0.911 / 0.877. Executed − planned depth by row
(`runs/sketch/consolidate/depth_at_changes.py`; in-stroke rows: rows at a force change within a stroke and the two
rows after it):

| Rows | Count | p5 / median / p95 |
|---|---|---|
| steady (same planned depth as both neighbours) | 11,521 | −0.27 / −0.01 / +0.01 mm |
| plunge and rise | 862 | −0.35 / −0.19 / +0.45 mm |
| in-stroke force change | 7,054 | −0.63 / −0.18 / +0.39 mm |

At 2,000 N/m the in-stroke median is −0.36 N and the p5 −1.3 N against the planned force (ISSUE-046).

### Replay measurements

`write_sketches.py --planner loop --replay-only` on `still_life_v1` (24 targets) and `image_copy_v2` (6 targets,
whole images), k = 16 and 24 (`runs/sketch/loop/grid/`). Soft IoU at 1 / 2 mm, missing / excess shares at 1 mm,
r at 2 mm, dark-interior r (`DarkDetail`), means over the set:

| Set, k | Strokes mean / max | Rows mean / max | Soft IoU 1 / 2 mm | r 2 mm | Missing / excess | Dark r |
|---|---|---|---|---|---|---|
| `still_life_v1`, 16 | 1,219 / 1,955 | 29,008 / 42,001 | 0.891 / 0.893 | 0.984 | 0.5 / 1.2 % | 0.736 |
| `still_life_v1`, 24 | 1,236 / 2,004 | 29,257 / 42,552 | 0.891 / 0.893 | 0.983 | 0.5 / 1.2 % | 0.729 |
| `image_copy_v2`, 16 | 2,482 / 4,000 | 46,627 / 70,866 | 0.876 / 0.853 | 0.982 | 2.5 / 2.9 % | 0.685 |
| `image_copy_v2`, 24 | 2,512 / 4,000 | 47,230 / 71,263 | 0.875 / 0.853 | 0.982 | 2.5 / 2.9 % | 0.668 |

k = 24 changes nothing measurable against 16 and plans about 1 s longer. Per image of `image_copy_v2` at k = 16
(strokes, soft IoU 1 / 2 mm, r): Vermeer 2,272, 0.925 / 0.918, 0.983; chelsea 2,600, 0.852 / 0.799, 0.983; coffee
2,227, 0.862 / 0.846, 0.982; camera 2,336, 0.876 / 0.879, 0.988; astronaut 4,000 (budget reached), 0.861 / 0.831,
0.988; rocket 1,462, 0.877 / 0.842, 0.968. On `still_life_012` the level planner gives soft IoU 0.877 / 0.848 at 1,491
strokes and the loop planner 0.908 / 0.898 at 1,370. The lightest tones come out about 0.1 darker than the goal on
the Vermeer target (goal < 0.1 drawn at 0.15–0.19, blurred 1 mm): one 2.5 N layer at 0.7–1.0 mm adds 0.07–0.1.

### Arm

`MUJOCO_GL=egl scripts/write_sketches.py --run sketch_loop` (loop planner defaults, one process at a time):
`--target-set still_life_v1 --targets still_life_002 --name still_002`, `--targets still_life_012 --name still_012`,
`--target-set image_copy_v2 --targets girl_with_a_pearl_earring --name vermeer` (`runs/sketch/loop/arm_*`,
`data/generated/ur3/sketch_loop/`, 4.3 GB). Soft IoU at 1 / 2 mm and r at 2 mm of the replay and of the arm:

| Target | Strokes | Rows | Replay IoU, r | Arm IoU, r | Dark r replay / arm | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|
| still_life_002 | 877 | 21,694 | 0.917 / 0.909, 0.996 | 0.902 / 0.885, 0.990 | 0.765 / 0.753 | 149 s | 9.6 GiB | 0.94 GB |
| still_life_012 | 1,370 | 32,461 | 0.908 / 0.898, 0.996 | 0.894 / 0.887, 0.996 | 0.437 / 0.436 | 218 s | 13.6 GiB | 1.45 GB |
| Vermeer (whole, 512 × 432) | 2,272 | 47,554 | 0.925 / 0.918, 0.983 | 0.932 / 0.919, 0.989 | 0.612 / 0.555 | 298 s | 19.3 GiB | 2.12 GB |

All three: no IK non-convergence, contacts, speed violations or limit-band entries; tip error mean 1.34–1.36 mm,
p95 1.98–2.07 mm; GPU 486 MiB. The drawn mean darkness is 0.155 / 0.209 / 0.393 against the targets' 0.332 / 0.398 /
0.732: the goal is the relative tone (ceiling 0.62), so MAE against the target darkness (0.176 / 0.189 / 0.337 at
2 mm) is not a measure of this planner.

### Videos

`scripts/sketch_episode_video.py <canonical> ep_0 ... --overlap` (live score: soft IoU at 1 mm and r at 2 mm instead
of MAE; panels fit the drawing box's rectangle) with `--every` 15 / 20 / 30 (30 / 40 / 60×) for still_002 / still_012
/ vermeer (`--original data/sketch_sources/vermeer/girl_with_a_pearl_earring.jpg`, the whole image), in
`runs/sketch/loop/video/`: 1,608 / 1,784 / 1,747 frames, 1.8 / 2.1 / 2.5 MB. Every rebuild equals the stored
`paper_tone` (0 differing pixels) and the stored scores (difference 0.0); the last frames show soft IoU 0.902 / 0.894 /
0.932 and r 0.990 / 0.995 / 0.989.

## Episodes

`SketchEpisodeFactory(cell, planner, builder, replay_ink, rig, optimizer=None).make(job, target)`
(`sketch_episode.py`) makes the episode of one target:

1. placement (`placement(size, shape)`): the drawing box of side `job.size`; the target's longer side spans it and
   its rectangle is centred on `CanvasMap.ur3_centre_xy` (a square target: the box centred, as before);
2. `planner.plan` through `StrokePlanner` (`stroke_planner.py`: `pencil`, `plan`, `settings_record`), the level
   planner `SketchPlanner` or the loop planner `LoopPlanner` (section Loop planner); with `job.optimize`, `StrokeOptimizer.optimize` from the planned strokes, whose result is
   drawn (a job with `optimize` set needs a factory with an optimiser, `ValueError` otherwise);
3. `SketchTargetBuilder.build` of the drawn strokes;
4. ideal-tracking replay: `PlanInkReplay` on `replay_ink`, a `PencilInk` (the rig's own ink may be passed: the episode
   run resets it);
5. with a rig: `EpisodeRunner.run` of the rows (language "copy the picture with a pencil", source
   `sketch:<target name>`, yaw offsets zero);
6. scores: the replay tone and the episode's `arrays/paper_tone` cropped to the drawing box (`SketchBox`) and compared
   with the target resampled to the box (`BlurredTone` at `SIGMAS` 2 / 4 / 8 mm); with a rig, the press-depth summary
   (`BrushEpisodeMeasures.depth_summary`: |executed − planned| over the rows with a planned depth, split at a planned
   depth rate of 0.5 mm per row);
7. with a rig, the arrays `press_depth_planned`, `stroke_index`, `target_image` and the attributes `target`,
   `placement`, `sketch_settings` (`settings_record()`: `planner` "level" or "loop" and the planner's settings),
   `optimizer_settings`, `blurred_scores`, `replay_scores` are added to the episode
   (`docs/ur3_generator.md` → Pencil sketch episodes).

`SketchBox(cell, pencil, placement, shape)`: the window of the paper raster (the `GraphiteCanvas` grid over the
paper, the grid of `arrays/paper_tone`) between the rounded raster coordinates of the corners of the target's
rectangle inside the box (`extent`: painter x spans H / max(H, W) of the box side, painter y W / max(H, W)), raster
rows 788–1588 and columns 440–1240 for a square target in the 10 cm box at the canvas centre (800 × 676 for the
512 × 432 Vermeer target of `image_copy_v2`, 532 × 800 for a 341 × 512 target); `resample(darkness)` is the target bilinear at the window's pixel
centres (nearest beyond the outer target pixel centres), clipped to [0, 1]. These are the crop and the resampling of the
planner and optimiser measurements above: the replay scores (MAE, r, SSIM at 2 / 4 / 8 mm) and rows of the 24 targets at
the defaults equal the records of the planner measurements (`runs/sketch/deterministic/phase4/default/records.jsonl`)
exactly, 240 of 240 values, and those of the rule-based and optimised strokes at 300 and 450 strokes the records of
Stroke optimiser → Measurements (`runs/sketch/deterministic/phase5/final/records.jsonl`), 960 of 960.

### `scripts/write_sketches.py`

`--planner loop` (the default) runs `LoopPlanner` with `LoopSettings.default()` and `--steps`, `--spacing-max`,
`--spacing-min`, `--edge-epsilon`, `--max-strokes` (its default 4,000 when not given) and the row spacing
`--spacing`; `--optimize on` needs `--planner level`. The options below are those of `--planner level`. Both log the
soft IoU at 1 and 2 mm, the missing and excess shares and the dark-interior r and gain with the replay and arm tones.

One run is one planner setting and one pencil; its jobs are the targets of `--target-set` (`--targets` selects names)
times the optimisation choices `--optimize off`, `on` or `off,on`. The planner setting is `SketchSettings.default()`
with the first `--levels` thresholds and the layers of those levels, every layer spacing `--layer-spacing`, the budget
`--max-strokes`, `--max-mark-diameter`, the hatch gap spread `--gap-spread`, the layers' turns `--turns`, the
direction zones `--direction-sigma`, `--direction-min-weight`, `--direction-bin`, `--background-deg`,
`--min-zone-area` and the row spacing `--spacing`; the pencil is `configs/pencil.json` with
`--tip-radius`. The optimiser is `OptimizerSettings.default()` with `min_gap` set to the planner's minimum gap and
`builder_force` to the planner's force. Without `--replay-only` the run checks that the GPU has 12,288 + 512 MiB
free, builds the pencil `DrawingRig` and writes `data/generated/ur3/<run>/<name>.canonical.h5`; with it, no arm and no
canonical file. Observation files under `--obs-dir`:

- `episodes.jsonl`, one line per job: strokes (count, contours, hatch, spacing scale, dropped contours, drawn
  lengths, hatch length p10 / p50 / p90, mean hatch force, largest planned depth), rows and air rows, the target's
  mean and light areas, replay and arm tone summaries (blurred scores, drawn mean, coverage = share of box pixels
  darker than 0.05, light-ink share), line character (below), the optimiser's loss before and after and its time,
  with the arm `DepthSummary`, signed executed − planned depth percentiles and `EpisodeMetrics`, and the wall times
  of plan, optimise, replay, run, measure and write;
- `summary.json`: settings, pencil, optimiser settings, wall time, the process's GPU memory and peak RSS, the canonical
  file's validation, size and stored bytes per episode;
- `png/`: the target on the box's raster pixels and the replay and arm tone of each job (8-bit grey, paper white).

Line character measures:

- light-ink share: the share of the drawn darkness (summed over the box pixels) on the pixels where the target blurred
  at 2 mm is below 0.15 (the highlights: 0.1–5.8 % of the box pixels of a still life; the target's own darkness
  there is 0–0.49 % of its total, mean 0.17 % over the 24 targets);
- outside share: the share of the hatch length (0.25 mm cells, at their centres) where the target blurred as the
  planner blurs it (`Hatching.tone`, 1 mm, bilinear) is below the threshold of the stroke's layer level, i.e. drawn
  outside the tone region its layer was planned for;
- near-coincident pairs: hatch stroke pairs within 15° of each other with at least half of the shorter one within one
  mark diameter (0.6 mm), or within the minimum gap (1.2 mm), of the other (the pairs of Stroke optimiser → Design
  trials).

### `scripts/sketch_episode_video.py`

`sketch_episode_video.py <canonical.h5> <episode> <title> <subtitle> <out.mp4> [--every 10] [--sigma 0.002]
[--original <image file>] [--plain]`: cam_high
(640 × 360) and the wrist camera (480 × 360) on the left; on the right a 2 × 2 grid of 340 px panels of the drawing
box: the drawing rebuilt row by row with the episode's own `PencilInk` (the file's pencil) from `obs/pen_tip_world`
(row t ≥ 1 updates with the tip after step t − 1, so frame t shows what the cameras show), the target, and both
blurred at `--sigma`, with the live blurred MAE and correlation; a circle marks the tip (red below the paper top,
blue above). One frame per `--every` rows at 40 fps (20× at `--every 10`), the last frame held 4 s and saved as
`<out>.last.png`. At the end it prints the pixels where the rebuilt `paper_tone` differs from `arrays/paper_tone` and
the largest difference between the rebuilt box scores and the stored `blurred_scores`.

Per frame the drawing is blurred once (panel and live score); the target is blurred once per video; the live score
is the MAE and Pearson r of the two blurred images (the formulas of `BlurredTone.compare`, without SSIM). Measured on
`still_life_002` of `data/generated/ur3/sketch_hatchdir4/` (32,264 rows, `--every 20`, 1,775 frames): 284 s before
this (three blurs and an SSIM per frame) and 128 s after, with byte-identical video files (same MD5); the remaining
time is mostly that blur, the panel resizes and the ink rebuild (`runs/sketch/profile/video_after.prof`).

`--plain` drops the blurred row and the live score and shows the drawing and the target (or original) as two 520 px
panels: 79–86 s for the three `sketch_hatchdir4` copies, three processes at once (`runs/sketch/hatchdir4/video_plain/`).

`--original <image file>` (targets loaded with `ImageFileTarget`): the script loads the file again at the stored
target's side and requires its `darkness_uint8()` to equal `arrays/target_image` (`ValueError` otherwise); the upper
right panel then shows the file's colour pixels in the same centred square crop, labelled 原图, and the lower right
panel the blurred target, labelled 原图转灰度后模糊.

## Episode measurements

### Settings grid

Code at the commit of this section, `.venv`, CPU only. The 24 targets `still_life_v1` in a 10 cm box at the canvas
centre, `write_sketches.py --replay-only` (ideal-tracking replay), one process per configuration, 16 processes at a
time with `OMP_NUM_THREADS=1` (32 threads; six more replay processes ran beside them for the first five minutes); the
48 processes (36 rule-based configurations, 3 optimised configurations in 4 chunks of 6 targets) took 656 s. Raw
output: `runs/sketch/deterministic/grid/<configuration>/` (gitignored), tables
`runs/sketch/deterministic/grid_tables.md`.

Dimensions: tone levels 6 (the first six thresholds and layers of the defaults: 45°, 135°, 0°, 90°, 22.5°, 112.5°,
darkest design level 0.616) or 8 (the defaults); stroke budget 300, 450, 600; mark diameter 2 `tip_radius` = 0.5, 0.6
or 0.8 mm (`tip_radius` 0.25 / 0.30 / 0.40 mm; on the 0.125 mm raster a straight line is 4–5, 4–5 and 6–7 px wide;
every layer spacing and the minimum gap 2 × mark = 1.0, 1.2, 1.6 mm; `max_mark_diameter` 0.625, 0.625, 0.8 mm); row
sample spacing 1 or 2 mm; and the optimiser at 8 levels, 0.6 mm, 1 mm for the three budgets. Everything else is
`SketchSettings.default()` and `OptimizerSettings.default()`. Means over the 24 targets; target mean darkness 0.433.

Rule-based, 1 mm sample spacing:

| Levels | Budget | Mark (mm) | Strokes | Spacing scale | Rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 | Light-ink share | Outside share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 300 | 0.5 | 292.3 | 3.26 | 14,751 | 0.408 | 0.181 | 0.252 / 0.252 / 0.252 | 0.956 / 0.965 / 0.972 | 0.693 | 0.0024 | 0.0000 |
| 6 | 300 | 0.6 | 291.6 | 2.72 | 14,695 | 0.469 | 0.189 | 0.244 / 0.244 / 0.244 | 0.956 / 0.965 / 0.971 | 0.714 | 0.0024 | 0.0000 |
| 6 | 300 | 0.8 | 292.7 | 2.03 | 14,707 | 0.573 | 0.200 | 0.233 / 0.233 / 0.233 | 0.957 / 0.965 / 0.972 | 0.742 | 0.0023 | 0.0001 |
| 6 | 450 | 0.5 | 439.6 | 2.14 | 21,940 | 0.548 | 0.258 | 0.176 / 0.176 / 0.175 | 0.956 / 0.962 / 0.967 | 0.855 | 0.0022 | 0.0001 |
| 6 | 450 | 0.6 | 437.8 | 1.78 | 21,816 | 0.615 | 0.268 | 0.167 / 0.167 / 0.166 | 0.956 / 0.962 / 0.967 | 0.870 | 0.0021 | 0.0001 |
| 6 | 450 | 0.8 | 434.2 | 1.34 | 21,503 | 0.720 | 0.279 | 0.154 / 0.154 / 0.154 | 0.956 / 0.962 / 0.967 | 0.890 | 0.0021 | 0.0001 |
| 6 | 600 | 0.5 | 584.2 | 1.59 | 29,037 | 0.655 | 0.325 | 0.116 / 0.115 / 0.115 | 0.954 / 0.959 / 0.963 | 0.933 | 0.0022 | 0.0000 |
| 6 | 600 | 0.6 | 578.7 | 1.34 | 28,641 | 0.719 | 0.334 | 0.104 / 0.103 / 0.103 | 0.953 / 0.958 / 0.962 | 0.944 | 0.0021 | 0.0001 |
| 6 | 600 | 0.8 | 547.1 | 1.06 | 26,942 | 0.799 | 0.334 | 0.099 / 0.099 / 0.099 | 0.953 / 0.957 / 0.961 | 0.947 | 0.0021 | 0.0000 |
| 8 | 300 | 0.5 | 292.7 | 3.92 | 13,968 | 0.373 | 0.166 | 0.267 / 0.267 / 0.267 | 0.972 / 0.979 / 0.984 | 0.641 | 0.0023 | 0.0000 |
| 8 | 300 | 0.6 | 294.2 | 3.25 | 13,994 | 0.430 | 0.173 | 0.259 / 0.259 / 0.259 | 0.972 / 0.979 / 0.984 | 0.664 | 0.0023 | 0.0001 |
| 8 | 300 | 0.8 | 294.3 | 2.43 | 13,954 | 0.527 | 0.183 | 0.249 / 0.249 / 0.249 | 0.972 / 0.979 / 0.984 | 0.691 | 0.0022 | 0.0001 |
| 8 | 450 | 0.5 | 440.5 | 2.59 | 20,611 | 0.500 | 0.234 | 0.198 / 0.198 / 0.198 | 0.976 / 0.981 / 0.985 | 0.809 | 0.0021 | 0.0001 |
| **8** | **450** | **0.6** | 441.1 | 2.15 | 20,593 | 0.566 | 0.244 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 | 0.0021 | 0.0000 |
| 8 | 450 | 0.8 | 439.2 | 1.61 | 20,419 | 0.669 | 0.256 | 0.177 / 0.177 / 0.177 | 0.976 / 0.980 / 0.985 | 0.850 | 0.0020 | 0.0001 |
| 8 | 600 | 0.5 | 586.8 | 1.93 | 27,303 | 0.602 | 0.296 | 0.140 / 0.140 / 0.140 | 0.976 / 0.980 / 0.984 | 0.905 | 0.0020 | 0.0001 |
| 8 | 600 | 0.6 | 584.1 | 1.61 | 27,119 | 0.666 | 0.306 | 0.130 / 0.130 / 0.130 | 0.975 / 0.979 / 0.983 | 0.917 | 0.0021 | 0.0001 |
| 8 | 600 | 0.8 | 565.8 | 1.24 | 26,096 | 0.755 | 0.311 | 0.121 / 0.121 / 0.121 | 0.975 / 0.979 / 0.982 | 0.928 | 0.0020 | 0.0000 |

- No rule-based configuration has a hatch pair within one mark diameter. Pairs within the minimum gap occur only on
  targets planned at spacing scale 1, where neighbouring lines of a layer lie exactly the minimum gap apart: in 7 of
  the 18 level, budget and mark combinations, on 1–13 targets each (at 8 levels, 600 strokes and 0.6 mm
  `still_life_002` and `023`, 17.8 pairs per target over the 24). The hatch stroke length median is 22.7–24.3 mm
  (p90 76.5–83.6 mm) in every configuration.
- Levels: at equal budget and mark, 6 levels give a darker drawing and a lower MAE (by 0.015–0.026 at 2 mm, means)
  but a lower correlation (r at 2 mm 0.953–0.957 against 0.972–0.976; at 450 strokes and 0.6 mm, 8 levels are higher
  on 20 of the 24 targets, by −0.008 to +0.056). With fewer layers the same budget is spread over fewer directions, so
  the spacing scale is smaller (1.78 against 2.15 at 450 / 0.6 mm); the darkest design level is 0.616 instead of
  0.698.
- Mark diameter: at every budget a wider mark lowers the MAE by about 0.01 per step (0.198 / 0.188 / 0.177 at 8 levels
  and 450 strokes, 0.140 / 0.130 / 0.121 at 600) and raises coverage (0.500 / 0.566 / 0.669 at 450); the correlation
  changes by at most 0.001. At 600 strokes the 0.8 mm mark's minimum gap (1.6 mm) binds: 4 of the 24 targets at 8
  levels (13 of 24 at 6 levels) stay at spacing scale 1 below the budget (565.8 strokes used of 600).
- Budget: MAE falls almost linearly with the budget (0.259 / 0.188 / 0.130 at 8 levels, 0.6 mm), the correlation stays
  0.972–0.976 at 2 mm, rows grow 13,994 / 20,593 / 27,119.

Sample spacing 2 mm against 1 mm (rule-based, the same 18 configurations; the strokes are the same, only the rows
along them change):

- Rows fall by 31.3–38.3 % per target (8 levels, 450, 0.6 mm: 20,593 → 13,442; air rows unchanged at 2,970).
- The tone is unchanged to within 0.003: the drawn mean is lower at 2 mm by 0.0005–0.0024 (configuration means;
  largest per target 0.0029), the MAE at 2 / 4 / 8 mm higher by +0.0005 to +0.0019, the correlation within +0.0003.
  The difference is largest for the 0.5 mm mark (+0.0014 to +0.0019 MAE) and smallest for the 0.8 mm mark
  (+0.0005 to +0.0007). At 2 mm per row the 8 ink sub-steps of `PencilInk` are 0.25 mm apart (two raster pixels)
  instead of 0.125 mm; the graphite per sliding length is the same.

Rule-based against optimised (8 levels, 0.6 mm mark, 1 mm sample spacing):

| Budget | Kind | Mean hatch force (N) | Drawn length (m) | Rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 | Light-ink share | Outside share | Pairs ≤ 0.6 / ≤ 1.2 mm | Hatch median / p90 (mm) | Optimise (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 300 | rule-based | 8.00 | 9.58 | 13,994 | 0.430 | 0.173 | 0.259 / 0.259 / 0.259 | 0.972 / 0.979 / 0.984 | 0.664 | 0.0023 | 0.0001 | 0 / 0 | 22.9 / 76.8 |  |
| 300 | optimised | 15.95 | 15.09 | 22,027 | 0.603 | 0.371 | 0.085 / 0.069 / 0.061 | 0.856 / 0.894 / 0.896 | 0.930 | 0.0045 | 0.2638 | 0 / 0 | 47.2 / 89.3 | 87 |
| 450 | rule-based | 8.00 | 14.31 | 20,593 | 0.566 | 0.244 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 | 0.0021 | 0.0000 | 0 / 0 | 23.0 / 77.0 |  |
| 450 | optimised | 15.73 | 17.41 | 27,310 | 0.646 | 0.405 | 0.048 / 0.034 / 0.028 | 0.947 / 0.974 / 0.983 | 0.965 | 0.0024 | 0.1605 | 0 / 0 | 31.6 / 78.8 | 93 |
| 600 | rule-based | 8.00 | 18.93 | 27,119 | 0.666 | 0.306 | 0.130 / 0.130 / 0.130 | 0.975 / 0.979 / 0.983 | 0.917 | 0.0021 | 0.0001 | 0 / 17.8 | 22.9 / 76.8 |  |
| 600 | optimised | 15.32 | 18.90 | 31,784 | 0.666 | 0.418 | 0.033 / 0.021 / 0.016 | 0.965 / 0.986 / 0.994 | 0.975 | 0.0025 | 0.1016 | 0.3 / 3.5 | 22.6 / 71.8 | 98 |

- The rule-based and optimised rows at 300 and 450 strokes equal Stroke optimiser → Measurements.
- Optimised minus rule-based, per target: r at 2 mm −0.214 to −0.005 (mean −0.115) at 300 strokes, −0.098 to +0.006
  (−0.029) at 450, −0.035 to +0.007 (−0.010) at 600; r at 8 mm −0.311 to +0.011 (−0.088), −0.066 to +0.029 (−0.002),
  −0.005 to +0.030 (+0.011). The MAE at 2 mm falls on every target at 300 and 450 strokes and on 23 of 24 at 600;
  `still_life_023`, the lightest target, gains 0.0011 at 600 (rule-based MAE 0.021).
- Outside share: rule-based at most 0.0004 per target at 8 levels and 0.6 mm and at most 0.00045 over all 36 rule-based
  configurations; optimised 0.057–0.332 at 300 strokes, 0.073–0.267 at 450 and 0.057–0.191 at 600. The highlights
  (blurred target below 0.15) do not gain ink: light-ink share 0.0021–0.0025 at 450 and 600 strokes for both kinds. At
  450 strokes the largest outside shares are `still_life_015` (0.267), `005` (0.238) and `006` (0.214);
  `still_life_012` has 0.208.
- In the replay images (`runs/sketch/deterministic/grid/*/png/`) of `still_life_005` and `012` the optimised drawings
  at 450 strokes cover the lit table with long lines in all eight directions converging on the shadows, and the
  shadows and the box faces become one cross-hatched mass with radial knots; at 600 strokes `still_life_005` keeps
  this web, while on `012` the table keeps its parallel layer, crossed by a few long lines of other directions. The
  rule-based drawings at 450 and 600 keep one or two parallel layers on the table, the backdrop and shadows as layered
  cross-hatching and the object outlines readable.

Timing (16 processes on 32 threads): rule-based 2.2–6.2 s per target for plan, replay and measures (configuration
means), 53–150 s per configuration of 24 targets; optimised 92–102 s per target, of which the optimiser takes 87–98 s
(configuration means; 38.6 s for one process alone, Stroke optimiser → Measurements).

### Chosen defaults

The defaults are `SketchSettings.default()` with rule-based strokes (`write_sketches.py --optimize off`). The grid
and the arm measurements of this section and of Arm and Videos below were taken with the planner of commit `fab74ee`:
450 strokes, fixed view angles and periodic layers (gap spread 0). The hatch directions now follow the contours,
the gap spread is 0.5 and the budget 3,500 strokes (Gap spread and 1,500 strokes; Contour-tied directions); the other
choices stand:

- 8 levels: the higher correlation at every budget and mark (0.976 / 0.981 / 0.985 against 0.956 / 0.962 / 0.967 for
  6 levels at 450 strokes and 0.6 mm); 6 levels have the lower MAE with a darker drawing and a lower correlation.
- Budget: at 450 strokes the budget trades tone for row count at a constant correlation and line character
  (outside share at most 0.0001 at every budget, means); 600 strokes lower the MAE to 0.130 at 32 % more rows
  (27,119) (Measurements → Stroke budget). The copy budget is 1,500 strokes, at which the hatching of every still life
  stops at the minimum gap first.
- 0.6 mm mark (`tip_radius` 0.3 mm, `configs/pencil.json`): the mark moves the MAE by about 0.01 and the correlation by
  at most 0.001; the 0.8 mm mark covers more of the paper (0.669) and at 600 strokes its 1.6 mm minimum gap stops the
  hatching below the budget on 4 of the 24 targets.
- 1 mm sample spacing: 2 mm gives the same replay tone (within 0.003) with 31–38 % fewer rows, but on the arm it
  nearly doubles the arm − replay MAE gap (+0.0087 against +0.0048 at 2 mm) and raises the mean tip error from 1.50
  to 2.27 mm (Arm below).
- Rule-based rather than optimised: the optimiser lowers the MAE from 0.188 to 0.048 at 450 strokes (0.033 at 600) by
  darkening the drawing to the target's mean, but it moves 10–26 % of the hatch length (by budget) out of the tone
  region its layer was planned for, lowers the correlation at 2 mm at every budget, and on dark-heavy targets turns the
  lit table into long lines converging on the shadows (ISSUE-045); it also adds 33 % rows at 450 strokes and about 90 s
  of optimisation per target with 16 processes in parallel. The rule-based drawing keeps at least 99.98 % of each
  target's hatch length in its layer's region at 450 strokes (outside share at most 0.0002) at the cost of tone (drawn
  mean 0.244 against 0.433, ISSUE-044).

### Arm

`write_sketches.py` on the pencil rig, one canonical file per episode (`runs/sketch/deterministic/scripts/arm_runs.sh`):
8 targets (every third: `still_life_000`, `003`, …, `021`) at the chosen defaults (rule-based), the same targets
optimised at 450 strokes, and the rule-based defaults at 2 mm sample spacing; then the four episodes of the videos
below. Three processes at a time (rule-based; optimised; the 2 mm runs followed by the four video episodes; the four
videos rendered beside them for about 13 minutes), load average 3.0–3.9 on 32 threads when sampled; 486 MiB of GPU
memory per process; 1,694 s for the 28 episodes. Every file passes `validate_file`. Raw output:
`runs/sketch/deterministic/arm/` and `runs/sketch/deterministic/canonical/` (`episodes.jsonl`, `summary.json`, PNGs),
tables `runs/sketch/deterministic/arm_tables.md`.

Means over the 8 targets (depth error = executed press depth after the step − planned depth of the row, over the rows
with a planned depth; steady rows have a planned depth rate of at most 0.5 mm per row):

| Run | Rows | Replay MAE 2 / 4 / 8 | Arm MAE 2 / 4 / 8 | Arm − replay MAE 2 / 4 / 8 | Replay r 2 / 4 / 8 | Arm r 2 / 4 / 8 | Arm − replay r 2 / 4 / 8 | Drawn mean replay / arm | \|Depth error\| mean / p95, steady p95 (mm) | Depth error p5 / p95 (mm) | Tip error mean / p95 / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rule-based (defaults) | 20,930 | 0.215 / 0.215 / 0.215 | 0.220 / 0.220 / 0.220 | +0.0048 / +0.0047 / +0.0046 | 0.975 / 0.981 / 0.987 | 0.974 / 0.980 / 0.986 | −0.0014 / −0.0015 / −0.0016 | 0.248 / 0.242 | 0.105 / 0.476, 0.368 | −0.476 / +0.058 | 1.50 / 1.92 / 6.22 |
| optimised | 28,629 | 0.054 / 0.041 / 0.034 | 0.054 / 0.041 / 0.036 | +0.0000 / +0.0006 / +0.0023 | 0.941 / 0.969 / 0.980 | 0.942 / 0.969 / 0.980 | +0.0014 / +0.0003 / 0.0000 | 0.429 / 0.426 | 0.140 / 0.500, 0.313 | −0.500 / +0.428 | 1.53 / 1.92 / 6.22 |
| rule-based, 2 mm spacing | 13,616 | 0.217 / 0.217 / 0.217 | 0.225 / 0.225 / 0.225 | +0.0087 / +0.0084 / +0.0083 | 0.975 / 0.981 / 0.987 | 0.970 / 0.977 / 0.984 | −0.0053 / −0.0041 / −0.0035 | 0.246 / 0.237 | 0.178 / 0.521, 0.483 | −0.521 / +0.214 | 2.27 / 3.03 / 6.22 |

| Run | Arm run (s) | Steps/s | Episode wall time (s) | File (GB) | Bytes per row | Peak RSS (GiB) |
|---|---|---|---|---|---|---|
| rule-based (defaults) | 91–146 | 147–205 | 102–159 | 0.85–1.06 | 46,602 | 7.9–9.9 |
| optimised | 107–192 | 157–284 | 166–259 (optimiser 42–53 s) | 1.23–1.45 | 47,405 | 10.8–13.5 |
| rule-based, 2 mm spacing | 61–82 | 174–206 | 69–91 | 0.58–0.68 | 46,778 | 5.7–6.6 |

Per target (MAE and r at 2 / 8 mm; depth error p5 / p95; tip error mean / p95):

| Target | Run | Rows | Replay MAE | Arm MAE | Replay r | Arm r | Depth error (mm) | Tip error (mm) | Arm run (s) | File (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 000 | optimised | 28,302 | 0.029 / 0.016 | 0.029 / 0.018 | 0.938 / 0.989 | 0.943 / 0.990 | -0.50 / +0.42 | 1.50 / 1.63 | 170 | 1.31 |
| 000 | rule-based | 23,198 | 0.162 / 0.162 | 0.167 / 0.167 | 0.982 / 0.987 | 0.981 / 0.985 | -0.45 / +0.00 | 1.48 / 1.63 | 130 | 1.05 |
| 000 | rule-based, 2 mm | 14,673 | 0.164 / 0.164 | 0.173 / 0.172 | 0.982 / 0.987 | 0.974 / 0.981 | -0.49 / +0.21 | 2.30 / 3.03 | 74 | 0.67 |
| 003 | optimised | 26,791 | 0.024 / 0.011 | 0.024 / 0.014 | 0.964 / 0.996 | 0.966 / 0.996 | -0.50 / +0.45 | 1.50 / 1.74 | 157 | 1.25 |
| 003 | rule-based | 21,432 | 0.155 / 0.155 | 0.160 / 0.160 | 0.980 / 0.979 | 0.975 / 0.972 | -0.48 / +0.01 | 1.48 / 1.78 | 116 | 0.98 |
| 003 | rule-based, 2 mm | 13,882 | 0.157 / 0.157 | 0.165 / 0.165 | 0.980 / 0.979 | 0.968 / 0.967 | -0.50 / +0.21 | 2.25 / 3.03 | 80 | 0.64 |
| 006 | optimised | 29,619 | 0.046 / 0.026 | 0.046 / 0.028 | 0.943 / 0.990 | 0.943 / 0.989 | -0.50 / +0.41 | 1.54 / 2.08 | 170 | 1.41 |
| 006 | rule-based | 20,766 | 0.230 / 0.231 | 0.235 / 0.235 | 0.962 / 0.984 | 0.959 / 0.983 | -0.48 / +0.01 | 1.51 / 2.08 | 123 | 0.98 |
| 006 | rule-based, 2 mm | 13,519 | 0.232 / 0.232 | 0.241 / 0.240 | 0.962 / 0.984 | 0.955 / 0.982 | -0.50 / +0.21 | 2.28 / 3.03 | 73 | 0.64 |
| 009 | optimised | 30,066 | 0.105 / 0.071 | 0.105 / 0.073 | 0.914 / 0.970 | 0.915 / 0.969 | -0.50 / +0.42 | 1.54 / 2.08 | 192 | 1.43 |
| 009 | rule-based | 21,190 | 0.272 / 0.272 | 0.277 / 0.277 | 0.992 / 0.998 | 0.990 / 0.997 | -0.48 / +0.01 | 1.52 / 2.09 | 107 | 0.99 |
| 009 | rule-based, 2 mm | 13,876 | 0.273 / 0.274 | 0.283 / 0.283 | 0.992 / 0.998 | 0.987 / 0.996 | -0.50 / +0.21 | 2.28 / 3.03 | 70 | 0.65 |
| 012 | optimised | 25,636 | 0.072 / 0.047 | 0.072 / 0.049 | 0.971 / 0.993 | 0.973 / 0.994 | -0.50 / +0.45 | 1.54 / 2.14 | 132 | 1.23 |
| 012 | rule-based | 18,072 | 0.207 / 0.206 | 0.211 / 0.211 | 0.992 / 0.996 | 0.993 / 0.997 | -0.49 / +0.21 | 1.51 / 2.08 | 106 | 0.85 |
| 012 | rule-based, 2 mm | 12,240 | 0.208 / 0.208 | 0.216 / 0.215 | 0.992 / 0.996 | 0.993 / 0.997 | -0.66 / +0.23 | 2.19 / 3.03 | 69 | 0.58 |
| 015 | optimised | 29,471 | 0.089 / 0.061 | 0.089 / 0.063 | 0.873 / 0.920 | 0.874 / 0.921 | -0.50 / +0.41 | 1.60 / 2.26 | 137 | 1.40 |
| 015 | rule-based | 18,654 | 0.294 / 0.293 | 0.299 / 0.298 | 0.971 / 0.986 | 0.971 / 0.985 | -0.49 / +0.21 | 1.54 / 2.14 | 91 | 0.88 |
| 015 | rule-based, 2 mm | 12,504 | 0.295 / 0.295 | 0.304 / 0.303 | 0.971 / 0.986 | 0.968 / 0.983 | -0.54 / +0.22 | 2.27 / 3.04 | 61 | 0.59 |
| 018 | optimised | 28,652 | 0.029 / 0.014 | 0.029 / 0.017 | 0.979 / 0.998 | 0.980 / 0.998 | -0.50 / +0.45 | 1.52 / 1.80 | 110 | 1.37 |
| 018 | rule-based | 21,432 | 0.185 / 0.184 | 0.189 / 0.189 | 0.976 / 0.995 | 0.975 / 0.995 | -0.48 / +0.01 | 1.48 / 1.78 | 146 | 1.01 |
| 018 | rule-based, 2 mm | 13,869 | 0.186 / 0.186 | 0.194 / 0.194 | 0.976 / 0.995 | 0.973 / 0.994 | -0.50 / +0.21 | 2.26 / 3.03 | 72 | 0.65 |
| 021 | optimised | 30,495 | 0.041 / 0.025 | 0.041 / 0.028 | 0.943 / 0.986 | 0.944 / 0.986 | -0.50 / +0.41 | 1.51 / 1.66 | 107 | 1.45 |
| 021 | rule-based | 22,698 | 0.217 / 0.217 | 0.222 / 0.221 | 0.946 / 0.972 | 0.946 / 0.971 | -0.46 / +0.00 | 1.49 / 1.78 | 122 | 1.06 |
| 021 | rule-based, 2 mm | 14,368 | 0.219 / 0.219 | 0.227 / 0.227 | 0.946 / 0.972 | 0.943 / 0.969 | -0.49 / +0.21 | 2.32 / 3.03 | 82 | 0.68 |

- No episode has IK non-convergence, arm contacts, joint- or tip-speed violations, or elbow or wrist-axis band entries;
  the largest joint speed is 0.528 rad/s, the largest tip speed 0.089 m/s, the smallest elbow bend 92.5° and the
  smallest wrist axis distance 0.174 m.
- Rule-based: the arm drawing is lighter than the replay by 0.005 on average (drawn mean 0.242 against 0.248), its MAE
  higher by +0.0045 to +0.0051 at 2 mm on every target, its correlation at 2 mm −0.0054 to +0.0010. The arm presses
  shallower than planned in the plunge and rise rows (transition p95 of |error| 0.845 mm, signed p5 −0.476 mm at a
  planned 4 mm); the median over the pressed rows is −0.005 mm.
- Optimised: the arm tone equals the replay tone to within 0.0004 MAE at 2 mm (+0.0017 to +0.0029 at 8 mm) and
  −0.0004 to +0.0044 in correlation at 2 mm; the arm presses deeper than planned on part of the rows (signed p95
  +0.41 to +0.45 mm at the planned 8 mm of the 16 N strokes) and shallower in the plunges (p5 −0.50 mm). The strokes
  are those of the replay runs (outside share 0.176, mean of the 8 targets; `still_life_012`: video below).
- 2 mm sample spacing on the arm: 35 % fewer rows and bytes and 38 % less arm time, but the arm − replay MAE gap nearly
  doubles (+0.0087 against +0.0048 at 2 mm) and the correlation gap grows (r at 2 mm −0.0053 against −0.0014), the tip
  error grows (mean 2.27 against 1.50 mm, p95 3.03 against 1.92 mm), the steady-row depth error p95 grows from 0.368 to
  0.483 mm, and the share of pen-down targets on graphite (`EpisodeMetrics.ink_coverage`) falls from 0.987 to 0.883
  (smallest of the 8 targets). The default stays at 1 mm.
- Bytes: about 47 KB per row; in `still_life_012` (rule-based) the two camera streams are 98.6 % of the episode's
  850 MB (`obs/agentview_rgb` 459 MB, `obs/eye_in_hand_rgb` 379 MB, `arrays/paper_tone` 4.0 MB). The two camera
  images of a row are 0.40 MB uncompressed (180 × 320 and 240 × 320 RGB), held for the whole episode.
- The arm episodes are deterministic: the video episodes of `still_life_012`, written by separate processes, are
  bitwise equal to the arm-set episodes of the same target and kind in all 17 datasets and every episode attribute
  (`runs/sketch/deterministic/scripts/compare_episodes.py`).

Kept: `data/generated/ur3/sketch_deterministic/` (4.0 GB), the episodes of the videos: `still_life_012_rule.canonical.h5`
(0.85 GB), `still_life_012_opt.canonical.h5` (1.23 GB), `still_life_002_rule.canonical.h5` (1.07 GB) and
`still_life_002_opt.canonical.h5` (1.05 GB); the 24 files of the arm set were deleted after the measurements.

### Videos

`scripts/sketch_episode_video.py` at `--every 15` (30× speed, 40 fps), `--sigma 0.002`, in
`runs/sketch/deterministic/video/`, each with its last frame as a 1280 × 813 JPEG poster (`<name>.jpg`):

| Video | Episode | Strokes | Rows | Frames | Duration (s) | Size (MB) | Render (s) | Rebuilt vs stored `paper_tone` | Rebuilt vs stored scores | Arm MAE / r at 2 mm | Replay MAE at 2 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `still_life_012_rule.mp4` | rule-based defaults | 449 | 18,072 | 1,366 | 34.2 | 1.75 | 269 | 0 differing px (275,159 px with graphite) | 0.0 | 0.211 / 0.993 | 0.207 |
| `still_life_012_opt.mp4` | optimised, 450 strokes | 449 | 25,636 | 1,870 | 46.8 | 2.70 | 319 | 0 differing px (361,948 px with graphite) | 0.0 | 0.072 / 0.973 | 0.072 |
| `still_life_002_rule.mp4` | rule-based defaults | 440 | 23,829 | 1,750 | 43.8 | 2.29 | 317 | 0 differing px (445,278 px with graphite) | 0.0 | 0.036 / 0.975 | 0.032 |
| `still_life_002_opt.mp4` | optimised, 450 strokes | 440 | 22,968 | 1,693 | 42.3 | 2.38 | 271 | 0 differing px (365,145 px with graphite) | 0.0 | 0.024 / 0.963 | 0.024 |

The render processes peak at 1.0 GB RSS and ran four at a time beside the arm runs. In the last frames: the rule-based
`still_life_012` shows the backdrop band as cross-hatching of all eight directions with regular rosette knots, the lit
table as one parallel layer, the box faces and the cast shadows as layered hatching lighter than the target; the
optimised `still_life_012` has the target's darkness in the backdrop and the shadows, while long lines of every
direction cross the lit table and converge on the two cast shadows as radial knots. The rule-based `still_life_002`
(spacing scale 1.22) is dense cross-hatching close to the target's tone, its cast shadows the darkest regions; the
optimised `still_life_002` keeps the parallel layers on table and backdrop, darkens the cast shadows into dense knots
and draws a few lines across the lit cylinder.

## Gap spread and 1,500 strokes

Measured on 2026-11-21 with the current planner (`runs/sketch/image_copy/`).

Regression: with `hatch_gap_spread` 0 the plans of the 24 still lifes at 150, 300, 450, 600 and 1,000,000 strokes
equal `runs/sketch/deterministic/baseline/zero_amplitude_plans.npz` bitwise (0 of 58,541 arrays differ;
`runs/sketch/deterministic/scripts/plan_dump.py compare`).

Replays at 1,500 strokes, σ 2 mm, means over the 24 still lifes (`still_1500_aligned`: spread 0; `still_default_a`,
`_b`: spread 0.5):

| Gap spread | Strokes | Rows | MAE | r | Drawn mean | Outside share |
|---|---|---|---|---|---|---|
| 0 | 934 (533–1,292) | 42,821 | 0.039 | 0.968 | 0.424 | 0.0001 |
| 0.5 | 752 (428–1,033) | 34,540 | 0.069 | 0.972 | 0.365 | 0.0001 |

The target mean is 0.433. At both spreads every target stops at the minimum gap (spacing scale 1.0) below the budget.
On `still_life_012` and the Vermeer target, spread 1.0 gives drawn means 0.253 and 0.506 against 0.286 / 0.560 at 0.5
and 0.329 / 0.598 at 0 (`trial_spread_*`). In crops of the dark regions (`gap_spread_crops.png`,
`scripts/gap_crops.py`) spread 0 shows a periodic lattice of star-shaped crossings with ring patterns repeating every
few millimetres; at 0.5 and 1.0 the periodic pattern is gone and isolated star crossings of the eight directions
remain.

`image_copy_v1` at the defaults (`replay_default`, `contact_sheet_default.png`):

| Target | Strokes | Spacing scale | Rows | MAE / r | Drawn mean |
|---|---|---|---|---|---|
| `girl_with_a_pearl_earring` | 1,306 | 1.0 | 62,229 | 0.156 / 0.955 | 0.560 |
| `chelsea` | 1,251 | 1.0 | 49,710 | 0.066 / 0.964 | 0.474 |
| `coffee` | 1,303 | 1.0 | 57,396 | 0.105 / 0.946 | 0.517 |
| `camera` | 820 | 1.0 | 39,024 | 0.104 / 0.976 | 0.391 |
| `astronaut` | 1,478 | 1.216 | 47,529 | 0.153 / 0.954 | 0.394 |
| `rocket` | 964 | 1.0 | 63,108 | 0.124 / 0.857 | 0.612 |

Arm at the defaults (`scripts/write_sketches.py`, `data/generated/ur3/sketch_1500/`, `runs/sketch/image_copy/arm1500_*`;
the Vermeer run beside `still_life_012`, then `still_life_002`):

| Target | Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|---|
| `still_life_012` | 772 | 30,799 | 0.112 / 0.993 | 0.118 / 0.994 | 0.279 | 1.44 / 1.64 mm | 138 s | 12.7 GiB | 1.47 GB |
| `still_life_002` | 428 | 23,069 | 0.041 / 0.977 | 0.045 / 0.972 | 0.288 | 1.47 / 1.59 mm | 114 s | 9.8 GiB | 1.04 GB |
| `girl_with_a_pearl_earring` | 1,306 | 62,229 | 0.156 / 0.955 | 0.164 / 0.952 | 0.550 | 1.46 / 1.62 mm | 285 s | 24.5 GiB | 2.90 GB |

No IK non-convergence, contacts, speed violations or limit-band entries in the three runs. Videos
(`runs/sketch/image_copy/video1500/`, `scripts/sketch_episode_video.py`): `still_life_012.mp4` and
`still_life_002.mp4` at `--every 20` (40×), `vermeer.mp4` at `--every 40` (80×) with `--original`; every rebuild
equals the stored `paper_tone` (0 differing pixels) and the stored scores.

## Contour-tied directions

Measured on 2026-11-21 (`runs/sketch/hatchdir/`). The hatch directions come from the direction zones of the traced
contours (Planner → Direction zones); the research basis is Research `topics/robot-painting-reproduction/survey.md`
§2.5.

Zone settings, replays at 1,500 strokes with turns 0, ±40, ±20, ±30, 10 (strokes / MAE / r at 2 mm; Vermeer also
the drawn mean); columns σ, minimum weight, bin, minimum zone area:

| Zone setting | `still_life_012` | `still_life_005` | Vermeer |
|---|---|---|---|
| 5 mm, 2 mm, 15°, 4 mm² | 1,438 / 0.139 / 0.988 | 1,438 / 0.276 / 0.965 | 1,496 / 0.413 / 0.906 / 0.302 |
| 3 mm, 3 mm, 30°, 25 mm² | 1,423 / 0.118 / 0.991 | 1,458 / 0.232 / 0.982 | 1,437 / 0.359 / 0.936 / 0.356 |
| 2 mm, 4 mm, 30°, 25 mm² | 1,404 / 0.119 / 0.992 | 1,452 / 0.241 / 0.982 | 1,474 / 0.333 / 0.943 / 0.382 |
| 2 mm, 4 mm, 30°, 1 cm² | 1,252 / 0.118 / 0.992 | 1,467 / 0.211 / 0.984 | 1,478 / 0.306 / 0.946 / 0.409 |

In the replays (`zone_settings.png`: σ 5 / 3 / 2 mm with 15 / 30 / 30° bins; `zone_area.png`: 25 mm² against 1 cm²), σ 5 mm with 15° bins draws rings of short
lines around the objects across the flat table; σ 2 mm leaves the table as one background direction and keeps the
contour direction within a few millimetres of the outlines. Larger zones cut fewer lines: on the Vermeer target the
median hatch length is 11.8 mm with 25 mm² zones and 13.3 mm with 1 cm² zones.

Layer turns at σ 2 mm, 4 mm, 30°, 25 mm² (`t_*`, `tv_*`; MAE / r; Vermeer also the drawn mean):

| Turns (degrees) | `still_life_012` | Vermeer |
|---|---|---|
| 0, ±40, ±20, ±30, 10 | 0.119 / 0.992 | 0.333 / 0.943 / 0.382 |
| 0, ±25, ±12.5, ±20, 6 | 0.119 / 0.992 | 0.331 / 0.940 / 0.384 |
| 0, 90, 45, 135, 22.5, 112.5, 67.5, 157.5 | 0.128 / 0.993 | 0.347 / 0.943 / 0.369 |

In `turns.png`, turns at right angles and multiples of 22.5° rebuild the star-shaped mesh inside each zone; the ±40° fan crosses at
up to 80° and reads as a diamond mesh; the ±25° fan crosses at up to 50° and reads as elongated diamonds. The
default is the ±25° fan with σ 2 mm, 4 mm, 30° and 1 cm² zones.

Budget: at 1,500 strokes the shorter lines left 6 of the 24 still lifes and all 6 image files below the minimum gap
(spacing scale above 1; Vermeer 1.63, drawn mean 0.409). Without a budget every target stops at the minimum gap with
746–2,228 strokes (still lifes, at most 60,935 rows) and 1,777–3,327 (image files, at most 79,998 rows); the default
budget is 3,500, so the minimum gap binds on all 30 targets and the plans equal the unbudgeted ones.

At gap spread 0.5, 24 still lifes (means; `final_still_a`, `_b` against `runs/sketch/image_copy/still_default_*`, the
planner of `031b52b` at 1,500 strokes):

| Planner | Strokes | Rows | MAE 2 mm | r 2 mm | Drawn mean | Hatch length p50 |
|---|---|---|---|---|---|---|
| fixed view angles | 752 | 34,540 | 0.069 | 0.972 | 0.364 | 22.9 mm |
| contour-tied | 1,385 | 42,631 | 0.074 | 0.969 | 0.359 | 14.2 mm |

Image files at gap spread 0.5 (`final_images` against `runs/sketch/image_copy/replay_default`; strokes / MAE / r /
drawn mean, and rows for the new planner):

| Target | Fixed view angles | Contour-tied |
|---|---|---|
| `girl_with_a_pearl_earring` | 1,306 / 0.156 / 0.955 / 0.560 | 2,367 / 75,711 / 0.161 / 0.957 / 0.554 |
| `chelsea` | 1,251 / 0.066 / 0.964 / 0.474 | 2,217 / 62,156 / 0.071 / 0.963 / 0.469 |
| `coffee` | 1,303 / 0.105 / 0.946 / 0.517 | 3,071 / 79,998 / 0.114 / 0.941 / 0.506 |
| `camera` | 820 / 0.104 / 0.976 / 0.391 | 1,820 / 51,746 / 0.111 / 0.976 / 0.383 |
| `astronaut` | 1,478 / 0.153 / 0.954 / 0.394 | 3,327 / 76,741 / 0.112 / 0.952 / 0.435 |
| `rocket` | 964 / 0.124 / 0.857 / 0.612 | 1,777 / 73,702 / 0.127 / 0.859 / 0.609 |

Checks: two planning processes give bitwise-equal plans of the 24 still lifes at 150, 300, 450, 600 and 1,000,000
strokes (69,370 arrays, `plans_new.npz`); the brush plans equal the baseline (156 arrays). Before/after crops:
`before_after.png` (`scripts_before_after.py`); contact sheet of the image files: `contact_sheet_final.png`.

Arm at gap spread 0.5 (`data/generated/ur3/sketch_hatchdir/`; `still_life_012` and `still_life_002` were run with a
1,500-stroke budget, under which their plans equal the 3,500-stroke plans because both stop at the minimum gap first):

| Target | Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|---|
| `still_life_012` | 1,252 | 36,962 | 0.118 / 0.992 | 0.128 / 0.991 | 0.270 | 1.41 / 2.08 mm | 162 s | 15.0 GiB | 1.75 GB |
| `still_life_002` | 845 | 28,396 | 0.042 / 0.976 | 0.052 / 0.964 | 0.279 | 1.41 / 1.69 mm | 99 s | 11.8 GiB | 1.30 GB |
| `girl_with_a_pearl_earring` | 2,367 | 75,711 | 0.161 / 0.957 | 0.178 / 0.948 | 0.536 | 1.41 / 1.88 mm | 296 s | 29.6 GiB | 3.54 GB |

No IK non-convergence, contacts, speed violations or limit-band entries in the three runs. The Vermeer run went
alone; the two still lifes ran one after the other beside a 1,500-stroke Vermeer run (`vermeer.canonical.h5`: 1,478
strokes, 47,568 rows, arm MAE 0.320, r 0.939, kept for reference). Videos (`runs/sketch/hatchdir/video/`,
`scripts/sketch_episode_video.py`): `still_life_012.mp4` and `still_life_002.mp4` at `--every 20` (40×),
`vermeer.mp4` at `--every 40` (80×) with `--original`; every rebuild equals the stored `paper_tone` (0 differing
pixels) and the stored scores.

The arm − replay MAE gap is +0.010 (`still_life_012`), +0.009 (`still_life_002`) and +0.017 (Vermeer), against +0.006,
+0.004 and +0.009 with the longer lines of the fixed view angles (Gap spread and 1,500 strokes): the shorter lines add
plunges and rises, where the arm presses shallower than planned (ISSUE-046).

### Gap spread with zones

At the size of the video panels (340 px for the 10 cm box) the gap spread 0.5 copies look grainy, and the zone borders
show as thin white seams where the lines of both zones stop short (run ends are shortened by the tip radius). Replays
of `still_life_012`, `still_life_002` and the Vermeer target with gap spread 0 or 0.5 and the hatch lines of each zone
reaching 0, 0.5 or 1 mm past its border (a dilated zone mask, tried and not kept; MAE / r at 2 mm; Vermeer also the
strokes; `runs/sketch/hatchdir/ov_*`, `ovv_*`):

| Gap spread, overlap | `still_life_012` | `still_life_002` | Vermeer |
|---|---|---|---|
| 0, none | 0.073 / 0.994 | 0.041 / 0.970 | 2,951 / 0.103 / 0.955 |
| 0, 0.5 mm | 0.066 / 0.991 | 0.047 / 0.964 | 3,055 / 0.102 / 0.946 |
| 0, 1 mm | 0.065 / 0.989 | 0.052 / 0.952 | 3,120 / 0.103 / 0.934 |
| 0.5, 0.5 mm | 0.109 / 0.991 | 0.038 / 0.969 | 2,469 / 0.149 / 0.943 |

At panel size (`runs/sketch/hatchdir/overlap_panels.png`), gap spread 0 without overlap gives the cleanest tone; the overlaps draw dark bands along every zone
border (1 mm: heavy outlines), and spread 0.5 stays grainy. The default is gap spread 0 without overlap. At full
resolution two equally spaced layers a small angle apart beat into a wavy, woven pattern in the darkest regions
(`runs/sketch/hatchdir2/spread0_crops.png`); at panel size it reads as an even dark tone.

Defaults (gap spread 0), 24 still lifes, means (`runs/sketch/hatchdir2/final_still_a`, `_b`):

| Planner | Strokes | Rows | MAE 2 mm | r 2 mm | Drawn mean |
|---|---|---|---|---|---|
| contour-tied, gap spread 0.5 | 1,385 | 42,631 | 0.074 | 0.969 | 0.359 |
| contour-tied, gap spread 0 | 1,732 | 53,135 | 0.040 | 0.965 | 0.420 |

Strokes 923–2,782, rows 31,653–75,805; every still life stops at the minimum gap (target mean 0.433).
Image files (`final_images`; `coffee` and `astronaut` reach the 3,500-stroke budget first):

| Target | Strokes | Spacing scale | Rows | MAE / r | Drawn mean |
|---|---|---|---|---|---|
| `girl_with_a_pearl_earring` | 2,951 | 1.000 | 94,360 | 0.103 / 0.955 | 0.622 |
| `chelsea` | 2,736 | 1.000 | 76,789 | 0.017 / 0.963 | 0.539 |
| `coffee` | 3,483 | 1.103 | 90,584 | 0.080 / 0.937 | 0.544 |
| `camera` | 2,228 | 1.000 | 63,818 | 0.068 / 0.971 | 0.442 |
| `astronaut` | 3,406 | 1.216 | 78,587 | 0.103 / 0.953 | 0.444 |
| `rocket` | 2,191 | 1.000 | 91,444 | 0.065 / 0.857 | 0.677 |

Checks: two planning processes give bitwise-equal plans of the 24 still lifes at 150, 300, 450, 600 and 1,000,000
strokes (77,634 arrays, `runs/sketch/hatchdir2/plans.npz`). Figures: `runs/sketch/hatchdir2/before_after.png`,
`contact_sheet_final.png`.

Arm at the defaults (`data/generated/ur3/sketch_hatchdir2/`; the two still lifes in parallel, then the Vermeer
target alone):

| Target | Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|---|
| `still_life_012` | 1,576 | 46,265 | 0.073 / 0.994 | 0.084 / 0.992 | 0.314 | 1.39 / 2.07 mm | 195 s | 18.5 GiB | 2.18 GB |
| `still_life_002` | 1,059 | 35,601 | 0.041 / 0.970 | 0.042 / 0.953 | 0.337 | 1.40 / 1.66 mm | 160 s | 14.5 GiB | 1.62 GB |
| `girl_with_a_pearl_earring` | 2,951 | 94,360 | 0.103 / 0.955 | 0.115 / 0.945 | 0.603 | 1.39 / 1.66 mm | 342 s | 36.6 GiB | 4.40 GB |

No IK non-convergence, contacts, speed violations or limit-band entries in the three runs. Videos
(`runs/sketch/hatchdir2/video/`): `still_life_012.mp4` at `--every 25` (50×), `still_life_002.mp4` at `--every 20`
(40×), `vermeer.mp4` at `--every 50` (100×) with `--original`; every rebuild equals the stored `paper_tone` (0 differing
pixels) and the stored scores. Published copies carry the speed badge (`scripts/video_speed_badge.py`).

### Budget 1,500 and larger zones

On the arm, white lines appear along zone borders: both zones' lines start or end on the same curve, and the arm
presses shallower than planned at plunges and rises (ISSUE-046), which a replay shows much less
(`runs/sketch/hatchdir2/white_seams_replay_vs_arm.png`). Fewer, larger zones mean fewer such curves. Replays at a
1,500-stroke budget, gap spread 0, with direction bins and minimum zone areas (strokes / MAE / r at 2 mm; Vermeer also
the drawn mean; `runs/sketch/hatchdir2/w_*`, `wv_*`, `runs/sketch/hatchdir/cap1500_panels.png`):

| Bins, minimum zone | `still_life_012` | `still_life_002` | Vermeer |
|---|---|---|---|
| 30°, 1 cm² | 1,500 / 0.082 / 0.993 | 1,059 / 0.041 / 0.970 | 1,459 / 0.311 / 0.947 / 0.404 |
| 45°, 2 cm² | 1,445 / 0.110 / 0.993 | 984 / 0.041 / 0.971 | 1,460 / 0.311 / 0.947 / 0.404 |
| 60°, 4 cm² | 1,491 / 0.081 / 0.993 | 791 / 0.041 / 0.972 | 1,486 / 0.282 / 0.950 / 0.433 |

At panel size 60° bins with 4 cm² zones show the fewest seams; directions still follow the outlines near them. At
1,500 strokes the Vermeer hatching is sparser (spacing scale 1.9) and the woven pattern of the denser plans is gone.
The defaults are a 1,500-stroke budget, 60° bins and 4 cm² zones (gap spread 0).

Defaults, 24 still lifes (`runs/sketch/hatchdir3/final_still_a`, `_b`): strokes 1,257 on average
(791–1,496; 6 targets reach the budget first), rows 44,912, MAE 0.050, r 0.969, drawn
mean 0.404 (target 0.433), hatch length p50 17.4 mm. Two planning processes give
bitwise-equal plans at 150, 300, 450, 600 and 1,000,000 strokes (69,111 arrays, `runs/sketch/hatchdir3/plans.npz`).
Image files (`final_images`; all reach the budget):

| Target | Strokes | Spacing scale | Rows | MAE / r | Drawn mean |
|---|---|---|---|---|---|
| `girl_with_a_pearl_earring` | 1,486 | 1.886 | 49,722 | 0.282 / 0.950 | 0.433 |
| `chelsea` | 1,493 | 1.407 | 49,125 | 0.106 / 0.966 | 0.433 |
| `coffee` | 1,473 | 1.796 | 47,915 | 0.210 / 0.938 | 0.410 |
| `camera` | 1,494 | 1.158 | 49,699 | 0.089 / 0.975 | 0.406 |
| `astronaut` | 1,469 | 2.407 | 37,842 | 0.262 / 0.947 | 0.285 |
| `rocket` | 1,444 | 1.407 | 63,779 | 0.164 / 0.844 | 0.572 |

Arm at the defaults (`data/generated/ur3/sketch_hatchdir3/`; the two still lifes in parallel, then the Vermeer target
alone, beside another user's processes):

| Target | Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|---|
| `still_life_012` | 1,491 | 43,936 | 0.081 / 0.994 | 0.091 / 0.993 | 0.307 | 1.38 / 1.66 mm | 274 s | 17.7 GiB | 2.06 GB |
| `still_life_002` | 791 | 32,105 | 0.041 / 0.972 | 0.041 / 0.963 | 0.341 | 1.42 / 1.61 mm | 220 s | 13.2 GiB | 1.47 GB |
| `girl_with_a_pearl_earring` | 1,486 | 49,722 | 0.282 / 0.950 | 0.296 / 0.942 | 0.418 | 1.43 / 2.07 mm | 212 s | 19.8 GiB | 2.31 GB |

No IK non-convergence, contacts, speed violations or limit-band entries. Videos (`runs/sketch/hatchdir3/video/`):
`still_life_012.mp4` at `--every 25` (50×), `still_life_002.mp4` at `--every 20` (40×), `vermeer.mp4` at `--every 30`
(60×) with `--original`; every rebuild equals the stored `paper_tone` and scores.

### Seams at zone borders

A hatch line that crosses a zone border is two runs, one per zone, and both were shortened by the tip radius at the
border, leaving a 0.6 mm gap; with the shallow presses at plunges and rises on the arm the gaps line up into white
seams along every zone border (`runs/sketch/hatchdir2/white_seams_replay_vs_arm.png`). Runs are now shortened only
where they leave their tone region or meet the image box, and kept at full length at their zone's border
(Planner → Hatching, step 3), so the marks of the two sides meet. Crops before and after:
`runs/sketch/hatchdir4/seam_replay_before_after.png` (replay) and `seam_arm_before_after.png` (arm); the seam in the
backdrop band and the dashed breaks across the table hatching of `still_life_012` are closed in both.

Defaults with this rule, 24 still lifes (`runs/sketch/hatchdir4/final_still_a`, `_b`): strokes 1,257
(791–1,496), rows 45,170, MAE 0.050, r 0.969, drawn mean 0.406; two planning processes
give bitwise-equal plans (69,111 arrays, `runs/sketch/hatchdir4/plans.npz`). Image files (`final_images`):

| Target | Strokes | Spacing scale | Rows | MAE / r | Drawn mean |
|---|---|---|---|---|---|
| `girl_with_a_pearl_earring` | 1,486 | 1.886 | 49,992 | 0.279 / 0.947 | 0.436 |
| `chelsea` | 1,493 | 1.407 | 49,366 | 0.104 / 0.965 | 0.436 |
| `coffee` | 1,473 | 1.796 | 48,244 | 0.207 / 0.942 | 0.413 |
| `camera` | 1,494 | 1.158 | 50,137 | 0.087 / 0.973 | 0.409 |
| `astronaut` | 1,469 | 2.407 | 38,156 | 0.259 / 0.946 | 0.288 |
| `rocket` | 1,444 | 1.407 | 64,184 | 0.161 / 0.830 | 0.574 |

Arm (`data/generated/ur3/sketch_hatchdir4/`; the two still lifes in parallel, then the Vermeer target, beside another
user's processes):

| Target | Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | Peak RSS | File |
|---|---|---|---|---|---|---|---|---|---|
| `still_life_012` | 1,491 | 44,294 | 0.079 / 0.994 | 0.088 / 0.994 | 0.310 | 1.38 / 1.66 mm | 247 s | 17.8 GiB | 2.08 GB |
| `still_life_002` | 791 | 32,264 | 0.042 / 0.971 | 0.041 / 0.965 | 0.343 | 1.43 / 1.62 mm | 208 s | 13.3 GiB | 1.48 GB |
| `girl_with_a_pearl_earring` | 1,486 | 49,992 | 0.279 / 0.947 | 0.292 / 0.946 | 0.422 | 1.43 / 2.06 mm | 300 s | 19.9 GiB | 2.32 GB |

No IK non-convergence, contacts, speed violations or limit-band entries. Videos (`runs/sketch/hatchdir4/video/`):
`still_life_012.mp4` (50×), `still_life_002.mp4` (40×), `vermeer.mp4` (60×, `--original`); every rebuild equals the
stored `paper_tone` and scores.

## Image-file targets

The planner takes any target of `TargetSet`; `image_copy_v1` (`docs/sketch_targets.md` → Set `image_copy_v1`) holds
Vermeer's Girl with a Pearl Earring and five scikit-image photographs, all darker on average (0.49–0.74) than the
still lifes. The runs of this section used the planner of commit `fab74ee` (periodic layers, gap spread 0) with 8
levels, 0.6 mm mark, 1 mm row spacing, 10 cm box and the stroke budget 450 or 900; Gap spread and 1,500 strokes has
the runs at the current defaults.

### Replay

`scripts/write_sketches.py --target-set image_copy_v1 --replay-only` (`runs/sketch/image_copy/replay_450`,
`replay_900`, `replay_450_opt`); blurred MAE and correlation at σ 2 mm, drawn mean darkness of the box:

| Target | Target mean | Rule-based 450: rows, MAE / r, drawn mean | Rule-based 900: rows, MAE / r, drawn mean | Optimised 450: MAE / r, outside share |
|---|---|---|---|---|
| `girl_with_a_pearl_earring` | 0.716 | 19,886, 0.482 / 0.880, 0.233 | 42,020, 0.280 / 0.952, 0.435 | 0.241 / 0.264, 0.151 |
| `chelsea` | 0.540 | 16,453, 0.359 / 0.887, 0.180 | 33,912, 0.188 / 0.964, 0.352 | 0.083 / 0.612, 0.359 |
| `coffee` | 0.620 | 18,241, 0.412 / 0.888, 0.208 | 38,868, 0.222 / 0.944, 0.398 | 0.174 / 0.792, 0.173 |
| `camera` | 0.494 | 19,861, 0.267 / 0.976, 0.227 | 41,634, 0.087 / 0.974, 0.408 | 0.091 / 0.934, 0.208 |
| `astronaut` | 0.547 | 13,047, 0.429 / 0.738, 0.118 | 27,194, 0.299 / 0.939, 0.248 | 0.175 / 0.685, 0.358 |
| `rocket` | 0.736 | 27,987, 0.387 / 0.818, 0.349 | 58,896, 0.147 / 0.865, 0.588 | 0.179 / 0.054, 0.054 |

The outside share of the rule-based plans is at most 0.001 on every target. On the Vermeer target, 900 strokes with 4
or 6 levels instead of 8 give MAE 0.243 / 0.238 and r 0.758 / 0.911 (`replay_vermeer_900_l4`, `_l6`).

In the replays (`runs/sketch/image_copy/contact_sheet_450_900.png`, `scripts/contact_sheet.py`): at 450 strokes the dark
areas of every target are covered by hatching of all eight directions at wide spacing, which crosses in regular
star-shaped knots, and the light areas carry the contours and a few layers; the faces and the cup read from their
contours. At 900 strokes the Vermeer figure, the cat, the cup and the cameraman read clearly; the astronaut's face
and suit (mid tones) carry sparse hatching and a few contour lines; the rocket photograph (92 % of pixels at
darkness 0.6 or more) is an even mesh with the rocket as a light band.

### Arm

`scripts/write_sketches.py --target-set image_copy_v1 --targets girl_with_a_pearl_earring` at 450 and at 900
strokes, one process each, two processes at once (`runs/sketch/image_copy/arm_vermeer_{450,900}/`,
`data/generated/ur3/sketch_image_copy/vermeer_{450,900}.canonical.h5`):

| Strokes | Rows | Replay MAE / r | Arm MAE / r | Arm drawn mean | Tip error mean / p95 | Run | File |
|---|---|---|---|---|---|---|---|
| 439 | 19,886 | 0.482 / 0.880 | 0.487 / 0.884 | 0.227 | 1.58 / 2.41 mm | 80 s | 0.92 GB |
| 892 | 42,020 | 0.280 / 0.952 | 0.288 / 0.947 | 0.426 | 1.48 / 1.80 mm | 162 s | 1.95 GB |

Both runs: no IK non-convergence, contacts, speed violations or limit-band entries; GPU 486 MiB; peak RSS 8.6 GiB at
450 strokes and 16.9 GiB at 900.

### Videos

`scripts/sketch_episode_video.py ... --original data/sketch_sources/vermeer/girl_with_a_pearl_earring.jpg` in
`runs/sketch/image_copy/video/`: `vermeer_450.mp4` at `--every 15` (30×, 1,487 frames, 2.3 MB) and
`vermeer_900.mp4` at `--every 30` (60×, 1,562 frames, 2.7 MB). Both rebuilds equal the stored `paper_tone` (0
differing pixels; 358,302 and 535,888 pixels with graphite) and the stored scores (difference 0.0).

## Reproduction

From the repository root (scratch tools, gitignored; `D=runs/sketch/deterministic`):

```bash
.venv/bin/python $D/scripts/plan_dump.py {save,compare} $D/baseline/zero_amplitude_plans.npz
.venv/bin/python runs/sketch/phase4/scripts/brush_plan_dump.py {save,compare} NPZ
$D/scripts/phase4_runs.sh
.venv/bin/python runs/sketch/phase4/scripts/sketch_replay.py --out $D/phase4/budget_600 --workers 6 \
    --override '{"max_strokes": 600}'
.venv/bin/python runs/sketch/phase4/scripts/sketch_tables.py $D/phase4/default
.venv/bin/python runs/sketch/phase4/scripts/sketch_sheets.py $D/phase4/default
.venv/bin/python runs/sketch/phase4/scripts/budget_tables.py OUT.md RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/budget_sheets.py OUT_DIR RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/min_gap.py RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/call_sequence.py
.venv/bin/python $D/scripts/default_table.py $D/phase4/default
.venv/bin/python $D/scripts/order_stats.py $D/phase4/default
```

Stroke optimiser (scratch tools in `runs/sketch/phase5/scripts/`, `OMP_NUM_THREADS=1`):

```bash
.venv/bin/python runs/sketch/phase5/scripts/plan_dump.py {save,compare} NPZ
.venv/bin/python runs/sketch/phase5/scripts/line_calibration.py
.venv/bin/python runs/sketch/phase5/scripts/grid_aliasing.py
.venv/bin/python runs/sketch/phase5/scripts/grad_check.py
.venv/bin/python runs/sketch/phase5/scripts/cap_check.py
$D/scripts/phase5_runs.sh
.venv/bin/python runs/sketch/phase5/scripts/trial_table.py RUN [RUN ...]
.venv/bin/python runs/sketch/phase5/scripts/tables.py $D/phase5/final [RUN ...] --per-target 450
.venv/bin/python $D/scripts/phase5_stats.py $D/phase5/final $D/phase5/final_no_spacing
.venv/bin/python runs/sketch/phase5/scripts/sheets.py $D/phase5/final OUT_DIR BUDGET TARGET [TARGET ...]
.venv/bin/python runs/sketch/phase5/scripts/plots.py $D/phase5/final OUT_DIR
.venv/bin/python runs/sketch/phase5/scripts/call_sequence.py
.venv/bin/python runs/sketch/phase5/scripts/profile_iteration.py still_life_003 450 '{}'
```

Episodes (`scripts/`), and the grid, arm and video runs (scratch tools in `runs/sketch/deterministic/scripts/`):

```bash
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --targets still_life_003 --optimize off \
    --run sketch_demo --name demo --obs-dir runs/sketch/demo
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_sketches.py --replay-only --max-strokes 600 \
    --obs-dir runs/sketch/replay_b600
.venv/bin/python $D/scripts/grid_commands.py > $D/grid.cmds
xargs -P 16 -I{} sh -c "{}" < $D/grid.cmds
.venv/bin/python $D/scripts/grid_tables.py $D/grid
.venv/bin/python $D/scripts/grid_extra.py $D/grid
.venv/bin/python $D/scripts/grid_spacing.py $D/grid
$D/scripts/arm_runs.sh
.venv/bin/python $D/scripts/arm_tables.py $D/arm
$D/scripts/video_runs.sh
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py \
    data/generated/ur3/sketch_deterministic/still_life_012_rule.canonical.h5 ep_0 TITLE SUBTITLE OUT.mp4 --every 15
```

Contour-tied directions (scratch tools in `runs/sketch/hatchdir/`):

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/write_sketches.py --target-set still_life_v1 --replay-only \
    [--max-strokes 1500] [--direction-sigma 0.003 --direction-min-weight 3 --direction-bin 30 --min-zone-area 25e-6] \
    [--turns 0,40,-40,20,-20,30,-30,10] --obs-dir runs/sketch/hatchdir/final_still_a
.venv/bin/python runs/sketch/deterministic/scripts/plan_dump.py {save,compare} runs/sketch/hatchdir/plans_new.npz
.venv/bin/python runs/sketch/phase4/scripts/brush_plan_dump.py compare runs/sketch/deterministic/baseline/brush_plans.npz
.venv/bin/python runs/sketch/hatchdir/scripts_before_after.py
.venv/bin/python runs/sketch/image_copy/scripts/contact_sheet.py runs/sketch/hatchdir/contact_sheet_final.png \
    ../hatchdir/final_images:"排线随轮廓"
```

Image-file targets (scratch tools in `runs/sketch/image_copy/`):

```bash
.venv/bin/python runs/sketch/image_copy/make_targets.py
OMP_NUM_THREADS=2 .venv/bin/python scripts/write_sketches.py --target-set image_copy_v1 --replay-only \
    [--max-strokes 900] [--gap-spread 0] [--optimize on] --obs-dir runs/sketch/image_copy/replay_default
.venv/bin/python runs/sketch/image_copy/scripts/contact_sheet.py runs/sketch/image_copy/contact_sheet_default.png \
    replay_default:"1500 笔"
.venv/bin/python runs/sketch/image_copy/scripts/gap_crops.py
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --target-set image_copy_v1 \
    --targets girl_with_a_pearl_earring --max-strokes 900 --run sketch_image_copy --name vermeer_900 \
    --obs-dir runs/sketch/image_copy/arm_vermeer_900
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py \
    data/generated/ur3/sketch_image_copy/vermeer_900.canonical.h5 ep_0 TITLE SUBTITLE OUT.mp4 --every 30 \
    --original data/sketch_sources/vermeer/girl_with_a_pearl_earring.jpg
```
