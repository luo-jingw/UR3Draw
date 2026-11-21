# Sketch Planning

The sketch planner turns a target image (`sketch_targets`, `docs/sketch_targets.md`) into pencil strokes in the way a
pencil sketch is built: long straight lines block in the contours, then layers of straight parallel hatch lines build
light and shade, each tone level adding one layer at its own direction, clipped to the region of the blurred target
at or above that level. The number of strokes is capped by a stroke budget, hatch lines of a layer never come closer
than twice the pencil's mark diameter, and a seeded jitter perturbs line positions, run angles and run ends. The row
builder turns the strokes into one tool-tip target per control step for the pencil (`docs/ur3_pencil.md`). Drawing
and target are compared after Gaussian blurring each (`BlurredTone`, `docs/blurred_tone.md`). Under a stroke budget
the stroke optimiser (section Stroke optimiser) moves the planned hatch strokes along and across their lines and gives
each its own force so that the multi-scale blurred error against the target falls, with the number of strokes fixed.
The episode factory (section Episodes) runs plan, optional optimisation, rows, replay and the arm episode of one
target and stores the target and the scores with the episode.

Files: `ur3_draw/sketch_planning/contour_lines.py` (`ContourLines`), `hatching.py` (`Hatching`, `HatchLayer`,
`HatchJitter`), `stroke_order.py` (`StrokeOrder`), `sketch_planner.py` (`SketchSettings`, `SketchStroke`,
`SketchStrokes`, `SketchPlanner`), `sketch_target_builder.py` (`SketchTargetBuilder`, `SketchPlan`),
`stroke_optimizer.py` (`OptimizerSettings`, `StrokeOptimizer`, `OptimizedStrokes`), `sketch_episode.py` (`SketchJob`,
`SketchEpisode`, `SketchBox`, `SketchEpisodeFactory`), `__init__.py` (exports); `ur3_draw/brush_planning/plan_replay.py`
(`RowPlan`, `PlanInkReplay`); `scripts/write_sketches.py`, `scripts/sketch_episode_video.py`.

## Interfaces

```python
# ur3_draw/sketch_planning/sketch_planner.py
SketchSettings(line_map, contour_tolerance, min_contour_length, tone_sigma, tone_thresholds, layers,
               min_hatch_length, max_hatch_gap, hatch_jitter_seed, angle_jitter_deg, spacing_jitter, length_jitter_m,
               max_strokes, max_mark_diameter, min_spacing_factor, force, motion)   # frozen; default() below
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
HatchJitter(seed, angle_deg, spacing, length)
class Hatching:
    def __init__(self, sigma, thresholds, layers, min_length, max_gap, inset, min_gap, jitter) -> None: ...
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

`ur3_draw/sketch_planning/__init__.py` exports `ContourLines`, `HatchJitter`, `HatchLayer`, `Hatching`,
`OptimizedStrokes`, `OptimizerSettings`, `SketchBox`, `SketchEpisode`, `SketchEpisodeFactory`, `SketchJob`,
`SketchPlan`, `SketchPlanner`, `SketchSettings`, `SketchStroke`, `SketchStrokes`, `SketchTargetBuilder`,
`StrokeOptimizer` and `StrokeOrder`. `sketch_episode.py` imports `ur3_draw.runtime.drawing_rig` and
`draw_metrics.brush_episode_measures`; nothing in the cycle runtime → `draw_metrics` → `brush_planning` → runtime
imports `sketch_planning`, so the package can export the episode classes (unlike `glyph_episode`). Importing the
package and then `ur3_draw.runtime`, `draw_metrics` and `ur3_draw.brush_planning` succeeds when the first import is
the package itself or any of `draw_metrics`, `draw_metrics.blurred_tone`, `draw_metrics.brush_episode_measures`,
`ur3_draw.runtime`, `ur3_draw.runtime.drawing_rig`, `ur3_draw.runtime.canonical_output`, `ur3_draw.runtime.pencil_ink`,
`ur3_draw.brush_planning`, `ur3_draw.brush_planning.plan_replay`, `ur3_draw.brush_planning.glyph_episode`,
`sketch_targets`, `ur3_draw.pencil`, `ur3_draw.config.pencil_config`, `burger_repro.target_sequence` or one of the
package's modules.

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

For `still_life_003` this gives 449 strokes (budget 450, spacing scale 1.98), 21,365 rows, planned depth 4 mm,
18,388 pressed rows; the process takes 3.0 s wall time from start to the replayed tone.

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

### Hatching

`Hatching.lines`:

1. The target darkness is blurred with σ = `tone_sigma` (`BlurredTone.blur`, normalised, nothing assumed beyond the
   image) and level k is the region where the blurred darkness is at least `tone_thresholds[k]`.
2. Layer lines: lines at the layer's angle through the points ((k + `offset`) + `spacing_jitter` u_k / 2) w from the
   box centre across the lines, w = `spacing` × spacing scale, u_k uniform in [−1, 1]; each gap between consecutive
   lines is w (1 + e) with |e| ≤ `spacing_jitter`, and the mean gap stays w. Each layer has its own offset so that
   the layers' lines do not all cross at one point (with a common origin the 8 layers' central lines formed a visible
   star at the box centre at wide spacings).
3. Runs: each line is sampled every 0.1 mm; a sample is inside when the bilinear blurred darkness is at least the
   layer level's threshold; maximal inside stretches are runs. Gaps up to `max_hatch_gap` are bridged, runs shorter
   than `min_hatch_length` dropped, and each run is shortened by the pencil's `tip_radius` at both ends (the mark of
   a line extends that far beyond its end points).
4. Jitter per run, three draws v uniform in [−1, 1]: the ends move along the line by `length_jitter_m` v_1 and v_2
   (extending or shortening; each end at most to the midpoint of the gap to the neighbouring run on its line or to
   the line's end; a run that would become shorter than min(its length, `min_hatch_length`) keeps its ends); the run
   turns about its midpoint by `angle_jitter_deg` v_3, limited to |sin a| ≤ (w (1 − `spacing_jitter`) − g_min) / L
   for a run of length L (g_min the minimum gap), so neighbouring runs stay at least g_min apart; a turned run is cut
   at the box edge.
5. The draws come from one `numpy.random.Generator` per call seeded with (`hatch_jitter_seed`, CRC-32 of the target
   name), drawn per layer in settings order, per line in ascending k (u_k), then per run of the line (v_1, v_2,
   v_3). Zero amplitudes give the plan without jitter bit for bit (Measurements → Jitter).

### Mark limits and stroke budget

- The pencil's mark diameter is 2 `tip_radius` = 0.6 mm (the contact disc of `GraphiteCanvas`; on the 0.125 mm
  raster a line is 5 px = 0.625 mm wide). `SketchPlanner` raises `ValueError` when it exceeds `max_mark_diameter`, or
  when a layer spacing is below the minimum gap g_min = `min_spacing_factor` × mark diameter = 1.2 mm.
- Budget: a plan holds at most `max_strokes` strokes, each contour polyline and each hatch run counting once.
  Contours have priority: with more contour polylines than the budget, the longest are kept and there is no
  hatching. Otherwise the hatching gets the remaining strokes, and every layer spacing is multiplied by the smallest
  s = 1.05^j (j = 0, 1, …) with s × narrowest spacing × (1 − `spacing_jitter`) ≥ g_min for which the jittered runs
  fit. One common factor thins all layers alike: each layer's blurred darkness falls by about 1 / s and the order of
  the tone levels is kept. `plan` raises `ValueError` when no s up to the one spacing the narrowest layer's lines a
  box diagonal apart fits.
- `SketchStrokes` records `max_strokes`, the `spacing_scale` used and `dropped_contours`.

### Order

`StrokeOrder.order` per group: the contours, then the layers in ascending level; within a group greedy nearest
neighbour with reversal, continuing from the last point of the previous group (the first group starts with its first
stroke as given). At the defaults, 91.8 % of consecutive hatch strokes of one layer are drawn in opposite directions
(10,133 pairs over the 24 targets), the pen-up move between them has a median of 3.3 mm, p90 8.0 mm, maximum
109 mm.

## Row builder

`SketchTargetBuilder(canvas, pencil, motion, force).build(strokes)`, per stroke in the UR3 painter frame with the
press depth d = `pencil.depth_for(F)`, F the stroke's own force `SketchStroke.force` or, when it is None, the
builder's `force` (4 mm at 8 N):

1. travel at `lift_height` to above the first point, `travel_step` per row;
2. descend to `approach_height` (`travel_step`), then to the paper top (`approach_step`);
3. plunge to depth d (`plunge_step`); hold `dwell_steps` rows;
4. along each polyline segment ceil(length / `spacing`) equal rows, the last on the segment end;
5. rise to `approach_height` (`rise_step`), then to `lift_height` (`travel_step`).

Each move is split into the fewest equal rows of at most its step. Planned depth = max(0, paper top − z); the stroke
index is the stroke's index in `strokes.strokes` while pressed, −1 in the air. With `depth_lead_steps` the commanded z
of row t is the planned z of row t + lead (the last row's beyond the end), as `BrushTargetBuilder`; `depth` stays the
planned depth. `yaw` is zero. Rows are converted with `CanvasMap.to_burger`.

`PlanInkReplay` reads only `targets_burger`, `depth` and `yaw` (`RowPlan`), so it replays a `SketchPlan` with
`PencilInk` as it replays a `BrushPlan` with `BrushInk`: tips at the paper top minus the planned depth, the commanded
z unused.

## Defaults

`SketchSettings.default()` (kept after the settings grid of the episodes, Episode measurements → Chosen defaults):

| Setting | Value | Choice |
|---|---|---|
| `line_map` | `LineMapSettings()` (fine) | outer contours, box edges, cast-shadow outlines and the table–backdrop line (`docs/sketch_targets.md`) |
| `contour_tolerance`, `min_contour_length` | 0.5 mm, 3 mm | 3–19 contour polylines per target; segments median 4.6 mm (p10 2.6, p90 14.1, max 99.8 mm), median 2 and at most 27 segments per polyline |
| `tone_sigma` | 1 mm | |
| `tone_thresholds` | 0.083, 0.231, 0.351, 0.448, 0.526, 0.588, 0.639, 0.680 | midpoints between the level darknesses below |
| `layers` | 8 layers, level k = layer k, spacing 1.2 mm each, angles 45°, 135°, 0°, 90°, 22.5°, 112.5°, 67.5°, 157.5°, offsets 0.5, 0.882, 0.264, 0.646, 0.028, 0.41, 0.792, 0.174 | below |
| `min_hatch_length`, `max_hatch_gap` | 2 mm, 1 mm | |
| `hatch_jitter_seed`, `angle_jitter_deg`, `spacing_jitter`, `length_jitter_m` | 0, 2.5°, 0.15, 1.5 mm | Measurements → Jitter |
| `max_strokes` | 450 | Measurements → Stroke budget |
| `max_mark_diameter`, `min_spacing_factor` | 0.625 mm, 2 | minimum gap 1.2 mm |
| `force` | 8 N | depth 4 mm, one force for all planned strokes |
| `motion` | spacing 1 mm, travel 4 mm per row, lift 3 mm, approach from 1 mm at 1 mm per row, plunge and rise 1 mm per row, no dwell, depth lead 1 row | |

Offsets are frac(0.5 + i (3 − √5) / 2) for layer i, rounded to 3 decimals.

Layer design. Graphite of crossing layers adds per pixel and darkness saturates as 0.85 (1 − e^−g), so for layers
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

With the budget unlimited and the jitter off, the blurred (2 mm) replay darkness in the interior of each level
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
`runs/sketch/phase4/` (scratch tools in `scripts/`, gitignored).

### Stroke budget

Means over the 24 targets (MAE / r at σ 2, 4, 8 mm of contours and hatching together; target mean darkness 0.433;
"unlimited" is `max_strokes` 1,000,000):

| Budget | Jitter | Strokes used | Spacing scale | Coverage | Drawn length (m) | Rows | Air rows | Travel share | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unlimited | off | 933.9 | 1.00 | 0.816 | 29.94 | 42,821 | 5,868 | 0.137 | 0.424 | 0.039 / 0.035 / 0.031 | 0.968 / 0.972 / 0.974 | 0.984 |
| 600 | off | 584.1 | 1.61 | 0.666 | 18.93 | 27,119 | 3,803 | 0.141 | 0.306 | 0.131 / 0.130 / 0.130 | 0.975 / 0.979 / 0.983 | 0.917 |
| 450 | off | 441.1 | 2.15 | 0.566 | 14.31 | 20,593 | 2,970 | 0.145 | 0.244 | 0.188 / 0.188 / 0.188 | 0.976 / 0.981 / 0.985 | 0.828 |
| 300 | off | 294.2 | 3.25 | 0.430 | 9.58 | 13,994 | 2,191 | 0.158 | 0.173 | 0.259 / 0.259 / 0.259 | 0.972 / 0.979 / 0.984 | 0.664 |
| 150 | off | 146.0 | 6.86 | 0.246 | 4.77 | 7,179 | 1,299 | 0.183 | 0.092 | 0.341 / 0.341 / 0.341 | 0.867 / 0.956 / 0.967 | 0.383 |
| unlimited | on | 770.4 | 1.22 | 0.749 | 24.57 | 35,284 | 4,914 | 0.139 | 0.369 | 0.065 / 0.064 / 0.063 | 0.972 / 0.978 / 0.982 | 0.971 |
| 600 | on | 573.8 | 1.63 | 0.656 | 18.44 | 26,515 | 3,754 | 0.142 | 0.300 | 0.133 / 0.132 / 0.132 | 0.973 / 0.979 / 0.984 | 0.914 |
| **450 (default)** | on | 441.1 | 2.14 | 0.564 | 14.22 | 20,548 | 2,998 | 0.147 | 0.243 | 0.189 / 0.189 / 0.189 | 0.971 / 0.979 / 0.985 | 0.826 |
| 300 | on | 293.4 | 3.26 | 0.426 | 9.46 | 13,872 | 2,193 | 0.159 | 0.171 | 0.261 / 0.261 / 0.261 | 0.961 / 0.975 / 0.982 | 0.658 |
| 150 | on | 146.9 | 6.79 | 0.246 | 4.77 | 7,197 | 1,311 | 0.183 | 0.092 | 0.341 / 0.341 / 0.341 | 0.863 / 0.949 / 0.962 | 0.384 |

- Every run kept all contours (10.9 per target, 0.38 m); the budget is spent on hatch runs. Contours alone (567 rows,
  air share 0.144): drawn mean 0.008, MAE 0.425, r 0.181 / 0.155 / 0.138, SSIM 0.041 at 2 / 4 / 8 mm, the same in
  every run. Hatching alone has an MAE 0.0005–0.007 higher than contours and hatching together (the contours add
  darkness); its correlation at 2 mm differs from theirs by at most 0.005 down to 300 strokes and is 0.013 higher at
  150 strokes (0.020 at 4 mm).
- MAE grows almost linearly as the budget falls, because the drawing gets lighter as a whole (drawn mean 0.42 →
  0.09); the correlation stays at 0.961–0.976 at 2 mm from the unlimited budget down to 300 strokes and drops to
  0.86–0.87 at 150, where the lines are 8 mm apart and σ = 2 mm no longer smooths them (σ / spacing 0.24).
- With jitter on and the budget unlimited, the minimum-gap rule sets the spacing scale to 1.22 (1.2 mm /
  (1.2 mm × 0.85), rounded up in the 1.05 sequence): 770 strokes instead of 934 and MAE 0.065 instead of 0.039.
- In the native-resolution crops (`final_budget_sheets/raw_sheet_*.png`, 320 × 320 raster px = 40 mm at 1 px per
  raster pixel), the unlimited budget fills the darkest regions: 8 directions at 1.2 mm leave almost no paper
  (coverage 0.82). At 600 strokes the dark regions are a dense mesh with small holes, at 450 a mesh of lines with
  visible paper between them, at 300 and 150 single lines with large gaps; table and backdrop are open
  cross-hatching from 600 strokes down.

Default budget 450: of the budgets measured, the largest at which the darkest regions remain distinguishable lines
in the native-resolution crops; it keeps the correlation of 600 strokes (0.971–0.985 at 2–8 mm with jitter, against
0.973–0.984) and the lines it leaves are 2.6 mm apart on average (σ / spacing 0.78 at 2 mm, so the blurred image
shows no line pattern), with 20,548 rows (23 % fewer than 600 strokes). Its cost is tone: MAE 0.189 against 0.133 at
600 strokes, drawn mean 0.243 against the target's 0.433.

### Default plans, per target

Default settings (budget 450, jitter on). Hatch lines per layer L0–L7; strokes = pen lifts; drawn length of contours
and hatching:

| Target | Contours | Hatch lines L0–L7 | Strokes | Scale | Drawn (m) | Rows | Travel share | Coverage | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 000 | 7 | 74 / 89 / 75 / 79 / 24 / 32 / 27 / 32 | 439 | 1.89 | 16.95 | 23,106 | 0.123 | 0.633 | 0.163 / 0.163 / 0.164 | 0.976 / 0.985 / 0.986 | 0.900 |
| 001 | 13 | 58 / 82 / 71 / 75 / 59 / 30 / 33 / 21 | 442 | 2.18 | 15.03 | 21,289 | 0.138 | 0.580 | 0.183 / 0.183 / 0.183 | 0.963 / 0.972 / 0.974 | 0.861 |
| 002 | 8 | 111 / 114 / 57 / 29 / 40 / 26 / 30 / 26 | 441 | 1.22 | 17.60 | 23,761 | 0.119 | 0.692 | 0.034 / 0.032 / 0.032 | 0.975 / 0.985 / 0.993 | 0.981 |
| 003 | 13 | 75 / 82 / 78 / 73 / 54 / 25 / 28 / 21 | 449 | 1.98 | 15.00 | 21,365 | 0.139 | 0.585 | 0.155 / 0.155 / 0.155 | 0.975 / 0.981 / 0.981 | 0.890 |
| 004 | 9 | 49 / 62 / 53 / 57 / 44 / 58 / 58 / 37 | 427 | 2.53 | 15.23 | 21,389 | 0.138 | 0.539 | 0.237 / 0.237 / 0.237 | 0.978 / 0.986 / 0.991 | 0.808 |
| 005 | 15 | 56 / 61 / 38 / 64 / 47 / 63 / 62 / 41 | 447 | 2.93 | 12.36 | 19,034 | 0.172 | 0.468 | 0.296 / 0.296 / 0.296 | 0.978 / 0.985 / 0.991 | 0.673 |
| 006 | 11 | 56 / 62 / 53 / 61 / 39 / 59 / 52 / 43 | 436 | 2.53 | 14.29 | 20,598 | 0.147 | 0.522 | 0.233 / 0.232 / 0.232 | 0.956 / 0.971 / 0.984 | 0.788 |
| 007 | 5 | 75 / 78 / 29 / 66 / 42 / 62 / 63 / 13 | 433 | 2.18 | 14.67 | 20,795 | 0.138 | 0.562 | 0.137 / 0.136 / 0.137 | 0.977 / 0.984 / 0.990 | 0.892 |
| 008 | 18 | 47 / 65 / 60 / 58 / 49 / 55 / 57 / 38 | 447 | 2.53 | 14.19 | 20,744 | 0.153 | 0.517 | 0.266 / 0.266 / 0.266 | 0.975 / 0.984 / 0.988 | 0.754 |
| 009 | 10 | 57 / 58 / 54 / 62 / 46 / 60 / 57 / 41 | 445 | 2.53 | 14.49 | 21,028 | 0.151 | 0.522 | 0.273 / 0.273 / 0.273 | 0.987 / 0.995 / 0.998 | 0.762 |
| 010 | 13 | 56 / 77 / 60 / 73 / 40 / 74 / 28 / 29 | 450 | 2.29 | 14.63 | 21,130 | 0.147 | 0.556 | 0.230 / 0.230 / 0.230 | 0.949 / 0.958 / 0.966 | 0.800 |
| 011 | 4 | 71 / 76 / 35 / 68 / 45 / 67 / 63 / 21 | 450 | 2.29 | 15.02 | 21,440 | 0.141 | 0.565 | 0.143 / 0.143 / 0.143 | 0.981 / 0.986 / 0.988 | 0.899 |
| 012 | 18 | 68 / 70 / 33 / 61 / 44 / 59 / 55 / 39 | 447 | 2.93 | 11.60 | 18,042 | 0.171 | 0.469 | 0.208 / 0.207 / 0.207 | 0.990 / 0.994 / 0.995 | 0.715 |
| 013 | 12 | 64 / 74 / 64 / 70 / 52 / 34 / 27 / 33 | 430 | 2.29 | 13.88 | 20,065 | 0.147 | 0.540 | 0.227 / 0.227 / 0.227 | 0.972 / 0.982 / 0.983 | 0.800 |
| 014 | 6 | 96 / 87 / 37 / 86 / 53 / 25 / 25 / 16 | 431 | 1.62 | 12.21 | 18,300 | 0.156 | 0.590 | 0.103 / 0.103 / 0.103 | 0.979 / 0.985 / 0.993 | 0.876 |
| 015 | 16 | 54 / 61 / 55 / 52 / 51 / 57 / 61 / 42 | 449 | 2.79 | 12.72 | 19,310 | 0.166 | 0.484 | 0.287 / 0.287 / 0.286 | 0.960 / 0.971 / 0.981 | 0.701 |
| 016 | 9 | 65 / 73 / 59 / 71 / 48 / 69 / 21 / 22 | 437 | 2.18 | 14.98 | 21,245 | 0.140 | 0.574 | 0.197 / 0.196 / 0.196 | 0.962 / 0.968 / 0.973 | 0.844 |
| 017 | 12 | 73 / 81 / 48 / 75 / 52 / 38 / 28 / 35 | 442 | 2.18 | 12.33 | 18,685 | 0.161 | 0.537 | 0.160 / 0.159 / 0.159 | 0.987 / 0.993 / 0.996 | 0.851 |
| 018 | 6 | 71 / 72 / 34 / 63 / 44 / 60 / 57 / 42 | 449 | 2.18 | 15.00 | 21,424 | 0.142 | 0.567 | 0.186 / 0.185 / 0.185 | 0.974 / 0.984 / 0.995 | 0.825 |
| 019 | 19 | 78 / 79 / 41 / 71 / 50 / 65 / 29 / 17 | 449 | 2.29 | 11.25 | 17,650 | 0.172 | 0.506 | 0.163 / 0.163 / 0.163 | 0.977 / 0.984 / 0.988 | 0.772 |
| 020 | 13 | 68 / 79 / 40 / 68 / 46 / 69 / 20 / 27 | 430 | 2.29 | 12.83 | 19,030 | 0.155 | 0.527 | 0.197 / 0.197 / 0.197 | 0.956 / 0.962 / 0.967 | 0.797 |
| 021 | 3 | 68 / 64 / 55 / 60 / 40 / 50 / 57 / 35 | 432 | 2.29 | 16.47 | 22,635 | 0.129 | 0.575 | 0.218 / 0.218 / 0.218 | 0.944 / 0.955 / 0.972 | 0.829 |
| 022 | 17 | 74 / 81 / 50 / 78 / 45 / 34 / 41 / 26 | 446 | 2.18 | 12.66 | 19,012 | 0.157 | 0.545 | 0.183 / 0.183 / 0.183 | 0.969 / 0.975 / 0.977 | 0.821 |
| 023 | 5 | 103 / 107 / 47 / 90 / 22 / 24 / 20 / 21 | 439 | 1.34 | 15.95 | 22,066 | 0.128 | 0.651 | 0.063 / 0.062 / 0.062 | 0.969 / 0.975 / 0.983 | 0.973 |
| mean | 10.9 | 69.5 / 76.4 / 51.1 / 67.1 / 44.8 / 49.8 / 41.6 / 29.9 | 441.1 | 2.14 | 14.22 | 20,548 | 0.147 | 0.564 | 0.189 / 0.189 / 0.189 | 0.971 / 0.979 / 0.985 | 0.825 |

Rows range 17,650–23,761; about 14.3 rows per stroke beyond the drawn length (1 mm per row), of which 6.8 in the air.

### Jitter

Default budget, jitter off (`spacing_jitter` = `angle_jitter_deg` = `length_jitter_m` = 0) against on (defaults):

| Jitter | Strokes | Spacing scale | Coverage | Rows | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 / 4 / 8 |
|---|---|---|---|---|---|---|---|
| off | 441.1 | 2.15 | 0.566 | 20,593 | 0.1883 / 0.1883 / 0.1883 | 0.9759 / 0.9806 / 0.9851 | 0.828 / 0.836 / 0.841 |
| on | 441.1 | 2.14 | 0.564 | 20,548 | 0.1892 / 0.1890 / 0.1889 | 0.9712 / 0.9791 / 0.9847 | 0.826 / 0.835 / 0.841 |
| milder: 1.5°, 0.10, 1 mm | 442.1 | 2.14 | 0.565 | 20,627 | 0.1883 / 0.1882 / 0.1882 | 0.9734 / 0.9799 / 0.9851 | 0.828 / 0.836 / 0.842 |

- Per target, jitter on minus off: MAE −0.0068 to +0.0117 at 2 mm (mean +0.0009), r −0.0119 to −0.0002 (mean
  −0.0047).
- Zero amplitudes reproduce the plan without jitter: the strokes of all 24 targets planned with zero amplitudes are
  bitwise equal to those of the planner before the jitter existed (budget 450); planning the defaults twice gives
  bitwise equal strokes.
- Smallest distance between runs on neighbouring lines of one layer (exact segment distance, all targets): jitter
  off 1.459 mm at budget 450 and 1.200 mm unlimited; jitter on 1.221 mm at budget 450 and 1.207 mm unlimited; the
  minimum gap is 1.2 mm.
- At the mean spacing scale of the default budget (2.14, w = 2.57 mm) the gap reserve w (1 − 0.15) − 1.2 mm is
  0.99 mm, so a 100 mm run turns by at most 0.57° and runs of up to 20 mm by the full 2.5°; at the smallest scale of
  the default plans (1.22, `still_life_002`) the reserve is 0.04 mm and runs hardly turn. In the crop pairs at native resolution
  (`final_jitter_sheets/pair_still_life_003.png`, `pair_still_life_012.png`: off left, on right) the gaps between
  parallel lines vary visibly and the run ends at region boundaries are ragged instead of lying on the blurred
  contour; the turn of long table lines is not visible.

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

Default plans, 24 targets, 6 processes while 24 other replay processes ran (32 threads): planning 0.15–1.37 s per
target (mean 0.89 s, of which the budget's scale search is most: 0.14 s without a budget), row building 0.06 s,
replay 1.5–3.7 s (20,548 rows on average), `BlurredTone.compare` 0.69 s; 41 s wall time for the 24 targets × 3
replays. A single process plans, builds and replays `still_life_003` in 3.0 s including imports and the scene build.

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
| 150 | rule-based | −0.0008 / −0.0008 / −0.0008 | 0.0008 / 0.0008 / 0.0008 | 0.0084 / 0.0041 / 0.0023 |
| 150 | optimised | +0.0007 / +0.0007 / +0.0007 | 0.0014 / 0.0010 / 0.0008 | 0.0108 / 0.0045 / 0.0019 |
| 300 | rule-based | −0.0014 / −0.0014 / −0.0014 | 0.0014 / 0.0014 / 0.0014 | 0.0122 / 0.0070 / 0.0040 |
| 300 | optimised | 0.0000 / 0.0000 / 0.0000 | 0.0019 / 0.0014 / 0.0009 | 0.0155 / 0.0072 / 0.0036 |
| 450 | rule-based | −0.0019 / −0.0019 / −0.0019 | 0.0020 / 0.0019 / 0.0019 | 0.0154 / 0.0089 / 0.0051 |
| 450 | optimised | −0.0008 / −0.0008 / −0.0008 | 0.0024 / 0.0018 / 0.0013 | 0.0200 / 0.0103 / 0.0057 |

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
| direction fixed, step 0.2 mm, no penalty | 450 | 0.074 / 0.048 | 0.946 / 0.976 | 0.121 | 7.7 | 74.0 | 0 | 26 |
| same | 150 | 0.226 / 0.212 | 0.635 / 0.647 | 0.445 | 0.0 | 6.0 | 0 | 21 |
| direction fixed, step 0.5 mm, no penalty | 450 | 0.060 / 0.035 | 0.960 / 0.984 | 0.094 | 20.7 | 125.0 | 0 | 26 |
| same | 150 | 0.179 / 0.156 | 0.660 / 0.703 | 0.304 | 0.0 | 9.3 | 0 | 23 |
| direction fixed, step 0.2 mm, `spacing_weight` 0.3 | 450 | 0.080 / 0.055 | 0.937 / 0.976 | 0.144 | 0.0 | 0.0 | 0 | 67 |
| same | 150 | 0.229 / 0.215 | 0.627 / 0.650 | 0.454 | 0.0 | 0.0 | 0 | 45 |
| **direction fixed, step 0.5 mm, `spacing_weight` 0.3 (default)** | 450 | 0.070 / 0.043 | 0.949 / 0.987 | 0.123 | 0.0 | 0.0 | 0 | 65 |
| same | 150 | 0.183 / 0.161 | 0.661 / 0.710 | 0.317 | 0.0 | 0.0 | 0 | 50 |
| direction fixed, step 0.2 mm, `spacing_weight` 3 | 450 | 0.084 / 0.058 | 0.933 / 0.976 | 0.158 | 0.0 | 0.0 | 0 | 64 |
| same | 150 | 0.231 / 0.216 | 0.626 / 0.644 | 0.459 | 0.0 | 0.0 | 0 | 43 |
| direction fixed, step 0.5 mm, `spacing_weight` 3 | 450 | 0.078 / 0.050 | 0.937 / 0.983 | 0.151 | 0.0 | 0.0 | 0 | 63 |
| same | 150 | 0.188 / 0.168 | 0.643 / 0.690 | 0.335 | 0.0 | 0.0 | 0 | 48 |

Times are with 6–12 runs in parallel on 32 threads. The rule-based plans have no such pairs at any budget.

- Free directions score best, but in the native-resolution crops the strokes turn by up to 62° and radiate from the
  dark regions at arbitrary angles: the parallel layers are gone. The optimiser therefore keeps every stroke's
  planned direction.
- With fixed directions and no penalty, strokes of one layer slide onto each other in the dark regions: bundles of
  parallel lines within one mark diameter (20.7 pairs per target at 450 strokes and step 0.5 mm). `spacing_weight`
  0.3 removes them and keeps the lines of a layer apart; 3 does the same at a higher loss. The crops at 0.3 and 3 look
  alike: the dark regions become dense cross-hatching of the eight directions.
- The larger step lowers L at both budgets. With 0.2 mm a coordinate moves at most 31.5 mm over the 300 decayed
  steps; at 150 strokes the default run moves the ends by 34.8 mm (median, p90 57.1 mm).

### Measurements

Code at the commit of this document. The 24 targets `still_life_v1` in a 10 cm box at the canvas centre;
`SketchPlanner` with `SketchSettings.default()` at `max_strokes` 150, 300 and 450 (rule-based), then
`StrokeOptimizer(OptimizerSettings.default(), pencil).optimize` (optimised); both built with
`SketchTargetBuilder(..., settings.force)` and replayed with `PlanInkReplay` on `PencilInk`, scored as in the planner
measurements above (box crop, target bilinear on the raster, `BlurredTone` at 2 / 4 / 8 mm, coverage = share of box
pixels darker than 0.05). Target mean darkness 0.433. Raw output: `runs/sketch/phase5/` (scratch tools in
`scripts/`, gitignored).

Means over the 24 targets:

| Budget | Strokes | Kind | Mean force (N) | Hatch length (m) | Rows | Air rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 / 4 / 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 150 | 146.9 | rule-based | 8.00 | 4.38 | 7,197 | 1,311 | 0.246 | 0.092 | 0.341 / 0.341 / 0.341 | 0.863 / 0.949 / 0.962 | 0.384 / 0.396 / 0.403 |
| 150 | 146.9 | optimised | 16.00 | 10.35 | 14,683 | 1,738 | 0.487 | 0.285 | 0.162 / 0.151 / 0.146 | 0.649 / 0.711 / 0.707 | 0.827 / 0.892 / 0.913 |
| 300 | 293.4 | rule-based | 8.00 | 9.08 | 13,872 | 2,193 | 0.426 | 0.171 | 0.261 / 0.261 / 0.261 | 0.961 / 0.975 / 0.982 | 0.658 / 0.669 / 0.676 |
| 300 | 293.4 | optimised | 15.97 | 14.65 | 22,022 | 2,510 | 0.607 | 0.371 | 0.084 / 0.068 / 0.061 | 0.872 / 0.918 / 0.927 | 0.929 / 0.972 / 0.984 |
| 450 | 441.1 | rule-based | 8.00 | 13.84 | 20,548 | 2,998 | 0.564 | 0.243 | 0.189 / 0.189 / 0.189 | 0.971 / 0.979 / 0.985 | 0.825 / 0.835 / 0.840 |
| 450 | 441.1 | optimised | 15.76 | 16.95 | 27,345 | 3,322 | 0.647 | 0.405 | 0.049 / 0.035 / 0.028 | 0.948 / 0.977 / 0.987 | 0.964 / 0.990 / 0.996 |

- MAE falls at every budget and on every target (at 2 mm by 0.007–0.204 at 450 strokes, 0.097–0.226 at 300,
  0.141–0.207 at 150), mostly by darkening: the drawn mean rises to 0.405 of the target's 0.433 at 450 strokes.
- Correlation falls as the budget falls. At 450 strokes r at 2 mm changes by −0.064 to +0.007 (mean −0.023) and r at
  8 mm by −0.028 to +0.027 (mean +0.003); at 300 by −0.167 to −0.004 at 2 mm and −0.141 to +0.010 at 8 mm; at 150 by
  −0.346 to −0.090 at 2 mm and −0.444 to −0.092 at 8 mm (lower on all 24 targets).
- Rows grow with the drawn length: 33 % more at 450 strokes, 59 % at 300 and 104 % at 150. Strokes get longer
  (hatch length p10 / median 5.9 / 22.6 mm rule-based, 14.5 / 31.6 mm optimised at 450; 44.3 / 76.3 mm at 150); 160
  of the 10,325 optimised strokes at 450 end at `min_length`, none at 150.
- Forces go to the top of the range: share of the optimised hatch strokes at 16 N 1.000 / 0.987 / 0.936 at
  150 / 300 / 450 strokes, mean 16.00 / 15.97 / 15.76 N; at 450, 3.6 % lie between 2 and 14 N. Every optimised plan
  presses to 8 mm.
- L end / start, means: 0.262 / 0.123 / 0.087 at 150 / 300 / 450. The end points move by 34.8 / 13.5 / 4.9 mm
  (median; p90 57.1 / 34.9 / 19.6 mm). The loss falls monotonically except for `still_life_002` at 450 (start
  0.0100, 0.0074 at step 5, 0.0098 at step 15, end 0.0033).
- Near-coincident pairs as in Design trials, per target: with the default penalty 0 at 150 and 300 strokes and
  0.5 pairs within 1.2 mm at 450 (none within 0.6 mm). Without it (`spacing_weight` 0, otherwise the defaults): 0.1 /
  5.0 / 31.0 pairs within 0.6 mm over half the shorter stroke (0.0 / 1.0 / 15.1 over 90 %), involving 0.2 / 9.4 /
  54.6 strokes, and 9.2 / 52.3 / 136.2 pairs within 1.2 mm (17.1 / 86.6 / 202.3 strokes) at 150 / 300 / 450. The
  penalty costs score: without it MAE 0.038 / 0.025 / 0.019 and r 0.966 / 0.985 / 0.991 at 450 strokes, drawn mean
  0.414.

Per target at 450 strokes (rule-based → optimised):

| Target | Target mean | Drawn mean | MAE 2 / 8 | r 2 / 8 | Coverage | Rows | Optimise (s) |
|---|---|---|---|---|---|---|---|
| 000 | 0.454 | 0.290 → 0.439 | 0.163 / 0.164 → 0.031 / 0.016 | 0.976 / 0.986 → 0.933 / 0.985 | 0.668 → 0.698 | 23,106 → 28,296 | 64 |
| 001 | 0.445 | 0.261 → 0.425 | 0.183 / 0.182 → 0.039 / 0.020 | 0.963 / 0.974 → 0.932 / 0.982 | 0.614 → 0.681 | 21,289 → 27,757 | 90 |
| 002 | 0.332 | 0.299 → 0.322 | 0.034 / 0.032 → 0.027 / 0.011 | 0.975 / 0.993 → 0.957 / 0.993 | 0.692 → 0.555 | 23,761 → 22,870 | 77 |
| 003 | 0.417 | 0.260 → 0.407 | 0.155 / 0.155 → 0.025 / 0.011 | 0.975 / 0.981 → 0.960 / 0.996 | 0.608 → 0.654 | 21,365 → 26,885 | 85 |
| 004 | 0.495 | 0.258 → 0.446 | 0.237 / 0.237 → 0.075 / 0.050 | 0.978 / 0.991 → 0.942 / 0.987 | 0.589 → 0.697 | 21,389 → 29,331 | 105 |
| 005 | 0.508 | 0.212 → 0.435 | 0.296 / 0.295 → 0.112 / 0.072 | 0.978 / 0.991 → 0.917 / 0.971 | 0.491 → 0.680 | 19,034 → 29,798 | 98 |
| 006 | 0.478 | 0.245 → 0.451 | 0.233 / 0.232 → 0.047 / 0.027 | 0.956 / 0.984 → 0.943 / 0.991 | 0.570 → 0.708 | 20,598 → 29,618 | 109 |
| 007 | 0.384 | 0.247 → 0.373 | 0.137 / 0.136 → 0.024 / 0.011 | 0.977 / 0.990 → 0.979 / 0.998 | 0.565 → 0.598 | 20,795 → 25,588 | 96 |
| 008 | 0.509 | 0.242 → 0.452 | 0.266 / 0.266 → 0.085 / 0.056 | 0.975 / 0.988 → 0.924 / 0.984 | 0.559 → 0.708 | 20,744 → 30,131 | 101 |
| 009 | 0.520 | 0.246 → 0.447 | 0.273 / 0.273 → 0.104 / 0.073 | 0.987 / 0.998 → 0.922 / 0.972 | 0.562 → 0.698 | 21,028 → 29,979 | 82 |
| 010 | 0.484 | 0.253 → 0.455 | 0.230 / 0.230 → 0.053 / 0.029 | 0.949 / 0.966 → 0.919 / 0.981 | 0.589 → 0.716 | 21,130 → 29,842 | 88 |
| 011 | 0.393 | 0.250 → 0.375 | 0.143 / 0.143 → 0.039 / 0.020 | 0.981 / 0.988 → 0.974 / 0.997 | 0.565 → 0.595 | 21,440 → 26,544 | 88 |
| 012 | 0.398 | 0.190 → 0.352 | 0.207 / 0.207 → 0.074 / 0.047 | 0.990 / 0.995 → 0.970 / 0.993 | 0.426 → 0.559 | 18,042 → 25,666 | 73 |
| 013 | 0.470 | 0.242 → 0.439 | 0.227 / 0.227 → 0.053 / 0.031 | 0.972 / 0.983 → 0.920 / 0.978 | 0.573 → 0.696 | 20,065 → 28,509 | 86 |
| 014 | 0.311 | 0.207 → 0.308 | 0.103 / 0.103 → 0.015 / 0.004 | 0.978 / 0.993 → 0.985 / 0.999 | 0.486 → 0.519 | 18,300 → 22,272 | 65 |
| 015 | 0.509 | 0.221 → 0.451 | 0.287 / 0.286 → 0.083 / 0.057 | 0.960 / 0.981 → 0.905 / 0.952 | 0.521 → 0.709 | 19,310 → 30,135 | 90 |
| 016 | 0.456 | 0.259 → 0.436 | 0.197 / 0.196 → 0.039 / 0.020 | 0.962 / 0.973 → 0.944 / 0.992 | 0.600 → 0.690 | 21,245 → 28,513 | 88 |
| 017 | 0.376 | 0.216 → 0.360 | 0.160 / 0.159 → 0.038 / 0.017 | 0.987 / 0.996 → 0.967 / 0.995 | 0.517 → 0.582 | 18,685 → 24,901 | 78 |
| 018 | 0.434 | 0.247 → 0.418 | 0.186 / 0.185 → 0.033 / 0.016 | 0.974 / 0.995 → 0.974 / 0.998 | 0.557 → 0.657 | 21,424 → 28,631 | 72 |
| 019 | 0.355 | 0.191 → 0.339 | 0.163 / 0.163 → 0.036 / 0.016 | 0.977 / 0.988 → 0.980 / 0.997 | 0.442 → 0.547 | 17,650 → 24,481 | 71 |
| 020 | 0.419 | 0.222 → 0.400 | 0.197 / 0.197 → 0.041 / 0.020 | 0.956 / 0.967 → 0.953 / 0.994 | 0.521 → 0.640 | 19,030 → 26,595 | 62 |
| 021 | 0.495 | 0.275 → 0.468 | 0.218 / 0.218 → 0.043 / 0.027 | 0.944 / 0.972 → 0.936 / 0.983 | 0.622 → 0.728 | 22,635 → 30,461 | 72 |
| 022 | 0.407 | 0.223 → 0.389 | 0.183 / 0.183 → 0.037 / 0.018 | 0.969 / 0.977 → 0.950 / 0.978 | 0.537 → 0.632 | 19,012 → 26,106 | 69 |
| 023 | 0.340 | 0.277 → 0.338 | 0.063 / 0.062 → 0.016 / 0.004 | 0.969 / 0.983 → 0.973 / 0.997 | 0.651 → 0.585 | 22,066 → 23,365 | 65 |

Timing: one process (`OMP_NUM_THREADS=1`, load average 8–12 on 32 threads) optimises `still_life_003` at 450
strokes in 39.2 s, 131 ms per step: 54 ms the six blurs, 50 ms the spacing penalty (24.2 s without it), the rest the
soft lines and their gradient; planning takes 0.4 s, building and replaying the optimised plan 2.5 s. With 12 runs in
parallel the optimisation takes 36–52 s per target at 150 strokes, 44–82 s at 300 and 62–109 s at 450 (447 s wall
time for the 72 runs, including the replays).

Sheets (`runs/sketch/phase5/final/sheets/`: `raw_b<budget>.png`, 320 × 320 raster pixels at native resolution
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

For `still_life_003` this gives 449 strokes, 26,885 rows, planned depth up to 8 mm, L 0.0814 → 0.0029, replay MAE
0.025 / 0.016 / 0.011 and r 0.960 / 0.987 / 0.996 at 2 / 4 / 8 mm.

### Rule-based plans

`SketchStroke.force` defaults to None and the builder presses such strokes to the depth of its own force as before:
the strokes and the `SketchPlan` arrays (`targets_burger`, `depth`, `stroke_index`, `yaw`) of the 24 targets at
budgets 150, 300 and 450 (998,796 rows) are bitwise equal before (`d52d871`) and after the change. With per-stroke
forces each stroke's largest planned depth equals `depth_for` of its force (largest difference 3.5e−18 m).

## Episodes

`SketchEpisodeFactory(cell, planner, builder, replay_ink, rig, optimizer=None).make(job, target)`
(`sketch_episode.py`) makes the episode of one target:

1. placement: the drawing box of side `job.size` centred on the canvas centre (`GlyphPlacement.centred` at
   `CanvasMap.ur3_centre_xy`);
2. `SketchPlanner.plan`; with `job.optimize`, `StrokeOptimizer.optimize` from the planned strokes, whose result is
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
   `placement`, `sketch_settings`, `optimizer_settings`, `blurred_scores`, `replay_scores` are added to the episode
   (`docs/ur3_generator.md` → Pencil sketch episodes).

`SketchBox(cell, pencil, placement)`: the window of the paper raster (the `GraphiteCanvas` grid over the paper, the grid
of `arrays/paper_tone`) between the rounded raster coordinates of the box corners, raster rows 788–1588 and columns
440–1240 for the 10 cm box at the canvas centre; `resample(darkness)` is the target bilinear at the window's pixel
centres (nearest beyond the outer target pixel centres), clipped to [0, 1]. These are the crop and the resampling of the
planner and optimiser measurements above: the replay scores (MAE, r, SSIM at 2 / 4 / 8 mm) and rows of the 24 targets at
the defaults equal the records of the planner measurements (`runs/sketch/phase4/default/records.jsonl`) exactly, 216 of
216 values, and those of the optimised strokes at 300 and 450 strokes the records of Stroke optimiser → Measurements
(`runs/sketch/phase5/final/records.jsonl`), 432 of 432.

### `scripts/write_sketches.py`

One run is one planner setting and one pencil; its jobs are the targets of `--target-set` (`--targets` selects names)
times the optimisation choices `--optimize off`, `on` or `off,on`. The planner setting is `SketchSettings.default()`
with the first `--levels` thresholds and the layers of those levels, every layer spacing `--layer-spacing`, the budget
`--max-strokes`, `--max-mark-diameter` and the row spacing `--spacing`; the pencil is `configs/pencil.json` with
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

`sketch_episode_video.py <canonical.h5> <episode> <title> <subtitle> <out.mp4> [--every 10] [--sigma 0.002]`: cam_high
(640 × 360) and the wrist camera (480 × 360) on the left; on the right a 2 × 2 grid of 340 px panels of the drawing
box: the drawing rebuilt row by row with the episode's own `PencilInk` (the file's pencil) from `obs/pen_tip_world`
(row t ≥ 1 updates with the tip after step t − 1, so frame t shows what the cameras show), the target, and both
blurred at `--sigma`, with the live blurred MAE and correlation; a circle marks the tip (red below the paper top,
blue above). One frame per `--every` rows at 40 fps (20× at `--every 10`), the last frame held 4 s and saved as
`<out>.last.png`. At the end it prints the pixels where the rebuilt `paper_tone` differs from `arrays/paper_tone` and
the largest difference between the rebuilt box scores and the stored `blurred_scores`.

## Episode measurements

### Settings grid

Code at the commit of this section, `.venv`, CPU only. The 24 targets `still_life_v1` in a 10 cm box at the canvas
centre, `write_sketches.py --replay-only` (ideal-tracking replay), one process per configuration, 16 processes at a
time with `OMP_NUM_THREADS=1` (32 threads; load average up to 25 with these processes and one arm episode); the 48
processes (36 rule-based configurations, 3 optimised configurations in 4 chunks of 6 targets) took 699 s. Raw output:
`runs/sketch/phase6/grid/<configuration>/` (gitignored), tables `runs/sketch/phase6/grid_tables.md`.

Dimensions: tone levels 6 (the first six thresholds and layers of the defaults: 45°, 135°, 0°, 90°, 22.5°, 112.5°,
darkest design level 0.616) or 8 (the defaults); stroke budget 300, 450, 600; mark diameter 2 `tip_radius` = 0.5, 0.6
or 0.8 mm (`tip_radius` 0.25 / 0.30 / 0.40 mm; on the 0.125 mm raster a straight line is 4–5, 4–5 and 6–7 px wide;
every layer spacing and the minimum gap 2 × mark = 1.0, 1.2, 1.6 mm; `max_mark_diameter` 0.625, 0.625, 0.8 mm); row
sample spacing 1 or 2 mm; and the optimiser at 8 levels, 0.6 mm, 1 mm for the three budgets. Everything else is
`SketchSettings.default()` and `OptimizerSettings.default()`. Means over the 24 targets; target mean darkness 0.433.

Rule-based, 1 mm sample spacing:

| Levels | Budget | Mark (mm) | Strokes | Spacing scale | Rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 | Light-ink share | Outside share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 300 | 0.5 | 293.0 | 3.25 | 14,709 | 0.406 | 0.180 | 0.252 / 0.252 / 0.252 | 0.946 / 0.963 / 0.972 | 0.690 | 0.0029 | 0.0087 |
| 6 | 300 | 0.6 | 291.2 | 2.72 | 14,620 | 0.465 | 0.188 | 0.245 / 0.245 / 0.245 | 0.946 / 0.962 / 0.971 | 0.710 | 0.0030 | 0.0080 |
| 6 | 300 | 0.8 | 293.5 | 2.03 | 14,669 | 0.570 | 0.199 | 0.233 / 0.233 / 0.233 | 0.947 / 0.963 / 0.971 | 0.738 | 0.0029 | 0.0066 |
| 6 | 450 | 0.5 | 439.7 | 2.14 | 21,831 | 0.545 | 0.256 | 0.177 / 0.177 / 0.177 | 0.953 / 0.962 / 0.968 | 0.852 | 0.0026 | 0.0082 |
| 6 | 450 | 0.6 | 435.2 | 1.79 | 21,595 | 0.610 | 0.265 | 0.168 / 0.167 / 0.167 | 0.952 / 0.962 / 0.968 | 0.867 | 0.0026 | 0.0074 |
| 6 | 450 | 0.8 | 421.7 | 1.38 | 20,805 | 0.704 | 0.270 | 0.162 / 0.162 / 0.162 | 0.953 / 0.962 / 0.968 | 0.879 | 0.0025 | 0.0061 |
| 6 | 600 | 0.5 | 577.5 | 1.61 | 28,554 | 0.647 | 0.319 | 0.115 / 0.114 / 0.114 | 0.952 / 0.960 / 0.965 | 0.931 | 0.0026 | 0.0077 |
| 6 | 600 | 0.6 | 560.5 | 1.38 | 27,643 | 0.703 | 0.323 | 0.110 / 0.109 / 0.109 | 0.952 / 0.959 / 0.965 | 0.937 | 0.0025 | 0.0071 |
| 6 | 600 | 0.8 | 479.5 | 1.22 | 23,520 | 0.747 | 0.298 | 0.134 / 0.134 / 0.134 | 0.952 / 0.960 / 0.966 | 0.915 | 0.0026 | 0.0059 |
| 8 | 300 | 0.5 | 293.4 | 3.92 | 13,897 | 0.371 | 0.164 | 0.268 / 0.268 / 0.268 | 0.960 / 0.975 / 0.982 | 0.637 | 0.0028 | 0.0102 |
| 8 | 300 | 0.6 | 293.4 | 3.26 | 13,872 | 0.426 | 0.171 | 0.261 / 0.261 / 0.261 | 0.961 / 0.975 / 0.982 | 0.658 | 0.0026 | 0.0095 |
| 8 | 300 | 0.8 | 294.2 | 2.44 | 13,873 | 0.523 | 0.181 | 0.251 / 0.251 / 0.251 | 0.962 / 0.976 / 0.983 | 0.686 | 0.0026 | 0.0081 |
| 8 | 450 | 0.5 | 440.4 | 2.59 | 20,510 | 0.498 | 0.232 | 0.200 / 0.200 / 0.200 | 0.972 / 0.980 / 0.985 | 0.805 | 0.0025 | 0.0100 |
| **8** | **450** | **0.6** | 441.1 | 2.14 | 20,548 | 0.564 | 0.243 | 0.189 / 0.189 / 0.189 | 0.971 / 0.979 / 0.985 | 0.825 | 0.0024 | 0.0094 |
| 8 | 450 | 0.8 | 431.2 | 1.64 | 19,953 | 0.657 | 0.250 | 0.183 / 0.182 / 0.182 | 0.972 / 0.979 / 0.985 | 0.842 | 0.0025 | 0.0080 |
| 8 | 600 | 0.5 | 584.0 | 1.93 | 27,045 | 0.598 | 0.293 | 0.141 / 0.141 / 0.140 | 0.973 / 0.979 / 0.985 | 0.902 | 0.0025 | 0.0096 |
| 8 | 600 | 0.6 | 573.8 | 1.63 | 26,515 | 0.656 | 0.300 | 0.133 / 0.132 / 0.132 | 0.973 / 0.979 / 0.984 | 0.914 | 0.0025 | 0.0089 |
| 8 | 600 | 0.8 | 538.0 | 1.31 | 24,711 | 0.731 | 0.297 | 0.135 / 0.135 / 0.135 | 0.973 / 0.979 / 0.984 | 0.913 | 0.0024 | 0.0072 |

- No rule-based configuration has a near-coincident pair within the minimum gap; the hatch stroke length median is
  22.4–24.4 mm (p90 75.8–83.0 mm) in every configuration.
- Levels: at equal budget and mark, 6 levels give a darker drawing and a lower MAE (by 0.001–0.026 at 2 mm, means)
  but a lower correlation (r at 2 mm 0.946–0.953 against 0.960–0.973; at 450 strokes and 0.6 mm, 8 levels are higher
  on 19 of the 24 targets, by −0.006 to +0.053). With fewer layers the same budget is spread over fewer directions, so
  the spacing scale is smaller (1.79 against 2.14 at 450 / 0.6 mm); the darkest design level is 0.616 instead of
  0.698.
- Mark diameter: at 300 and 450 strokes a wider mark lowers the MAE by about 0.01 per step (0.200 / 0.189 / 0.183 at
  8 levels and 450) and raises coverage (0.498 / 0.564 / 0.657); the correlation changes by at most 0.002. At 600
  strokes the 0.8 mm mark's minimum gap (1.6 mm) binds: 15 of 24 targets at 8 levels (22 of 24 at 6 levels) stay at
  the smallest spacing scale (1.2155) below the budget (538 strokes used of 600), and the drawing is no darker than at
  0.6 mm.
- Budget: MAE falls almost linearly with the budget (0.261 / 0.189 / 0.133 at 8 levels, 0.6 mm), the correlation stays
  0.961–0.973 at 2 mm, rows grow 13,872 / 20,548 / 26,515.

Sample spacing 2 mm against 1 mm (rule-based, the same 18 configurations; the strokes are the same, only the rows
along them change):

- Rows fall by 31.1–38.1 % per target (8 levels, 450, 0.6 mm: 20,548 → 13,437; air rows unchanged at 2,998).
- The tone is unchanged to within 0.003: the drawn mean is lower at 2 mm by 0.0004–0.0024 (configuration means;
  largest per target 0.0028), the MAE at 2 / 4 / 8 mm higher by +0.0004 to +0.0021, the correlation within ±0.0002.
  The difference is largest for the 0.5 mm mark (+0.0013 to +0.0021 MAE) and smallest for the 0.8 mm mark
  (+0.0004 to +0.0007). At 2 mm per row the 8 ink sub-steps of `PencilInk` are 0.25 mm apart (two raster pixels)
  instead of 0.125 mm; the graphite per sliding length is the same.

Rule-based against optimised (8 levels, 0.6 mm mark, 1 mm sample spacing):

| Budget | Kind | Mean hatch force (N) | Drawn length (m) | Rows | Coverage | Drawn mean | MAE 2 / 4 / 8 | r 2 / 4 / 8 | SSIM 2 | Light-ink share | Outside share | Pairs ≤ 0.6 / ≤ 1.2 mm | Hatch median / p90 (mm) | Optimise (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 300 | rule-based | 8.00 | 9.46 | 13,872 | 0.426 | 0.171 | 0.261 / 0.261 / 0.261 | 0.961 / 0.975 / 0.982 | 0.658 | 0.0026 | 0.0095 | 0 / 0 | 22.7 / 75.9 | |
| 300 | optimised | 15.97 | 15.04 | 22,022 | 0.607 | 0.371 | 0.084 / 0.068 / 0.061 | 0.872 / 0.918 / 0.927 | 0.929 | 0.0050 | 0.2710 | 0 / 0 | 47.5 / 88.7 | 96 |
| 450 | rule-based | 8.00 | 14.22 | 20,548 | 0.564 | 0.243 | 0.189 / 0.189 / 0.189 | 0.971 / 0.979 / 0.985 | 0.825 | 0.0024 | 0.0094 | 0 / 0 | 22.6 / 76.3 | |
| 450 | optimised | 15.76 | 17.33 | 27,345 | 0.647 | 0.405 | 0.049 / 0.035 / 0.028 | 0.948 / 0.977 / 0.987 | 0.964 | 0.0025 | 0.1670 | 0 / 0.5 | 31.6 / 77.7 | 107 |
| 600 | rule-based | 8.00 | 18.44 | 26,515 | 0.656 | 0.300 | 0.133 / 0.132 / 0.132 | 0.973 / 0.979 / 0.984 | 0.914 | 0.0025 | 0.0089 | 0 / 0 | 22.6 / 76.5 | |
| 600 | optimised | 15.43 | 18.66 | 31,474 | 0.664 | 0.418 | 0.034 / 0.023 / 0.016 | 0.964 / 0.985 / 0.994 | 0.974 | 0.0023 | 0.1045 | 0.1 / 1.4 | 23.1 / 71.7 | 107 |

- The rule-based and optimised rows at 300 and 450 strokes equal Stroke optimiser → Measurements.
- Optimised minus rule-based, per target: r at 2 mm −0.167 to −0.004 (mean −0.089) at 300 strokes, −0.064 to +0.007
  (−0.023) at 450, −0.037 to +0.007 (−0.009) at 600; r at 8 mm −0.141 to +0.010 (−0.055), −0.028 to +0.027 (+0.003),
  −0.004 to +0.027 (+0.010).
- Outside share: rule-based 0.006–0.015 per target at 8 levels and 0.6 mm (0.004–0.016 over all 36 rule-based
  configurations: the jittered run ends and the bridged gaps); optimised 0.068–0.345 at 300 strokes, 0.071–0.256 at
  450 and 0.064–0.200 at 600. The highlights (blurred target below 0.15) do not gain ink: light-ink share
  0.0023–0.0025 at 450 and 600 strokes for both kinds. At 450 strokes the largest outside shares are
  `still_life_015` (0.256), `005` (0.241) and `006` (0.222); `still_life_012` has 0.216.
- In the replay images (`runs/sketch/phase6/grid/*/png/`) of `still_life_005` and `012` the optimised drawings at 450
  and 600 strokes cover the lit table with long lines in all eight directions converging on the shadows, and the
  shadows and the box faces become one cross-hatched mass with radial knots; the rule-based drawings at 450 and 600
  keep one parallel layer on the table, the backdrop and shadows as layered cross-hatching and the object outlines
  readable.

Timing (16 processes on 32 threads): rule-based 2.2–4.4 s per target for plan, replay and measures (configuration
means), 55–107 s per configuration of 24 targets; optimised 101–112 s per target, of which the optimiser takes
96–107 s (configuration means; 39 s for one process alone, Stroke optimiser → Measurements).

### Chosen defaults

The defaults stay `SketchSettings.default()` with rule-based strokes (`write_sketches.py --optimize off`):

- 8 levels: the higher correlation at every budget and mark (0.971 / 0.979 / 0.985 against 0.952 / 0.962 / 0.968 for
  6 levels at 450 strokes and 0.6 mm); 6 levels have the lower MAE with a darker drawing and a lower correlation.
- 450 strokes: the budget trades tone for row count at a constant correlation and line character (outside share 0.009 at
  every budget); 600 strokes lower the MAE to 0.133 at 29 % more rows (26,515) and fill the darkest regions to a dense
  mesh with small holes, 450 keeps lines with paper between them in the darkest regions (Measurements → Stroke budget).
- 0.6 mm mark (`tip_radius` 0.3 mm, `configs/pencil.json`): the mark moves the MAE by about 0.01 and the correlation by
  at most 0.002; the 0.8 mm mark covers more of the paper (0.657) and at 600 strokes its 1.6 mm minimum gap stops the
  hatching below the budget.
- 1 mm sample spacing: 2 mm gives the same replay tone (within 0.003) with 31–38 % fewer rows, but on the arm it
  doubles the arm − replay MAE gap (+0.0089 against +0.0049 at 2 mm) and raises the mean tip error from 1.50 to
  2.27 mm (Arm below).
- Rule-based rather than optimised: the optimiser lowers the MAE from 0.189 to 0.049 at 450 strokes (0.034 at 600) by
  darkening the drawing to the target's mean, but it moves 10–27 % of the hatch length (by budget) out of the tone
  region its layer was planned for, lowers the correlation at 2 mm at every budget, and on dark-heavy targets turns the
  lit table into long lines converging on the shadows (ISSUE-045); it also adds 33 % rows at 450 strokes and about 100 s
  of optimisation per target with 16 processes in parallel. The rule-based drawing keeps 99 % of the hatch length in
  its layer's region (outside share 0.009) at the cost of tone (drawn mean 0.243 against 0.433, ISSUE-044).

### Arm

`write_sketches.py` on the pencil rig, one canonical file per episode (`runs/sketch/phase6/scripts/arm_runs.sh`): 8
targets (every third: `still_life_000`, `003`, …, `021`) at the chosen defaults (rule-based), the same targets optimised
at 450 strokes, and the rule-based defaults at 2 mm sample spacing. Two processes at a time (one rule-based, one
optimised; the two videos below rendered beside them for about 15 minutes), load average 4.7–6.5 on 32 threads when
sampled; 486 MiB of GPU memory per process; 1,635 s for the 24 episodes. Every file passes `validate_file`. Raw output:
`runs/sketch/phase6/arm/` (`episodes.jsonl`, `summary.json`, PNGs), tables `runs/sketch/phase6/arm_tables.md`.

Means over the 8 targets (depth error = executed press depth after the step − planned depth of the row, over the rows
with a planned depth; steady rows have a planned depth rate of at most 0.5 mm per row):

| Run | Rows | Replay MAE 2 / 4 / 8 | Arm MAE 2 / 4 / 8 | Arm − replay MAE 2 / 4 / 8 | Replay r 2 / 4 / 8 | Arm r 2 / 4 / 8 | Arm − replay r 2 / 4 / 8 | Drawn mean replay / arm | |Depth error| mean / p95, steady p95 (mm) | Depth error p5 / p95 (mm) | Tip error mean / p95 / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rule-based (defaults) | 20,938 | 0.215 / 0.215 / 0.215 | 0.220 / 0.220 / 0.220 | +0.0049 / +0.0047 / +0.0046 | 0.970 / 0.979 / 0.986 | 0.967 / 0.977 / 0.984 | −0.0035 / −0.0025 / −0.0020 | 0.247 / 0.242 | 0.106 / 0.477, 0.368 | −0.477 / +0.059 | 1.50 / 1.97 / 6.28 |
| optimised | 28,709 | 0.055 / 0.041 / 0.034 | 0.055 / 0.042 / 0.036 | +0.0000 / +0.0005 / +0.0022 | 0.943 / 0.972 / 0.984 | 0.944 / 0.973 / 0.984 | +0.0015 / +0.0004 / +0.0001 | 0.429 / 0.426 | 0.141 / 0.500, 0.313 | −0.500 / +0.431 | 1.54 / 2.01 / 6.28 |
| rule-based, 2 mm spacing | 13,655 | 0.217 / 0.217 / 0.217 | 0.226 / 0.225 / 0.225 | +0.0089 / +0.0086 / +0.0084 | 0.970 / 0.979 / 0.986 | 0.961 / 0.973 / 0.982 | −0.0087 / −0.0060 / −0.0043 | 0.246 / 0.236 | 0.179 / 0.522, 0.483 | −0.522 / +0.214 | 2.27 / 3.03 / 6.28 |

| Run | Arm run (s) | Steps/s | Episode wall time (s) | File (GB) | Bytes per row | Peak RSS (GiB) |
|---|---|---|---|---|---|---|
| rule-based (defaults) | 90–120 | 178–223 | 102–133 | 0.86–1.07 | 46,923 | 7.9–9.8 |
| optimised | 112–163 | 184–272 | 176–232 (optimiser 39–52 s) | 1.24–1.46 | 47,503 | 11.4–13.5 |
| rule-based, 2 mm spacing | 49–73 | 189–250 | 57–82 | 0.58–0.68 | 47,058 | 5.7–6.7 |

Per target (MAE and r at 2 / 8 mm; depth error p5 / p95; tip error mean / p95):

| Target | Run | Rows | Replay MAE | Arm MAE | Replay r | Arm r | Depth error (mm) | Tip error (mm) | Arm run (s) | File (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 000 | optimised | 28,296 | 0.031 / 0.016 | 0.031 / 0.018 | 0.933 / 0.985 | 0.937 / 0.986 | -0.50 / +0.44 | 1.52 / 1.77 | 141 | 1.31 |
| 000 | rule-based | 23,106 | 0.163 / 0.164 | 0.168 / 0.168 | 0.976 / 0.986 | 0.970 / 0.982 | -0.45 / +0.00 | 1.47 / 1.63 | 111 | 1.06 |
| 000 | rule-based, 2 mm | 14,629 | 0.165 / 0.165 | 0.174 / 0.174 | 0.976 / 0.986 | 0.961 / 0.977 | -0.49 / +0.21 | 2.30 / 3.03 | 66 | 0.67 |
| 003 | optimised | 26,885 | 0.025 / 0.011 | 0.025 / 0.013 | 0.960 / 0.996 | 0.962 / 0.996 | -0.50 / +0.45 | 1.51 / 1.85 | 141 | 1.26 |
| 003 | rule-based | 21,365 | 0.155 / 0.155 | 0.160 / 0.160 | 0.975 / 0.981 | 0.967 / 0.973 | -0.48 / +0.01 | 1.49 / 1.89 | 96 | 0.99 |
| 003 | rule-based, 2 mm | 13,854 | 0.157 / 0.157 | 0.166 / 0.166 | 0.975 / 0.981 | 0.958 / 0.966 | -0.50 / +0.21 | 2.26 / 3.03 | 60 | 0.64 |
| 006 | optimised | 29,618 | 0.047 / 0.027 | 0.047 / 0.029 | 0.943 / 0.991 | 0.943 / 0.990 | -0.50 / +0.41 | 1.55 / 2.13 | 146 | 1.41 |
| 006 | rule-based | 20,598 | 0.233 / 0.232 | 0.237 / 0.237 | 0.956 / 0.984 | 0.950 / 0.982 | -0.48 / +0.01 | 1.51 / 2.08 | 109 | 0.97 |
| 006 | rule-based, 2 mm | 13,465 | 0.234 / 0.234 | 0.243 / 0.242 | 0.956 / 0.984 | 0.944 / 0.981 | -0.50 / +0.21 | 2.27 / 3.03 | 60 | 0.64 |
| 009 | optimised | 29,979 | 0.104 / 0.073 | 0.104 / 0.075 | 0.922 / 0.972 | 0.923 / 0.972 | -0.50 / +0.42 | 1.55 / 2.14 | 163 | 1.43 |
| 009 | rule-based | 21,028 | 0.273 / 0.273 | 0.278 / 0.278 | 0.987 / 0.998 | 0.984 / 0.996 | -0.48 / +0.01 | 1.53 / 2.09 | 95 | 0.99 |
| 009 | rule-based, 2 mm | 13,788 | 0.275 / 0.275 | 0.284 / 0.284 | 0.987 / 0.998 | 0.980 / 0.995 | -0.50 / +0.21 | 2.29 / 3.03 | 73 | 0.65 |
| 012 | optimised | 25,666 | 0.074 / 0.047 | 0.073 / 0.049 | 0.970 / 0.993 | 0.972 / 0.994 | -0.50 / +0.45 | 1.56 / 2.14 | 125 | 1.24 |
| 012 | rule-based | 18,042 | 0.207 / 0.207 | 0.212 / 0.212 | 0.990 / 0.995 | 0.990 / 0.996 | -0.49 / +0.21 | 1.51 / 2.09 | 91 | 0.86 |
| 012 | rule-based, 2 mm | 12,235 | 0.209 / 0.208 | 0.217 / 0.216 | 0.990 / 0.995 | 0.989 / 0.996 | -0.66 / +0.23 | 2.18 / 3.03 | 49 | 0.58 |
| 015 | optimised | 30,135 | 0.083 / 0.057 | 0.083 / 0.060 | 0.905 / 0.952 | 0.905 / 0.953 | -0.50 / +0.42 | 1.59 / 2.14 | 155 | 1.44 |
| 015 | rule-based | 19,310 | 0.287 / 0.286 | 0.292 / 0.291 | 0.960 / 0.981 | 0.958 / 0.980 | -0.49 / +0.21 | 1.52 / 2.09 | 90 | 0.91 |
| 015 | rule-based, 2 mm | 12,946 | 0.288 / 0.288 | 0.298 / 0.297 | 0.959 / 0.980 | 0.953 / 0.979 | -0.54 / +0.22 | 2.23 / 3.03 | 56 | 0.61 |
| 018 | optimised | 28,631 | 0.033 / 0.016 | 0.033 / 0.018 | 0.974 / 0.998 | 0.976 / 0.998 | -0.50 / +0.45 | 1.54 / 2.13 | 141 | 1.37 |
| 018 | rule-based | 21,424 | 0.186 / 0.185 | 0.190 / 0.190 | 0.974 / 0.995 | 0.973 / 0.994 | -0.48 / +0.01 | 1.50 / 2.00 | 120 | 1.01 |
| 018 | rule-based, 2 mm | 13,928 | 0.187 / 0.187 | 0.195 / 0.195 | 0.974 / 0.995 | 0.970 / 0.994 | -0.50 / +0.21 | 2.27 / 3.03 | 65 | 0.66 |
| 021 | optimised | 30,461 | 0.043 / 0.027 | 0.044 / 0.029 | 0.936 / 0.983 | 0.937 / 0.983 | -0.50 / +0.41 | 1.52 / 1.77 | 112 | 1.46 |
| 021 | rule-based | 22,635 | 0.218 / 0.218 | 0.223 / 0.223 | 0.944 / 0.972 | 0.942 / 0.971 | -0.46 / +0.00 | 1.50 / 1.86 | 103 | 1.07 |
| 021 | rule-based, 2 mm | 14,398 | 0.220 / 0.220 | 0.229 / 0.228 | 0.944 / 0.972 | 0.937 / 0.970 | -0.49 / +0.21 | 2.32 / 3.03 | 60 | 0.68 |

- No episode has IK non-convergence, arm contacts, joint- or tip-speed violations, or elbow or wrist-axis band entries;
  the largest joint speed is 0.531 rad/s, the largest tip speed 0.089 m/s, the smallest elbow bend 92.6° and the
  smallest wrist axis distance 0.174 m.
- Rule-based: the arm drawing is lighter than the replay by 0.005 on average (drawn mean 0.242 against 0.247), its MAE
  higher by +0.0046 to +0.0051 at 2 mm on every target, its correlation at 2 mm −0.0080 to +0.0004. The arm presses
  shallower than planned in the plunge and rise rows (transition p95 of |error| 0.846 mm, signed p5 −0.477 mm at a
  planned 4 mm); the median over the pressed rows is −0.005 mm.
- Optimised: the arm tone equals the replay tone to within 0.0005 MAE at 2 mm (+0.0017 to +0.0028 at 8 mm) and
  −0.0002 to +0.0039 in correlation at 2 mm; the arm presses deeper than planned on part of the rows (signed p95
  +0.41 to +0.45 mm at the planned 8 mm of the 16 N strokes) and shallower in the plunges (p5 −0.50 mm). The strokes
  are those of the replay runs (outside share 0.181, mean of the 8 targets; `still_life_012`: video below).
- 2 mm sample spacing on the arm: 35 % fewer rows and bytes and 40 % less arm time, but the arm − replay gap doubles
  (MAE +0.0089 against +0.0049, r at 2 mm −0.0087 against −0.0035), the tip error grows (mean 2.27 against 1.50 mm,
  p95 3.03 against 1.97 mm), the steady-row depth error p95 grows from 0.368 to 0.483 mm, and the share of pen-down
  targets on graphite (`EpisodeMetrics.ink_coverage`) falls from 0.986 to 0.889 (smallest of the 8 targets). The
  default stays at 1 mm.
- Bytes: about 47 KB per row; in `still_life_012` (rule-based) the two camera streams are 98.6 % of the episode's
  858 MB (`obs/agentview_rgb` 459 MB, `obs/eye_in_hand_rgb` 387 MB, `arrays/paper_tone` 4.0 MB). The two camera
  images of a row are 0.40 MB uncompressed (180 × 320 and 240 × 320 RGB), held for the whole episode.

Kept: `data/generated/ur3/sketch_phase6/still_life_012_rule.canonical.h5` (0.86 GB) and
`still_life_012_opt.canonical.h5` (1.24 GB), the episodes of the videos; the other 22 files were deleted after the
measurements.

### Videos

`scripts/sketch_episode_video.py` at `--every 10` (20× speed, 40 fps), `--sigma 0.002`, in `runs/sketch/phase6/video/`:

| Video | Episode | Rows | Frames | Size (MB) | Render (s) | Rebuilt vs stored `paper_tone` | Rebuilt vs stored scores | Last frame: MAE / r at 2 mm |
|---|---|---|---|---|---|---|---|---|
| `still_life_012_rule.mp4` | rule-based defaults | 18,042 | 1,966 | 2.40 | 378 | 0 differing px (275,413 px with graphite) | 0.0 | 0.212 / 0.990 |
| `still_life_012_opt.mp4` | optimised, 450 strokes | 25,666 | 2,728 | 3.68 | 491 | 0 differing px (363,318 px with graphite) | 0.0 | 0.073 / 0.972 |

The render processes peak at 1.0 GB RSS and ran beside the arm runs. In the last frames (`.last.png`) the rule-based
drawing shows the backdrop band as cross-hatching, the lit table as one parallel layer, the box faces and the cast
shadows as layered hatching lighter than the target; the optimised drawing has the target's darkness in the backdrop and
the shadows, while long lines of every direction cross the lit table and converge on the two cast shadows as radial
knots.

## Reproduction

From the repository root (scratch tools, gitignored):

```bash
.venv/bin/python runs/sketch/phase4/scripts/sketch_replay.py --out runs/sketch/phase4/default --workers 6
.venv/bin/python runs/sketch/phase4/scripts/sketch_replay.py --out runs/sketch/phase4/budget_450 \
    --override '{"max_strokes": 450, "angle_jitter_deg": 0.0, "spacing_jitter": 0.0, "length_jitter_m": 0.0}'
.venv/bin/python runs/sketch/phase4/scripts/sketch_tables.py runs/sketch/phase4/default
.venv/bin/python runs/sketch/phase4/scripts/sketch_sheets.py runs/sketch/phase4/default
.venv/bin/python runs/sketch/phase4/scripts/budget_tables.py OUT.md RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/budget_sheets.py OUT_DIR RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/min_gap.py RUN [RUN ...]
.venv/bin/python runs/sketch/phase4/scripts/brush_plan_dump.py {save,compare} NPZ
```

Stroke optimiser (scratch tools in `runs/sketch/phase5/scripts/`, `OMP_NUM_THREADS=1`):

```bash
.venv/bin/python runs/sketch/phase5/scripts/plan_dump.py {save,compare} runs/sketch/phase5/baseline/plans.npz
.venv/bin/python runs/sketch/phase5/scripts/line_calibration.py
.venv/bin/python runs/sketch/phase5/scripts/grid_aliasing.py
.venv/bin/python runs/sketch/phase5/scripts/grad_check.py
.venv/bin/python runs/sketch/phase5/scripts/cap_check.py
runs/sketch/phase5/scripts/trial_grid.sh
.venv/bin/python runs/sketch/phase5/scripts/trial_table.py RUN [RUN ...]
runs/sketch/phase5/scripts/final_runs.sh
.venv/bin/python runs/sketch/phase5/scripts/tables.py runs/sketch/phase5/final [RUN ...] --per-target 450
.venv/bin/python runs/sketch/phase5/scripts/sheets.py runs/sketch/phase5/final OUT_DIR BUDGET TARGET [TARGET ...]
.venv/bin/python runs/sketch/phase5/scripts/plots.py runs/sketch/phase5/final OUT_DIR
.venv/bin/python runs/sketch/phase5/scripts/call_sequence.py
.venv/bin/python runs/sketch/phase5/scripts/profile_iteration.py still_life_003 450 '{}'
```

Episodes (`scripts/`), and the Phase 6 grid and arm runs (scratch tools in `runs/sketch/phase6/scripts/`):

```bash
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --targets still_life_003 --optimize off \
    --run sketch_demo --name demo --obs-dir runs/sketch/demo
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_sketches.py --replay-only --max-strokes 600 \
    --obs-dir runs/sketch/replay_b600
.venv/bin/python runs/sketch/phase6/scripts/grid_commands.py > runs/sketch/phase6/grid.cmds
xargs -P 16 -I{} sh -c "{}" < runs/sketch/phase6/grid.cmds
.venv/bin/python runs/sketch/phase6/scripts/grid_tables.py runs/sketch/phase6/grid
runs/sketch/phase6/scripts/arm_runs.sh
.venv/bin/python runs/sketch/phase6/scripts/arm_tables.py runs/sketch/phase6/arm
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py \
    data/generated/ur3/sketch_phase6/still_life_012_rule.canonical.h5 ep_0 TITLE SUBTITLE OUT.mp4
```
