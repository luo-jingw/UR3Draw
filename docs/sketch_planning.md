# Sketch Planning

Pencil sketches of a target image on the UR3 (targets: `docs/sketch_targets.md`; pencil: `docs/ur3_pencil.md`). The
default planner, the loop planner (section Loop planner), sketches the target's subject: contours first, then k steps
that each compare the drawing so far with a goal and hatch where it is still lighter, then a backdrop of lines along
the subject's outline. The row builder (section Row builder) turns strokes into one tool-tip target per control
step; the episode factory and the scripts (section Episodes) run plan, rows, replay and the arm episode and store
the target and the scores with the episode.

The level planner (`SketchPlanner`: absolute tone levels, one layer per level, planned at once) and its stroke
optimiser (`StrokeOptimizer`) share these interfaces (`StrokePlanner`, `SketchStroke`, `SketchTargetBuilder`); they
are not developed further and are described, with their measurements, in `docs/sketch_level_planner.md`. The loop
planner uses their contours (`ContourLines`) and direction zones (`HatchDirections`), described there under Planner.

Files: `ur3_draw/sketch_planning/contour_lines.py` (`ContourLines`), `hatching.py` (`Hatching`, `HatchLayer`),
`stroke_order.py` (`StrokeOrder`), `sketch_planner.py` (`SketchSettings`, `SketchStroke`, `SketchStrokes`,
`SketchPlanner`), `sketch_target_builder.py` (`SketchTargetBuilder`, `SketchPlan`),
`stroke_optimizer.py` (`OptimizerSettings`, `StrokeOptimizer`, `OptimizedStrokes`), `sketch_episode.py` (`SketchJob`,
`SketchEpisode`, `SketchBox`, `SketchEpisodeFactory`), the loop planner's files (section Loop planner), `__init__.py`
(exports); `ur3_draw/brush_planning/plan_replay.py` (`RowPlan`, `PlanInkReplay`); `scripts/write_sketches.py`,
`scripts/sketch_episode_video.py`, `scripts/segment_subjects.py`.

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

## Row builder

`SketchTargetBuilder(canvas, pencil, motion, force).build(strokes)`, per stroke in the UR3 painter frame with the
press depth of segment j d_j = `pencil.depth_for(F_j)`, F_j the stroke's own force of that segment
(`SketchStroke.forces`, one per segment) or, when they are None, the builder's `force` (2 mm at 8 N with the
4,000 N/m holder):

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

## Loop planner

`LoopPlanner(settings, pencil, cell).plan(target, placement)` (`loop_planner.py`, `LoopSettings`) sketches a target's
subject (`TargetImage.subject`, `docs/sketch_targets.md` → Subjects) in k steps that each look at the drawing so far
and hatch where it is still lighter than a goal, coarse to fine, then hatches a backdrop around the subject. It is the
default planner of `scripts/write_sketches.py` (`--planner loop`); the level planner of the sections above is
`--planner level`. A target without a subject raises `ValueError`.

Files: `ur3_draw/sketch_planning/tone_goal.py` (`ToneGoalSettings`, `ToneGoal`), `pencil_layer.py` (`PencilLayer`),
`loop_schedule.py` (`LoopStep`, `LoopSchedule`), `guided_filter.py` (`GuidedFilter`), `region_mask.py`
(`RegionMask`), `force_regions.py` (`ForceRegions`, `StepRegions`), `force_rule.py` (`ForceRule`), `region_lines.py` (`RegionLines`, `RegionLine`),
`backdrop_hatching.py` (`BackdropSettings`, `BackdropHatching`), `layer_count.py` (`LayerCount`, `LayerScores`),
`loop_planner.py` (`LoopSettings`, `LoopPlanner`), `stroke_planner.py` (`StrokePlanner`); metrics
`draw_metrics/tone_overlap.py` and `dark_detail.py` (`docs/blurred_tone.md` → Normalised overlap and dark detail).

### Flow

1. Ceiling: top = the darkness of `dark_layers` (4) layers of the calibration pencil at the largest band force laid
   at the spacings of the first four steps (`PencilLayer.stacked`) / the goal's base gain 0.85, so that the goal's
   flat darkest areas take four layers: 0.4264 / 0.85 = 0.5016 with today's pencil at 6 N, 0.5748 / 0.85 = 0.6762
   with the JIS-fitted HB at 2.4 N (→ Pencil calibration).
2. Goal (`ToneGoal.goal`, 0 outside the subject): the whole image mapped to [0, 1] by its 0.5th and 99.5th
   percentiles (W); the subject's own curve S, its darkness mapped through its 15th / 50th / 95th percentiles to
   0 / 0.3 / 1; M = clip(G * W + 1.8 (S − G * S), 0, 1), G a 4 mm Gaussian: the whole image's grey levels at the
   scale of 4 mm (a dark coat stays dark) plus the subject's own contrast below it (folds, features). Then the
   detail step: M compressed pointwise by 0.85, plus its detail (M − guided-filter base, radius 3 mm, eps 0.05)
   amplified by up to 2 more where the base is dark, the extra gain fading as exp(−(detail / 0.06)²) so that strong
   edges are not amplified (→ Goal halos); times top; blurred 0.25 mm.
3. Contours: XDoG line map (`epsilon` −0.005; the level planner's −0.01 drops the nose, the lips and strands of
   hair) of the whole remapped target, traced and simplified as `ContourLines`; the pieces within 1 mm of the
   subject and at least `min_contour_length` long are kept, simplified again at the contour tolerance (0.5 mm) and
   drawn first at the contour force (8 N with today's pencil); direction zones (`HatchDirections`) from them.
4. k steps (`LoopSchedule.geometric`): scale from 3 to 0.6 mm (geometric), line spacing from 1.2 to 0.84 mm
   (linear; the mark is 0.625 mm wide), one direction per step (zone angle + 0, 25, −25, 12.5, −12.5, 20, −20, 6
   degrees, cycled), offsets in golden-ratio steps. Each step, the same procedure:
   a. the drawing so far from the planner's `DrawingSource` (`drawing_source.py`), which is handed the rows of each new
      group of strokes and returns the darkness on the target's grid. `ReplaySource` replays the rows on a
      `PencilInk` of its own with ideal tracking (the pencil deposits only while pressed, so this equals replaying all
      strokes: 0 differing raster pixels on the targets below); the plans of still_life_012, camera and
      gemini_capsule through `ReplaySource` equal those of the planner before the source boundary (level, optimised
      and loop rows identical, `plan_snapshot.py`);
   b. `ForceRegions`: goal and drawing smoothed at the step's scale by a guided filter whose guide is the goal
      (`GuidedFilter`, eps 0.0025): each side of a goal edge is averaged only with itself. A Gaussian of the drawing
      alone made the contour lines and shadows count as tone on the light side, which stayed light (white halos of
      2–3 mm around the still-life objects); a Gaussian of both made the light side near an edge count as lacking
      tone, which was then drawn dark (the Vermeer target's light tones, goal < 0.1, drawn at 0.25). The step's region
      is where the lightest layer (the lightest band force, 2.5 N with today's pencil, at the step's spacing) brings
      the drawing closer than 0.03 to the smoothed goal (saturation taken into account, `PencilLayer.darkness`),
      opened at scale / 2 and closed at scale / 4; components below 4 mm² are kept only where the goal is darker than
      its surroundings (detail, not specks). Inside it each pixel takes the band force (2.5, 4 or 6 N with today's
      pencil) whose layer darkness is nearest to the need: one force per area, so dark areas are built from several crossing layers. A force per line, from the line's own mean
      deficit, made neighbouring lines differ (dark-interior r 0.29 → 0.20 on the Vermeer target in the experiments
      of `runs/sketch/archive/steps`).
   c. `RegionLines`: the step's lines on each zone's lattice inside the region; a band border cuts the lattice line
      into pieces without shortening, and the pieces of one straight line are joined again into one stroke whose
      segments keep their bands' forces (the force changes along the stroke, → Joined lines); lines shorter than
      `min_line` (2 mm) are dropped; narrow components get lines along their long axis. No stroke turns.
   d. budget: `max_strokes` (4,000) counts all strokes; when a step's lines exceed what is left, its lines with the
      largest deficit are kept and the loop ends. There is no per-step cap: with caps of 2 × (remaining budget /
      steps left), spacings below 1.2 mm were widened up to 9× (experiments), and with half the steps gated to target
      detail flat dark areas stayed unfilled.
   e. stop rule (`min_gain`, default 0.01, 0 turns it off, → Camera-fed loop → Stop rule): the pixels a group hatched whose
      deficit that group lowered by less than `min_gain` take no lines in later steps.
5. Backdrop (`BackdropHatching`, after the steps, not compared with the goal): the outline of the subject's parts at
   least 3 mm wide (opened with a 3 mm disk; components of at least 1 % of the image) simplified into straight
   edges (0.8 mm tolerance, edges ≥ 2.5 mm); outside each edge, lines parallel to it at offsets 0.6 mm, then gaps
   growing ×1.3 up to 10 mm; each line 0.92 × the previous one's length, the first 1.3 × the edge's length, all
   shortened by up to 15 % and shifted along the edge by up to 10 % of its length (seeded); a line is kept where it
   is outside the subject, at about its own offset from it (so lines of neighbouring edges do not run into each
   other at concave corners) and where the background's tone (`ToneGoal.whole`, at most one layer at the largest
   band force, fading linearly to 0 at 10 mm) is at least half a layer at the lightest; its force follows that tone
   every 1 mm in steps of the backdrop force step (0.5 N with today's pencil), with a vertex only where the force
   changes. Thin parts (a tripod's legs) get no lines of their own, and lines
   stop at them.
6. Order: contours, then step by step, then the backdrop, each group in `StrokeOrder` order from the last stroke
   (greedy nearest neighbour with reversal), shortened by `StrokeOrder.improve` (2-opt with reversal). Against the
   greedy order alone the hops are 11–19 % shorter (still_life_012 1.127 → 0.916 m, Vermeer 3.204 → 2.840 m, camera
   3.756 → 3.243 m; `runs/sketch/consolidate/order_trial.py`) and the rows 0.4–1.3 % fewer, at the same mean tone;
   the level planner keeps the greedy order.
7. Rows (`GlideTargetBuilder`, → Gliding strokes): each stroke extended 1 mm beyond both ends, the pencil landing over
   the first and lifting over the last 1 mm while moving, at most 1 mm of z per row; arc hops between strokes; the
   round pencil's yaw turns with the arm's base.

The plan is deterministic (two plans of each test target are equal). Planning takes 2–4 s per target.

### Defaults

| Setting | Value |
|---|---|
| `goal` | whole-image percentiles 0.5 / 99.5; subject percentiles 15 / 50 / 95 → 0 / 0.3 / 1; mix Gaussian 4 mm, detail factor 1.8; guided radius 3 mm, eps 0.05, base gain 0.85, detail gain up to 3, detail limit 0.06; noise blur 0.25 mm |
| `dark_layers` | 4 (ceiling 0.5016 with today's pencil) |
| `line_map`, `contour_reach` | XDoG `epsilon` −0.005, other values of `LineMapSettings()`; 1 mm |
| `steps`, `scale_max`, `scale_min` | 16, 3 mm, 0.6 mm |
| `spacing_max`, `spacing_min` | 1.2 mm, 0.84 mm |
| `forces`, `contour_force` | 2.5, 4, 6 N; 8 N (today's pencil; `ForceRule.scaled` scales them for another calibration pencil, → Pencil calibration) |
| `margin`, `detail_area`, `detail_delta`, `compare_eps`, `coverage_area` | 0.03, 4 mm², 0.03, 0.0025, 0.5 mm² |
| `min_line` | 2 mm |
| `backdrop` | band 10 mm, parts ≥ 1 % of the image and ≥ 3 mm wide, outline smooth 1.5 px, tolerance 0.8 mm, edges ≥ 2.5 mm, first offset 0.6 mm, gap growth 1.3, shrink 0.92, overhang 0.15, length jitter 0.15, shift jitter 0.1, seed 7, force step 0.5 N (today's pencil) |
| `max_strokes` | 4,000 |
| `motion` | `SketchSettings.default()`'s with 2 mm per row along a stroke and 10 mm per row in the air (→ Arm speed) |
| `glide` | entry and exit 1 mm, strokes extended 1 mm, hop height 0.25 × hop length in [1, 3] mm, z at most 1 mm per row, yaw following the base (`base_offset` −0.11235 m); contours 1 mm per row, held 6 rows where they land and on vertices turning by at least 0.5 rad (→ Contour corners) |
| pencil holder | 4,000 N/m (`configs/pencil.json`, → Holder stiffness) |
| `grades`, `layer_tables`, `calibration`, `sharpen_radius` | () (one pencil), `configs/pencil_layers.json`, None (today's pencil, `LayerTable.reference()`), 0 (no sharpening) (→ Grades, tip wear and stations; → Pencil calibration) |
| `min_gain` | 0.01 (→ Camera-fed loop → Stop rule; 0, the earlier default, turns it off: replay of still_life_012 330 strokes / 4,288 rows at 0, 328 / 4,270 at 0.01) |
| zones, gaps | those of `SketchSettings.default()` |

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

None has IK non-convergence, contacts, speed violations or limit-band entries. Executed − planned depth p5 / median /
p95 over all pressed rows −0.50 to −0.56 / −0.01 to −0.03 / +0.05 to +0.12 mm, over the in-stroke rows
(`write_sketches.py` `in_stroke_depth`) −0.65 to −0.77 / −0.15 to −0.20 / +0.03 to +0.10 mm (ISSUE-046). Arm against
ideal replay (blurred 2 mm, box raster): r 0.9985–0.9991, MAE 0.0028 (still lifes) and 0.0061–0.0063 (Vermeer, camera),
the arm lighter by 0.003–0.006 in mean darkness. The soft IoU and r against the whole target in the summaries (0.18–0.28
soft IoU for the still lifes) measure the white background, not the subject.

Videos (`scripts/sketch_episode_video.py <canonical> ep_0 ... --plain`, `--every` 6 for the still lifes (12×) and 10
for the Vermeer painting (`--original`) and camera (20×); `runs/sketch/consolidate/p6/video/`): 1,593 / 1,606 / 2,025
/ 2,427 frames, 1.3 / 1.3 / 2.6 / 2.8 MB; every rebuild equals the stored `paper_tone` (0 differing pixels). The six
`image_copy_v2` targets at the defaults (replay, `runs/sketch/consolidate/any_image_sheet.py`): Vermeer 670, chelsea
1,023, coffee 552, camera 793, astronaut 1,171, rocket 71 strokes; darkest-area layers 4.0–4.15, except chelsea 3.72
and rocket 1.78 (a white rocket on a dark sky: its subject has almost no dark tone).

### Vertices

The row builder gives every polyline vertex at least one row, so vertices the drawing does not need cost arm time.
Contour pieces were kept at their 0.25 mm clipping samples, backdrop lines had a vertex every 1 mm with continuous
forces, and joined lines a vertex at every piece border; now contour pieces are simplified again, backdrop forces go
in 0.5 N steps with equal neighbours merged, and a joined line has a vertex only where its band changes
(`runs/sketch/consolidate/vertex_count.py`, replay, before → after):

| Target | Vertices | Rows | Strokes | Mean darkness | Mean / largest pixel difference |
|---|---|---|---|---|---|
| still_life_012 | 3,124 → 1,164 | 8,666 → 7,290 | 328 → 329 | 0.0382 → 0.0382 | 0.0011 / 0.29 |
| still_life_002 | 2,841 → 1,149 | 8,588 → 7,435 | 329 → 330 | 0.0412 → 0.0412 | 0.0011 / 0.22 |
| Vermeer (whole) | 5,636 → 2,223 | 18,640 → 16,478 | 670 → 723 | 0.1129 → 0.1128 | 0.0186 / 0.72 |
| camera | 6,012 → 2,465 | 22,661 → 19,355 | 793 → 730 | 0.1279 → 0.1279 | 0.0114 / 0.70 |

The plans stay deterministic; the steps see a slightly different drawing after the simplified contours, so the
paintings' later steps place some lines differently (the larger pixel differences) at the same mean tone. The level
planner's and the optimiser's rows are unchanged (`plan_snapshot.py`). The arm measurements of Subject sketch were
made before this change.

### Arm speed

A row is one 50 ms control step, so rows are arm time. Arm copies of still_life_012 and camera after the vertex
cleanup at five motions (drawing / air / plunge and rise, mm per row; `write_sketches.py --spacing --travel-step
--press-step`, `data/generated/ur3/sketch_speed/`, `runs/sketch/consolidate/speed/`, `speed_table.py`; arm against
replay and against the 1 / 4 / 1 arm copy blurred 2 mm; ink coverage from `EpisodeMetrics`):

| Motion | Rows, still / camera | Arm time at 20 Hz | Tip error mean / p95 | Ink coverage | Depth p5 / median | Arm − replay mean darkness | r against 1 / 4 / 1 |
|---|---|---|---|---|---|---|---|
| 1 / 4 / 1 | 7,290 / 19,355 | 6.1 / 16.1 min | 1.28–1.40 / 2.03–2.28 mm | 0.915 / 0.949 | −0.56 / −0.02 to −0.09 mm | −0.003 / −0.007 | 1 |
| 1 / 10 / 1 | 7,173 / 18,874 | 6.0 / 15.7 min | 1.29–1.43 / 1.98–2.05 mm | 0.920 / 0.953 | −0.56 / −0.02 to −0.09 mm | −0.003 / −0.007 | 1.000 |
| 2 / 10 / 1 | 5,436 / 13,612 | 4.5 / 11.3 min | 1.66–1.93 / 2.83–3.03 mm | 0.859 / 0.894 | −0.65 to −0.71 / −0.12 to −0.21 mm | −0.006 / −0.012 | 0.9994–0.9995 |
| 2 / 10 / 2 | 4,701 / 11,945 | 3.9 / 10.0 min | 1.86–2.15 / 2.89–3.21 mm | 0.832 / 0.879 | −0.97 to −1.04 / −0.15 to −0.24 mm | −0.007 / −0.015 | 0.9975–0.9982 |
| 4 / 10 / 2 | 4,088 / 9,830 | 3.4 / 8.2 min | 2.14–2.57 / 4.64–5.89 mm | 0.793 / 0.842 | −1.05 / −0.26 to −0.35 mm | −0.011 / −0.023 | 0.9931–0.9956 |

No run has IK non-convergence, contacts, speed violations or limit-band entries; the tip reaches 0.20 m/s in the
air at 10 mm per row. Air travel is short between neighbouring strokes, so 10 mm per row saves 2–3 % of the rows at
no measurable cost. Drawing at 2 mm per row saves another 24–28 %; the arm then lags behind the faster strokes (tip
error +0.4–0.5 mm, ink coverage −0.06, the drawing 4–7 % lighter than at 1 mm per row) but the lines stay straight
and continuous (`speed_sheet.png`). A faster plunge and rise (2 mm per row) presses shallower at the stroke ends
(depth p5 about −1.0 mm) and beads the lines; 4 mm per row makes them wave. The loop planner's motion is 2 / 10 / 1
(rows of the four test targets in replay: 5,436 / 5,431 / 12,199 / 13,612 for still_life_012 / 002, Vermeer,
camera); the level planner keeps 1 / 4 / 1. The arm table of Subject sketch was measured at 1 / 4 / 1 before the
vertex cleanup.

Arm copies of the four test targets at the current defaults (`write_sketches.py --run sketch_subject_v2`,
`data/generated/ur3/sketch_subject_v2/`, 1.5 GB; `runs/sketch/consolidate/p8/`):

| Target | Strokes (backdrop) | Rows / arm time | Episode | Peak RSS | Tip error mean / p95 | Ink coverage | In-stroke depth p5 / median | Arm − replay, r |
|---|---|---|---|---|---|---|---|---|
| still_life_002 | 328 (135) | 5,431 / 4.5 min | 15.6 s | 3.4 GiB | 1.71 / 2.94 mm | 0.844 | −0.77 / −0.35 mm | −0.006, 0.996 |
| still_life_012 | 333 (116) | 5,436 / 4.5 min | 15.3 s | 3.5 GiB | 1.66 / 2.83 mm | 0.859 | −0.77 / −0.34 mm | −0.006, 0.997 |
| Vermeer (whole) | 727 (105) | 12,199 / 10.2 min | 34.4 s | 5.9 GiB | 1.81 / 3.00 mm | 0.886 | −0.81 / −0.37 mm | −0.014, 0.996 |
| camera | 728 (150) | 13,612 / 11.3 min | 39.3 s | 6.5 GiB | 1.93 / 3.03 mm | 0.894 | −0.77 / −0.36 mm | −0.012, 0.996 |

None has IK non-convergence, contacts, speed violations or limit-band entries; darkest-area layers 4.01–4.14.
Videos (`--plain`, `--every` 5 for the still lifes, 10×, and 8 for the Vermeer painting and camera, 16×;
`runs/sketch/consolidate/p8/video/`): 1,248 / 1,247 / 1,686 / 1,863 frames, 0.96–2.4 MB, every rebuild equal to the
stored `paper_tone` (0 differing pixels). Replays of the six `image_copy_v2` targets (`any_image_sheet.py`,
`runs/sketch/consolidate/p8/any_image/`): 67–1,174 strokes, 1,102–19,644 rows.

### Gliding strokes

With `SketchTargetBuilder` every stroke stopped for separate vertical moves (travel at 3 mm, descend, approach, plunge,
rise, lift; each at least one row): about 10 of the 18.7 rows per stroke of the camera sketch. `GlideTargetBuilder`
lands and lifts in motion and hops along arcs. Landing and lifting inside the planned line (depth tapering over its
first and last 1.5 mm) left every line lighter at its ends, and the loop planner added lines to make up for it (camera
728 → 1,330 strokes, mean darkness 0.1279 → 0.1199 in replay); with the taper on 1 mm extensions outside the line the
planned line keeps its full depth (`runs/sketch/consolidate/glide_trial.py`, `glide/taper_compare.png`; replay rows
here without the vertical limit below):

| Replay, camera | Strokes | Rows | Mean darkness |
|---|---|---|---|
| stationary plunge (`SketchTargetBuilder`) | 728 | 13,612 | 0.1279 |
| taper 1.5 mm inside | 1,330 | 12,445 | 0.1199 |
| taper 0.75 mm inside | 929 | 10,336 | 0.1230 |
| taper 0.5 / 1 / 1.5 mm outside | 739 / 731 / 726 | 9,511 / 9,559 / 9,500 | 0.1277 / 0.1282 / 0.1284 |

A whole landing or lift in one row (2 mm of xy and up to 3 mm of z) and a 0.5 mm hop left the arm on the paper
through the hops: on still_life_002, 911 of 1,024 rows planned in the air were pressed (up to 1.88 mm, against 196
rows up to 0.41 mm with the stationary plunge), and the arm drew hooks joining neighbouring lines
(`runs/sketch/consolidate/glide/arm_stroke_ends.png`; arm copies `data/generated/ur3/sketch_glide/*_glide*` and
`sketch_subject_v3/still_002`, rows 3,735–9,559). The rows now move at most `plunge_step` down and `rise_step` up per
row (1 mm, the vertical speed of the stationary plunge) and hops rise at least 1 mm: 688 of 1,119 air rows are still
touched, up to 0.58 mm, and the hooks are gone. A longer depth lead made it worse (2 rows: up to 1.06 mm; 3 rows:
1.82 mm).

Without a vertical limit, hops that rise straight up in one row, move across and drop straight down in one row
(`runs/sketch/consolidate/stiff/`, `hop_marks.py`: contact while moving during hops, along the stroke's line = a
tail, off it = a hook) give fewer rows but worse drawing and more joint travel, because the arm cannot follow a 4–6 mm
vertical step in one row:

| still_life_012, arm | Rows | Joint travel | Hop contact along / off the line (largest depth) | Ink coverage | Arm − replay |
|---|---|---|---|---|---|
| 1 mm per row in z (default) | 4,686 | 43.0 rad | 0.333 / 0.078 m (0.50 mm) | 0.873 | −0.0042 |
| no limit, hop 1 mm | 4,069 | 43.2 rad | 0.436 / 0.213 m (1.50 mm) | — | — |
| no limit, hop 1 mm, one row held before and after | 4,733 | — | 0.405 / 0.131 m (1.24 mm) | — | — |
| no limit, hop 3 mm | 4,069 | — | 0.074 / 0.107 m (1.02 mm) | — | — |
| no limit, hop 3 mm, one row held before the landing | 4,401 | 52.9 rad | 0.057 / 0.030 m (0.74 mm) | 0.746 | −0.0076 |

On the camera the last variant took 10,977 rows against 11,810 with 152.3 against 133.4 rad of joint travel, ink
coverage 0.831 against 0.919 and the drawing 0.016 against 0.008 lighter than its replay (landings pressed up to
1.22 mm shallow). The 1 mm-per-row limit is the arm's tracking, not a requirement; its cost is the depth the soft
holder needs (→ the holder stiffness below).

With the tool yaw fixed, wrist 3 turned back exactly as far as the base (20.8 rad each over the camera sketch). The
pencil is round, so its yaw may follow the base; the base angle of a vertical tool at painter (x, y) is
atan2(y, x) + asin(d / r) with d the UR3's d4 (fit −0.112 m, residual 0.00014 rad std); with atan2 alone wrist 3 kept
64 % of its travel.

Arm copies at the defaults (`write_sketches.py --run sketch_subject_v5`, `data/generated/ur3/sketch_subject_v5/`,
1.1 GB, logs `runs/sketch/consolidate/p11/`; joint travel = sum of |Δq| over rows,
`runs/sketch/consolidate/joint_travel.py`), after the stationary plunge at the same motion (`sketch_subject_v2`, →
Arm speed) and gliding strokes with the 2,000 N/m holder and greedy order (`sketch_subject_v4`, 1.3 GB):

| Target | Rows: stationary → gliding at 2,000 N/m → defaults / arm time | Joint travel, same three (base, shoulder, elbow, wrist 1, wrist 3 at the defaults) | Tip error mean / p95 | Ink coverage | Arm − replay, r |
|---|---|---|---|---|---|
| still_life_002 | 5,431 → 4,643 → 3,952 / 3.3 min | 62.5 → 45.5 → 38.4 rad (7.7, 13.4, 12.9, 4.4, 0.0) | 1.75 / 2.94 mm | 0.805 | −0.0057, 0.9960 |
| still_life_012 | 5,436 → 4,686 → 3,936 / 3.3 min | 59.8 → 43.0 → 36.0 rad (7.2, 12.3, 11.9, 4.6, 0.0) | 1.69 / 2.85 mm | 0.795 | −0.0059, 0.9966 |
| Vermeer (whole) | 12,199 → 10,187 → 8,877 / 7.4 min | 151.3 → 110.9 → 95.9 rad (17.2, 33.6, 33.2, 11.7, 0.0) | 1.84 / 3.00 mm | 0.838 | −0.0155, 0.9948 |
| camera | 13,612 → 11,810 → 10,303 / 8.6 min | 174.4 → 133.4 → 117.4 rad (19.8, 43.0, 41.8, 12.6, 0.0) | 2.02 / 3.03 mm | 0.863 | −0.0124, 0.9956 |

Against the stationary plunge the defaults take 24–28 % fewer rows and 33–40 % less joint travel; against gliding at
2,000 N/m with the greedy order 13–16 % fewer rows and 12–16 % less joint travel (wrist 1 −40 to −42 %, elbow −10 to
−14 %), for ink coverage 0.795–0.863 against 0.867–0.919 and arm − replay −0.006 to −0.016 against −0.004 to −0.010
(the force a depth error means doubles, → Holder stiffness). Executed − planned depth p5 / median / p95 over pressed
rows −0.39 to −0.44 / −0.05 to −0.11 / +0.08 to +0.09 mm, over in-stroke rows −0.37 to −0.45 / −0.14 to −0.18 / +0.09
to +0.14 mm. Air rows touched while moving (`runs/sketch/consolidate/hop_marks.py`): 0.22–0.63 m along the stroke's
line and 0.06–0.14 m off it, at most 0.41 mm deep. Wrist 2 moves 0.1 rad in every run. No run has IK
non-convergence, contacts, speed violations or limit-band entries; darkest-area layers 4.01–4.10; episodes
12.7–33.5 s, peak RSS 2.8–5.2 GiB. Replays of the six `image_copy_v2` targets
(`runs/sketch/consolidate/p11/any_image/`): 69–1,164 strokes, 774–14,316 rows. The level planner's order is unchanged (`plan_snapshot.py`).

### Contour corners

At 2 mm per row the arm copies rounded the corners of the outlines. The arm lags the rows; where one contour stroke
ends at a corner and the next starts there after a short hop, the arm landed still moving the previous stroke's way
and curved into the new stroke: the largest deviations from the planned path (2.2, 3.2 and 4.5 mm on still_life_012)
were all at the first pressed rows of contour strokes. Sharp vertices inside a contour were cut by 1.1 mm on average.
`GlideSettings.contour_spacing` sets the xy step along contour strokes, and `corner_dwell` holds the row where a
contour lands (at the paper top, no pressure) and the row on each vertex turning by at least `corner_angle` (0.5 rad)
for that many more rows; hatch and backdrop strokes keep the motion's spacing. Arm copies of still_life_012
(`write_sketches.py --contour-spacing --corner-dwell`, `data/generated/ur3/sketch_corners/`; contour off-path = xy
distance of each pressed executed tip of a contour from its stroke's planned polyline, cut = distance from a planned
vertex turning by at least 0.5 rad to the nearest pressed executed tip of its stroke; `runs/sketch/corners/measure.py`,
`table.md`, `crops.png`):

| Setting | Rows | Contour off-path p50 / p95 / max | Corner cut mean / max (14 corners) | Hatch off-path p95 |
|---|---|---|---|---|
| 2 mm per row (before) | 3,936 | 0.10 / 0.72 / 4.45 mm | 1.09 / 1.52 mm | 1.24 mm |
| contours 1 mm per row | 4,112 | 0.03 / 0.38 / 4.44 mm | 0.62 / 0.79 mm | 1.30 mm |
| contours 1 mm per row, hold 3 | 4,196 | 0.01 / 0.31 / 1.21 mm | 0.26 / 0.29 mm | 1.29 mm |
| 2 mm per row, hold 3 | 4,054 | 0.04 / 0.42 / 1.21 mm | 0.46 / 0.56 mm | 1.29 mm |
| contours 1 mm per row, hold 6 (default) | 4,288 | 0.01 / 0.32 / 0.62 mm | 0.06 / 0.06 mm | 1.42 mm |

A slower contour alone leaves the landings; the hold removes them. The defaults add 5–10 % rows in replay at the same
tone (still_life_012 3,936 → 4,288, still_life_002 3,952 → 4,165, Vermeer 8,877 → 9,652, camera 10,303 → 11,322;
replay dark r unchanged to ±0.01; `runs/sketch/corners/replays4/`).

### Grades, tip wear and stations

With `grades` (e.g. HB, 2B, 4B; their layer tables in the file `layer_tables`, relative to the workcell root,
`configs/pencil_layers.json` by default; `docs/ur3_pencil.md` → Grades) each step takes one grade: the grade whose
layer at the middle band force (4 N with today's pencil) at the step's spacing is nearest to the median deficit of the
step's region measured with the calibration table (the held grade when the region is empty); its layer table sets
the step's force bands (`ForceRegions.regions(..., layer)`) at the planner's forces. Contours and backdrop take the
first grade. The goal and its ceiling are those of the calibration table, the plain pencil of the grade set
(→ Pencil calibration). Before a group whose grade differs from the held pencil's the plan visits the tray slot that
holds that grade (`ToolEvent` EXCHANGE); with `sharpen_radius` > 0 it visits the sharpening pad before a group whose
pencil is blunter than that radius (SHARPEN). The planner reads the held pencil and the tray from its drawing source
(`DrawingSource.held()`, `tray()`), whose pencil ink performs the visits from the tip's dwell (`docs/ur3_pencil.md`
→ Tip wear and stations). A visit is rows of `GlideTargetBuilder`: up 10 mm above the higher of the tip and the
station, across, down onto the station, `dwell_rows` + 3 rows there, up again. `write_sketches.py --grades HB,2B,4B
--wear on --sharpen-radius 0.00045` sets the pencil setup (the first grade held, the tray and pad of
`configs/stations.json`) and the planner together; `--grade-set reference` takes the grades from
`configs/pencil_grades_reference.json`, the layer tables from `configs/pencil_layers_reference.json` and the
calibration from its HB (the reference grade set, `docs/ur3_pencil.md` → Grades → Reference grade set; → Pencil
calibration). With no grades and no sharpening the plans equal
those before grades existed (still_life_012, camera, gemini_capsule: level, optimised and loop rows identical, `plan_snapshot.py`).

The ideal-tracking replay (`PlanInkReplay.tips_world`, used by `ReplaySource` and by the episode's replay) places
rows with a planned depth at paper top − depth and air rows at their commanded height, at least the paper top, so the
replay's tip reaches the stations. Replays of still_life_012 at the current defaults (`runs/realism/round1/replay_fix/`;
first pass, not tuned):

| Setting | Strokes | Rows | Exchanges | Sharpenings | Strokes HB / 2B / 4B | Darkest-area layers | Replay dark r |
|---|---|---|---|---|---|---|---|
| default | 330 | 4,288 | 0 | 0 | — | 4.02 | 0.704 |
| grades HB, 2B, 4B | 298 | 3,904 | 2 | 0 | 200 / 0 / 98 | 3.01 | 0.774 |
| grades, wear, sharpen above 0.45 mm | 277 | 3,667 | 2 | 0 | 182 / 0 / 95 | 2.32 | 0.767 |
| the same, Archard wear, shortening 2 mm | 285 | 3,814 | 2 | 1 | 191 / 0 / 94 | 2.45 | 0.788 |
| HB only (`--grades HB`), wear, sharpen above 0.45 mm | 329 | 4,475 | 0 | 2 | 329 / 0 / 0 | 4.01 | 0.834 |

The two exchanges take the 4B for the darkest steps and the HB back; no step chose the 2B. In the HB-only replay the
tip reached 0.468 and 0.453 mm before its two sharpenings, and the pencil 129.0 mm after them. Until this change every
replay row lay at paper top − planned depth, air rows at the paper top: the replay never reached a station, kept the
first pencil and its growing radius, and plans repeated exchanges and sharpenings that the replay never performed
(earlier table of this section: 3 exchanges and 11 sharpenings planned, none performed).

A station visit costs about 100 rows: the stations stand 12–20 mm above the paper and the rows move at most 1 mm of z
per row. Worn tips draw wider, lighter lines (the replays look softer).

Arm copy with grades, wear and sharpening (`MUJOCO_GL=egl scripts/write_sketches.py --target-set still_life_v1
--targets still_life_012 --grades HB,2B,4B --wear on --sharpen-radius 0.00045 --run sketch_grades --name
still_012_gws`; `data/generated/ur3/sketch_grades/`, run 44.5 s; figures `runs/sketch/grades_loop/figures.py`:
`compare.png`, `stations_arm.png`), against the default arm copy at 4,000 N/m (→ Holder stiffness):

| Setting | Rows | Station visits completed | Tip error, pressed rows p50 / p95 | Tip error, air rows p95 | Arm against replay (PNG, 2 mm): r, MAE |
|---|---|---|---|---|---|
| default | 3,936 | — | 2.96 / 4.68 mm | 5.8 mm | 0.9966, 0.0060 |
| grades, wear, sharpen above 0.45 mm | 5,653 | 14 of 14 | 2.80 / 4.61 mm | 23.7 mm | 0.9958, 0.0036 |

That arm copy was planned with the replay that never reached a station. The executed tip dwelt at least
`dwell_rows` rows at every planned station (3 exchanges, 11 sharpenings; 14 rows each), so the arm performed visits
the plan had not seen: its second visit to the 4B slot put the HB back in hand, and its pencil was sharpened before
groups the plan read as drawn with a blunt tip. No IK non-convergence, contacts or speed violations. The air-row error comes from the transits to and from the stations: the tip lags the target by up to
25 mm on the 0.15 m moves sideways and catches up during the dwell.

### Pencil calibration

What the loop planner takes from the pencil comes from one layer table, the calibration table
(`LoopSettings.calibration_table`): the table named `calibration` in `layer_tables`, the plain pencil of the grade set,
or `LayerTable.reference()` (today's pencil, the constants of `pencil_layer.py`) when `calibration` is None. It sets

- the ceiling `top` (Flow 1);
- without grades, the band darkness and the saturation of `ForceRegions` and the backdrop's tone limits;
- with grades, the region and the deficit by which a step chooses its grade (a step's bands come from its grade's
  table, the backdrop's from the first grade's);
- the forces, through the force rule.

Force rule (`ForceRule(anchor).scaled(settings, table)`, `force_rule.py`, anchor `LayerTable.reference()`): the forces
of `LoopSettings.default()` (bands 2.5 / 4 / 6 N, contours 8 N, backdrop force step 0.5 N) were chosen for today's
pencil. For the pencil of another table every force is multiplied by one factor s = F / 2.5 N, F the force at which
one layer of that pencil is as dark as one layer of today's pencil at 2.5 N (equal line integral,
`PencilLayer.force_for`), held within the table's forces (1–16 N); each force is rounded to 0.05 N. The lightest band
of a darker pencil thus lays today's lightest layer as far as the table reaches, and every other force keeps its ratio
to it (1 : 1.6 : 2.4, contours 3.2). The JIS-fitted HB is darker at 1 N than today's pencil at 2.5 N (one layer at
1.2 mm: 0.109 against 0.061), so it takes the table's lowest force: s = 0.4, bands 1 / 1.6 / 2.4 N and contours 3.2 N,
the range of the hand forces in `docs/real_references.md` → Pencil (mean 1.1 N, peaks 2.2–3.8 N). With today's table
s is 1 and the rounded forces are today's. `write_sketches.py --force-rule fixed` keeps today's forces with any set.

Grade sets of `write_sketches.py --grade-set` (`GRADE_SETS`; values printed by
`runs/realism/round2/grades/scripts/calibration_table.py`):

| Set | Plain pencil | Grades; layer tables | Calibration | s | Bands; contours; backdrop step | Ceiling |
|---|---|---|---|---|---|---|
| default (the default) | `configs/pencil.json` | `configs/pencil_grades.json`; `configs/pencil_layers.json` | `LayerTable.reference()` | 1 | 2.5, 4, 6 N; 8 N; 0.5 N | 0.5016 |
| reference | `configs/pencil_reference.json` (the reference HB) | `configs/pencil_grades_reference.json`; `configs/pencil_layers_reference.json` | its HB | 0.4 | 1, 1.6, 2.4 N; 3.2 N; 0.2 N | 0.6762 |

One layer at the bands on fresh paper at the first and the last step's spacing, and four layers at the largest band at
the first four steps' spacings (`PencilLayer`, the tables' estimate; for the reference set the estimate is 13–17 %
below the probe at one layer, `docs/ur3_pencil.md` → Grades → Reference grade set → Layer tables of the reference
set):

| Set, pencil | Bands | One layer, 1.2 mm | One layer, 0.84 mm | Four layers | Limit |
|---|---|---|---|---|---|
| default, plain (`LayerTable.reference()`) | 2.5, 4, 6 N | 0.061 / 0.094 / 0.132 | 0.087 / 0.134 / 0.188 | 0.426 | 0.85 |
| default, 2B | 2.5, 4, 6 N | 0.071 / 0.109 / 0.152 | 0.102 / 0.156 / 0.217 | 0.481 | 0.892 |
| default, 4B | 2.5, 4, 6 N | 0.100 / 0.151 / 0.206 | 0.143 / 0.216 / 0.295 | 0.611 | 0.973 |
| reference, plain = HB | 1, 1.6, 2.4 N | 0.109 / 0.154 / 0.202 | 0.156 / 0.220 / 0.289 | 0.575 | 0.85 |
| reference, 2B | 1, 1.6, 2.4 N | 0.173 / 0.226 / 0.277 | 0.247 / 0.323 / 0.396 | 0.702 | 0.892 |
| reference, 4B | 1, 1.6, 2.4 N | 0.325 / 0.361 / 0.388 | 0.465 / 0.515 / 0.554 | 0.856 | 0.973 |

The default set's HB table (`configs/pencil_layers.json`) gives the plain pencil's values within 0.001; the planner
keeps `LayerTable.reference()` for the default set.

The default set plans as before the calibration table existed (2026-11-24, `runs/realism/round2/grades/`): the four test targets
plain, with `--grades HB,2B,4B` and with `--grades HB,2B,4B --wear on --sharpen-radius 0.00045`, replayed at commit
28aeecf and with this code (`runs/realism/round2/grades/scripts/replay_with_plans.py`, which also saves every job's rows): rows
(targets, depths, stroke indices), tool events and segment forces identical, job lines equal without wall times, replay
PNGs byte-identical (`runs/realism/round2/grades/scripts/compare_runs.py`, 12 jobs; the same with `--force-rule fixed` plain and
with grades, wear and sharpening, 8 jobs); `scripts/write_sketches.py --replay-only --target-set still_life_v1 --targets
still_life_012`, with and without `--grade-set default`, gives the job line and the replay PNG (SHA-256 178b8b7e…) of
the same command run in the main checkout at 28aeecf.

Replays of the four test targets with each set (`--target-set still_life_v1 --targets still_life_012,still_life_002`,
`--target-set image_copy_v2 --targets girl_with_a_pearl_earring,camera`; `runs/realism/round2/grades/scripts/run_replays.sh`,
`runs/realism/round2/grades/scripts/replay_table.py`; r: the replay's `BlurredTone` correlation with the target at 2 / 4 / 8 mm;
darkest-area layers: `LayerCount` over the subject's darkest 10 % of the goal). Without grades:

| Target | Set | Strokes | Rows | Darkest-area layers | Replay dark r | Replay r 2 / 4 / 8 mm | Replay mean / target mean |
|---|---|---|---|---|---|---|---|
| still_life_012 | default | 328 | 4,270 | 4.02 | 0.704 | 0.205 / 0.062 / −0.184 | 0.039 / 0.398 |
| still_life_012 | reference | 314 | 3,961 | 4.00 | 0.697 | 0.189 / 0.046 / −0.194 | 0.057 / 0.398 |
| still_life_002 | default | 324 | 4,165 | 4.06 | 0.350 | 0.775 / 0.747 / 0.675 | 0.042 / 0.332 |
| still_life_002 | reference | 317 | 3,957 | 4.02 | 0.491 | 0.754 / 0.728 / 0.660 | 0.061 / 0.332 |
| Vermeer | default | 708 | 9,618 | 4.01 | 0.238 | −0.319 / −0.462 / −0.614 | 0.114 / 0.732 |
| Vermeer | reference | 679 | 8,720 | 3.74 | 0.289 | −0.329 / −0.473 / −0.622 | 0.165 / 0.732 |
| camera | default | 703 | 11,258 | 4.04 | 0.442 | 0.937 / 0.946 / 0.952 | 0.129 / 0.494 |
| camera | reference | 659 | 10,002 | 3.81 | 0.443 | 0.935 / 0.945 / 0.952 | 0.181 / 0.494 |

With `--grades HB,2B,4B --wear on --sharpen-radius 0.00045`:

| Target | Set | Strokes | Rows | Exchanges | Sharpenings | Strokes HB / 2B / 4B | Darkest-area layers | Replay dark r | Replay r 2 / 4 / 8 mm | Replay mean / target mean |
|---|---|---|---|---|---|---|---|---|---|---|
| still_life_012 | default | 282 | 3,799 | 2 | 1 | 188 / 0 / 94 | 2.44 | 0.788 | 0.205 / 0.060 / −0.186 | 0.038 / 0.398 |
| still_life_012 | reference | 251 | 3,179 | 2 | 0 | 208 / 0 / 43 | 1.70 | 0.715 | 0.192 / 0.046 / −0.195 | 0.055 / 0.398 |
| still_life_002 | default | 265 | 3,607 | 2 | 1 | 181 / 0 / 84 | 2.30 | 0.488 | 0.773 / 0.744 / 0.672 | 0.041 / 0.332 |
| still_life_002 | reference | 233 | 2,984 | 2 | 0 | 190 / 0 / 43 | 1.58 | 0.406 | 0.759 / 0.734 / 0.665 | 0.062 / 0.332 |
| Vermeer | default | 559 | 7,961 | 3 | 0 | 340 / 108 / 111 | 2.93 | 0.223 | −0.317 / −0.463 / −0.618 | 0.116 / 0.732 |
| Vermeer | reference | 462 | 6,187 | 2 | 0 | 347 / 0 / 115 | 1.42 | 0.188 | −0.299 / −0.446 / −0.610 | 0.187 / 0.732 |
| camera | default | 603 | 9,518 | 2 | 1 | 522 / 0 / 81 | 3.03 | 0.420 | 0.937 / 0.946 / 0.952 | 0.130 / 0.494 |
| camera | reference | 343 | 5,835 | 2 | 0 | 258 / 0 / 85 | 1.00 | 0.463 | 0.941 / 0.946 / 0.946 | 0.236 / 0.494 |

Means over the four targets (the last rows: the reference set with the force factor set to 0.6 by
`runs/realism/round2/grades/scripts/replay_factor.py`, and with `--force-rule fixed`, s = 1):

| Setting | Set | Dark r | r 2 / 4 / 8 mm | Strokes | Rows | Replay mean ÷ target mean |
|---|---|---|---|---|---|---|
| plain | default | 0.434 | 0.399 / 0.323 / 0.207 | 516 | 7,328 | 0.16 |
| plain | reference | 0.480 | 0.387 / 0.312 / 0.199 | 492 | 6,660 | 0.23 |
| grades, wear, sharpening | default | 0.480 | 0.399 / 0.322 / 0.205 | 427 | 6,221 | 0.16 |
| grades, wear, sharpening | reference | 0.443 | 0.398 / 0.320 / 0.201 | 322 | 4,546 | 0.26 |
| plain | reference, s = 0.6 | 0.491 | 0.389 / 0.313 / 0.200 | 473 | 6,766 | 0.27 |
| plain | reference, s = 1 | 0.486 | 0.391 / 0.314 / 0.201 | 481 | 6,787 | 0.30 |
| grades, wear, sharpening | reference, s = 0.6 | 0.431 | 0.396 / 0.317 / 0.194 | 306 | 4,548 | 0.31 |
| grades, wear, sharpening | reference, s = 1 | 0.427 | 0.396 / 0.320 / 0.203 | 294 | 4,400 | 0.36 |

- Without grades the reference set raises the dark r (0.434 → 0.480) and lowers the blurred r by 0.008–0.012; with
  grades it lowers both (dark r 0.480 → 0.443, r by 0.001–0.003). Over the force factors 0.4, 0.6 and 1 the means
  of the reference set move by at most 0.016 (dark r) and 0.009 (r) and the blurred r stays below the default set's:
  the gap does not come from the forces. Larger factors draw darker (0.27–0.36 of the targets' mean).
- The reference set draws 1.4–1.7 times as dark (mean replay darkness 0.116 against 0.081 without grades, 0.135
  against 0.081 with them), with 2–43 % fewer strokes and 5–39 % fewer rows; the camera with grades needs 343
  strokes instead of 603.
- Without grades the darkest areas take 3.7–4.1 layers with either set, as the ceiling intends. With grades the
  reference set takes 4B for the darkest steps, and one 4B layer reaches the goal there (1.0–1.7 layers against
  2.3–3.0): the reference 4B lays 0.33–0.39 per layer at every band force at 1.2 mm (one pass at 1 N gives a core
  darkness of 0.878 against its limit 0.973, `docs/ur3_pencil.md` → One pass against force), so its lines show as
  near-black stripes. No step of the reference set chose 2B with wear and sharpening.

Default: the default set stays the default of `write_sketches.py`. The reference set does not draw at least as well
in replay: its blurred r is lower on average both without and with grades, and its dark r with grades. It stays
selectable with `--grade-set reference`, with and without `--grades`.

Arm copy with the reference set, grades, wear and sharpening (still_life_012, whose replay with grades is the better of
the two reference settings on both dark r and blurred r; `MUJOCO_GL=egl scripts/write_sketches.py --target-set
still_life_v1 --targets still_life_012 --grade-set reference --grades HB,2B,4B --wear on --sharpen-radius 0.00045 --run
next_grades --name still_012_ref_gws`; `data/generated/ur3/next_grades/` (145 MB), run 19.9 s, 486 MiB of GPU memory,
2.7 GiB peak RSS; `runs/realism/round2/grades/scripts/arm_table.py`, `runs/realism/round2/grades/scripts/station_dwell.py`), beside the
default set's arm copies of `runs/realism/round1/arm/still_012_d0` (no grades, stop rule off) and
`runs/sketch/grades_loop/arm_still_012_gws` (grades, earlier planner, → Grades, tip wear and stations):

| Arm copy | Rows | Signed depth error mean / p5 / p50 (force at 4,000 N/m) | Tip error mean / p95 | Arm against replay (2 mm): r | Mean darkness arm / replay | Arm r 2 mm against the target | Dark r arm / replay |
|---|---|---|---|---|---|---|---|
| reference, grades, wear, sharpening | 3,179 | −0.072 / −0.232 / −0.055 mm (−0.29 / −0.93 / −0.22 N) | 1.80 / 4.06 mm | 0.9914 | 0.0437 / 0.0549 (−20.4 %) | 0.220 | 0.785 / 0.715 |
| default, no grades | 4,288 | −0.129 / −0.395 / −0.092 mm (−0.52 / −1.58 / −0.37 N) | 1.61 / 2.83 mm | 0.9973 | 0.0332 / 0.0389 (−14.5 %) | 0.220 | 0.786 / 0.704 |
| default, grades, wear, sharpening | 5,653 | −0.145 / −0.412 / −0.125 mm (−0.58 / −1.65 / −0.50 N) | 2.54 / 11.18 mm | 0.9958 | 0.0368 / 0.0378 (−2.7 %) | 0.230 | 0.802 / 0.869 |

Both station visits of the plan (4B slot, then the HB slot) were completed (14 rows each, `dwell_rows` 5); no IK
non-convergence, contacts, speed or limit violations. The shallower presses of the lighter forces (0.25–0.8 mm)
leave a smaller depth error in mm, but a larger one against the band forces: the arm draws 20 % lighter than its
replay, against 15 % for the default copy without grades.

### Camera-fed loop

`write_sketches.py --feedback camera` (the default with the loop planner on the arm; `--feedback replay` reads the ideal
replay instead) feeds the loop planner from the arm (`ArmCameraSource`, → Drawing source): each
group of rows runs on the arm as a segment of one episode, the arm moves to the survey pose, and `cam_high` at
1920 × 1080 is read through `PaperView` (`docs/paper_view.md`) and handed to the planner on the target's grid, signed
by default (`--reading signed|clip`, → Reading); the episode written is the one that ran, its replay the ideal replay
of those rows. Each reading is kept with the rig's ink sampled the same way (`FeedbackReading`,
`<index>_<target>_feedback.jsonl` / `.npz`). The backdrop group is handed to the source like the other groups.

Arm copy of still_life_012 at the defaults before Contour corners (`--run sketch_camera --name still_012_camera_v2`,
`runs/sketch/camera_loop/arm_still_012_camera_v2/`), against the replay-fed arm copy (→ Holder stiffness, 4,000 N/m):

| Feedback | Strokes | Rows (survey moves) | Images | Arm mean darkness (ideal replay of its rows) | Arm dark r | Wall / peak GPU / peak RSS |
|---|---|---|---|---|---|---|
| replay | 328 | 3,936 | — | 0.0329 (0.0389) | 0.776 | — |
| camera | 486 | 9,600 (4,276) | 18 | 0.0362 (0.0428) | 0.678 | 30 s / 722 MiB / 4.8 GiB |

Tip error, IK and contacts as with replay feedback (pressed rows mean 1.76 mm, no IK non-convergence or contacts).
With camera feedback the arm runs inside the planning time. The camera reading against the ink (target grid, 512 ×
512): the means equal to 0.0001 at every reading, r 0.80 after the contours and 0.967 at the end, MAE 0.0076; over the
ink's dark pixels (≥ 0.4) the camera reads 0.054–0.15 lighter. The ink blurred by a further Gaussian of 0.6–0.7 mm
matches the reading (r 0.9957, dark bias 0.002 at 0.7 mm): the camera resolves the paper at about 0.6 mm per pixel and
averages lines with their gaps. That blur alone accounts for few of the extra strokes: replay feedback blurred by
0.35 / 0.65 mm plans 336 / 345 strokes against 328 (`runs/sketch/camera_loop/blur_replay.py`). The camera-fed loop
draws darker than the replay-fed arm copy, making up for the arm drawing lighter than its plan, but after the fifth of
16 readings each group raises the mean reading by only about 0.0001 while the planner keeps adding lines (ISSUE-054).
Those groups hatch the darkest areas, where the ink under their lines is already near the goal (median 0.34–0.43
against a goal of 0.42–0.44) and the camera reads it 0.01–0.09 lighter (0.29–0.40); each group adds at most 0.012 of
ink there (median under its lines; steps 4–14, `runs/realism/round1/loop/recorded_regions.py`, which feeds today's planner
the stored readings and re-plans 484 strokes against the copy's 486). Dark r here and below is `DarkDetail`'s
dark-interior r of the arm's tone against the target, the blurred r `BlurredTone`'s at 2 mm, both as `episodes.jsonl`
records them.

#### Sensed copy: force loop, unknown pencil length and paper height

Arm copies of still_life_012:
- Command: `scripts/write_sketches.py --target-set still_life_v1 --targets still_life_012 --grades HB,2B,4B
  --wear on --sharpen-radius 0.00045`, with:
  - `--feedback`;
  - `--force-loop` (`docs/force_sensor.md` → Force loop);
  - `--length-known` (`PencilSetup.length_known`);
  - `--paper-offset` (`Workcell.paper_offset`).
- Raw outputs: `runs/sketch/sensing/<run>/` with `episodes.jsonl`, `summary.json`, and with the loop
  `000_still_life_012_force.npz`. The script is `runs/sketch/sensing/run.sh`; the force loop's rows are summarised
  by `runs/sketch/sensing/force_stats.py`.
- Columns:
  - Feedback rows: the transits to the survey pose and the settling there.
  - Depth error: executed − planned press depth over the pressed rows, at the pencil's real tip.
  - Force error: that depth error × 4 N/mm, the holder's stiffness.
  - Dark r: `DarkDetail` of the arm's tone.

| Run | Strokes | Rows (feedback rows) | Images | Sharpenings | Depth error mean / p5 / p95 (mm) | Force error mean / p5 / p95 (N) | Arm mean darkness | Replay mean darkness | Dark r |
|---|---|---|---|---|---|---|---|---|---|
| A: replay feedback, open loop, length known (the earlier defaults) | 282 | 3,799 (0) | 0 | 1 | −0.136 / −0.409 / +0.089 | −0.54 / −1.64 / +0.35 | 0.0318 | 0.0379 | 0.830 |
| B: camera, open loop, length unknown | 271 | 6,887 (3,060) | 13 | 1 | −0.315 / −1.500 / +0.018 | −1.26 / −6.00 / +0.07 | 0.0266 | 0.0320 | 0.607 |
| C: camera, force loop, length unknown (the defaults) | 346 | 8,674 (4,269) | 18 | 1 | +0.011 / −0.281 / +0.271 | +0.04 / −1.12 / +1.08 | 0.0397 | 0.0341 | 0.758 |
| E: B with the paper 0.3 mm thicker | 256 | 6,922 (3,331) | 14 | 1 | −0.046 / −1.500 / +0.318 | −0.19 / −6.00 / +1.27 | 0.0346 | 0.0407 | 0.138 |
| D: C with the paper 0.3 mm thicker | 351 | 8,718 (4,261) | 18 | 1 | +0.012 / −0.281 / +0.263 | +0.05 / −1.12 / +1.05 | 0.0399 | 0.0452 | 0.730 |

Open loop with the length unknown:
- After the sharpening, the controller still places the pencil at its old length. Rows press up to 1.5 mm less than
  planned (p5), which is up to 6 N less.
- With the paper also 0.3 mm thicker, the presses before the sharpening are deeper and those after shallower. Dark r
  falls to 0.138.

With the force loop:
- Errors: the force error has a mean of 0.04–0.05 N, p5 −1.1 N, p95 +1.1 N, with or without the paper offset. The
  estimate (tared reading's world z) differs from the true normal force by −0.045 N on average and 0.18 N at p95
  over the pressed rows.
- The loop's depth offset ends the copy at +0.24 mm with the paper as assumed and at −0.01 mm with the paper 0.3 mm
  thicker. The offset also absorbs the arm drawing shallower than its rows, −0.136 mm in run A.
- The camera-fed planner draws 28 % more strokes than with the open loop. The arm's mean darkness is 0.040 against
  0.027.

#### Stop rule

`LoopSettings.min_gain` (`write_sketches.py --min-gain`, darkness; default 0.01, 0 turns it off) stops the lines of an
area whose last group barely changed the reading there (`loop_planner.py` step 1f):

1. After a group of step s, the area it hatched: the pixels of step s's region within half the step's spacing of the
   group's lines (`LayerCount.counts`, the strip a line represents in a uniform hatch).
2. At the next reading, the gain `ForceRegions.gain(step, goal, before, after, px_per_m)` = S(after) − S(before), S
   the guided filter of the step's comparison at step s's scale: how much the group lowered step s's deficit.
3. The hatched pixels whose gain is below `min_gain` are stalled. `ForceRegions.regions(..., stalled)` removes the
   stalled pixels from the thresholded region of every later step before its opening, which removes the slivers they
   leave (the closing at scale / 4 may fill a stalled hole narrower than about scale / 2); the grade choice reads the
   same region. The stalled mask belongs to one `LoopPlanner.plan`.

The rule judges only where the group drew: the late groups of the camera-fed copy hatch 33–77 % of their region (the
rest are pieces where no line fits), and the gain on the rest is about 0 (median ≤ 0.0006 at steps 5–14), so a rule
over the whole region would stall areas no line has reached.

The first value, 0.01, comes from the stored readings of the camera-fed copy above (sensor off): per step, the gain
over the area the group hatched, from today's planner fed those readings (`runs/realism/round1/loop/recorded_hatched.py`).
The sensor-on rows are the readings of the sensor-on copy below at `min_gain` 0, read the same way. The sensor-on
readings of this section are clipped to [0, 1] (`--reading clip`, → Reading), which reproduces these copies exactly:

| Readings | Steps | Region hatched | Gain p10 / p50 / p90 | Hatched pixels below 0.01 / 0.02 | Mean gain, camera / ink |
|---|---|---|---|---|---|
| sensor off | 0–3 | 95–99 % | 0.035–0.049 / 0.061–0.103 / 0.080–0.126 | 0–1 % / 1–4 % | 0.059–0.095 / 0.059–0.096 |
| sensor off | 4–14 | 33–77 % | 0.000–0.005 / 0.002–0.009 / 0.006–0.018 | 61–100 % / 97–100 % | 0.002–0.010 / 0.003–0.011 |
| sensor on | 0–3 | 95–99 % | 0.028–0.045 / 0.064–0.095 / 0.084–0.120 | 0–3 % / 3–6 % | 0.061–0.089 / 0.060–0.094 |
| sensor on | 4–14 | 39–77 % | −0.017–0.001 / 0.002–0.021 / 0.021–0.047 | 25–62 % / 47–87 % | 0.006–0.019 / 0.005–0.016 |

Steps 0–3 take the drawing from paper to the goal's dark tones; at 0.01 they keep at least 99 % of their hatched
pixels (sensor off), and every later group's median lies below it. 0.02 is measured beside it.

With the sensor the gain carries two errors. Noise: where no group drew (more than 2 mm from the step's region), the
gain's 5th–95th percentiles are ±0.005–0.007 at the scales of 3–2 mm, ±0.010 at 1.4 mm and ±0.018 at 0.67 mm
(`group_gain.py`). Selection: a region is chosen where the reading before the group was light, partly by that
reading's noise, and the next reading's noise is independent, so the camera's gain over a late area exceeds the
ink's (steps 11–14: 0.016–0.019 against 0.007–0.009). One late group therefore stalls 25–62 % of its hatched pixels
with the sensor against 61–100 % without; an area hatched again by later groups still stalls.

The clipped reading also carries a positive offset: the 0.25 mm sampling blur leaves pixel noise of about 0.03
(blank paper after the contours: 53 % of its pixels read 0, the 90th / 99th percentiles 0.035 / 0.067), so blank
paper reads 0.011 on average and the camera's mean exceeds the ink's by 0.008–0.010 at every reading (→ Reading).

Replay-fed plans (`write_sketches.py --replay-only [--min-gain G]`, `runs/realism/round1/loop/replay_*`, table
`table_replay.py`; steps = strokes − contours − backdrop, darkest-area layers as → Subject sketch):

| Target | `min_gain` | Strokes (steps) | Rows | Darkest-area layers, mean / max | Replay dark r |
|---|---|---|---|---|---|
| still_life_012 | 0 | 330 (197) | 4,288 | 4.02 / 5 | 0.704 |
| | 0.005 | 330 (197) | 4,288 | 4.02 / 5 | 0.704 |
| | 0.01 | 328 (195) | 4,270 | 4.02 / 5 | 0.704 |
| | 0.02 | 322 (189) | 4,246 | 4.02 / 5 | 0.703 |
| camera (`image_copy_v2`) | 0 | 713 (485) | 11,322 | 4.07 / 6 | 0.454 |
| | 0.005 | 713 (485) | 11,320 | 4.07 / 6 | 0.454 |
| | 0.01 | 703 (475) | 11,258 | 4.04 / 5 | 0.442 |
| | 0.02 | 681 (453) | 11,069 | 4.03 / 5 | 0.432 |
| gemini_capsule (`museum_v2`) | 0 | 381 (202) | 5,071 | 3.60 / 6 | −0.030 |
| | 0.01 | 373 (194) | 4,994 | 3.43 / 7 | −0.037 |

At 0.01 the rule takes 2, 10 and 8 strokes from the replay-fed plans. With `min_gain` 0 the plans are those before
the rule: the replay of still_life_012 at the defaults equals `runs/sketch/corners/replay_new_default` (PNG
byte-identical, every field of `episodes.jsonl` but the wall times equal), and the plan snapshots of still_life_012,
camera and gemini_capsule (level, optimised and loop rows) equal those of the code before
(`plan_snapshot.py`, `runs/realism/round1/loop/snapshot/`).

Arm copies with the sensor (`MUJOCO_GL=egl write_sketches.py --target-set <set> --targets <target> --run realism_loop
--name <name>`, camera-fed with `--feedback camera --sensor on --reading clip [--min-gain G]`; episodes
`data/generated/ur3/realism_loop/`, observations `runs/realism/round1/loop/arm_*`, table `table_arm.py`, figure
`compare.png` from `figures.py`: target, replay-fed, camera-fed at 0 and 0.01):

| Target | Feedback, `min_gain` | Strokes (steps) | Rows (survey moves) | Images | Darkest-area layers | Arm mean darkness (ideal replay of its rows) | Arm dark r | Arm blurred r | Wall |
|---|---|---|---|---|---|---|---|---|---|
| still_life_012 | replay | 330 (197) | 4,288 | — | 4.02 / 5 | 0.0332 (0.0389) | 0.786 | 0.220 | 20 s |
| | camera, 0 | 555 (422) | 10,482 (4,280) | 18 | 5.32 / 11 | 0.0371 (0.0440) | 0.626 | 0.220 | 37 s |
| | camera, 0.01 | 440 (307) | 9,544 (4,291) | 18 | 4.88 / 8 | 0.0362 (0.0426) | 0.705 | 0.220 | 35 s |
| | camera, 0.02 | 432 (299) | 8,960 (3,817) | 16 | 4.92 / 7 | 0.0359 (0.0424) | 0.696 | 0.222 | 34 s |
| gemini_capsule | replay | 381 (202) | 5,071 | — | 3.60 / 6 | 0.0417 (0.0494) | −0.088 | −0.238 | 22 s |
| | camera, 0 | 638 (459) | 11,482 (4,275) | 18 | 6.36 / 15 | 0.0477 (0.0566) | −0.109 | −0.250 | 39 s |
| | camera, 0.01 | 421 (242) | 9,815 (4,280) | 18 | 4.17 / 7 | 0.0447 (0.0531) | −0.072 | −0.241 | 35 s |
| | camera, 0.02 | 400 (221) | 9,651 (4,290) | 18 | 3.84 / 5 | 0.0442 (0.0526) | −0.073 | −0.238 | 34 s |

- The rule at 0.01 removes 115 of the 225 strokes the camera-fed still_life_012 adds to the replay-fed copy and 217
  of 257 on gemini_capsule; the darkest areas take 4.88 / 8 and 4.17 / 7 layers instead of 5.32 / 11 and 6.36 / 15
  (replay-fed 4.02 / 5 and 3.60 / 6), and the arm's dark r rises from 0.626 to 0.705 and from −0.109 to −0.072
  (replay-fed 0.786 and −0.088). 0.02 removes 8 and 21 strokes more. Rows fall less: the survey moves (about 240 rows
  per image) stay; with 0.02 two steps of still_life_012 had no lines, so no image.
- The camera-fed copies still draw darker than the replay-fed ones (mean 0.0362 and 0.0447 against 0.0332 and
  0.0417).
- With the sensor and `min_gain` 0, still_life_012 takes 555 strokes against 486 without it (copy above, earlier
  contour rows): the regions of steps 5–14 cover 0.8–1.5 % of the image against 0.6–1.1 %. The signed reading takes
  555 strokes as well (→ Reading).
- Camera against ink at each reading (about the same in every run of a target): still_life_012 MAE 0.016–0.019, r 0.54
  after the contours and 0.94 at the end, dark bias −0.23 … −0.06; gemini_capsule MAE 0.020–0.023, r 0.66 → 0.91,
  dark bias −0.27 … −0.09.
- Tip error over pressed rows 1.37–1.62 mm (mean) in every run; no IK non-convergence or contacts. Peak GPU memory
  486 MiB (replay-fed) and 722 MiB (camera-fed), peak RSS 3.0–3.3 and 4.8–5.8 GiB; wall times are whole runs on an
  otherwise idle RTX 5090.

#### Reading

`ArmCameraSource` hands the planner the camera's darkness on the target's grid, `ArmCameraSource.on_grid`:
`PaperView.darkness` on the box grid blurred by 0.25 mm and sampled bilinearly at the target's pixel centres
(`sample_on_grid`), in one of two forms (`reading`, `write_sketches.py --reading`):

- `signed` (the default): the sample as it is. The photometric map is linear past its end knots (`docs/paper_view.md`
  → Sensor model), so the sensor's noise about blank paper keeps a zero mean and the reading leaves [0, 1] on both
  sides.
- `clip`: the sample clipped to [0, 1]. On blank and lightly drawn paper the clip turns the pixel noise left after the
  0.25 mm blur (about 0.03) into a positive offset.

No consumer of the reading needs it inside [0, 1], and the loop clips it nowhere:

- `ForceRegions.regions`: the comparison S (guided filter) is linear in the reading and the deficit is clipped at 0;
  the need's headroom 1 − S(drawn) / saturation is floored at `MIN_HEADROOM` and exceeds 1 where S(drawn) < 0, by
  2.5 % at one standard deviation of blank paper at the finest scale (0.021 / 0.85). S leaves [0, 1] with ideal
  feedback as well (down to −0.005 at step 0 of still_life_012, `runs/realism/round2/camera/replay_smoothed_range.py`).
- `ForceRegions.gain` (stop rule): S(after − before), linear in the readings. Clipped readings make it smaller where
  the paper is light.
- the grade choice (`LoopPlanner._grade`): the median deficit of the step's region.
- `FeedbackReading`: its means, MAE, r and dark bias are of the reading handed to the planner, and `camera`
  (`_feedback.npz`) stores it as int16 round(255 × reading); the ink is stored as uint8.

Blank paper (`runs/realism/round2/camera/blank_paper.py`: the rig and source as `--feedback camera` builds them, one plan of
air rows, then the blank paper at the survey pose rendered once and passed through the sensor 32 times, seed 4; read
on the 512 × 512 grid of still_life_012's 10 cm box with the flat field). The rows with k > 1 average k consecutive
sensor images, rounded to uint8, before reading, as a camera averaging frames would pass them on (measured here only,
not an option of the source). Box means: windows of the loop's comparison at its finest and coarsest scale (0.6 mm:
7 px, 3 mm: 31 px; the guided filter on a flat goal):

| Reading | k | Readings | Mean (per image) | Pixel std | p1 / p10 / p50 / p90 / p99 | Pixels ≤ 0 | Std of box means, 0.6 / 3 mm |
|---|---|---|---|---|---|---|---|
| signed | 1 | 32 | −0.0002 (−0.0009 … +0.0005) | 0.0286 | −0.069 / −0.037 / +0.0002 / +0.036 / +0.065 | 49.7 % | 0.0210 / 0.0070 |
| clip | 1 | 32 | +0.0113 (+0.0108 … +0.0116) | 0.0164 | 0 / 0 / +0.0002 / +0.036 / +0.065 | 49.7 % | 0.0114 / 0.0037 |
| signed | 2 | 16 | −0.0002 (−0.0008 … +0.0002) | 0.0248 | −0.060 / −0.032 / +0.0002 / +0.031 / +0.056 | 49.7 % | 0.0182 / 0.0060 |
| clip | 2 | 16 | +0.0097 (+0.0094 … +0.0100) | 0.0141 | 0 / 0 / +0.0002 / +0.031 / +0.056 | 49.7 % | 0.0099 / 0.0032 |
| signed | 4 | 8 | −0.0002 (−0.0006 … +0.0002) | 0.0227 | −0.055 / −0.029 / +0.0002 / +0.028 / +0.051 | 49.7 % | 0.0166 / 0.0055 |
| clip | 4 | 8 | +0.0089 (+0.0087 … +0.0091) | 0.0129 | 0 / 0 / +0.0002 / +0.028 / +0.051 | 49.7 % | 0.0090 / 0.0029 |

- The signed reading of blank paper is 0 within 0.001 in every image; clipped, it is +0.011.
- Averaging k images lowers the spread by less than √k: about half of its variance (standard deviation 0.020 of
  0.029 at k = 1) is the flat field's own noise (`configs/paper_view_sensor_flat_1920x1080.png` is one sensor frame
  of blank paper), a pattern that every reading shares. The clipped offset falls only to 0.0097 (k = 2) and 0.0089
  (k = 4), at 188 ms of sensor model per extra image (3.4 s per extra image over the 18 images of a copy; reading an
  image takes 118 ms). The pattern cancels in the stop rule's gain (a difference of two readings) and stays in the
  deficit.

Camera-fed arm copies at the defaults (sensor on, `min_gain` 0.01; sensor seed 4) per reading, against the replay-fed
copies (`runs/realism/round2/camera/arm_*`, `arm_run.sh`, `table_arm.py`; figure `compare.png` from `figures.py`: target,
replay-fed, clipped, signed). Camera − ink: the difference of the means of the reading and of the rig's ink on the
target's grid at each of the 16 readings (`_feedback.jsonl`), range / median over the readings after the first:

| Target | Feedback, `min_gain` | Strokes (steps) | Rows (survey moves) | Darkest-area layers | Arm mean (ideal replay of its rows) | Arm dark r | Arm blurred r | Camera − ink | Camera MAE |
|---|---|---|---|---|---|---|---|---|---|
| still_life_012 | replay, 0.01 | 328 (195) | 4,270 | 4.02 / 5 | 0.0332 (0.0388) | 0.785 | 0.220 | — | — |
| | clip, 0.01 | 440 (307) | 9,544 (4,291) | 4.88 / 8 | 0.0362 (0.0426) | 0.705 | 0.220 | +0.0093 … +0.0101 / +0.0097 | 0.016–0.019 |
| | signed, 0.01 | 456 (323) | 9,649 (4,277) | 4.93 / 7 | 0.0365 (0.0429) | 0.688 | 0.220 | −0.0008 … +0.0005 / −0.0002 | 0.026–0.029 |
| | clip, 0 | 555 (422) | 10,482 (4,280) | 5.32 / 11 | 0.0371 (0.0440) | 0.626 | 0.220 | +0.0093 … +0.0101 / +0.0097 | 0.016–0.019 |
| | signed, 0 | 555 (422) | 10,455 (4,276) | 5.26 / 11 | 0.0374 (0.0441) | 0.649 | 0.219 | −0.0008 … +0.0005 / −0.0002 | 0.026–0.029 |
| gemini_capsule | replay, 0.01 | 373 (194) | 4,994 | 3.43 / 7 | 0.0417 (0.0493) | −0.092 | −0.239 | — | — |
| | clip, 0.01 | 421 (242) | 9,815 (4,280) | 4.17 / 7 | 0.0447 (0.0531) | −0.072 | −0.241 | +0.0085 … +0.0095 / +0.0090 | 0.020–0.023 |
| | signed, 0.01 | 428 (249) | 9,891 (4,283) | 4.13 / 7 | 0.0450 (0.0534) | −0.087 | −0.245 | −0.0008 … +0.0006 / −0.0000 | 0.029–0.032 |

Over sensor seeds 4–7 (seeds 5–7 through `runs/realism/round2/camera/seeded_run.py`, which sets `write_sketches.py`'s
`FEEDBACK_SEED`; `seed_runs.sh`, `table_seeds.py`), defaults otherwise; signed − clip is the difference per seed:

| Target | Reading | Strokes, seeds 4 / 5 / 6 / 7 (mean) | Darkest-area layers (mean) | Arm mean | Arm dark r, seeds 4 / 5 / 6 / 7 (mean) | Arm blurred r (mean) | Camera − ink (median) |
|---|---|---|---|---|---|---|---|
| still_life_012 | clip | 440 / 455 / 446 / 446 (447) | 4.92 | 0.0363 | 0.705 / 0.681 / 0.684 / 0.675 (0.686) | 0.221 | +0.0097 |
| | signed | 456 / 455 / 439 / 447 (449) | 4.97 | 0.0365 | 0.688 / 0.680 / 0.708 / 0.687 (0.691) | 0.221 | −0.0002 |
| | signed − clip | −7 … +16 (+2) | +0.02 … +0.08 | +0.0001 … +0.0003 | −0.016 … +0.024 (+0.005) | −0.002 … 0.000 | |
| gemini_capsule | clip | 421 / 429 / 436 / 435 (430) | 4.20 | 0.0448 | −0.072 / −0.088 / −0.078 / −0.109 (−0.087) | −0.242 | +0.0090 |
| | signed | 428 / 441 / 439 / 441 (437) | 4.23 | 0.0451 | −0.087 / −0.115 / −0.070 / −0.100 (−0.093) | −0.245 | 0.0000 |
| | signed − clip | +3 … +12 (+7) | −0.05 … +0.14 | 0.0000 … +0.0008 | −0.028 … +0.009 (−0.007) | −0.005 … −0.001 | |

Stop-rule gains of the still_life_012 copies at `min_gain` 0 (as → Stop rule, `runs/realism/round2/camera/recorded_gain.py`):

| Reading | Steps | Region hatched | Gain p10 / p50 / p90 | Hatched pixels below 0.01 / 0.02 | Mean gain, camera / ink |
|---|---|---|---|---|---|
| clip | 0–3 | 95–99 % | 0.028–0.045 / 0.064–0.095 / 0.084–0.120 | 0–3 % / 3–6 % | 0.061–0.089 / 0.060–0.094 |
| clip | 4–14 | 39–77 % | −0.016–0.000 / 0.002–0.021 / 0.021–0.047 | 25–62 % / 47–87 % | 0.006–0.019 / 0.005–0.016 |
| signed | 0–3 | 95–99 % | 0.031–0.049 / 0.064–0.100 / 0.084–0.127 | 0–2 % / 3–6 % | 0.061–0.094 / 0.060–0.095 |
| signed | 4–14 | 48–81 % | −0.018–−0.001 / 0.005–0.020 / 0.022–0.047 | 27–63 % / 50–85 % | 0.004–0.019 / 0.005–0.017 |

- The signed reading removes the offset: in every copy and seed its mean equals the ink's within 0.001 at every
  reading (median −0.0003 … +0.0001 per copy), against +0.009–0.010 clipped. Its per-pixel MAE against the ink is
  higher (0.026–0.032 against 0.016–0.023) because the clip sets the negative half of the noise on light pixels to 0;
  the noise is the same.
- Removing the offset does not remove the lines the sensor adds: at `min_gain` 0 still_life_012 takes 555 strokes
  with either reading (486 without the sensor). With either reading a late group's camera gain exceeds the ink's (the
  selection of → Stop rule) and the late regions are as large: the extra lines come from the noise, not from the
  offset.
- With the stop rule the clipped reading lowers the gain on light paper, and the signed one does not: at seed 4 the
  hatched pixels below 0.01 in steps 4–14 are 11–62 % signed against 18–75 % clipped (re-plans from the stored
  readings at `min_gain` 0.01). The copies take about as many strokes: still_life_012 2 more on average over four
  seeds (−7 … +16, inside the seeds' spread of 440–455), gemini_capsule 7 more in every seed (+3 … +12, 1.6 %).
  Arm dark r stays within the seeds' spread (+0.005 and −0.007 on average); blurred r is 0–0.002 lower on
  still_life_012 and 0.001–0.005 lower on gemini_capsule; the darkest areas take 0.03–0.05 more layers.
- Default `signed`: it removes the offset at no cost, the arm copies differ from the clipped reading's by less than
  the seeds' spread on still_life_012 and by 1.6 % of the strokes and 0.003 of blurred r on gemini_capsule, and
  `min_gain` 0.01 was chosen on readings without an offset (sensor off). Averaging images is not needed for the
  offset; it would lower only the image's share of the noise, at 188 ms per extra image.

`--reading clip` reproduces the camera-fed copies of → Stop rule exactly (still_life_012 at `min_gain` 0.01 and 0,
gemini_capsule at 0.01: every line of `_feedback.jsonl`, the stored readings and the arm PNG equal those of
`runs/realism/round1/loop/`). The replay-fed plans do not read the camera: the default replay of still_life_012 equals
`runs/realism/round1/defaults/new_default` (PNG byte-identical, every field of `episodes.jsonl` but the wall times equal).

### Holder stiffness

The pencil holder turns press depth into force (`configs/pencil.json`). At 2,000 N/m the forces 2.5–6 N need
1.25–3 mm of depth, and at 1 mm of z per row most of the gliding rows only press in and out. Arm copies at the
defaults with the holder at 2,000, 4,000 and 6,000 N/m (`write_sketches.py --holder-stiffness`,
`data/generated/ur3/sketch_stiff/*_k*`, `runs/sketch/consolidate/stiff_table.py`, `stiff/stiffness_sheet.png`;
force error = depth error × stiffness):

| Target, stiffness | Rows / arm time | Joint travel | Depth error p5 / median (force error) | Ink coverage | Arm − replay | Arm against 2,000 N/m: r, mean darkness |
|---|---|---|---|---|---|---|
| still_life_012, 2,000 N/m | 4,627 / 3.9 min | 41.3 rad | −0.56 / −0.10 mm (−1.13 / −0.21 N) | 0.873 | −0.0043 | 1, 0 |
| still_life_012, 4,000 N/m | 3,936 / 3.3 min | 36.0 rad | −0.40 / −0.11 mm (−1.61 / −0.43 N) | 0.795 | −0.0059 | 0.9989, −0.0028 |
| still_life_012, 6,000 N/m | 3,855 / 3.2 min | 34.9 rad | −0.34 / −0.09 mm (−2.03 / −0.51 N) | 0.768 | −0.0069 | 0.9977, −0.0041 |
| camera, 2,000 N/m | 11,769 / 9.8 min | 128.4 rad | −0.56 / −0.05 mm (−1.13 / −0.10 N) | 0.917 | −0.0086 | 1, 0 |
| camera, 4,000 N/m | 10,303 / 8.6 min | 117.4 rad | −0.43 / −0.05 mm (−1.73 / −0.21 N) | 0.863 | −0.0124 | 0.9991, −0.0055 |
| camera, 6,000 N/m | 10,029 / 8.4 min | 115.2 rad | −0.38 / −0.05 mm (−2.26 / −0.28 N) | 0.842 | −0.0153 | 0.9972, −0.0089 |

No run has IK non-convergence, contacts, speed violations or limit-band entries; tip error 1.6–2.0 / 2.8–3.0 mm
(mean / p95) at every stiffness. A stiffer holder needs less depth, so fewer rows and less joint travel, but the
arm's depth error (−0.34 to −0.56 mm p5) becomes a larger force error and the drawing lighter. 4,000 N/m takes
12–15 % fewer rows and 9–13 % less joint travel than 2,000 N/m for a drawing 5–8 % lighter; 6,000 N/m saves only 2–3
% more rows at more loss. The holder is 4,000 N/m (`configs/pencil.json`); the level planner's measurements were made
at 2,000 N/m (`docs/sketch_level_planner.md`).

### Whole image against subject

The loop planner of commit 6fdc38e drew the whole image (no subject masks, forces up to 13 N, spacing 1.0 → 0.7 mm,
1 mm per row, stationary plunge). Arm copies of the same targets with that commit (a worktree at 6fdc38e run with
`PYTHONPATH` set to it, `--planner loop`, `data/generated/ur3/sketch_presam/`, 6.7 GB) and at the current defaults
(`sketch_subject_v5`; logs, videos with speed badges in `runs/sketch/consolidate/p11/{launch,rocket,museum}/`):

| Target, version | Strokes | Rows / arm time | Joint travel | Tip error mean | Arm − replay, r | Episode / peak RSS |
|---|---|---|---|---|---|---|
| `launch_v1` apollo_11_launch, whole image | 1,034 | 31,462 / 26.2 min | 276.5 rad | 1.38 mm | −0.0108, 0.9924 | 295 s / 13.2 GiB |
| `launch_v1` apollo_11_launch, subject (plume and rocket, 20 % of the image) | 287 (58 backdrop) | 3,721 / 3.1 min | 39.4 rad | 1.89 mm | −0.0065, 0.9962 | 30 s / 2.8 GiB |
| `museum_v2` gemini_capsule, whole image | 2,221 | 44,431 / 37.0 min | 389.2 rad | 1.33 mm | −0.0232, 0.9950 | 139 s / 18.1 GiB |
| `museum_v2` gemini_capsule, subject (19 % of the image) | 380 (106 backdrop) | 4,176 / 3.5 min | 38.7 rad | 1.65 mm | −0.0091, 0.9960 | 23 s / 2.9 GiB |
| `museum_v1` apollo_capsule, whole image | 2,654 | 51,565 / 43.0 min | 444.1 rad | 1.31 mm | −0.0252, 0.9947 | 161 s / 20.8 GiB |
| `museum_v1` apollo_capsule, subject (23 % of the image) | 424 (129 backdrop) | 4,754 / 4.0 min | 43.9 rad | 1.69 mm | −0.0100, 0.9953 | 27 s / 3.1 GiB |
| `image_copy_v2` rocket, whole image | 1,462 | 34,378 / 28.6 min | — | — | — | — |
| `image_copy_v2` rocket, subject (3 % of the image) | 69 (42 backdrop) | 774 / 0.6 min | — | — | — | — |

No run has IK non-convergence, contacts, speed violations or limit-band entries; every video rebuild equals the
stored `paper_tone`. A dark sky fills the whole-image copies with layered hatching; the subject sketches leave it
white. Drawing the subject takes 9–10 % of the whole-image rows and joint travel on the two museum photographs.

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

Replays of the whole targets at the loop settings of the time (forces up to 13 N, spacing 1.0 → 0.7 mm, ceiling
0.62) with the current goal against the old goal (`runs/sketch/loop/check_loop_planner.py`; deterministic,
incremental feeding equal to a whole replay):

| Target | Strokes, old → current | Rows, old → current | Soft IoU 1 / 2 mm, old → current | Dark r, old → current |
|---|---|---|---|---|
| still_life_012 | 1,370 → 1,338 | 32,461 → 31,494 | 0.908 / 0.898 → 0.926 / 0.889 | 0.437 → 0.479 |
| still_life_002 | 877 → 793 | 21,694 → 20,292 | 0.917 / 0.909 → 0.931 / 0.907 | 0.765 → 0.651 |
| Vermeer (whole) | 2,272 → 1,814 | 47,554 → 41,534 | 0.925 / 0.918 → 0.924 / 0.908 | 0.612 → 0.511 |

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

Arm, still_life_012 at those settings (`write_sketches.py --run sketch_consolidate --name still_012_p3`): 431 strokes,
20,910 rows, episode 71.6 s (87 s wall), peak RSS 9.3 GiB; tip error mean 1.35 mm, p95 1.56 mm; no IK non-convergence,
contacts, speed or limit events; soft IoU replay 0.922 / 0.882, arm 0.911 / 0.877. Executed − planned depth by row
(`runs/sketch/consolidate/depth_at_changes.py`; in-stroke rows: rows at a force change within a stroke and the two rows
after it):

| Rows | Count | p5 / median / p95 |
|---|---|---|
| steady (same planned depth as both neighbours) | 11,521 | −0.27 / −0.01 / +0.01 mm |
| plunge and rise | 862 | −0.35 / −0.19 / +0.45 mm |
| in-stroke force change | 7,054 | −0.63 / −0.18 / +0.39 mm |

At 2,000 N/m the in-stroke median is −0.36 N and the p5 −1.3 N against the planned force (ISSUE-046).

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

`SketchBox(cell, pencil, placement, shape)`: the window of the paper raster (the `GraphiteCanvas` grid over the paper,
the grid of `arrays/paper_tone`) between the rounded raster coordinates of the corners of the target's rectangle inside
the box (`extent`: painter x spans H / max(H, W) of the box side, painter y W / max(H, W)), raster rows 788–1588 and
columns 440–1240 for a square target in the 10 cm box at the canvas centre (800 × 676 for the 512 × 432 Vermeer target
of `image_copy_v2`, 532 × 800 for a 341 × 512 target); `resample(darkness)` is the target bilinear at the window's pixel
centres (nearest beyond the outer target pixel centres), clipped to [0, 1]. These are the crop and the resampling of the
planner and optimiser measurements above: the replay scores (MAE, r, SSIM at 2 / 4 / 8 mm) and rows of the 24 targets at
the defaults equal the records of the planner measurements
(`runs/sketch/archive/deterministic/phase4/default/records.jsonl`) exactly, 240 of 240 values, and those of the
rule-based and optimised strokes at 300 and 450 strokes the records of `docs/sketch_level_planner.md` → Stroke optimiser
→ Measurements (`runs/sketch/archive/deterministic/phase5/final/records.jsonl`), 960 of 960.

### `scripts/write_sketches.py`

`--planner loop` (the default) runs `LoopPlanner` with `LoopSettings.default()` and `--steps`, `--spacing-max`,
`--spacing-min`, `--edge-epsilon`, `--max-strokes` (its default 4,000 when not given), the row spacing
`--spacing` and the stop rule `--min-gain` (0.01 when not given; 0 turns it off), the grade set `--grade-set default|reference`
(plain pencil, grades, layer tables and calibration, → Loop planner → Pencil calibration) and `--force-rule
scaled|fixed`; `--optimize on` needs `--planner level`, and `--planner level` the default set. The options below are
those of `--planner level`. Both log the
soft IoU at 1 and 2 mm, the missing and excess shares and the dark-interior r and gain with the replay and arm tones.

One run is one planner setting and one pencil; its jobs are the targets of `--target-set` (`--targets` selects names)
times the optimisation choices `--optimize off`, `on` or `off,on`. The planner setting is `SketchSettings.default()`
with the first `--levels` thresholds and the layers of those levels, every layer spacing `--layer-spacing`, the budget
`--max-strokes`, `--max-mark-diameter`, the hatch gap spread `--gap-spread`, the layers' turns `--turns`, the direction
zones `--direction-sigma`, `--direction-min-weight`, `--direction-bin`, `--background-deg`, `--min-zone-area` and the
row spacing `--spacing`; the pencil is the grade set's plain pencil with `--tip-radius`; `--command-delay N` runs the arm with
a command delay of N control steps (`docs/ur3_generator.md` → Command delay, default 0). The optimiser is
`OptimizerSettings.default()` with `min_gap` set to the planner's minimum gap and `builder_force` to the planner's
force. Without `--replay-only` the run checks that the GPU has 12,288 + 512 MiB free, builds the pencil `DrawingRig` and
writes `data/generated/ur3/<run>/<name>.canonical.h5`; with it, no arm and no canonical file. Observation files under
`--obs-dir`:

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
  mark diameter (0.6 mm), or within the minimum gap (1.2 mm), of the other (the pairs of
  `docs/sketch_level_planner.md` → Stroke optimiser → Design trials).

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
`still_life_002` of the level planner's arm copies at its defaults (32,264 rows, `--every 20`, 1,775 frames): 284 s
before this (three blurs and an SSIM per frame) and 128 s after, with byte-identical video files (same MD5); the
remaining time is mostly that blur, the panel resizes and the ink rebuild (`runs/sketch/profile/video_after.prof`).

`--plain` drops the blurred row and the live score and shows the drawing and the target (or original) as two 520 px
panels: 79–86 s for the three `sketch_hatchdir4` copies, three processes at once
(`runs/sketch/archive/hatchdir4/video_plain/`).

`--original <image file>` (targets loaded with `ImageFileTarget`): the script loads the file again at the stored
target's side and requires its `darkness_uint8()` to equal `arrays/target_image` (`ValueError` otherwise); the upper
right panel then shows the file's colour pixels in the same centred square crop, labelled "Original", and the lower
right panel the blurred target, labelled "Original in grey, blurred". The panel labels, the live score ("Blurred MAE
… r …", or "Normalised IoU … r …" with `--overlap`), the camera labels and the header's "recorded at 20 Hz, k×
speed" are English; the title and subtitle are drawn as given.

## Reproduction

From the repository root (scratch tools in `runs/sketch/consolidate/` and `runs/sketch/loop/`, gitignored):

```bash
# subject masks (docs/sketch_targets.md → Subjects); the review writes <set>/subject_review.json between the two
.venv/bin/python scripts/segment_subjects.py propose --target-set image_copy_v2
.venv/bin/python scripts/segment_subjects.py apply --target-set image_copy_v2
# replays: determinism, incremental feeding, scores; sheets of the test targets; every image_copy_v2 target
OMP_NUM_THREADS=4 .venv/bin/python runs/sketch/loop/check_loop_planner.py still_life_v1 still_life_012 OUT.png
OMP_NUM_THREADS=4 .venv/bin/python runs/sketch/consolidate/subject_sheet.py --out runs/sketch/consolidate/p4 \
    --variants default,detail15,no_backdrop
OMP_NUM_THREADS=4 .venv/bin/python runs/sketch/consolidate/any_image_sheet.py --out runs/sketch/consolidate/p6/any_image
OMP_NUM_THREADS=4 .venv/bin/python runs/sketch/loop/progression.py image_copy_v2 girl_with_a_pearl_earring OUT.jpg \
    --original data/sketch_sources/vermeer/girl_with_a_pearl_earring.jpg
# rows of the level planner, the optimiser and the loop planner before / after a change
OMP_NUM_THREADS=4 .venv/bin/python runs/sketch/consolidate/plan_snapshot.py still_life_v1 still_life_012 NEW.npz \
    --compare OLD.npz
.venv/bin/python runs/sketch/loop/goal_halo_measure.py
# arm, depth by row class, video
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --run sketch_subject --target-set still_life_v1 \
    --targets still_life_012 --name still_012 --obs-dir runs/sketch/consolidate/p6/arm_still_012
.venv/bin/python runs/sketch/consolidate/depth_at_changes.py data/generated/ur3/sketch_subject/still_012.canonical.h5
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py data/generated/ur3/sketch_subject/still_012.canonical.h5 \
    ep_0 TITLE SUBTITLE OUT.mp4 --every 6 --plain
# stop rule (Camera-fed loop → Stop rule): gains per group from stored readings, replay-fed and arm copies, figure
.venv/bin/python runs/realism/round1/loop/recorded_hatched.py \
    runs/sketch/camera_loop/arm_still_012_camera_v2/000_still_life_012_feedback.npz
.venv/bin/python scripts/write_sketches.py --replay-only --target-set image_copy_v2 --targets camera --min-gain 0.01 \
    --obs-dir runs/realism/round1/loop/replay_camera_g0.01
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --feedback camera --sensor on --reading clip --min-gain 0.01 \
    --target-set still_life_v1 --targets still_life_012 --run realism_loop --name still_012_camera_g0.01 \
    --obs-dir runs/realism/round1/loop/arm_still_012_camera_g0.01
.venv/bin/python runs/realism/round1/loop/table_arm.py runs/realism/round1/loop/arm_*
.venv/bin/python runs/realism/round1/loop/figures.py g0.01 still_012 gemini
# pencil calibration: forces and ceilings per set; replays of the four test targets per set (code root, prefix, set
# options; WHICH="plain g gws" by default) with their rows saved, `base` from a checkout of 28aeecf; plan comparison,
# tables, sheets; arm copy and its tables
.venv/bin/python runs/realism/round2/grades/scripts/calibration_table.py .
runs/realism/round2/grades/scripts/run_replays.sh <checkout of 28aeecf> base
runs/realism/round2/grades/scripts/run_replays.sh $PWD def
runs/realism/round2/grades/scripts/run_replays.sh $PWD ref --grade-set reference
RUNNER=replay_factor.py FORCE_FACTOR=0.6 WHICH="plain gws" runs/realism/round2/grades/scripts/run_replays.sh $PWD ref06 \
    --grade-set reference
.venv/bin/python runs/realism/round2/grades/scripts/compare_runs.py runs/realism/round2/grades/replays/base_gws_img \
    runs/realism/round2/grades/replays/def_gws_img
.venv/bin/python runs/realism/round2/grades/scripts/replay_table.py gws base ref
.venv/bin/python runs/realism/round2/grades/scripts/sheet.py runs/realism/round2/grades/sheet_gws.png gws base ref
MUJOCO_GL=egl .venv/bin/python scripts/write_sketches.py --target-set still_life_v1 --targets still_life_012 \
    --grade-set reference --grades HB,2B,4B --wear on --sharpen-radius 0.00045 --run next_grades \
    --name still_012_ref_gws --obs-dir runs/realism/round2/grades/arm_still_012_ref_gws
.venv/bin/python runs/realism/round2/grades/scripts/arm_table.py runs/realism/round2/grades/arm_still_012_ref_gws \
    runs/realism/round1/arm/still_012_d0 runs/sketch/grades_loop/arm_still_012_gws
.venv/bin/python runs/realism/round2/grades/scripts/station_dwell.py . \
    data/generated/ur3/next_grades/still_012_ref_gws.canonical.h5
# camera reading (Camera-fed loop → Reading; GPU jobs inside the shared lock, code root $CODE, default this checkout):
# blank paper per reading and k; replay range; arm copies per reading; seeds 5-7; stop-rule gains; tables; figure
runs/realism/round2/camera/gpu_run.sh runs/realism/round2/camera/blank_paper.log .venv/bin/python runs/realism/round2/camera/blank_paper.py . \
    runs/realism/round2/camera/blank_paper.json
PYTHONPATH=. .venv/bin/python runs/realism/round2/camera/replay_smoothed_range.py .
runs/realism/round2/camera/arm_run.sh still_012_signed still_life_v1 still_life_012 --feedback camera --reading signed
runs/realism/round2/camera/arm_run.sh still_012_clip still_life_v1 still_life_012 --feedback camera --reading clip
runs/realism/round2/camera/arm_run.sh still_012_replay still_life_v1 still_life_012
runs/realism/round2/camera/seed_runs.sh still_012 still_life_v1 still_life_012
runs/realism/round2/camera/seed_runs.sh gemini museum_v2 gemini_capsule
PYTHONPATH=. .venv/bin/python runs/realism/round2/camera/recorded_gain.py runs/realism/round2/camera/arm_still_012_signed_g0
.venv/bin/python runs/realism/round2/camera/table_arm.py runs/realism/round2/camera/arm_still_012_* runs/realism/round2/camera/arm_gemini_*
.venv/bin/python runs/realism/round2/camera/table_seeds.py still_012 gemini
.venv/bin/python runs/realism/round2/camera/figures.py still_012 gemini
```
