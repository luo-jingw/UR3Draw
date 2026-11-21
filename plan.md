# Plan

Plan Status: completed

# Problem

## Current

- The drawing scene has two tools. The pen (`InkPool`) places BURGER's ink dots; the brush (`BrushInk`) stamps
  footprint polygons into a binary paper raster (`PaperRaster`, 0.25 mm/px) and shows it in the paper texture. Neither
  shows tone: a pixel is inked or clear, and going over a line again changes nothing.
- Episodes are planned from glyphs (`BrushTargetBuilder`) or from BURGER SVG waypoints. No planner takes a target
  image, and no metric compares a drawing with a grey-level target.
- The UR3 position servo tracks press depth with errors of the order of the depth itself when depths are near 1 mm
  (25 mm poem episode at 2 mm sample spacing: executed − planned depth p5 −0.83 mm, p95 +0.32 mm;
  `docs/ur3_brush.md` → Small text).
- Pencil sketching works in three steps: long straight lines block in the contours; hatching then builds light and
  shade; hatching is straight parallel lines whose spacing (density) and direction layers approximate the grey
  levels. A sketch matches its subject in its large tonal relationships, not pixel by pixel. The literature survey
  (`Research/topics/robot-painting-reproduction/survey.md`, snapshot 2026-11-20) adds: graphite deposit grows with
  pressure and with repeated passes and saturates (Sousa & Buchanan, §6.1); robot sketchers produce tone by hatch
  density (Lu, Lam & Yam 2009, §3); pixel-level metrics are very sensitive to small misalignment on line drawings
  (Rough Sketch Bench, §7).

## Problem

1. No tool leaves marks whose overlap darkens, so hatching cannot build tone.
2. There is no target-image task: no targets, no planner that turns an image into contour lines and hatch layers, and
   no metric that compares large tonal relationships.

## Goal

- A pencil tool: a vertical pencil in a compliant holder (force F = k d from the commanded depth d below the paper
  top) that deposits graphite along its path in proportion to force and sliding length, on a per-pixel graphite
  canvas whose darkness saturates. Measured: darkness of one line against force and passes, and the blurred darkness
  of hatch fields against spacing and number of crossing layers (the calibration the planner uses).
- Targets: a seeded set of grey-level still lifes rendered from simple primitives, an image-file loader, and the
  target's line map.
- Metrics: the drawing and the target are each Gaussian-blurred at a few scales (millimetres on the paper) and
  compared: mean absolute darkness error, Pearson correlation and SSIM of the blurred images.
- A sketch planner: contours as long straight segments; tone as hatch layers of straight parallel lines, each level
  adding a layer with its own direction and spacing, the spacings set from the hatch calibration; strokes ordered
  contours first, then layers light to dark; rows for the arm. The plan stays line work and does not degenerate into
  flat fill: it holds at most a set number of strokes (stroke budget), the mark the tip leaves on the paper is at most
  a set diameter, and hatch spacing is at least a set multiple of that diameter.
- Under a stroke budget the drawing keeps the whole picture: a stroke optimiser, started from the planner's strokes,
  moves each stroke's end points and sets its force so that the multi-scale blurred error against the target is as
  small as the budget allows, like training a model against a loss. Measured against the rule-based planner at the
  same budgets.
- Episodes on the arm that store the target image and the pencil tone, with the blurred metrics of the replay and of
  the arm reported over the target set, and videos.
- Pen and brush plans, episodes and reports stay bitwise as before.

Scope boundaries:
- The pencil stays vertical; one force for all lines in the rule-based plans, a force per stroke within the pencil's
  range in optimised plans. Paper grain, side shading with a tilted
  pencil, erasers, blenders and smudging are not modelled; charcoal is not a separate tool.
- Targets are rendered still lifes and image files supplied locally; photographs and portraits are not part of the
  target set.
- Model parameters come from the literature anchors, not paired real data; their sensitivity is measured.
- Closed-loop refinement of the hatching and pixel-level or contour-geometry metrics are not part of this plan.

Constraints checked against this goal:
- `ADOPTED_MOTION` belongs to glyph writing; the sketch planner has its own motion settings, starting from the poem
  result (1 mm sample spacing or finer, a one-row depth lead) and with a force range large enough that millimetre depth
  errors change the deposit by a fraction.
- The binary `PaperRaster` stays the brush's raster; the pencil gets its own graphite canvas.
- GPU: no fixed cap; check `nvidia-smi` before batches and never stop other users' processes.

# Structure

## Modules

- Pencil configuration (`ur3_draw/config/pencil_config.py`, `configs/pencil.json`): geometry, holder stiffness, tip
  radius, deposit and tone parameters, raster resolution.
- Graphite canvas (`ur3_draw/pencil/graphite_canvas.py`): per-pixel graphite, the deposit of one tip position, tone.
- Pencil ink (`ur3_draw/runtime/pencil_ink.py`): the pencil's `InkModel`: sub-steps, force from depth, deposit, paper
  texture, holder compression in the scene, step records.
- Scene and rig (`ur3_draw/scene/scene_factory.py`, `ur3_draw/runtime/drawing_rig.py`): pencil scene and tool.
- Ink records and output (`ur3_draw/runtime/ink_model.py`, `episode_runner.py`, `canonical_output.py`): the tone array
  and the pencil generation record.
- Targets (`sketch_targets/`): target image type, still-life renderer, image-file loader, target sets, line map.
- Blurred metrics (`draw_metrics/blurred_tone.py`).
- Sketch planning (`ur3_draw/sketch_planning/`): contour lines, hatching, stroke order, planner, stroke optimiser,
  row builder, episode factory.
- Plan replay (`ur3_draw/brush_planning/plan_replay.py`): ideal-tracking replay of any row plan.
- Scripts: `probe_pencil.py`, `render_targets.py`, `check_blurred_tone.py`, `write_sketches.py`,
  `sketch_episode_video.py`.

## Responsibilities

- `PencilConfig` holds every pencil parameter.
- `GraphiteCanvas` owns the graphite field; `deposit` is its only writer; `tone` is a pure read.
- `PencilInk` owns the sub-step state, the paper texture pixels, the pencil geom's position and the step records.
- `TargetImage` is immutable; renderers and loaders create it; the planner and the metrics read it.
- `LineMap` computes a target's line mask and skeleton; the planner reads it.
- `BlurredTone` compares two darkness images on the same grid; it does not plan or render.
- `SketchPlanner` decides strokes; `SketchTargetBuilder` turns strokes into rows and decides nothing about what to
  draw.
- `StrokeOptimizer` moves and re-weights the planner's hatch strokes under the budget by minimising the blurred
  loss; it neither adds nor removes strokes and leaves contours unchanged.

## State Ownership

- Graphite per raster pixel: `GraphiteCanvas` (`ur3_draw/pencil/graphite_canvas.py`).
- Paper texture texels of the pencil scene and the pencil geom pose: `PencilInk` (`ur3_draw/runtime/pencil_ink.py`).
- Target darkness: `TargetImage` (`sketch_targets/target_image.py`).
- Planned strokes: `SketchStrokes` (`ur3_draw/sketch_planning/sketch_planner.py`); rows: `SketchPlan`
  (`ur3_draw/sketch_planning/sketch_target_builder.py`).

# Interface

## Interfaces

- `PencilConfig` (frozen dataclass, `load(path)`, `save(path)`): `tip_offset`, `diameter`, `length`, `rgba` (as
  `PenConfig`); `holder_stiffness` (N/m), `max_depth` (m); `tip_radius` (m); `wear_coefficient` (graphite per N per m
  of sliding), `min_slide` (m counted for a stationary sub-step); `saturation_graphite`, `max_darkness` (0–1),
  `graphite_rgb`; `paper_px_per_m`. `force(depth)` = `holder_stiffness` · clip(depth, 0, `max_depth`);
  `depth_for(force)` its inverse.
- `GraphiteCanvas(centre_xy, size_xy, px_per_m, config)`: `reset()`; `deposit(centre_xy, force, slide) -> (rows
  slice, cols slice)`: every pixel whose centre is within `tip_radius` of `centre_xy` gains `wear_coefficient` · force
  · max(slide, `min_slide`) / (pixels in the disc); `tone()` (H, W) float32 darkness `max_darkness` (1 − exp(−g /
  `saturation_graphite`)), optionally over a (rows, cols) window; `tone_uint8(rows, cols)`; `shape`; `world_to_px(xy)` as
  `PaperRaster`.
- `PencilInk(model, texture_id, pencil_geom_id, canvas, frame, config)` implements `InkModel`. `update` sub-steps the
  tip path as `BrushInk` does (`INK_SUBSTEPS`; xy and depth interpolated while pressed at both ends), deposits at each
  pressed sub-step with F = `force(depth)` and slide = the sub-step's xy length, writes the touched texels as paper_rgb
  (1 − D) + graphite_rgb D, and moves the pencil geom back along its axis by the clipped depth.
- `InkRecord.paper_tone: np.ndarray | None` (H, W) uint8 darkness, None for pen and brush; episode array `paper_tone`.
- `DrawingScene.pencil_geom_id` (−1 for pen and brush); `SceneFactory.pencil_scene(canvas, pencil)`;
  `Workcell(root, brush, pencil=None)`; `DrawingRig` tool `"pencil"`.
- `UR3CanonicalOutput(path, language, backend, brush, pencil=None)`: robot `ur3_ag105145_pencil`, generation
  `{"tool": "pencil", "pencil": <PencilConfig fields>}`.
- `TargetImage` (frozen dataclass): `name`, `darkness` (H, W) float32 in [0, 1] (0 paper, 1 black), `source` record.
- `StillLifeRenderer(settings).render(seed) -> TargetImage`; `ImageFileTarget.load(path, size_px) -> TargetImage`;
  `TargetSet(root).save(name, targets)`, `TargetSet(root).load(name)` (stored PNGs checked against their SHA-256)
  under `data/sketch_targets/<name>/`.
- `LineMap(settings).compute(target) -> LineMapResult` (`mask`, `skeleton`, (H, W) bool).
- `BlurredTone(sigmas_m).compare(drawn, target, px_per_m) -> BlurredScores`: per sigma (`ScaleScores`), `mae`,
  `correlation`, `ssim` of the Gaussian-blurred images (edge-normalised blur); `drawn` and `target` are darkness
  arrays on the same grid; `BlurredTone.blur(darkness, sigma_m, px_per_m)` gives one blurred image.
- `SketchSettings` (frozen dataclass): line-map settings, contour simplification tolerance and minimum line length,
  tone levels (thresholds on the blurred target darkness and the blur sigma), hatch layers (`HatchLayer`: level,
  angle, spacing), minimum hatch length, force, motion; `max_strokes` (stroke budget: contour and hatch strokes, each
  pen-down stroke counted once; over budget the planner lowers hatch density, lightest layers and shortest runs first,
  contours kept), hatch jitter (`hatch_jitter_seed`; per-line angle, per-gap spacing with the layer's mean spacing
  kept, and per-end length perturbations, zero amplitudes giving the un-jittered plan), `max_mark_diameter` (m, the
  largest mark diameter on the paper; the pencil's 2 × `tip_radius` above
  it is refused), `min_spacing_factor` (hatch spacing ≥ factor × mark diameter).
  Implemented as well: `max_hatch_gap` (gaps bridged inside a run), `HatchLayer.offset` (per-layer line offset),
  `HatchJitter`, `Hatching(sigma, thresholds, layers, min_length, max_gap, inset, min_gap, jitter).lines(target,
  placement, spacing_scale)`, and `SketchStrokes.max_strokes`, `spacing_scale`, `dropped_contours`.
- `SketchPlanner(settings, pencil).plan(target, placement) -> SketchStrokes`: tuple of `SketchStroke` (`kind`
  contour | hatch, `layer`, `points` (N, 2) painter m).
- `SketchTargetBuilder(canvas, pencil, motion, force).build(strokes) -> SketchPlan`: `targets_burger` (T, 3), `depth`
  (T,), `stroke_index` (T,), `yaw` (T,) zeros, `strokes`. A stroke with its own force (`SketchStroke.force`, set by
  the optimiser) is pressed to `depth_for` of that force; otherwise to the builder's force.
- `StrokeOptimizer(settings, pencil).optimize(strokes, target, placement) -> OptimizedStrokes`: the same number of
  strokes (contours fixed, hatch strokes free), each a straight segment with end points and force (within the
  pencil's force range), chosen to minimise Σ_σ w_σ · mean((blur_σ(D) − blur_σ(T))²) over the drawing box, where
  D = `max_darkness` (1 − exp(−G / `saturation_graphite`)) and G is the sum of the strokes' graphite (the
  `GraphiteCanvas` model, additive in graphite, with a soft line mask of the mark diameter so the loss is
  differentiable); iterations of gradient steps with the loss history recorded. `OptimizerSettings`: sigmas and
  weights, iterations, step sizes, force range, minimum length, `min_gap` and `spacing_weight` (a penalty on overlap
  between same-layer strokes). Strokes stay straight, keep the mark diameter and keep their planned direction (only the
  along-line ends, the across-line offset and the force move); `OptimizedStrokes` also holds the per-scale loss, the
  penalty and the timing, and `StrokeOptimizer.predict` gives the optimiser's rendered darkness.
- `RowPlan` (Protocol in `plan_replay.py`): `targets_burger`, `depth`, `yaw`; `PlanInkReplay.replay(plan: RowPlan,
  ink)`.
- `SketchJob(index, target, size, optimize)`: the target name, the drawing box side and whether the strokes are
  optimised. `SketchEpisodeFactory(cell, planner, builder, replay_ink, rig, optimizer=None).make(job, target) ->
  SketchEpisode`: the `Workcell` gives the painter frame and paper geometry for the drawing box; `SketchBox` crops the
  box from the paper raster and resamples the target to it for the stored scores.

## Inputs

- `configs/pencil.json`; target images; `SketchSettings`; placement of the drawing box on the paper
  (`GlyphPlacement.centred`, image x → painter +y, image y → painter +x).

## Outputs

- Canonical files under `data/generated/ur3/<run>/` with the arrays `paper_tone`, `press_depth`,
  `press_depth_planned`, `stroke_index`, `target_image` (uint8 darkness) and the attributes `target`, `placement`,
  `sketch_settings`, `blurred_scores`, `replay_scores`.
- Observation files: `episodes.jsonl`, `summary.json`, PNGs of target, replay tone and arm tone.

## State Changes

- `GraphiteCanvas`: reset → deposits accumulate → read by `tone`.
- `PencilInk`: reset clears canvas, texture and geom offset; each update deposits, writes texels, moves the geom.

# Flow

## Main Flow

1. `TargetSet.load` → `TargetImage`; `LineMap.compute`.
2. `SketchPlanner.plan`:
   - contours: skeleton traced into polylines, simplified (Ramer–Douglas–Peucker) to long straight segments, short
     lines dropped;
   - tone: target blurred, split into levels; for each level a hatch layer of straight parallel lines at the layer's
     angle and spacing, clipped to the region at or above that level, runs shorter than the minimum dropped;
   - order: contours, then layers light to dark; nearest-neighbour order with reversal inside each group.
3. `SketchTargetBuilder.build`: per stroke travel at lift height, approach, plunge to `depth_for(force)`, one row per
   `spacing` along the stroke, rise; depth lead on the commanded z.
4. `PlanInkReplay.replay(plan, PencilInk)` → replay tone; `BlurredTone.compare` with the target on the paper grid.
5. Arm: `EpisodeRunner.run` → `paper_tone`; `BlurredTone.compare`; arrays and attributes; `UR3CanonicalOutput.add`.
6. `sketch_episode_video.py`: tone rebuilt from the stored tips equals `arrays/paper_tone`; cam_high | wrist | tone |
   target.

# Code Mapping

## Modules

- Pencil configuration → `ur3_draw/config/pencil_config.py`, `configs/pencil.json`.
- Graphite canvas → `ur3_draw/pencil/graphite_canvas.py`, `ur3_draw/pencil/__init__.py`.
- Pencil ink → `ur3_draw/runtime/pencil_ink.py`.
- Scene and rig → `ur3_draw/scene/scene_factory.py`, `ur3_draw/runtime/drawing_rig.py`.
- Records and output → `ur3_draw/runtime/ink_model.py`, `ink_pool.py`, `brush_ink.py`, `episode_runner.py`,
  `canonical_output.py`.
- Targets → `sketch_targets/__init__.py`, `target_image.py`, `still_life.py`, `image_file.py`, `target_set.py`,
  `line_map.py`.
- Blurred metrics → `draw_metrics/blurred_tone.py`, export in `draw_metrics/__init__.py`.
- Sketch planning → `ur3_draw/sketch_planning/__init__.py`, `contour_lines.py`, `hatching.py`, `stroke_order.py`,
  `sketch_planner.py`, `sketch_target_builder.py`, `stroke_optimizer.py`, `sketch_episode.py`.
- Plan replay → `ur3_draw/brush_planning/plan_replay.py`.
- Scripts → `scripts/probe_pencil.py`, `scripts/render_targets.py`, `scripts/check_blurred_tone.py`,
  `scripts/write_sketches.py`, `scripts/sketch_episode_video.py`.
- Documentation → `docs/ur3_pencil.md`, `docs/sketch_targets.md`, `docs/blurred_tone.md`, `docs/sketch_planning.md`,
  `docs/ur3_generator.md`.

## Interfaces

- `PencilConfig` → `pencil_config.py`; `GraphiteCanvas` → `graphite_canvas.py`; `PencilInk` → `pencil_ink.py`;
  `InkRecord.paper_tone` → `ink_model.py`; `SceneFactory.pencil_scene`, `DrawingScene.pencil_geom_id` →
  `scene_factory.py`; `Workcell(pencil=...)`, tool `"pencil"` → `drawing_rig.py`; `UR3CanonicalOutput(pencil=...)` →
  `canonical_output.py`.
- `TargetImage` → `target_image.py`; `StillLifeRenderer` → `still_life.py`; `ImageFileTarget` → `image_file.py`;
  `TargetSet` → `target_set.py`; `LineMap` → `line_map.py`.
- `BlurredTone`, `BlurredScores` → `draw_metrics/blurred_tone.py`.
- `ContourLines` → `contour_lines.py`; `Hatching`, `HatchLayer` → `hatching.py`; `StrokeOrder` → `stroke_order.py`;
  `SketchSettings`, `SketchPlanner`, `SketchStroke`, `SketchStrokes` → `sketch_planner.py`; `SketchTargetBuilder`,
  `SketchPlan` → `sketch_target_builder.py`; `SketchEpisodeFactory` → `sketch_episode.py`; `RowPlan` →
  `plan_replay.py`.

## State

- Graphite → `graphite_canvas.py`; texels and pencil geom pose → `pencil_ink.py`; target darkness →
  `target_image.py`; strokes → `sketch_planner.py`; rows → `sketch_target_builder.py`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

The pencil tool: configuration, graphite canvas, pencil ink in the scene and the rig, the tone array in episodes and
the pencil record in canonical files; the hatch calibration.

### Files

- New: `ur3_draw/config/pencil_config.py`, `configs/pencil.json`, `ur3_draw/pencil/__init__.py`,
  `ur3_draw/pencil/graphite_canvas.py`, `ur3_draw/runtime/pencil_ink.py`, `scripts/probe_pencil.py`,
  `docs/ur3_pencil.md`.
- Changed: `ur3_draw/runtime/ink_model.py`, `ink_pool.py`, `brush_ink.py`, `episode_runner.py`, `drawing_rig.py`,
  `canonical_output.py`, `ur3_draw/runtime/__init__.py`, `ur3_draw/config/__init__.py`,
  `ur3_draw/scene/scene_factory.py`, `docs/ur3_generator.md`.

### Structures

`PencilConfig`, `GraphiteCanvas`, `PencilInk`, `InkRecord.paper_tone`, `DrawingScene.pencil_geom_id`.

### Affected Modules

Pencil configuration; graphite canvas; runtime ink; scene; rig; canonical output.

### Dependencies

None.

### Observation

- Probe (CPU, no arm): one 30 mm line at forces 1–16 N and 1–6 passes: core darkness and width; hatch fields
  (20 × 20 mm) at spacings 0.6–4 mm with 1–4 crossing layers (0°, 90°, 45°, 135°): mean darkness after a Gaussian blur
  of 2 mm, the calibration table and curve; crops.
- Texture against raster: every written texel equals the tone of the raster pixel under its centre.
- Arm: a short hatch episode on the pencil rig: `paper_tone` equal to a rebuild from the stored tips, depth error,
  IK and limit counts, time per step.
- Pen and brush episodes against a `git archive` baseline: arrays and attributes bitwise equal.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Targets: target type, still-life renderer, image-file loader, target sets on disk, line map.

### Files

- New: `sketch_targets/__init__.py`, `sketch_targets/target_image.py`, `sketch_targets/still_life.py`,
  `sketch_targets/image_file.py`, `sketch_targets/target_set.py`, `sketch_targets/line_map.py`,
  `scripts/render_targets.py`, `docs/sketch_targets.md`.

### Structures

`TargetImage`, `StillLifeSettings`, `StillLifeRenderer`, `ImageFileTarget`, `TargetSet`, `LineMapSettings`, `LineMap`,
`LineMapResult`.

### Affected Modules

Targets.

### Dependencies

None.

### Observation

- 24 seeded still lifes in `data/sketch_targets/still_life_v1/`: contact sheet, darkness histograms, render time;
  the same seed gives the same checksum.
- Line maps at two settings: mask and skeleton overlays; skeleton length per image.

## Phase 3

Phase Status: completed

Round: 1

### Goal

The blurred-tone comparison and its response to controlled changes.

### Files

- New: `draw_metrics/blurred_tone.py`, `scripts/check_blurred_tone.py`, `docs/blurred_tone.md`.
- Changed: `draw_metrics/__init__.py`.

### Structures

`BlurredTone`, `BlurredScores`.

### Affected Modules

Metrics.

### Dependencies

None.

### Observation

- On synthetic grey images (gradients, discs, a rendered-like still life drawn procedurally inside the script): the
  image itself; shifts of 0.5, 1, 2, 4 mm; darkness scaled by 0.6, 0.8, 1.2; flat tone replaced by parallel-line
  hatching of equal mean darkness at spacings 1, 2, 3 mm. Scores at sigmas 2, 4, 8 mm in a table: hatching of equal
  mean darkness scores close to flat tone at the larger sigmas, shifts and tone scaling do not.

## Phase 4

Phase Status: completed

Round: 2

### Goal

The sketch planner (long straight contour lines, hatch layers) and its row builder, replayed under ideal tracking.

### Files

- New: `ur3_draw/sketch_planning/__init__.py`, `contour_lines.py`, `hatching.py`, `stroke_order.py`,
  `sketch_planner.py`, `sketch_target_builder.py`, `docs/sketch_planning.md`.
- Changed: `ur3_draw/brush_planning/plan_replay.py`.

### Structures

`SketchSettings`, `ContourLines`, `Hatching`, `HatchLayer`, `StrokeOrder`, `SketchStroke`, `SketchStrokes`,
`SketchPlanner`, `SketchTargetBuilder`, `SketchPlan`, `RowPlan`.

### Affected Modules

Sketch planning; plan replay.

### Dependencies

Phases 1, 2, 3.

### Observation

- Per target (24, 10 cm box): contour lines and hatch lines per layer, drawn length, pen lifts, rows; stroke overlays
  on the target.
- Replay tone beside the target and both blurred; `BlurredScores` per target and their means, for contours only,
  hatching only, and both.
- Stroke budgets 150, 300 and 600 and an unlimited reference at the default mark diameter: strokes used, ink coverage
  share of the drawing box, blurred scores; the default budget chosen from them; raw replay crops at native raster
  resolution where single lines are visible.
- Hatch jitter off against on at the default budget: blurred scores, strokes, raw crops.
- Brush plans and their replays bitwise unchanged after the `RowPlan` change.

## Phase 5

Phase Status: completed

Round: 3

### Goal

Budgeted stroke optimisation: at a fixed stroke budget, move the hatch strokes' end points and set their forces so the
multi-scale blurred error against the target is minimised, starting from the rule-based plan.

### Files

- New: `ur3_draw/sketch_planning/stroke_optimizer.py`.
- Changed: `ur3_draw/sketch_planning/sketch_planner.py` (`SketchStroke.force`), `sketch_target_builder.py`
  (per-stroke force), `ur3_draw/sketch_planning/__init__.py`, `docs/sketch_planning.md`.

### Structures

`OptimizerSettings`, `StrokeOptimizer`, `OptimizedStrokes` (strokes and loss history).

### Affected Modules

Sketch planning.

### Dependencies

Phase 4.

### Observation

- Loss against iteration per target; time per target.
- At budgets 150, 300 and 450 on the 24 targets: rule-based against optimised strokes under ideal tracking
  (`PencilInk` replay, not the optimiser's own renderer): blurred MAE and correlation at σ 2 / 4 / 8 mm, drawn mean
  darkness against the target's, ink coverage, rows; the gap between the optimiser's predicted and the replayed
  blurred tone.
- Raw and blurred sheets of a few targets, rule-based beside optimised; force histogram of the optimised strokes.
- Rule-based plans unchanged when no stroke carries its own force.

## Phase 6

Phase Status: completed

Round: 4

### Goal

Sketch episodes on the arm with the target and the scores stored, a small settings grid, and videos.

### Files

- New: `ur3_draw/sketch_planning/sketch_episode.py`, `scripts/write_sketches.py`, `scripts/sketch_episode_video.py`.
- Changed: `ur3_draw/sketch_planning/__init__.py`, `docs/sketch_planning.md`, `docs/ur3_generator.md`.

### Structures

`SketchJob`, `SketchEpisode`, `SketchBox`, `SketchEpisodeFactory`.

### Affected Modules

Sketch planning; scripts.

### Dependencies

Phase 5.

### Observation

- Replay grid over the 24 targets: number of levels, stroke budget, mark diameter, sample spacing, rule-based or
  optimised strokes; scores, strokes and ink coverage against rows; defaults chosen from it.
- 8 targets at the defaults on the arm: blurred scores of the arm tone and of the replay tone, their gap; press-depth
  tracking error; tip error, IK, contact and limit counts; rows, wall time and file size per episode.
- Two videos with the rebuilt tone equal to `arrays/paper_tone`.
