# Plan

Plan Status: approved

# Problem

## Current

- The brush ink comes from `BrushFootprintModel` (`ur3_draw/brush/footprint_model.py`): a teardrop whose belly disc
  is centred on the handle axis, with a bristle direction that turns over a fixed `turn_length` toward a blend of the
  trailing direction and a fixed world tip-set direction, and resets to the tip set on every lift. Its parameters were
  set by hand. Its only validation compares the implementation with its own swept-width formula.
- `docs/brush_reference_evidence.md` sets the model against published real-brush measurements, human writing videos
  and brush-written stroke shapes. The model matches the width scale (W ∝ d) and the static teardrop (length / width
  1.6 against 1.56), and departs from the evidence in contact position, depth dependence of re-alignment, reversal,
  pressing in place and lifting (ISSUE-032).
- Consequences measured on the model: a dwell, a pause, 提-转-按 at a corner and a 回锋 back-move leave the ink
  unchanged or reduced; a reverse move swings the tip across the stroke and paints a 2.1–4.4 mm sideways knob
  (ISSUE-031). The stroke-end technique planner (`stroke_technique.py`) therefore defaults its reverse and return
  moves to 0.
- The planner moves the handle along the (extended) median, inverts width to depth per sample, and applies technique
  only at stroke ends. Corners (折 / 转) and hooks get no technique. Stroke types and corner positions exist
  (`glyph_sources/stroke_types.py`, `limb_segmentation.py`) but do not feed the planner.
- No public data pairs a commanded brush trajectory with the real ink it produced. The handle is held vertical along
  the gripper approach axis.

## Problem

1. The footprint model cannot represent how a real brush responds to the motions that brush technique consists of:
   the trailing contact, pressing in place, moving the handle into the bristles, and lifting.
2. The planner targets the handle path rather than the ink path, and has no corner or hook technique.

## Goal

- A second footprint model whose contact is dragged behind the handle with a depth-dependent lag, holds under
  compression, grows when pressed in place and keeps its deflection across lifts. It runs beside the current model,
  selected by the brush configuration. Under the canonical motions its behaviour agrees with each item of
  `docs/brush_reference_evidence.md` that it is designed for, with every number reported next to the evidence.
- The dragged model revised and calibrated after the contact-path planner exists: pressed footprints stay teardrops,
  compression shortens the tip, settling depends on depth, the trail direction follows the evidence on its deviation
  from the motion direction, and the parameters are fitted to the stroke-shape statistics and the glyph targets.
- A planner for that model that places the handle so that the contact follows the median, and applies entry, exit,
  corner (折 / 转) and hook technique per stroke type, with templates taken from the human-writing evidence.
- A measured comparison of the current model and planner against the new model and planner: whole-glyph and
  stroke-end overlap, and stroke-shape ratios (ends, 折 outer corners, hook bends) against the font targets and the
  brush-written shape statistics, under ideal tracking and on the arm, with videos.
- With the current configuration (`configs/brush.json`), every plan, episode and report stays bitwise as before.

Scope boundaries:
- Parameters of the new model come from literature ranges and the shape statistics, not from paired real data
  (none is available); their sensitivity is measured.
- The handle stays vertical (no tilt); it may turn about its own axis (twist by the forearm / wrist, Phase 6). Ink
  load, dry-brush texture and bristle splitting are not modelled.
- The tuft's visual geometry in the scene is unchanged.
- The batch generator (`scripts/generate_glyph_batch.py`) and its defaults are unchanged; adopting the new model is
  decided after the comparison.

Constraints checked against this goal:
- "Stroke types and limb segmentation do not feed the planner" belonged to the previous plan; this plan connects
  them.
- The `--technique ends` defaults (contact depth 1.0 mm, 4 tail-hold rows, reverse and return 0) were tuned on the
  current model (ISSUE-030, ISSUE-031); they stay for that model and are not inherited by the new one.
- `ADOPTED_MOTION` (travel, approach, plunge 0.5 mm per row, rise) stays for moves in the air.
- GPU: no fixed cap; check `nvidia-smi` before batches and never stop other users' processes.

# Structure

## Modules

- Footprint interface (`ur3_draw/brush/footprint_protocol.py`): the `FootprintModel` protocol and the shared
  `BrushFootprint` record.
- Kinematic footprint (`ur3_draw/brush/footprint_model.py`): the current model, unchanged in behaviour.
- Dragged footprint (`ur3_draw/brush/dragged_footprint.py`): the new model.
- Footprint selection (`ur3_draw/brush/footprint_factory.py`): builds the model a `BrushConfig` names.
- Brush configuration (`ur3_draw/config/brush_config.py`, `ur3_draw/config/dragged_footprint_config.py`): an
  optional `dragged` section selects and parameterises the new model; `configs/brush_dragged.json`.
- Runtime ink (`ur3_draw/runtime/brush_ink.py`): stamps the selected model's footprints.
- Press planning (`ur3_draw/brush_planning/press_planner.py`): width-to-depth inversion through the protocol.
- Contact path (`ur3_draw/brush_planning/contact_path.py`): handle rows that make the dragged contact follow a
  given contact path, with corner arcs.
- Stroke-end technique (`ur3_draw/brush_planning/stroke_technique.py`): entry and exit templates; new templates for
  the dragged model beside the existing ones.
- Corner technique (`ur3_draw/brush_planning/corner_technique.py`): 折, 转 and hook templates at the limb boundaries
  of a typed stroke.
- Target building and glyph planning (`target_builder.py`, `glyph_planner.py`): assemble rows; the glyph planner
  looks up stroke types.
- Stroke-shape metrics (`draw_metrics/stroke_shape.py`): end, corner and hook shape ratios of a mask.
- Reports and tools: `scripts/probe_footprint.py` (canonical motions), `scripts/report_stroke_shapes.py`,
  `scripts/report_planning.py`, `scripts/brush_episode_video.py`, `scripts/write_glyphs.py`.

## Responsibilities

- The footprint models own the bristle state and turn (tip xy, depth) updates into footprints; they do not know
  about strokes.
- The factory is the only place that decides which model a configuration means.
- The contact path module only maps a contact path to handle rows for the dragged model's lag; it does not choose
  depths or techniques.
- Stroke-end and corner technique own their templates and parameters; target building orders rows and does not
  decide techniques.
- Shape metrics only measure; they take masks, medians and limb segmentations as input.

## State Ownership

- Dragged-model state (contact xy, deflection direction, press level, last handle xy): `DraggedFootprintModel`.
- Kinematic-model state: `BrushFootprintModel` (unchanged).
- Model selection and parameters: `BrushConfig.dragged` (None selects the kinematic model), read from the brush
  JSON and recorded per episode in the `generation` attribute (`brush`).
- Technique parameters: `TechniqueSettings` (existing), `DraggedTechniqueSettings` and `CornerTechniqueSettings`
  defaults in their modules; the values used are recorded in the episode attribute `motion`.
- Stroke types: cnchar data under `data/glyph_sources/cnchar/` (read only).

# Interface

## Interfaces

- `footprint_protocol.py`:
  - `BrushFootprint` (moved from `footprint_model.py`): `centre_xy` (belly centre), `radius`, `tip_xy`,
    `bristle_dir`, `polygon_xy`, and new `handle_xy` (the handle axis; equal to `centre_xy` for the kinematic
    model).
  - `FootprintModel(Protocol)`: `reset() -> None`; `advance(tip_xy: np.ndarray, depth: float) -> BrushFootprint |
    None`; `swept_width(depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float`.
    Phase 5 adds `set_yaw(yaw: float) -> None`, the absolute handle yaw about world z: the dragged model turns its
    deflection by `twist_gain` times a yaw change; the kinematic model ignores it.
- `DraggedFootprintConfig` (frozen dataclass): `k_width` (dragged belly radius per depth), `lag_touch` (m, contact
  lag as the depth goes to 0), `k_lag` (lag per depth), `k_tip` (tip beyond the contact per depth), `press_ratio`
  (pressed / dragged belly radius), `press_time` (s to full press growth), `release_length` (m of dragging under
  tension over which the press growth decays), `init_angle_deg` (deflection at episode start, view angle).
- `DraggedFootprintModel(config: DraggedFootprintConfig, max_depth: float, substep_dt: float)`, implementing
  `FootprintModel`. Per update with handle h and depth d (clipped to `max_depth`), lag r = `lag_touch` + `k_lag`·d:
  1. touch-down (first d > 0 after a lift or reset): contact c = h + r·u with the kept deflection u;
  2. tension (|h − c| > r): c moves toward h until |h − c| = r (pursuit); the press level p decays by the travel
     over `release_length`;
  3. loose tension (|h − c| ≤ r, the handle moved into the bristles or held): c stays; p grows by `substep_dt` /
     `press_time`, to at most 1;
  4. u = (c − h) / |c − h| when |c − h| > 0, else kept;
  5. footprint: belly disc of radius `k_width`·d·(1 + (`press_ratio` − 1)·p) centred on c, tip at c +
     `k_tip`·d·u, convex outline as in the kinematic model;
  6. lift (d ≤ 0): no footprint, contact cleared, p = 0, u kept; `reset()` sets u from `init_angle_deg`.
  `swept_width` uses the dragged belly radius and the tip reach with the kinematic formula. Phase 5 adds the
  parameters for the tip reach under press and compression, the depth-dependent release and the trail direction.
- `build_footprint_model(config: BrushConfig, substep_dt: float) -> FootprintModel` (`footprint_factory.py`).
- `BrushPlan.yaw` (Phase 6): (T,) rad yaw offset from `CanvasConfig.pen_yaw` per row; the episode runner's IK target
  per step is `PenIK.pen_down_quat(pen_yaw + yaw)`, and `BrushInk` passes the pen-tip site's yaw to `set_yaw`.
- `BrushConfig.dragged: DraggedFootprintConfig | None = None`; `BrushConfig.load` accepts the optional `dragged`
  key; records without it load as before.
- `ContactPathPlanner(spacing: float, arc_threshold_deg: float).handle_rows(contact_xy: np.ndarray, depth:
  np.ndarray, lag: np.ndarray) -> ContactRows`; `ContactRows`: `handle_xy` (M, 2), `depth` (M,), `sample_of_row`
  (M,) index of the contact sample each row serves, `arc` (M,) bool. The handle leads each contact sample by its lag
  along the contact tangent; where the tangent turns by more than `arc_threshold_deg` between samples, the handle
  swings an arc of radius lag about the planted contact.
- `DraggedTechniqueSettings` and `StrokeTechniquePlanner.plan_dragged(...) -> StrokeTechnique` in
  `stroke_technique.py`, with templates in handle space (W = local stroke width, rows at 20 Hz):
  - HIDDEN (藏锋) entry: touch down `entry_overshoot`·W ahead of the head along the stroke, move back to the head
    while pressing to the head depth, hold `entry_press_s`, then the body;
  - EXPOSED (露锋) entry: touch down at the head while moving, depth ramped over `entry_ramp`·W;
  - RETURNING (回锋) exit: stop at the end cap, hold `exit_press_s`, move the handle back `return_length`·W along
    the stroke while lifting;
  - TAPERED (出锋) exit: continue `taper_length`·W past the end along the end tangent while lifting;
  - 捺 (stroke type 捺 / 平捺, TAPERED): before the taper, back `na_back`·W and hold `na_press_s`.
  Defaults are taken from the video evidence (`docs/brush_reference_evidence.md`) and stated with it.
- `CornerTechniqueSettings`, `CornerTechniquePlanner(settings).plan(segmentation: LimbSegmentation, ...) ->
  CornerRows` in `corner_technique.py`:
  - 折 (limb boundary into a 折 limb kind): slow to the corner, hold `fold_press_s` at `fold_press_factor`·d, swing
    the handle about the planted contact to the new limb direction, continue;
  - 转 / 弯 (boundary into a 弯 limb kind): no stop; the contact-path arc only;
  - 钩 (boundary into a hook limb): hold `hook_press_s` at `hook_press_factor`·d, move back `hook_back`·W, then flick
    along the hook direction over `hook_flick_rows` rows while lifting to 0.
- `GlyphPlanner(cell, motion, planner_mode, technique, corner_technique: CornerTechniqueSettings | None = None,
  stroke_types: StrokeTypeTable | None = None)`.
- `stroke_shape(mask, median, body_width, segmentation | None, px_per_em) -> StrokeShape` in
  `draw_metrics/stroke_shape.py`: per end the widest width near the end / W and the taper length / W; per 折 corner
  the shoulder beyond each limb / W and the outermost ink's distance inside the mitre / W; per hook the bend width /
  limb width and the hook-tip taper / W. Definitions as in `docs/brush_reference_evidence.md` → Brush stroke shapes.
- `scripts/probe_footprint.py --brush <json> --out <dir>`: canonical motions (static press, straight drag, 出锋 lift
  ramps, corners with and without 顿 / 提-转-按 / back-move, 逆锋 reversal, 回锋, dwell) for any configuration;
  CSV and images.

## Inputs

`configs/brush.json`, `configs/brush_dragged.json`; glyphs from `GlyphSourceSet`; cnchar `stroke-order-jian.json`
and `stroke-table.json`; `ADOPTED_MOTION`; `docs/brush_reference_evidence.md` for the reference values.

## Outputs

- Episodes and observation files from `scripts/write_glyphs.py --brush configs/brush_dragged.json --technique ...
  [--corner-technique]`, with `generation.brush.dragged` and the technique settings recorded.
- Probe tables and images; stroke-shape tables; comparison tables; videos under `runs/brush_model_eval/`.

## State Changes

The brush JSON gains an optional section; old episode records stay readable. No change to the rig, the pen, or the
kinematic model's behaviour.

# Flow

## Main Flow

1. `build_footprint_model(BrushConfig.load(path), substep_dt)` returns `BrushFootprintModel` or
   `DraggedFootprintModel`; `BrushInk`, `PressPlanner` and `BrushTargetBuilder` use it through `FootprintModel`.
2. Per stroke (dragged configuration): `StrokeEndAnalyzer` → extended median → `StrokeProfiler` samples (the contact
   path) → `PressPlanner` depths → `CornerTechniquePlanner` rows at the limb boundaries (typed strokes) →
   `ContactPathPlanner.handle_rows` for the body → `StrokeTechniquePlanner.plan_dragged` entry and exit rows →
   `BrushTargetBuilder` rows.
3. Episode on the rig and ideal-tracking replay as today; `BrushInk` stamps the dragged footprints.
4. `report_planning.py` and `report_stroke_shapes.py` measure; `brush_episode_video.py` renders.

# Code Mapping

## Modules

As listed under Structure → Modules.

## Interfaces

- `FootprintModel`, `BrushFootprint` → `ur3_draw/brush/footprint_protocol.py`.
- `DraggedFootprintModel` → `ur3_draw/brush/dragged_footprint.py`; `DraggedFootprintConfig` →
  `ur3_draw/config/dragged_footprint_config.py`; `build_footprint_model` → `ur3_draw/brush/footprint_factory.py`.
- `ContactPathPlanner`, `ContactRows` → `ur3_draw/brush_planning/contact_path.py`.
- `DraggedTechniqueSettings`, `StrokeTechniquePlanner.plan_dragged` → `ur3_draw/brush_planning/stroke_technique.py`.
- `CornerTechniqueSettings`, `CornerTechniquePlanner`, `CornerRows` → `ur3_draw/brush_planning/corner_technique.py`.
- `stroke_shape`, `StrokeShape` → `draw_metrics/stroke_shape.py`.

## State

- Dragged-model state → `dragged_footprint.py`; selection → `brush_config.py` / `footprint_factory.py`.
- Technique settings → their modules; recorded through `glyph_planner.py` (`motion_record`).

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

The footprint protocol and the dragged footprint model, selectable by configuration, with the canonical-motion probe.

### Files

- `ur3_draw/brush/footprint_protocol.py` (new), `ur3_draw/brush/dragged_footprint.py` (new),
  `ur3_draw/brush/footprint_factory.py` (new), `ur3_draw/brush/footprint_model.py`, `ur3_draw/brush/__init__.py`
- `ur3_draw/config/dragged_footprint_config.py` (new), `ur3_draw/config/brush_config.py`, `configs/brush_dragged.json`
  (new)
- `scripts/probe_footprint.py` (new), `scripts/check_brush.py` (import of `BrushFootprint`)
- `docs/ur3_brush.md` (Footprint model section)

### Structures

`FootprintModel`, `BrushFootprint.handle_xy`, `DraggedFootprintConfig`, `DraggedFootprintModel`,
`build_footprint_model`.

### Affected Modules

Footprint interface; kinematic and dragged footprints; brush configuration.

### Dependencies

None.

### Observation

- `scripts/check_brush.py footprint` output unchanged for `configs/brush.json` (diff printed).
- `scripts/probe_footprint.py` on both configurations, each value printed next to the evidence it addresses:
  dragged width per depth; pressed footprint length / width (CCD-BSM 1.56); contact lag against depth; re-alignment
  length after a 90° turn against depth; a 1–4 mm reversal (contact held, belly growth, no sideways knob); a held
  press of 0.3–0.6 s at a stroke end (end blob / W against 1.3–1.95); lift and touch-down (deflection kept); 出锋
  ink past the handle's lift point; 回锋 tail change. The parameter values in `configs/brush_dragged.json` are
  stated with the literature range each comes from, and a sensitivity sweep of `k_lag`, `press_ratio` and
  `press_time` is shown.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Stroke-shape metrics, with their values on font glyphs and on existing brush outputs.

### Files

- `draw_metrics/stroke_shape.py` (new), `draw_metrics/__init__.py`
- `scripts/report_stroke_shapes.py` (new)
- `docs/stroke_shapes.md` (new)

### Structures

`StrokeShape`.

### Affected Modules

Stroke-shape metrics.

### Dependencies

None.

### Observation

- Applied locally to the 100 BCSS sample images (not committed), the medians reproduce the shape statistics in
  `docs/brush_reference_evidence.md` within their interquartile ranges, or the differences are reported with their
  cause.
- Per source (four main sources, 300 GB2312 characters), the ratios of the glyph outlines (the targets) and of the
  existing `--technique none` / `ends` ideal-tracking ink, rebuilt by replaying the plans recorded in
  `runs/technique_eval/phase5/ideal/` (`ur3_draw/brush_planning/plan_replay.py`, as `report_planning.py ends` does);
  overlay images of at least 30 measured ends, corners and hooks inspected.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Runtime ink, press planning, target building and tools use the selected footprint model; the existing planner runs
with the dragged model as its baseline.

### Files

- `ur3_draw/runtime/brush_ink.py`, `ur3_draw/brush_planning/press_planner.py`,
  `ur3_draw/brush_planning/target_builder.py`, `ur3_draw/brush_planning/stroke_technique.py` (model type only),
  `ur3_draw/brush_planning/glyph_planner.py`
- `scripts/report_planning.py` (records with `brush.dragged`), `scripts/brush_episode_video.py` (outlines from the
  model's footprints)
- `docs/ur3_brush.md`

### Structures

None new.

### Affected Modules

Runtime ink; press planning; target building; reports.

### Dependencies

Phase 1.

### Observation

- `configs/brush.json`: plans for 永你好世界 × 4 sources × 6 / 15 cm × both techniques and the stored ink of one
  arm episode per technique are bitwise equal to before; `report_planning.py ends` reproduces the Phase 5 values of
  the previous plan on its files.
- `configs/brush_dragged.json` with the existing planner (`none`, `ends`): 50 characters × 4 sources at 15 cm under
  ideal tracking and 20 × 4 at 7 cm on the arm: whole-glyph and end-disc overlap, contact-to-median distance per
  sample, top-down images inspected, one video.

## Phase 4

Phase Status: completed

Round: 3

### Goal

The handle path that makes the dragged contact follow the median, with corner arcs.

### Files

- `ur3_draw/brush_planning/contact_path.py` (new), `ur3_draw/brush_planning/target_builder.py`,
  `ur3_draw/brush_planning/__init__.py`
- `scripts/report_stroke_shapes.py` (read dragged `brush` records as `report_planning.py` does)
- `docs/ur3_brush.md`

### Structures

`ContactPathPlanner`, `ContactRows`.

### Affected Modules

Contact path; target building.

### Dependencies

Phase 3.

### Observation

Under ideal tracking, the contact's distance to the median per sample (mean, p95, at corners) with and without the
contact path, for the Phase 3 character set; whole-glyph overlap; 折 outer-corner ratios (Phase 2 metric) against
the glyph targets; a sweep of `arc_threshold_deg`; overlays of corners inspected.

## Phase 5

Phase Status: completed

Round: 4

### Goal

Revise and calibrate the dragged footprint model before technique is built on it: keep the pressed footprint a
teardrop, shorten the tip under compression, make the release length depend on depth (ISSUE-033), set the trail
direction from the evidence on how the bristle trail deviates from the motion direction, add the response to a
handle twist (`FootprintModel.set_yaw`, `twist_gain`), and calibrate the parameters against the stroke-shape
statistics and the glyph targets with the contact-path planner.

### Files

- `ur3_draw/brush/dragged_footprint.py`, `ur3_draw/config/dragged_footprint_config.py`, `configs/brush_dragged.json`
- `ur3_draw/brush/footprint_protocol.py`, `ur3_draw/brush/footprint_model.py` (`set_yaw`; a no-op for the kinematic
  model)
- `scripts/probe_footprint.py`
- `docs/ur3_brush.md` (Footprint model), `docs/brush_reference_evidence.md` (trail direction evidence)

### Structures

New `DraggedFootprintConfig` parameters for the tip reach under press and compression, the depth-dependent release
and the trail direction, each with its evidence.

### Affected Modules

Dragged footprint; brush configuration.

### Dependencies

Phase 4.

### Observation

- `scripts/probe_footprint.py` on the revised model: every row of the Phase 1 comparison table, with the pressed
  length / width (CCD-BSM 1.56 [1.4, 1.7]), the side sliver beside a held contact, the settling length against depth
  (LIN20 3 / 5 / 6 mm at z = 1 / 2 / 3 mm), and the trail angle against the motion direction next to the measured
  deviations.
- Trail direction: mechanisms that work with the vertical handle are implemented, including the response to a
  handle twist (yaw steps of 15 / 45 / 90° at rest and during travel; a 90° corner with and without a twist by the
  turn angle); handle tilt is recorded with its evidence as an option outside this plan.
- Calibration: ideal tracking, 50 characters × 4 sources at 15 and 7 cm with the contact-path planner and plain
  entries and exits; a grid over `press_ratio`, `press_time`, `lag_touch`, `k_lag`, `k_tip` and the new parameters:
  whole-glyph overlap and the stroke-shape ratios against each stroke's target and the brush-written statistics;
  the chosen values stated with the grid.
- `configs/brush.json` plans bitwise unchanged.

## Phase 6

Phase Status: completed

Round: 5

### Goal

Handle twist from the plan to the ink: plan rows carry a yaw offset about the brush axis, the arm turns the brush
with it (forearm / wrist), and the ink model receives the brush's actual yaw.

### Files

- `ur3_draw/brush_planning/target_builder.py` (`BrushPlan.yaw`), `ur3_draw/brush_planning/glyph_episode.py`,
  `ur3_draw/brush_planning/plan_replay.py`
- `ur3_draw/runtime/episode_runner.py` (IK target `PenIK.pen_down_quat(pen_yaw + offset)` per step),
  `ur3_draw/runtime/brush_ink.py` (the tool's yaw to `FootprintModel.set_yaw`), `ur3_draw/runtime/canonical_output.py`
  (the planned and executed yaw arrays)
- `scripts/report_planning.py` (rebuild and replay with yaw), `scripts/write_glyphs.py`
- `docs/ur3_brush.md`

### Structures

`BrushPlan.yaw` (T,) rad offset from `pen_yaw`; arrays `yaw_planned` and `yaw` in the episode.

### Affected Modules

Target building; episode runner; runtime ink; reports.

### Dependencies

Phase 5.

### Observation

- Plans without twist (every existing configuration) bitwise unchanged, kinematic and dragged.
- Reachability: IK success, elbow and wrist margins and joint limits over the canvas for yaw offsets of ±30 / ±60 /
  ±90°, against `pen_yaw` alone.
- A synthetic twist plan (yaw steps and ramps during strokes, 7 and 15 cm): planned vs executed yaw (error mean / p95,
  lag in rows), tip error, IK and limit counts on the arm; the ink of the dragged model under ideal tracking and on the
  arm, with the replayed ink equal to the stored mask.

## Phase 7

Phase Status: pending

Round: 6

### Goal

Entry and exit templates for the dragged model from the human-writing evidence, with a twist where the evidence
uses one (调锋 after the entry press).

### Files

- `ur3_draw/brush_planning/stroke_technique.py`, `ur3_draw/brush_planning/target_builder.py`,
  `ur3_draw/brush_planning/glyph_planner.py`, `scripts/write_glyphs.py`
- `docs/ur3_brush.md`

### Structures

`DraggedTechniqueSettings`, `StrokeTechniquePlanner.plan_dragged`.

### Affected Modules

Stroke-end technique; target building; glyph planning.

### Dependencies

Phase 6, Phase 2.

### Observation

- Per-stroke plots of handle xy, contact xy and depth against row for each entry and exit kind.
- Ideal tracking, 50 characters × 4 sources at 15 cm, a small grid over `entry_press_s`, `exit_press_s`,
  `return_length` and `taper_length`: end-disc overlap per end kind and the end shape ratios (Phase 2) against the
  glyph targets and the brush-written statistics; the chosen defaults stated with the grid.
- On the arm, 20 characters × 4 sources at 7 cm for the chosen defaults and one neighbour per setting.

## Phase 8

Phase Status: pending

Round: 7

### Goal

折, 转 and hook technique at the limb boundaries of typed strokes, with the handle twisted by the turn at 折 and
along 转 where it keeps the tip in the stroke.

### Files

- `ur3_draw/brush_planning/corner_technique.py` (new), `ur3_draw/brush_planning/target_builder.py`,
  `ur3_draw/brush_planning/glyph_planner.py`, `ur3_draw/brush_planning/__init__.py`, `scripts/write_glyphs.py`
- `docs/ur3_brush.md`

### Structures

`CornerTechniqueSettings`, `CornerTechniquePlanner`, `CornerRows`.

### Affected Modules

Corner technique; target building; glyph planning.

### Dependencies

Phase 7.

### Observation

- The share of strokes that get a corner or hook template per source, and the strokes left out (untyped
  characters, segmentations out of range, ISSUE-029 cases).
- Ideal tracking, 50 characters rich in 折 and 钩 × 4 sources at 15 cm, with and without corner technique, a small
  grid over `fold_press_s`, `hook_press_s` and `hook_back`: 折 outer-corner and hook-bend ratios of each stroke's ink
  against its own target, the hook direction measured on the ink, and the brush-written statistics; whole-glyph
  overlap; overlays inspected.

## Phase 9

Phase Status: pending

Round: 8

### Goal

Measured comparison of the current model and planner against the dragged model and the new planner, with videos.

### Files

- `scripts/report_planning.py` (corner records and shape tables if needed)
- `docs/ur3_brush.md` (results)

### Structures

None new.

### Affected Modules

Reports; documentation.

### Dependencies

Phase 8.

### Observation

- Ideal tracking: 300 GB2312 level-1 characters (`runs/technique_eval/phase5/chars300_seed0.txt`) × 4 sources × 7
  and 15 cm. Arm: 60 characters (`chars60_arm.txt`) × 4 sources × both boxes. Configurations: kinematic with `none`
  and `ends`; dragged with the existing planner and with the new planner. Per source and box: whole-glyph and
  end-disc overlap, the shape ratios against the glyph targets and the brush-written statistics, steps per
  character, tracking errors; the sensitivity of the dragged results to `k_lag` and `press_ratio` on a subset.
- Contact sheets of the same characters across configurations, inspected.
- Arm videos (LXGW WenKai, 15 cm) of 永, 口 (横折), 心 (卧钩) and 我 (斜钩) for the kinematic `ends` and the dragged
  new planner; rebuilt ink equal to the stored paper mask.
