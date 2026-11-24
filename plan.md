# Plan

Plan Status: completed

# Problem

## Current

The first pass of the four directions runs end to end on the simulated arm (previous plan, `git show d1049d9:plan.md`).
What each part rests on, and how far the arm result is from the plan:

- Brush, agent rounds (正楷, `makemeahanzi`, 永我心天风大, dragged model, contact path, reverse / return moves): the agent
  and the automatic correction judge each round by ideal replay (IoU 0.885 → 0.905). On the arm the same plans reach
  0.812 → 0.835: strokes thinner and shifted towards the inside of bends, hook corners and feet wrong under both
  corrections (ISSUE-053). The rounds never see the arm's ink.
- Arm tracking: the simulated UR3 follows 20 Hz targets (BURGER's control rate) with `general` position servos (kp 1000
  / kv 100 shoulder and elbow, kp 300 / kv 30 wrists, `docs/ur3_scene.md`); the real arm is commanded at 30 Hz by its
  own controller. Every lag the plans compensate (pencil contour landings and corners: hold 6 rows, contours 1 mm per
  row; brush bends) is the simulated servo's lag. How it compares with the real arm's is unknown.
- Pencil grades: HB is the calibrated pencil; 2B and 4B parameters are derived from lead composition and are
  assumptions; measured data found so far covers HB–2B only (`docs/ur3_pencil.md` → Grades); the layer model reads
  low (ISSUE-050).
- Tip wear: the tip stays a disk whose radius grows at `dull_rate` 1e-8 m per graphite unit up to 1 mm; sharpening
  restores it and shortens the pencil by 0.5 mm. All three values are set, not measured. A real worn tip is a flat
  facet: the line width depends on the stroke direction against the facet and on how the pencil is turned.
- Camera feedback: `cam_high` renders are ideal (no sensor noise, lens distortion, vignetting or exposure change; one
  fixed light). `PaperView` reads them within r ≥ 0.9986 (2 mm blur), and the camera resolves the paper at about
  0.6 mm per pixel. The camera-fed loop overdraws the darkest areas: 486 strokes against 328, the last 11 of 16
  readings each raise the mean darkness by about 0.0001 (ISSUE-054).

## Problem

Each direction now works on parameters and models chosen for a first pass. Where they differ from the real pencil,
brush, camera and arm is either unmeasured (wear, grades beyond 2B, arm lag, sensor) or measured and uncorrected
(brush on the arm, camera-fed overdraw). Plans tuned against these models carry their errors to a real rig.

## Goal

One step closer to the real setup in every direction, each step measured against a stated reference:

- G0, references: values for the real pencil grades, lead wear and sharpening, the D435i colour sensor and the UR3's
  tracking under streamed position commands, each with its source (published measurements, manufacturer data,
  community measurements, or the real arm's deployment code read without running anything); values without a source
  stay marked as assumptions.
- G1, arm tracking: the simulated arm's lag on a stroke-like path compared with the real controller's; the servo
  settings changed to match when the reference gives it. Observed: tip lag at 20 and 40 mm/s, corner cut on a 90°
  corner, before and after, against the reference.
- G2, pencil grades: HB, 2B, 4B parameters and layer tables refitted to the references; observed: darkness against
  force and layers per grade against the reference curves.
- G3, tip wear: wear rate and sharpening from the references, and a worn tip with a flat facet whose line width depends
  on the stroke direction; observed: width and darkness along a long run per direction, against the references.
- G4, camera: a sensor model on the feedback image (noise, lens distortion, vignetting, exposure) from the D435i
  references, and a `PaperView` that undistorts and flat-fields; observed: corner error and darkness accuracy with
  the sensor model on and off.
- G5, camera-fed loop: a step stops adding lines to an area whose deficit the previous group barely changed (ISSUE-054);
  observed: camera-fed arm copies against replay-fed ones (strokes, rows, tone against the goal).
- G6, brush on the arm: landing and bend compensation for the arm's lag in the brush rows, then agent rounds judged by
  the arm's ink; observed: arm IoU, precision, recall, hook-corner errors on 永我心天风大 against the replay-judged rounds.

Constraints checked against the goal:
- The GPU free-memory guard of arm runs (`MIN_FREE_MIB`, PROJECT.md) applies to every arm run; kept.
- The real arm's host is read only for references: nothing that drives a robot is started there (PROJECT.md).
- Replay-fed defaults stay reproducible: every model change is a parameter with today's value available, and the
  plan snapshot (`runs/sketch/consolidate/plan_snapshot.py`) is rerun after each.
- Real samples (scans of pencil ramps, images from the real D435i, logs of the real arm) would replace literature
  values where given; none are in the repository (→ Decisions).

## Decisions

1. References come from published and community measurements and from the real arm's deployment code (read only),
   unless real samples are provided.
2. Each phase changes one model and re-measures; tuning beyond the reference is not part of this plan.
3. Flow first: every model change is an option whose default keeps today's behaviour; each is measured against
   today's, and which become defaults is decided afterwards.
4. Arm (G1): the real rig's only recorded control is speedJ at 30 Hz (`docs/real_references.md`); the simulated arm
   gets a command delay matching its measured response, an assumption until the drawing controller of the real rig is
   chosen.
5. Tip wear (G3): the simulated pencil is vertical, so a worn tip stays a round flat face; the elliptical facet of the
   references needs a tilted pencil and is left out. The radius grows by the cone geometry of a wear volume ∝ force ×
   sliding length (Archard), at a per-grade rate from the references (assumed within their range).
6. Camera (G4): the stored distortion coefficients of the real camera are zero, so `PaperView` cannot undistort from
   them; it flat-fields with a blank-paper image, and the distortion's effect is measured.

# Structure

## Modules

- References: `docs/real_references.md`.
- Arm servo model: the UR3 scene's joint actuators (`ur3_draw/scene/`), `ur3_draw/runtime/drawing_rig.py`.
- Pencil grades: `configs/pencil_grades.json`, `configs/pencil_layers.json`, `scripts/probe_pencil.py`.
- Pencil tip and graphite deposit: `ur3_draw/pencil/pencil_tip.py`, `ur3_draw/pencil/graphite_canvas.py`,
  `ur3_draw/runtime/pencil_ink.py`, `configs/pencil.json`.
- Camera sensor and paper view: `ur3_draw/runtime/sensor_model.py` (new), `ur3_draw/runtime/camera_renderer.py`,
  `ur3_draw/runtime/paper_view.py`, `configs/paper_view.json`, `configs/sensor.json` (new).
- Loop planner: `ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/force_regions.py`.
- Brush rows and refinement: `ur3_draw/brush_planning/target_builder.py`, `scripts/refine_glyphs.py`.

## Responsibilities

- References: the only place values from outside the simulation are recorded, each with its source.
- Arm servo model: how the simulated joints follow commanded targets.
- Pencil tip: the held pencil's shape (radius, facet width and orientation, length); graphite canvas: what a contact
  of that shape deposits.
- Sensor model: turns a rendered image into what the D435i would deliver; paper view: inverts the geometric and
  photometric parts it can calibrate.
- Loop planner: when a step stops.
- Brush rows: the rows of a glyph, including holds and slowdowns for the arm's lag; refinement: rounds of adjustment
  records judged by a chosen ink (replay or arm).

## State Ownership

- Facet orientation and width: `PencilTip` (state of the held pencil, as radius and length today).
- Sensor noise seed and calibration: `SensorModel` (per renderer), `PaperView` (its distortion and flat field).
- Per-area deficit history of a loop step: `LoopPlanner.plan` (local to one plan).
- Servo settings: the scene specification; read by the rig.

# Interface

## Interfaces

```text
# docs/real_references.md
tables of values with source, unit, conditions; assumptions marked

# ur3_draw/pencil/pencil_tip.py (changed)
PencilTip(grade, length, wear_model, cone_half_angle_deg)   # wear_model "graphite" (today) | "archard"
PencilGrade.archard_rate, lead_radius ; PencilConfig.wear_model, cone_half_angle_deg

# ur3_draw/runtime/drawing_env.py (changed)
UR3DrawingEnv(..., command_delay: int) ; UR3BackendConfig.command_delay

# ur3_draw/runtime/sensor_model.py (new)
SensorSettings.load(path) ; SensorModel(settings, seed).apply(image) -> image

# ur3_draw/runtime/paper_view.py (changed)
PaperView(camera, size, calibration, paper_shape, flat: np.ndarray | None)   # LensModel in sensor_model.py
ArmCameraSource(..., sensor: SensorSettings | None, sensor_seed)

# ur3_draw/sketch_planning/loop_planner.py (changed)
LoopSettings.min_gain: float   # a step's area stops when the previous group lowered its deficit by less

# ur3_draw/brush_planning/target_builder.py (changed)
ArmLagSettings(landing_dwell, bend_dwell, bend_angle, bend_window, bend_spacing) ; BrushTargetBuilder(..., arm_lag)

# scripts/refine_glyphs.py (changed)
next --ink replay|arm   # rounds judged by the arm's ink
```

## Inputs

References (G0); the four sketch test targets; 永我心天风大 at 7 cm.

## Outputs

Configs refitted to references; measurement tables in `docs/`; open gaps in `issues.md`.

## State Changes

The held pencil gains a facet; feedback images pass through the sensor model when it is on.

# Flow

## Main Flow

1. References are gathered (G0) and recorded with sources.
2. Each model is changed to its reference and re-measured on its own (arm servo, tip and deposit, grades, sensor).
3. The loop stop rule is tested with the realistic camera; the brush lag compensation with the realistic servo.
4. Agent brush rounds run on the arm's ink with the compensated rows.

# Code Mapping

## Modules

As Structure → Modules.

## Interfaces

As Interface → Interfaces, file per block.

## State

Facet: `ur3_draw/pencil/pencil_tip.py`; sensor seed: `ur3_draw/runtime/sensor_model.py`; servo settings: the scene
specification under `ur3_draw/scene/`; loop deficit history: `ur3_draw/sketch_planning/loop_planner.py`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

References (G0), done: graphite pencil grades (darkness or reflectance against pressure and layers, HB to 4B), lead wear
(lead used per length of line, tip and facet growth, length a sharpener removes), the D435i colour sensor (noise,
distortion coefficients, vignetting, exposure behaviour), the UR3's tracking of streamed joint or pose targets (servo
gain, look-ahead time, delay; the real arm's deployment settings read without running anything).

### Files

`docs/real_references.md`, `issues.md` (unverified values).

### Structures

None.

### Affected Modules

None (records).

### Dependencies

None.

### Observation

Every value has a source and its conditions; values without one are listed as assumptions.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Arm tracking (G1): tip lag and corner cut of the simulated servo against the reference; the servo settings changed to
match where the reference gives the real response; the pencil corner hold rechecked.

### Files

`ur3_draw/scene/` (joint actuator settings), `ur3_draw/runtime/drawing_rig.py`, `docs/ur3_scene.md`.

### Structures

None new.

### Affected Modules

Arm servo model.

### Dependencies

Phase 1.

### Observation

Tip lag at 20 and 40 mm/s and the cut of a 90° corner, before and after, against the reference; contour off-path and
corner cut of still_life_012 with the current hold.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Tip wear (G3): the tip radius grows as a worn cone, r = (r0³ + 3 V tan α / π)^(1/3), with the wear volume
V = rate(grade) × force × sliding length; rates, cone half-angle, largest radius and sharpening shortening from the
references (Decision 5).

### Files

`ur3_draw/pencil/pencil_tip.py`, `ur3_draw/pencil/graphite_canvas.py`, `ur3_draw/runtime/pencil_ink.py`,
`configs/pencil.json`, `docs/ur3_pencil.md`.

### Structures

Wear parameters of the grade (`PencilGrade`) and the pencil (`configs/pencil.json`).

### Affected Modules

Pencil tip and graphite deposit.

### Dependencies

Phase 1.

### Observation

Line width and darkness along a 2 m run at 3 and 6 N per grade, against the radius the references give; with the
new wear off, deposits equal today's.

## Phase 4

Phase Status: completed

Round: 2

### Goal

Camera sensor (G4): a sensor model from the references applied to feedback images (tone range, noise, uneven light,
blur, lens distortion); a `PaperView` flat field from a blank-paper image (Decision 6).

### Files

`ur3_draw/runtime/sensor_model.py`, `configs/sensor.json`, `ur3_draw/runtime/camera_renderer.py`,
`ur3_draw/runtime/paper_view.py`, `configs/paper_view.json`, `scripts/check_paper_view.py`, `docs/paper_view.md`.

### Structures

`SensorSettings`, `SensorModel`, `LensModel`.

### Affected Modules

Camera sensor and paper view.

### Dependencies

Phase 1.

### Observation

Corner error and darkness accuracy (r, MAE, dark bias) with the sensor model off, on, and on with the flat field;
distortion at the two reference sizes.

## Phase 5

Phase Status: completed

Round: 3

### Goal

Pencil grades (G2): grade parameters and layer tables refitted to the references with the deposit of Phase 3.

### Files

`configs/pencil_grades.json`, `configs/pencil_layers.json`, `scripts/probe_pencil.py`, `docs/ur3_pencil.md`.

### Structures

None new.

### Affected Modules

Pencil grades.

### Dependencies

Phases 1, 3.

### Observation

Darkness against force and layers per grade against the reference curves; replays of the four test targets with
grades.

## Phase 6

Phase Status: completed

Round: 3

### Goal

Camera-fed loop (G5): a step stops adding lines where its previous group lowered the deficit by less than `min_gain`.

### Files

`ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/force_regions.py`, `scripts/write_sketches.py`,
`docs/sketch_planning.md`.

### Structures

`LoopSettings.min_gain`.

### Affected Modules

Loop planner.

### Dependencies

Phase 4.

### Observation

Camera-fed arm copies of still_life_012 and one museum target with the sensor model, against replay-fed copies:
strokes, rows, tone against the goal; replay-fed plans with `min_gain` 0 equal today's.

## Phase 7

Phase Status: completed

Round: 3

### Goal

Brush lag compensation (G6, first part): holds where a stroke lands and on sharp bends, and a slower step through
bends, as the pencil's contour hold.

### Files

`ur3_draw/brush_planning/target_builder.py`, `scripts/write_glyphs.py`, `docs/ur3_brush.md`.

### Structures

`MotionSettings.landing_dwell`, `bend_dwell`, `bend_angle`.

### Affected Modules

Brush rows.

### Dependencies

Phase 2.

### Observation

Arm against replay on 永我心天风大 (IoU, recall, offset towards the inside of bends, hook corners) per setting.

## Phase 8

Phase Status: completed

Round: 4

### Goal

Agent brush rounds judged by the arm's ink (G6, second part), from the compensated rows.

### Files

`scripts/refine_glyphs.py`, `docs/ur3_brush.md`.

### Structures

None new.

### Affected Modules

Brush refinement.

### Dependencies

Phase 7.

### Observation

Arm IoU, precision, recall and end-disc overlap per round for the agent and the automatic correction judged by the
arm's ink, against the replay-judged rounds of the previous plan.

## Phase 9

Phase Status: completed

Round: 5

### Goal

Records.

### Files

`docs/`, `PROJECT.md`, `issues.md`, `opportunities.md`, `runs/sketch/EXPERIMENTS.md`.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phases 2–8.

### Observation

Docs hold each phase's measured tables against its reference; remaining gaps in `issues.md`.
