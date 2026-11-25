# Plan

Plan Status: completed

# Problem

## Current

- Brush writing is compared in several variants (`docs/brush_learning.md`): the glyph planner, residual policies over
  a centreline follower and over the plan, and per-glyph plan optimisation through the world model. All of them move
  a vertical handle (x, y, depth); the planner writes no twist and no lean.
- The stroke-program pipeline (`scripts/program_glyphs.py`, `docs/ur3_brush.md` → Stroke programs, Tilt techniques)
  already carries twist, lean and lean azimuth per keypoint, the leaned footprint (`configs/brush_dragged_lean.json`)
  and tilt macros; tilts were applied by agents only.
- Hanzi targets are Make Me a Hanzi (thin Kai); the brush-Kai font Ma Shan Zheng (registered strokes) has thicker
  strokes where the variants differ more (planner IoU 0.860, plan optimisation 0.921 on 12 characters).

## Problem

The learned corrections stay small (p1 residual 0.12 mm mean, plan offsets 0.58 mm) because they move a 3-axis
vertical handle along the planner's structure; the handle's orientation, which brush technique needs, is not an
action of any controller but the agents'.

## Goal

Three schemes, all with a 6-axis handle pose (position x, y, press depth; orientation twist about the handle axis and
lean as a 2-D vector) as the action, on Ma Shan Zheng hanzi (the default Chinese target from now on), under ideal
tracking (the arm is left for later):

- A. the pure algorithmic planner, writing 6-axis rows (its orientation by rule);
- B. the planner improved by agent rounds on 6-axis stroke programs;
- C. the planner corrected by a SuperMimic-style residual policy trained through a 6-axis world model, the residual
  either per step or as a conditional velocity field over the normalised glyph square.

Measured: glyph IoU, precision, recall, stroke-end shapes, against each other on the same characters. The other
variants (centreline residual, per-glyph plan optimisation) are not developed further.

# Structure

## Modules

- 6-axis pose (`ur3_draw/brush_learning/pose6.py`): the pose and action layout, limits, conversion to the footprint
  model's yaw and lean (world frame) and to `ToolOrientation`.
- 6-axis stepper (`brush_stepper.py`): the leaned dragged-contact brush with twist and lean per ink sub-step, as
  `BrushInk`.
- 6-axis plans (`planned_glyph.py`, `ur3_draw/brush_learning/orientation_rules.py`): planner rows with orientation;
  the rule-based orientation of scheme A.
- 6-axis data and world model (`stroke_sampler.py`, `transition_recorder.py`, `world_model.py`, fit and eval): random
  6-axis programs; the model with orientation in state and action.
- Residual policies (`plan_observation.py`, `plan_follower.py`, `stroke_policy.py`, `plan_bptt.py`,
  `ur3_draw/brush_learning/velocity_field.py`): the per-step residual and the velocity-field residual.
- Agent rounds (`scripts/program_glyphs.py` with the leaned brush, round records under `runs/brush_learning/six_axis/`).
- Comparison (`scripts/brush_learning_schemes.py`).

## Responsibilities

The stepper decides the ink; the planner and its rules decide scheme A's rows; agents decide scheme B's programs; the
residual policy decides scheme C's corrections.

## State Ownership

Bristle state: `DraggedFootprintModel`. Pose and orientation of the learning loop: the stepper. Data, models, agent
records and results: files under `runs/brush_learning/six_axis/`, each written by one script or round.

# Interface

## Interfaces

- `Pose6` (x, y, depth mm; twist rad; lean vector rad, canvas frame) and `Action6` (its change per control step).
- `BrushStepper.reset(pose6)`, `step(action6)`.
- `PlannedGlyph.rows` (T, 6); `OrientationRules.apply(planned) -> PlannedGlyph`.
- `BrushWorldModel` with 6-axis state and action.
- `StrokeActor(base="plan", residual="step" | "field")`.

## Inputs

`configs/brush_dragged_lean.json`, glyph sources (Ma Shan Zheng registered), the planner settings of
`refine_glyphs.py prepare`.

## Outputs

Under `runs/brush_learning/six_axis/`; `docs/brush_learning.md`.

## State Changes

The learning stepper's pose becomes 6-axis; with zero orientation it writes the 3-axis ink bit for bit.

# Flow

## Main Flow

Glyph (Ma Shan Zheng) → planner → 6-axis rows (A) → agent rounds (B) / residual policy through the 6-axis world model
(C) → stepper ink → comparison.

# Code Mapping

## Modules

As in Structure → Modules.

## Interfaces

As in Interface → Interfaces.

## State

As in Structure → State Ownership.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

The 6-axis pose and action, the 6-axis stepper with the leaned brush, and 6-axis plan rows; Ma Shan Zheng as the
default hanzi source of the brush-learning scripts.

### Files

`ur3_draw/brush_learning/{pose6,brush_stepper,planned_glyph,plan_rollout}.py`, `scripts/brush_learning_check_stepper.py`.

### Structures

`Pose6`, `Action6`.

### Affected Modules

Brush-learning package.

### Dependencies

None.

### Observation

Stepper ink against `BrushInk` for random 6-axis programs (differing pixels); zero orientation equal to the 3-axis
stepper.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Scheme A: the planner's 6-axis rows on Ma Shan Zheng hanzi, vertical and with rule-based orientation.

### Files

`ur3_draw/brush_learning/orientation_rules.py`, `scripts/brush_learning_schemes.py`.

### Structures

`OrientationRules`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 1.

### Observation

IoU, precision, recall, overlays of A (vertical, rules) on 3 characters, then the 12.

## Phase 3

Phase Status: completed

Round: 2

### Goal

6-axis transitions and world model.

### Files

`ur3_draw/brush_learning/{stroke_sampler,transition_recorder,transition_shard,world_model,world_model_fit,world_model_eval,footprint_occupancy}.py`,
`scripts/brush_learning_collect.py`, `scripts/brush_learning_fit_wm.py`.

### Structures

6-axis `EpisodeTransitions`, `BrushWorldModel`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 1.

### Observation

Held-out step and k-step occupancy IoU, whole-episode ink IoU, state errors, by lean range.

## Phase 4

Phase Status: completed

Round: 3

### Goal

Scheme B: agent rounds on 6-axis stroke programs of Ma Shan Zheng hanzi under ideal tracking.

### Files

Round records under `runs/brush_learning/six_axis/agent/`; `scripts/program_glyphs.py` only if a 6-axis gap appears.

### Structures

None.

### Affected Modules

Stroke programs (use only).

### Dependencies

Phase 2.

### Observation

IoU per round per character, 3 characters first, then the 12.

## Phase 5

Phase Status: completed

Round: 3

### Goal

Scheme C: residual policies over scheme A's plan, trained through the 6-axis world model; per-step and
velocity-field residuals.

### Files

`ur3_draw/brush_learning/{plan_observation,plan_follower,stroke_policy,plan_bptt,plan_snapshots,plan_pool,velocity_field}.py`,
`scripts/brush_learning_plan_train.py`.

### Structures

`VelocityFieldResidual`.

### Affected Modules

Brush-learning package.

### Dependencies

Phases 2 and 3.

### Observation

Validation IoU curves; held-out IoU of both residual forms; small runs first.

## Phase 6

Phase Status: completed

Round: 4

### Goal

The three schemes compared on the same characters; documentation.

### Files

`scripts/brush_learning_schemes.py`, `docs/brush_learning.md`, `issues.md`, `opportunities.md`; the superseded 3-axis
variants' modules and scripts removed (their record at commit `e27be42`).

### Structures

None.

### Affected Modules

Brush-learning package, documentation.

### Dependencies

Phases 4 and 5.

### Observation

One table and one figure per character set with A, B and C.
