# Plan

Plan Status: completed

# Problem

## Current

- The learned stroke policy (`docs/brush_learning.md`) is a residual over a centreline follower: Kai hanzi IoU
  0.789, other scripts 0.821, invented glyphs 0.787 under ideal tracking. The glyph planner reaches 0.869 on the
  same hanzi; agent-edited programs reached an arm IoU of about 0.95 on seven characters.
- The planner needs strokes with outlines and medians (Make Me a Hanzi); it has not been run on other scripts or
  invented glyphs. Its plans have no yaw changes.

## Problem

The policy starts from a weak controller (follower 0.570 on hanzi) and corrects only locally, so it ends below the
planner; the planner's knowledge (press inversion, contact path, stroke-end techniques) is not used.

## Goal

A residual policy over the planner's plan: the planned handle poses of the next steps in, an offset from the plan
out, so that the policy with a zero residual is the planner and the corrected plan can be exported. Measured on the
three glyph sets (hanzi, other scripts, invented) against the planner, under ideal tracking and on the arm; the
planner made to run on any glyph through the skeleton strokes; and, per glyph, the plan optimised through the world
model with each step checked in the stepper.

# Structure

## Modules

- Planned glyphs (`ur3_draw/brush_learning/planned_glyph.py`): the planner's `BrushPlan` of a glyph as canvas-frame
  pose rows, with the glyph target.
- Skeleton glyphs (`ur3_draw/brush_learning/skeleton_glyph.py`): skeleton strokes as a `Glyph` (outline and median per
  stroke) for the planner.
- Plan observation and base (`plan_observation.py`, `plan_follower.py`): the plan lookahead in the observation, the
  base action that tracks the plan.
- Plan rollout (`plan_rollout.py`): a controller writing a planned glyph in a stroke stepper.
- Plan training (`plan_snapshots.py`, `plan_bptt.py`, `plan_pool.py`): Dyna snapshots with plan rows, BPTT through
  the world model, the training pool of planned glyphs.
- Scripts: `scripts/brush_learning_plan_*.py`.

## Responsibilities

The planner decides the plan; the policy decides the offsets; the stepper decides the ink.

## State Ownership

Plans and pools: files under `runs/brush_learning/plan/`, each written by one script. Model weights: training
script.

# Interface

## Interfaces

- `PlannedGlyphBuilder.build(glyph) -> PlannedGlyph` (rows (T, 3) mm, target).
- `SkeletonGlyph.glyph(name, mask) -> Glyph`.
- `plan_base_action(vector) -> action`; `PlanRollout.run(planned, controller) -> PlanRecord`.
- `PlanBpttTrainer.train(...)`.

## Inputs

Brush config, glyph sources, the parametric world model.

## Outputs

Plans, policies, evaluation tables and figures under `runs/brush_learning/plan/`; `docs/brush_learning.md`.

## State Changes

None to existing modules' defaults.

# Flow

## Main Flow

Glyph → planner plan → canvas rows → rollout with base + residual; training: pool of planned glyphs → snapshots →
imagined rollouts → actor update.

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

Planned glyphs in the canvas frame and the plan-tracking base; the zero residual reproduces the planner.

### Files

`ur3_draw/brush_learning/{planned_glyph,plan_observation,plan_follower,plan_rollout}.py`,
`scripts/brush_learning_plan_check.py`.

### Structures

`PlannedGlyph`, `PlanObservation`, `PlanRecord`.

### Affected Modules

Brush-learning package.

### Dependencies

None.

### Observation

Stepper IoU of the replayed plans against the planner's replay IoU on the 12 evaluation hanzi.

## Phase 2

Phase Status: completed

Round: 2

### Goal

The planner on any glyph through skeleton strokes; planner baselines on other scripts and invented glyphs.

### Files

`ur3_draw/brush_learning/skeleton_glyph.py`, `scripts/brush_learning_plan_check.py`.

### Structures

None.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 1.

### Observation

Planner IoU, precision, recall on the other-script and invented sets; overlay sheets.

## Phase 3

Phase Status: completed

Round: 3

### Goal

The residual policy over the plan, trained by BPTT through the world model on a pool of planned glyphs.

### Files

`ur3_draw/brush_learning/{plan_snapshots,plan_bptt,plan_pool}.py`, `ur3_draw/brush_learning/stroke_policy.py`,
`scripts/brush_learning_plan_train.py`, `scripts/brush_learning_plan_eval.py`.

### Structures

`PlanSnapshotBuffer`, `PlanBpttTrainer`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 2.

### Observation

Glyph IoU, precision, recall of planner and policy on the three sets; training curves.

## Phase 4

Phase Status: completed

Round: 4

### Goal

Per-glyph optimisation of the plan through the world model: the offsets of every plan row, from the planner's plan
or from the plan policy's corrected plan, improved by the gradient of the imagined glyph return, each step accepted
only when the real stepper replay improves (the open-loop imagination of a whole glyph otherwise drifts from the
stepper after about ten steps: 中 0.921 then 0.898 against an imagined return still rising).

### Files

`ur3_draw/brush_learning/plan_optimiser.py`, `scripts/brush_learning_plan_eval.py`.

### Structures

`PlanOptimiser`, `OptimiserSettings`, `OptimisedPlan`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 3.

### Observation

Glyph IoU of the optimised plans on the three sets against the planner and the plan policy; optimisation time.

## Phase 5

Phase Status: completed

Round: 5

### Goal

Planner, plan policy and optimised plans on the arm (actions anchored at the tip: a plan replays open-loop);
corrected plans exported.

### Files

`scripts/brush_learning_plan_eval.py`.

### Structures

None.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 4.

### Observation

Arm IoU against stepper IoU for each.

## Phase 6

Phase Status: completed

Round: 6

### Goal

Documentation of the verified results.

### Files

`docs/brush_learning.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Documentation.

### Dependencies

Phases 1–5.

### Observation

Every number traceable to a file under `runs/brush_learning/plan/`.
