# Plan

Plan Status: completed

# Problem

## Current

- Brush glyphs are written by the glyph planner (`GlyphPlanner` → `BrushPlan`) and, for the seven characters of the
  agent rounds, by agent-edited stroke programs. Ink-alone (replay) IoU of the planner is about 0.84 on 永 / 我
  (`runs/realism/round1/replay_fix/brush_after/measures.jsonl`); agent programs reach an arm IoU of about 0.95 after
  several rounds per character (`docs/ur3_brush.md` → Stroke programs, Tilt techniques).
- Each new character needs new planning or new agent rounds; nothing learned carries over to other characters or
  scripts.

## Problem

There is no controller that maps a local target shape and the brush's state to the next handle motion, so writing an
arbitrary glyph (any script, also glyphs that do not exist) needs per-glyph work.

## Goal

A short-horizon stroke policy: privileged brush state, the local ink and target patches and the next reference
points in, the handle's pose change out. It is trained through a learned world model of the brush (next brush state
and the new ink in a window around the handle), fitted on transitions of the current simulation, in the manner of
SuperMimic (short-window model fit, BPTT through imagined rollouts with a critic). Measured on strokes and glyphs it has
not seen (other characters, other scripts, random shapes): IoU, precision and recall of the ink against the target,
under ideal tracking and with the arm, beside the current planner on the same glyphs.

# Structure

## Modules

- Ink sub-steps (`ur3_draw/runtime/ink_substeps.py`): the rule that splits one control step into footprint updates,
  shared by `BrushInk` and the brush stepper.
- Brush state read-out (`DraggedFootprintModel.state()`): the contact, deflection, press level and anchor.
- Brush stepper (`ur3_draw/brush_learning/brush_stepper.py`): footprint model + paper raster + ink sub-steps, numpy,
  ideal tracking of the commanded handle pose; the true environment of the learning loop.
- Stroke sampler (`stroke_sampler.py`): random handle programs whose ink becomes hindsight targets.
- Transition recorder (`transition_recorder.py`): brush states, actions and the footprints of every sub-step.
- World model (`world_model.py`, torch): brush-state transition and an implicit occupancy decoder of the step's new
  ink in handle-relative coordinates.
- Imagined canvas and reward (`imagined_canvas.py`, `stroke_reward.py`).
- Stroke policy (`stroke_policy.py`): observation encoder, actor, critic; training by behaviour cloning on hindsight
  programs (`policy_bc.py`) and BPTT through the world model (`policy_bptt.py`).
- Rollout and glyph targets (`policy_rollout.py`, `glyph_strokes.py`): the policy in the brush stepper and on the arm.

## Responsibilities

- The stepper decides what ink a handle motion makes; the world model only predicts it.
- The sampler decides the training distribution of targets; the glyph module decides evaluation targets.
- Training scripts own model files; nothing else writes them.

## State Ownership

- Brush bristle state: `DraggedFootprintModel` (read through `state()`).
- Paper ink of the learning loop: the stepper's `PaperRaster`.
- Transition data, model weights and evaluation outputs: files under `runs/brush_learning/`, each written by one
  script.

# Interface

## Interfaces

- `InkSubsteps.split(previous, current) -> list[SubstepPose]`.
- `DraggedFootprintModel.state() -> DraggedBrushState`.
- `BrushStepper.reset(handle_mm, height_mm)`, `step(action) -> StepRecord`, `state_vector()`, `window(...)`.
- `StrokeSampler.sample(rng) -> HandleProgram`.
- `BrushWorldModel.step(state, action) -> (next_state, occupancy_fn)`.
- `StrokePolicy.act(observation) -> action`, `critic(observation) -> value`.

## Inputs

Brush configs `configs/brush_dragged.json` (and the leaned variant later); glyph sources (`data/glyph_sources/`).

## Outputs

Transition shards, model weights, evaluation tables and figures under `runs/brush_learning/`; `docs/brush_learning.md`.

## State Changes

None to existing defaults: `BrushInk` keeps its ink bit for bit after the sub-step extraction.

# Flow

## Main Flow

1. Sampler → stepper → recorder: transitions of random handle programs.
2. World-model fit on k-step windows of the recorded transitions.
3. Policy: behaviour cloning on hindsight programs, then a Dyna loop: policy rollouts in the stepper add data, the
   world model is refitted, the policy is updated by BPTT over H imagined steps with a critic.
4. Evaluation in the stepper (held-out hindsight strokes, glyphs of fonts and other scripts) and on the arm.

# Code Mapping

## Modules

As in Structure → Modules; new package `ur3_draw/brush_learning/`, scripts `scripts/brush_learning_*.py`.

## Interfaces

As in Interface → Interfaces, in the files named there.

## State

As in Structure → State Ownership.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Brush stepper, stroke sampler and transition data.

### Files

`ur3_draw/runtime/ink_substeps.py`, `ur3_draw/runtime/brush_ink.py`, `ur3_draw/brush/dragged_footprint.py`,
`ur3_draw/brush_learning/{__init__,brush_stepper,stroke_sampler,transition_recorder}.py`,
`scripts/brush_learning_collect.py`.

### Structures

`SubstepPose`, `DraggedBrushState`, `StepRecord`, `HandleProgram`.

### Affected Modules

Brush runtime (sub-step extraction only), brush footprint (read-out only), new brush-learning package.

### Dependencies

None.

### Observation

Stepper ink equals `BrushInk` replay ink of the same rows (mask difference 0); both default-identity checks unchanged;
transition counts, collection rate, depth and speed histograms.

## Phase 2

Phase Status: completed

Round: 2

### Goal

World model and its fit.

### Files

`ur3_draw/brush_learning/{world_model,world_model_fit,footprint_occupancy}.py`, `scripts/brush_learning_fit_wm.py`.

### Structures

`BrushWorldModel`, `WorldModelReport`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 1.

### Observation

Held-out one-step and k-step (k = 8) state errors; occupancy IoU of the step's new ink, per step and along 8-step
open-loop rollouts; training time and GPU memory.

## Phase 3

Phase Status: completed

Round: 3

### Goal

Stroke policy: behaviour cloning, then BPTT through the world model with a critic in a Dyna loop.

### Files

`ur3_draw/brush_learning/{imagined_canvas,stroke_reward,stroke_policy,policy_bc,policy_bptt,policy_rollout}.py`,
`scripts/brush_learning_train_policy.py`, `scripts/brush_learning_eval_strokes.py`.

### Structures

`StrokeTask`, `PolicyObservation`, `StrokePolicy`, `StrokeEvaluation`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 2.

### Observation

Stepper IoU, precision, recall per held-out hindsight stroke: oracle program, naive centreline follower, BC policy,
BPTT policy; training curves and time.

## Phase 4

Phase Status: completed

Round: 4

### Goal

Glyphs: font glyphs of characters not in any earlier round, other scripts and random shapes, written stroke by stroke
by the policy in the stepper, beside the current planner's replay ink.

### Files

`ur3_draw/brush_learning/glyph_strokes.py`, `scripts/brush_learning_eval_glyphs.py`.

### Structures

`GlyphTask`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 3.

### Observation

Glyph IoU, precision, recall against the outline mask (4 px/mm) for the policy and the planner; overlay figures.

## Phase 5

Phase Status: completed

Round: 5

### Goal

The policy closed-loop on the arm (row-by-row `SegmentRunner`), brush state read from the episode's ink.

### Files

`ur3_draw/runtime/brush_ink.py` (state read-out), `ur3_draw/brush_learning/arm_rollout.py`,
`scripts/brush_learning_eval_arm.py`.

### Structures

`ArmRollout`.

### Affected Modules

Brush runtime (read-out only), brush-learning package.

### Dependencies

Phase 4.

### Observation

Arm IoU against the stepper IoU of the same glyphs; tracking error; limit report.

## Phase 6

Phase Status: completed

Round: 6

### Goal

Documentation of the verified results.

### Files

`docs/brush_learning.md`, `PROJECT.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Documentation.

### Dependencies

Phases 1–5.

### Observation

Every number in the doc traceable to a file under `runs/brush_learning/`.
