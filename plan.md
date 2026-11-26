# Plan

Plan Status: approved

# Problem

## Current

- Scheme C (the planner corrected by a residual policy trained through the 6-axis world model, `docs/brush_learning.md`
  → Scheme C) reaches IoU 0.881 / 0.883 / 0.845 on the Ma Shan Zheng hanzi, other-script and invented evaluation sets
  (the planner 0.860 / 0.865 / 0.835); scheme B's per-glyph agent rounds reach 0.924 on the hanzi (ISSUE-070).
- PPO in the true stepper (batched CPU steppers) did not improve the deterministic residual on the glyphs it was
  fitted on (three settings, up to 1.8 M steps): the corrections that matter (about 0.1–0.2 mm) are smaller than the
  exploration noise.
- Evolution strategies on smooth 6-axis row offsets, judged in the true stepper, reach IoU 0.952–0.978 on seven
  evaluation glyphs (400 generations, 2–7 min per glyph on 28 processes); the remaining wrong pixels lie almost all
  within one pixel of the target's boundary (fixing those would give 0.986–0.9997).
- Distillation of ES teachers into the residual with DAgger (expert iteration, 120 new teacher glyphs per round):
  validation IoU on the seven glyphs 0.887 → 0.8995 / 0.9024 / 0.9038 after three rounds.
- The CPU steppers run about 10,000 steps/s on 28 processes; one expert-iteration round takes about 70 min.
- IoU sensitivity: on the 12 evaluation hanzi (4 px/mm, em box 70 mm) a uniform one-pixel (0.25 mm) edge error gives
  IoU 0.90–0.94; IoU 0.99 needs the ink's edge within about a tenth of a pixel of the target's on average.

## Problem

The learned correction generalises a small part of the per-glyph optimum; labels, model and policy are trained at a
scale limited by the CPU stepper; whether the brush can reach 0.99 on a glyph at all is not measured.

## Goal

The per-glyph ceiling at sub-pixel precision measured; scheme C in the SuperMimic framework (world model and BPTT)
with PPO, trained at scale on labels from iterated ES and RL, towards IoU 0.99 on the evaluation sets. Measured:
evaluation IoU per set against training scale; the per-glyph ceiling.

# Structure

## Modules

- RL environment: the brush stepper batched over CPU workers with the plan, the residual's observation and the
  reward (`ur3_draw/brush_learning/stepper_pool.py`).
- RL training: PPO on the residual policy with a value network (`ur3_draw/brush_learning/plan_ppo.py`); evolution
  strategies on per-glyph row offsets in parallel stepper replays (`ur3_draw/brush_learning/replay_farm.py`,
  `scripts/brush_learning_ceiling.py`) as the per-glyph optimum and as the teacher.
- Distillation: the per-step residual cloned from teacher rows with DAgger (`ur3_draw/brush_learning/plan_distill.py`,
  `scripts/brush_learning_plan_distill.py`); the training pool cached (`ur3_draw/brush_learning/training_pool.py`).
- GPU stepper: the brush stepper batched on the GPU (torch), writing the CPU stepper's ink
  (`ur3_draw/brush_learning/gpu_stepper.py`).
- Residual policies: larger networks and bounds (`stroke_policy.py`, `velocity_field.py`, `plan_observation.py`).
- World-model gradient: BPTT through the world model (`plan_bptt.py`), the model refitted on on-policy data
  (`world_model_fit.py`, scripts).
- Scripts: `scripts/brush_learning_plan_rl.py`, `scripts/brush_learning_schemes.py`.

## Responsibilities

The stepper decides the ink; the RL trainer and BPTT update the policy; the comparison script measures.

## State Ownership

Policies, logs and results: files under `runs/brush_learning/six_axis/rl/`, each written by one script.

# Interface

## Interfaces

Defined per phase.

## Inputs

The 6-axis world model, the training pool of `scripts/brush_learning_plan_train.py`, the evaluation sets.

## Outputs

Under `runs/brush_learning/six_axis/rl/`; `docs/brush_learning.md`.

## State Changes

None outside the brush-learning package.

# Flow

## Main Flow

Glyph → planner rows → residual policy (per step) in the batched stepper → ink and reward → PPO update (and BPTT
through the world model) → evaluation.

# Code Mapping

## Modules

As in Structure → Modules.

## Interfaces

Per phase.

## State

As in Structure → State Ownership.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

RL in the true stepper: a batched stepper environment and PPO for the per-step residual, from the BPTT residual.

### Files

`ur3_draw/brush_learning/{stepper_pool,plan_ppo}.py`, `scripts/brush_learning_plan_rl.py`.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

None.

### Observation

Throughput (steps/s); a zero residual equals the planner; IoU on 2–3 glyphs per set trained on themselves.

## Phase 2

Phase Status: active

Round: 2

### Goal

The per-glyph ceiling of plan corrections towards IoU 0.99: evolution strategies on smooth 6-axis row offsets judged in
the true stepper, then finer knots and longer searches; the wrong pixels by distance to the target's boundary.

### Files

`ur3_draw/brush_learning/replay_farm.py`, `scripts/brush_learning_ceiling.py`; results under
`runs/brush_learning/six_axis/rl/ceiling/`.

### Structures

None.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 1.

### Observation

Per-glyph IoU reached against 0.95; where the remaining pixels are.

## Phase 3

Phase Status: pending

Round: 3

### Goal

A GPU-batched brush stepper with the CPU stepper's ink, for ES, PPO and DAgger at scale.

### Files

`ur3_draw/brush_learning/gpu_stepper.py`, a check script.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 2.

### Observation

Differing pixels against the CPU stepper over random 6-axis programs and planned glyphs; steps per second.

## Phase 4

Phase Status: pending

Round: 4

### Goal

Labels at scale: ES and expert-iteration teachers for the whole training pool on the GPU stepper.

### Files

`scripts/brush_learning_ceiling.py`, `ur3_draw/brush_learning/replay_farm.py` (GPU backend).

### Structures

None.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 3.

### Observation

Teacher IoU per source; glyphs per hour.

## Phase 5

Phase Status: pending

Round: 5

### Goal

SuperMimic at scale: the world model refitted on teacher and on-policy data and enlarged; a larger residual trained on
the labels (DAgger), through the world model (BPTT) and by PPO in the GPU stepper; long runs.

### Files

`ur3_draw/brush_learning/{plan_distill,plan_bptt,plan_ppo,stroke_policy,world_model_fit}.py`, scripts.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 4.

### Observation

Evaluation IoU per set against data, parameters and training steps; each term's contribution.

## Phase 6

Phase Status: pending

Round: 6

### Goal

Evaluation of the best policies on the three sets with A and B; documentation.

### Files

`scripts/brush_learning_schemes.py`, `docs/brush_learning.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Documentation.

### Dependencies

Phase 5.

### Observation

One table and one sheet per set.
