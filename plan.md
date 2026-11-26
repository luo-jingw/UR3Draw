# Plan

Plan Status: approved

# Problem

## Current

- Scheme C (the planner corrected by a residual policy trained through the 6-axis world model, `docs/brush_learning.md`
  → Scheme C) reaches IoU 0.881 / 0.883 / 0.845 on the Ma Shan Zheng hanzi, other-script and invented evaluation sets
  (the planner 0.860 / 0.865 / 0.835); scheme B's per-glyph agent rounds reach 0.924 on the hanzi (ISSUE-070).
- The residual is trained by 16-row BPTT through the world model only, bounded to 1.5 mm and 0.75 mm per step, with a
  0.6 M-parameter actor and 4,000 iterations.
- IoU sensitivity: on the 12 evaluation hanzi (4 px/mm, em box 70 mm) a uniform one-pixel (0.25 mm) edge error gives
  IoU 0.90–0.94; IoU 0.95 needs a mean edge error below about 0.12 mm.

## Problem

The learned correction is too small and too local to reach the per-glyph optimum, and its training sees the true
brush only through snapshots.

## Goal

Scheme C at IoU ≥ 0.95 on the evaluation sets, by RL in the true brush stepper combined with the world-model gradient,
a larger policy and more training. Measured: evaluation IoU per set; the per-glyph ceiling of the same policy class.

# Structure

## Modules

- RL environment: the brush stepper batched over CPU workers with the plan, the residual's observation and the
  reward (`ur3_draw/brush_learning/stepper_pool.py`).
- RL training: PPO on the residual policy with a value network (`ur3_draw/brush_learning/plan_ppo.py`); evolution
  strategies on per-glyph row offsets in parallel stepper replays (`ur3_draw/brush_learning/replay_farm.py`,
  `scripts/brush_learning_ceiling.py`) as the per-glyph optimum and as the teacher.
- Distillation: the per-step residual cloned from teacher rows with DAgger (`ur3_draw/brush_learning/plan_distill.py`,
  `scripts/brush_learning_plan_distill.py`); the training pool cached (`ur3_draw/brush_learning/training_pool.py`).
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

The per-glyph ceiling of plan corrections: evolution strategies on smooth 6-axis row offsets judged in the true
stepper (PPO did not improve the deterministic residual on the glyphs it was fitted on, Phase 1).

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

Scale: evolution-strategies teachers on the training pool, distilled into a larger per-step residual with DAgger,
small runs first, then the full pool and long runs.

### Files

`ur3_draw/brush_learning/{stroke_policy,plan_distill,training_pool}.py`, `scripts/brush_learning_plan_distill.py`.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 2.

### Observation

Validation and evaluation IoU curves against training steps and parameter count.

## Phase 4

Phase Status: pending

Round: 4

### Goal

SuperMimic with RL: the world model refitted on on-policy data and the BPTT gradient combined with PPO.

### Files

`ur3_draw/brush_learning/{plan_bptt,plan_ppo,world_model_fit}.py`, scripts.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 3.

### Observation

Evaluation IoU of the combined training against PPO alone and BPTT alone at equal stepper steps.

## Phase 5

Phase Status: pending

Round: 5

### Goal

Evaluation of the best policies on the three sets with A and B; documentation.

### Files

`scripts/brush_learning_schemes.py`, `docs/brush_learning.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Documentation.

### Dependencies

Phase 4.

### Observation

One table and one sheet per set.
