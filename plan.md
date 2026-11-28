# Plan

Plan Status: completed

# Problem

## Current

- Scheme C (the planner corrected by a residual policy trained through the 6-axis world model, `docs/brush_learning.md`
  → Scheme C) reaches IoU 0.881 / 0.883 / 0.845 on the Ma Shan Zheng hanzi, other-script and invented evaluation sets
  (the planner 0.860 / 0.865 / 0.835); scheme B's per-glyph agent rounds reach 0.924 on the hanzi (ISSUE-070).
- PPO in the true stepper did not improve the deterministic residual on the glyphs it was fitted on: the corrections
  that matter (about 0.1–0.2 mm) are smaller than the exploration noise.
- Evolution strategies on smooth 6-axis row offsets, judged in the true stepper, reach IoU 0.952–0.978 on seven
  evaluation glyphs in 400 generations and 0.9835 / 0.9877 / 0.9912 on 中 / 人 / B with finer knots and about 1,500
  generations; the remaining wrong pixels lie almost all within one pixel of the target's boundary.
- Distilling ES teachers (518 glyphs, mostly 30-generation expert-iteration teachers at about 0.90) into the residual
  stalls at IoU 0.870 on 24 validation glyphs (planner 0.828), whether with labels alone, labels and BPTT through the
  world model, or a 1024-wide actor: the teachers are weak and the policy's patches (2 px/mm) are coarser than the
  corrections.
- The world model (learned, 6-axis) writes whole episodes at IoU 0.954 (v1) and 0.964 (v2: width 512, teacher
  trajectories added); its error is larger than the corrections it is asked to give gradients for.
- The GPU stepper (`gpu_stepper.py`) writes the CPU stepper's ink pixel for pixel; it is launch-bound (about 197,000
  steps/s at a batch of 4,096).
- Per-stroke IoU (each glyph stroke's own ink against its own outline, `stroke_score.py`) is lower than the whole-glyph
  IoU wherever a stroke's ink spills onto a neighbouring stroke: the planner 0.841 / 0.785 / 0.756 (mean over strokes
  of at least 100 px), the fovea student of Phase 7 0.893 / 0.809 / 0.788, whole-glyph ES on two other-script
  glyphs 0.976 whole-glyph and 0.779 per stroke. Every teacher and training objective so far is the whole-glyph IoU.

## Problem

Labels are too weak and too few, and the world model's gradients too inexact, for a learned residual to approach the
per-glyph optimum; teachers and objectives optimise the whole-glyph IoU, which does not judge each stroke.

## Goal

Scheme C in the SuperMimic framework with RL, trained on strong labels and exact gradients, towards per-stroke IoU
0.99 on the evaluation sets (the strokes in writing order, each judged by its own ink against its own outline, the
earlier strokes fixed at their optimised rows): a differentiable brush stepper (the analytic model with a soft raster); per-glyph gradient optimisation
as the teacher at the scale of the training pool; a world model trained with extra supervision (the differentiable
stepper's gradients, longer windows); a larger residual with high-resolution input trained on labels, exact or
world-model BPTT and PPO. Measured: per-stroke (mean and pooled) and whole-glyph IoU per set;
teacher IoU and cost per glyph; world-model value and gradient errors.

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
  (`ur3_draw/brush_learning/gpu_stepper.py`); its differentiable form with a soft raster
  (`ur3_draw/brush_learning/diff_stepper.py`).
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

Phase Status: completed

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

Per-glyph IoU reached against 0.99; where the remaining pixels are.

## Phase 3

Phase Status: completed

Round: 3

### Goal

A GPU-batched brush stepper with the CPU stepper's ink.

### Files

`ur3_draw/brush_learning/gpu_stepper.py`, `scripts/brush_learning_check_gpu_stepper.py`.

### Structures

`GpuBrushStepper`.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 2.

### Observation

Differing pixels against the CPU stepper over random 6-axis programs and planned glyphs; steps per second.

## Phase 4

Phase Status: completed

Round: 4

### Goal

The differentiable brush stepper: the GPU stepper's dynamics with a soft raster (the footprint signed distance of
`FootprintGeometry` through a sigmoid of temperature tau, accumulated in log space), numerically safe gradients.

### Files

`ur3_draw/brush_learning/diff_stepper.py`, a check script.

### Structures

Defined at the start of the phase.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 3.

### Observation

Soft against hard IoU on planner and ES rows; autograd against finite differences of the soft IoU.

## Phase 5

Phase Status: completed

Round: 5

### Goal

Per-glyph gradient optimisation through the differentiable stepper (checked in the hard stepper) against ES, then
teachers for the training pool.

### Files

`ur3_draw/brush_learning/glyph_optimiser.py`, `scripts/brush_learning_ceiling.py` (`--gradient`, `--resume`).

### Structures

`GlyphOptimiser` (knot offsets, Adam on the soft IoU, exact checks); `SoftStamp` (soft-raster windows recomputed in
backward); the differentiable stepper always takes the leaned and turning branches, so that lean and twist have
gradients at lean 0 and constant twist.

### Result

Seven evaluation glyphs from the planner, 60 iterations: 0.875 -> 0.945 (relaxed switch 0.02 mm). Gradient
refinement of 128 expert-iteration teachers (batch 32, 60 iterations): hanzi 0.924 -> 0.949, pseudo 0.921 -> 0.952,
other 0.877 -> 0.911, about 43 glyphs per hour. CPU ES 100 generations from the planner (26 workers): hanzi 0.854 ->
0.932, other 0.850 -> 0.937 on 268 glyphs, about 32 glyphs per hour. Both teacher runs continue in the background
(`runs/brush_learning/six_axis/rl/teacher_grad`, `teacher_es_h`) and feed Phase 7.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 4.

### Observation

IoU against wall time per glyph, gradient optimisation against ES; teacher IoU per source and glyphs per hour.

## Phase 6

Phase Status: completed

Round: 6

### Goal

The world model trained with extra supervision: the differentiable stepper's action gradients of the step's soft ink
and state (gradient matching), longer windows, teacher and on-policy data.

### Files

`ur3_draw/brush_learning/{step_jacobian,jacobian_set,world_model_fit,world_model_eval}.py`,
`GpuBrushStepper.load_state`, `scripts/brush_learning_{fit_wm,step_jacobians,check_step_jacobian}.py`.

### Structures

`StepJacobian`: exact one-step values and Jacobians (14 inputs: state contact, deflection, press, depth, lean and the
action; 45 outputs: next contact, deflection, press and the 8 sub-step footprints) from the differentiable stepper
set to a recorded state. `JacobianSet`: these for sampled training transitions. Fit losses: exact values
(`value_weight`) and random vector-Jacobian products (`sobolev_weight`).

### Result

Held-out (shards `shard_zz_*` of data v2), width 512, 30,000 iterations: the footprint Jacobian's mean cosine 0.872
-> 0.991 and median relative error 0.515 -> 0.038 with the Jacobian loss (weight 1), episode ink IoU 0.964 -> 0.957;
weight 0.3 on data v3 (v2 and 417 new teacher episodes): cosine 0.990, relative error 0.050, episode IoU 0.961. The
exact value loss lowers the ink IoU (6,000-iteration runs: 0.940 -> 0.909); 16-step windows give no gain. The world
model's footprints stay 0.1–0.2 mm off (ISSUE-071); the exact differentiable stepper costs about 2.8 times the world
model per BPTT step, so Phase 7 takes its gradients from the exact stepper.

### Affected Modules

Brush-learning package.

### Dependencies

Phase 4.

### Observation

Held-out value errors and the cosine of world-model against exact gradients, with and without the extra supervision.

## Phase 7

Phase Status: completed

Round: 7

### Goal

SuperMimic with RL at scale: a larger residual with a high-resolution patch, trained on the teachers' labels
(DAgger), BPTT through the differentiable stepper or the world model, and PPO; long runs. Expert iteration in rounds:
the student writes training glyphs (with or without a teacher), ES or the gradient optimiser refines its rows per glyph
in the exact stepper, the refined rows join the teachers where they beat them, and the student is trained again.
Per-stroke objective: teachers optimised stroke by stroke in writing order (each stroke's rows against its own
outline from the exact brush state the fixed earlier strokes leave), the pool with per-stroke outlines, the student's
BPTT reward and evaluation per stroke.

### Files

`ur3_draw/brush_learning/{gpu_plan_observation,gpu_plan_rollout,fovea_policy,plan_scale_trainer}.py`,
`DiffBrushStepper.load_ink`, `scripts/brush_learning_{plan_scale,check_gpu_rollout,heldout_eval}.py`,
`scripts/brush_learning_ceiling.py` (`--init-policy` with a `FoveaActor`); per stroke:
`GpuBrushStepper.snapshot` / `restore`, `ur3_draw/brush_learning/{stroke_segments,stroke_optimiser}.py`,
`ur3_draw/brush_learning/stroke_iteration_graph.py`, `DiffBrushStepper.set_tau` / `set_window`, `TrainingPool`
stroke outlines, `scripts/brush_learning_stroke_teachers.py` (`--other`, `--pseudo` for the evaluation sets).

### Structures

`GpuPlanObserver`: the plan observation in torch (vector, 40 mm context patches at 2 px/mm, 16 mm fovea at the canvas
4 px/mm) from exact or soft ink. `GpuPlanRollout`: a batch of glyphs written in lockstep in the GPU stepper, with
DAgger samples and BPTT snapshots. `FoveaActor`: context and fovea encoders, MLP width 512. `PlanScaleTrainer`: GPU
ring buffer of teacher-labelled observations (teacher replays, then DAgger rollouts), BC loss, BPTT windows of 16
steps from snapshots through `DiffBrushStepper`. Held-out evaluation: up to 64 training-pool glyphs per source that no
teacher covers, in the exact GPU rollout. `BrushStepperState`: every dynamic field of the exact stepper, for an
exact restart. `StrokeSegments`: the steps of each glyph stroke (the approach in the air, the pressed rows, the
lift), as `stroke_score.py` attributes ink. `StrokeOptimiser`: per stroke in writing order, knot offsets on the
stroke's rows, Adam on the soft IoU of the stroke's own ink against its outline from the restored prefix state, the
soft-raster width annealed geometrically from 0.05 mm to 0.01 mm, judged by the exact per-stroke IoU.
`StrokeIterationGraph`: one optimiser iteration (forward, backward, Adam step) captured as a CUDA graph, with fixed
per-row footprint windows that widen and recapture when a footprint outgrows them.

### Result

The fovea residual `ei_s1_dart` (1,160 teachers, DAgger with teacher-replay noise, BPTT through the differentiable
stepper): held-out whole-glyph 0.906 / 0.929 / 0.860 (planner 0.862 / 0.851 / 0.793), per stroke on 64 held-out hanzi
0.876; it stays below its teachers (ISSUE-072), and per-stroke teachers leave it unchanged. Its rows optimised per
stroke at inference (240 iterations, knots every 2 rows, tau 0.05 -> 0.01 mm, one CUDA graph per iteration) reach per
stroke 0.982 / 0.980 / 0.964 on the evaluation sets and 0.976 on the 64 held-out hanzi (whole-glyph 0.984 / 0.977 /
0.972, held-out 0.983), 206 s per glyph in a batch of 64 (`docs/brush_learning.md` → Scheme D). PPO did not help the
small corrections. Per stroke 0.99 is reached on 2 of the 96 glyphs (S, 义), 0.98 on 33; about 0.98 is taken as the
result.

### Affected Modules

Brush-learning package.

### Dependencies

Phases 5 and 6.

### Observation

Validation and held-out IoU (per stroke and whole-glyph) against labels, gradient source, parameters, training steps
and expert-iteration rounds; the improver's IoU gain and seconds per glyph; per-stroke against whole-glyph
optimisation on the same glyphs.

## Phase 8

Phase Status: completed

Round: 8

### Goal

Evaluation of the best policies on the three sets with A and B; documentation.

### Files

`scripts/brush_learning_schemes.py` (`--rows` for saved rows), `scripts/brush_learning_fovea_rows.py`,
`docs/brush_learning.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Documentation.

### Dependencies

Phase 7.

### Observation

One table and one sheet per set.

### Result

`docs/brush_learning.md` → Comparison: whole-glyph (`schemes_stroke_opt/`, sheets per set) and per-stroke
(`rl/stroke_iou/`) tables of A, B, C (world-model and fovea residuals) and D on the three evaluation sets and the 64
held-out hanzi; the shared variants reproduce `schemes_final` to 3 decimals.
