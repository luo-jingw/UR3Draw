# Brush Learning: a Stroke Policy Trained Through a Brush World Model

A short-horizon stroke policy for the simulated brush, trained through a learned world model of the brush in the
manner of SuperMimic (model fitted on short windows of simulator transitions, policy gradients by backpropagation
through imagined rollouts). The policy sees the brush's privileged state, the reference centreline ahead, the
target's width and the ink and target around the handle, and moves the handle; it does not know which glyph it
writes, so it applies to any glyph (other scripts, invented shapes) once the glyph is split into strokes with
centrelines. Code: `ur3_draw/brush_learning/`; scripts `scripts/brush_learning_*.py`; outputs
`runs/brush_learning/` (gitignored). Measured on 2026-11-25 on the host of `PROJECT.md` (RTX 5090 shared with other
users' jobs, 32 CPU threads).

## Pipeline

| Part | File | Role |
|---|---|---|
| Ink sub-steps | `ur3_draw/runtime/ink_substeps.py` | control step → 8 footprint updates, shared with `BrushInk` |
| Brush stepper | `brush_stepper.py`, `canvas_frame.py`, `pose6.py` | dragged-contact brush + paper raster under ideal tracking, canvas in mm, 6-axis handle pose |
| Stroke programs | `stroke_sampler.py` | random handle programs; their ink is the hindsight target |
| Transitions | `transition_recorder.py`, `transition_shard.py` | states, actions, sub-step footprints, final ink |
| World model | `world_model.py`, `footprint_occupancy.py` | next brush state + the step's ink around the handle |
| Model fit | `transition_tensors.py`, `world_model_fit.py`, `world_model_eval.py` | 8-step windows, held-out errors |
| Policy | `policy_observation.py`, `stroke_policy.py`, `base_follower.py` | observation, actor (residual over a centreline follower), critic |
| Training | `policy_bc.py`, `policy_bptt.py`, `imagined_canvas.py`, `imagined_progress.py`, `snapshot_buffer.py`, `task_pool.py` | cloning; BPTT through the model with Dyna snapshots |
| Tasks | `stroke_task.py`, `glyph_strokes.py`, `skeleton_strokes.py`, `pseudo_glyphs.py` | strokes and glyphs (Make Me a Hanzi, skeleton of any glyph image, invented glyphs) |
| Rollouts | `policy_rollout.py`, `glyph_rollout.py`, `stroke_stepper.py`, `arm_stepper.py` | controllers in the stepper or on the UR3 arm |
| Over the planner | `planned_glyph.py`, `skeleton_glyph.py`, `plan_observation.py`, `plan_follower.py`, `plan_rollout.py` | the glyph planner's plan in the canvas frame, any glyph through the skeleton, the plan base |
| Plan training | `plan_pool.py`, `plan_snapshots.py`, `plan_bptt.py`, `training_chars.py` | the plan-residual policy |
| Plan optimisation | `plan_optimiser.py` | per-glyph plan offsets through the world model, checked in a stepper |
| Plan orientation | `orientation_rules.py` | twist and lean of the planner's rows by rule (scheme A) |

## Brush stepper

`BrushStepper(config, canvas_mm)`: canvas frame in mm (x right, y down, the top view), world x = canvas y / 1000,
world y = canvas x / 1000, so the raster (rows along world +x) is the canvas image. Pose: 6 axes (`pose6.py`): x, y,
depth (mm), twist (rad, about the handle axis, added to the pen yaw) and the lean vector (lean x, lean y) = β·t in
the canvas frame, β the lean from vertical (at most 35°), t the unit direction the handle leans towards; the world
lean vector is (lean y, lean x), so a world azimuth φ is the canvas direction (sin φ, cos φ). Action: the change of
the 6 axes per 20 Hz control step; depth clipped to [-5 mm, max_depth], the lean vector scaled down to 35°. Each step
runs the 8 sub-steps of `BrushInk` (`InkSubsteps`, twist and lean interpolated with the position) with the
dragged-contact model; with a leaned brush config (`configs/brush_dragged_lean.json`) the footprint follows the lean.
State vector (9): pressed, contact - handle (mm), deflection, press level, depth, lean vector.

- Ink equals `BrushInk` of the brush scene for the same poses: 0 differing pixels over 50 random programs
  (`scripts/brush_learning_check_stepper.py`), vertical with `configs/brush_dragged.json`
  (`runs/brush_learning/check_stepper/summary.json`) and, with `--orientation`, under random smooth twist (±0.6 rad)
  and lean (up to 25°, `StrokeSamplerSettings` with orientation probability 1) with `configs/brush_dragged_lean.json`
  (`runs/brush_learning/six_axis/check_stepper/summary.json`; section Six-axis transitions and world model).
- With zero twist and lean the 6-axis stepper writes the 3-axis stepper's ink: the same inked pixel count on every
  one of the 50 programs, and the planner replay gives the same IoU on Ma Shan Zheng 中国人 (0.8800, 0.8881, 0.9145)
  as before.
- Extracting `InkSubsteps` from `BrushInk` and the read-only additions (`DraggedFootprintModel.state()`,
  `BrushInk.bristle_state()`, `BrushInk.last_pose()`) change no output: `refine_glyphs.py prepare --chars 永我
  --arm-lag off` gives byte-identical `measures.jsonl` and overlays before and after.
- Rate: about 2,800 steps/s per process.

## Hindsight strokes and transition data

`StrokeSampler` draws one stroke per program: a start in the air, an optional reverse entry (藏锋-like) while
descending, 1–4 arc segments (4–40 mm, curvature up to 1/12 mm⁻¹, 8–60 mm/s, depth ramps in 0.8–9 mm) joined by
smooth bends or turning points (60–170°, optionally with a dwell pressing deeper), and a flick or a return before the
lift (`runs/brush_learning/data/v1/samples.png`).

`scripts/brush_learning_collect.py --out runs/brush_learning/data/v1 --shards 24`: 24,000 episodes, 1,046,043 steps
in 37.2 s on 12 processes (28,089 steps/s); 88 % of the states pressed; 196 MB compressed. Shards 22 and 23 are held
out from every fit; shard 23 is the stroke test set.

## World model

State transition (`BrushTransition`, MLP 4 × 256): contact offset from the new handle, deflection, press level; the
depth and pressed follow from the command. Ink of the step in handle-relative mm, two decoders:

- parametric: the 8 sub-step footprints (belly centre, radius, tip) from (state, action), rendered by the
  footprint signed distance (`footprint_occupancy.py`: the convex hull of disc and tip is an uneven capsule; its
  exact occupancy differs from the stamped raster on 0.15 % of the inked pixels);
- implicit: occupancy logits of query points from Fourier features and (state, action).

Fit (`scripts/brush_learning_fit_wm.py`): 8-step open-loop windows of the 22 training shards, 15,000 iterations of
256 windows, losses on state and on occupancy at 256 query points per step. Held-out (shards 22, 23):

| Measure | Parametric | Implicit |
|---|---|---|
| Step ink IoU, horizon 1 / 8 | 0.981 / 0.965 | 0.969 / 0.953 |
| Contact error, horizon 1 / 8 (mm, mean) | 0.036 / 0.050 | 0.035 / 0.050 |
| Deflection error, horizon 8 (°, mean) | 0.61 | 0.61 |
| Whole episodes open-loop, ink IoU mean (p10) | 0.966 (0.942) | 0.957 (0.931) |
| Fit time | 12.5 min | 15.9 min |
| GPU memory (max allocated) | 0.8 GB | 7.8 GB |

(`runs/brush_learning/wm/{parametric,implicit}_v1/`: `window_errors.json`, `episode_ink.json`, `episode_ink.png`.)
The policy trains through the parametric model.

## Policy

Observation (`policy_observation.py`): the state vector, the previous action, 10 reference points every 2 mm from
the progress (the projection of the contact, or of the handle while lifted, onto the reference; never decreasing),
relative to the handle, the remaining length, the stroke's target width (twice the median distance from the reference
to the target edge), and 80 × 80 patches of ink and target over 40 mm at 2 px/mm. Action: (dx, dy, dd) mm, limited to
(3.5, 3.5, 1.5). The residual actor adds its output to the centreline follower written on the same vector
(`base_follower.py`: towards the reference point 8 mm ahead of the progress at 2 mm per step, scaled by depth /
width, depth driven to the width, lift at the end); its last layer starts at zero.

Training (`scripts/brush_learning_train_policy.py`):
- `bc`: behaviour cloning of a plain actor on 263,526 steps of hindsight programs (6 shards).
- `bptt`: per iteration, 64 snapshots of real rollouts (Dyna buffer of 4,000, refreshed every 50 iterations by
  24 noisy rollouts) are rolled out 16 steps through the frozen world model; the reward of a step is the new soft ink
  weighted +1 on the stroke's target, 0 on the rest of the glyph and −1 outside, divided by the target area (at least
  50 mm²); the actor follows the gradient of the 16-step return (Adam 5e-5, gradient norm 1).

## Results on strokes

300 held-out hindsight strokes (shard 23), the default start over the reference start
(`scripts/brush_learning_eval_strokes.py`, `runs/brush_learning/eval/strokes_{bc_v1,r1_r2}/`):

| Controller | IoU mean | IoU median | IoU p10 | Precision | Recall | Steps |
|---|---|---|---|---|---|---|
| Program (oracle, own start) | 0.999 | 1.000 | 0.996 | 0.999 | 1.000 | 41 |
| Centreline follower | 0.485 | 0.527 | 0.232 | 0.633 | 0.679 | 103 |
| Behaviour cloning | 0.504 | 0.605 | 0.084 | 0.657 | 0.707 | 84 |
| Residual BPTT, strokes only (`residual_r1`) | 0.699 | 0.724 | 0.555 | 0.825 | 0.815 | 78 |
| Residual BPTT, glyph pool (`residual_r2`) | 0.611 | 0.651 | 0.416 | 0.800 | 0.726 | 90 |

Cloning fails by not stopping: after a stroke it keeps pressing and spreads ink (`strokes_bc_v1/strokes.png`). The
glyph-pool policy, which sees hindsight strokes in 30 % of its training glyphs, writes them less well than the
strokes-only policy and glyphs far better (next section).

## What made BPTT stable

Measured on the validation strokes during training (`runs/brush_learning/policy/`, discarded runs and logs under
`policy/discarded/`):

| Run | Actor objective | Outcome |
|---|---|---|
| plain actor from cloning (`bptt_v1_collapsed`) | 16-step return + critic value | 0.448 → 0.728 at 1,750 iterations, then the critic loss jumped to 280 and the IoU fell to 0 |
| same settings again (`bptt_v1d`) | same | IoU 0 from about 500 iterations: the actor stops inking |
| target critic, reward clip, minimum area (`bptt_v1b`) | same | IoU 0 from about 400 iterations |
| overdraw 0.5, cloning anchor (`bptt_v1c`) | same | no collapse, IoU 0.40 → 0.22 |
| residual actor (`residual_r1_critic`) | same | IoU 0 from about 750 iterations; actor loss 3.45 at 1,000 iterations, i.e. a critic value near −65 at the horizon against an imagined 16-step reward of −0.24 |
| residual actor (`residual_r1`) | 16-step return only | 0.436 → 0.607 over 3,000 iterations, rising throughout; continued from there, 1,250 more iterations stay at 0.59–0.61 (`policy/discarded/residual_r1_cont_plateau.log`) |
| residual actor, glyph pool (`residual_r2`) | 16-step return only | 0.526 → 0.669 over 4,000 iterations (validation of 16 strokes and 24 glyphs) |
| continued from `residual_r2` (`residual_r2_cont`) | 16-step return only | 0.701 at 1,500 more iterations, then a slow decline to 0.567 at 6,000 |

- The world model is not what fails: imagined and real 16-step returns from the same snapshots agree with a
  correlation of 0.952 (bias −0.006, 406 windows) for the untrained residual actor and 0.995 (bias −0.021, 257
  windows) for the trained one (`runs/brush_learning/eval/diagnose_{zero_residual,r1}.json`); the trained actor's
  handle hovers within 1 mm above the paper on 1.8 % of the steps.
- With the critic in the actor's objective the outcome depends on the run, not on the settings (two runs with the
  same settings: 0.728 and 0). The reward gives 0 for not inking and less than 0 for a poor stroke, so a critic that
  rates pressed states low pulls the actor towards lifting.
- Without the critic the 16-step return covers the ink a step makes and the few steps the dragged contact carries
  its effect; the residual base keeps the start above the do-nothing point.
- The slow decline of the continued run is not model exploitation either: for its last actor imagined and real
  returns still correlate at 0.955 (bias −0.010; 0.980 for `residual_r2`), and its imagined return fell with the
  real one (0.046 against 0.058; `runs/brush_learning/eval/diagnose_r2_cont.json`). The constant learning rate
  (5e-5) over a changing snapshot buffer is the likely cause; the best validation checkpoint is kept.

## Results on glyphs

Glyphs written stroke by stroke on one paper (em box 70 mm), against the union of the stroke targets
(`scripts/brush_learning_eval_glyphs.py`, `runs/brush_learning/eval/glyphs_{bc_v1,r1_r2}/`): 12 Make Me a Hanzi
characters (Kai, regular script) not in any earlier round or training set (中国人文字书法学写画山水), 12 LXGW WenKai
characters of other scripts split by the skeleton (A B R S a g & 3 Ω Ж あ ク) and 8 invented glyphs (seed 11).

| Controller | Hanzi IoU (P / R) | Other scripts IoU (P / R) | Invented IoU (P / R) |
|---|---|---|---|
| Centreline follower | 0.570 (0.729 / 0.721) | 0.664 (0.764 / 0.834) | 0.674 (0.767 / 0.849) |
| Behaviour cloning | 0.073 | 0.126 | 0.090 |
| Residual BPTT, strokes only (`residual_r1`) | 0.632 (0.852 / 0.707) | 0.703 (0.896 / 0.764) | 0.609 (0.860 / 0.676) |
| Residual BPTT, glyph pool (`residual_r2`) | 0.768 (0.931 / 0.815) | 0.820 (0.917 / 0.886) | 0.778 (0.915 / 0.838) |
| Residual BPTT, glyph pool, continued (`residual_r2_cont`, best) | 0.789 (0.926 / 0.842) | 0.821 (0.915 / 0.889) | 0.787 (0.907 / 0.856) |
| Glyph planner (`refine_glyphs.py prepare`, replay ink) | 0.869 (0.950 / 0.910) | — | — |

The glyph pool (`--glyphs`, `task_pool.py`) draws 30 % hindsight strokes, 30 % of 600 Make Me a Hanzi characters
with 2–10 strokes, 20 % of 400 LXGW WenKai letters of Latin, Greek, Cyrillic, kana and Hangul, and 20 % invented
glyphs; the evaluation characters and the earlier rounds' 永我心天风大 are excluded, and 8 glyphs of each source are
held back for validation. Its validation IoU (16 strokes and 24 glyphs) rose from 0.526 to 0.669 over 4,000
iterations (34 min), still rising at the end. Most remaining loss is at stroke ends: the Kai heads and tails are
written rounder and thinner than the outlines (`glyphs_r1_r2/glyphs_hanzi.png`).

The planner row uses the planner settings of `runs/realism/round1/replay_fix/brush_after` (direction planner,
contact path, reverse and return 1 mm, head factor 1.2, arm lag off), which reproduce its 永 / 我 IoU of 0.844 /
0.846; it needs Make Me a Hanzi stroke data and is not run on the other sets.

## Arm

`ArmBrushStepper` (`scripts/brush_learning_eval_arm.py`): the commanded pose is solved by IK for the vertical tool
and the arm steps (command delay 0); the controller observes the simulated tip and the ink's bristle state. An
action moves the commanded pose from an anchor: the previous commanded pose (`--anchor commanded`) or the simulated
tip (`--anchor actual`, what an action means under ideal tracking). Between strokes the brush lifts to 2 mm and moves
to the next start in the air (`goto`).

15 glyphs (中文书法永, A B a g & Ж あ, 3 invented), means:

| Controller | Anchor | Ideal IoU | Arm IoU | Arm precision | Arm recall | Tracking xy (mm) | Tracking depth (mm) |
|---|---|---|---|---|---|---|---|
| Centreline follower | commanded | 0.643 | 0.677 | 0.776 | 0.837 | 0.73 | 0.19 |
| Centreline follower | actual | 0.643 | 0.506 | 0.695 | 0.644 | 0.52 | 0.14 |
| Residual BPTT, strokes only | commanded | 0.647 | 0.533 | 0.727 | 0.665 | 2.42 | 0.63 |
| Residual BPTT, strokes only | actual | 0.647 | 0.593 | 0.855 | 0.658 | 0.81 | 0.19 |
| Residual BPTT, glyph pool | commanded | 0.788 | 0.679 | 0.788 | 0.830 | 2.78 | 0.79 |
| Residual BPTT, glyph pool | actual | 0.788 | 0.634 | 0.897 | 0.680 | 0.65 | 0.18 |

(`runs/brush_learning/eval/arm_{r1,r2}_anchor_{commanded,actual}/arm.json`, `arm.png`.) The policies, trained under
ideal tracking, lose IoU on the arm with either anchor (glyph pool: 0.788 ideal, 0.679 / 0.634 on the arm). With
the commanded anchor they keep advancing the command while the tip lags, and the tracking error is three to four
times the follower's; with the tip anchor the error is small but strokes come out short (recall 0.66–0.68). The
follower gains with the commanded anchor and loses with the tip anchor, where the command leads the lagging tip by
one step only. Training with the arm's response is OPT-044.

## Over the glyph planner

The glyph planner of `scripts/refine_glyphs.py prepare` (direction planner, contact path, stroke-end technique with
reverse and return 1.0 and head factor 1.2, no arm-lag rows) plans each glyph; `PlannedGlyphBuilder` maps its rows
back to the canvas frame (pressed rows at paper top minus depth, air rows at their commanded height, clipped to
5 mm by the stepper). Its plans have no yaw changes. Replayed in the stepper they reproduce the planner's scene replay
IoU on the 12 evaluation hanzi to four decimals (mean 0.8691; `runs/brush_learning/plan/check/plan_check.json`).

Any glyph image: the skeleton strokes become a stroke-segmented glyph (`SkeletonGlyph`: the longest contour of each
stroke's region as outline, the smoothed centreline as median), and the planner plans it. Extending the centrelines
to the stroke ends, bounded by the stroke region and half its width, changes the planner's IoU by at most 0.001 (an
unbounded extension along the glyph mask ran into neighbouring strokes: precision 0.45); it is not kept. On the
invented glyphs 14.9 % of the target is missed, 21.5 % of it within 4 mm of a skeleton end, 35.3 % within 4 mm of a
junction.

Plan-residual policy (`StrokeActor(base="plan")`): observation the state, the previous action, the next 8 plan rows
relative to the handle and the ink and glyph-target patches; action the plan's next row plus a correction of at most
(1.5, 1.5, 0.75) mm, zero at the start. Trained by BPTT over 16 imagined rows (no critic) on 600 hanzi, 400
other-script characters and 400 invented glyphs, the last 8 of each held out (`scripts/brush_learning_plan_train.py`,
4,000 iterations, 27 min). Validation IoU 0.8395 → 0.849 (learning rate 5e-5); 2e-4 reaches 0.848 sooner and stays
there (`runs/brush_learning/plan/policy_{p1,p2_lr2e-4}.log`). The other-script pool is mostly Hangul (LXGW WenKai has
11,266 Hangul syllables against 868 Latin, 354 Greek and 156 Cyrillic characters).

Per-glyph plan optimisation (`PlanOptimiser`): every row's offset (at most 2, 2, 1 mm) is optimised by the gradient
of the imagined whole-glyph return, one Adam step per iteration, each step kept only if the stepper replay improves.
Without that check the imagination is exploited: on 中 the stepper IoU went 0.889 → 0.921 after 10 steps and back to
0.898 after 40 while the imagined return kept rising.

The three evaluation sets (`scripts/brush_learning_plan_eval.py --optimise --arm`, `runs/brush_learning/plan/eval_v1/`),
mean IoU (precision / recall); ideal tracking on all glyphs, the arm (actions anchored at the tip, a plan replayed
open loop, the policy closed loop) on the first 5 of each set:

| Variant | Hanzi ideal | Other ideal | Invented ideal | Hanzi arm | Other arm | Invented arm |
|---|---|---|---|---|---|---|
| Planner | 0.869 (0.951 / 0.910) | 0.865 (0.989 / 0.874) | 0.835 (0.970 / 0.857) | 0.832 | 0.749 | 0.748 |
| Plan-residual policy (`policy_p1`) | 0.889 (0.961 / 0.922) | 0.879 (0.988 / 0.889) | 0.842 (0.975 / 0.861) | 0.855 | 0.793 | 0.770 |
| Optimised from the planner | 0.920 (0.987 / 0.932) | 0.926 (0.989 / 0.936) | 0.907 (0.983 / 0.922) | 0.841 | 0.783 | 0.783 |
| Optimised from the policy's plan | 0.919 (0.983 / 0.934) | 0.925 (0.990 / 0.934) | 0.895 (0.986 / 0.906) | 0.850 | 0.784 | 0.776 |

- Optimisation takes 30.5 s per glyph on average (at most 123 s), 40 iterations at most.
- Under ideal tracking the per-glyph optimisation adds 5–7 points over the planner on every set; the generic policy
  adds 1–2.
- On the arm every variant loses: the plans are optimised for ideal tracking, and the world model knows no arm
  lag. The closed-loop policy gains most there over the planner (2.3–4.4 points), the open-loop optimised plans
  less. Judging the optimiser's steps on the arm instead (`PlanOptimiser(judge=ArmBrushStepper)`, a 2-glyph
  prototype: 中 0.832 → 0.848, 人 0.873 → 0.894) accepts few steps, since the ideal-tracking gradient points
  elsewhere; an arm replay takes 0.3–0.6 s.

## Six-axis schemes

Three schemes write with the 6-axis handle pose under ideal tracking, on Ma Shan Zheng hanzi (the default Chinese
target), LXGW WenKai other scripts and invented glyphs, with the leaned brush (`configs/brush_dragged_lean.json`):
A the planner, B the planner improved by agent rounds, C the planner corrected by a residual policy. Comparison:
`scripts/brush_learning_schemes.py`, outputs under `runs/brush_learning/six_axis/`.

### Scheme A: the planner with rule-based orientation

`OrientationRules` (`orientation_rules.py`) writes a lean and a twist into the planner's rows. The planner's rows are
the vertical handle's lean anchors; a leaned row keeps its anchor there (the tip moves by minus d tan β along the lean
direction), and its depth is compensated by the lean depth rule (`LeanDepthRule`, `docs/ur3_brush.md` → Tilt
techniques) so that the steady band keeps the vertical handle's width. Lean direction: relative to the local heading
(0 leans the top forward along the motion, 90 to its right) or a fixed program azimuth. Twist: the planner's, or the
heading's turn since the stroke's first pressed row.

12 hanzi (中国人文字书法学写画山水), 12 other-script characters (ABRSag&3ΩЖあク), 8 invented glyphs
(`runs/brush_learning/six_axis/schemes_a/`). Mean IoU, and the rows whose anchor lead reaches half the lag (ISSUE-061),
summed over each set:

| Variant | Hanzi | Other | Invented | Lead rows (hanzi / other / invented) |
|---|---|---|---|---|
| Vertical (the planner) | 0.860 | 0.865 | 0.835 | 0 / 0 / 0 |
| Lean 5° along the motion | 0.857 | 0.853 | 0.827 | 0 / 0 / 0 |
| Lean 10° along the motion | 0.848 | 0.857 | 0.827 | 0 / 0 / 0 |
| Lean 10° at 45° right of the motion | 0.842 | 0.863 | 0.832 | 0 / 0 / 0 |
| Lean 5° to program azimuth 45° | 0.861 | 0.863 | 0.831 | 319 / 823 / 644 |
| Lean 10° to program azimuth 45° | 0.857 | 0.825 | 0.815 | 474 / 1013 / 730 |
| Twist with the heading | 0.540 | 0.667 | 0.619 | 0 / 0 / 0 |

- The vertical planner equals the 3-axis planner on Ma Shan Zheng (0.8597, `runs/brush_learning/plan/eval_msz/`).
- No orientation rule improves the planner by more than 0.001 IoU on any set: the planner's depths and stroke-end
  techniques were tuned for the vertical handle, and a lean that keeps the band's width changes the band's shape
  (one edge pushed out by the belly, the other by the tip) and the transients at touch-downs and turns.
- On 中国人 (`runs/brush_learning/six_axis/schemes_a_small/`): the depth rule matters; lean 10° along the motion
  gives 0.881 with it and 0.846 without (ink 1.12 of the target against 0.99); leans of 10° across the motion give
  0.837 (right) and 0.846 (left) against 0.894 vertical.
- Twisting the handle with the heading rotates the trailing contact about the anchor at every turn and at the
  planner's reversals (回锋), which sweeps the tip around in fans (ink 1.6 of the target on hanzi). On 中国人 the
  opposite sign gives 0.60–0.69 too, and dropping the per-row turns above 30° (the reversals) 0.72–0.76.
- Scheme A's reference is the vertical planner; schemes B and C start from its rows.

### Six-axis transitions and world model

Data (`scripts/brush_learning_collect.py`, `configs/brush_dragged_lean.json`): the strokes of section Hindsight strokes;
70 % of the programs also get a smooth twist (±0.6 rad) and lean (0–25° towards a random direction) linear between
keys every 5–20 rows (`StrokeSamplerSettings.orientation_probability`); the recorder keeps the 6-axis actions and the
sub-step lean vector of every footprint. 24,000 episodes, 1,045,855 steps in 43 s on 12 processes (24,105 steps/s);
88 % of the states pressed; 270 MB (`runs/brush_learning/six_axis/data/v1/`). The 6-axis stepper still writes
`BrushInk`'s ink under these orientations: 0 differing pixels over 50 programs
(`runs/brush_learning/six_axis/check_stepper/`, 207,407 inked pixels).

Model (`world_model.py`): state 9 (the lean vector added), action 6; the commanded lean after the step is carried like
the depth (l' = l + dl, scaled to 35°), not learned. The parametric decoder predicts the belly centre, radius and tip
per sub-step as before; the sub-steps' lean vectors are linear from l to l' as in `InkSubsteps`, and the footprint is
rendered with the brush's geometry (`FootprintGeometry`, `footprint_occupancy.py`): the belly is the section of the
contact cone (`lean_section.py`), an ellipse, and the affine map that takes it to a circle keeps the hull with the
tip, so the uneven-capsule distance applies in the mapped frame. On the stamped outlines of 20 leaned programs
(200 points around each footprint) the geometry's inside test agrees on 99.96 % of the points (the disc of the
vertical model: 97.8 %); the decoder's sub-step leans equal the recorded ones (5.6e-17 rad).

Fit as before (15,000 iterations, 7.5 min; `runs/brush_learning/six_axis/wm/parametric_v1/`). Held-out shards 22, 23:

| Measure | All | Lean below 0.5° | 0.5–10° | 10–20° | 20–35° |
|---|---|---|---|---|---|
| Step ink IoU, horizon 1 | 0.973 | 0.980 | 0.971 | 0.974 | 0.965 |
| Step ink IoU, horizon 8 | 0.947 | 0.953 | 0.953 | 0.941 | 0.944 |
| Whole episodes open-loop, ink IoU mean | 0.954 (200) | 0.961 (67) | 0.946 (5) | 0.949 (39) | 0.951 (89) |

Contact error 0.037 / 0.054 mm (horizon 1 / 8, mean), deflection error 0.43 / 0.73°; episode IoU p10 0.920. The
lean bins are the largest lean of the window (or episode). The vertical episodes reach 0.961 against the 3-axis
model's 0.966 on its vertical data; a 2,000-iteration fit gives 0.874.

### Scheme B: the planner improved by agent rounds

An agent session (a subagent of the working session) ran rounds of edits on the planner's stroke programs
(`scripts/program_glyphs.py`, `docs/ur3_brush.md` → Stroke programs) with the leaned brush under ideal tracking, the
procedure of `docs/ur3_brush.md` → Measurements → Agent rounds with tilt techniques with the ideal replay as the
judged ink: round 0 is the planner's plan exported as a simplified program (0.1 mm; the dense export replays the
planner exactly); each round the agent read the previous round's overlays, process tables and the replay's station
profile and wrote variants (each one lever on listed strokes); every variant ran in the replay, and per stroke a
variant replaced its parent when its missing + excess pixels were at least 5 px lower; the composed program is the
round's result. Levers: station corrections (depth by the width error, position by the offset), hand edits of
keypoints, 提 before 折, arc margins, holds, head presses, and the 6-axis ones: tilt macros (侧锋入笔, 侧点, 铺毫), 转笔
twists at corners, air twists. Records: `runs/brush_learning/six_axis/agent/` (`summary.md`, `summary.json`,
`agent_decisions/`, `rounds/`, `scripts/`).

| Characters | Scheme A | Round 0 | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|---|
| 中国人 | 0.894 | 0.888 | 0.926 | 0.932 | 0.940 |
| 12 hanzi (中国人 continued from their round 3) | 0.860 | 0.870 | 0.908 | 0.919 | 0.924 |

- Round 3 of the 12, IoU per character: 中 0.924, 国 0.940, 人 0.961, 文 0.949, 字 0.917, 书 0.923, 法 0.906, 学
  0.905, 写 0.908, 画 0.925, 山 0.891, 水 0.933; precision 0.956, recall 0.965; 4.2 % more rows than the export.
  `scripts/brush_learning_schemes.py --program` (the stepper on the canvas) gives the same values.
- The gain comes from positions, depths and holds: station corrections (round-1 median −52 px per stroke on the 12,
  46 of 64 strokes better, spent after one or two applications; Ma Shan Zheng's thick parts were 1–2.5 mm narrow) and
  hand edits of outline parts the planner does not write (国's hook −281 px, 山's spurs −393 then −594 px, 字's heel).
- Orientation: 转笔 +8° through a corner or hook (−10 px median, kept on 9 strokes, 7 with the turn) and a few tilt
  macros were kept; slow 侧锋入笔 (+12 to +19 px median), 铺毫 (+9 to +30 px), air twists (±1 px) and 转笔 against the
  turn did not help. With the final programs' twist set to 0 the mean is 0.9220, with the lean set to 0 0.9229, both
  0.9215, against 0.9235: orientation is worth 0.002 of the 0.064 over scheme A.
- Scheme B optimises each glyph against its own target with the replay as the judge; it is a per-glyph result, not a
  method for an unseen glyph.

## Reproduction

```bash
R=runs/brush_learning
.venv/bin/python scripts/brush_learning_check_stepper.py --out $R/check_stepper
.venv/bin/python scripts/brush_learning_collect.py --out $R/data/v1 --shards 24 --jobs 12
.venv/bin/python scripts/brush_learning_fit_wm.py --data $R/data/v1 --out $R/wm/parametric_v1 --decoder parametric
.venv/bin/python scripts/brush_learning_fit_wm.py --data $R/data/v1 --out $R/wm/implicit_v1 --decoder implicit
.venv/bin/python scripts/brush_learning_train_policy.py bc-data --data $R/data/v1 --shards 0,1,2,3,4,5 \
    --out $R/bc/train.npz
.venv/bin/python scripts/brush_learning_train_policy.py bc-data --data $R/data/v1 --shards 21 --out $R/bc/test.npz
.venv/bin/python scripts/brush_learning_train_policy.py bptt --residual --no-critic-bootstrap --critic-warmup 0 \
    --world-model $R/wm/parametric_v1/model.pt --data $R/data/v1 --train-shards 6,7,8,9,10,11,12,13,14,15,16,17,18,19,20 \
    --out $R/policy/residual_r1 --iterations 3000 --reward-clip 5
.venv/bin/python scripts/brush_learning_train_policy.py bptt --residual --no-critic-bootstrap --critic-warmup 0 \
    --world-model $R/wm/parametric_v1/model.pt --data $R/data/v1 --train-shards 6,7,8,9,10,11,12,13,14,15,16,17,18,19,20 \
    --out $R/policy/residual_r2 --iterations 4000 --reward-clip 5 --glyphs --collect-tasks 8 --initial-tasks 40
A="--actor r1=$R/policy/residual_r1/best_actor.pt --actor r2=$R/policy/residual_r2/best_actor.pt"
.venv/bin/python scripts/brush_learning_eval_strokes.py --data $R/data/v1 --out $R/eval/strokes_r1_r2 $A
.venv/bin/python scripts/brush_learning_eval_glyphs.py --out $R/eval/glyphs_r1_r2 $A
.venv/bin/python scripts/brush_learning_train_policy.py bptt --residual --no-critic-bootstrap --critic-warmup 0 \
    --actor $R/policy/residual_r2/best_actor.pt --world-model $R/wm/parametric_v1/model.pt --data $R/data/v1 \
    --train-shards 6,7,8,9,10,11,12,13,14,15,16,17,18,19,20 --out $R/policy/residual_r2_cont --iterations 6000 \
    --reward-clip 5 --glyphs --collect-tasks 8 --initial-tasks 40
.venv/bin/python scripts/brush_learning_eval_glyphs.py --out $R/eval/glyphs_r2_cont \
    --actor r2=$R/policy/residual_r2/best_actor.pt --actor r2_cont_best=$R/policy/residual_r2_cont/best_actor.pt
.venv/bin/python scripts/brush_learning_plan_check.py --out $R/plan/check \
    --planner-measures $R/eval/planner_hanzi/measures.jsonl
.venv/bin/python scripts/brush_learning_plan_train.py --world-model $R/wm/parametric_v1/model.pt --out $R/plan/policy_p1
MUJOCO_GL=egl .venv/bin/python scripts/brush_learning_plan_eval.py --world-model $R/wm/parametric_v1/model.pt \
    --out $R/plan/eval_v1 --actor p1=$R/plan/policy_p1/best_actor.pt --optimise --arm --arm-per-set 5
for anchor in commanded actual; do
  MUJOCO_GL=egl .venv/bin/python scripts/brush_learning_eval_arm.py --anchor $anchor \
      --out $R/eval/arm_r2_anchor_$anchor --actor r2=$R/policy/residual_r2/best_actor.pt
done
.venv/bin/python scripts/brush_learning_check_stepper.py --orientation --brush configs/brush_dragged_lean.json \
    --out $R/six_axis/check_stepper
.venv/bin/python scripts/brush_learning_collect.py --out $R/six_axis/data/v1 --shards 24 --jobs 12
.venv/bin/python scripts/brush_learning_fit_wm.py --data $R/six_axis/data/v1 --out $R/six_axis/wm/parametric_v1 \
    --decoder parametric
.venv/bin/python scripts/brush_learning_schemes.py --out $R/six_axis/schemes_a --tile 160 \
    --rule along5=lean:5 --rule along10=lean:10 --rule rel45_10=lean:10,rel:45 \
    --rule fixed45_5=lean:5,mode:fixed,azimuth:45 --rule fixed45_10=lean:10,mode:fixed,azimuth:45 \
    --rule twist=twist:heading
```

The behaviour-cloning actor `bc_v1` was trained and evaluated with an observation of 31 entries, before the target
width was added; the current code reads 32 (`code_snapshot_p3` under `runs/brush_learning/policy/` holds that code).
