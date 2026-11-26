# Brush Learning: Three 6-Axis Brush Schemes

The simulated brush writes a glyph by moving a handle with a 6-axis pose (position x, y, press depth; twist about the
handle axis; lean as a 2-D vector) under ideal tracking. Three schemes produce the motion:

- A. the algorithmic glyph planner, with its orientation by rule;
- B. the planner's stroke programs improved by agent rounds;
- C. the planner corrected by a residual policy trained through a learned world model of the brush in the manner of
  SuperMimic (model fitted on short windows of simulator transitions, policy gradients by backpropagation through
  imagined rollouts), the residual either per step or as a velocity field over the glyph's normalised square.

Chinese targets are Ma Shan Zheng (a brush Kai font; the Make Me a Hanzi strokes registered onto its outline by
`GlyphSourceSet`); other scripts are LXGW WenKai characters and invented glyphs, split into strokes by the skeleton.
Code: `ur3_draw/brush_learning/`; scripts `scripts/brush_learning_*.py`; outputs `runs/brush_learning/six_axis/`
(gitignored). Measured on 2026-11-25 on the host of `PROJECT.md` (RTX 5090, 32 CPU threads). The 3-axis predecessors
(a vertical handle; a centreline-residual policy, a plan-residual policy, per-glyph plan optimisation) are summarised in
section Earlier 3-axis variants; their code and full record are at commit `e27be42`.

## Pipeline

| Part | File | Role |
|---|---|---|
| Ink sub-steps | `ur3_draw/runtime/ink_substeps.py` | control step → 8 footprint updates, shared with `BrushInk` |
| Brush stepper | `brush_stepper.py`, `canvas_frame.py`, `pose6.py`, `stroke_stepper.py` | dragged-contact brush + paper raster under ideal tracking, canvas in mm, 6-axis pose |
| Arm stepper | `arm_stepper.py` | the same interface on the UR3 arm (not used by the schemes) |
| Stroke programs | `stroke_sampler.py` | random 6-axis handle programs for the transition data |
| Transitions | `transition_recorder.py`, `transition_shard.py`, `transition_tensors.py` | states, actions, sub-step footprints, final ink |
| World model | `world_model.py`, `footprint_occupancy.py`, `world_model_fit.py`, `world_model_eval.py` | next brush state + the step's ink around the handle; fit and held-out errors |
| Glyphs | `planned_glyph.py`, `glyph_strokes.py`, `stroke_task.py`, `skeleton_glyph.py`, `skeleton_strokes.py`, `pseudo_glyphs.py`, `training_chars.py` | the planner's plan in the canvas frame; targets; any glyph image through the skeleton; invented glyphs; training characters |
| Scheme A | `orientation_rules.py` | twist and lean of the planner's rows by rule |
| Scheme C | `plan_observation.py`, `patch_window.py`, `plan_follower.py`, `stroke_policy.py`, `velocity_field.py`, `plan_rollout.py`, `ink_score.py` | the plan base, the per-step and the velocity-field residual, rollouts and scores |
| Scheme C training | `plan_bptt.py`, `plan_pool.py`, `plan_snapshots.py`, `imagined_canvas.py` | BPTT through the world model with Dyna snapshots |
| Comparison | `scripts/brush_learning_schemes.py` | A, B and C on the same glyphs |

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
  (`runs/brush_learning/six_axis/check_stepper/summary.json`, 207,407 inked pixels).
- With zero twist and lean the 6-axis stepper writes the 3-axis stepper's ink: the same inked pixel count on every
  one of the 50 programs, and the planner replay gives the same IoU on Ma Shan Zheng 中国人 (0.8800, 0.8881, 0.9145).
- Rate: about 2,800 steps/s per process.

## Transitions and world model

Programs (`StrokeSampler`): one stroke per program: a start in the air, an optional reverse entry (藏锋-like) while
descending, 1–4 arc segments (4–40 mm, curvature up to 1/12 mm⁻¹, 8–60 mm/s, depth ramps in 0.8–9 mm) joined by
smooth bends or turning points (60–170°, optionally with a dwell pressing deeper), and a flick or a return before the
lift; 70 % of the programs also get a smooth twist (±0.6 rad) and lean (0–25° towards a random direction) linear
between keys every 5–20 rows (`StrokeSamplerSettings.orientation_probability`). The recorder keeps the 6-axis actions
and the sub-step lean vector of every footprint. `scripts/brush_learning_collect.py`
(`configs/brush_dragged_lean.json`): 24,000 episodes, 1,045,855 steps in 43 s on 12 processes (24,105 steps/s); 88 %
of the states pressed; 270 MB (`runs/brush_learning/six_axis/data/v1/`). Shards 22 and 23 are held out from the fit.

Model (`world_model.py`): the state transition (`BrushTransition`, MLP 4 × 256) predicts the contact offset from the
new handle, the deflection and the press level; the depth, pressed and the lean vector after the step follow from the
command (l' = l + dl, scaled to 35°). The ink of a step, in handle-relative mm, comes from the parametric decoder: the
belly centre, radius and tip of the 8 sub-step footprints from (state, action), the sub-steps' lean vectors linear
from l to l' as in `InkSubsteps`, rendered with the brush's geometry (`FootprintGeometry`, `footprint_occupancy.py`):
the belly is the section of the contact cone (`ur3_draw/brush/lean_section.py`), an ellipse, and the affine map that
takes it to a circle keeps the hull with the tip, so the uneven-capsule signed distance applies in the mapped frame.
On the stamped outlines of 20 leaned programs (200 points around each footprint) the geometry's inside test agrees on
99.96 % of the points (the disc of the vertical model: 97.8 %); the decoder's sub-step leans equal the recorded ones
(5.6e-17 rad).

Fit (`scripts/brush_learning_fit_wm.py`): 8-step open-loop windows of the 22 training shards, 15,000 iterations of
256 windows, losses on state and on occupancy at 256 query points per step (7.5 min,
`runs/brush_learning/six_axis/wm/parametric_v1/`). Held-out shards 22, 23, by the largest lean of the window (or
episode):

| Measure | All | Lean below 0.5° | 0.5–10° | 10–20° | 20–35° |
|---|---|---|---|---|---|
| Step ink IoU, horizon 1 | 0.973 | 0.980 | 0.971 | 0.974 | 0.965 |
| Step ink IoU, horizon 8 | 0.947 | 0.953 | 0.953 | 0.941 | 0.944 |
| Whole episodes open-loop, ink IoU mean (episodes) | 0.954 (200) | 0.961 (67) | 0.946 (5) | 0.949 (39) | 0.951 (89) |

Contact error 0.037 / 0.054 mm (horizon 1 / 8, mean), deflection error 0.43 / 0.73°; episode IoU p10 0.920. The 3-axis
model reached 0.966 on its vertical data; a 2,000-iteration 6-axis fit gives 0.874.

Exact one-step Jacobians (`step_jacobian.py`): the differentiable stepper set to a recorded state
(`GpuBrushStepper.load_state`; recorded next states and footprints reproduced to 1e-6 mm, the pressing sub-steps
exactly) gives the next contact offset, deflection, press level and the 8 sub-step footprints with their Jacobians
with respect to the state (contact, deflection, press, depth, lean) and the action, by autograd (4,096 transitions in
0.9 s). Against central differences the median relative error of J v is 5e-9; 3 % of the transitions cross a
touch-down or lift. The fit can add a random vector-Jacobian loss (`sobolev_weight`) on a `JacobianSet` of training
transitions (`scripts/brush_learning_step_jacobians.py`, 262,144 transitions in 73 s). Held-out, scaled by typical
magnitudes (`INPUT_SCALE`, `OUTPUT_SCALE`), width 512, 30,000 iterations
(`runs/brush_learning/six_axis/wm/`):

| Model | Footprint Jacobian cosine (mean) | Median relative error | Next-state cosine | Episode ink IoU |
|---|---|---|---|---|
| `parametric_v2_w512` (data v2) | 0.872 | 0.515 | 0.971 | 0.964 |
| `parametric_v3_sob`, Jacobian weight 1 | 0.991 | 0.038 | 0.981 | 0.957 |
| `parametric_v4_sob03`, weight 0.3, data v3 | 0.990 | 0.050 | 0.979 | 0.961 |

Data v3 adds 417 teacher episodes (312,604 steps) to v2 with the same held-out shards. A loss on the exact footprint
values lowers the ink IoU (0.940 -> 0.909 at 6,000 iterations) and 16-step windows give no gain (0.955).

## Glyphs and the planner

The glyph planner of `scripts/refine_glyphs.py prepare` (direction planner, contact path, stroke-end technique with
reverse and return 1.0 and head factor 1.2, no arm-lag rows) plans each glyph; `PlannedGlyphBuilder` maps its rows
to the canvas frame (pressed rows at paper top minus depth, air rows at their commanded height, clipped to 5 mm by the
stepper; em box 70 mm at 15 mm). The 6-axis rows carry the plan's twist and no lean. Any glyph image: the skeleton
strokes become a stroke-segmented glyph (`SkeletonGlyph`: the longest contour of each stroke's region as outline, the
smoothed centreline as median), and the planner plans it.

Evaluation sets: 12 Ma Shan Zheng hanzi (中国人文字书法学写画山水), 12 LXGW WenKai characters of other scripts (A B R S
a g & 3 Ω Ж あ ク) and 8 invented glyphs (seed 11); none of them is in a training pool (`training_chars.py`).

## Scheme A: the planner with rule-based orientation

`OrientationRules` (`orientation_rules.py`) writes a lean and a twist into the planner's rows. The planner's rows are
the vertical handle's lean anchors; a leaned row keeps its anchor there (the tip moves by minus d tan β along the lean
direction), and its depth is compensated by the lean depth rule (`LeanDepthRule`, `docs/ur3_brush.md` → Tilt
techniques) so that the steady band keeps the vertical handle's width. Lean direction: relative to the local heading
(0 leans the top forward along the motion, 90 to its right) or a fixed program azimuth. Twist: the planner's, or the
heading's turn since the stroke's first pressed row.

Mean IoU on the evaluation sets (`runs/brush_learning/six_axis/schemes_a/`), and the rows whose anchor lead reaches
half the lag (ISSUE-061), summed over each set:

| Variant | Hanzi | Other | Invented | Lead rows (hanzi / other / invented) |
|---|---|---|---|---|
| Vertical (the planner) | 0.860 | 0.865 | 0.835 | 0 / 0 / 0 |
| Lean 5° along the motion | 0.857 | 0.853 | 0.827 | 0 / 0 / 0 |
| Lean 10° along the motion | 0.848 | 0.857 | 0.827 | 0 / 0 / 0 |
| Lean 10° at 45° right of the motion | 0.842 | 0.863 | 0.832 | 0 / 0 / 0 |
| Lean 5° to program azimuth 45° | 0.861 | 0.863 | 0.831 | 319 / 823 / 644 |
| Lean 10° to program azimuth 45° | 0.857 | 0.825 | 0.815 | 474 / 1013 / 730 |
| Twist with the heading | 0.540 | 0.667 | 0.619 | 0 / 0 / 0 |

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

## Scheme B: the planner improved by agent rounds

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

## Scheme C: the planner with a residual policy through the world model

Both residuals act on the 6-axis plan base (`plan_follower.py`: move the commanded pose to plan row t + 1 in x, y,
depth, twist and lean) and add a bounded correction (`PLAN_RESIDUAL_LIMIT`: 1.5, 1.5, 0.75 mm, 0.2 rad twist, 10° on
each lean component), zero at the start, so an untrained policy replays the plan exactly (validation IoU equal to the
planner's to 4 decimals). Both are trained the same way (`PlanBpttTrainer`, `plan_bptt.py`): per iteration 64 Dyna
snapshots of real rollouts are rolled 16 rows through the frozen 6-axis world model; a step's reward is its new soft
ink weighted +1 on the glyph target and −1 outside it, divided by the target area, minus a small penalty on the
residual; the policy follows the gradient of the 16-row return (no critic, section What made BPTT stable; Adam, gradient
norm 1). Every 50 iterations the noisy policy writes 4 training glyphs in the stepper and 12 of their rows enter the
buffer of 4,000.

- Per-step residual (`StrokeActor`, `stroke_policy.py`): the observation of `plan_observation.py` (the 9-entry state,
  the previous 6-axis action, the next 8 plan rows relative to the handle in xy and twist) and 80 × 80 patches of the
  ink and the target over 40 mm around the handle (`patch_window.py`); closed loop on the brush state and the ink.
- Velocity-field residual (`VelocityFieldResidual`, `velocity_field.py`): a field over the glyph's normalised square
  ([-1, 1]² over the em box), conditioned on the glyph target over the em box (64 × 64: a CNN feature map sampled
  bilinearly at the handle's position and a global code), queried at the handle's position with the plan's heading,
  depth and pressed flag at row t + 1. It sees neither the brush state nor the ink: the correction is a function of
  where the handle is in the glyph and of the plan there, smooth in position.

Training pool (`scripts/brush_learning_plan_train.py`): 599 Ma Shan Zheng hanzi (one of 600 drawn failed the
registration), 400 LXGW WenKai other-script characters and 400 invented glyphs, the last 8 of each held out for
validation; learning rate 2e-4.

Validation IoU (24 glyphs, 8 per source; the planner 0.8395), 4,000 iterations, 39 min each, both runs at once on the
GPU (`runs/brush_learning/six_axis/policy/{step,field}/train.log`):

| Iterations | 250 | 500 | 1,000 | 2,000 | 3,000 | 3,750 | 4,000 |
|---|---|---|---|---|---|---|---|
| Per-step residual | 0.8443 | 0.8418 | 0.8491 | 0.8497 | 0.8523 | 0.8551 (best) | 0.8540 |
| Velocity field | 0.8445 | 0.8459 | 0.8454 | 0.8455 | 0.8457 | 0.8479 | 0.8496 (best) |

- The per-step residual rises slowly to the end; the field gains in the first 250 iterations, stays at 0.845–0.847
  until 3,250 and rises again at the end.
- Small runs first (46 + 26 + 26 glyphs, 6 per source for validation, 1,500 iterations,
  `runs/brush_learning/six_axis/policy/{step,field}_small/`): at learning rate 5e-5 neither moved in 500 iterations
  (0.8337 → 0.8339 / 0.8343); at 2e-4 the per-step residual reached 0.8422 and the field peaked at 0.8382 (250
  iterations) and fell to 0.8355. On the evaluation sets these small checkpoints give 0.876 / 0.872 / 0.843 (per step)
  and 0.871 / 0.870 / 0.837 (field), against the planner's 0.860 / 0.865 / 0.835.
- Orientation: the residuals lean the handle by 1.2° (per step) and 1.0° (field) on average over the pressed rows of
  the evaluation hanzi. With their twist and lean corrections removed at evaluation (the plan's orientation kept, the
  position and depth corrections as trained; `runs/brush_learning/six_axis/schemes_final/orientation_ablation.json`)
  the per-step residual loses 0.0035 / 0.0033 / 0.0045 IoU on the three sets; the field changes by +0.0051 / −0.0036 /
  −0.0014. The policies were trained with the orientation, so this is an upper bound of what the orientation alone
  gives, not a policy trained without it.

## Comparison

The three schemes on the evaluation sets (`scripts/brush_learning_schemes.py`,
`runs/brush_learning/six_axis/schemes_final/`: `schemes.json`; one sheet per set, `schemes_{hanzi,other,pseudo}.png`,
rows: the variants, target grey, ink inside black, ink outside red). Mean IoU (precision / recall):

| Scheme | Hanzi | Other scripts | Invented |
|---|---|---|---|
| A: the planner (vertical) | 0.860 (0.933 / 0.916) | 0.865 (0.989 / 0.874) | 0.835 (0.970 / 0.857) |
| B: agent rounds, round 3 | 0.924 (0.956 / 0.965) | — | — |
| C: per-step residual | 0.881 (0.940 / 0.933) | 0.883 (0.981 / 0.897) | 0.845 (0.969 / 0.869) |
| C: velocity-field residual | 0.869 (0.933 / 0.926) | 0.873 (0.985 / 0.885) | 0.843 (0.972 / 0.864) |

- B is the highest on hanzi; it edits each evaluation glyph against its own target with the replay as the judge (three
  rounds, about 50 s of replays per round for the 12 plus the agent's reading), so it is a per-glyph optimum, not a
  method for an unseen glyph; it was run on hanzi only.
- C applies to any glyph without seeing it in training: the per-step residual adds 0.021 / 0.017 / 0.010 IoU over the
  planner, mostly through recall (more of the target covered: 0.916 → 0.933 on hanzi, 0.874 → 0.897 on other scripts)
  at the cost of a little precision on hanzi; the velocity field adds 0.009 / 0.008 / 0.008. The field sees neither
  the ink nor the brush state; its correction is a function of the handle's place in the glyph and of the plan there.
- Orientation contributes little in every scheme: A's rules at most 0.001, B's twists and leans 0.002, C's at most
  0.005. The gains come from positions, depths and holds.
- Against the 3-axis variants on Ma Shan Zheng (section Earlier 3-axis variants): the 3-axis plan-residual policy gave
  0.872 against the 6-axis per-step residual's 0.881 (trained on Make Me a Hanzi, not on Ma Shan Zheng); the 3-axis
  per-glyph plan optimisation gave 0.921 against B's 0.924.

## What made BPTT stable

Measured on the 3-axis centreline-residual policy (validation strokes during training; commit `e27be42`,
`runs/brush_learning/policy/`): with the critic's value at the horizon in the actor's objective, five of five runs
collapsed or degraded (twice to an actor that stops inking, once after reaching 0.728 with the critic loss jumping to
280; two runs with the same settings ended at 0.728 and 0); with the 16-step return alone and a residual over a base
controller, the actor improved steadily (0.436 → 0.607 over 3,000 iterations).

- The world model was not what failed: imagined and real 16-step returns from the same snapshots agreed with a
  correlation of 0.952 (bias −0.006, 406 windows) for the untrained residual actor and 0.995 (bias −0.021) for the
  trained one (`runs/brush_learning/eval/diagnose_{zero_residual,r1}.json`).
- The reward gives 0 for not inking and less than 0 for a poor stroke, so a critic that rates pressed states low
  pulls the actor towards lifting. Without the critic the 16-step return covers the ink a step makes and the few steps
  the dragged contact carries its effect; the residual base keeps the start above the do-nothing point.
- A long run still declined slowly after its best while imagined and real returns stayed correlated (0.955), so the
  best validation checkpoint is kept.

Scheme C keeps these choices: a residual over the plan, the H-step return only.

## Earlier 3-axis variants

With a vertical handle (x, y, depth), Make Me a Hanzi targets and the 3-axis world model (code and record at commit
`e27be42`, outputs under `runs/brush_learning/{policy,plan,eval}/`), on the same three kinds of evaluation sets:

| Variant | Hanzi | Other | Invented |
|---|---|---|---|
| Centreline follower (stroke by stroke) | 0.570 | 0.664 | 0.674 |
| Centreline-residual policy, glyph pool, best | 0.789 | 0.821 | 0.787 |
| Glyph planner | 0.869 | 0.865 | 0.835 |
| Plan-residual policy (`policy_p1`) | 0.889 | 0.879 | 0.842 |
| Per-glyph plan optimisation through the world model, from the planner | 0.920 | 0.926 | 0.907 |

- The centreline-residual policy writes each stroke from its centreline without the planner's stroke structure and
  stays below the planner on hanzi.
- Per-glyph plan optimisation moved every row by at most (2, 2, 1) mm along the gradient of the imagined whole-glyph
  return, each step kept only if the stepper replay improved (without the check the imagination was exploited: on 中
  0.889 → 0.921 after 10 steps, back to 0.898 after 40); 30.5 s per glyph.
- On the UR3 arm (5 glyphs per set, actions anchored at the simulated tip) every variant lost: the planner 0.832 /
  0.749 / 0.748, the plan-residual policy 0.855 / 0.793 / 0.770, the optimised plans 0.841 / 0.783 / 0.783 (ISSUE-068).
- On Ma Shan Zheng hanzi the 3-axis planner gives 0.860, the plan-residual policy 0.872 and the plan optimisation
  0.921 (`runs/brush_learning/plan/eval_msz/`).

## Reproduction

```bash
R=runs/brush_learning
.venv/bin/python scripts/brush_learning_check_stepper.py --out $R/check_stepper
.venv/bin/python scripts/brush_learning_check_stepper.py --orientation --brush configs/brush_dragged_lean.json \
    --out $R/six_axis/check_stepper
.venv/bin/python scripts/brush_learning_collect.py --out $R/six_axis/data/v1 --shards 24 --jobs 12
.venv/bin/python scripts/brush_learning_fit_wm.py --data $R/six_axis/data/v1 --out $R/six_axis/wm/parametric_v1 \
    --decoder parametric
.venv/bin/python scripts/brush_learning_schemes.py --out $R/six_axis/schemes_a --tile 160 \
    --rule along5=lean:5 --rule along10=lean:10 --rule rel45_10=lean:10,rel:45 \
    --rule fixed45_5=lean:5,mode:fixed,azimuth:45 --rule fixed45_10=lean:10,mode:fixed,azimuth:45 \
    --rule twist=twist:heading
for k in step field; do
  .venv/bin/python scripts/brush_learning_plan_train.py --residual $k \
      --world-model $R/six_axis/wm/parametric_v1/model.pt --out $R/six_axis/policy/$k --iterations 4000 --lr 2e-4
done
A=$R/six_axis/agent/rounds/chars_12/programs
.venv/bin/python scripts/brush_learning_schemes.py --out $R/six_axis/schemes_final --tile 160 \
    --program "B:r3=$A/{font}_{char}_r3.json" \
    --policy C:step=$R/six_axis/policy/step/best_policy.pt --policy C:field=$R/six_axis/policy/field/best_policy.pt
```

Scheme B's rounds: `runs/brush_learning/six_axis/agent/summary.md` (export, round scripts, recorded decisions).
