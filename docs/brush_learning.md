# Brush Learning: 6-Axis Brush Schemes

The simulated brush writes a glyph by moving a handle with a 6-axis pose (position x, y, press depth; twist about the
handle axis; lean as a 2-D vector) under ideal tracking. Four schemes produce the motion:

- A. the algorithmic glyph planner, with its orientation by rule;
- B. the planner's stroke programs improved by agent rounds;
- C. the planner corrected by a residual policy in the manner of SuperMimic: trained through a learned world model of
  the brush (model fitted on short windows of simulator transitions, policy gradients by backpropagation through
  imagined rollouts), the residual either per step or as a velocity field over the glyph's normalised square; or, at
  scale, a fovea residual trained on per-glyph optimised rows (DAgger) with backpropagation through a differentiable
  brush stepper;
- D. the fovea residual's rows optimised stroke by stroke at inference, by gradient through the differentiable
  stepper, each stroke against its own outline.

Chinese targets are Ma Shan Zheng (a brush Kai font; the Make Me a Hanzi strokes registered onto its outline by
`GlyphSourceSet`); other scripts are LXGW WenKai characters and invented glyphs, split into strokes by the skeleton.
Code: `ur3_draw/brush_learning/`; scripts `scripts/brush_learning_*.py`; outputs `runs/brush_learning/six_axis/`
(gitignored). Schemes A–C with the world-model residuals measured on 2026-11-25, the GPU steppers, the fovea residual
and scheme D from 2026-11-26 to 2026-11-28, the alignment evaluation on 2026-12-02, on the host of `PROJECT.md` (RTX
5090, 32 CPU threads). The 3-axis predecessors (a vertical handle; a centreline-residual policy, a plan-residual
policy, per-glyph plan optimisation) are summarised in section Earlier 3-axis variants; their code and full record are
at commit `e27be42`.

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
| GPU steppers | `gpu_stepper.py`, `diff_stepper.py`, `stroke_iteration_graph.py` | the brush stepper batched in torch with the CPU stepper's ink; its soft-raster form; one optimiser iteration as a CUDA graph |
| Per-stroke score | `stroke_score.py`, `gpu_stroke_score.py`, `stroke_segments.py` | each glyph stroke's own ink against its own outline |
| Per-glyph optimisation | `replay_farm.py`, `gpu_evolution.py`, `glyph_optimiser.py`, `stroke_optimiser.py` | ES and gradient search on smooth row offsets, per glyph or per stroke |
| Scheme C at scale | `training_pool.py`, `gpu_plan_observation.py`, `gpu_plan_rollout.py`, `fovea_policy.py`, `plan_scale_trainer.py`, `stepper_pool.py`, `plan_ppo.py` | the fovea residual trained on optimised rows with DAgger and BPTT through the differentiable stepper; PPO |
| Comparison | `scripts/brush_learning_schemes.py`, `scripts/brush_learning_stroke_iou.py` | A–D on the same glyphs; whole-glyph and per-stroke IoU |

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

## GPU and differentiable steppers

`GpuBrushStepper(config, canvas_mm, batch, device)` (`gpu_stepper.py`) runs the 6-axis stepper for a batch of
brushes in float64 torch with the same formulas (sub-steps, dragged contact, leaned footprint, polygon stamping): 0
differing pixels against `BrushStepper` over 50 random 6-axis programs and 14 glyph replays, state vectors within
7e-15 (`scripts/brush_learning_check_gpu_stepper.py`); a batch of 4,096 replays runs at about 197,000 steps/s.
`snapshot()` returns a `BrushStepperState` (every dynamic field) and `restore(state)` restarts a batch from it exactly.

`DiffBrushStepper(config, canvas_mm, batch, device, tau_mm, relax_mm)` (`diff_stepper.py`) has the GPU stepper's
dynamics and a soft raster: each footprint's signed distance through sigmoid(−sdf / τ), the footprints of a step
combined as a noisy-OR in log space. `SoftStamp` keeps only the footprint parameters and window corners and recomputes
each footprint window in backward (peak memory 1.60 → 0.28 GiB on four glyphs, 7 % slower). The stepper always takes
the leaned and turning branches, so that lean and twist have gradients at lean 0 and at constant twist.

- Tension switch: exact (`relax_mm` 0), the ink jumps under 30 nm perturbations; relaxed by 0.02 mm, autograd
  agrees with central differences of the soft IoU at every step from 1e-2 to 1e-5 (the planner's 中, τ 0.05 mm, four
  random smooth directions over the pressed rows: autograd 0.0060 / −0.0038 / 0.0057 / 0.0178, differences
  0.0063–0.0068 / −0.0049 to −0.0038 / 0.0056–0.0069 / 0.0172–0.0179); with the exact switch the differences grow as
  the step shrinks (1.25 at 1e-3, 61 at 1e-5 in the first direction, autograd −0.004).
- Soft-raster width: the noisy-OR of many overlapping footprints inks pixels just outside the exact footprint union,
  more the wider τ; `set_tau` narrows τ during an optimisation (section Scheme D).
- Fixed windows: `set_window(px)` stamps every brush through square windows of that size (brushes in the air at a far
  footprint) and records in `need_px` the largest window a footprint needed, so a step makes no host synchronisation.
  `StrokeIterationGraph` (`stroke_iteration_graph.py`) captures one optimiser iteration (forward, backward, Adam step
  with `capturable`) as a CUDA graph with per-row windows from the base rows plus 8 px, widened and captured again
  when a footprint outgrows them: 1.65 times faster end to end on 20 iterations of three glyphs; with three runs
  sharing the GPU, the first stroke of 12 hanzi in 555 s against 867 s and of 64 hanzi in 1,039 s against 1,365 s.
  A replay launches about 629,000 kernels and runs GPU-bound.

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

## Per-stroke IoU

`StrokeInk` (`stroke_score.py`) replays rows and stamps every footprint also into the raster of the glyph stroke being
written (`StrokeSegments`, `stroke_segments.py`: each stroke's steps are its approach in the air, its pressed rows and
its lift, by the planner's stroke index per row); each stroke's ink is scored against its own outline
(`stroke_targets`). Per glyph: the mean IoU of the strokes of at least 100 px (`MIN_STROKE_PX`, 6.25 mm²), their
minimum, and the pooled IoU (the strokes' intersections over their unions, all strokes); per set: means over glyphs.
Ink that spills from one stroke onto a neighbouring stroke counts against it, which the whole-glyph IoU does not see:
whole-glyph ES on two other-script glyphs reaches 0.976 whole-glyph and 0.779 per stroke. `GpuStrokeScore`
(`gpu_stroke_score.py`) gives the same counts on the GPU stepper; `scripts/brush_learning_stroke_iou.py` scores the
schemes (the planner, stroke programs, policies, saved rows) on the evaluation sets.

- Hanzi outlines are the Make Me a Hanzi strokes registered onto the Ma Shan Zheng outline; every stroke has at least
  100 px. Skeleton glyphs split into many short strokes: 79 of the 148 strokes of the other-script set and 68 of the
  126 of the invented set are under 100 px (0.4 % and 0.8 % of the stroke area).
- A skeleton stroke's outline is the longest contour of its region, so it covers the counters it encloses: on & the
  union of the stroke outlines is 13,544 px against the glyph's 11,525 (IoU 0.851); invented glyphs 0, 2, 4: 0.980 /
  0.984 / 0.987; every other evaluation glyph at least 0.997.

## Per-glyph optimisation

Smooth offsets on a glyph's rows: knots every k rows, linear in between, one offset per knot and axis in units of a
per-axis scale.

- Evolution strategies judged in the exact stepper (`replay_farm.py`, `gpu_evolution.py`,
  `scripts/brush_learning_ceiling.py`): 0.952–0.978 whole-glyph IoU on seven evaluation glyphs in 400 generations;
  0.9835 / 0.9877 / 0.9912 on 中 / 人 / B with finer knots and about 1,500 generations; the remaining wrong pixels lie
  almost all within one pixel of the target's boundary. From the planner, 100 generations on 26 CPU workers: hanzi
  0.854 → 0.932, other scripts 0.850 → 0.937 on 268 glyphs, about 32 glyphs per hour.
- Gradient (`GlyphOptimiser`, `glyph_optimiser.py`): Adam on the soft IoU through the differentiable stepper (switch
  relaxed 0.02 mm), judged by exact replays: seven evaluation glyphs from the planner 0.875 → 0.945 in 60 iterations.
  Refining 128 expert-iteration teachers (batch 32, 60 iterations): hanzi 0.924 → 0.949, invented 0.921 → 0.952,
  other scripts 0.877 → 0.911, about 43 glyphs per hour.
- PPO on the per-step residual in the exact stepper (`stepper_pool.py`, `plan_ppo.py`,
  `scripts/brush_learning_plan_rl.py`) did not improve the deterministic residual on the glyphs it was fitted on: the
  corrections that matter (about 0.1–0.2 mm) are smaller than the exploration noise.

## Scheme C at scale: the fovea residual

- Observation (`GpuPlanObserver`, `gpu_plan_observation.py`): the vector of `plan_observation.py`, context patches of
  the ink and the target over 40 mm at 2 px/mm, and a fovea of 16 mm at the canvas 4 px/mm, from exact or soft ink.
  `FoveaActor` (`fovea_policy.py`): context and fovea encoders, MLP width 512, the residual bounds of scheme C.
- Rollout (`GpuPlanRollout`, `gpu_plan_rollout.py`): a batch of glyphs written in lockstep in the GPU stepper; a zero
  residual reproduces the plan replay's IoU and a saved `StrokeActor` the CPU rollout's (poses within 4e-6 mm); 64
  pool glyphs take 58 ms per step.
- Training (`PlanScaleTrainer`, `plan_scale_trainer.py`, `scripts/brush_learning_plan_scale.py`): a GPU ring buffer
  of 400,000 observations labelled with the teacher's per-row offset from the plan, filled by teacher replays (noise of
  0.2 `PLAN_RESIDUAL_LIMIT` on the executed teacher steps) and by the actor's own rollouts (256 glyphs every 400
  iterations, DAgger); a behaviour-cloning loss and, every 10 iterations, 32 BPTT windows of 16 steps from the actor's
  rollout snapshots through the differentiable stepper (weight 0.1); 10,000 iterations, learning rate 1e-4, 78 min.
- Teachers: 1,160 training-pool glyphs (504 hanzi, 328 other-script, 328 invented), per glyph the best by exact replay
  of ES, gradient and expert-iteration rows (teacher IoU 0.944 / 0.940 / 0.929, the planner 0.859 / 0.851 / 0.801).
  Expert iteration: the student's rows refined by the gradient optimiser join the teachers where they beat them.
- Held-out evaluation (`scripts/brush_learning_heldout_eval.py`): 64 training-pool glyphs per source that no teacher
  covers, in the exact GPU rollout. The student `rl/ei_s1_dart`: whole-glyph 0.906 / 0.929 / 0.860 (the planner 0.862 /
  0.851 / 0.793); per stroke on the 64 hanzi 0.876 (the planner 0.835).
- The student stays below its teachers: on 64 of its training glyphs (teachers 0.935) it writes 0.887; per-stroke
  teachers for the hanzi (527 glyphs, per stroke 0.873 → 0.938) leave the held-out student at 0.875 per stroke.

## Sensed observation

The fovea residual can be trained and run on what the real workcell measures instead of the simulator's state:
- `SensedPlanObserver`, `sensed_observation.py`;
- `--observation sensed` of `scripts/brush_learning_plan_scale.py`.

Observers plug into the rollouts and the trainer through `PlanObserver` and `ObserverFactory` (`plan_observer.py`).
`GpuPlanObserver` is the privileged default. `ObserverChoice` (`observer_choice.py`) names the observation, and a
saved policy records it, so evaluation rebuilds the same observer.

Vector: the layout of `plan_observation.py`, so the plan base (`plan_base_action`) reads it unchanged. The state
entries:

| Entry | Privileged | Sensed |
|---|---|---|
| 0 | pressed flag | the wrist sensor's normal force reading (N) |
| 1–5 | contact offset, bend direction, press level | 0: no sensor gives them |
| 6–8 | depth, lean | depth, lean (joint encoders and the paper height) |

How the force reading is made:
- In training: 0.203 N/mm × depth (`configs/brush_contact.json`) plus Gaussian noise of 0.08 N per reading.
- On the arm: the world z of the tared reading of `WristForceSensor` (`docs/force_sensor.md`).

Patches, context (80 × 80 over 40 mm) and fovea (64 × 64 over 16 mm) on the cells of `GpuPlanObserver`'s windows, 3
channels:
- the wrist camera's ink reading;
- the glyph target;
- the reading's validity.

The camera reading comes from:
- in training: `GpuWristView`, with noise of 0.05 per image pixel (`docs/wrist_view.md` → GPU reading);
- on the arm: `WristView.read` of the rendered `right/wrist_cam` image.

`FoveaActor(vector_dim, width, channels)` takes the channel count.

Ablations: `--sense state` replaces only the state and keeps the exact ink patches; `--sense camera` replaces only
the patches and keeps the simulator's state.

Regression: through the observer interface, `ei_s1_dart` writes the 192 held-out glyphs with the same IoU as before,
glyph for glyph (largest difference 0.0; `runs/wrist_view/regress_heldout.json`).

Small runs (`runs/brush_learning/six_axis/sensed/small_*`):
- Every variant from scratch, with the same settings: 48 training glyphs (the first 48 with teachers, all hanzi),
  2,000 iterations, collection every 400 (48 glyphs), BPTT every 10 (32 windows, weight 0.1), buffer 100,000,
  teacher noise 0.2, learning rate 2e-4.
- Validation: the 24 pool glyphs, 8 per source. The best of the evaluations every 500 iterations:

| Observation | Validation IoU | Hanzi / other / invented | Best iteration |
|---|---|---|---|
| Plan | 0.8276 | 0.857 / 0.847 / 0.779 | — |
| Privileged | 0.8438 | 0.889 / 0.854 / 0.789 | 1,000 |
| Sensed state, exact ink | 0.8322 | 0.879 / 0.847 / 0.771 | 1,000 |
| Simulator state, camera ink | 0.8272 | 0.875 / 0.838 / 0.769 | 500 |
| Sensed (both) | 0.8275 | 0.873 / 0.840 / 0.770 | 500 |

- With the camera's patches the residual no longer gains over the plan. With the sensed state and exact ink it keeps
  0.005 of the privileged run's 0.016.
- Every variant gains on hanzi, the only source it was trained on. The camera variants lose on the other two
  sources.
- The sensed run's behaviour-cloning loss falls lower than the privileged run's: 0.009 against 0.012 at iteration
  2,000.

Full pool, sensed observation (`runs/brush_learning/six_axis/sensed/full_sensed/`):
- Training: from scratch, on the 1,160 teacher glyphs of `ei_s1_dart` without its initialisation.
- Settings: learning rate 2e-4, 10,000 iterations, collection every 400 (256 glyphs), BPTT every 10 (32 windows,
  weight 0.1), buffer 300,000, teacher noise 0.2.
- Validation IoU every 1,000 iterations:
  - 0.8525, 0.8570, 0.8645, 0.8615, 0.8703, 0.8735, 0.8778, 0.8764, 0.8763, 0.8793;
  - the best is the last;
  - per source: hanzi 0.897, other 0.914, invented 0.827, against the plan's 0.857 / 0.847 / 0.779.
- Comparison: `ei_s1_dart`, privileged and initialised from an earlier student, reached 0.8964 on the same 24 glyphs.

The privileged residual with the same settings, from scratch (`runs/brush_learning/six_axis/sensed/full_privileged/`),
for comparison:
- Validation IoU every 1,000 iterations: 0.8522, 0.8615, 0.8769, 0.8780, 0.8812, 0.8848, 0.8894, 0.8888, 0.8882,
  0.8914.
- The best is the last, 0.8914 (hanzi 0.907, other 0.924, invented 0.844).

On the 192 held-out glyphs (`scripts/brush_learning_heldout_eval.py --strokes`,
`runs/brush_learning/six_axis/sensed/heldout_full.json`):

| Rows | Whole glyph | Hanzi / other / invented | Hanzi per stroke |
|---|---|---|---|
| Plan | 0.8355 | 0.862 / 0.851 / 0.793 | 0.835 |
| Privileged, from scratch | 0.8956 | 0.906 / 0.925 / 0.856 | 0.876 |
| Sensed, from scratch | 0.8839 | 0.894 / 0.917 / 0.841 | 0.864 |

The sensed residual keeps 80 % of the privileged one's gain over the plan on the whole glyph (0.048 of 0.060) and
71 % per stroke (0.029 of 0.041).

On the arm (`scripts/brush_learning_arm_policy.py`, 月我光, servos, anchor "actual"):
- Inputs at every step:
  - the sensed student reads the rendered wrist image and the tared force sensor;
  - the privileged student reads the arm's bristle state and its canvas ink.
- Means over the three glyphs (`runs/brush_learning/six_axis/sensed/arm_small.json`):

| Rows | Arm whole-glyph IoU | Arm per-stroke IoU |
|---|---|---|
| Plan | 0.842 | 0.816 |
| Privileged, small | 0.851 | 0.821 |
| Sensed, small | 0.846 | 0.820 |

## Scheme D: the student refined per stroke

`StrokeOptimiser` (`stroke_optimiser.py`; `scripts/brush_learning_stroke_teachers.py`) optimises the student's rows
stroke by stroke in writing order. For each stroke the earlier strokes stay at their optimised rows: the exact
stepper state they leave (`snapshot` / `restore`) and their ink are the start. The stroke's steps get knot offsets
(every 2 rows), Adam (learning rate 0.05) on the soft IoU of the stroke's own ink against its own outline, the soft
raster's τ annealed geometrically from 0.05 to 0.01 mm over 240 iterations, the switch relaxed by 0.02 mm; every 5
iterations the exact per-stroke IoU of the rows in the GPU stepper, the best rows kept. Each iteration is one CUDA
graph replay (`StrokeIterationGraph`). A batch of glyphs advances one stroke per round.

- τ: at 0.05 mm the soft ink above 0.5 covers 2.3–2.8 % more pixels than the exact raster (97–156 px at 0.02, 25–68
  at 0.01 on 中国人), so a wide τ leaves a one-pixel band along the outline un-inked. From the `ei_s1_dart` rows of
  中国人, knots every 2 rows (`runs/brush_learning/six_axis/rl/archive/stroke_*`; edge: outline not inked within 1 px
  of its edge; outside: ink outside the glyph; fractions of the outline area):

  | Iterations per stroke | τ (mm) | Per-stroke 人 / 中 / 国 | Mean | Whole-glyph | Edge | Outside |
  |---|---|---|---|---|---|---|
  | 400 | 0.05 | 0.9684 / 0.9624 / 0.9624 | 0.9644 | 0.9708 | 0.0236 | 0.0017 |
  | 400 + 120 | 0.05, then 0.01 | 0.9904 / 0.9849 / 0.9863 | 0.9872 | 0.9894 | 0.0052 | 0.0035 |
  | 120 | 0.01 | 0.9766 / 0.9626 / 0.9693 | 0.9695 | 0.9740 | 0.0098 | 0.0081 |
  | 120 | 0.05 → 0.01 | 0.9837 / 0.9717 / 0.9790 | 0.9782 | 0.9811 | 0.0078 | 0.0060 |
  | 240 | 0.05 → 0.01 | 0.9871 / 0.9802 / 0.9806 | 0.9827 | 0.9852 | 0.0065 | 0.0055 |

  A wide τ first moves the rows and a narrow one then fits the edge; knots every 4 rows give 0.9566 at 400 iterations.
- Results (`runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/`, 240 iterations, three runs sharing the GPU):
  12 evaluation hanzi in one batch, 9,422 s; 64 held-out hanzi, 13,156 s (206 s per glyph); 20 other-script and
  invented glyphs, 19,055 s (one invented glyph has 2,377 rows). Every stroke of the 12 evaluation hanzi reaches at
  least 0.956 per stroke, 38 of 64 at least 0.98; held-out, 472 of 505 strokes reach 0.95 and 238 reach 0.98. On &
  the strokes reach 0.987 and the whole glyph 0.843: the outlines cover the upper counter (section Per-stroke IoU),
  which the optimiser fills.
- Earlier setting (`stroke_opt/k4/`: knots every 4 rows, 120 iterations at τ 0.05): 12 evaluation hanzi 0.945 per
  stroke, 64 held-out 0.939.

## Smooth rows

Scheme D's rows change the handle's twist and lean from step to step: on 我 and the 17 characters of 静夜思 the
second difference of the twist has an RMS of 0.060 rad on the pressed rows (the student's 0.011), and the UR3 written
kinematically (joints set to the IK solution every step) needs joint accelerations of 20.5 rad/s² RMS on its busiest
joint and up to 8 rad/s. Two penalties make the rows smooth:

- Student (`ScaleSettings.smooth_weight`, `plan_scale_trainer.py`): in every BPTT window, the mean squared second
  difference of the residual over the window's steps (units of `PLAN_RESIDUAL_LIMIT`, summed over the axes), added to
  the loss with that weight.
- Scheme D (`StrokeSettings.smooth`, `stroke_optimiser.py`, `stroke_iteration_graph.py`; `--smooth` of
  `scripts/brush_learning_stroke_teachers.py`): per segment, the mean over its rows of the squared second difference of
  the offsets (units of `scale`) weighted per axis, added to the negative soft IoU; the segment's start row carries
  the offset the earlier segments left on it. Without that start offset the twist drifts within a stroke (−0.47 rad by
  the end of a stroke of 低) and returns in one step as the brush lifts (12 rad/s on the wrist).

Measured from the poses of the rows (`runs/brush_learning/six_axis/rl/smooth/`): per-stroke IoU under ideal tracking;
twist second difference RMS on pressed rows; joint acceleration RMS of the kinematic replay on the busiest joint (mean
over glyphs); the largest joint speed over glyphs; per-stroke IoU of the same rows on the scene's joint servos (PD,
20 Hz, commanded anchor). Settings as in section Scheme D otherwise.

| Rows | Glyphs | Ideal | Twist d² (rad) | Joint accel (rad/s²) | Peak speed (rad/s) | Servo |
|---|---|---|---|---|---|---|
| Student `ei_s1_dart` | 上乡月 | 0.895 | 0.012 | 6.9 | 1.9 | 0.842 |
| D | 上乡月 | 0.981 | 0.061 | 21.5 | 5.9 | 0.811 |
| D, smooth 0.01 (no start offset) | 上乡月 | 0.977 | 0.024 | 10.8 | 5.1 | 0.867 |
| D, smooth 0.03 (no start offset) | 上乡月 | 0.972 | 0.018 | 9.3 | 4.8 | 0.870 |
| D, smooth 0.3 (no start offset) | 上乡月 | 0.956 | 0.012 | 7.6 | 2.8 | 0.870 |
| Student `smooth/student_s1` | 上乡月 | 0.881 | 0.005 | 4.3 | 1.2 | 0.845 |
| D from `student_s1`, smooth 0.01 | 上乡月 | 0.972 | 0.024 | 7.9 | 2.9 | 0.874 |
| D from `student_s1`, smooth 0.01 / 0.05 on twist and lean | 上乡月 | 0.967 | 0.011 | 4.8 | 1.9 | 0.874 |
| D from `student_s1`, smooth 0.05 on twist and lean only | 上乡月 | 0.971 | 0.010 | 4.7 | 2.3 | 0.872 |
| D from `student_s1`, smooth 0.02 on twist and lean only | 上乡月 | 0.972 | 0.015 | 5.8 | 2.3 | 0.871 |
| D from `student_s1`, smooth 0.02 on twist and lean only, 400 iterations | 上乡月 | 0.976 | 0.014 | 5.8 | 2.9 | 0.868 |
| D, smooth 0.05 on twist and lean only | 上乡月 | 0.977 | 0.013 | 7.2 | 2.8 | 0.869 |
| D, smooth 0.02 on twist and lean only | 上乡月 | 0.978 | 0.017 | 7.7 | 3.6 | 0.867 |
| D, smooth 0.05 on twist and lean only, 400 iterations | 上乡月 | 0.979 | 0.014 | 7.1 | 2.3 | 0.868 |
| Student `ei_s1_dart` | 18 | 0.887 | 0.011 | 5.8 | 3.3 | 0.802 |
| Student `student_s1` | 18 | 0.880 | 0.005 | 3.8 | 1.8 | 0.808 |
| D | 18 | 0.977 | 0.060 | 20.5 | 8.0 | 0.756 |
| D, smooth 0.01 (no start offset) | 18 | 0.972 | 0.031 | 13.7 | 12.0 | 0.804 |
| D from `student_s1`, smooth 0.01 / 0.05 on twist and lean | 18 | 0.967 | 0.013 | 5.0 | 4.9 | 0.817 |
| D, smooth 0.05 on twist and lean only, 400 iterations | 18 | 0.975 | 0.014 | 6.7 | 8.2 | 0.805 |

- `student_s1`: `ei_s1_dart` trained 3,000 more iterations with `smooth_weight` 1, BPTT every 2 iterations, learning
  rate 5e-5 (76 min); validation IoU 0.890 (`ei_s1_dart` 0.896), the residual's roughness in the BPTT windows 0.019 →
  0.007 over the run.
- On 静夜思 (20 positions), D from `ei_s1_dart` with 0.05 on twist and lean only and 400 iterations
  (`smooth/poem_o05_i400/`) gives per-stroke 0.975 and whole-poem 0.982 (unsmoothed D
  0.977 / 0.984), the lowest characters 思 and 霜 0.967, on the servo arm 0.807 (unsmoothed 0.762); 我 0.980 per
  stroke and 0.985 whole glyph (unsmoothed 0.980). 18 glyphs in one batch take 13,642 s. D from `student_s1` with
  0.01 / 0.05 and 240 iterations (`smooth/poem_final/`) gives 0.967 / 0.978, 霜 0.953, servo 0.818, in 6,367 s.
- The remaining peaks (4.9 rad/s on the wrist for `poem_final/`, 8.2 rad/s for `poem_o05_i400/` on 霜) are the twist
  swinging in the first steps of the air move after a stroke (霜, steps 407–416: +0.82 → −0.84 rad, then back to +0.15
  over the next 25 steps of the 45-step air move); the second difference does not penalise a twist that changes at a
  steady rate.
- On 上乡月 (`smooth/tune/`): the penalty on x, y and depth costs 0.004 IoU and leaves the joint accelerations as they
  are (4.8 against 4.7 rad/s²); weight 0.02 instead of 0.05 on twist and lean adds 0.001 IoU and 7–23 % to the
  accelerations; 400 iterations instead of 240 add 0.002–0.004 IoU at the same accelerations; starting from
  `student_s1` instead of `ei_s1_dart` costs 0.006 IoU and lowers the accelerations by 25–35 %.

## Own-width targets

The registered stroke outlines (`stroke_targets`) widen where a stroke meets another, and every variant follows them:
on 我, replayed in the `BrushStepper` (`runs/brush_learning/six_axis/rl/smooth/crossing/`, strokes that cross another,
a sub-step at a crossing when its belly centre lies in its own outline and another's), the belly diameter at the
crossings over the diameter elsewhere is 1.76 for the planner, 1.80 for `student_s1`, 1.75 for D and 1.71 for D with
the smooth rows; the outlines' own width there is 1.56–1.88 times their width elsewhere; the planner's depth is 5.74 mm
at the crossings against 3.23 mm elsewhere.

`OwnWidthTargets` (`own_width_targets.py`; `--targets own_width` of `scripts/brush_learning_stroke_teachers.py`) keeps
every stroke at its own width through the crossings: within `near_px` (4 px) of the other strokes' outlines a stroke's
target is the tube of its median, with the radius interpolated along the median between the samples away from the
other strokes. The junction fillets belong to no stroke: the union of the targets covers 0.983 / 0.970 / 0.988 of
我 / 故 / 地 (IoU with the glyph).

D against these targets on 我故地 (from `student_s1`, smooth 0.01 / 0.05, 240 iterations, `crossing/own_width_d/`),
against D with the same settings and the registered outlines (`poem_final/`):

| | 我 | 故 | 地 |
|---|---|---|---|
| Belly diameter, crossings / elsewhere, registered | 1.71 | 1.29 | 1.13 |
| Belly diameter, crossings / elsewhere, own width | 1.33 | 1.08 | 0.95 |
| Depth at crossings (mm), registered | 6.02 | 4.30 | 4.10 |
| Depth at crossings (mm), own width | 4.76 | 3.84 | 3.58 |
| Per-stroke IoU against the own-width targets | 0.971 | 0.959 | 0.973 |
| Whole-glyph IoU, registered | 0.980 | 0.979 | 0.980 |
| Whole-glyph IoU, own width | 0.964 | 0.957 | 0.972 |

The start rows (`student_s1`) on 我 press 5.85 mm deep at the crossings and 3.25 mm elsewhere.

On 静夜思 and 我, D from `ei_s1_dart` with 0.05 on twist and lean only and 400 iterations against the own-width
targets (`smooth/poem_own_width/`, the rows of the demo videos), against the same run on the registered outlines
(`poem_o05_i400/`); `eval_poem_own_width.json` (per-stroke IoU against the own-width targets),
`eval_poem_own_width_registered.json` (against the registered outlines), `crossing/final2_<char>.json`, the videos
`rl/videos/wo_ur3_own.mp4` and `poem_ur3_own.mp4` (`poem_ur3_own.json`):

| | Registered outlines | Own width |
|---|---|---|
| Per-stroke IoU against the own-width targets, 20 positions | 0.934 | 0.975 |
| Per-stroke IoU against the registered outlines, 20 positions | 0.975 | 0.934 |
| Whole-poem IoU | 0.982 | 0.973 |
| Lowest whole-glyph IoU | 霜 0.973 | 霜 0.956 |
| 我 per-stroke (own-width targets) / whole glyph | 0.914 / 0.985 | 0.981 / 0.972 |
| Belly diameter, crossings / elsewhere, 我 / 故 / 地 / 霜 / 思 | 1.77 / 1.16 / 1.14 / 0.91 / 1.00 | 1.36 / 1.01 / 0.95 / 0.90 / 0.98 |
| Depth at crossings / elsewhere on 我 (mm) | 5.94 / 3.36 | 4.74 / 3.41 |
| Ink of a stroke in another stroke's outline, 我故地霜思 (px) | 245 | 70 |
| Joint acceleration, busiest joint (rad/s², 18 glyphs) | 6.7 | 6.4 |
| Peak joint speed (rad/s) | 8.2 (霜, wrist 3) | 5.1 (霜, elbow) |
| Servo per-stroke, 20 positions, each against its own targets | 0.807 | 0.808 |
| Time for the batch of 18 glyphs (s) | 13,642 | 10,275 |

Against the own-width targets the planner gives 0.792 on 我 and 0.831 over the 20 positions, the student `ei_s1_dart`
0.835 and 0.876 (`eval_poem_planner_student_own.json`).

## Comparison

The schemes on the evaluation sets (`scripts/brush_learning_schemes.py`; `runs/brush_learning/six_axis/schemes_final/`
for A, B and the world-model residuals, `schemes_stroke_opt/` for A, B, C per step, the fovea residual and D, the
shared variants equal to 3 decimals: `schemes.json`; one sheet per set, `schemes_{hanzi,other,pseudo}.png`, rows: the
variants, target grey, ink inside black, ink outside red). Whole-glyph mean IoU (precision / recall):

| Scheme | Hanzi | Other scripts | Invented |
|---|---|---|---|
| A: the planner (vertical) | 0.860 (0.933 / 0.916) | 0.865 (0.989 / 0.874) | 0.835 (0.970 / 0.857) |
| B: agent rounds, round 3 | 0.924 (0.956 / 0.965) | — | — |
| C: per-step residual (world model) | 0.881 (0.940 / 0.933) | 0.883 (0.981 / 0.897) | 0.845 (0.969 / 0.869) |
| C: velocity-field residual (world model) | 0.869 (0.933 / 0.926) | 0.873 (0.985 / 0.885) | 0.843 (0.972 / 0.864) |
| C: fovea residual (`ei_s1_dart`) | 0.909 (0.961 / 0.943) | 0.921 (0.977 / 0.941) | 0.890 (0.968 / 0.917) |
| D: fovea residual refined per stroke | 0.984 (0.994 / 0.991) | 0.977 (0.986 / 0.991) | 0.972 (0.992 / 0.981) |

Per-stroke IoU, mean over strokes of at least 100 px / pooled (`scripts/brush_learning_stroke_iou.py`,
`runs/brush_learning/six_axis/rl/stroke_iou/{eval,heldout_hanzi}/`; the fovea residual on the held-out hanzi from
`rl/heldout/st_dart.json`):

| Scheme | Hanzi | Other scripts | Invented | 64 held-out hanzi |
|---|---|---|---|---|
| A: the planner | 0.841 / 0.853 | 0.785 / 0.829 | 0.756 / 0.794 | 0.835 / 0.846 |
| B: agent rounds, round 3 | 0.898 / 0.909 | — | — | — |
| C: fovea residual | 0.890 / 0.897 | 0.814 / 0.860 | 0.787 / 0.823 | 0.876 / 0.887 |
| D, knots every 4 rows, 120 iterations, τ 0.05 | 0.945 / 0.948 | — | — | 0.939 / 0.944 |
| D: 240 iterations, τ 0.05 → 0.01 | 0.982 / 0.982 | 0.980 / 0.981 | 0.964 / 0.967 | 0.976 / 0.978 |

- D reaches about 0.98 per stroke on every set, held-out hanzi included; it is the student's rows optimised for each
  glyph at inference (206 s per glyph in a batch of 64), so its cost grows with the glyphs written, unlike C's.
- B is the highest of A–C on hanzi; it edits each evaluation glyph against its own target with the replay as the judge
  (three rounds, about 50 s of replays per round for the 12 plus the agent's reading), so it is a per-glyph optimum,
  not a method for an unseen glyph; it was run on hanzi only.
- The fovea residual trained on optimised rows adds 0.049 / 0.056 / 0.055 whole-glyph IoU over the planner on the
  evaluation sets and 0.045 / 0.077 / 0.067 on the held-out glyphs; the world-model residuals add at most 0.021.
- C applies to any glyph without seeing it in training: the per-step residual adds 0.021 / 0.017 / 0.010 IoU over the
  planner, mostly through recall (more of the target covered: 0.916 → 0.933 on hanzi, 0.874 → 0.897 on other scripts)
  at the cost of a little precision on hanzi; the velocity field adds 0.009 / 0.008 / 0.008. The field sees neither
  the ink nor the brush state; its correction is a function of the handle's place in the glyph and of the plan there.
- Orientation contributes little in every scheme: A's rules at most 0.001, B's twists and leans 0.002, C's at most
  0.005. The gains come from positions, depths and holds.
- Against the 3-axis variants on Ma Shan Zheng (section Earlier 3-axis variants): the 3-axis plan-residual policy gave
  0.872 against the 6-axis per-step residual's 0.881 (trained on Make Me a Hanzi, not on Ma Shan Zheng); the 3-axis
  per-glyph plan optimisation gave 0.921 against B's 0.924.

## Alignment

The privileged student reads the brush's bristle state and the paper's exact ink (section Sensed observation).
Alignment runs it unchanged on inputs rebuilt from what the workcell measures. Every route is measured against a world
brush that differs from the controller's model of it (`scripts/brush_alignment_eval.py`).

Rollout: `TwinRollout` (`twin_rollout.py`), two GPU steppers in lockstep per batch.
- The world writes the scored ink. It may differ from the nominal brush. When the paper top is higher than assumed,
  it presses deeper than commanded.
- The twin is the nominal brush (`configs/brush_dragged_lean.json`), driven by the commanded poses.
- Each step:
  - the observer runs at the twin's pose, which is the commanded pose;
  - the action moves the twin;
  - the world follows to the twin's pose plus the depth offset.
- With the world equal to the twin, the rollout equals `GpuPlanRollout.run` without noise on the same batch (largest
  IoU difference 0.0).

Mismatch (`brush_mismatch.py`):
- Brush: `BrushMismatch(scale, seed)` multiplies ten footprint parameters, each by 1 + scale · u with u uniform in
  [−1, 1], one draw per seed. The parameters are:
  - the width per depth;
  - the contact's lag;
  - the tip's reach;
  - the press growth and its release;
  - the leaned footprint's two gains.
- Paper height: the world presses `depth_mm` deeper than commanded.
- Camera mount: `mounted_geometry` moves the camera relative to the tip by a translation along a seeded direction and
  a rotation about a seeded axis. `GpuWristView(imaging=...)` forms the image with the moved camera and projects the
  cells with the calibrated one.

Inputs (`InputSource`, `input_source.py`):

| Method | Policy | Bristle state | Ink |
|---|---|---|---|
| Plan | none: the plan's rows, open loop | — | — |
| Scheme D | none: its rows, open loop, on its 64 held-out hanzi | — | — |
| Oracle | privileged | the world's | the world's, exact |
| Twin | privileged | the twin's | the twin's, exact |
| Sensed | sensed | force from the world's depth; depth and lean from the commanded pose | the camera model on the world's ink |
| Map | privileged | the world's | the camera map |
| Map, twin state | privileged | the twin's | the camera map |
| Fused | privileged | the twin's | the twin's ink corrected by the camera map |

Camera map (`CameraInkMap`, `camera_ink_map.py`): per brush, a 0 / 1 map on the canvas grid, blank at the start.
- Hover reading: before each pressed run of the plan, the camera reads every canvas cell from 120 mm above the run's
  first pressed row, the tool vertical. This is where the pipeline locates the paper before a segment.
- Step reading: at every step, the 48 mm square around the commanded handle, read at the commanded pose.
- Both readings go through `GpuWristView`, with the sensed student's noise (0.05 per image pixel) and the self mask.
- A valid reading, thresholded at 0.5, replaces the cell; elsewhere the cell keeps its value.
- On the arm, the map built from rendered images (`PaperInkMap`) agrees with this one at IoU 0.97–0.99
  (`docs/wrist_view.md` → Ink map).

Fused map (`FusedInkMap`, `fused_ink_map.py`):
- Before each step's readings, the cells the twin inked since the last step become ink.
- The readings then overwrite every cell the camera sees.
- So a cell holds the camera's latest reading when the camera has seen it since the twin last inked it, and the
  twin's ink otherwise.

Grid:
- Glyphs: the 192 held-out glyphs of `sensed/heldout_full.json`, 64 per source.
- Students: `sensed/full_privileged` and `sensed/full_sensed`.
- Scheme D's rows: `rl/stroke_opt/k2_anneal/heldout_hanzi/rows`.
- Brush mismatch: 5, 10 and 20 %, 4 draws each (seeds 1–4).
- Paper offsets: ±0.25 and ±0.5 mm.
- Camera mount: 0.5 mm with 0.25°, and 1 mm with 0.5°, 2 draws each.
- Combined: 10 % mismatch (draws 1–4), 0.1 mm deeper, mount 0.5 mm with 0.25°.
- Outputs: `runs/brush_learning/six_axis/alignment/full_*.json`.
- Cost: run on 2026-12-02 in three processes sharing the GPU, 870–2,710 s per condition.

Whole-glyph mean IoU in the tables below covers the 192 glyphs; scheme D covers its 64 hanzi. A mismatch level gives
the mean over its draws, with the lowest and highest draw in brackets.

Brush mismatch:

| Method | Nominal | 5 % | 10 % | 20 % |
|---|---|---|---|---|
| Plan | 0.8355 | 0.8295 [0.809, 0.850] | 0.8163 [0.774, 0.849] | 0.7848 [0.708, 0.833] |
| Scheme D (hanzi) | 0.9826 | 0.9593 [0.947, 0.975] | 0.9324 [0.910, 0.965] | 0.8793 [0.837, 0.941] |
| Oracle | 0.8956 | 0.8901 [0.879, 0.898] | 0.8781 [0.853, 0.892] | 0.8446 [0.787, 0.887] |
| Oracle (hanzi) | 0.9064 | 0.9013 [0.890, 0.911] | 0.8889 [0.865, 0.902] | 0.8550 [0.805, 0.890] |
| Twin | 0.8956 | 0.8885 [0.876, 0.896] | 0.8735 [0.845, 0.893] | 0.8342 [0.772, 0.887] |
| Sensed | 0.8839 | 0.8777 [0.863, 0.890] | 0.8641 [0.832, 0.882] | 0.8276 [0.762, 0.878] |
| Fused | 0.8955 | 0.8890 [0.877, 0.896] | 0.8751 [0.848, 0.892] | 0.8380 [0.778, 0.887] |

Paper offset (positive: the paper top higher than assumed, the world pressing deeper):

| Method | −0.5 mm | −0.25 mm | 0 | +0.25 mm | +0.5 mm |
|---|---|---|---|---|---|
| Plan | 0.7227 | 0.7932 | 0.8355 | 0.8496 | 0.8407 |
| Scheme D (hanzi) | 0.8435 | 0.9094 | 0.9826 | 0.9382 | 0.8970 |
| Oracle | 0.8956 | 0.8956 | 0.8956 | 0.8956 | 0.8956 |
| Twin | 0.7974 | 0.8636 | 0.8956 | 0.8898 | 0.8655 |
| Sensed | 0.7851 | 0.8473 | 0.8839 | 0.8864 | 0.8682 |
| Fused | 0.8045 | 0.8657 | 0.8955 | 0.8908 | 0.8681 |

Camera mount (the methods that read the camera):

| Method | Calibrated | 0.5 mm, 0.25° | 1 mm, 0.5° |
|---|---|---|---|
| Sensed | 0.8839 | 0.8820 | 0.8781 |
| Map | 0.8705 | 0.8641 | 0.8550 |
| Map, twin state | 0.8706 | 0.8640 | 0.8551 |
| Fused | 0.8955 | 0.8869 | 0.8784 |

Combined, against the 10 % mismatch alone (the same brush draws):

| Method | 10 % alone | Combined | Fused − twin per draw, combined |
|---|---|---|---|
| Plan | 0.8163 | 0.8257 | |
| Scheme D (hanzi) | 0.9324 | 0.9293 | |
| Oracle | 0.8781 | 0.8781 | |
| Twin | 0.8735 | 0.8774 | |
| Sensed | 0.8641 | 0.8685 | |
| Fused | 0.8751 | 0.8722 | −0.008, −0.007, +0.001, −0.007 |

- Without mismatch:
  - the twin's inputs are the oracle's (0.8956 for both), and the fused map writes 0.8955;
  - the camera map alone loses 0.025 (0.8705) and stays below the sensed student (0.8839), with the world's state or
    the twin's.
- Brush mismatch lowers every route, the oracle included.
  - At 5 / 10 / 20 % the oracle loses 0.006 / 0.018 / 0.051, and scheme D 0.023 / 0.050 / 0.103.
  - The twin's shortfall against the oracle is 0.002 / 0.005 / 0.010; the fused map recovers 0.0005 / 0.0016 /
    0.0038 of it.
  - Scheme D stays above the oracle on its hanzi in 11 of the 12 draws; the exception is draw 4 at 20 %, 0.854
    against 0.864.
- Paper offset:
  - The oracle writes as at offset 0 at every offset, means within 4e-5. Its state holds the world's depth. The plan
    base (`plan_base_action`) sets each step's depth change from that depth, so the oracle presses to the plan's
    depth whatever the paper height.
  - The twin and the fused map hold the commanded depth. At −0.5 mm the twin loses 0.098 and the fused map 0.091;
    at −0.25 mm the twin loses 0.032.
  - The sensed student's force reading carries the world's depth, but its depth entry is the commanded one; the two
    always agreed in training. At −0.5 mm it loses 0.099 (0.7851, below the twin).
  - A paper top lower than assumed costs more than a higher one. At +0.25 mm the plan, which under-inks, gains 0.014.
  - The calibration of `docs/brush_pipeline.md` → Paper height estimates the top within 0.06 mm by force, and by
    camera within 0.05 mm except at the −0.3 mm offset (0.19 mm). Both are below the grid's smallest offset.
- Camera mount:
  - The fused map loses 0.009 at 0.5 mm / 0.25° and 0.017 at 1 mm / 0.5°.
  - The sensed student loses 0.002 and 0.006; it was trained with the camera's noise.
  - In the combined condition, the fused map writes below the twin alone in three of the four draws (0.8722 against
    0.8774).
- Hover readings: 3,692 per method over the 192 glyphs, one per pressed run.

## Brush identification

The footprint factors of the world brush (`BrushMismatch`, section Alignment) are fitted from the ink of a
calibration pattern written before the characters (`scripts/brush_identify.py`; outputs
`runs/brush_learning/six_axis/identify/`).

Pattern (`CalibrationPattern.default()`, `calibration_pattern.py`): 19 strokes on the 100 mm canvas, 831 rows (41.6 s
at 20 Hz).
- Each stroke:
  - descends over 6 rows from 3 mm above the paper;
  - follows its path at its pressed depth;
  - lifts over 4 rows.
- Strokes:
  - the 8 lines of the height calibration's depth ladder (−0.5 to 3.0 mm, 26 mm at 1 mm per row);
  - 2 mm deep at 0.5 and at 2 mm per row;
  - 3 mm deep with 10 rows held before moving;
  - a flick rising over its last 8 rows;
  - a 90° corner and a 150° turn;
  - 5 lines with the handle leaned 15° towards ±x and ±y, and 25° towards +y.

Fit (`BrushIdentifier`, `brush_identifier.py`):
- Candidates: the pattern replayed in CPU `BrushStepper`s on 24 processes, 0.2 s per replay.
- Search: differential evolution (`scipy.optimize.differential_evolution`) on the ten log factors, each within ±30 %.
  The population is 80 members including the nominal brush; 60 generations make 4,880 replays.
- Loss: the cells where the candidate's reading and the observed one differ, over the observed inked cells.
- Observation, one of two:
  - exact: the world's pattern ink;
  - camera: `PatternCamera` (`pattern_camera.py`). Every stroke is read from an inspection pose: the tool vertical,
    its tip 10, 20 or 40 mm above the paper, its xy placed so the stroke's box (4 mm margin) lies entirely in view
    outside the self mask. Every stroke gets such a pose at 10 mm and is read whole. The reading goes through
    `GpuWristView`, with the sensed student's noise (0.05) for the world and none for the candidates,
    thresholded at 0.5.

Which factors matter: each factor alone at 0.8–1.2 (`matter.json`), the change of the held-out IoU of the plan's rows
(192 glyphs) and of scheme D's rows (64 hanzi), from 0.8355 and 0.9826:

| Factor | 0.8 | 0.9 | 1.1 | 1.2 |
|---|---|---|---|---|
| `k_width` | −0.149 / −0.168 | −0.070 / −0.082 | +0.015 / −0.068 | −0.007 / −0.140 |
| `lag_touch` | −0.000 / −0.033 | +0.001 / −0.016 | −0.002 / −0.018 | −0.007 / −0.038 |
| `k_lag` | +0.001 / −0.063 | +0.003 / −0.029 | −0.006 / −0.030 | −0.016 / −0.065 |
| `k_tip` | +0.006 / −0.012 | +0.003 / −0.007 | −0.004 / −0.012 | −0.009 / −0.029 |
| the other six | at most 0.001 / 0.003 | | | |

Identifiability: each factor alone at 1 ± 5 % (`identifiability.json`), the pattern pixels that change, of 16,130
inked:

| Factor | Pixels | Strokes that show it most |
|---|---|---|
| `k_width` | 901 | leaned lines |
| `lag_touch` | 369 | turns |
| `k_tip` | 300 | leaned lines |
| `k_lag` | 180 | turns, leaned lines |
| `press_ratio` | 144 | hold, shallow ladder line |
| `press_time` | 75 | hold, shallow ladder line |
| `lean_footprint.width_gain` | 67 | 25° lean |
| `lean_footprint.tip_gain` | 47 | 15° lean across |
| `k_release` | 9 | hold |
| `release_length` | 7 | hold |

The signed changes of three pairs are alike (cosine): `release_length` and `k_release` 0.88, `press_ratio` and
`press_time` −0.68, `lag_touch` and `k_lag` 0.66.

Fit on the alignment grid's draws (10 % and 20 %, seeds 1–4; `fit_exact.json`, `fit_camera.json`; 81 s per draw
exact, 127 s camera):

| | Exact | Camera |
|---|---|---|
| Largest error over the 8 draws: `k_width`, `lag_touch`, `k_lag`, `k_tip` | 0.7, 1.5, 1.8, 1.6 % | 0.4, 0.7, 0.5, 2.7 % |
| Largest error: `press_ratio`, `press_time` | 10.9, 20.4 % | 11.1, 26.1 % |
| Largest error: `release_length`, `k_release` | 26.9, 32.0 % | 20.7, 41.2 % |
| Largest error: the lean gains | 5.1, 5.9 % | 10.4, 3.9 % |
| Pattern loss, nominal → fitted | 0.028–0.240 → 0.0005–0.0012 | 0.028–0.244 → 0.0028–0.0039 |
| World ink against the twin's on the plan's rows (192 glyphs), nominal twin | 0.824–0.976 | same |
| The same, identified twin | 0.9937–0.9986 | 0.9953–0.9987 |
| Plan IoU written by the world, against the identified twin's prediction | within 0.005 | within 0.002 |

- The four factors that matter are the four the pattern determines.
- The factors it leaves loose change the glyphs by at most 0.003.

### The identified brush in use

The camera fit's factors as brush configs (`brush_identify.py configs`, `identify/identified_camera/<draw>.json`).

Twin (`brush_alignment_eval.py --twin-brush-dir`, `twin_identified.json`): the privileged student on the alignment
grid's 10 % and 20 % draws (192 held-out glyphs), the twin the nominal or the identified brush:

| Draw | Oracle | Twin, nominal | Twin, identified | Fused, nominal | Fused, identified |
|---|---|---|---|---|---|
| 10 % s1 | 0.8923 | 0.8925 | 0.8922 | 0.8921 | 0.8922 |
| 10 % s2 | 0.8765 | 0.8734 | 0.8762 | 0.8752 | 0.8761 |
| 10 % s3 | 0.8529 | 0.8447 | 0.8529 | 0.8482 | 0.8529 |
| 10 % s4 | 0.8907 | 0.8834 | 0.8909 | 0.8849 | 0.8909 |
| 20 % s1 | 0.8868 | 0.8871 | 0.8869 | 0.8868 | 0.8868 |
| 20 % s2 | 0.8444 | 0.8350 | 0.8446 | 0.8395 | 0.8445 |
| 20 % s3 | 0.7873 | 0.7717 | 0.7873 | 0.7784 | 0.7872 |
| 20 % s4 | 0.8599 | 0.8431 | 0.8597 | 0.8476 | 0.8597 |

- With the identified brush, twin and fused are within 0.0004 of the oracle; with the nominal brush, up to 0.017.
- The oracle itself stays below the nominal world's 0.8956: the student was trained on the nominal brush.

Scheme D on the identified brush (`d_small/`): 8 held-out hanzi (柝 龟 厶 涟 脊 孩 鸣 义), draws 10 % s3
and 20 % s3.
- Settings: `brush_learning_stroke_teachers.py --brush identified_camera/<draw>.json`, started from scheme D's
  nominal rows, 2 knot rows, 80 iterations, τ 0.02 → 0.01. Each draw's batch of 8 took about 2,800 s.
- Evaluation: the rows written by the world brush (`brush_alignment_eval.py --methods scheme_d`,
  `eval_identified_<draw>.json`). The sheet is `d_small/compare.png`.

| Rows | 10 % s3 | 20 % s3 |
|---|---|---|
| Scheme D's nominal rows, nominal world | 0.9838 | 0.9838 |
| Scheme D's nominal rows, world brush | 0.9073 | 0.8307 |
| Optimised on the identified brush, world brush | 0.9822 | 0.9701 |
| The same rows, the identified twin's IoU | 0.9825 | 0.9725 |

- On every glyph the optimised rows beat the nominal rows by at least 0.071 (10 %) and 0.129 (20 %).
- The twin's IoU differs from the world's by at most 0.005 on any glyph.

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

The fovea residual and scheme D (`runs/brush_learning/six_axis/rl/`: the training pool `pool_v1.npz`, the held-out
list `heldout/heldout_glyphs.json`, the teacher sets under `teachers/`, superseded runs under `archive/`):

```bash
S=runs/brush_learning/six_axis/rl
.venv/bin/python scripts/brush_learning_plan_scale.py --out $S/ei_s1_dart --pool $S/pool_v1.npz \
    --teacher $S/archive/scale_bc/teacher_rows $S/teachers/teacher_grad/rows $S/teachers/teacher_es_h/rows \
    $S/teachers/teacher_ei_merged $S/teachers/ei_r1_snap512 --exclude $S/heldout/heldout_glyphs.json \
    --init $S/archive/ei_s1/best_policy.pt --lr 1e-4 --iterations 10000 --collect-every 400 --collect-glyphs 256 \
    --eval-every 1000 --bptt-every 10 --bptt-windows 32 --bptt-weight 0.1 --buffer 400000 --teacher-noise 0.2
.venv/bin/python scripts/brush_learning_heldout_eval.py --out $S/heldout/st_dart.json --pool $S/pool_v1.npz \
    --teacher $S/archive/scale_bc/teacher_rows \
    --policy $S/ei_s1_dart/best_policy.pt $S/archive/st_dart/best_policy.pt --strokes
.venv/bin/python scripts/brush_learning_fovea_rows.py --policy $S/ei_s1_dart/best_policy.pt \
    --out $S/eval_rows/c2_dart/rows
D="--init-policy $S/ei_s1_dart/best_policy.pt --knot-rows 2 --iterations 240 --tau 0.05 --tau-final 0.01"
K=$S/stroke_opt/k2_anneal
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $K/eval_hanzi $D --glyph-batch 12 \
    --hanzi 中国人文字书法学写画山水
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $K/eval_other $D --glyph-batch 20 \
    --hanzi "" --other "ABRSag&3ΩЖあク" --pseudo 8
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $K/heldout_hanzi $D --glyph-batch 64 \
    --pool $S/pool_v1.npz --include $S/heldout/heldout_glyphs.json
mkdir -p $K/eval_rows && (cd $K/eval_rows && ln -s ../eval_hanzi/rows/*.npy ../eval_other/rows/*.npy .)
.venv/bin/python scripts/brush_learning_plan_scale.py --out $S/smooth/student_s1 --pool $S/pool_v1.npz \
    --teacher $S/archive/scale_bc/teacher_rows $S/teachers/teacher_grad/rows $S/teachers/teacher_es_h/rows \
    $S/teachers/teacher_ei_merged $S/teachers/ei_r1_snap512 --exclude $S/heldout/heldout_glyphs.json \
    --init $S/ei_s1_dart/best_policy.pt --lr 5e-5 --iterations 3000 --collect-every 400 --collect-glyphs 256 \
    --eval-every 500 --bptt-every 2 --bptt-windows 32 --bptt-weight 0.1 --buffer 400000 --teacher-noise 0.2 \
    --smooth-weight 1.0
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $S/smooth/poem_o05_i400 \
    --init-policy $S/ei_s1_dart/best_policy.pt --knot-rows 2 --iterations 400 --tau 0.05 --tau-final 0.01 \
    --glyph-batch 18 --hanzi 我床前明月光疑是地上霜举头望低思故乡 --smooth 0 0 0 0.05 0.05 0.05
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $S/smooth/poem_own_width \
    --init-policy $S/ei_s1_dart/best_policy.pt --knot-rows 2 --iterations 400 --tau 0.05 --tau-final 0.01 \
    --glyph-batch 18 --hanzi 我床前明月光疑是地上霜举头望低思故乡 --smooth 0 0 0 0.05 0.05 0.05 --targets own_width
.venv/bin/python scripts/brush_learning_stroke_teachers.py --out $S/smooth/poem_final \
    --init-policy $S/smooth/student_s1/best_policy.pt --knot-rows 2 --iterations 240 --tau 0.05 --tau-final 0.01 \
    --glyph-batch 18 --hanzi 我床前明月光疑是地上霜举头望低思故乡 --smooth 0.01 0.01 0.01 0.05 0.05 0.05
.venv/bin/python scripts/brush_learning_stroke_iou.py --out $S/stroke_iou/eval \
    --variant "ES:student=$S/eval_rows/c2_dart/rows" --variant "ES:k4=$S/stroke_opt/k4/eval_hanzi/rows" \
    --variant "ES:k2_anneal=$K/eval_rows"
H=$(python3 -c "import json; print(''.join(g.split(':')[1] for g in json.load(open('$S/heldout/heldout_glyphs.json'))
    ['glyphs'] if g.startswith('ma_shan_zheng')))")
.venv/bin/python scripts/brush_learning_stroke_iou.py --out $S/stroke_iou/heldout_hanzi --hanzi "$H" --other "" \
    --pseudo 0 --variant "ES:k4=$S/stroke_opt/k4/heldout_hanzi/rows" --variant "ES:k2_anneal=$K/heldout_hanzi/rows"
.venv/bin/python scripts/brush_learning_schemes.py --out $R/six_axis/schemes_stroke_opt --tile 160 \
    --program "B:r3=$A/{font}_{char}_r3.json" --policy C:step=$R/six_axis/policy/step/best_policy.pt \
    --rows C:fovea=$S/eval_rows/c2_dart/rows --rows D:stroke_opt=$K/eval_rows
```

The alignment grid (section Alignment; condition `NAME=scale,seed,depth_mm,mount_mm,mount_deg`):

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E=scripts/brush_alignment_eval.py
O=runs/brush_learning/six_axis/alignment
MAIN="plan scheme_d oracle twin sensed fused"
.venv/bin/python $E --out $O/full_nominal.json --condition nominal=0,0,0,0,0
.venv/bin/python $E --out $O/full_brush.json --methods $MAIN \
    $(for p in 05=0.05 10=0.1 20=0.2; do for s in 1 2 3 4; do echo --condition brush${p%%=*}_s$s=${p#*=},$s,0,0,0; done; done)
.venv/bin/python $E --out $O/full_combined.json --methods $MAIN \
    $(for s in 1 2 3 4; do echo --condition combined_s$s=0.1,$s,0.1,0.5,0.25; done)
.venv/bin/python $E --out $O/full_depth.json --methods $MAIN \
    $(for d in -0.5 -0.25 +0.25 +0.5; do echo --condition depth$d=0,0,$d,0,0; done)
.venv/bin/python $E --out $O/full_mount.json --methods sensed map map_twin fused \
    --condition mount0.5_s1=0,1,0,0.5,0.25 --condition mount0.5_s2=0,2,0,0.5,0.25 \
    --condition mount1_s1=0,1,0,1,0.5 --condition mount1_s2=0,2,0,1,0.5
```

Brush identification and its use (section Brush identification):

```bash
I=scripts/brush_identify.py
O=runs/brush_learning/six_axis/identify
S=runs/brush_learning/six_axis/rl
DRAWS=$(for p in 0.1 0.2; do for s in 1 2 3 4; do echo --draw $p,$s; done; done)
.venv/bin/python $I matter --out $O
.venv/bin/python $I pattern --out $O
.venv/bin/python $I fit --out $O --observe exact $DRAWS
.venv/bin/python $I fit --out $O --observe camera $DRAWS
.venv/bin/python $I configs --out $O/identified_camera --fit $O/fit_camera.json
.venv/bin/python scripts/brush_alignment_eval.py --out $O/twin_identified.json --methods twin fused \
    --twin-brush-dir $O/identified_camera \
    $(for p in 10=0.1 20=0.2; do for s in 1 2 3 4; do echo --condition brush${p%%=*}_s$s=${p#*=},$s,0,0,0; done; done)
for d in brush10_s3=0.1 brush20_s3=0.2; do n=${d%%=*}
  .venv/bin/python scripts/brush_learning_stroke_teachers.py --out $O/d_small/identified_$n \
      --brush $O/identified_camera/$n.json --pool $S/pool_v1.npz --include $O/d_small/glyphs.json \
      --init-rows $S/stroke_opt/k2_anneal/heldout_hanzi/rows --knot-rows 2 --iterations 80 --tau 0.02 \
      --tau-final 0.01 --glyph-batch 8
  .venv/bin/python scripts/brush_alignment_eval.py --out $O/d_small/eval_identified_$n.json \
      --glyphs $O/d_small/glyphs.json --methods scheme_d --rows-dir $O/d_small/identified_$n/rows \
      --condition $n=${d#*=},3,0,0,0
done
```

Scheme B's rounds: `runs/brush_learning/six_axis/agent/summary.md` (export, round scripts, recorded decisions).
