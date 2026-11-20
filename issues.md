# ISSUE-001

Status: resolved

Area: published data (`burger_repro`, Phase 2)

## Observation

`maniskill/single` actions are 7-D `[x, y, z, π, 0, 0, end]` with targets in the robot-base frame, not the 8-D
painter-absolute-target-v1 layout. The six terminal rows of each inspected episode are not drawing targets:

| Row | Action xyz | end |
|---|---|---|
| T−7 | lift target, z = 0.11 | 0 |
| T−6 | equal to `state[:3]`, the world-frame TCP position (x about 0.615 m below the drawing range) | 0 |
| T−5 … T−1 | (0, 0, 0.35) | 1 |

## Impact

Phase 2 as approved required A == 8 in `TargetSequenceFactory.from_published` and built
`configs/burger_region.json` and the Phase 7 source from `maniskill/single`. Neither works on this data. Phase 2 is
blocked until the revised plan is approved.

## Evidence

- `maniskill/single/manifest.json` at revision `98ca7f88225faa7048769664db160c7d8af672e6`: state 8 / action 7 for all
  132 categories, no wrist camera. The dataset card: the LIBERO collection has 8-D actions, the other five
  collections have 7-D actions.
- `maniskill/single/guitar` episodes 0 and 1, read by HTTP range from the shard; every member's SHA-256 matches the
  shard's `_archive_manifest.json`:

  | Episode | T | Hold row | Hold row xyz | End rows |
  |---|---|---|---|---|
  | 0 | 657 | 651 | (0.016, 0.036, 0.038) | 652–656 |
  | 1 | 865 | 859 | (−0.232, 0.097, 0.043) | 860–864 |

  On drawing rows, the median distance between `action[:3] − (0.615, 0, 0)` and the next state is 3.20 mm and
  1.64 mm.
- The 10 selected shards have the same LFS SHA-256 as at revision `29bca61e`, which BURGER
  `docs/PUBLISHED_DATASET_REVIEW.md` audited ("Confirmed historical ManiSkill hold-frame defect": one episode from
  every `single`, `in_out` and `left_right` task, 344 ManiSkill episodes with the defect).
- `painter-libero-single-v6/guitar` episode 0 (T = 1179): dims 3–6 constant at (π, 0, 0, 1), end on exactly the last
  5 rows.
- Raw evidence: `runs/phase2/blocker_evidence/` (selection with sizes and LFS SHA-256, action dumps, the scripts that
  produced them).

## Hypotheses

Every `maniskill/single` episode ends with the same six rows. The upstream audit covered one episode per task.

## Next Experiment

Over all episodes of the 10 downloaded shards: count episodes with the six-row pattern (row T−6 equal to
`state[:3]`, rows T−5 … T−1 equal to (0, 0, 0.35) with end = 1), count episodes without it, and record the hold
row's z.

## Resolution

The plan was revised (Phase 2 → `PublishedActionLayout`): `maniskill/single` episodes are read with the six
terminal rows removed after an exact pattern check, and the drawing region and the UR3 retargeting source come from
`painter-libero-single-v6`.

Measured over all 1,086 episodes of the 10 downloaded shards (`runs/phase2/maniskill_terminal.csv`):
- all 1,086 end with five rows (0, 0, 0.35, π, 0, 0, 1), the end flag on exactly those rows;
- in 933 episodes row T−6 equals `state[:3]` exactly; in the other 153 it differs by 0.83–1.19 µm (maximum over
  axes) and is otherwise the same world-frame hold row. The exact check rejects those 153 (butterfly 34, police_car
  24, horse 20, guitar 18, bicycle 16, elephant 13, alarm_clock 12, backpack 7, birthday_cake 6, train 3);
- hold-row z: accepted episodes 0.0295–0.0643 m (p50 0.0401, 16 below 0.035), rejected episodes 0.0195–0.6377 m
  (p50 0.2269, 3 below 0.035).

Published `maniskill/single` profiles therefore cover 933 episodes, 78–107 per category. The collection is used only
for the Phase 3 comparison.


# ISSUE-002

Status: resolved

Area: UR3 scene (`ur3_draw/scene`, Phases 4 and 6)

## Observation

The arm scene sags when the servos hold teleoperation home: after 1 s the maximum joint error is 3.92 mrad, the
pinch site moves 3.6 mm and the pen tip 4.1 mm.

## Impact

A pose-dependent static offset of a few millimetres in the pen-tip tracking, compared with an ink threshold of
15 mm × s and a dot radius of 4 mm × s.

## Evidence

- `runs/phase4/check_scene.json` → `hold`; `docs/ur3_scene.md`.
- The arm bodies have `gravcomp` 1 with actuator gravity compensation; the AG-105 bodies (about 1.3 kg) have none.
  This matches `ur3_cloth_sim`'s `ur3_cloth/workcell_spec.py`.
- `ur3_cloth_sim`'s `pick_place_sim/sim_scene.py` sets `gravcomp` 1 on every `left/` and `right/` body and notes
  that the joints sit about 4 mrad below their targets without it.

## Hypotheses

Gravity on the uncompensated gripper bodies causes the offset; with `gravcomp` 1 on them the hold error drops to the
servo's dynamic error.

## Next Experiment

Phase 6: hold at teleoperation home in the drawing scene (`gravcomp` 1 on every arm and gripper body) and measure the
joint error and pen-tip displacement after 1 s.

## Resolution

Gravity on the uncompensated gripper bodies caused the sag. The drawing scene (`SceneFactory.drawing_scene`) sets
`gravcomp` 1 on every `left/` and `right/` body, grippers included. Holding teleoperation home for 1 s through
`UR3DrawingEnv` (20 control steps with the home targets):

| Scene | Maximum joint error, left / right | Pen-tip displacement |
|---|---|---|
| Drawing scene | 7.7e−14 / 6.3e−14 rad | 2.6e−14 m |
| Arm scene (workcell values) | 3.916e−3 / 3.919e−3 rad | 4.058e−3 m |

While the 132 SVG samples are drawn, the left arm stays within 4.1e−13 rad of home. Evidence: `runs/phase6/hold.json`,
`docs/ur3_generator.md`.

# ISSUE-003

Status: resolved

Area: UR3 kinematics (`ur3_draw/kinematics/canvas_fit.py`, Phase 5)

## Observation

The reachability scan does not determine the pen yaw ψ. 17 of 24 yaws have identical ok sets; the other 7
(165°–225°) lose 1–14 cells to gripper contacts at painter x 0.03–0.08 m, y 0.45–0.47 m, far from the canvas.
Inside the fitted canvas box, margins differ across yaws only at IK-tolerance level (0.003°, 0.09 mm). The fit chose
ψ = 0 through a tie rule (tolerance 0.05 band units, then the smallest yaw index).

## Impact

ψ sets wrist_3 and therefore the orientation of the wrist camera and the gripper in every image, and how much of the
pen `cam_high` sees. A tie rule based on the yaw index makes that choice arbitrary.

## Evidence

- `runs/phase5/scan_reachability.json`, `docs/ur3_kinematics.md`.
- The pen axis is the wrist_3 axis: the pen tip is 3.0 µm from it, at 2.1e-6°.
- Visible pen area in `cam_high` at the canvas centre: 108–417 px over yaw, with a period of 180° and maxima at 120°
  and 300°; 111 px at ψ = 0.
- Before the tie rule existed, numerical noise selected 330°.

## Hypotheses

The yaw needs a criterion outside reachability. Candidates: the right hand's yaw at teleoperation home (90°), the
pen's visibility in `cam_high`, or the wrist-camera view.

## Next Experiment

`runs/phase5/exp/`: compare ψ = 0°, 90° and 120° at the fitted canvas. Measure margins, the wrist_3 range over the
1,242 sequences, the visible pen area, and the wrist-camera view.

## Resolution

ψ = 90°, the right hand's yaw at teleoperation home (pinch y along world +y), recorded in plan.md → Constraints.
The three-height scan (Phase 8) gives every yaw the same 2,182 ok points and a fit at s = 0.5, centre (0.295, 0.0) m,
with scores 3.3972–3.3994 band units (best 3.39937 at 30°); all 24 yaws are tied within 0.05, and ψ = 90° scores
3.39919. `CanvasFit.fit` takes the pen yaw and raises unless it is tied with the best fit.

| ψ | wrist_3 at the canvas centre | wrist_3 over the 1,242 sequences | Pen pixels in `cam_high` |
|---|---|---|---|
| 0° | 1.180 rad | 0.689 … 1.524 rad | 106 |
| 90° | −0.391 rad | −0.881 … −0.047 rad | 303 |
| 120° | −0.914 rad | −1.405 … −0.571 rad | 390 |

The wrist camera keeps the pen tip at (160.0, 128.3) px at every yaw. Evidence: `runs/phase5/exp/e2/`,
`runs/phase8/scan_reachability.json`, `docs/ur3_kinematics.md`.

# ISSUE-004

Status: resolved

Area: UR3 kinematics (`ur3_draw/kinematics/reachability.py`, Phases 5 and 7)

## Observation

The scan checks two heights, the paper top and paper top + 0.045 m (BURGER's lift height at s = 0.5). The end
ramp of `painter-libero-single-v6` episodes rises to BURGER z = 0.25 m, which maps to 0.115 m above the paper.
Near the far canvas edge the ramp leaves the rig boundary:
- 14 steps below the 15° elbow minimum (lowest 3.83°) in 10 episodes;
- 20 steps in the elbow band;
- 2 joint-speed violations (2.93 rad/s).

19 episodes are affected, 2 in `alarm_clock` and 17 in `train`. All of them end 0.424–0.433 m from the base axis.

## Impact

Phase 7 retargets `painter-libero-single-v6`. Episodes that end near the far edge would contain rig-boundary
violations. IK still converges on all 22,199 ramp steps.

## Evidence

`runs/phase5/trajectories.csv` and `docs/ur3_kinematics.md`: warm-started IK and `LimitMonitor` over the 1,242
sequences of `configs/burger_region.json`. The SVG sequences, which end at 0.045 m above the paper, violate no
limit (minimum elbow 52.3°, maximum joint speed 0.57 rad/s).

## Hypotheses

Requiring the ramp-top height in the scan's ok criterion moves or shrinks the fitted canvas, so that the ramp stays
within the boundary.

## Next Experiment

`runs/phase5/exp/`: scan with a third height of paper top + 0.115 m, refit, and repeat the IK and limit check over
the 1,242 sequences.

## Resolution

The scan's ok criterion includes the end-ramp top, paper top + 0.115 m = 0.23 s_max (Phase 8). The ok set shrinks
from 2,791 to 2,182 points per yaw. The canvas centre moves from (0.335, 0.0) to (0.295, 0.0) m in the painter frame;
s stays 0.5 and the paper stays A4.

Over the 1,242 sequences at ψ = 90°, no warm-started step fails, no target lies outside ok cells, and no step leaves
the rig boundary or the speed limits:

| Measure | Two-height fit | Three-height fit |
|---|---|---|
| Minimum elbow bend on the LIBERO end ramps | 3.83° | 41.2° |
| Steps in the elbow band | 20 | 0 |
| Maximum joint speed | 2.93 rad/s | 0.625 rad/s |
| Minimum wrist-axis distance | — | 0.130 m |

The minimum box margins drop to 17.6° (elbow) and 0.068 m (wrist axis), a score of 3.40 band units against 4.97. The
paper's near edge is 0.0315 m from the right mounting plate. Evidence: `runs/phase5/exp/e1/`, `runs/phase8/`,
`docs/ur3_kinematics.md`.

# ISSUE-005

Status: open

Area: BURGER ManiSkill backend (Phase 3)

## Observation

`burger generate --backend maniskill --parallel 8` on the 132 SVG samples stops after 109 episodes in BURGER's
collector check "Terminal hold action must use robot-base coordinates" (`burger/backends/maniskill/collector.py`,
`np.allclose(action, tcp - root, atol=1e-5)`), at svg_index 99 (`school_bus`, the longest SVG with 2,531 waypoints),
environment slot 7. With one environment the run completes.

## Impact

ManiSkill generation of the SVG samples runs with one GPU environment: 2,906 s for 150,428 rows, against about
370 steps/s with 8 environments when the GPU is otherwise idle.

## Evidence

- Two identical 8-environment runs (`runs/phase3/maniskill_attempt2_hold_check/`,
  `maniskill_attempt3_hold_check_rerun/`) stop at the same point with identical values: action (0.6472403, 0.1219870,
  0.0985687), tcp − root (0.6472294, 0.1219850, 0.0985671). The 109 completed episodes have identical row and ink
  counts in both runs.
- (action − (tcp − root)) / (tcp − root) = 1.68e−5, 1.70e−5, 1.64e−5 on x, y, z: a uniform scaling of the position.
- `school_bus` alone in one environment completes (`runs/phase3/maniskill_diag_school_bus/`).
- The collector's base check uses `np.isclose(|q_w|, 1, atol=1e-6)` with numpy's default rtol 1e-5, so a root
  quaternion with |q_w| up to about 1 + 1.1e−5 passes it. `DrawSVGParallelEnv._after_control_step` notes that
  re-applying fetched float32 root poses accumulates drift of the fixed base; a partial reset calls
  `scene._gpu_apply_all()` twice.

## Hypotheses

The root quaternion of a slot drifts from unit norm through the partial resets of the other slots during its
episode. `Pose.inv()` conjugates without normalising, so `root⁻¹ · tcp` scales the position by |q|². The longest
episode spans the most resets.

## Next Experiment

Outside BURGER, build `DrawSVGParallel-v1` with the same arguments and 8 environments, drive it with BURGER's
collector loop, and log every slot's root quaternion norm at every reset. Compare the pen-tip painter positions of
the 8-environment run with the 1-environment run for the same SVG.

## Resolution

# ISSUE-006

Status: open

Area: BURGER reproduction (Phase 3)

## Observation

Regenerated LIBERO episodes track the targets more tightly than the published `painter-libero-single-v6` episodes.
After-step tracking error per episode on the 10 categories:

| | Regenerated | Published (pooled p5 – p95) |
|---|---|---|
| Mean | 1.4–3.4 mm | 3.8–6.8 mm |
| p95 | 1.8–4.9 mm | 11.5–12.2 mm |

For the same SVG (episode 0) the means are 1.4–3.4 mm against 3.3–6.4 mm. The observed pen tips are 3.8–7.5 mm
apart on average, although the targets are equal in float32.

## Impact

The pinned BURGER defaults do not reproduce the published LIBERO observations. Targets and step counts are
reproduced.

## Evidence

- `runs/phase3/libero_episode0_comparison.csv`, `category_comparison.csv`, `published_measures.csv`.
- All 1,110 published LIBERO episodes start with the pen tip at z = 0.120 m and xy in [0.565, 0.665] × [−0.050,
  0.050] m. Regenerated episodes start at the rest pose (0.6150, 0.0000, 0.1172).
- BURGER `docs/PUBLISHED_DATASET_REVIEW.md`: the LIBERO reference run reproduces the published actions bit for bit,
  while "the observed state arrays differ on every row".

## Hypotheses

The published collection was generated with backend options other than the pinned defaults. Candidates are
`tcp_init_random`, whose default box is x 0.615 ± 0.05, y ± 0.05, z 0.12, or a different controller or gains.
Alternatively, it records the state at another time relative to the action.

## Next Experiment

Regenerate `<category>_001.svg` of the 10 categories with `tcp_init_random=1` and the published tail options
(`end_lift_steps=20`, `end_lift_height=0.25`, `end_lift_ramp=1`), then compare the tracking statistics and the
first-row pen tip with published episode 0. Then vary `arm_controller` and `gain_pos`.

## Resolution

# ISSUE-007

Status: open

Area: UR3 runtime (`scripts/generate_ur3.py`, Phase 6)

## Observation

Per-worker throughput of the episode loop falls as workers are added: about 187 steps/s per worker with 2 workers,
110–116 steps/s with 9. Each worker runs at 100 % of one core.

## Impact

The 9-worker run reaches about 950 steps/s instead of the roughly 1,700 steps/s that linear scaling from 2 workers
would give.

## Evidence

`runs/phase6/generate_summary.json` and `worker_*.json` (9 workers, GPU shared with the `ur3_cloth_sim` training at
100 % load). The 2-worker value comes from a 3-SVG smoke run whose summary was not kept in the repository.

## Hypotheses

EGL readback waits on a GPU that the training keeps at 100 % load; or CPU clock and memory bandwidth drop as more
cores are active.

## Next Experiment

Time physics, IK and rendering separately per step at 1, 3, 6 and 9 workers, with and without the training running.

## Resolution

# ISSUE-008

Status: open

Area: UR3 canonical output and LeRobot export (Phase 6)

## Observation

BURGER's LeRobot export, applied to UR3 canonical files:
- writes `robot_type` "panda", hard-coded in BURGER's writer;
- writes `observation.state` as the UR3 painter-frame pen tip plus (−0.615, 0, 0), which puts the canvas centre near
  x = −0.32 m instead of BURGER's about −0.10 m;
- writes `action` as the target in the UR3 painter frame;
- does not export the 14-D joint stream.

## Impact

A model trained on BURGER and UR3 LeRobot data together sees two coordinate ranges under one robot label. The UR3
joint stream is available only in the canonical files.

## Evidence

`data/generated/ur3/svg_samples/lerobot/svg_samples/meta/info.json` and `painter_export.json`;
`third_party/BURGER/burger/data/exporters/writers.py`.

## Hypotheses

This follows from BURGER's translation-only export contract (`painter-absolute-target-v1`).

## Next Experiment

Decide whether UR3 exports carry positions mapped back with `CanvasMap.to_burger`, or joint states and actions in a
UR3-specific export.

## Resolution

# ISSUE-009

Status: resolved

Area: brush footprint model (plan Phase 1)

## Observation

On a constant-depth circle with the tip-set brush, the measured stroke width at heading 135° is 11.40 mm. The
prediction of `swept_width` with the local bristle direction is 8.00 mm. At every other heading the error is −0.25 to
+0.05 mm.

## Impact

Depth planning that inverts `swept_width` (plan Phase 4) mispredicts width where the stroke heading is close to the
tip-set direction.

## Evidence

`runs/phase1_brush/` footprint tables (`scripts/check_brush.py footprint`), `docs/ur3_brush.md`.

## Hypotheses

The equilibrium bristle direction is normalize(0.5 · (−heading) + 0.5 · tip set). It is undefined when the heading
equals the tip-set direction (150°), so the bristles swing by about 170° over about 16 mm of arc. The swept width
then is not a function of the local direction.

## Next Experiment

Compare the measured width near 150° with a model that limits the bristle turn rate, or plan headings within a band
around the tip-set direction as transitions. Compare with the physical bristle benchmark of plan Phase 3.

## Resolution

The direction planner of plan Phase 4 (`ur3_draw/brush_planning/press_planner.py`) simulates the bristle swing with 8
sub-steps per sample and inverts `swept_width` per sample.

On a synthetic arc that crosses the tip-set direction, at a constant target width of 6 mm and with ideal tracking:

| Planner | Mean absolute width error | Within ±30° of the tip set | Maximum width |
|---|---|---|---|
| naive | 1.93 mm | — | 9.7 mm |
| direction | 0.20 mm | 0.19 mm | 6.4 mm |

The model's local-direction prediction error remains, and planning compensates for it. On real glyphs, the residual
width error inside a band of ±20° around the tip-set direction is tracked in ISSUE-021.


# ISSUE-010

Status: open

Area: brush ink stamping (plan Phase 1)

## Observation

Tip-set strokes are 0.02–0.13 mm narrower than `swept_width`, about the same at every depth for a given heading.

## Impact

A systematic width bias below half a raster pixel at 4 px/mm.

## Evidence

`runs/phase1_brush/` footprint tables at 20 px/mm.

## Hypotheses

A sawtooth at the bristle-tip apex between stamps 0.25 mm apart (8 ink sub-steps per control step).

## Next Experiment

Rerun the footprint tables with 16 and 32 sub-steps, and with the swept hull of consecutive footprints stamped per
sub-step.

## Resolution

# ISSUE-011

Status: open

Area: brush runtime performance (plan Phase 1)

## Observation

Brush render time per step ranged from 0.47 to 4.3 ms between runs. Pen render time was 0.71–1.31 ms. Brush
episodes ran at 175–481 steps/s against 491–712 for the pen.

## Impact

Batch throughput estimates for brush episodes (plan Phase 5) are uncertain by a factor of about 3.

## Evidence

`runs/phase1_brush/` episode timings: 6 alternating runs per tool, load average 11–12, GPU utilisation from other
users' jobs up to 100 %.

## Hypotheses

- A: contention for the GPU with other users' jobs.
- B: the texture upload and mipmap generation are deferred into the next render's pixel readback.

## Next Experiment

On an idle GPU, time steps with and without an upload, with the upload synchronised (`glFinish`) before the render.

## Resolution

# ISSUE-012

Status: open

Area: brush press-depth tracking (plan Phase 1)

## Observation

The press-depth error p95 is 2.2–2.9 mm on rows where the target depth changes by about 2 mm per step (plunge and
rise). On steady rows it is 0.41–0.59 mm.

## Impact

Stroke starts and ends, where the depth changes fastest, are the least accurate parts of a brush stroke.

## Evidence

`runs/phase1_brush/` synthetic line episodes: depth ramps 1→14 mm.

## Hypotheses

The position servo lags depth changes of 2 mm per 20 Hz step.

## Next Experiment

Plan Phase 4 measured the depth error against the planned depth rate:

| Planned depth rate (mm/step) | Depth error mean | Depth error p95 |
|---|---|---|
| below 0.1 | 0.14 mm | 0.54 mm |
| 0.1–0.5 | 0.52 mm | — |
| 0.5–1.0 | 0.82 mm | — |
| 1.0–1.5 | 1.15 mm | — |
| 1.5–2.5 | 1.35 mm | 2.16 mm |

Plunge and rise at 0.5 mm per step with a dwell of 2 rows are adopted: IoU 0.741 against 0.706 for a fast plunge
without dwell. A z lead of one row halves the depth error but lowers IoU by 0.005–0.031.

Depth changes inside a stroke of 1 mm per step or more still have a mean error of 0.9–1.3 mm. Next: limit the planned
depth rate, or smooth the width profile at stroke ends, and measure IoU and width error.

## Resolution

# ISSUE-013

Status: open

Area: glyph stroke registration (plan Phase 2)

## Observation

Registration fails on GB2312 level 1 (3,755 characters) for:

| Font | Failed characters | Share |
|---|---|---|
| Ma Shan Zheng | 8 | 0.2 % |
| LXGW WenKai | 7 | 0.2 % |
| Noto Serif SC | 31 | 0.8 % |
| Zhi Mang Xing | 100 | 2.7 % |

Of Noto's 31 failures, 14 have a dotted left component (讠, 礻, 衤) and 5 contain 心.

## Impact

Failed characters have no glyph in that font, and batch generation (plan Phase 5) skips them.

## Evidence

`runs/phase2_glyphs/gb2312_level1/flags_<font>.txt`, `reports_<font>.jsonl`, `overlays/<font>_flagged.png`.

## Hypotheses

A smooth whole-glyph deformation plus a per-stroke shift cannot move a whole component that sits differently in the
font.

## Next Experiment

Register components separately, with an affine fit per component from Make Me a Hanzi's decomposition data, and
compare the failure counts.

## Resolution

# ISSUE-014

Status: open

Area: glyph stroke registration (plan Phase 2)

## Observation

On the three non-cursive fonts:
- a template stroke can land between two font strokes and leave a real stroke unassigned. For Noto Serif SC 但 and
  担, the share of ink assigned is 0.882 and 0.894;
- 147–691 glyphs per font have a stroke whose share of ink, relative to its share in the template, lies outside
  [0.5, 2];
- for Noto Serif SC, the share of strokes with every median sample inside their own outline is 0.887. It is
  0.932–0.969 for the two Kai fonts.

## Impact

Wrong stroke widths or medians in the brush targets for those glyphs.

## Evidence

`runs/phase2_glyphs/gb2312_level1/summary.json` and the reports per font.

## Hypotheses

- The per-stroke snap minimises the distance from the median to ink only, so two template strokes can claim the same
  font stroke.
- On Noto's thin horizontals (2–4 px at 256 px/em), outline simplification and median trimming push median samples
  out of the outline.

## Next Experiment

- Make the snap cost reward ink not yet claimed by another stroke.
- Measure the medians-inside share against the partition resolution (256 and 512 px/em).

## Resolution

# ISSUE-015

Status: open

Area: glyph stroke registration (plan Phase 2)

## Observation

Zhi Mang Xing, a running-cursive font, is the least reliable of the four:
- 100 of 3,755 characters fail, and the deformation folds in 100 glyphs;
- only 0.827 of strokes have a share ratio within [0.5, 2];
- the overlap (IoU) between the mapped template and the font ink is 0.54, against 0.65–0.73 for the other fonts.

## Impact

Glyphs registered from cursive fonts do not reliably separate the font's joined strokes into the template's strokes.

## Evidence

`runs/phase2_glyphs/gb2312_level1/summary.json`, `overlays/zhi_mang_xing_*.png`.

## Hypotheses

Joined strokes in cursive writing have no stroke-level counterpart in the regular-script template.

## Next Experiment

Find a stroke-segmented cursive source, or limit registration to regular-script fonts.

## Resolution

# ISSUE-016

Status: open

Area: glyph data licences (plan Phase 2)

## Observation

It is not established whether stroke outlines registered from OFL fonts, or derived from Make Me a Hanzi's
APL-licensed data, count as modified versions of those works when generated datasets are distributed. LXGW
WenKai's OFL reserves font names.

The CASIA-OLHWDB download page did not respond from this host, so its access terms are unverified.

## Impact

Redistributing generated brush datasets may carry licence obligations.

## Evidence

`docs/glyph_sources.md` licence table, `data/glyph_sources/*/OFL.txt`, Make Me a Hanzi `COPYING`.

## Hypotheses

None recorded.

## Next Experiment

Check the OFL FAQ and the Arphic Public License text on derived data before any dataset is distributed.

## Resolution

# ISSUE-017

Status: open

Area: physical bristle-tuft models (plan Phase 3)

## Observation

None of the physical tufts is a reliable reference for brush footprints.

- Chain tufts (MuJoCo chains, wet chains, the cable plugin, PyBullet) are bistable after the vertical press. They
  either splay (width 22–37 mm, lead +7 to +19 mm) or fold back (lead −5 to −16 mm). Timestep, stiffness, friction
  or the engine switch between the states.
- The MuJoCo flex tuft (flex_qs) gives continuous strokes whose width grows with depth (1.4–5.8 mm for d = 2–14 mm),
  but it is not converged axially: 11 and 21 sections give lead −6.8 and +1.2 mm at d = 10 mm.
- Touchdown penetration reaches 0.8–7.2 mm in MuJoCo, the same on CPU and Warp.

## Impact

The footprint parameters fitted to flex_qs are an alternative to compare against, not a calibration.

## Evidence

`docs/engine_comparison.md`; `runs/phase3_engines/analysis/footprint_maps.png` and the sensitivity tables;
`runs/phase3_engines/footprint_fit.json`.

## Hypotheses

- Converging bristles without bristle–bristle contact buckle in an arbitrary direction at the vertical press.
- MuJoCo's contact stiffness scales with mass, while the bristles act as rigid struts along their length.

## Next Experiment

- Parallel, non-overlapping bristles with self-collision, or a press that starts while already moving.
- A flex tuft with 31 sections and a convergence check at every depth.
- A rod model with bend and twist stiffness: Newton's `add_rod` with `SolverVBD`, which is installed but was not
  run.

## Resolution

# ISSUE-018

Status: open

Area: alternative engines (plan Phase 3)

## Observation

- **Genesis:** ran 0.3–3.5 steps/s on the CPU and 0.2–0.9 on the GPU for the 1,083-DOF tuft, and completed no
  scenario case. One Genesis probe held 2,668 MiB of GPU memory for about 10 minutes, above Phase 3's 2.5 GB cap.
  The project total stayed below 4 GB and more than 12 GB of the device stayed free.
- **PyBullet:** `changeTexture` changes no rendered pixel. Reloading a texture creates a new one on every update.

## Impact

Neither engine can replace MuJoCo for the brush scene in its current form.

## Evidence

`docs/engine_comparison.md`, `runs/phase3_engines/genesis/`, `runs/phase3_engines/pybullet/`.

## Hypotheses

- Genesis solves one 1,083-DOF tree with dense algebra, and one entity per bristle overflows the 1,200-pair broad
  phase.
- PyBullet's texture memory grows with each reload.

## Next Experiment

- Genesis with non-overlapping bristles as separate entities, or the CG solver with many GPU environments, under
  the GPU cap.
- PyBullet memory against the number of texture reloads.

## Resolution

# ISSUE-019

Status: open

Area: brush writing on the arm (plan Phase 4)

## Observation

Glyph overlap (IoU) on the arm is lower than under ideal tracking of the same plans (default brush, direction
planner):

| Box | Ideal tracking | On the arm |
|---|---|---|
| 6 cm | 0.850 | 0.736 |
| 15 cm | 0.861 | 0.827 |

The tip error is 2.9 mm mean, and ink centres lie 0.74–1.02 mm from the planned samples.

## Impact

Small characters lose the most fidelity to tracking.

## Evidence

`runs/phase4_planning/robot/`, `docs/ur3_brush.md` → Brush planning.

## Hypotheses

The position servo lags and cuts corners at 4 cm/s.

## Next Experiment

At small boxes, compare 1 mm and 2 mm sample spacing and lower drawing speeds, and measure the corner cutting.

## Resolution

# ISSUE-020

Status: open

Area: brush planning (plan Phase 4)

## Observation

Under ideal tracking about 11 % of the glyph stays un-inked (recall 0.87 at 7 cm, default brush, direction planner).

| Box | Missed pixels within 8 mm of a median end | Missed pixels mid-stroke |
|---|---|---|
| 7 cm | 60–67 % | — |
| 15 cm | — | 64–74 % |

## Impact

Recall caps glyph overlap at about 0.85 even with perfect tracking.

## Evidence

`runs/phase4_planning/replay/`.

## Hypotheses

- The medians stop short of the outline ends.
- The half-width is the distance to the nearer outline edge, so it undercounts the width where the median is
  off-centre.

## Next Experiment

Extend the medians to the outline ends, and use the full cross-section width with the sample re-centred. Then measure
recall and the width error.

## Resolution

# ISSUE-021

Status: open

Area: brush planning (plan Phase 4)

## Observation

On real glyphs, the width error at samples whose heading is within 20° of the tip-set direction is:
- +0.24 to +0.66 mm under ideal tracking;
- +2.5 mm on the arm at 6 cm.

Elsewhere it is about −0.1 mm. A swing guard did not change it.

## Impact

Strokes that run along the tip-set direction come out too wide.

## Evidence

`runs/phase4_planning/robot/`, band rows in `docs/ur3_brush.md`.

## Hypotheses

Hooks, which are short, sharply curved flicks with fast width changes, dominate the band.

## Next Experiment

Break the band error down by stroke type.

## Resolution

