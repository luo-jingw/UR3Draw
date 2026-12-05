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

- Two identical 8-environment runs (`runs/burger/regenerated/maniskill_attempt2_hold_check/`,
  `maniskill_attempt3_hold_check_rerun/`) stop at the same point with identical values: action (0.6472403, 0.1219870,
  0.0985687), tcp − root (0.6472294, 0.1219850, 0.0985671). The 109 completed episodes have identical row and ink
  counts in both runs.
- (action − (tcp − root)) / (tcp − root) = 1.68e−5, 1.70e−5, 1.64e−5 on x, y, z: a uniform scaling of the position.
- `school_bus` alone in one environment completes (`runs/burger/regenerated/maniskill_diag_school_bus/`).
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

- `runs/burger/regenerated/libero_episode0_comparison.csv`, `category_comparison.csv`, `published_measures.csv`.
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

`runs/burger/generator/generate_summary.json` and `worker_*.json` (9 workers, GPU shared with the `ur3_cloth_sim` training at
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

# ISSUE-010

Status: open

Area: brush ink stamping (plan Phase 1)

## Observation

Tip-set strokes are 0.02–0.13 mm narrower than `swept_width`, about the same at every depth for a given heading.

## Impact

A systematic width bias below half a raster pixel at 4 px/mm.

## Evidence

`runs/brush/runtime/` footprint tables at 20 px/mm.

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

Phase 5 adds evidence that our own processes contend on the GPU, with no other user on it. On an otherwise idle
GPU:
- camera rendering takes 0.48 ms per step with 1 process and 2.62 ms with 8, while `mj_step` rises only from 0.37 to
  0.40 ms;
- per-worker throughput falls from 398 steps/s with 2 workers to 302 with 4 and 197 with 8;
- with 8 workers, rendering is 57–58 % of a step.

## Impact

Batch throughput estimates for brush episodes (plan Phase 5) are uncertain by a factor of about 3.

## Evidence

`runs/brush/runtime/` episode timings: 6 alternating runs per tool, load average 11–12, GPU utilisation from other
users' jobs up to 100 %.

## Hypotheses

- A: contention for the GPU with other users' jobs.
- B: the texture upload and mipmap generation are deferred into the next render's pixel readback.

## Next Experiment

Time rendering alone at 1, 2, 4 and 8 processes. Compare asynchronous (PBO) pixel readback, and one rendering
process that serves several physics workers.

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

`runs/brush/runtime/` synthetic line episodes: depth ramps 1→14 mm.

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

`runs/brush/glyphs/gb2312_level1/flags_<font>.txt`, `reports_<font>.jsonl`, `overlays/<font>_flagged.png`.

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

`runs/brush/glyphs/gb2312_level1/summary.json` and the reports per font.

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

`runs/brush/glyphs/gb2312_level1/summary.json`, `overlays/zhi_mang_xing_*.png`.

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
- The same two behaviours appear in Isaac Sim 6.2 and Newton 1.8:
  - Isaac PhysX chains and Newton Cosserat rods (`add_rod`, `SolverVBD`) splay like the MuJoCo dry chains (mean
    width within 1.5 mm at d ≥ 10 mm for Isaac and within 0.6 mm at d ≥ 4 mm for Newton) and stay bistable: in Isaac the mode switches with heading at d = 2–6 mm and 64 solver
    iterations switch splay to fold-back; in Newton the state changes with the timestep (d = 10 mm width 30.4–39.7 mm
    over Δt 0.25–2 ms).
  - The tetrahedral tuft (the same `flex_mesh`) buckles sideways at the vertical press in Isaac FEM and in Newton
    VBD, towards a direction fixed by the mesh (Isaac: −103° to −134° depending on the section count), then trails as
    a 1–3 mm strip; when the drag heading points at the buckled tip it is pushed ahead (lead up to +17 mm). Newton
    VBD converges in timestep and iterations; neither engine converges per case along the bristle axis at
    d ≥ 6 mm, although Newton's means from 21 to 31 sections agree within 1.3 mm.
  - At the end of the press, before the drag, the FEM contact centroid sits 7–13 mm off the axis at d = 10–14 mm, in
    a direction that changes by at most 8° with the heading but changes with the mesh and the engine (Isaac 21
    sections −134° to −135°, Isaac 31 sections at d = 14 mm +75° to +81°, Newton VBD −126° and −146°, Newton
    XPBD 0° to 41°); the MuJoCo flex_qs centroid stays 0.4–2.0 mm off the axis.

## Impact

The footprint parameters fitted to flex_qs are an alternative to compare against, not a calibration. No engine
measured so far gives a physical reference for the kinematic footprint.

## Evidence

`docs/engine_comparison.md`; `runs/engines/comparison/analysis/footprint_maps.png` and the sensitivity tables;
`runs/engines/comparison/footprint_fit.json`; `runs/engines/isaac/analysis/`, `runs/engines/newton/analysis/` and
`runs/engines/newton/grid_analysis/`; `runs/engines/isaac_newton/analysis/` (combined tables,
`press_direction.txt`, `resolution_diff.txt`).

## Hypotheses

- Converging bristles without bristle–bristle contact buckle in an arbitrary direction at the vertical press.
- MuJoCo's contact stiffness scales with mass, while the bristles act as rigid struts along their length.
- The FEM buckling direction comes from the asymmetric section triangulation and tetrahedron split of `flex_mesh`.

## Next Experiment

- A press that starts while already moving.
- Parallel, non-overlapping bristles with bristle–bristle contact: Newton supports rod–rod contact, but the
  converging tuft's tips overlap at rest and the contact pushes them apart before touchdown.
- A mirror-symmetric section mesh, and the mesh rotated with the heading, to test the buckling hypothesis.
- Newton VBD at 41 sections; rods at Δt ≤ 0.125 ms.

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

`docs/engine_comparison.md`, `runs/engines/comparison/genesis/`, `runs/engines/comparison/pybullet/`.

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

`runs/brush/planning/robot/`, `docs/ur3_brush.md` → Brush planning.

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

In the Phase 5 batch (15 cm), recall is 0.803–0.857 per source. Noto Serif SC has the lowest: recall 0.803 and
IoU 0.782.

Stroke-end metrics (disc of 0.04 em around the unextended median ends, main four sources, ideal tracking): tail-disc
recall 0.78 at 6 cm and 0.82 at 15 cm; ink is 0.47 mm (6 cm) and 0.99 mm (15 cm) narrower than the outline within
0.01 em of the tail end. Make Me a Hanzi medians stop 1.5 mm (p50) to 3.2 mm (p99) short of the outline at 15 cm;
registered fonts' medians stop up to 55 mm short (ISSUE-028).

With the medians extended to the outline (`--technique ends`, 50 characters × 4 sources, 15 cm, ideal tracking),
whole-glyph recall rises from 0.879 to 0.889. The missed band on one side of hooks and the one-sided Song serifs
(Noto 横 end triangles, the wedge at 永's 撇 head) stay un-inked under both techniques: the median does not pass
through them. Over 300 GB2312 characters × 4 sources (ideal tracking) recall rises from 0.867 to 0.882 at 7 cm and
from 0.879 to 0.890 at 15 cm (Noto Serif SC at 15 cm 0.843 → 0.864); the lower-left corner of 口 in Noto Serif SC
also stays un-inked.

## Impact

Recall caps glyph overlap at about 0.85 even with perfect tracking.

## Evidence

`runs/brush/planning/replay/`; `runs/brush/technique_metrics/`; `runs/brush/technique_ends/`;
`runs/brush/technique_eval/phase2/grid15/`, `images_15cm/`; `runs/brush/technique_eval/phase5/tables.md`, `sheets/`.

## Hypotheses

- The medians stop short of the outline ends.
- The half-width is the distance to the nearer outline edge, so it undercounts the width where the median is
  off-centre.

## Next Experiment

Use the full cross-section width with the sample re-centred, then measure recall and the width error.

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

`runs/brush/planning/robot/`, band rows in `docs/ur3_brush.md`.

## Hypotheses

Hooks, which are short, sharply curved flicks with fast width changes, dominate the band.

## Next Experiment

Break the band error down by stroke type.

## Resolution

# ISSUE-022

Status: open

Area: brush planning per glyph source (plan Phase 5)

## Observation

At a 15 cm box, 96.7 % of Ma Shan Zheng characters have clipped press depths:
- a mean of 7.5 % of samples are clipped per character, p95 21 %;
- its width error is 1.56 mm mean absolute, against 0.84–0.94 mm for the other main sources;
- Zhi Mang Xing clips in 81.6 % of characters.

## Impact

Clipped strokes come out narrower than the font.

## Evidence

`docs/glyph_batch.md` quality table; `runs/brush/batch/` job logs.

## Hypotheses

Ma Shan Zheng's strokes are wider than the swept width the brush reaches at `max_depth` (14 mm).

## Next Experiment

Measure IoU and clipping with a box size per source (for example 12 cm for Ma Shan Zheng) or a larger `max_depth`.

## Resolution

# ISSUE-023

Status: open

Area: brush writing quality per character (plan Phase 5)

## Observation

Some characters have low IoU in every source:
- 慈 is among the three lowest in all four main sources;
- 窃, 纺, 谤 and 咳 recur among the lowest;
- IoU falls with stroke count (Spearman −0.16 to −0.34 per source).

## Impact

The quality floor is set by characters with many short strokes.

## Evidence

`runs/brush/batch/contact_sheet.png`, `contact_sheet.json`, `docs/glyph_batch.md`.

## Hypotheses

In short dot strokes, the plunge and dwell rows dominate, together with the depth lag of ISSUE-012.

## Next Experiment

Plot IoU against each character's share of short strokes, and compare per-stroke motion settings for dots.

## Resolution


# ISSUE-024

Status: open

Area: GPU FEM bristle tufts (engine comparison)

## Observation

- Isaac Sim PhysX FEM: two runs of the same case first differ by about 1e-9 m at 50 ms, before any contact, and end
  0.5–14 mm apart in the maximum node difference (7 repeated pairs of turn d = 10 mm); 0 of 16 repeated cases are
  bitwise equal. PhysX enhanced determinism changes nothing. Footprint metrics of repeats differ by a median below
  0.06 mm and at most 2.6 mm.
- Newton VBD FEM: a one-world replay is bitwise equal, but identical worlds in one batch end 1.18 mm (64 worlds) and
  1.27 mm (256 worlds) apart. Newton rods and Isaac chains stay bitwise equal.

## Impact

FEM traces from these engines cannot be replayed exactly, so a batch of FEM brush episodes would not be reproducible.

## Evidence

`runs/engines/isaac/traces/`, `runs/engines/newton/batch/batch_vbd_fem.json`.

## Hypotheses

The GPU solvers accumulate per-vertex contributions in a non-deterministic order, and the buckling at the press
amplifies the round-off.

## Next Experiment

Newton batches with `SolverVBD(deterministic=...)` and the deterministic collision pipeline; Isaac FEM on the CPU
device, if PhysX supports deformables there.

## Resolution

# ISSUE-025

Status: open

Area: brush writing on the arm (stroke ends)

## Observation

On the arm, the current planner under-inks stroke tails. With a disc of 0.04 em around the unextended median ends
(main four sources): tail-disc recall 0.45 at 6 cm and 0.69 at 15 cm, against 0.71 / 0.83 at the heads, 0.78 / 0.82
at the tails under ideal tracking, and whole-glyph recall 0.77 / 0.83. Within 0.01 em of the tail end the ink is
1.57 mm (6 cm, 35 % of stations inked) and 2.21 mm (15 cm, 82 % inked) narrower than the outline.

Rows held at the tail before lifting recover most of it. With `--technique ends` at 6 cm (20 characters × 4
sources, extended end points, 0.5 mm contact), arm tail-disc recall is 0.453 / 0.622 / 0.705 / 0.733 for
0 / 2 / 4 / 6 held rows (0.382 for `none`), and a return move lowers it by 0.015–0.089. The default (4 rows, 1.0 mm
contact) gives 0.797 at the extended and 0.808 at the original end points (`none` 0.382 / 0.456); ideal tracking
at 15 cm gives 0.868 at the original end points. Over 60 GB2312 characters × 4 sources, arm tail-disc recall at the
original end points is 0.503 → 0.804 at 7 cm and 0.689 → 0.817 at 15 cm (`none` → `ends`), against 0.872 / 0.862
for `ends` under ideal tracking.

## Impact

The tips that 出锋 and 回锋 shape are the least faithful part of a brush stroke on the arm.

## Evidence

`runs/brush/technique_metrics/phase4_robot.log`, `phase5_batch.log`, `phase4_robot_r02.log`, `phase4_robot_r08.log`;
`runs/brush/technique_eval/phase2/arm6/arm_main_four.md`; `runs/brush/technique_eval/phase5/tables.md`.

## Hypotheses

The arm's xy lag (tip error 2.8–3.0 mm mean, ISSUE-012, ISSUE-019) lets the vertical rise at the last sample start
before the tip reaches the median end.

## Next Experiment

Per stroke, the arm tip's distance to the last sample at the row where the press depth drops below 0.5 mm, with
`--technique ends`, to explain the remaining 0.05–0.07 gap to ideal tracking (needs new arm runs; the Phase 5 arm
files were deleted).

## Resolution

# ISSUE-026

Status: open

Area: brush planning (stroke heads)

## Observation

Head ink spills beyond the outline. Under ideal tracking, head-disc precision is 0.888–0.909 against whole-glyph
precision 0.964–0.970 (main four sources), and the ink is 0.09–0.34 mm wider than the outline within 0.01 em of the
head. Ma Shan Zheng is worst: head precision 0.838–0.855, 0.80–1.16 mm wider.

Starting at the extended head (`--technique ends`) leaves the up-left wedge unchanged: 15 cm head-disc precision
0.872 against 0.873 for `none`; it is larger at some Ma Shan Zheng heads (中). Over 300 characters (ideal tracking,
original end points) head-disc precision is 0.909 → 0.904 at 15 cm and 0.898 → 0.867 at 7 cm; Ma Shan Zheng stays
lowest (0.851–0.855).

## Impact

Stroke heads come out blotted, most in the broadest font.

## Evidence

`runs/brush/technique_metrics/phase4_replay_w0.log`, `phase5_batch.log`;
`runs/brush/technique_eval/phase2/images_15cm/zoom/中_15cm_0_head_0.09.png`.

## Hypotheses

The plunge stamps the full footprint with the bristles at the tip-set direction at the first median sample, which
in wide or rounded heads reaches past the outline.

## Next Experiment

Overlays of head discs; the 藏锋 entry and the motion over the extended median (plan Phase 5).

## Resolution

# ISSUE-027

Status: open

Area: stroke-end classification (`ur3_draw/brush_planning/stroke_ends.py`)

## Observation

- The head rule uses the centred outline distance, so one-sided pressed heads (Song 竖 serifs, Kai slanted 横 cuts)
  are not seen: 竖 heads are HIDDEN in 0.91 of Make Me a Hanzi strokes but 0.05–0.27 in the fonts. Only Make Me a
  Hanzi and Noto Serif SC show a second (pressed) mode in the head-width ratio.
- Multi-limb strokes (横折 types) get a body width dominated by the thicker limb, so their heads look narrow.
- Exit kinds follow the font's geometry: 捺 is TAPERED in 1.00 / 0.28 / 0.00 / 0.66 of strokes (Make Me a Hanzi /
  Ma Shan Zheng / LXGW WenKai / Noto Serif SC); gradual 悬针 tapers sit near the 0.70 threshold (平 in Make Me a
  Hanzi is RETURNING); Song 横 end triangles can be TAPERED; a median ending outside the outline is measured from
  outside (Noto 患).

## Impact

Entry techniques chosen from geometry are reliable only for Make Me a Hanzi and Noto Serif SC; some exits differ
from the calligraphic convention for the stroke type.

## Evidence

`runs/brush/technique_ends/report.txt`, `overlays/`; the scratch per-type check with cnchar.

## Hypotheses

The nearer-edge distance cannot see asymmetric heads; the body width is not local to the end.

## Next Experiment

The re-centred full cross-section width for the head measure and a local body width near each end; compare the
geometric kinds with cnchar stroke types per source.

## Resolution

# ISSUE-028

Status: open

Area: glyph stroke registration (median ends)

## Observation

Registered medians end badly in three ways: they stop far short of thin Song ends (extension p99 16.6–25.6 mm,
maximum 55 mm, at 15 cm for Noto Serif SC; Noto 二's first 横 median spans x 0.43–0.83 em of a 0.15–0.85 em
stroke), they curl back at the end (0.2–0.46 % of ends; at 15 cm over 300 characters the stroke-shape metric trims a folded
end in 79 Ma Shan Zheng, 45 LXGW WenKai, 75 Noto Serif SC and 5 Make Me a Hanzi ends of about 5,000 each), and they end just outside the outline (1.3–4.4 % of ends,
92–97 % of them within 0.3 mm).

## Impact

Extension to the outline repairs the first case; curled and outside ends stay unextended.

## Evidence

`runs/brush/technique_ends/overlays/<font>_{longest,folds_back,outside}.png`, `report.txt`.

## Hypotheses

The template median is shorter than Song strokes; median refinement or simplification curls the ends.

## Next Experiment

Median length against outline length per source; trim retracing end samples in registration.

## Resolution

# ISSUE-029

Status: open

Area: stroke types and limb segmentation (`glyph_sources/stroke_types.py`, `limb_segmentation.py`)

## Observation

- 辶 (横折折撇, 137 strokes): no stroke has its third limb in range; the Make Me a Hanzi median runs 横 then down
  without the zigzag.
- Make Me a Hanzi medians that run backwards: a 横 right to left in 邶, 雌, 鲺, 麒, 麟.
- 47 typed characters order strokes differently from cnchar: 24 adjacent swaps, 7 reversed medians, 16 longer
  reorderings.
- Merged cnchar codes not separable by direction: v chose 横折折 for 20 / 20 known 横折弯 strokes; e chose 横撇 for
  4 / 17 known 横钩 strokes (the second-limb length share separates them: 17–25 % against 53–81 %).
- 点2 has two direction modes (宀/冖 left dot about 100°, 火's first dot 30–70°).
- Corners are median points; where the median cuts a corner diagonally, the corner sits mid-diagonal.

## Impact

Corner and hook techniques built on the segmentation would misplace 辶, write five 横 backwards and mis-type
flagged characters.

## Evidence

`runs/brush/stroke_types/tables.txt`, `order_flags.txt`, `overlays/`; `docs/glyph_sources.md`.

## Hypotheses

Make Me a Hanzi's skeleton cuts the 辶 zigzag; the reversed medians are data errors.

## Next Experiment

Render 辶 outlines large and re-derive that median; scan all typed strokes for first limbs about 180° off; separate
e by the second-limb length share and v by how far the turn spreads along the arc.

## Resolution

# ISSUE-030

Status: open

Area: brush writing on the arm (stroke-end technique contact depth)

## Observation

On the arm at 6 cm (20 characters × 4 sources, extended end points), the touch-down depth of `--technique ends`
trades head ink against tapered tips. EXPOSED-head recall is 0.49–0.51 at a 0.5 mm contact depth against 0.655 for
`none`; 1.0 mm brings it to 0.643. TAPERED-tail precision is 0.900 / 0.762 / 0.624 at 0.5 / 1.0 / 1.5 mm.

The blunting is not only arm lag. Over 300 characters × 4 sources at 7 cm under ideal tracking (original end
points), TAPERED-tail precision falls from 0.967 to 0.840 with `ends` (Make Me a Hanzi 0.967 → 0.794), and Make Me a
Hanzi's whole-glyph IoU falls from 0.854 to 0.851, the only cell where it falls. On the arm at 7 cm EXPOSED-head
recall falls from 0.723 to 0.693 and the depth error p95 rises from 1.36 to 1.68 mm (15 cm: 1.85 to 2.48 mm).

## Impact

No single contact depth gives both full heads and sharp 出锋 tips on the arm; the default of 1.0 mm blunts tapered
tips.

## Evidence

`runs/brush/technique_eval/phase2/arm6/arm_main_four.md`, `arm6/end_metrics.json`; `runs/brush/technique_eval/phase5/tables.md`.

## Hypotheses

- The arm's z lags and runs shallow (ISSUE-012), and at 6 cm the planned depth climbs 1.5–3 mm per row just after
  touch-down.
- The 1.0 mm depth floor gives a footprint radius of 0.5 mm and a swept width of about 1.0–1.6 mm, wider than
  tapered tips at 7 cm.

## Next Experiment

Rate-limit the depth ramp after touch-down, or give z a lead only at entries; measure EXPOSED-head and TAPERED-tail
precision and recall on the arm.

## Resolution

# ISSUE-031

Status: open

Area: brush footprint model (藏锋 and 回锋 moves)

## Observation

In the kinematic footprint model the reverse and return moves of `--technique ends` do not add ink. Under ideal
tracking at 15 cm (50 characters × 4 sources), HIDDEN-head recall is 0.925 / 0.914 / 0.900 for a reverse length of
0 / 0.5 / 1 body half-widths; held and return rows leave ideal-tracking ink unchanged; on the arm a return move
lowers tail-disc recall by 0.015–0.089. The defaults therefore reduce 藏锋 to a press with a 2-row dwell and 回锋 to
a 4-row hold.

## Impact

The simulator cannot show what 逆锋起笔 and 回锋收笔 contribute to a stroke's shape; techniques that depend on how the
bristles fold under reversal are out of reach of the current model.

## Evidence

`runs/brush/technique_eval/phase2/grid15/grid_main_four.md`, `arm6/arm_main_four.md`.

## Hypotheses

The result is a property of the footprint model, not of the techniques (ISSUE-032). Under a reversal the model
keeps the bristle reach and swings the tip across the stroke round the handle (after a 1 / 2 / 4 mm reverse at
d = 8 mm the bristles point 136 / 124 / 105°), so the press is inverted shallower and the head gains a sideways
knob; a back-move while lifting leaves the tail unchanged. Real bristles compress under a reversal and the contact
holds (KAR24), and human writers press in place at entries and move back at 横 ends
(`docs/brush_reference_evidence.md`).

## Next Experiment

Repeat the reverse, dwell and return grid with a footprint model that holds the contact under compression
(ISSUE-032).

## Resolution

# ISSUE-032

Status: open

Area: brush footprint model (`ur3_draw/brush/footprint_model.py`)

## Observation

Set against published real-brush measurements, human writing videos and brush-written stroke shapes
(`docs/brush_reference_evidence.md`), the kinematic footprint matches the scale of the stroke width and the static
teardrop (length / width 1.6 against 1.56 for real pressed footprints) but departs from the evidence in five ways:
- the belly is centred on the handle axis with the ink front 0.5 d ahead, while real contact trails the handle by
  an amount growing with depth (tip to force centre 0.52 z, KAR24);
- bristle re-alignment takes a fixed 4 mm at every depth and is pulled toward a fixed world tip-set direction
  (up to 83° off trailing in steady drag), while real re-alignment grows with depth and ends trailing;
- under a reversal the tip keeps its reach and swings across the stroke, while real bristles compress and the
  contact holds;
- a press held in place leaves exactly the moving footprint, while real pressed footprints are wider and a held
  press grows the end blob to 1.3–1.95 W;
- the bristle direction resets to the tip-set direction on any lift and is fully kept at any depth above 0, while
  real deflection persists after lifting.

The parameters (`k_radius` 0.5, `k_tail` 0.6, `turn_length` 4 mm, `tip_set_bias` 0.5, `tip_set_angle_deg` 150°) were
set by hand; earlier validation compared the implementation with its own analytic swept width only.

## Impact

Techniques that rely on pressing in place, reversing or the trailing contact (逆锋, 藏锋, 顿, 回锋, 折, 钩 蓄势) cannot
show their effect in simulation, and planning tuned on this model (ISSUE-030, ISSUE-031) inherits its errors.

## Evidence

`docs/brush_reference_evidence.md` (sources, real-brush measurements, human-writing observations, stroke-shape
statistics and the model's behaviour under the same motions).

## Hypotheses

A footprint whose contact is dragged behind the handle with a depth-dependent lag (a pursuit curve), that holds the
contact and widens toward the pressed footprint when the handle moves into the bristles, grows while pressed in
place, and keeps its deflection across lifts, reproduces the entry, corner and exit behaviour.

## Next Experiment

Implement such a footprint beside the current one and drive both through the canonical motions; compare against
the literature behaviours and the stroke-shape statistics.

## Resolution

# ISSUE-033

Status: open

Area: dragged footprint model (`ur3_draw/brush/dragged_footprint.py`)

## Observation

Canonical-motion probe of the calibrated `configs/brush_dragged.json` (`scripts/probe_footprint.py`):
- At d = 2 mm the static ink stays 1.04 mm behind the handle axis after 0.6 s (1.71 mm at touch-down), where LIN20
  shows the front 0.3–2.0 mm ahead right after pressing.
- After a back-move longer than the lag, returning beside the held contact paints one-sided ink: 0.95 / 1.90 /
  3.75 mm for returns 0.5 / 1 / 2 mm to the side at d = 8 mm, 0.90 / 1.45 / 2.95 mm at d = 2 mm; a collinear return
  paints none.
- The pressed footprint stays a teardrop (static length / width 1.40 after any hold, CCD-BSM 1.4–1.7) and the width
  settles after 3.0 / 4.5 / 6.0 mm at z = 1 / 2 / 3 mm (LIN20 3 / 5 / 6 mm).

## Impact

Entry ink starts behind the handle; 藏锋 entries and hook back-moves (OPT-020) paint a sideways sliver
when they return beside the contact.

## Evidence

`runs/brush/model_eval/phase5/probe/` (`measurements.csv`, `summary.md`); `docs/ur3_brush.md` → Footprint model and
→ Measurements → Revised and calibrated dragged model.

## Hypotheses

- Touch-down places the contact at the full dragged lag, while a freshly pressed contact sits closer to the axis.
- The sliver is the towed contact following a handle displaced sideways; back-moves that return along their own
  line avoid it.

## Next Experiment

A touch-down lag below `lag_touch + k_lag d` that grows to it over the first millimetres of travel: static front
position and entry head shapes. The one-sided part of each OPT-020 back-move template on the probe.

## Resolution

# ISSUE-034

Status: open

Area: stroke-shape metrics (`draw_metrics/stroke_shape.py`)

## Observation

- Ma Shan Zheng strokes are short relative to their width: 317 ends (244 of them 点) and 71 corners of 300 characters
  at 15 cm are skipped, against at most 11 ends and 5 corners in the other sources.
- The 折 mitre inset mixes the slant of the limb edges with corner rounding: Make Me a Hanzi's inward-leaning 竖(折)
  reads 0.8–1.7 W at rounded corners.
- The hook angle comes from the median only, so it is the same for a target and its ink.
- 18 BCSS 横折 corners are measured against 25 in the reference statistics (small counters are skipped).

## Impact

Raw corner and hook values do not compare across sources or with the brush-written statistics directly; Ma Shan Zheng
dots are not represented.

## Evidence

`runs/brush/model_eval/phase2/` (`records.csv.gz`, `glyphs.json`, `overlays/`); `docs/stroke_shapes.md`.

## Hypotheses

Search windows fixed in body widths do not fit short strokes; the inset needs the limb edge directions of the target.

## Next Experiment

Windows scaled to the limb length; compare each stroke's ink with its own target (difference per stroke) rather than
raw values; measure the hook direction on the ink.

## Resolution

# ISSUE-035

Status: open

Area: press planning with the dragged footprint (`ur3_draw/brush_planning/press_planner.py`)

## Observation

The direction planner simulates the bristle direction at `max_depth`, where the dragged lag is 9.9 mm, while the
written depths give 3–6 mm. Planned and replayed deflection differ by 9.4–9.7° on average (p95 34–35°, up to 180°);
the replayed swept width per depth is 0.99 of the planned value on average and 0.84–0.85 at p5. For the kinematic
model the difference is 0.00°. The direction planner gains 0.009–0.011 IoU over the naive one with the dragged model.

## Impact

Depths inverted with the dragged model's deflection are off where the deflection is still turning. With the contact
path (`--contact-path`) the deflection along the path is minus the heading, so the naive inversion is exact (planned
and replayed deflection 1.2–1.3° apart on average, width per depth ratio 1.000), while the direction planner's
simulated deflection is 15–16° off (p95 52–55°); the issue remains for the dragged model without the contact path.

## Evidence

`runs/brush/model_eval/phase3/bristle_check.txt`, `tables.md`.

## Hypotheses

The deflection depends on the depth through the lag; a fixed probe depth cannot match it.

## Next Experiment

Simulate the deflection at the inverted depths (fixed-point iteration), or along the contact path (plan Phase 4);
compare width error and IoU.

## Resolution

# ISSUE-036

Status: open

Area: existing planner with the dragged footprint

## Observation

With `configs/brush_dragged.json` and the existing planner (50 characters × 4 sources at 15 cm, ideal tracking,
direction planner), whole-glyph IoU falls from 0.854 to 0.675 (`none`) and from 0.862 to 0.718 (`ends`); on the arm at
7 cm from 0.721 to 0.579 and from 0.748 to 0.612. Head-disc precision falls from about 0.90 to 0.60–0.66: the plunge
and the 2 dwell rows hold the handle, so the press level reaches 0.76–0.93 and a disc spills up-left of each head.
Tails stop one lag short (tail-disc recall 0.83 → 0.43, original end points); the contact cuts corners by 1.45–1.53 mm
on average 10 mm after a corner; `ends` tail holds grow round blobs on TAPERED tails.

## Impact

The dragged model is not usable with the handle-path planner. With the contact path (35° arcs, naive inversion) the
low IoU, short tails and cut corners are resolved; with the calibrated model, whole-glyph IoU (`none` / `ends`) is
0.865 / 0.899 at 15 cm ideal (kinematic 0.863 / 0.870), 0.877 / 0.889 at 7 cm ideal (0.847 / 0.851) and 0.762 / 0.794
on the arm at 7 cm (0.735 / 0.758). Plain-entry heads remain: with `none`, the plunge and dwell rows grow pointed
teardrops (the tip grows with the press), head-disc IoU 0.809 and precision 0.849 at 15 cm against 0.821 / 0.891
kinematic; with `ends` the head disc is 0.857 against 0.830.

## Evidence

`runs/brush/model_eval/phase3/tables.md`, `images/`, `contact/`; `runs/brush/model_eval/phase5/tables_compare_15.md`,
`tables_compare_7.md`, `tables_arm.md`, `images/`; `docs/ur3_brush.md` → Measurements.

## Hypotheses

The planner holds the handle at touch-down; the dragged contact grows while held, and its tip grows with it.

## Next Experiment

Entry and exit templates for the dragged model (OPT-020): head-disc precision and recall per entry kind.

## Resolution

# ISSUE-037

Status: open

Area: contact path with the dragged footprint (`ur3_draw/brush_planning/contact_path.py`)

## Observation

With the contact path and the calibrated model (50 characters × 4 sources, ideal tracking, 35° arcs):
- a shoulder bump remains before 折 corners: ink minus target +0.05 / +0.04 W at 15 cm (`none` / `ends`; kinematic
  −0.03), raw 横折 shoulder 0.25 / 0.23 W against 0.08 W for the targets and 0.06 W for brush-written samples; on the
  probe's 90° arc at d = 8 mm the shoulder is 0.41 W and the outer side carries 16.5 mm² outside the round
  constant-width corner. The arc belly no longer grows (1.02 of steady) and hook bends match their targets (1.32
  against 1.33); the bump comes from the tip, whose reach points along u and sweeps round the planted contact;
- a rise-turn-press corner (提-转-按 on the probe, 90°, d = 8 mm) has a shoulder of 1.06 W: the press back to depth
  at the corner grows the tip;
- where the median direction wiggles, the handle zigzags sideways by about the lag times the turn while the contact
  stays smooth (Noto Serif SC 口).

## Impact

折 corners carry a bump the targets and real strokes do not have; the handle zigzag adds arm motion.

## Evidence

`runs/brush/model_eval/phase4/` (`tables_15.md`, `shapes/diff_*.md`, `overlays/ends_15/`);
`runs/brush/model_eval/phase5/` (`tables_compare_15.md`, `probe/summary.md`, `probe/arc_compare.png`,
`tiphold_probe.txt`);
`docs/ur3_brush.md` → Measurements.

## Hypotheses

- A tip held on the paper and towed by the contact (a second pursuit stage), instead of pointing along u from the
  contact, does not sweep round a planted contact. A scratch subclass
  (`runs/brush/model_eval/phase5/scripts/tiphold_probe.py`) cuts the probe's 90° arc shoulder from 0.59 to 0.01 W,
  the outer-side ink from 30.5 to 3.3 mm² and the bend disc from 1.39 to 1.28 W (Phase 5 candidate settings).
- The tangent follows median noise.

## Next Experiment

The towed tip in the dragged model (OPT-015): probe rows, then 折 shoulders and whole-glyph IoU with the contact
path; a smoothed tangent for the handle.

## Resolution

# ISSUE-038

Status: open

Area: handle twist in the dragged footprint (`DraggedFootprintModel.set_yaw`)

## Observation

The twist rule rotates a pressed contact and its deflection about the handle by twist_gain × the yaw change
(LO06 g ≈ 1). On the probe (d = 8 mm):
- twisting the handle by the turn at a standing 90° corner (GUO25 折笔) paints an outer lobe: shoulder 1.38 W, outer
  cut −0.63 W;
- adding a twist by the turn to the contact-path orbit moves the planted contact about one lag (6 mm) off the path;
- during straight travel a 45° yaw step relaxes back to trailing along the tractrix (7.7° left after 4 mm at
  d = 2 mm, 21.0° at d = 8 mm) and paints up to 9 mm of ink sideways for a 90° step.

Synthetic twists in written glyphs (永口心我 × 2 sources, contact path, no technique; glyph IoU ideal / arm):
- zero 0.906 / 0.802 at 7 cm, 0.901 / 0.872 at 15 cm;
- steps of 30 / 90° on the middle third of each stroke: 0.777 / 0.737 and 0.547 / 0.554 at 7 cm. Under ideal
  tracking the whole step rotates the planted contact within one row and paints serrated fans; on the arm the
  wrist servo spreads it over 5–6 rows;
- triangle ramps to 45 / 90°: 0.804 / 0.738 and 0.697 / 0.663 at 7 cm, 0.842 / 0.823 and 0.765 / 0.760 at 15 cm. Even a
  slow ramp moves the band sideways: new ink on one side of the stroke, missing ink on the other.

## Impact

A corner template that twists the handle by the turn angle (an OPT-020 option) paints lobes or leaves the path with
the current rule; the contact-path orbit alone already keeps the contact planted. Any twist in a template moves the band
sideways unless the handle path compensates for the rotated contact.

## Evidence

`runs/brush/model_eval/phase5/probe/` (twist rows of `summary.md`, `twist_compare.png`);
`runs/brush/model_eval/phase6/twist/` (`tables.md`, `images/`); `docs/ur3_brush.md` → Footprint model and → Handle
twist from the plan to the ink; `docs/brush_reference_evidence.md` → Trail direction.

## Hypotheses

- For a round tuft the orbit re-points the bend without torsion, so a twist on top rotates the contact; GUO25's
  twist turns the flattened tip face, a state the model does not have.
- A torsion rule (contact rotated by the yaw change minus the orbit angle) keeps a planted contact during a twisting
  orbit but has no measured source.

## Next Experiment

OPT-020 corner templates with and without a twist by the turn: 折 outer-corner ratios, contact off the path, overlays.

## Resolution

# ISSUE-039

Status: open

Area: dragged footprint geometry (`configs/brush_dragged.json`)

## Observation

With `tip_growth` 1 and `press_ratio` 2, the handle-to-tip distance at full press is 1.5 + 2.4 d mm. It reaches
25.4 mm, the reach of a straight 30 mm tuft whose ferrule stands 16 mm above the paper, at d = 10 mm; `max_depth` is
14 mm. Unpressed, the distance is 1.5 + 1.5 d mm (16.5 mm at 10 mm against KAR24's 18 mm).

## Impact

Long held presses deeper than about 10 mm put the tip farther from the handle than the tuft can reach.

## Evidence

`docs/ur3_brush.md` → Footprint model (parameter table, `k_tip`); `runs/brush/model_eval/phase5/probe/summary.md`.

## Hypotheses

The tip reach needs a cap from the tuft geometry, √(tuft_length² − ferrule height²) − lag, or the press growth of
the tip saturates with depth.

## Next Experiment

Count planned rows deeper than 10 mm with a press level above 0.5 in the written characters; if any, cap the reach
and compare the probe rows and IoU.

## Resolution

# ISSUE-040

Status: open

Area: UR3 generator CLI (`scripts/generate_ur3.py`)

## Observation

`generate_ur3.py --tool` takes its choices from `DrawingRig.TOOLS`, which now includes `pencil`, but the script builds
its `Workcell` without a pencil config, so `--tool pencil` fails in the worker with "the pencil tool needs a
Workcell built with a pencil config" (reported as "workers [0] failed").

## Impact

The CLI offers a tool it cannot run. Pen and brush runs are unaffected (bitwise equal to the baseline).

## Evidence

`docs/ur3_generator.md` (tool list); `ur3_draw/runtime/drawing_rig.py` (`DrawingRig._pencil`).

## Hypotheses

None needed: the script passes no pencil config.

## Next Experiment

Restrict `--tool` to pen and brush, or load `configs/pencil.json` when the tool is pencil, when pencil episodes from
SVG waypoints are wanted.

## Resolution

# ISSUE-041

Status: open

Area: still-life target rendering (`sketch_targets/still_life.py`)

## Observation

Re-rendering a seed with shadows on is not always bit-identical: 2 of 480 renders (20 passes × 24 seeds) differed
from the stored image in at most 10 pixels by at most 2/255, inside smooth shading on curved surfaces, never on
outlines; seed 023 rendered 60 times gave 4 distinct images, and 60 identical ones with `castshadow` off. Four fresh
processes all reproduced the stored 24 checksums on their first pass.

## Impact

Target content is fixed by the stored PNGs and their SHA-256 in `targets.json`, which `TargetSet.load` checks; a
re-render of a set may differ in a few pixels, so sets are loaded, not re-rendered.

## Evidence

`docs/sketch_targets.md` → Determinism.

## Hypotheses

Shadow-map sampling or multisampling on the GPU is not deterministic across repeated renders in one context.

## Next Experiment

Repeat with `offsamples` 0, another shadow-map size, and one GL context reused for every render.

## Resolution

# ISSUE-042

Status: open

Area: blurred-tone comparison (`draw_metrics/blurred_tone.py`)

## Observation

On images blurred by σ = 16–64 px, SSIM with the default 7 × 7 window reduces to agreement of local mean darkness:
two independent noise images score 0.999–1.0 at σ 2–8 mm, and a darkness scaled by k scores 2k / (1 + k²). Pearson
correlation is 1.0 for any darkness scaling or offset. MAE is the only score that separates every shift and scaling
from equal-mean hatching in the Phase 3 table.

## Impact

Sketch results ranked on correlation or SSIM alone would miss tone-level errors; MAE has to lead, with correlation as
the measure of tonal relationships.

## Evidence

`docs/blurred_tone.md` (score table, noise control, scaled-gradient SSIM).

## Hypotheses

An SSIM window that scales with σ would measure structure at the blur scale.

## Next Experiment

If a structure score at the blur scale is needed, compare SSIM with a window of about 2σ against the Phase 3 table.

## Resolution

# ISSUE-043

Status: open

Area: target line maps (`sketch_targets/line_map.py`)

## Observation

Where an object's shade side meets its cast shadow both render at darkness 0.96–1 (only ambient light reaches them),
so the line map has no contour there (e.g. still_life_003, 013; partial in 009). The coarse setting also misses the
table–backdrop line in 7 of 24 targets; the fine default misses it only in still_life_000, whose step is 0.09.

## Impact

A planner that draws contours only from the skeleton leaves those outlines out; the hatching of the dark mass still
carries the tone there.

## Evidence

`docs/sketch_targets.md` → Line maps; `runs/sketch/phase2/line_maps_fine.png`, `line_maps_coarse.png`.

## Hypotheses

The missing outlines need geometry (object silhouettes from the renderer) rather than image edges.

## Next Experiment

Count the outline length missing per target against a silhouette render, if contour completeness matters for the
sketch scores.

## Resolution

# ISSUE-044

Status: open

Area: sketch planning tone (`ur3_draw/sketch_planning/hatching.py`)

## Observation

The default rule-based plans (8 levels, 450 strokes, 0.6 mm mark) are lighter than the targets: mean darkness 0.244
against 0.433 over the 24 targets, blurred MAE 0.188 at every sigma while the correlation stays 0.976 / 0.981 / 0.985
at 2 / 4 / 8 mm. The MAE falls linearly with the budget (0.259 / 0.188 / 0.130 at 300 / 450 / 600 strokes) at
constant correlation; 600 strokes cost 32 % more rows and densify the darkest regions. Even without a budget, eight
hatch directions at the 1.2 mm minimum gap cap darkness at about 0.70 against target shadows of 0.80–1.0. At budgets
of 300 and below, star-like knots remain where eight directions cross at wide spacing. On the arm (8 targets) the
rule-based drawing is a further 0.005 lighter than its replay (MAE +0.0045 to +0.0051 at 2 mm). `StrokeOptimizer`
reaches the target's tone at the same budget (mean 0.405, MAE 0.048 / 0.034 / 0.028) but changes the line character
(ISSUE-045), so the default stays rule-based.

## Impact

MAE of the default sketches is dominated by the overall lightness, not by the tonal relationships.

## Evidence

`docs/sketch_level_planner.md` → Stroke budget, Settings grid, Chosen defaults;
`runs/sketch/archive/deterministic/grid_tables.md`, `runs/sketch/archive/deterministic/arm_tables.md`.

## Hypotheses

A single spacing factor and a single force cannot place a limited number of strokes where the tone needs them;
optimisation that keeps each stroke inside its layer's tone region would keep the rule-based line character and gain
tone. The extra arm lightness comes from shallow pressing on plunge and rise rows (ISSUE-046).

## Next Experiment

The region-confined optimisation of ISSUE-045; its drawn mean darkness and MAE against the rule-based default.

## Resolution

# ISSUE-045

Status: open

Area: budgeted stroke optimisation (`ur3_draw/sketch_planning/stroke_optimizer.py`)

## Observation

The squared blurred loss trades line character for tone where the budget cannot reach the target's darkness. At 450
strokes the correlation at 2 mm falls from 0.976 to 0.947 (per target −0.098 to +0.006) while the MAE falls 0.188 →
0.048; at 300 and 150 strokes it falls to 0.856 and 0.614, and at 150 strokes the hatching becomes a web of long lines
(median 76 mm) with the backdrop band lost. On the arm, still_life_012 (dark backdrop and black shadows) drew long
lines across the lit table and radial knots in the shadows (MAE 0.211 → 0.072, r 0.993 → 0.973), while
still_life_002 kept parallel layers with a few lines across the lit cylinder (MAE 0.036 → 0.024, r 0.975 → 0.963).
Forces saturate: 92–100 % of optimised strokes sit at the 16 N maximum (8 mm depth); the arm tracked 8 mm with
executed − planned depth p5 −0.50 mm, p95 +0.41 to +0.45 mm. Over the 24 targets the share of hatch length drawn
outside the tone region of its layer is 0.264 / 0.161 / 0.102 for the optimiser at 300 / 450 / 600 strokes against at
most 0.0001 for the rule-based plans, and the optimiser lowers the correlation at 2 mm by 0.115 / 0.029 / 0.010 per
target on average; at 600 strokes the web of long lines across the lit table remains on still_life_005. The highlights
stay almost empty (share of drawn darkness where the target blurred at 2 mm is below 0.15: 0.0045 / 0.0024 / 0.0025
against 0.0021–0.0023), so the lines cross mid-tones such as the lit table (0.20–0.25), not highlights. On the arm
(8 targets at 450) the optimised tone equals its replay tone (|ΔMAE| ≤ 0.0004 at 2 mm). On the six darker image
files of `image_copy_v1` at 450 strokes the trade is larger: MAE falls from 0.267–0.482 to 0.083–0.241, but r at 2 mm
falls from 0.738–0.976 to 0.054–0.934 (Vermeer 0.880 → 0.264, rocket 0.818 → 0.054) and the outside share is
0.054–0.359.

## Impact

Optimised plans match the tone better but can stop reading as a hatched sketch on dark-heavy targets and low budgets.

## Evidence

`docs/sketch_level_planner.md` → Stroke optimiser, Settings grid; `runs/sketch/archive/deterministic/phase5/final/`,
`runs/sketch/archive/deterministic/grid_tables.md` (outside share);
`data/generated/ur3/sketch_deterministic/still_life_{012,002}_opt.canonical.h5`,
`runs/sketch/archive/deterministic/video/still_life_012_opt.mp4`; `runs/sketch/image_copy/replay_450_opt/`
(`docs/sketch_level_planner.md` → Image-file targets).

## Hypotheses

Hatch strokes are free to extend beyond the tone region of their layer, so the loss pulls them across lighter areas
toward the dark masses; the knots are where several layers' lines cross at one point. A constraint that keeps each
stroke inside its layer's region, a correlation or contrast term in the loss, or a higher force limit would each
change the trade.

## Next Experiment

At 450 and 300 strokes: optimisation with each stroke's ends confined to its layer region, against the current
optimiser and the rule-based plans; MAE, correlation, outside share and raw crops.

## Resolution

# ISSUE-046

Status: open

Area: pencil press-depth tracking (`ur3_draw/sketch_planning/sketch_target_builder.py`, arm controller)

## Observation

On the arm, rows whose planned press depth differs from the previous or the next row (plunge, rise, or a force change
between strokes) press shallower than planned: on still_life_012 the executed − planned depth over those rows has
p5 / median / p95 of −0.84 / −0.33 / +0.41 mm (rule-based, 4 mm depth) and −0.87 / −0.33 / +0.50 mm (optimised, up to
8 mm), against −0.29 / −0.01 / 0.00 mm on pressed rows whose planned depth equals both neighbours. Over 8 targets
the signed p5 is −0.45 to −0.49 mm rule-based and −0.50 mm optimised; at the optimiser's 8 mm depth the p95 is +0.41
to +0.45 mm. The rule-based arm drawings are 0.005 lighter than their replays (MAE at 2 mm), the optimised ones within
0.0004.

Joined hatch lines (`docs/sketch_planning.md` → Loop planner → Joined lines) change the force within a stroke. On
still_life_012 at the loop defaults the rows at such a change and the two rows after it are 7,054 of 18,063 pressed
rows, with executed − planned p5 / median / p95 of −0.63 / −0.18 / +0.39 mm (plunge and rise rows: 862, −0.35 / −0.19 /
+0.45 mm; steady rows −0.27 / −0.01 / +0.01 mm). Faster motion deepens the shortfall: with a 2 mm-per-row plunge and
rise the p5 over all pressed rows is −0.97 to −1.04 mm against −0.56 mm at 1 mm per row, and drawing at 2 mm per row
moves the in-stroke median from −0.21 to −0.34 mm (`docs/sketch_planning.md` → Loop planner → Arm speed). Strokes that
land and lift in motion (`GlideTargetBuilder`, at most 1 mm of z per row) press closer to plan: over pressed rows p5
−0.56 to −0.59 mm, in-stroke median −0.23 to −0.26 mm, arm − replay darkness −0.004 to −0.010 (`docs/sketch_planning.md`
→ Loop planner → Gliding strokes); rows planned in the air are still touched up to 0.58 mm at the stroke extensions. The
holder at 4,000 N/m (from 2,000) halves the depths but doubles the force a depth error means: on still_life_012 and
camera the pressed-row p5 is −0.40 / −0.43 mm, i.e. −1.6 / −1.7 N, against −1.1 N at 2,000 N/m
(`docs/sketch_planning.md` → Loop planner → Holder stiffness).

## Impact

Stroke ends draw lighter than planned; small at the current settings, larger for short strokes.

## Evidence

`runs/sketch/archive/deterministic/arm_tables.md`;
`data/generated/ur3/sketch_deterministic/still_life_012_{rule,opt}.canonical.h5` (`arrays/press_depth`,
`arrays/press_depth_planned`).

## Hypotheses

The one-row depth lead is shorter than the controller's lag in z at plunges and rises.

## Next Experiment

Executed − planned depth against row offset from each plunge and rise, at depth leads of 1, 2 and 3 rows; arm − replay
MAE of a few rule-based copies.

## Resolution

# ISSUE-049

Status: open

Area: loop planner tone of the lightest areas (`ur3_draw/sketch_planning/force_regions.py`, `loop_planner.py`)

## Observation

At the subject defaults (`docs/sketch_planning.md` → Loop planner) the lightest goal tones inside the subject come
out darker than the goal (drawing blurred 1 mm, mean per goal bin over the subject, `runs/sketch/loop/tone_curve.py`):

| Target | Goal 0–0.05 | 0.05–0.10 | 0.10–0.20 | 0.20–0.30 | 0.40–0.45 |
|---|---|---|---|---|---|
| Vermeer (whole) | 0.078 | 0.109 | 0.162 | 0.247 | 0.382 |
| camera | 0.194 | 0.130 | 0.174 | 0.273 | 0.387 |
| still_life_012 | 0.037 | 0.135 | 0.150 | 0.261 | 0.397 |

With the whole-image goal of the earlier defaults (ceiling 0.62, spacing 1.0 → 0.7 mm) the Vermeer bins below 0.05 /
0.05–0.10 / 0.10–0.20 came out at 0.146 / 0.190 / 0.222.

## Impact

Light areas of the subject read a step darker than the goal; the light end of the tone range is compressed.

## Evidence

`runs/sketch/loop/tone_curve.py` (subject pixels only); `docs/sketch_planning.md` → Loop planner → Subject sketch.

## Hypotheses

One layer at the lightest force (2.5 N) adds about 0.06 darkness at 1.2 mm spacing, and a pixel joins a step when
the deficit exceeds half of that plus 0.03, so a light area ends up to one layer above its goal; blur at 1 mm also
carries darker neighbours and contour lines into small highlights (the camera's few pixels below 0.05 lie beside the
dark coat).

## Next Experiment

Light steps at wider spacing or a lighter force (2 N, with the arm's force error at low depth checked); the tone curve
per goal bin and the arm's pen-down coverage at that force.

## Resolution

# ISSUE-050

Status: open

Area: pencil layer model (`ur3_draw/sketch_planning/pencil_layer.py`, `configs/pencil_layers.json`)

## Observation

The planner's layer model scales the single-line cross integrals to the 8 N hatch calibration. One 6 N layer at 1.2 mm
matches the single-line integral to 0.6 %, but the 8 N layers at 1–4 mm come out 3.4 % (HB), 4.2 % (2B) and 5.7 %
(4B) below the 8 N single-line integral, so the scaled table reads 3–5 % low for one layer and 2–3 % low for four
(`docs/ur3_pencil.md` → Grades; `runs/sketch/grades/logs/grade_report.log`). The constant `LINE_INTEGRAL_8N` = 0.1975
mm in `pencil_layer.py` has no recorded derivation; the probe gives 0.19791 mm.

## Impact

The goal's ceiling and the force bands are set from slightly low layer darkness; larger for the softer grades.

## Evidence

`scripts/probe_pencil.py --grade {HB,2B,4B}` stack and hatch outputs under `runs/sketch/grades/`.

## Hypotheses

The gap comes from the probe's geometry: its hatch lines lie on raster pixel boundaries and cover 4 pixel rows, its
single lines lie 0.3 px off them and cover 5. An 8 N single line moved onto the grid gives 0.1980 mm with the default
HB (hatch value 0.1979) and 0.4118 mm with the reference HB (hatch 0.4115); the gap grows with saturation, 3–6 % with
the default set and 15–20 % with the reference set (`runs/realism/round1/grades/`, Phase 5 of the realism plan).

## Next Experiment

Probe single lines and hatches at the same sub-pixel offsets (or averaged over offsets) and rebuild the layer tables.

## Resolution


# ISSUE-051

Status: open

Area: glyph sources (瘦金体, plan Phase 11)

## Observation

No 瘦金体 (Slender Gold) font with a licence that allows use and redistribution was found: 宋徽宗瘦金体
(`SJshoujin-Regular`, in an iOS demo repository whose MIT licence covers its own code, no licence in the font),
汉仪瘦金书繁 (listed as free for personal use only), 南构吴佩振瘦金 (sold under personal and commercial licences); the open
font catalogues, GitHub and Gitee searches gave no open-licence 瘦金 font (`docs/glyph_sources.md` → 瘦金体 (Slender
Gold) fonts).

## Impact

Plan Goal G1 has no 瘦金体 source; Phase 11 is blocked and Phase 7 depends on it.

## Evidence

Search record in `docs/glyph_sources.md`.

## Hypotheses

A source could come from public-domain scans of Huizong's own 瘦金体 calligraphy (12th century) instead of a font, or
from a font the project owner holds a licence for, kept out of the public repository.

## Next Experiment

Decision by the project owner.

## Resolution


# ISSUE-052

Status: open

Area: brush stroke-end technique under ideal replay (`ur3_draw/brush_planning/stroke_technique.py`)

## Observation

With the kinematic brush and `TechniqueSettings.default()`, overriding every stroke's entry kind (or every exit kind)
changes the rows (entry: −10 to +8 per character) but leaves the glyph IoU and the head / tail disc IoU unchanged
under ideal replay: the kinds only add held rows. The planner's adjustment adapters find a stroke by the identity of
its outline array, because `BrushTargetBuilder` does not pass the stroke index to the profiler or the end analyser.

## Impact

Per-stroke technique (the 笔法 an agent would choose) cannot be judged from ideal replays with the default settings.

## Evidence

`docs/ur3_brush.md` → Adjustments, diagnostics and refinement rounds; `runs/brush/refine/`.

## Hypotheses

The dragged brush model, the arm, or technique settings with reverse / return moves and a head factor above 1 make
the entry and exit kinds visible in the ink.

## Next Experiment

The same overrides with the dragged model and with reverse / return moves enabled; an explicit stroke index from
`BrushTargetBuilder.build` to the adjustment.

## Resolution

The stroke index is passed explicitly from `BrushTargetBuilder.build` to the adjustment (no outline lookup). The entry
and exit kinds change the ink with the dragged model, the contact path and reverse / return moves (reverse 1 b,
return 1 b, head factor 1.2): flipping every entry changes 1,082 px and every exit 527 px over 永我心天风大; with the
kinematic model and the default settings they still change nothing (`docs/ur3_brush.md` → Agent rounds).

# ISSUE-053

Status: open

Area: brush writing on the arm against ideal replay (`docs/ur3_brush.md` → Agent rounds)

## Observation

With the dragged model, contact path and reverse / return moves, 正楷 永我心天风大 at 7 cm reach IoU 0.885–0.906 under
ideal replay but 0.812–0.839 on the arm, mostly in recall: the strokes come out thinner and shifted towards the inside
of bends. Hook outer corners and hook feet (永 横折钩, 我 竖钩 and 斜钩, 风 横斜钩, 心 卧钩) stay wrong under both the automatic
and the agent corrections: the corner arc sweeps the tip outside (excess ink) and the foot beyond the median is
missing; per-station width and offset change a whole stretch, not the corner. A HIDDEN head press responds
non-monotonically to the head cut (永 stroke 4: 112 / 561 / 42 px of excess ink at 1.75 / 2 / 2.5 mm).

## Impact

Gains found under replay carry over only in part (+0.023 to +0.027 IoU on the arm); corner and foot errors remain.

## Evidence

`runs/brush/refine/phase7/tables.md`; `data/generated/ur3/brush_refine/`.

## Hypotheses

Most of the gap is speed-dependent tracking along whole strokes, not only at bends: the same plan at 1 mm per row
everywhere reaches arm IoU 0.872 against 0.812 (arm − replay −0.014 against −0.073; tip error on pressed rows 1.04
against 1.98 mm, depth error 0.245 against 0.445 mm). A slower step through bends alone (1 mm per row within 6 mm of
bends turning by at least 45°) gives 0.841 and stops the inside cut at hooks (bend recall 0.784 → 0.970); the outer
hook foot is missing in the replay too, so that part is the planner's (`docs/ur3_brush.md` → Arm lag at landings and
bends).

## Next Experiment

With process diagnostics and variant trials three more agent rounds reach arm IoU 0.951 (0.930 before, 0.912 with
records; `docs/ur3_brush.md` → Agent rounds with process diagnostics and variants). Largest per-stroke errors left:
风 2 (373 px, above the corner and around the foot), 我 5 (251, hook tail disc 0.69), 永 2 (233), 永 3 (214, shoulder
above the corner), 我 3 (196, foot disc 0.74), 心 2 (174, the heel); 永 4's head underfilled (head disc 0.62).

## Resolution

# ISSUE-054

Status: open

Area: camera-fed loop planner (`docs/sketch_planning.md` → Camera-fed loop)

## Observation

The camera-fed arm copy of still_life_012 plans 486 strokes against 328 with replay feedback (353 step strokes against
195), darkest-area layers 4.59 (max 10) against 4.01 (max 5). After the fifth of 16 readings each group raises the mean
camera reading by about 0.0001.

## Impact

Rows more than double with the survey moves (9,600 against 3,936); the darkest areas take extra layers that add
little darkness.

## Evidence

`runs/sketch/camera_loop/arm_still_012_camera_v2/` (`000_still_life_012_feedback.jsonl`, `.npz`, `episodes.jsonl`);
`runs/sketch/camera_loop/blur_replay.py` (camera blur alone: 345 strokes).

## Hypotheses

Mostly the camera reading, not missing ink: in the late steps (4–14) the ink under a group's lines is already 0.34–0.43
against a goal of 0.42–0.44, the camera reads it 0.01–0.09 lighter (its pixels average lines with their gaps), and
each group adds at most 0.012 of ink there. The noise bias of the clipped reading is not the cause: with the signed
reading (now the default, unbiased) the loop takes the same 555 strokes at `min_gain` 0 as with the clipped one
(486 with the sensor off). The rest is noise and the selection bias it brings (regions picked where noise read light,
the next reading's noise independent; late camera gains stay above the ink's). The stop rule (`min_gain` 0.01) removes
115 of the 225 extra strokes on still_life_012 and 217 of 257 on gemini_capsule.

## Next Experiment

Judge the gain at a coarser fixed scale or per hatched component; correct the camera's dark bias with a resolution
model (the reading ≈ the ink blurred by about 0.65 mm) before comparing with the goal; a smoother flat field (OPT-035),
which holds about half of the reading's noise variance.

## Resolution

# ISSUE-055

Status: open

Area: values of the pencil and camera models without a real reference (`docs/real_references.md`)

## Observation

The reference search found no source for: darkness against overlapping layers and the darkest value of any grade;
a force–darkness curve for 2B or softer on drawing paper; the soft-grade scaling (three sources disagree: × 1.14 /
1.8 / 2.6 for 2B); the tip-radius growth rate (only its shape); facet width and the effect of turning the pencil; the
length a sharpener removes; the D435i colour sensor's noise, vignetting and tone curve (the real frames give noise
and light non-uniformity after JPEG at 640 × 360 only); the size of its lens distortion (≤ 1.5 % in the datasheet,
"about 1 pixel" from the maintainer).

## Impact

These stay assumptions in the models of Phases 3–5; their values set darkness, wear and the camera reading.

## Evidence

`runs/realism/round1/refs/pencil.md`, `runs/realism/round1/refs/d435i.md`.

## Hypotheses

Measurements on the real rig would settle most of them: swatches of each grade at set forces and layers scanned or
photographed by the top camera; a long run with the tip photographed; a flat field and a noise series of the paper
from the real D435i at 1920 × 1080.

## Next Experiment

Ask for those samples; until then keep the values as stated assumptions.

## Resolution

# ISSUE-056

Status: open

Area: simulated arm against the real arm's response (`docs/ur3_generator.md` → Command delay, `docs/real_references.md` → Arm)

## Observation

A command delay of one control step brings the simulated response to 141 ms (real 156 ms) under the forward-difference
convention, two steps to 141 ms when the 50 ms of the observation-row offset is removed. The real arm's wrists lag
more than its base and shoulder (172 / 174 ms against 147 / 158 ms); the simulated wrists lag less (136 / 125 ms at
one step). A pencil plan ends 2 rows after its last pressed row, so a delay of 2 steps ends the episode with the pencil
pressed (0.39 mm) and 3 or more would drop pressed commands.

## Impact

A delay only shifts an open-loop episode in time (identical ink and tone); it changes how observations line up with
commands and the camera-fed loop. The servo shape (wrist lag) is not matched.

## Evidence

`runs/realism/round1/arm/` (`delay_table.md`, `sim_response.txt`, `real_response.jsonl`).

## Hypotheses

The real rig's drawing controller (speedJ as recorded, or servoJ) decides the right model; a per-joint servo gain fit
to the real recordings would match the wrists.

## Next Experiment

Decide the drawing controller; fit per-joint servo gains to the real step responses; end pencil plans with at least
the delay in held air rows.

## Resolution

# ISSUE-057

Status: open

Area: loop planner with the reference grade set (`docs/ur3_pencil.md` → Grades → Reference grade set)

## Observation

Today's HB reads optical density 0.075 under the simulated JIS S 6006 method A (3 N, 0.5 mm pitch), against the
standard's 0.25–0.45; the reference set fits HB to 0.350 (deposit × 5.57) and scales 2B and 4B by lead hardness. The
planner's goal and its 0.50 ceiling still come from today's HB calibration and its forces are 2.5–6 N, where one
reference HB layer already gives 0.27–0.39: no step picks 2B or 4B and the darkest areas get about one layer
(still_life_012: 83 strokes against 298, replay dark r 0.292 against 0.774; camera 265 strokes, dark r 0.010). The
JIS point (3 N on a 0.6 mm tip, 10.6 N/mm²) and the tracing-paper force curve of the references (1.0–5.2 N/mm²)
disagree at equal force and agree at equal pressure; the deposit has no contact-area term. The reflectance read from
the rendered texel assumes MuJoCo shades textures linearly; read as sRGB the same fit gives a deposit of about 5,400
instead of 13,920.

## Impact

The reference set cannot be used with today's planner; which set is the default, and how the planner follows it, is
open.

## Evidence

`runs/realism/round1/grades/` (`jis_default.json`, `jis_fit.json`, `sweep_*.json`, `replays/`).

## Hypotheses

The planner now takes its ceiling, band darkness and forces from the selected set's pencil (`LoopSettings.calibration`,
`ForceRule`: forces × 0.4 for the reference set, bands 1 / 1.6 / 2.4 N, ceiling 0.676; `docs/sketch_planning.md` →
Pencil calibration), and `--grade-set reference` covers the plain pencil too. Over the four test targets the reference
set draws 1.4–1.7 × as dark (closer to the targets) with fewer strokes, dark r +0.047 plain and −0.037 with grades,
blurred r −0.008 to −0.012 plain and −0.001 to −0.003 with grades, so today's set stays the default. Untested causes of
the remaining gap: the layer model's 13–17 % underestimate at one layer (ISSUE-050), the lightest layer darker
relative to the ceiling, 3.2 N contours close to the ceiling, and the reference 4B saturating at every band force.
The reference set's arm copy (forces 1–2.4 N on the 4,000 N/m holder) is 20 % lighter than its replay.

## Next Experiment

Rebuild the tables at matched sub-pixel offsets (ISSUE-050) and evaluate again; a milder 4B, or HB and 2B only; the
reference set with a softer holder (about 1,600 N/m keeps today's press depths, `--holder-stiffness`).

## Resolution

# ISSUE-060

Status: open

Area: brush records judged by the simulated arm (`scripts/refine_glyphs.py --ink arm`)

## Observation

Arm-judged records lower their own replay IoU (0.885 → 0.875 automatic, 0.870 agent in the first arm-judged rounds)
while the arm scores above the replay: they compensate the simulated servo's lag. The automatic correction now keeps
the offset at hook tips (`--hook-tips on`, factor 0; `draw_metrics/hook_tips.py`), which restores 我 3, 我 5 and 风 2
(tail disc 0.55 / 0.61 / 0.69 → 0.72 / 0.85 / 0.87), but the rule also catches 心 2 (卧钩), whose tip correction was
helping (0.88 → 0.76).

## Impact

Records tuned on the simulated arm carry its lag model and need re-judging if the servo model changes (ISSUE-056);
the hook-tip rule costs 心's 卧钩.

## Evidence

`runs/realism/round1/brush_rounds/`, `runs/realism/round2/brush/` (`tables_rounds.md`).

## Hypotheses

A 卧钩 turns gradually over its whole length rather than at a hook near the end; a rule on the length of the stroke
after the bend would separate it.

## Next Experiment

Separate 卧钩 from end hooks in `HookTips` and rerun the arm-judged automatic rounds.

## Resolution

# ISSUE-061

Status: open

Area: leaned brush handle (`docs/ur3_brush.md` → Dragged model → Lean)

## Observation

With the handle leaned against the writing direction, the anchor runs ahead of the handle once k_o tan β exceeds the
lag (from 20° at 8 mm depth, 10° at 4 mm): the tip leads the contact, heads come out round and tails pointed. This
follows from the evidence's anchor formula; no reference measures it. A constant lean also shifts the ink by
d tan β towards the lean: on 永我心天风大 (7 cm, lean towards painter +x +y) arm IoU 0.877 / 0.818 / 0.704 at 0 / 10 /
20° unless the tips are moved back (ink alone 0.902 / 0.887 / 0.879 at 10 / 20 / 30° against 0.913 vertical).

## Impact

Programs with leans need the compiler's offset and should avoid leans against the motion until the model is checked.

## Evidence

`runs/brush/tilt/probe/`, `runs/brush/tilt/` CLI runs.

## Hypotheses

The real tuft resists running ahead of the ferrule; the anchor form holds for leans across and along the motion only.

## Next Experiment

The compiler now compensates the lean anchor for contact keypoints (constant 10 / 15° lean: arm IoU 0.840 / 0.831
against 0.846 vertical, 0.809 / 0.766 uncompensated). In the agent rounds a lean at corners (top towards the outer
side, up to 8°) gave no measurable gain and added outer-edge excess in replay; the executed lean lags ramps by up to
3°. Next: bound the anchor's lead by the lag, and test leans on 侧锋 strokes rather than corners.

## Resolution

# ISSUE-062

Status: open

Area: brush target rows (`ur3_draw/brush_planning/target_builder.py`)

## Observation

A head press can lift the brush: when the press sample's inverted depth is below `contact_depth`, the press depth
head_factor × inverted depth lies under the 1 mm floor (Noto Serif SC 天 stroke 3 at 7 cm). The builder also swings a
pressed corner's arc back at the sample's depth after the press (9 of 80 glyphs; a stroke program swings it at the
press depth, 2–8 rows differ, replay IoU −0.007 to +0.002).

## Impact

Rare missing heads; programs and today's rows differ at pressed corners.

## Evidence

`runs/brush/program/` (`macro/`, Phase 1 of the stroke-program plan).

## Hypotheses

The press depth should be at least the floor; the arc should swing at the depth reached.

## Next Experiment

Clamp the press to the floor and swing at the reached depth; measure the glyphs affected.

## Resolution

# ISSUE-063

Status: open

Area: brush programs on the arm (`docs/ur3_brush.md` → Stroke programs → Process diagnostics)

## Observation

Process diagnostics of the agent's round-3 programs: the press depth lags its ramps by about 1.5 rows (the press after
touch-down 0.8–1.2 mm shallow at the second keypoint, lifts in place 0.5–0.7 mm deep at their end, 1 mm exit keypoints
0.3–1.5 mm deep, 永 5 2.39 mm, 大 3 2.54 mm); the tip trails 2.9–3.1 mm on 2 mm-per-row stretches while the contact stays
on the path (miss 0.11–0.17 mm). In a corner arc with the arm behind, the handle stays inside the lag circle, the
contact is loose and the press level grows (p 0.3–0.5), widening the belly into a blob (永 3); slowing the arc lowers
the tracking error but grows the press level further (excess 321 → 348 px). A one-row back-move of a 逆锋 entry is not
completed by the arm (永 4, contact 0.65 mm short) and the bristles flip about 180° in its arc.

## Impact

Heads, corners and exits keep errors that the programs' positions do not explain.

## Evidence

`runs/brush/program_tools/r3/` (process tables, crops), `variants/`.

## Hypotheses

The arm is a delay common to all axes (1.45 rows in xy, 1.35 rows in depth in every episode; residual after the delay
0.36 mm RMS in xy, 0.16 mm in depth): the "ramp lag" read at keypoint rows is that delay, and leading only the depth
puts depth changes about 2.8 mm early along the path (9 strokes: +91 px median, 天 0.960 → 0.914), so a depth
feedforward does not help. Corner arcs swung at the lag plus a margin (`arc_margin_mm`) keep the handle outside the lag
circle: 0.6 mm is best at 永 3 (−107 px, press level after the turn 0.39 → 0.28), 1.0 mm too much, no effect on most
corners. 逆锋 back-moves of 3 rows help 横 heads and hurt 撇 heads. The model gives the air approach direction no effect
on the bristles; only a twist in the air turns them, bounded by the wrist (about 7° per row) and by joint speed.

## Next Experiment

A per-corner arc margin; the touch-down depth as a lever (landing is 0.5 mm, so the bristle direction at touch-down
hardly matters); whether a loose contact's press growth during a swing behind the plan holds in real brushes.

## Resolution

# ISSUE-064

Status: open

Area: stroke-shape score (`draw_metrics/stroke_shape_score.py`, `docs/stroke_shapes.md` → Shape score)

## Observation

The score places each end, corner and hook in the BCSS distribution of its kind. The BCSS images themselves score 0.50
(median per image), the makemeahanzi outline 0.52 and LXGW WenKai 0.53, Ma Shan Zheng 0.44, Noto Serif SC 0.42: it
measures closeness to the typical brush-written part, not brush-likeness. Ink that maximises IoU against makemeahanzi
caps near 0.53; along the agent rounds IoU rises 0.846 → 0.951 while the score moves 0.46 → 0.51. IoU and the score
pull opposite ways at 撇 tails (a longer end hold gains pixels and loses score), hooks (all sources 0.16–0.31) and 横
heads (the press below the head). About 30 % of parts are unscored (撇, 点, 提, 捺 heads; 捺 and 提 tails), so 捺 铺毫
cannot be judged; corners and hooks rest on 15–18 BCSS samples.

## Impact

The score cannot replace IoU as the target; its feature rows (e.g. the 横 head press below, the 竖 head overhang to the
left) are what can show tilt techniques.

## Evidence

`runs/brush/shape_score/` (`round_scores.md`, `bcss_scores.json`, `fonts/scores.json`).

## Hypotheses

A target that is brush-written (a style's own calligraphy images) rather than a font outline would make IoU and shape
agree; a 捺 class needs a branch classifier on the full BCSS set (by email).

## Next Experiment

Tilt techniques confirm it: a BCSS-like 横 head (侧锋入笔 with a press offset, 天 1 head score 0.53 → 0.79) costs
+150 px against the makemeahanzi outline; 捺 铺毫 has no shape measure. Over three rounds with tilt macros arm IoU moved
0.9513 → 0.9516 and the shape score 0.507 → 0.508; only four strokes kept a tilt technique (我 3 竖 head, 天 3 and 我 6
撇 heads, 我 7 侧点). Judging tilt techniques needs brush-written targets of the style.

## Resolution

# ISSUE-065

Status: open

Area: leaned footprint (`ur3_draw/brush/lean_section.py`, `configs/brush_dragged_lean.json`, `docs/ur3_brush.md` →
Leaned footprint)

## Observation

With the leaned footprint a lean widens strokes (along the motion 10 / 20°: × 1.11 / 1.27; across: × 1.10 / 1.66) and
the planner does not know it: a constant compensated lean over 永我心天风大 gives replay IoU 0.914 / 0.868 / 0.796 /
0.716 at 5 / 10 / 15 / 20° against 0.911 / 0.902 / 0.893 / 0.887 with the option off; `swept_width` ignores the lean.
Parameters: `tip_gain` and `width_gain` from WM21 Eq. 3 read through a fetch tool's summary (to be checked against the
paper), the section's cone half-angle assumed; CCD23's 0 / 5 / 10° footprint numbers were not read (IEEE Xplore refused
the fetch). Beyond 10°, leans against the tip, and the depth independence of the rates are extrapolations; the heel
grows faster than WM21 (× 1.23 at 10° against × 1.15) and the widest point sits nearer the tip than CCD-BSM.

## Impact

Programs with leans must lower the press as they lean; tilt results above 10° rest on extrapolation.

## Evidence

`runs/brush/lean_footprint/` (probe tables and figures).

## Hypotheses

A depth that keeps the swept width under the lean (from the model's width gain) restores IoU.

## Next Experiment

The lean depth rule (`LeanDepthRule`, macros in `tilt_macros.py`) restores the swept width: constant compensated
leans give replay IoU 0.886 / 0.881 / 0.875 at 10 / 15 / 20° against 0.868 / 0.796 / 0.716 without it (0.913 vertical);
the rest comes from the band's shape and the transients at landings and turns. On the arm, lean changes above 2° per
row lag about 2° and double the tip residual (0.26 → 0.58 mm median); at most 1° per row on the paper tracks as the
vertical handle. Open: the compiler does not bound the lean rate; down-right leaned 横 heads run 0.1–0.25 mm higher on
the arm than in replay; the 侧点 rows held through the 回锋 are not checked for the anchor's lead.

## Resolution


# ISSUE-066

Status: open

Area: BPTT through the brush world model (`ur3_draw/brush_learning/plan_bptt.py`, `docs/brush_learning.md` → What
made BPTT stable)

## Observation

With the critic's value at the horizon in the actor's objective, BPTT through the brush world model collapsed or
degraded in five of five runs of the 3-axis centreline-residual policy (commit `e27be42`): twice to an actor that
stops inking (IoU 0), once after reaching 0.728 (critic loss 280), once to IoU 0 from a residual actor (actor loss
3.45, a value near −65 at the horizon), once from 0.40 to 0.22.
Two runs with the same settings ended at 0.728 and 0. Without the critic term the residual actor improves steadily
(0.436 → 0.607 over 3,000 iterations).

## Impact

The actor optimises 16 imagined steps only; effects of a stroke beyond 16 steps (0.8 s, about 25 mm at 30 mm/s)
reach it only through later snapshots, not through a value.

## Evidence

`runs/brush_learning/policy/discarded/` (logs of every run), `runs/brush_learning/eval/diagnose_*.json` (imagined
against real returns: correlation 0.95 / 0.995, so the world model is not the cause).

## Hypotheses

- The critic sees a 40 mm patch while the remaining return depends on the whole remaining stroke, so its values
  are poor and its gradient misleads the actor.
- The reward gives 0 for not inking and less for a poor stroke, so lower values of pressed states pull the actor
  towards lifting.

Without the critic term, a long run still declines slowly after its best (continued glyph-pool run: 0.701 at 1,500
iterations, 0.567 at 6,000) while its imagined return falls too and imagined and real returns stay correlated
(0.955), so the decline is in the optimisation, not in the model.

## Next Experiment

A reward that charges the target left uncovered behind the progress (OPT-043), then the critic term again; a critic
with the whole-canvas remaining target as input; a decaying actor learning rate for long runs.

# ISSUE-068

Status: open

Area: plans on the arm (`docs/brush_learning.md` → Earlier 3-axis variants; `ur3_draw/brush_learning/arm_stepper.py`)

## Observation

With the 3-axis variants, optimised plans that reach IoU 0.920 / 0.926 / 0.907 under ideal tracking give 0.841 /
0.783 / 0.783 on the arm
(5 glyphs per set, actions anchored at the tip); the planner drops from 0.869 / 0.865 / 0.835 to 0.832 / 0.749 / 0.748.
Steps judged on the arm are mostly rejected (2-glyph prototype: 中 0.832 → 0.848).

Scheme D rows (per-stroke 0.977 on the 20 characters of 静夜思 under ideal tracking) give 0.762 with the scene's
joint servos (commanded anchor, 0.66–0.83 per glyph); a kinematic replay (joints set to the IK solution each step)
reproduces the ideal ink exactly. The rows need joint speeds up to 8 rad/s (elbow 2.8–4.9 rad/s); the servo reaches
37 % of a setpoint step in one control step. Smoothness penalties on the student and on scheme D
(`docs/brush_learning.md` → Smooth rows) cut the joint accelerations to a third and give 0.807 on the servos against
0.975 under ideal tracking; the student alone loses as much (0.890 → 0.803).

## Impact

The gains of the world model do not reach the arm.

## Evidence

`runs/brush_learning/plan/eval_v1/plan_eval.json`; the arm-judged prototype in this session.
`runs/brush_learning/six_axis/rl/arm/arm_eval.json` (scheme D, kinematic and servo). On 我 these did not recover the
servo arm: task-space iterative learning control (best 0.832 per stroke, then diverging), one-step and 3-step
predictive setpoints and joint-space norm-optimal learning control (setpoints beyond the joint control range), servo
gains raised 16× (0.16); rows interpolated to slow the arm change the ink itself (2× slower: 0.945 under ideal
tracking), since the brush depends on the step size. Smooth rows: `runs/brush_learning/six_axis/rl/smooth/`
(`eval_poem_o05_i400.json`, `eval_poem_final.json`, `eval_poem_D.json`, `eval_poem_student.json`, `sweep/`, `tune/`).

## Hypotheses

The world model is fitted on ideal-tracking transitions; its gradients ignore the arm's lag (tracking error 0.6–1.3 mm
mean on these glyphs).

## Next Experiment

A world model of the arm (OPT-044): transitions of the arm stepper, the commanded action in and the simulated tip and
bristle state out, then optimisation judged on the arm.

# ISSUE-069

Status: open

Area: training glyph pool (`ur3_draw/brush_learning/training_chars.py`)

## Observation

`training_other` draws from LXGW WenKai characters of Latin, Greek, Cyrillic, kana and Hangul; Hangul syllables are
11,266 of them, so the 400 drawn are mostly Korean.

## Impact

Latin, Greek and Cyrillic letters are rare in training; the other-script evaluation set is mostly Latin.

## Evidence

The character counts of LXGW WenKai by Unicode name.

## Next Experiment

Draw per script with fixed shares.

# ISSUE-071

Status: open

Area: brush world model (`ur3_draw/brush_learning/world_model.py`, `world_model_fit.py`, `docs/brush_learning.md` →
Transitions and world model)

## Observation

The parametric world model's footprints (belly centre, radius, tip) differ from the exact stepper's by 0.10, 0.20 and
0.17 mm on average at recorded held-out states (width 512, 30,000 iterations); whole-episode open-loop ink IoU 0.96.
With the exact Jacobian loss the model's gradients agree with the exact ones (footprint cosine 0.99), but an exact
value loss on the footprints lowers the ink IoU.

## Impact

Imagined rollouts are too coarse for corrections of a pixel (0.25 mm) or less, the scale at which glyph IoU moves from
0.95 to 0.99.

## Evidence

`runs/brush_learning/six_axis/wm/{parametric_v2_w512,parametric_v3_sob,parametric_v4_sob03,sob_small}/`
(`episode_ink.json`, `window_errors.json`, `jacobian_errors.json`).

## Hypotheses

- The footprint parameters are not identified by the occupancy loss: belly and tip trade off for the same ink, so the
  occupancy fit and the parameter fit pull apart.
- The MLP cannot represent the tension switch and touch-down kinks at 0.02 mm precision from (state, action).

## Next Experiment

Predict per sub-step contact and press level and form the footprints with the stepper's footprint formula; longer
training with the Jacobian loss; residual on an analytic step.


# ISSUE-072

Status: open

Area: fovea plan residual at scale (`ur3_draw/brush_learning/plan_scale_trainer.py`, `gpu_plan_rollout.py`,
`scripts/brush_learning_plan_scale.py`)

## Observation

The student stays about 0.045 IoU below its teachers on the glyphs it is trained on. One expert-iteration round
(gradient refinement of the student's rows, 60 iterations, knots every 4 rows, 512 glyphs: 0.900 -> 0.945) and a
student trained on the merged teachers (1,160 glyphs, teachers 0.929–0.944 per source, buffer 400,000 of which the
teacher replays fill 331,144) move the held-out IoU from 0.8882 to 0.8928 (+0.0046 ± 0.0006, 132 of 192 glyphs better;
hanzi -0.0005, other +0.004, invented +0.010). On 64 of its training glyphs (teachers 0.935) the student writes 0.887.

## Impact

Better teachers raise the student by a tenth of their own gain, so expert-iteration rounds alone approach the
teachers' IoU slowly.

## Evidence

- `runs/brush_learning/six_axis/rl/heldout/ei_s1.json`, `ei_s1/run.log`.
- Squared error of the student's residual against the teacher label (label units, `PLAN_RESIDUAL_LIMIT`) on the 64
  training glyphs, every step, at the teacher's states (the rollout follows the teacher's rows) and at its own:

  | states | IoU | all steps | contact (plan depth > -0.5 mm) | air (depth <= -5 mm) |
  |---|---|---|---|---|
  | teacher's | 0.9355 | 0.019 | 0.030 | 0.008 |
  | student's | 0.8868 | 0.050 | 0.057 | 0.051 |

  The refinement itself (refined minus student rows) is 0.044 on contact steps, smaller than the student's error at
  its own states.
- Fine-tuning with on-policy rollouts dominating the buffer (256 glyphs every 400 iterations, same teachers,
  `ei_s1_dagger`): error at the student's own states 0.057 -> 0.043 on contact steps and 0.051 -> 0.032 in the air
  (teacher's states 0.033 / 0.017); the 64 glyphs 0.887 -> 0.897; held-out 0.8928 -> 0.8975 (+0.0047 ± 0.0005, 153 of
  192 better; `heldout/ei_s1_dagger.json`); evaluation sets 0.902 / 0.913 / 0.888 -> 0.912 / 0.921 / 0.889.
- Knots every 4 / 8 / 16 rows for the refinement of the same 64 student rows: 0.887 -> 0.931 / 0.922 / 0.914.
- Noise of 0.2 `PLAN_RESIDUAL_LIMIT` on the executed teacher steps of the replays (`teacher_noise`, otherwise as
  `ei_s1_dagger`, `ei_s1_dart`): held-out 0.8986, +0.0011 ± 0.0003 over `ei_s1_dagger` (116 of 192 better).
- Per-stroke teachers as the hanzi labels (`stroke_teachers_h`: 527 training hanzi from the `ei_s1_dagger` rows, 120
  iterations per stroke; per-stroke IoU 0.873 -> 0.938, whole-glyph 0.908 -> 0.950, none worse; 2.8 h for the 527 on
  one GPU), otherwise as `ei_s1_dart` (`st_dart`): held-out hanzi per-stroke 0.8750 against 0.8761 (-0.0011 ± 0.0012,
  29 of 64 better; pooled 0.8876 against 0.8874), whole-glyph 0.8980 against 0.8986 (-0.0006 ± 0.0004, 84 of 192
  better; `heldout/st_dart.json`). The hanzi teacher set grew from 504 to 527 glyphs.
- The student's rows (`ei_s1_dart`) refined per stroke at inference (120 iterations, knots every 4 rows): 64
  held-out hanzi per-stroke 0.8761 -> 0.9391 (pooled 0.8874 -> 0.9439), whole-glyph 0.9065 -> 0.9522, none worse,
  10,770 s for the batch of 64 sharing the GPU with the next run (`refine_heldout_h`); 12 evaluation hanzi per-stroke
  0.8899 -> 0.9453 (pooled 0.8936 -> 0.9470), whole-glyph 0.909 -> 0.953, 9,180 s for the 12 (`refine_eval_h`,
  `eval_rows/c2_dart`). The refined rows rescored with `GpuStrokeScore` and `replay_iou` give the same values.

## Hypotheses

- Exposure bias: the observation carries the previous commanded pose, at the teacher's states the actor leans on it,
  and at its own states its errors feed back (the error in the air, where the ink does not matter, grows six-fold).
- Too few on-policy samples: with the 400,000 buffer the DAgger rollouts (10 rounds of 64 glyphs) are about a quarter
  of the samples at the end of training.
- Fitting capacity rather than label quality: teachers better by 0.065 per stroke leave the held-out student
  unchanged.

## Next Experiment

The student trained on the per-stroke optimised rows of the training pool (240 iterations, tau 0.05 -> 0.01 mm, about
0.98 per stroke), with its own rollouts weighted up; measured by held-out per-stroke IoU and by the iterations the
per-stroke optimiser then needs to reach 0.975 (scheme D takes 206 s per glyph from the current student).

# ISSUE-074

Status: open

Area: per-stroke optimisation with CUDA graphs (`ur3_draw/brush_learning/stroke_iteration_graph.py`,
`scripts/brush_learning_stroke_teachers.py`)

## Observation

Each `brush_learning_stroke_teachers.py` process with graph-captured iterations holds 12–17 GB of host memory (RSS),
flat between rounds: 64 held-out hanzi with the training pool 17.0 GB, 12 evaluation hanzi 15.2 GB, 20 other-script
and invented glyphs 12.0 GB (peak 14.9 GB).

## Impact

Three runs at once take 45 of the machine's 60 GB, leave about 4 GB available and put the other users' processes and
the session at risk of the out-of-memory killer; at most two such runs fit beside the usual load.

## Evidence

- `/proc/<pid>/status` VmRSS and VmHWM of the runs `anneal_eval_h`, `anneal_heldout_h`, `anneal_eval_os`, 1 h 38 min
  after the start, in round 4–5, sampled twice a few minutes apart (the same to 0.1%).
- `free -g`: 55 of 60 GB used, 4 GB available; other users 14 GB.

## Hypotheses

- The instantiated graph of one iteration (about 629,000 kernel nodes, `OPT-046`) holds several GB of host-side node
  parameters, and the allocator keeps the pages of earlier captures (one per round, more where windows widen).

## Next Experiment

RSS of a one-glyph run before the first capture, after it, and after each recapture; the same run without graphs
(the `StrokeOptimiser` of `c6cdbc0`).

# ISSUE-075

Status: open

Area: stroke outlines of skeleton glyphs (`ur3_draw/brush_learning/skeleton_glyph.py`, `stroke_score.py`
`stroke_targets`)

## Observation

A skeleton glyph's stroke outline is the longest contour of the stroke's region, so it covers the counters the region
encloses: on LXGW WenKai & the union of the stroke outlines is 13,544 px against the glyph's 11,525 (IoU 0.851); the
invented glyphs 0, 2, 4 0.980 / 0.984 / 0.987; every other evaluation glyph at least 0.997. Skeleton glyphs also split
into many strokes under 100 px (79 of 148 other-script strokes, 68 of 126 invented).

## Impact

Rows optimised per stroke fill the counter: & reaches 0.987 per stroke and 0.843 whole-glyph, below the student's
0.937. The per-stroke score of skeleton glyphs averages only the strokes of at least 100 px.

## Evidence

- `runs/brush_learning/six_axis/rl/stroke_iou/eval/stroke_iou.json` (`lxgw_wenkai:&`, variants `A`, `ES:student`,
  `ES:k2_anneal`); `runs/brush_learning/six_axis/schemes_stroke_opt/schemes_other.png` (the filled upper loop).
- Union of `stroke_targets` against `PlannedGlyph.target` for the 32 evaluation glyphs (2026-11-28).

## Hypotheses

- Outlines from the stroke region minus the glyph's holes (the region intersected with the target) partition the
  target; the short strokes are skeleton branches between junctions.

## Next Experiment

Stroke outlines intersected with the glyph target; the union against the target on the 20 skeleton glyphs and the
per-stroke optimisation of & with them.

# ISSUE-077

Status: open

Area: paper localization (`ur3_draw/runtime/paper_locator.py`, `ur3_draw/runtime/paper_view.py`)

## Observation

`cam_high`'s pose error along x grows with the paper's thickness, also when the locator uses the right paper top:
0.21 mm at the nominal 0.5 mm, 0.49 mm at 1.0 mm and 0.75 mm at 1.5 mm. From 2.0 mm thick paper the corner residual
exceeds 1 mm and the wrist camera locates the paper instead, with 0.21 mm of error (`docs/brush_pipeline.md` → Paper
height).

## Impact

After the paper height is calibrated, a 1.5 mm thick paper is written 0.5 mm off its place: IoU 0.797 against the
reference run, 0.970 after the shift. The sensed student on the sheet (1.5 mm thick paper) writes 孩 0.75 mm off its
place: IoU 0.704 against the target, 0.771 after the shift (`docs/brush_pipeline.md` → Sensed student on the sheet).

## Evidence

`runs/brush_pipeline/height_calibration/grid/summary.json` (refined pose errors);
`runs/brush_pipeline/height_calibration/write_compare.json`.

## Hypotheses

- The paper's side face towards `cam_high` joins the paper's component, so the near corners lie on the face's bottom
  edge. That edge is one thickness lower than the paper top and is projected as if it lay on the top.
- The simulation thickens the paper itself (`Workcell.paper_offset`); a felt pad of another colour under thin paper
  would not add to the face.

- The camera calibration at the start of the run takes the bias into `cam_high`'s fitted pose. Its PnP matches the
  detected corners to the corners the wrist camera measured. With 1.5 mm thick paper the calibrated run locates the
  paper at (+0.22, +0.09) mm and writes 孩 at 0.742 (`docs/brush_pipeline.md` → Camera calibration).

## Next Experiment

- The calibrated `cam_high` at other thicknesses (0.5–2.5 mm) and with the paper moved after the calibration, which
  re-runs only the paper survey.
- Without the camera calibration: with the calibrated paper top and the fixed table height the thickness is known.
  Move the near corners by the face's projection, or meet their rays with the table plane.

# ISSUE-078

Status: open

Area: brush-model mismatch (`ur3_draw/brush_learning/brush_mismatch.py`, `twin_rollout.py`, `docs/brush_learning.md`
→ Alignment, Brush identification)

## Observation

With a world brush whose ten footprint parameters are off by up to 5 / 10 / 20 %, four draws each, the privileged
student on the world's own state and ink (oracle) falls from 0.8956 to 0.8901 / 0.8781 / 0.8446. At 20 % the draws
range from 0.787 to 0.887.

The brush identified from the calibration pattern closes the other gaps (`docs/brush_learning.md` → Brush
identification): the twin and fused routes come within 0.0004 of the oracle, and scheme D's rows optimised on the
identified brush recover 0.982 / 0.970 on the worst 10 % and 20 % draws (nominal rows 0.907 / 0.831). The oracle's
own loss remains.

## Impact

A real brush 10–20 % off the model costs the student 0.02–0.05 even with exact inputs.

## Evidence

`runs/brush_learning/six_axis/alignment/full_{nominal,brush_1,brush_2}.json`,
`runs/brush_learning/six_axis/identify/twin_identified.json`.

## Hypotheses

- The student's residual is fitted to the nominal brush; `k_width`, `k_lag`, `lag_touch` and `k_tip` change its
  ink most (`identify/matter.json`).

## Next Experiment

- Train the privileged student with a fresh `BrushMismatch` draw per collected glyph, with and without the
  identified factors as input, and evaluate on the held-out draws (plan.md Phase 16).

# ISSUE-079

Status: open

Area: camera-corrected twin (`ur3_draw/brush_learning/fused_ink_map.py`, `brush_mismatch.py` → `mounted_geometry`)

## Observation

The fused map (the twin's ink with the camera's readings over it) loses IoU when the wrist camera's mount is off its
calibration. It loses more than the sensed student does:
- fused: 0.8955 → 0.8869 at 0.5 mm / 0.25°, and → 0.8784 at 1 mm / 0.5°;
- sensed: 0.8839 → 0.8820 and → 0.8781.

In the combined condition (10 % brush mismatch, 0.1 mm deeper, mount 0.5 mm / 0.25°), the fused map writes below
the twin alone in three of four draws: 0.8722 against 0.8774 on average.

## Impact

With an uncalibrated mount, the camera's corrections can cost more than the twin's own errors. The fused route's gain
over the twin, 0.0016 at 10 % mismatch, is below a 0.5 mm mount error's cost.

## Evidence

`runs/brush_learning/six_axis/alignment/full_{mount,combined}.json`; `docs/brush_learning.md` → Alignment.

## Hypotheses

- Misregistered readings overwrite the twin's correct cells along the stroke edges, both with false ink and with
  holes.
- The sensed student was trained with the camera's noise and weighs its patches less.

## Next Experiment

- The registration error of the readings against the exact ink per mount error: the share of cells changed by a
  reading that the twin had right.
- Hand-eye calibration of the wrist camera at the start of the calibration session (plan Phase 17): the paper's
  plane and corners in the depth and colour images at several arm poses, refined by the calibration pattern's
  strokes. Measure the mount error left after it.
# ISSUE-081

Status: open

Area: sensed student on the arm (`ur3_draw/brush_pipeline/sheet_student.py`, `docs/brush_pipeline.md` → Sensed
student on the sheet)

## Observation

On the sheet the sensed student writes 孩 at IoU 0.771 once the localization offset is removed, against 0.872 for
the same student and glyph in the GPU rollout. The strokes are thinner: the ink covers 0.855 of the target's area.
On the nominal paper (`scripts/brush_learning_arm_policy.py`, 月我光, the small students) both students lose about
0.05 on the arm: sensed 0.846 against 0.893 in the GPU rollout, privileged 0.851 against 0.899.

## Impact

The student without privileged inputs loses about 0.10 IoU between the GPU rollout and the arm, beyond the
localization error.

## Evidence

`runs/brush_pipeline/sensed_glyph/孩/summary.json`, `glyph.png`; `runs/brush_learning/six_axis/sensed/arm_small.json`.

## Hypotheses

- The servos lag the commanded rows: the GPU rollout assumes ideal tracking, the anchor "actual" adds each action to
  the lagging tip, and the pressed rows come out shallower. The privileged student losing as much on the arm as the
  sensed one points to the arm rather than the sensing.
- The rendered wrist image differs from the GPU camera model the student was trained on (`GpuWristView`).

## Next Experiment

Write 孩 on the same sheet with the privileged student on the arm's state and exact ink, and the plan rows open loop:
the gap of each against its GPU value separates tracking from sensing. Log the commanded and achieved depth per row.

# ISSUE-082

Status: open

Area: Isaac Sim renderer (`ur3_draw/isaac_render/render_views.py`, `docs/isaac_rendering.md`)

## Observation

The first Isaac image after the arm moves keeps a residue of the earlier state. Of 921,600 wrist pixels, 2,553–9,181
differ by more than 10 levels from a second image of the same state, against 775–1,722 between the second and a
third (the renderer's frame-to-frame noise). With 3 steps per image instead of 2: 1,732–4,207 against 238–909, at
about 1.3 times the time per image. With the materials, area lights, hair and ink of Phase 23 (sensor noise off):
1,343–6,437 against 419–1,316. With the sensor noise on, these counts measure the noise.

## Impact

Every closed-loop wrist image of the sheet run is the first image after a move, so the student and the readers see
part of the previous pose. With it, the readers on Isaac Sim's images match those on MuJoCo's after Phase 24's
repairs (calibrated run of 武: paper top error −0.04 mm against +0.15 mm, wrist ink map IoU 0.927 against 0.919,
`docs/isaac_rendering.md` → Pipeline on Isaac images); the residue's own share of the remaining differences is not
separated.

## Evidence

`runs/isaac_render/check/check.json`, `runs/isaac_render/check_steps3/check.json`,
`runs/isaac_render/realism/check_no_noise/check.json` → `pose_change`.

## Hypotheses

- The real-time path tracer's temporal accumulation (denoiser, DLSS) carries history across the pose change; the
  annotator's one-step lag means the image read after 2 steps is the first frame rendered at the new pose.

## Next Experiment

Per setting, the pose-change residue and the time per image: 2 and 3 steps; the anti-aliasing off or DLAA
(`/rtx/post/aa/op`); the render mode `RaytracedLighting`. Then the wrist readings (height ladder, ink map) with the
cheapest setting at the noise floor.

# ISSUE-084

Status: open

Area: Isaac Sim renderer, display ink (`ur3_draw/isaac_render/ink_appearance.py`), height ladder on Isaac images
(`docs/isaac_rendering.md` → Pipeline on Isaac images)

## Observation

On Isaac Sim's images the height ladder's reading depends on how many images are requested while the lines are drawn.
Calibrated run of 武 (`scripts/isaac_perception_check.py`, both Phase 24 repairs):
- no images during drawing: paper top error −0.04 mm, glyph IoU 0.897;
- `cam_high` and wrist images at 360 × 640 every two rows (the sheet run's video frames): −0.48 mm, 0.830;
- the same frames at the survey sizes (1080 × 1920, 720 × 1280): −0.31 mm, 0.856.
The inspection images show the lines lighter and narrower with the frames. The sheet runs of `brush_sheet_student.py`
(video frames every two rows) give −0.49 mm (scheme D's rows) and −0.54 mm (sensed student). On MuJoCo's images the
ladder reads +0.15 mm with or without the frames.

## Impact

With video frames on Isaac's images the ladder puts the paper top about 0.5 mm low and the brush presses that much
deeper: the deck's run of 武 gives 0.829 on Isaac's images against 0.887 on MuJoCo's.

## Evidence

`runs/isaac_render/perception/isaac_after/`, `isaac_after_video/`, `isaac_after_survey_frames/`,
`sheet_rows_isaac/`, `sheet_student_isaac/`, `sheet_student_mujoco/` (`summary.json`, `ladder_<k>.png`).
`runs/isaac_render/perception/cadence_test/two_lines.png`: two lines 2.5 mm deep in one wrist image, one drawn with
no image requests and one with the video frames every two rows; the second is lighter (darkest encoded grey 0.137
against 0.039). `InkAppearance` replayed offline on MuJoCo states of one line (2026-12-04, not kept): settling every two rows against
once at the end gives a mean density 0.963 against 1.0 and an opacity area 4.72 against 4.90 mm, smaller than the
images' difference.

## Hypotheses

- The display ink's density is set from the brush state at each request (`InkAppearance.settle`): with no request
  while a line is drawn it keeps the full density, with requests it fades with speed and press, and the streaks and
  the density blur thin its edges.
- The render product's switches to the 360 × 640 size, which DLSS upscales, add a temporal blend of the low-resolution
  frames into the next survey image.

## Next Experiment

Per request cadence (none, every two rows at the survey sizes, at the video sizes): the server's display texture
across one ladder line (opacity profile, width at half opacity) and the wrist image's profile of the same line; then
the ladder with the density fade off (`speed_fade`, `press_fade` 0) at the video cadence.


# ISSUE-085

Status: open

Area: agent-written glyph designs on the sheet (`docs/mask_writer.md` → Agent-written designs,
`docs/brush_pipeline.md` → Stroke-model glyphs on the sheet)

## Observation

On the sheet the agent-written Ma Shan Zheng 永 scores below the registered one although its union is closer to the
font: 0.834 (precision 0.939 / recall 0.883) against 0.896 (0.961 / 0.930); twin 0.923 against 0.951. The twin to
sheet drop is −0.089 and −0.101 for the two agent-written designs, against −0.055 to −0.073 for the registered
Ma Shan Zheng and LXGW WenKai designs.

## Impact

An agent-written design that matches its reference better can still be written less faithfully than a registered
one, and the twin's ranking does not carry over to the sheet margin for margin.

## Evidence

`runs/brush_sheet/yong_agent/run/summary.json`, `run/old_vs_agent_arm.png` (registered and agent-written Ma Shan
Zheng and Zhi Mang Xing 永 on the sheet), `design/<glyph>/strokes_view.png`, `design_history/net/eval.json`.
The agent's outlines are polygons of 12–39 straight segments; the registered outlines are the font's curves.

## Hypotheses

- The straight-segment outlines and blunt stroke ends differ from the curved font strokes `smp3c` was trained on, and
  the knots it returns sit closer to the region's edge, where servo lag at stretch 2 removes ink first.
- The agent-written strokes are on average narrower in the regions the brush passes once (hairline 提, hook tips),
  where a lag of a fraction of a millimetre is a larger share of the width.

## Next Experiment

Per stroke on the sheet (each stroke's ink cut from the sheet raster by its region): sheet IoU against the twin's
stroke-alone IoU for the registered and the agent-written Ma Shan Zheng 永; the same with the agent's outlines
rewritten with curves (`Q` / `C` segments) at the same coordinates.

# ISSUE-086

Status: open

Area: agent-written glyph designs (`docs/mask_writer.md` → Zhi Mang Xing, six glyphs, with an independent review)

## Observation

The independent review found real split errors in four of six 行书 designs, and the revisions it led to (strokes
merged where the ink is unbroken) left the ink against the reference unchanged or lower: mean 0.896 → 0.892, 永
0.819 → 0.802. The merged 永 stroke (横撇 + 提 + 撇捺, three sharp turns) is written to 0.848 alone.

## Impact

No measured quantity tells a correct split from a wrong one: IoU rewards splits that are easy to write, not splits
that follow the brush. Longer merged strokes may be written less well, which pushes designs away from the brush's
real motion.

## Evidence

`runs/brush_sheet/xing6/compare/ref_ink.json`, `design/永/strokes_view.png`, `design_history/永_v2` (4 strokes) and
`永_v3` (3 strokes), the reviewer's findings summarised in `docs/mask_writer.md`.

## Hypotheses

- The network's fixed 32 knots a stroke spread over a longer, multi-turn stroke resolve each turn less finely.
- Long multi-turn strokes are rare in the training data (xing 1,648 of 58,107 strokes).

## Next Experiment

Per-stroke IoU alone against median length and turn count over the agent-written designs; the merged 永 stroke
written with its two halves' knots joined (64 knots) against 32; a split-agreement measure between independent
reviewers as the split's own score.

# ISSUE-087

Status: Open
Area: glyph design tools

## Observation

`scripts/glyph_design.py preview DIR` rewrites the stroke SVGs of the design it previews: `Q` / `C` curves in the
outline come back sampled into many `L` points. Two designer agents of `runs/brush_sheet/xing6/redo/` (永, and earlier
龟) ran the preview on a scratch copy to keep their hand-written SVGs (永's third stroke would exceed 80 points).

## Evidence

- Report of the 永 designer, `runs/brush_sheet/xing6/redo/design/永/notes.md`; its SVGs hold 36, 71 and 80 points.
- The preview and SVG modification times of every redo design are equal (the preview writes the SVGs).

## Hypotheses

- The preview loads the design through `GlyphDesign` and saves it back as part of rendering.

## Next Experiments

- Preview a design with a `Q` segment and diff the SVG before and after; make the preview read-only.

