# OPT-001

Status: proposed

Area: UR3 batch generation (Phase 7)

## Observation

The LeRobot export of the 132 UR3 SVG episodes took 437.6 s in one process (about 343 rows/s), against 158.2 s for
the generation with 9 workers.

## Opportunity

Export one category while the next category is generated.

## Expected Mechanism

Hypothesis: the export is single-process and CPU-bound, and it uses no GPU, so it can run beside the generation
workers within the CPU and GPU budgets.

## Required Evidence

Wall time of a batch with and without the overlap, and the per-worker generation throughput during the overlap.

## Promotion Condition

A batch wall time dominated by the export.

# OPT-004

Status: proposed

Area: brush canonical output

## Observation

`arrays/paper_mask` is stored uncompressed by BURGER's canonical writer: 1.0 MB per episode, for a 1188 × 840 uint8
mask.

In the Phase 5 batch, images excluded, the mask is 69 % of an episode's bytes. Encodings measured on the stored masks:

| Encoding | Bytes per mask |
|---|---|
| raw | 997,920 |
| bit-packed | 124,740 |
| lzf | 22,658 |
| gzip | 8,003 |
| bit-packed + gzip | 3,758 |

The write-time cost is not measured.

## Opportunity

Store the mask bit-packed or with HDF5 compression.

## Expected Mechanism

Hypothesis: the mask is binary and mostly empty, so bit-packing alone gives 8× and compression a further large factor.

## Required Evidence

Bytes per episode and write time with each storage option, on a glyph batch.

## Promotion Condition

Brush batches where `paper_mask` dominates storage once images are excluded.

# OPT-005

Status: proposed

Area: brush rendering

## Observation

Each texture change uploads the whole 1024 × 1024 texture to both camera contexts: 0.80–1.35 ms per upload. A step
changes only the footprint's neighbourhood.

## Opportunity

Upload only the changed sub-rectangle (`glTexSubImage2D`) through the GL texture ids held in `MjrContext`.

## Expected Mechanism

Hypothesis: the upload cost scales with the uploaded area, which is under 1 % of the texture per step.

## Required Evidence

Upload time per step and rendered images identical to a full upload.

## Promotion Condition

Upload time is a measurable share of the brush step time on an idle GPU (ISSUE-011).

# OPT-006

Status: proposed

Area: brush visuals

## Observation

The tuft visual shortens and widens with press depth but stays straight.

## Opportunity

Bend the tuft visual along the bristle direction.

## Expected Mechanism

Hypothesis: a bent tuft brings the camera view of the brush closer to a real pressed brush.

## Required Evidence

Frames of both cameras with and without bending.

## Promotion Condition

Camera realism of the brush becomes a goal.

# OPT-007

Status: proposed

Area: glyph sources

## Observation

- AnimCJK at `c63765b1`, under the Arphic licence, has stroke data in the same Kai style for:
  - traditional Chinese (1,839 characters);
  - Japanese (7,343);
  - Korean.
- KanjiVG (CC BY-SA 3.0) has stroke centrelines with stroke types for Japanese.
- Two Google Fonts brush fonts, Long Cang and Liu Jian Mao Cao, were not tested.
- The registration cache of plan Phase 5 saves 0.35–0.37 s per character, about 7 % of GPU-worker time when the
  cache is cold.

## Opportunity

- Add the AnimCJK and KanjiVG sources and more brush fonts.
- Fill the registration cache on the CPU before a GPU batch starts.

## Expected Mechanism

Hypothesis: the extra sources add stroke orders that the PRC template does not cover, and a pre-filled cache removes
registration from GPU-worker time.

## Required Evidence

- Coverage, licence and registration quality of each added source.
- Batch wall time with a pre-filled cache.

## Promotion Condition

A need for non-PRC stroke orders, more styles, or repeated large batches.

# OPT-008

Status: proposed

Area: brush footprint model

## Observation

The kinematic footprint centres the belly on the handle axis. The MuJoCo flex tuft's footprint lies 2.5–8.2 mm
behind the axis, and its tail grows less than linearly with depth. Fitted to flex_qs, the lead residual stays at
7.6 mm RMS while the width residual drops to 0.47 mm. Real-brush measurements also put the contact behind the
handle with a lag growing with depth (`docs/brush_reference_evidence.md`, ISSUE-032).

## Opportunity

- Add a footprint offset behind the axis and a tail that saturates with depth.
- Calibrate against real brush strokes on the rig at known depths and headings.

## Expected Mechanism

Hypothesis: the offset and the saturating tail capture how a pressed tuft trails the handle.

## Required Evidence

Lead, tail and width residuals against a converged physical tuft or real strokes.

## Promotion Condition

A converged physical tuft (ISSUE-017) or real brush measurements are available.

# OPT-009

Status: proposed

Area: simulation throughput

## Observation

MuJoCo Warp reproduces MuJoCo CPU on the bristle tuft to 7.4e-7 m with the Newton solver. It runs 30,239
world-steps/s at 256 worlds in 1,034 MiB of GPU memory, against 1,284 steps/s for one CPU process.

In the Phase 5 batch with 8 workers, physics (`mj_step`) is 8 % of a step and camera rendering 57–58 %. Warp
worlds therefore pay only if rendering is batched too. The Newton environment holds MuJoCo Warp and a headless
GPU ray-traced camera (`SensorCamera`, 2.1 ms per 640 × 480 frame) in one process; it loads the arm with its
gripper only from the MuJoCo-written MJCF, imports no MJCF cameras and changes textures only through a private
attribute (`docs/engine_comparison.md`).

## Opportunity

Run the UR3 robot scene in batches of MuJoCo Warp worlds.

## Expected Mechanism

Hypothesis: the same MJCF in Warp batches gives an order of magnitude more episodes per hour on one GPU.
Camera rendering and texture updates stay on the CPU path, so they need their own measurement.

## Required Evidence

- Episodes per hour.
- Determinism across worlds: identical Warp worlds drifted apart by up to 1.1e-4 in raw qpos units.
- Rendering cost.

## Promotion Condition

Batch generation throughput becomes the limit.

# OPT-010

Status: proposed

Area: brush episode metadata

## Observation

Glyph episodes use `TargetSource(kind="svg", path="glyph:<font>:<char>")`, because `TargetSource.kind` allows only
"svg" or "published". Each canonical file holds one language, so the per-character instruction exists only as the
`char` attribute.

## Opportunity

- Add a glyph kind to `TargetSource`.
- Build a per-episode instruction at export.

## Expected Mechanism

Hypothesis: an explicit glyph kind and per-episode instructions make the brush files self-describing.

## Required Evidence

Exported files that carry the instruction per episode, and readers of the canonical files that accept the new kind.

## Promotion Condition

Brush data is exported or shared.

# OPT-011

Status: proposed

Area: glyph batch storage

## Observation

At a 15 cm box, images are 96 % of an episode (40.4 MB per character).

| Set | With images | Without images | Without images, packed mask |
|---|---|---|---|
| Four sources over GB2312 level 1 | 622 GB | 21.8 GB | 7.0 GB |

## Opportunity

Store states and the ink mask, and render the camera images on demand.

## Expected Mechanism

Hypothesis: the episodes are deterministic, so images rendered again from the stored joint states and ink match the
stored images.

## Required Evidence

- Pixel comparison of re-rendered images against stored images.
- Render time per character.

## Promotion Condition

Batches beyond a few thousand characters with images.

# OPT-012

Status: proposed

Area: brush motion

## Observation

At the adopted rise speed (0.5 mm per step), rising from the paper top to the approach height takes 16 rows per
stroke: about 156 of the 895 rows of a GB2312 character, or 17 %.

## Opportunity

Rise at the slow rate only while the brush touches the paper, then faster above it.

## Expected Mechanism

Hypothesis: the ink depends only on rows where the brush touches the paper, so a faster rise above it saves rows
without changing IoU.

## Required Evidence

Rows per character and IoU with the split rise.

## Promotion Condition

Batch time becomes the limit.


# OPT-013

Status: proposed

Area: brush planning (stroke technique)

## Observation

- The planner follows each Make Me a Hanzi median at constant spacing per step and inverts the footprint's swept
  width into press depth. Entry is a vertical plunge with a 2-row dwell at the first median sample, with the bristles
  at the fixed tip-set direction; exit is a vertical rise at the last sample. There is no entry reversal (逆锋 / 藏锋),
  no press at corners (折) or hook roots, no 回锋 and no 出锋 past the median end, and the handle stays vertical.
- Width matching reproduces 提按 and the outline of heads, corner bulges and hook bodies. The literature models
  藏锋 / 露锋 entries and 藏锋 / 露锋 exits only as explicit stage rules; no published method models 转 versus 折 or
  the hook sequence as primitives (`docs/brush_technique_sources.md`).
- cnchar tags 6,807 of the 6,811 characters it shares with Make Me a Hanzi with a stroke-type sequence of matching
  length; 5 of its codes each merge two types, and at least 19 characters order 横 and 竖 differently
  (`docs/brush_technique_sources.md`).

## Opportunity

Plan each stroke from its type as a sequence of technique primitives:
- tag every Make Me a Hanzi stroke with a stroke type from cnchar, accepted only where the stroke count matches and
  the median geometry agrees (direction per simple type, corner count equal to cnchar's fold count);
- split the median at the corners named by the type (折, 弯, 钩);
- primitives with a path offset, depth profile, speed / dwell profile and bristle-direction target: 露锋 and 藏锋
  entry, body (the current width inversion), 折 corner (slow down, lift slightly, reset the bristle direction, press
  and dwell), 转 corner (no lift, speed falls with curvature), hook (press and dwell at the root, short back-move,
  fast flick with depth to 0), 出锋 exit (continue past the median end to the outline tip while lifting), 回锋 exit
  (press, dwell, move back along the stroke while lifting);
- choose entry and exit per stroke from the registered font outline: a tip tapering beyond the median end → 出锋, a
  blunt end → 回锋, a head wider than the body → 藏锋 entry.

## Expected Mechanism

Hypothesis: these techniques are motion facts that a static outline does not determine, so explicit primitives
produce the head, corner and tip shapes that width matching along the median leaves out, and extending the motion
past the median end raises recall at stroke ends (ISSUE-020).

## Required Evidence

- Type-tagging coverage and rejects on the 9,574 characters.
- Per primitive and per glyph source: IoU and recall within 8 mm of stroke ends, head and tail width profiles, the
  start–end similarity metric of Wang & Min 2021, and whole-glyph IoU against the current planner, under ideal
  tracking and on the arm.

## Promotion Condition

Stroke ends and corners become the main remaining error, or the brush output must show recognisable 笔锋 and 顿挫.

# OPT-014

Status: proposed

Area: brush footprint calibration data

## Observation

No public dataset records brush pressure, tilt or rotation and speed of real brush writing, or labels technique
(`docs/brush_technique_sources.md`). The nearest sources are request-only: CCD-BSM robot-written strokes (signed
agreement), BCSS brush stroke masks (100 public images, full set by email), and the IJCAI-18 brush videos (4 of 1,540
public). Published rigs measure brush dynamics with an IMU on the brush head and a force sensor (CalliSense), or film
the brush–paper contact from below a glass plate (Behavioral Sciences 2025; a robot platform at IROS 2006). The
public samples hold no commanded trajectory paired with its ink: CCD-BSM shows 10 single pressed footprints without
depth, BCSS 100 finished characters, the IJCAI-18 videos 4 human-written characters without 折 or 钩 strokes
(`docs/brush_reference_evidence.md`).

## Opportunity

- Request CCD-BSM and BCSS for footprint and stroke-end shapes.
- Measure the footprint directly: a robot writes strokes at known depth, speed and heading over a glass plate
  filmed from below, giving a depth × speed × heading → footprint table.

## Expected Mechanism

Hypothesis: real footprints and stroke ends constrain the footprint offset and tail (OPT-008) and the entry and exit
primitives (OPT-013) in a way that no simulated tuft does (ISSUE-017).

## Required Evidence

Footprint width, tail and lead against depth and heading, and stroke-end shapes, from real strokes.

## Promotion Condition

Access to one of the datasets is granted, or a robot with a brush and a camera below the paper is available.

# OPT-015

Status: proposed

Area: dragged footprint model

## Observation

The calibrated dragged footprint places the bristle tip at c + R u, rigidly along the deflection from the contact.
When the handle orbits a planted contact (the contact-path arc at a corner), the tip sweeps round it and leaves the 折
shoulder bump of ISSUE-037. A scratch subclass whose tip is towed by the contact as a second pursuit stage cuts the
probe's 90° arc shoulder from 0.59 to 0.01 W and the outer-side ink from 30.5 to 3.3 mm²
(`runs/brush/model_eval/phase5/tiphold_probe.txt`). LIN20's pen 1 re-aligns its footprint more slowly than a single
pursuit of the lag.

## Opportunity

Add the towed tip to `DraggedFootprintModel` as an optional parameter with a default that reproduces the current
footprints; recalibrate `k_tip` and the tip's pursuit length with the contact path.

## Expected Mechanism

Hypothesis: a tip that stays on the paper where it was laid, and is dragged by the contact, does not swing round a
planted contact, so corner shoulders and outer-side ink fall to the brush-written values.

## Required Evidence

Probe rows (arc shoulder, outer-side ink, bend disc, re-alignment against LIN20 Fig. 18), then 折 shoulders, hook
bends and whole-glyph IoU at 15 and 7 cm with the contact path, against the calibrated model.

## Promotion Condition

Accepted as a model-revision phase before the corner technique.

# OPT-017

Status: proposed

Area: dragged footprint calibration

## Observation

The Phase 5 calibration ran with plain entries and exits only. The grid prefers `k_tip` 0.7–0.8 (0.8 gains 0.008
IoU at 15 cm with `ends`, at a pressed length / width of 1.30, below CCD-BSM's 1.4); `press_time` 0.9 and 1.2 s differ
by at most 0.011 IoU; the lag parameters change IoU by at most 0.002 under ideal tracking and were run on the arm only
at the chosen values.

## Opportunity

Recalibrate `k_tip` and `press_time` with the entry, exit and corner templates in place, and the lag parameters on
the arm.

## Expected Mechanism

Hypothesis: templates change how long and where the brush presses, which moves the optimum of the press growth and
the tip reach.

## Required Evidence

The Phase 5 grid (`runs/brush/model_eval/phase5/scripts/grid.py`) rerun with the templates; arm runs over `lag_touch`
and `k_lag`.

## Promotion Condition

The entry, exit and corner templates are merged.

# OPT-018

Status: proposed

Area: planning reports (`scripts/report_planning.py`)

## Observation

`report_planning.py` checks a rebuilt plan's row count against the stored episode, but not its planned yaw against
the stored `arrays/yaw_planned`. Twists that are not recorded in the motion settings (the Phase 6 synthetic twist
plans) are replayed without twist by the report, while the arm rebuild uses the stored yaw.

## Opportunity

Compare the rebuilt plan's yaw with `arrays/yaw_planned` and report the difference beside the row-count check.

## Expected Mechanism

Hypothesis: a stored-versus-rebuilt yaw check catches replays that silently drop a twist.

## Required Evidence

The report's yaw difference on twist and zero-twist episodes.

## Promotion Condition

A planner that emits twist (OPT-020) is merged.

# OPT-019

Status: proposed

Area: brush planning motion (`ur3_draw/brush_planning/glyph_planner.py`)

## Observation

`ADOPTED_MOTION` (2 mm sample spacing, 4 cm/s, no depth lead) was chosen on 6–15 cm boxes. At a 25 mm box the
planned press depth is about 1 mm and the arm's depth error (p5 −0.83 mm) thins and breaks strokes: whole-text IoU
0.596 against 0.845 ideal. With 0.5 mm spacing and a depth lead of 1 row the arm reaches 0.841 against 0.886
(`docs/ur3_brush.md` → Small text).

## Opportunity

Choose the sample spacing and the depth lead from the em box size or the planned depth, and let
`scripts/write_glyphs.py` lay out several characters in one episode as `write_poem.py` does.

## Expected Mechanism

Hypothesis: the arm's depth and tip errors are roughly constant in millimetres, so the motion must slow down as the
strokes get thinner; a size-dependent motion keeps the arm-to-ideal IoU gap near the 7 cm value at every size.

## Required Evidence

Arm-to-ideal IoU gap over em sizes 25, 40, 70 and 150 mm at two or three spacings and depth leads.

## Promotion Condition

Small or multi-character text becomes a target of the plan.

# OPT-020

Status: proposed

Area: brush technique on the dragged model (`ur3_draw/brush_planning/`)

## Observation

The calibrated dragged model, the contact path and the handle twist are in place (`docs/ur3_brush.md` → Contact path,
Revised and calibrated dragged model, Handle twist). Entries still start behind the handle and give pointed heads
(ISSUE-033, ISSUE-036); 折 corners keep a shoulder bump (ISSUE-037); a twist by the turn angle paints lobes or leaves
the path (ISSUE-038). The planner has no corner or hook technique; stroke types and limb segmentation
(`glyph_sources/stroke_types.py`, `limb_segmentation.py`) do not feed it.

## Opportunity

Technique templates for the dragged model, taken from the human-writing evidence
(`docs/brush_reference_evidence.md`):
- entry and exit: `DraggedTechniqueSettings` and `StrokeTechniquePlanner.plan_dragged` in `stroke_technique.py`
  (逆锋 approach, entry press, 调锋 twist ramped at most 7.2° per row, horizontal stop-press-return, 出锋 taper,
  捺 build-up);
- 折, 转 and hooks at the limb boundaries of typed strokes: `CornerTechniquePlanner` in a new
  `corner_technique.py` (fold press, orbit of the handle about the planted tip, twist only where it keeps the tip in
  the stroke; 转 without a stop; hook press, back-move and flick).

The interfaces and flow are designed in the completed plan (`git show 6349f80:plan.md`).

## Expected Mechanism

Hypothesis: templates taken from the written evidence, applied per stroke type on a footprint model that responds to
pressing in place, back-moves and twist, bring end, corner and hook shapes to the brush-written statistics without
lowering whole-glyph IoU.

## Required Evidence

- Per-stroke plots of handle xy, contact xy, depth and yaw against row per entry, exit, corner and hook kind.
- Ideal tracking, 50 characters × 4 sources at 15 cm, a grid over the template timings and lengths: end-disc overlap
  per end kind, 折 outer-corner and hook-bend ratios against the glyph targets and the brush-written statistics,
  whole-glyph overlap; corner templates with and without twist.
- Arm, 20 characters × 4 sources at 7 cm for the chosen defaults.

## Promotion Condition

Brush technique becomes a target again. OPT-015 (towed tip) and OPT-017 (recalibration) precede or accompany the
corner templates.

# OPT-021

Status: proposed

Area: brush model and planner comparison (`scripts/report_planning.py`, `docs/ur3_brush.md`)

## Observation

The kinematic and dragged models have been compared on 50 characters × 4 sources under ideal tracking (7 and 15 cm)
and 20 characters × 4 sources on the arm (7 cm) (`docs/ur3_brush.md` → Revised and calibrated dragged model). There
is no comparison on the 300-character and 60-character sets, at 15 cm on the arm, or with the full technique.

## Opportunity

A measured comparison of the kinematic model (`none`, `ends`) against the dragged model with the existing and the
contact-path planner: 300 GB2312 level-1 characters (`runs/brush/technique_eval/phase5/chars300_seed0.txt`) × 4 sources ×
7 and 15 cm under ideal tracking, 60 characters (`chars60_arm.txt`) on the arm at both sizes; arm videos of 永, 口,
心 and 我.

## Expected Mechanism

Hypothesis: the dragged model with the contact path keeps its whole-glyph IoU lead over the kinematic model (0.002–0.038
on the smaller sets) on the larger sets and on the arm at 15 cm.

## Required Evidence

Per source and box: whole-glyph and end-disc overlap, shape ratios against the glyph targets and the brush-written
statistics, steps per character, tracking errors; sensitivity to `k_lag` and `press_ratio` on a subset; contact
sheets; videos with rebuilt ink equal to the stored paper mask.

## Promotion Condition

The batch generator's default brush is to be chosen, or OPT-020 is merged.


# OPT-022

Status: proposed

Area: pencil runtime (`ur3_draw/runtime/pencil_ink.py`)

## Observation

The pencil scene's paper texture is 2048 × 2048 texels (raster 2376 × 1680 at 8000 px/m). One upload into both camera
contexts takes 2.65 ms, and a pencil arm step takes 3.12–3.15 ms against the brush's 1.88 ms on the same rows
(`docs/ur3_pencil.md`).

## Opportunity

Upload only the changed texel rectangle (`mjr_uploadTexture` has no sub-rectangle form, so through the GL context
directly), or render the paper texture at the cameras' resolution while the graphite canvas keeps 8000 px/m.

## Expected Mechanism

Hypothesis: the cameras (320 px wide) cannot resolve 0.125 mm, so a smaller texture leaves the images unchanged at
camera resolution and removes most of the upload time.

## Required Evidence

Step time and camera images (pixel differences) with the full and the reduced texture on one hatch episode.

## Promotion Condition

Pencil batch generation becomes throughput-bound.

# OPT-023

Status: proposed

Area: sketch planning motion (`ur3_draw/sketch_planning/`, arm controller)

## Observation

Rows are control steps at 20 Hz, so arm time is rows / 20. The loop planner draws at 2 mm per row (4 cm/s): against
1 mm per row its subject sketches need 24–28 % fewer rows, with the tip error up 0.4–0.5 mm, ink coverage down 0.06
and the drawing 4–7 % lighter; at 4 mm per row the lines wave (tip error p95 4.6–5.9 mm) and a 2 mm plunge and rise
presses about 1 mm shallow at stroke ends (`docs/sketch_planning.md` → Loop planner → Arm speed). The level planner
lost coverage the same way at 2 mm per row (`docs/sketch_level_planner.md` → Episode measurements → Arm).

## Opportunity

Tighter tracking of the tool tip at speed (controller gains, a lead on xy as on z, or rows that slow down near
stroke ends), so that 4 mm per row draws as 1 mm per row does. The pieces of one straight hatch line are already one
stroke; joining different lines into zigzag strokes is not pursued.

## Expected Mechanism

Hypothesis: the lag is the controller following targets that move 2–4 mm per step; a velocity feed-forward or an xy
lead of one row removes most of the tip error and the lost coverage.

## Required Evidence

Tip error, ink coverage and arm − replay darkness at 2 and 4 mm per row with the tracking change, on still_life_012
and camera.

## Promotion Condition

Arm time or episode length limits the sketch task.

# OPT-024

Status: proposed

Area: budgeted stroke optimisation (`ur3_draw/sketch_planning/stroke_optimizer.py`)

## Observation

One optimisation at 450 strokes takes about 39 s on one core, 41 % of it in Gaussian blurs; optimised plans keep the
planner's stroke order and need about 11 % more air rows; free-direction strokes scored better in a 3-target trial
(MAE 0.058, r 0.971 at 450) but turned by up to 62° into string art (`docs/sketch_level_planner.md` → Stroke optimiser).

## Opportunity

FFT-based blurs in the optimiser, re-ordering strokes after optimisation, and free directions as an alternative line
style.

## Expected Mechanism

Hypothesis: FFT blurs cut the step time by a third; re-ordering removes the extra travel.

## Required Evidence

Step time and loss with FFT blurs; air rows after re-ordering; raw crops of free-direction plans.

## Promotion Condition

Batch generation of optimised sketches, or a request for a freer line style.

# OPT-025

Status: proposed

Area: pencil sketch episodes (`scripts/write_sketches.py`)

## Observation

A whole-copy episode at the defaults is about 21k rows, 0.85–1.06 GB and 91–146 s on the arm; the two camera
streams are 98.6 % of the bytes of still_life_012 (about 47 KB per row) and the episode holds them in memory
(7.9–9.9 GiB peak RSS).

## Opportunity

Smaller camera streams for sketch episodes: compressed storage, lower resolution or a lower camera rate than the
control rate.

## Expected Mechanism

Hypothesis: camera streams set the disk and memory cost of batch generation, so shrinking them cuts both by about the
same factor without changing the arm or the tone.

## Required Evidence

File size, peak RSS and write time with each storage choice on one whole copy; pixel differences of the stored
camera images.

## Promotion Condition

Batch generation of many sketch episodes.

# OPT-026

Status: proposed

Area: runtime rendering (`ur3_draw/runtime/camera_renderer.py`, `ur3_draw/scene/sheet_spec.py`)

## Observation

A cProfile of 2,167 rows of a pencil episode (`runs/sketch/profile/arm60.prof`) spends 4.97 s of the 9.43 s episode
loop in `mjr_uploadTexture` (3,170 calls): `CameraRenderer` keeps one OpenGL context per camera, so every pen-down
step uploads the paper texture twice, and the texture is 2,048 × 2,048 texels (12.6 MB with mipmaps). Rendering takes
2.2 s, `mj_step` 0.99 s, `PencilInk.update` 0.60 s.

## Opportunity

- One shared OpenGL context and `MjrContext` for all cameras of a `CameraRenderer` (one upload per step), each camera
  with its own scene, camera and viewport;
- a display factor for the paper texture (texture side = raster side / factor, power of two).

## Expected Mechanism

Hypothesis: the shared context halves the upload time with bitwise-equal images (about 1.4× faster loop); a factor of
2–4 cuts the remaining upload 4–16× (about 2× faster loop in total) with small changes to the camera images and none to
`paper_tone` / `paper_mask`.

## Required Evidence

Bitwise comparison of camera frames for the shared context; rows/s; per-pixel image differences (mean, p99, wrist
crops) per factor for pencil and brush.

## Promotion Condition

The data-generation speed matters enough to accept the change, and for the factor, small changes to the camera images.


# OPT-027

Status: proposed

Area: sketch stroke order (`ur3_draw/sketch_planning/loop_planner.py`)

## Observation

The loop planner draws the contours, then its steps coarse to fine, each step in nearest-neighbour order
(`docs/sketch_planning.md` → Loop planner). Drawing manuals start the shading at the boundary between light and shadow
(the terminator) and build the dark side outwards from it (`Research` survey robot-painting-reproduction §2.5).

## Opportunity

Order each step's strokes from the terminator outwards (by the goal's distance to the light–shadow boundary) and draw
the terminator lines before the hatching.

## Expected Mechanism

Hypothesis: the final drawing does not change; the intermediate drawings read as a hand sketch earlier, which matters
for videos of the drawing process.

## Required Evidence

Identical final replay (0 differing pixels) with the new order; travel rows and arm time; frames of the video at 25 /
50 / 75 % of the rows.

## Promotion Condition

Intermediate drawings or demonstrations of the drawing process are used.

# OPT-028

Status: proposed

Area: sketch planning of small features (`ur3_draw/sketch_planning/loop_planner.py`, `contour_lines.py`)

## Observation

Eyes, nostrils and the lips' corners are a few millimetres wide in a 10 cm box. Contours are simplified with a
0.5 mm Ramer–Douglas–Peucker tolerance and shorter than `min_contour_length` are dropped, and the hatching steps
reach 0.6 mm only in the last steps, so small closed features come out as one or two short lines or not at all
(the Vermeer painting's eyes, `runs/sketch/loop/figures/vermeer_eyes_crop.png`). A face-landmark model (MediaPipe
Face Landmarker, 478 points with irises) found the face and both irises on the Vermeer painting.

## Opportunity

Dedicated strokes for small features of a known kind: eyelid lines, iris and pupil from face landmarks, drawn after
the contours; small closed contours kept below `min_contour_length` where a feature lies.

## Expected Mechanism

Hypothesis: a few strokes placed on landmarks make the face read without raising the stroke count noticeably.

## Required Evidence

Crops of the eyes and mouth with and without the feature strokes on the portrait targets; strokes added; landmark
positions against the image.

## Promotion Condition

Portraits become a target class of the sketch task.

# OPT-029

Status: proposed

Area: subject review (`sketch_targets/subject_review.py`, `scripts/segment_subjects.py`)

## Observation

Subject masks are selected from SAM 2 proposals by an agent session that reads numbered overlays and writes
`subject_review.json` (`docs/sketch_targets.md` → Subjects): 8 targets took one review of about 14 minutes, with 22
point prompts for parts the proposals missed.

## Opportunity

A script that sends each overlay to a vision-language model and writes the same review record, for target sets
of hundreds of images.

## Expected Mechanism

Hypothesis: the same record format keeps the planner and the stored masks unchanged; only who fills the record
changes.

## Required Evidence

Agreement of the automated selections with an agent review on the existing 8 targets (mask IoU); a project-scoped
API credential recorded in PROJECT.md.

## Promotion Condition

Target sets larger than a manual or agent review can cover.

# OPT-030

Status: proposed

Area: level planner and stroke optimiser (`ur3_draw/sketch_planning/sketch_planner.py`, `hatching.py`,
`stroke_optimizer.py`, `docs/sketch_level_planner.md`)

## Observation

The level planner and the optimiser are kept working but not developed further; the loop planner uses only their
contours (`ContourLines`), direction zones (`HatchDirections`), the lattice runs of `Hatching` (through
`MaskHatching`), `SketchSettings.default()` for shared settings and the stroke types of `sketch_planner.py`.

## Opportunity

Retire `SketchPlanner`, `StrokeOptimizer` and their record, after moving the shared pieces to modules of their own.

## Expected Mechanism

Hypothesis: about 900 lines of code and 1,100 lines of docs leave the sketch package without changing any loop plan.

## Required Evidence

Loop-planner rows of the test targets identical before and after (`runs/sketch/consolidate/plan_snapshot.py`).

## Promotion Condition

The level planner is no longer needed for comparisons.

# OPT-031

Status: proposed

Area: sketch tone goal (`ur3_draw/sketch_planning/tone_goal.py`)

## Observation

The goal lifts detail twice: the subject's own contrast below 4 mm (factor 1.8) and then the detail step (gain up to
3 where the base is dark, faded above 0.06). Both were chosen on contact sheets of four test targets
(`docs/sketch_planning.md` → Loop planner).

## Opportunity

One detail stage: the subject's contrast with a gain that depends on the base, without the second guided-filter
step.

## Expected Mechanism

Hypothesis: fewer settings with the same sheets; the detail step's work in dark areas is mostly done by the subject
curve's steep slope there.

## Required Evidence

Sheets and darkest-area layers of the test targets with one stage against two.

## Promotion Condition

The tone settings are tuned again or ported to another tool.

# OPT-032

Status: proposed

Area: sketch rows (`ur3_draw/sketch_planning/glide_target_builder.py`)

## Observation

With the holder at 4,000 N/m the arm presses 0.14–0.18 mm shallower than planned in the middle of strokes (in-stroke
median; p5 −0.37 to −0.45 mm), i.e. 0.6–0.7 N less force, and the four test copies are 0.006–0.016 lighter than their
replays (`docs/sketch_planning.md` → Loop planner → Holder stiffness, Arm copies at the defaults). The shortfall is
steady along a stroke, unlike the landing and lift errors.

## Opportunity

Plan each row's depth deeper by the arm's measured steady shortfall, or close the loop on the executed depth.

## Expected Mechanism

Hypothesis: a constant depth offset of about the in-stroke median brings the arm's tone to its replay without more
rows; the stiffer holder's row and joint-travel savings then cost no tone.

## Required Evidence

Arm copies of still_life_012 and camera with and without the offset: in-stroke depth p5 / median, arm − replay,
ink coverage, hop contact (`runs/sketch/consolidate/hop_marks.py`).

## Promotion Condition

The arm copies' tone against their replays matters for a result, or the holder is made stiffer again.

# OPT-033

Status: proposed

Area: brush refinement records (`ur3_draw/brush_planning/stroke_adjustment.py`)

## Observation

The agent rounds write one reason per stroke into the glyph-level note, because the record has no per-stroke note;
the agent also tried 26 single-stroke variants between rounds outside the recorded rounds.

## Opportunity

A per-stroke note field and a recorded trial mode, so every replay an agent uses is part of the record.

## Expected Mechanism

Hypothesis: complete records make agent rounds comparable with the automatic ones and reusable as examples.

## Required Evidence

Records of a full agent run with every trial kept; the comparison table rebuilt from them.

## Promotion Condition

Agent rounds are run on more characters or compared across agents.

# OPT-034

Status: proposed

Area: arm runs without cameras (`ur3_draw/runtime/drawing_env.py`, `scripts/write_sketches.py`)

## Observation

Measurement runs (tip paths, contour corners, ink on the paper) need the physics and the ink but not the per-row
camera images, yet every arm run renders them with EGL and so waits for free GPU memory; on 2026-11-23 the corner
runs waited about two hours for another user's training to leave room.

## Opportunity

A run mode without per-row rendering that needs no GPU, for measurements; episodes written without camera
observations, or not written.

## Expected Mechanism

Hypothesis: the environment steps, the IK and the pencil ink run on the CPU only, so such runs start at once.

## Required Evidence

The same plan run with and without rendering: identical tip paths and `paper_tone`, GPU memory 0 for the
camera-free process.

## Promotion Condition

Arm measurements are again held up by GPU contention, or measurement grids larger than a few runs are planned.

# OPT-035

Status: proposed

Area: paper view flat field (`ur3_draw/runtime/paper_view.py`, `configs/paper_view_sensor_flat_1920x1080.png`)

## Observation

The flat field is one noisy blank-paper frame: it raises the mapped std per raster pixel from 0.017–0.019 to
0.018–0.023 and the darkness offset by about 0.002. The frame is a 3.9 MB PNG in git, and every recalibration adds
another.

## Opportunity

Average several blank frames into the flat field, and keep it under `data/` (not in git) with its checksum in the
calibration file.

## Expected Mechanism

Hypothesis: n frames divide the flat's noise by √n; the repository stops growing per calibration. The flat's own noise
is about half of the signed reading's noise variance (σ about 0.020 of 0.029 per pixel), a fixed pattern that averaging
feedback images cannot remove (k = 4 images: 0.0227).

## Required Evidence

`check_paper_view.py measure --sensor on` with flats of 1, 4 and 16 frames: offset, MAE and std per pixel.

## Promotion Condition

The camera-fed loop's readings of light areas matter (light tones, ISSUE-049), or calibrations are redone often.

# OPT-036

Status: proposed

Area: graphite deposit (`ur3_draw/pencil/graphite_canvas.py`)

## Observation

Two pencil references disagree at equal force and agree at equal pressure (ISSUE-057); the deposit depends on force
and slide only, not on the contact area, which grows as the tip wears.

## Opportunity

A deposit term in contact pressure (force over the tip's contact area), so a worn tip draws lighter at the same force
as the references describe.

## Expected Mechanism

Hypothesis: coverage per pass follows pressure over lead hardness (the references' coverage ∝ F / (σp A0)); with the
contact area from the tip radius, both references fit one parameter.

## Required Evidence

The fitted deposit against the JIS point and the tracing-paper curve at once; wear runs of width and darkness.

## Promotion Condition

A grade set becomes the default and the planner is tuned to it (ISSUE-057).

# OPT-037

Status: proposed

Area: brush rows (`ur3_draw/brush_planning/target_builder.py`, `ArmLagSettings`)

## Observation

Writing a brush plan at 1 mm per row everywhere closes most of the arm − replay gap (IoU 0.812 → 0.872) for 43 % more
rows; today it is reachable only by setting the bend options to slow every sample (angle 0.01°, window 1 m). The bend
window serves both bend detection and the reach of the slow step.

## Opportunity

A stroke-wide row step that slows the handle without resampling the stroke, and a slow-step reach separate from the
bend-detection window.

## Expected Mechanism

Hypothesis: the gain per added row is the same for bends and straight stretches, so the step can be chosen per
character by its time budget.

## Required Evidence

Arm IoU against rows for step 2 / 1.5 / 1 mm over the whole stroke and over bends only, on more characters.

## Promotion Condition

The brush episodes' speed is fixed by a time budget, or the agent rounds on the arm need the extra accuracy.

# OPT-038

Status: proposed

Area: brush refinement diagnostics (`draw_metrics/glyph_diagnostics.py`, `draw_metrics/hook_tips.py`)

## Observation

The agent rounds read per-stroke station tables; hook-tip stations, where the arm's lag makes an offset correction
harmful, are not marked in them. A slower final approach was not tested as an alternative to the touch-down hold.

## Opportunity

Mark hook-tip stations in the diagnostics tables the agent reads; compare a slower final approach with the hold.

## Expected Mechanism

Hypothesis: the agent avoids the hook-tip reverts it made by hand; a slower approach may reach the touch-down with
fewer rows than a 5-row hold.

## Required Evidence

Agent rounds with marked tables; arm round 0 with a slower approach against the hold (rows, head disc).

## Promotion Condition

More agent rounds are planned, or the brush episodes' row budget becomes tight.

# OPT-039

Status: proposed

Area: leaned brush footprint (`ur3_draw/brush/dragged_footprint.py`)

## Observation

The leaned handle moves the contact anchor to where the axis meets the paper; the tip length does not change with
the tilt and the footprint stays the upright model's outline. The references describe both: static presses at tilts
of 0–10° change the tip length by as much as 2 mm of depth (WM21), and the footprint of a leaned cone is an oblique,
asymmetric section (CCD23, assumption). `EpisodeMetrics` has no lean tracking measure.

## Opportunity

Tip length against tilt, an oblique footprint along the lean plane, and the executed lean against the planned one in
`EpisodeMetrics`.

## Expected Mechanism

Hypothesis: a leaned press lengthens the trailing tip and widens the footprint on the lean side, so 侧锋 strokes widen
as written by hand.

## Required Evidence

Footprint shapes against lean from the references; probe strokes before and after.

## Promotion Condition

Agent stroke programs use leans above 10° and their widths disagree with the targets.

# OPT-040

Status: proposed

Area: brush planner rules from the agent's stroke programs (`ur3_draw/brush_planning/`)

## Observation

Three edits worked across characters in the program rounds: a hook-foot turning point held one row, lifted in place to
about 3.3 mm and turned (foot disc 0.15 → 0.81); a lift in place before a corner turn (永 2 corner missing / excess
171 / 58 → 43 / 35 px); a hidden-entry back-move that ends about one tip reach inside the head at shallow depth (天 1, 大
1 head disc 0.61 / 0.64 → 0.89 / 0.89). The table corrections of depth and position were applied to the keypoints by
hand with chosen gains. Slower steps per stretch were not tried.

## Opportunity

Planner rules that write these moves by default; an automatic correction that maps the station table onto program
keypoints; selective slower steps in programs.

## Expected Mechanism

Hypothesis: the rules give most of the agent's gain without an agent; the agent then works on what the rules miss.

## Required Evidence

Round 0 with the rules on 永我心天风大 and other characters against the agent's round 3; the mapped correction's rounds
against the agent's.

## Promotion Condition

Stroke programs become the default brush path, or more characters are to be written.

# OPT-041

Status: proposed

Area: brush program diagnostics and refinement (`draw_metrics/glyph_diagnostics.py`, `scripts/program_glyphs.py`)

## Observation

In the variant rounds the agent read a 3 mm profile and text crops because the standard 5 stations average away local
offsets; it chose variants per stroke by missing + excess px with a 5 px threshold (the noise floor from neighbouring
strokes). The best arc margin depends on the corner.

## Opportunity

A 3 mm profile in the standard diagnostics; an automatic per-stroke variant choice with that threshold; arc margins
chosen per corner by a small variant sweep.

## Expected Mechanism

Hypothesis: the agent's per-round effort drops to the strokes the automatic choice cannot settle.

## Required Evidence

A round with the automatic choice and swept margins against the agent's round.

## Promotion Condition

More characters are refined, or the rounds run unattended.

# OPT-042

Status: proposed

Area: brush targets of a written style (`sketch_targets` / glyph sources, `draw_metrics/`)

## Observation

Brush techniques that make a stroke look brush-written (侧锋 entries, 铺毫 feet, the 横 head's press below with a flush
top) lose pixels against font outlines, which are symmetric and clean (ISSUE-064); the agent's tilt rounds kept only
four tilt strokes for that reason.

## Opportunity

Targets that are brush-written images of one style (segmented calligraphy, per-stroke masks), so that IoU and the
shape features agree, together with a technique library that maps local marks of the style to program fragments.

## Expected Mechanism

Hypothesis: against brush-written targets, techniques that reproduce the marks gain pixels instead of losing them.

## Required Evidence

The same programs scored against font outlines and against brush-written targets of the same characters; agent rounds
against brush-written targets.

## Promotion Condition

The user chooses the target style (a calligraphy source with a usable licence).


# OPT-043

Status: proposed

Area: BPTT reward (`ur3_draw/brush_learning/plan_bptt.py`)

## Observation

The step reward only counts new ink (+1 inside the stroke's target, −1 outside the glyph); not inking earns 0, and
actors with the critic term drifted to not inking (ISSUE-066).

## Opportunity

Charge, at every step, the target cells that the progress has passed and that are still uncovered (soft ink, so the
charge is differentiable), and add the remaining uncovered target ahead as a terminal term computed from the canvas.

## Expected Mechanism

Hypothesis: skipping or lifting then costs within the 16 imagined steps, the objective has no do-nothing optimum,
and a terminal term computed from the canvas replaces the learned critic's long-range value.

## Required Evidence

Validation IoU curves with and without the charge, with and without the critic term; recall on font strokes.

## Promotion Condition

The next stroke-policy plan.

# OPT-044

Status: proposed

Area: brush schemes on the arm (`arm_stepper.py`, `world_model.py`, `plan_bptt.py`)

## Observation

The three 6-axis schemes are measured under ideal tracking; the arm lags about 1.45 rows, and the 3-axis variants
all lost IoU on it (ISSUE-068). `ArmBrushStepper` takes the 6-axis pose (twist and lean through `ToolOrientation`).

## Opportunity

Train and judge with the arm's response: a command delay in the stepper, or transitions from arm episodes in the
world model, for scheme C's residuals; scheme B's rounds judged on the arm.

## Expected Mechanism

Hypothesis: the residual then compensates the lag it sees in its state, as the closed-loop 3-axis policy did best on
the arm.

## Required Evidence

Arm IoU against ideal-tracking IoU per scheme, with and without lag-aware training.

## Promotion Condition

The arm comes back into scope for the brush schemes.

# OPT-046

Status: proposed

Area: per-stroke optimisation speed (`ur3_draw/brush_learning/stroke_iteration_graph.py`, `diff_stepper.py`)

## Observation

One captured per-stroke iteration (soft forward, backward and Adam) over a 114-row segment of three glyphs replays
629,298 kernels in 1,602 ms of GPU time (about 2.5 µs each), against 5.6–6.2 s per eager iteration; the GPU is busy
throughout the replay, so the kernel count bounds the time. Each sub-step's dynamics and the footprint SDF are tens of
separate elementwise kernels on tensors of a few to a few thousand elements.

## Opportunity

Fuse the elementwise work of a sub-step: the dynamics of `_substep` and the footprint windows' SDF, sigmoid and
log(1 - p) with their backward, compiled (`torch.compile`) or hand-written as a few kernels per sub-step.

## Expected Mechanism

Hypothesis: the kernels are launch- and latency-bound rather than bandwidth-bound, so fusing them cuts the GPU time
roughly in proportion to the kernel count.

## Required Evidence

Kernels and GPU time per iteration, and the gradient against the unfused stepper's, on the same segment.

## Promotion Condition

Per-stroke optimisation run at a scale (the training pool, or many iterations per stroke) where the GPU time is the
limit.

# OPT-047

Status: proposed

Area: force sensor mounting (`ur3_draw/runtime/force_sensor.py`, `tool_contact.py`)

## Observation

The simulated sensor sits at the wrist. Its estimate of the paper's force errs by 0.10–0.17 N at p95 while the arm
moves, set by the 1.36 kg payload's inertia (`docs/force_sensor.md` → Measurements). A 1 mm brush press is 0.17 N.
The sensor survey (`runs/force_sensor_survey/`) found 0.01 N-class options with no payload above them: single-axis
load cells under the board, and a load cell in the holder.

## Opportunity

A second sensor model: load cells under the paper board (normal force and contact point) or in the tool holder,
with the noise of the parts surveyed.

## Expected Mechanism

Hypothesis: without the payload above the sensor the inertial error disappears, and the brush's touch-down and light
presses become measurable during motion.

## Required Evidence

The same lines as `scripts/check_force_sensor.py` with the other mounting: pressed and air errors per depth.

## Promotion Condition

A controller that needs the brush's light contact force (touch-down detection at an unknown paper height, the
lateral drag).

# OPT-048

Status: proposed

Area: brush feedback between strokes (`ur3_draw/runtime/paper_view.py`, `wrist_view.py`)

## Observation

During a stroke the wrist D405 sees about 57 % of the student's 40 mm and 16 mm windows. Of the ink written in the
last five rows it sees a fifth to a quarter on average, and none for strokes written towards the gripper's front
(`docs/wrist_view.md` → Measurements). `cam_high` reads the whole paper from the survey pose at about 0.6–1 mm per
pixel (`docs/paper_view.md`).

## Opportunity

Read the glyph between strokes: the arm at a survey pose (`cam_high`), or the wrist camera from a hover pose above
the written stroke. Correct the next strokes' plans from those readings, as the sketch loop corrects its next group.

## Expected Mechanism

Hypothesis: a stroke-level reading sees all the ink of the finished stroke, and a stroke-to-stroke correction
recovers part of what the per-step camera cannot see.

## Required Evidence

IoU of glyphs written with a per-stroke correction from the readings, against the sensed student alone; the arm
time added by the survey moves.

## Promotion Condition

The sensed student staying clearly below the privileged one where the camera cannot see the new ink.

# OPT-049

Status: proposed

Area: sensed brush observation (`ur3_draw/brush_learning/sensed_observation.py`, `gpu_wrist_view.py`)

## Observation

The sensed observation trains with:
- exact hand-eye calibration;
- the force reading as stiffness × depth plus Gaussian noise.

On the arm:
- 1 mm or 0.5° of hand-eye error raises the camera's reading error from 0.016 to 0.059 or 0.036;
- such an error makes cells that show the robot valid, and the robot is read as ink there (`docs/wrist_view.md`);
- the force error follows the payload's inertia, not white noise (`docs/force_sensor.md`).

## Opportunity

Train with a random hand-eye error per glyph (the camera pose of `GpuWristView` perturbed, the self mask fixed in the
image) and a force error drawn from the arm's measured residuals.

## Expected Mechanism

Hypothesis: a student trained on perturbed readings degrades less on the arm when the calibration is off.

## Required Evidence

Arm IoU of students trained with and without the perturbations, at 0, 1 and 2 mm of hand-eye error.

## Promotion Condition

The sensed student on the arm losing IoU to a calibration error of the size real hand-eye calibration leaves.
