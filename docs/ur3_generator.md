# UR3 Generator

The UR3 generator draws pen-tip target sequences in BURGER's painter frame with the right arm of the UR3 scene and
writes BURGER canonical HDF5 files, which BURGER's exporter converts to LeRobot v2.1. It consists of the drawing scene
(`ur3_draw.scene`), the runtime (`ur3_draw.runtime`), the ink measures (`draw_metrics`) and the scripts
`scripts/generate_ur3.py` and `scripts/compare_ink.py`. The arm scene is described in `docs/ur3_scene.md`, the IK,
rig limits and canvas in `docs/ur3_kinematics.md`.

## Drawing scene

`SceneFactory.drawing_scene(canvas, ink_capacity)` builds the arm scene (workcell and pen) and adds, through
`SheetSpecBuilder`:

| Element | Content |
|---|---|
| Paper | geom `paper` in the world body: white box `paper.size_xy` × `paper.thickness` (A4, 0.297 × 0.21 × 0.0005 m), centre world (−0.005, −0.36, 0.75025) m, top at world z 0.7505 m; contype 0, conaffinity 0, no mass |
| Ink pool | static body `ink` at the world origin with `ink_capacity` cylinders `ink_0` … `ink_<capacity−1>`: radius s × 4 mm = 2 mm, half height s × 1.5 mm = 0.75 mm (BURGER's dot radius and thickness scaled by the canvas scale s = 0.5), colour (0.8, 0.2, 0.2) (BURGER's LIBERO ink), alpha 0, contype 0, conaffinity 0, no mass, parked at world (−0.005, −0.36, −0.1) m below the table |
| Gravity compensation | `gravcomp` 1 on every body whose name starts with `left/` or `right/`, grippers and wrist cameras included |

A parked dot lies away from its body's origin, so MuJoCo keeps the geom's own position in the kinematics
(`geom_sameframe` 3, body orientation with the geom offset) and a change of `model.geom_pos` moves the dot at the next
`mj_kinematics`. The drawing scene has one body more than the arm scene (`ink`) and 1 + `ink_capacity` geoms more.
The arm and gripper ids (`ArmIndex`) and `gripper_pen_ctrl` are those of the arm scene. `workcell_scene` and
`arm_scene` keep the workcell's gravity compensation (arm bodies only).

## Runtime

### Components

- `CameraRenderer(model, sizes)`: one `CameraView` per camera (OpenGL context, `MjrContext`, `MjvScene`, default
  `MjvOption`, fixed `MjvCamera`), rendered with the steps of `mujoco.Renderer`; `sizes` maps a camera name to (height,
  width). `render(data, camera)` returns (H, W, 3) uint8 with row 0 at the top of the image.
  `upload_texture(texture_id)` copies one texture of `model.tex_data` to every camera's context. `close()` releases
  the OpenGL contexts.
- `InkModel` (`ink_model.py`): the ink interface, `reset()` and `update(tip_world, tip_yaw, tip_lean,
  tip_lean_azimuth)` return an `InkChange` (`kinematics`: geom poses changed; `texture_id`: a texture changed),
  `count()`, `coverage(pressed_targets_xy)`, `record()` → `InkRecord`. `tip_yaw` is the tool's yaw about world z
  (rad): the angle of the tip site's y axis in world xy, the convention of `PenIK.pen_down_quat` and
  `CanvasConfig.pen_yaw` (for a leaned tool the twist of `ToolOrientation`); `tip_lean` and `tip_lean_azimuth` (rad,
  default 0: the vertical tool) are the lean of `ToolOrientation` (`docs/ur3_kinematics.md` → Tool orientation).
  Implementations: `InkPool` (pen, ignores the yaw and the lean), `BrushInk` (brush, `docs/ur3_brush.md`) and
  `PencilInk` (pencil, ignores the yaw and the lean, `docs/ur3_pencil.md`).
- `InkPool(model, geom_ids, canvas, frame)`: owns the ink count, the dot positions and the pool geoms' `geom_pos` and
  alpha. `update(tip_world, tip_yaw)` places one dot when the tip lies below paper top + s × 15 mm (world z
  0.758 m; BURGER: dot thickness 3 mm + touch tolerance 12 mm above the canvas top): geom `ink_<count>` moves to (tip
  x, tip y, paper top + s × 1.5 mm) with alpha 1, and the change has `kinematics` set. It places at most one dot per call and raises when
  the pool is full. `reset()` parks all dots. `coverage` is BURGER's (below); `record().dots_xyz` holds the dot
  centres.
- `UR3DrawingEnv(scene, renderer, ink, substeps, left_home, command_delay, sensor, contact)`: owns the `MjData`, the
  command queue (→ Command delay) and the wrist force sensor with the tool's contact model (`docs/force_sensor.md`).
  - `reset(q_right)`: right arm at `q_right`, left arm at `left_home`, zero velocities; both grippers' finger joints at
    the pen closure (`left_main_joint` = `gripper_pen_ctrl` = 0.861731, the coupled finger joints from the model's
    joint equalities); servo controls equal to these joints; the command queue holds `command_delay` copies of
    `q_right`; `InkModel.reset`; `mj_forward`; `upload_texture` when the reset changed a texture.
  - `step(q_target_right, leaned=False)`: the command joins the end of the queue and the queue's oldest entry becomes
    the right arm's six servo controls (with `command_delay` 0, the command itself); `substeps` × `mj_step`,
    `mj_forward` (sites, cameras and contacts of the post-step state), `InkModel.update` with the post-step tool tip
    and, with `leaned` False, `tool_yaw()` and lean 0 (the vertical-tool reading), with `leaned` True the twist, lean
    and azimuth of `tool_orientation()`; then `mj_kinematics` when the change has `kinematics` set and
    `CameraRenderer.upload_texture` when it has a `texture_id`, so the next observation shows the ink.
  - `tool_yaw()`: the tip site's yaw in the current state, atan2 of the world y and x components of its y axis, in
    (−π, π].
  - `tool_orientation()`: `ToolOrientation.from_rotation` of the tip site in the current state (twist, lean, lean
    azimuth).
  - `observe()` → `StepObservation`: `cam_high` and `right/wrist_cam` images, the right pinch site position and
    quaternion (wxyz), the pen-tip site position, the 14-D joint state and the ink count.
  - `command(q_target_right)` → (14,): the joint targets and gripper commands `step` receives (as commanded, before
    the delay).
  - `arm_contacts()`: contacts of the right arm's 17 collision geoms with `table_top` or the left arm's collision
    geoms in the post-step state.
- `EpisodeRunner(env, ik, monitor, canvas, frame, ink)`: `run(sequence, index, yaw_offset, lean=None,
  lean_azimuth=None)` → (`canonical.Episode`, `EpisodeMetrics`), `yaw_offset` (T,) rad the tool yaw of each step
  relative to `pen_yaw` (zeros in `scripts/generate_ur3.py` and `scripts/check_brush.py`; `BrushPlan.yaw` in the
  glyph episodes), `lean` and `lean_azimuth` (T,) rad the tool's lean and its azimuth per step (zeros when None; a
  constant through `write_glyphs.py --lean-deg`): one segment of all T targets. `segments(capacity)` → a `SegmentRunner` on the same environment, IK, monitor and ink.
- `SegmentRunner(env, ik, monitor, canvas, frame, ink, capacity)` (`episode_runner.py`): the same episode run in
  segments, so a caller can look at the scene between them. `run(targets, yaw_offset, lean=None, lean_azimuth=None)`
  executes the next segment's targets ((n, 3), BURGER painter frame) on the state the previous one left (the first segment resets the
  environment at the IK solution of its first target); `rows()`; `finish(source, index)` → (`canonical.Episode`,
  `EpisodeMetrics`) of all rows. It owns the IK warm start and the episode record, whose buffers hold `capacity`
  rows and double when full. A pencil sketch of 774 rows (image_copy_v2 rocket, loop defaults) run by the
  episode runner before `SegmentRunner` existed, by `EpisodeRunner.run` and by `SegmentRunner` in 9 segments (cut at
  its stroke groups) gives equal observations (images included), actions, ink arrays and metrics, max |difference|
  0 (`runs/sketch/segment/check_segments.py`).
- `Workcell(root, brush, pencil=None)` (`drawing_rig.py`): the layout (`assets/workcell/real_20261103.json`),
  `configs/pen.json`, `configs/canvas.json`, the painter frame and the `SceneFactory` of the repository at `root`,
  with the brush config of the brush tool and the pencil config of the pencil tool (None: no pencil);
  `paper_top` (world z) and `paper_centre` (world xy); `backend_config(cam_high, wrist, command_delay=0)`.
- `DrawingRig(cell, scene, renderer, ink, command_delay)` (`drawing_rig.py`): `UR3DrawingEnv` with the command delay,
  `PenIK` and `LimitMonitor` with the generator settings (30 substeps, IK 200 iterations, tolerances 1e−4 m and 1e−3
  rad, damping 1e−4, step 0.2 rad) and the `EpisodeRunner`. `DrawingRig.build(cell, capacity, backend, tool)` makes
  the tool's scene (`tool_scene`), a `CameraRenderer` of `cam_high` and the wrist camera at the backend's sizes and the
  tool's ink (`tool_ink`), in that order, with the backend's `command_delay`. Tools (`TOOLS`): `pen`, `brush` and
  `pencil`; the pencil needs a workcell with a pencil config. `scripts/generate_ur3.py`, `scripts/check_brush.py`,
  `scripts/write_glyphs.py` and `scripts/generate_glyph_batch.py` build their rigs with it.
- `GpuSampler(csv_path, min_free_mib, run_max_mib, period_s)` (`gpu_sampler.py`): `nvidia-smi` in a thread every
  `period_s`, device memory and the memory of the watched processes (one CSV row per sample); it terminates the
  watched processes when free device memory falls below `min_free_mib` or they together exceed `run_max_mib`.
  `scripts/generate_ur3.py` (12,288 / 4,096 MiB) and `scripts/generate_glyph_batch.py` use it.
- `UR3CanonicalOutput(path, language, backend_config, brush, pencil=None)`: wraps BURGER's `CanonicalWriter`;
  `add(episode)` stores the episode as `ep_<svg_index>`; `close()` completes the file and returns `num_episodes` and
  `total_steps` of `validate_file(require_painter=True)`. `brush` and `pencil` are None for the pen tool; for the
  brush tool the file's robot is `ur3_ag105145_brush` and its generation record `{"tool": "brush", "brush": <brush
  record>}`. The brush record (`UR3CanonicalOutput.brush_record(brush)`) holds the `BrushConfig` fields and the
  `dragged` object only when `BrushConfig.dragged` is set (`docs/ur3_brush.md`). For the pencil tool the robot is
  `ur3_ag105145_pencil` and the generation record `{"tool": "pencil", "pencil": <PencilConfig fields>}`
  (`docs/ur3_pencil.md`); a brush and a pencil together raise `ValueError`.

14-D layout (real dataset): left arm joints shoulder_pan … wrist_3 (6), left gripper closure, right arm joints (6),
right gripper closure. A closure is a finger-lookup command c (0 = open, 1 = closed), the `fingers_actuator` control
divided by its upper control limit 0.931244. The lookup's `left_main_joint` column equals c × 0.931244 (within
7.8e−8 rad), so the observed closure is the measured `left_main_joint` angle / 0.931244 and the commanded closure is
`gripper_pen_ctrl` / 0.931244 = 0.925355.

### Episode flow

`EpisodeRunner.run(sequence, index, yaw_offset, lean, lean_azimuth)` for a sequence of T targets in BURGER's painter
frame, T yaw offsets and T leans and lean azimuths (zeros by default):

1. `CanvasMap.to_ur3` → UR3 painter frame (`arrays/waypoints_painter`) → `PainterFrame.to_world`
   (`arrays/targets_world`). The orientation target of step t is `ToolOrientation(ψ + yaw_offset[t], lean[t],
   lean_azimuth[t]).quat()`, ψ = `pen_yaw` = 90°: the tool turned about its own axis by the offset and its top leaned
   by lean[t] towards the painter-xy azimuth lean_azimuth[t]; with lean 0 it is `pen_down_quat(ψ + yaw_offset[t])`,
   the vertical tool. An episode with a non-zero lean on a row is leaned from the first segment with one: the
   environment gives the ink the simulated lean (`step(q, leaned=True)`), and the episode gets `arrays/lean_planned`,
   `lean_azimuth_planned` (the commanded rows), `lean` and `lean_azimuth` (as given to the ink after each step,
   `docs/ur3_brush.md` → Episode outputs); an episode without a lean is run and recorded as before the lean existed.
2. `PenIK.solve_from_seeds(targets_world[0], quat of step 0)`; `reset` at its q. The warm start begins at this
   solution.
3. For t = 0 … T − 1, in the order of BURGER's LIBERO backend: `observe()` is row t (the state before step t);
   `PenIK.solve(targets_world[t], quat of step t, warm start)`; its q becomes the warm start and the right arm's target
   (`actions[t]` = `command(q)`); `step(q)`, which servos the arm to the command of step t − `command_delay`; arm
   contacts of the post-step state. The after-step tracking error of
   step t is |pen tip after step t − `targets_world[t]`|, read from row t + 1, and for step T − 1 from one further
   observation that is not recorded.
4. `LimitMonitor.measure(q_cmd, targets_world, dt = 0.05 s)` on the commanded joints: the command the real rig would
   receive.
5. Coverage: `InkModel.coverage` of the pen-down targets (BURGER z < 0.035 m) in world xy; for the pen
   `InkMetrics.coverage` against the dots, radius 2 × 4 mm × s = 4 mm. The pen-down mean tracking error uses the same
   targets; both are 0 without pen-down targets, as in BURGER. The non-None fields of `InkModel.record()` become the
   arrays `ink_dots_xyz` (pen), `press_depth` (brush and pencil), `bristle_dir`, `footprint_radius`, `paper_mask`
   and `yaw` (brush), and `paper_tone` (pencil).

Control runs at 20 Hz (`CONTROL_FREQ`): 30 substeps of 1/600 s per step; `scripts/generate_ur3.py` checks the
product.

### Command delay

`command_delay` d (control steps, `UR3BackendConfig.command_delay`, 0 by default) delays the right arm's joint commands:
the command of step t becomes the servo setpoint at step t + d (d × 50 ms later), and the first d steps keep the
setpoints of `reset` (the IK solution of the first target, where the arm starts). `actions` stay the commanded targets,
and `LimitMonitor` measures the commanded joints. The last d commands of an episode never take effect. A pencil plan
ends with the rise to `lift_height` (3 mm above the paper top, one row) and one row held there, so at d = 1 the arm
still lifts the pencil, while at d = 2 the episode ends with the pencil on the paper (still_life_012: press depth 0.39
mm after the last step); the 永 brush plan ends with 27 rows in the air. The queue belongs to `UR3DrawingEnv` and only
`reset` refills it, so the segments of a `SegmentRunner` episode continue one queue. `scripts/write_sketches.py` and
`scripts/write_glyphs.py` take `--command-delay N`; the other scripts run with 0.

The delay brings the simulated arm's response to the real arm's (`docs/real_references.md` → Arm: speedJ at 30 Hz,
command → measured joint velocity p10 / p50 / p90 124 / 156 / 198 ms). The simulated response is measured the same way
on canonical files (`runs/realism/round1/arm/sim_response.py`): commanded joint velocity = difference of consecutive `actions`
× 20 Hz, measured = difference of consecutive `obs/ur3_joint_state` rows × 20 Hz (right-arm joints with a command std of
at least 0.02 rad/s), both on a 1 ms grid; the delay is the shift (0–300 ms) of largest correlation and the gain the
least-squares slope at it. An observation row is the state before its step, so ideal tracking already shows 50 ms. Arm
copies of still_life_012 at the pencil defaults (contours 1 mm per row, hold 6) and of 永 (LXGW WenKai, 7 cm, dragged
brush, direction planner, `ends`, contact path), measured on 2026-11-24:

| Episode | d | Delay per joint (ms): base, shoulder, elbow, wrist 1, wrist 3 | Median | Correlation | Gain |
|---|---|---|---|---|---|
| still_life_012 (base … wrist 1 move) | 0 | 96, 96, 86, 75, — | 91 ms | 0.88–0.97 | 0.50–0.83 |
| still_life_012 | 1 | 146, 146, 136, 125, — | 141 ms | 0.88–0.97 | 0.50–0.83 |
| still_life_012 | 2 | 196, 196, 186, 175, — | 191 ms | 0.88–0.97 | 0.50–0.83 |
| 永, brush | 0 | 87, 82, 96, 93, 87 | 87 ms | 0.96–0.98 | 0.85–0.90 |
| 永, brush | 1 | 137, 132, 146, 143, 137 | 137 ms | 0.96–0.98 | 0.85–0.90 |
| 永, brush | 2 | 187, 182, 196, 193, 187 | 187 ms | 0.96–0.98 | 0.85–0.90 |
| real arm, speedJ 30 Hz | — | 147, 158, 172, 174, 155 (wrist 2: 138) | 156 ms | 0.905 (p50) | 0.70 (p50) |

Each step of delay adds 50 ms and leaves correlation and gain unchanged. d = 1 (141 ms pencil, 137 ms brush) is the
closest to the real 156 ms; d = 2 overshoots by 31–35 ms. The commanded velocity a[t + 1] − a[t] is stamped at row t,
one step before that command is sent; less those 50 ms the medians are 41, 91, 141 ms (pencil) and 37, 87, 137 ms
(brush), and d = 2 is the closest. The pencil copy at d = 0 measures the same as the holder-stiffness copy
`sketch_stiff/still_012_k4000` (75–96 ms, median 91 ms).

A delayed episode is the d = 0 episode shifted by d rows: on still_life_012, `obs/ur3_joint_state` of d = 1 and 2 at
row t + d differs from d = 0 at row t by at most 7.3e−14 rad (pen tip 3.7e−14 m), `actions` and `arrays/paper_tone`
are equal, and the brush ink of 永 is the same (`runs/realism/round1/arm/delay_table.py`, `delay_table.md`, `crops.png`).
The delay changes only how the observations line up with the commands and the plan:

| still_life_012, d | Contour off-path p50 / p95 / max | Corner cut mean / max (14 corners) | Tip error mean / p95 | Pressed rows: tip xy error mean / p95, against the target of the same row / of row t − d | Depth error mean / p95 | Arm − replay (2 mm): r, mean darkness |
|---|---|---|---|---|---|---|
| 0 | 0.01 / 0.32 / 0.62 mm | 0.06 / 0.06 mm | 1.61 / 2.83 mm | 1.59 / 2.78 mm; 1.59 / 2.78 mm | 0.15 / 0.39 mm | 0.9973, −0.0056 |
| 1 | 0.01 / 0.32 / 0.62 mm | 0.06 / 0.06 mm | 2.67 / 4.69 mm | 2.64 / 4.62 mm; 1.59 / 2.78 mm | 0.25 / 0.66 mm | 0.9973, −0.0056 |
| 2 | 0.01 / 0.32 / 0.62 mm | 0.06 / 0.06 mm | 3.66 / 6.51 mm | 3.62 / 6.41 mm; 1.59 / 2.78 mm | 0.39 / 1.00 mm | 0.9973, −0.0056 |

Off-path and corner cut follow `runs/sketch/corners/measure.py` (→ `docs/sketch_planning.md` → Contour corners) with the
executed row r assigned to the stroke of plan row r − d, the row whose command it executes; with the plan's own rows (no
shift) the delayed copies read 0.01 / 0.47 / 0.71 mm off-path: the largest deviations are then the first two rows of a
stroke, where the arm still executes the landing rows before it. Tip error is `EpisodeMetrics` (after-step tip against
the same step's target, 3-D); depth error is |executed − planned| press depth over the 3,035 pressed rows
(`DepthSummary`). No run has IK non-convergence, contacts, speed violations or limit-band entries. 永 at d = 0, 1, 2: arm
IoU / precision / recall 0.827 / 0.983 / 0.839 at every d (replay 0.887 / 0.978 / 0.905), tip error mean 2.89, 4.79,
6.66 mm, depth error mean 0.40, 0.63, 0.83 mm.

The contour step and corner hold compensate the servo's response, which the delay does not change; the delay
leaves open-loop drawings as they are. With d = 0 an arm episode equals the episode written before the option
existed: still_life_012 at the pencil defaults against `sketch_corners/still_012_e_c1d6` (the same plan), max
|difference| 0 for `arrays/paper_tone`, `obs/pen_tip_painter`, `obs/pen_tip_world`, `obs/ur3_joint_state`,
`actions`, `arrays/press_depth` and both camera streams, equal metrics; the file's `backend_config` differs only by
the `command_delay` key (`runs/realism/round1/arm/default_check.py`).

```bash
# repository root; each arm run under the GPU checks of PROJECT.md (runs/realism/round1/arm/queue.sh)
for d in 0 1 2; do
  MUJOCO_GL=egl OMP_NUM_THREADS=4 .venv/bin/python scripts/write_sketches.py --target-set still_life_v1 \
      --targets still_life_012 --run realism_arm --name still_012_d$d --command-delay $d \
      --obs-dir runs/realism/round1/arm/still_012_d$d
  MUJOCO_GL=egl OMP_NUM_THREADS=4 .venv/bin/python scripts/write_glyphs.py --chars 永 --fonts lxgw_wenkai \
      --sizes 0.07 --planner direction --technique ends --brush configs/brush_dragged.json --contact-path \
      --cache-dir data/generated/ur3/phase5_glyph_cache --command-delay $d --run realism_arm --name yong_d$d \
      --obs-dir runs/realism/round1/arm/yong_d$d
done
G=data/generated/ur3/realism_arm
.venv/bin/python runs/realism/round1/arm/sim_response.py d0=$G/still_012_d0.canonical.h5 d1=$G/still_012_d1.canonical.h5 \
    d2=$G/still_012_d2.canonical.h5 yong_d0=$G/yong_d0.canonical.h5 yong_d1=$G/yong_d1.canonical.h5 \
    yong_d2=$G/yong_d2.canonical.h5
.venv/bin/python runs/realism/round1/arm/delay_table.py
.venv/bin/python runs/realism/round1/arm/default_check.py $G/still_012_d0.canonical.h5 \
    data/generated/ur3/sketch_corners/still_012_e_c1d6.canonical.h5
```

### Canonical episode

| Key | Shape, dtype | Content |
|---|---|---|
| `obs/agentview_rgb` | (T, 180, 320, 3) uint8, lzf | `cam_high`, top-down |
| `obs/eye_in_hand_rgb` | (T, 240, 320, 3) uint8, lzf | `right/wrist_cam`, top-down |
| `obs/eef_pos`, `obs/eef_quat_wxyz` | (T, 3), (T, 4) float64 | right pinch site, world |
| `obs/pen_tip_world`, `obs/pen_tip_painter` | (T, 3) float64 | pen-tip site; painter = world − (−0.3, −0.36, 0.781) |
| `obs/ink_count` | (T,) int32 | dots placed before row t |
| `obs/ur3_joint_state` | (T, 14) float64 | measured joints and closures |
| `actions` | (T, 14) float64 | commanded joints and closures |
| `arrays/targets_world` | (T, 3) | pen-tip targets, world |
| `arrays/waypoints_painter` | (T, 3) | pen-tip targets, UR3 painter frame |
| `arrays/burger_targets_painter` | (T, 3) | the input sequence, BURGER's painter frame |
| `arrays/ink_dots_xyz` | (N, 3) | dot centres, world, in placement order |

Episode attributes: `source` (JSON of `TargetSource`), `svg_index`, `canvas_map` (JSON), `pen_yaw`, the
`EpisodeMetrics` fields `tip_error_mean`, `tip_error_p95`, `tip_error_max`, `tip_error_pen_down_mean` (m),
`ik_nonconverged`, `contact_steps`, `limits` (JSON of `LimitReport`), `ink_count`, `ink_coverage`, and
`num_steps`.

File attributes (`DatasetInfo`): backend `ur3_mujoco`, robot `ur3_ag105145_pen`, control_freq 20, cameras
`agentview_rgb`, `eye_in_hand_rgb`, action_space `{type: ur3_bimanual_joint_position, dim: 14, description}`,
`backend_config` = `UR3BackendConfig` (layout path and SHA-256, pen and canvas configs, MuJoCo version, substeps,
command delay, image sizes, IK settings), generation `{}`, one language per file. The UR3 joints use
`obs/ur3_joint_state` because the canonical contract requires `obs/joint_pos` to be (T, 7).

### Pencil sketch episodes

`scripts/write_sketches.py` writes pencil canonical files through `SketchEpisodeFactory`
(`ur3_draw/sketch_planning/sketch_episode.py`, `docs/sketch_planning.md` → Episodes): robot `ur3_ag105145_pencil`,
generation `{"tool": "pencil", "pencil": <PencilConfig fields>}` (the pencil of the run, `docs/ur3_pencil.md`),
language "copy the picture with a pencil", `source` `{"kind": "svg", "path": "sketch:<target name>", "episode_index":
-1, "trimmed_rows": 0}`. An episode holds the pen episode keys without `arrays/ink_dots_xyz`, plus:

| Key | Shape, dtype | Content |
|---|---|---|
| `arrays/paper_tone` | (2376, 1680) uint8 | darkness round(255 D) of the whole paper raster after the episode (0.125 mm, rows along world +x) |
| `arrays/press_depth` | (T,) float64 | m, press depth after each step, 0 in the air |
| `arrays/press_depth_planned` | (T,) float64 | m, the plan's press depth of row t (`SketchPlan.depth`), 0 in the air |
| `arrays/stroke_index` | (T,) int64 | index of the stroke being drawn (into the drawn strokes) while the planned depth is positive, −1 in the air |
| `arrays/target_image` | (H, W) uint8 | the target as stored, `TargetImage.darkness_uint8()`: 0 paper, 255 black, row 0 at the top (512 × 512 for `still_life_v1`) |

Episode attributes, besides those of every episode (objects and lists stored as JSON text):

| Attribute | Content |
|---|---|
| `target` | target name |
| `placement` | `top_left_xy` (UR3 painter m, the box corner shown at the top left of the view) and `size` (m) of the drawing box; image x → painter +y, image y → painter +x |
| `sketch_settings` | the planner's `SketchSettings` (nested `line_map`, `layers`, `motion`) |
| `optimizer_settings` | the `OptimizerSettings` of an optimised episode; the JSON text `null` for rule-based strokes |
| `blurred_scores` | `BlurredTone` scores of `arrays/paper_tone` on the drawing box against the target resampled to it: per sigma 2 / 4 / 8 mm `sigma_m`, `sigma_px`, `mae`, `correlation`, `ssim` |
| `replay_scores` | the same for the ideal-tracking replay of the plan (`PlanInkReplay`) |

A whole copy in a 10 cm box at the default settings has 17,638–23,829 rows (the 24 targets of `still_life_v1`); the 8
measured on the arm took 0.85–1.06 GB, about 47 KB per row, of which the two camera streams are 98.6 %
(`still_life_012`), and the writing process peaked at 7.9–9.9 GiB RSS while it held the episode
(`docs/sketch_level_planner.md` → Episode measurements → Arm). `scripts/sketch_episode_video.py` rebuilds `arrays/paper_tone` from
`obs/pen_tip_world` with the file's pencil and renders cam_high, the wrist camera, the drawing box and the target
(`docs/sketch_level_planner.md` → Episode measurements → Videos).

### LeRobot export

BURGER's exporter (convention `painter-absolute-target-v1`) reads only `obs/pen_tip_painter`, `obs/pen_tip_world`,
`obs/eef_quat_wxyz`, `arrays/targets_world` and the images. For UR3 files:

- `observation.state` = UR3 painter-frame pen tip + (−0.615, 0, 0), the right pinch-site quaternion, previous end
  flag;
- `action` = `targets_world` − (pen_tip_world − pen_tip_painter), i.e. the target in the UR3 painter frame, Euler
  (π, 0, 0), 1, end flag on the last 5 rows;
- `observation.image` (180 × 320) and `observation.wrist_image` (240 × 320), AV1;
- `meta/info.json` `robot_type` is `panda`, the value BURGER's writer sets for every backend.

The 14-D joint stream is not exported.

## Interfaces

```python
# ur3_draw/scene/sheet_spec.py
def paper_texture_size(raster_shape: tuple[int, int]) -> tuple[int, int]: ...  # brush paper texture (width, height)
class SheetSpecBuilder:
    def __init__(self, canvas: CanvasConfig, base_world: np.ndarray) -> None: ...
    def add_paper(self, spec: mujoco.MjSpec) -> None: ...  # pen: white paper
    def add_textured_paper(self, spec: mujoco.MjSpec, texture_size: tuple[int, int]) -> None: ...  # brush
    def add_ink_pool(self, spec: mujoco.MjSpec, capacity: int) -> None: ...  # pen

# ur3_draw/scene/scene_factory.py
DrawingScene(arm_scene: ArmScene, ink_geom_ids: np.ndarray, canvas: CanvasConfig, paper_texture_id: int,
             tuft_geom_id: int, pencil_geom_id: int)  # ids -1 where the tool has none; ink_geom_ids empty for
                                                     # the brush and the pencil
class SceneFactory:
    def drawing_scene(self, canvas: CanvasConfig, ink_capacity: int) -> DrawingScene: ...  # pen
    def brush_scene(self, canvas: CanvasConfig, brush: BrushConfig) -> DrawingScene: ...
    def pencil_scene(self, canvas: CanvasConfig, pencil: PencilConfig) -> DrawingScene: ...

# ur3_draw/runtime/camera_renderer.py
CameraView(gl, context, scene, option, camera, rect, height, width)
class CameraRenderer:
    def __init__(self, model: mujoco.MjModel, sizes: dict[str, tuple[int, int]]) -> None: ...  # (height, width)
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray: ...
    def upload_texture(self, texture_id: int) -> None: ...
    def close(self) -> None: ...

# ur3_draw/runtime/ink_model.py
InkChange(kinematics: bool, texture_id: int | None)
InkRecord(dots_xyz, press_depth, bristle_dir, footprint_radius, paper_mask, yaw,
          paper_tone)  # None where the tool has no such data
class InkModel(Protocol):
    def reset(self) -> InkChange: ...
    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange: ...  # post-step tip (3,) m, yaw, lean, azimuth rad
    def count(self) -> int: ...
    def coverage(self, pressed_targets_xy: np.ndarray) -> float: ...
    def record(self) -> InkRecord: ...

# ur3_draw/runtime/ink_pool.py
class InkPool:  # InkModel
    def __init__(self, model: mujoco.MjModel, geom_ids: np.ndarray, canvas: CanvasConfig, frame: PainterFrame) -> None: ...

# ur3_draw/runtime/drawing_env.py
StepObservation(cam_high, wrist, eef_pos, eef_quat_wxyz, pen_tip_world, joint_state, ink_count)
class UR3DrawingEnv:
    def __init__(self, scene: DrawingScene, renderer: CameraRenderer, ink: InkModel, substeps: int,
                 left_home: np.ndarray, command_delay: int, sensor: WristForceSensor,
                 contact: ToolContactModel) -> None: ...  # command_delay: control steps, >= 0
    force_sensor: WristForceSensor  # read once per reset and per step (docs/force_sensor.md)
    contact_model: ToolContactModel
    def reset(self, q_right: np.ndarray) -> None: ...
    def step(self, q_target_right: np.ndarray, leaned: bool = False) -> None: ...  # setpoint: the command of
                                                                                 # command_delay steps before
    def command(self, q_target_right: np.ndarray) -> np.ndarray: ...  # (14,), as commanded
    def tool_yaw(self) -> float: ...  # rad, (-pi, pi], tip site y axis in world xy
    def tool_orientation(self) -> ToolOrientation: ...  # twist, lean, lean azimuth of the tip site
    def observe(self) -> StepObservation: ...
    def arm_contacts(self) -> int: ...

# ur3_draw/runtime/episode_runner.py
CONTROL_FREQ: int = 20
EpisodeMetrics(tip_error_mean, tip_error_p95, tip_error_max, tip_error_pen_down_mean, ik_nonconverged,
               contact_steps, limits: LimitReport, ink_count, ink_coverage)
class EpisodeRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig,
                 frame: PainterFrame, ink: InkModel) -> None: ...
    def run(self, sequence: TargetSequence, index: int, yaw_offset: np.ndarray, lean: np.ndarray | None = None,
            lean_azimuth: np.ndarray | None = None) -> tuple[canonical.Episode, EpisodeMetrics]: ...
            # (T,) rad: yaw from pen_yaw, lean from vertical, lean azimuth (zeros when None)
    def segments(self, capacity: int) -> SegmentRunner: ...
class SegmentRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig,
                 frame: PainterFrame, ink: InkModel, capacity: int) -> None: ...
    def run(self, targets: np.ndarray, yaw_offset: np.ndarray, lean: np.ndarray | None = None,
            lean_azimuth: np.ndarray | None = None) -> None: ...  # (n, 3) BURGER frame, (n,) rad each
    def rows(self) -> int: ...
    def finish(self, source: TargetSource, index: int) -> tuple[canonical.Episode, EpisodeMetrics]: ...

# ur3_draw/runtime/canonical_output.py
UR3BackendConfig(layout_path, layout_sha256, pen, canvas, mujoco_version, substeps, command_delay, cam_high_size,
                 wrist_size, ik_iterations, ik_tol_pos, ik_tol_rot, ik_damping, ik_max_step)
class UR3CanonicalOutput:
    def __init__(self, path: Path, language: str, backend_config: UR3BackendConfig, brush: BrushConfig | None,
                 pencil: PencilConfig | None = None) -> None: ...
    @staticmethod
    def brush_record(brush: BrushConfig) -> dict[str, object]: ...  # asdict without `dragged` when it is None
    def add(self, episode: canonical.Episode) -> None: ...
    def close(self) -> dict[str, int]: ...

# ur3_draw/runtime/drawing_rig.py
class Workcell:
    def __init__(self, root: Path, brush: BrushConfig,
                 pencil: PencilConfig | None = None) -> None: ...  # layout, pen, brush, pencil, canvas, frame,
                                                                   # factory, paper_top, paper_centre
    def backend_config(self, cam_high: tuple[int, int], wrist: tuple[int, int],
                       command_delay: int = 0) -> UR3BackendConfig: ...
class DrawingRig:  # scene, renderer, ink, env, ik, monitor, runner
    def __init__(self, cell: Workcell, scene: DrawingScene, renderer: CameraRenderer, ink: InkModel,
                 command_delay: int) -> None: ...
    @staticmethod
    def build(cell: Workcell, capacity: int, backend: UR3BackendConfig, tool: str) -> "DrawingRig": ...
    @staticmethod
    def tool_scene(cell: Workcell, capacity: int, tool: str) -> DrawingScene: ...
    @staticmethod
    def tool_ink(cell: Workcell, scene: DrawingScene, tool: str) -> InkModel: ...
    def close(self) -> None: ...

# draw_metrics/ink_metrics.py
class InkMetrics:
    @staticmethod
    def coverage(target_xy: np.ndarray, ink_xy: np.ndarray, radius: float) -> float: ...  # distance <= radius
    @staticmethod
    def chamfer(a_xy: np.ndarray, b_xy: np.ndarray) -> float: ...  # (mean a->b + mean b->a) / 2
```

State ownership: `UR3DrawingEnv` writes the `MjData` and owns the command queue; the `InkModel` writes its geoms and
textures in the model (`InkPool`: the pool geoms' `geom_pos` and alpha) and is read by `UR3DrawingEnv.observe` (count)
and `EpisodeRunner` (count, coverage, record); `EpisodeRunner` owns the IK warm start.

## Scripts

### `scripts/generate_ur3.py`

Sources, one language per canonical file:

- `svg`: `<svg-root>/<category>/<category>_001.svg`, sorted by file name, `svg_index` = position (`alarm_clock` 0 …
  `zebra` 131); `TargetSequenceFactory.from_svg` with `SvgWaypointSettings` defaults and `--language` (default "draw
  the sketch", BURGER's run instruction in Phase 3).
- `published`: the first `--episodes` episode indices of one `painter-libero-single-v6/<category>` directory, read
  whole (`PublishedActionLayout.PAINTER_TARGET_8D`); the episode index is the `svg_index` attribute and the episode
  task is the language.

Tool, one per canonical file (`--tool`): `pen` (default; `drawing_scene`, `InkPool`) or `brush` (`brush_scene`,
`BrushInk`, `configs/brush.json`; `docs/ur3_brush.md`). The choices are `TOOLS` of `drawing_rig.py`, which also holds
`pencil`; the script builds its `Workcell` without a pencil config, so `--tool pencil` stops in the worker with
`ValueError` ("workers [0] failed").

Steps: ink capacity = the longest sequence of the run; optional hold check (`--hold-check`); `--workers` spawned
processes take sequence positions from one queue, longest first, and write disjoint part files; `nvidia-smi` sampled
every second, with the run stopped when free device memory falls below 12,288 MiB or the run's processes exceed
4,096 MiB; `merge_parts(order_key="svg_index")`, `validate_file(require_painter=True)`, parts removed; optional
LeRobot export and `burger check --lerobot` in `.venv-lerobot-export` (`--export`); stored bytes per episode; optional
frame strips (`--frames`). Workers run with `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 1.

Outputs: `data/generated/ur3/<run>/<name>.canonical.h5`, `data/generated/ur3/<run>/lerobot/<name>/`, and under
`--obs-dir`: `generate_summary.json`, `episodes.csv`, `episode_bytes.csv`, `gpu_samples.csv`, `worker_<rank>.jsonl`,
`worker_<rank>.json`, `hold.json`, `export.log`, `check.json`, `frames/`.

### `scripts/compare_ink.py`

Per UR3 episode, matched to the ManiSkill episode `ep_<svg_index>` of
`data/generated/burger/maniskill/svg_samples/maniskill/svg_samples.canonical.h5` (SVG file names checked), in BURGER's
painter frame (xy):

- UR3 dots: `arrays/ink_dots_xyz` → `PainterFrame.to_painter` (origin `pen_tip_world[0] − pen_tip_painter[0]`) →
  `CanvasMap.to_burger` with the episode's `canvas_map`.
- ManiSkill dots: `obs/pen_tip_world[t]` at the rows where `obs/ink_count` rises, minus `pen_tip_world[0] −
  pen_tip_painter[0]`. The script checks that the count starts at 0, rises by at most 1 per row and that the rebuilt
  count equals the `ink_count` attribute.
- Pen-down targets: `arrays/burger_targets_painter` with z < 0.035 m.
- Chamfer distances UR3 ↔ ManiSkill, UR3 ↔ targets, ManiSkill ↔ targets; ManiSkill coverage (8 mm); tracking errors
  of both runs.

Outputs: `compare_ink.csv` (one row per SVG), `compare_ink.json` (min / p50 / p95 / max / mean per column, the five
largest UR3 ↔ ManiSkill distances).

## Measurements

Measured on 2026-11-19 with MuJoCo 3.17.0 (`.venv`), EGL rendering on the RTX 5090 while `ur3_cloth_sim` training held
15,062 MiB of it at 100 % load, 32-thread host. Raw output in `runs/burger/generator/`: `generate.log`, `time_generate.txt`,
`generate_summary.json`, `episodes.csv`, `episode_bytes.csv`, `gpu_samples.csv`, `worker_*.json[l]`, `hold.json`,
`export.log`, `check.json`, `compare_ink.csv`, `compare_ink.json`, `frames/`; the published-source run in
`runs/burger/generator/published_check/`.

### Hold at the teleoperation home

Drawing scene through `UR3DrawingEnv` (`hold.json`): `reset` at the right teleoperation home, then 20 steps (1 s) with
the right target at home; the left arm holds its home.

| Scene | Maximum joint error, left / right (rad) | Pen-tip displacement (m) |
|---|---|---|
| Drawing scene, `gravcomp` 1 on all arm and gripper bodies | 7.7e−14 / 6.3e−14 | 2.6e−14 |
| Arm scene, workcell `gravcomp` (`docs/ur3_scene.md`) | 3.916e−3 / 3.919e−3 | 4.058e−3 |

The closure errors after 1 s are 6.4e−12 (left) and 1.3e−12 (right) in lookup-command units. The largest joint error
at any of the 20 steps is 1.2e−13 rad. During the 132 drawing episodes the left arm stays within 4.1e−13 rad of its
home, and the right gripper's observed closure stays within 0.925342 … 0.925370 (command 0.925355).

### SVG samples: run

Input: the 132 SVG samples, BURGER generate defaults, "draw the sketch"; 9 workers; ink capacity 2,531.

| Quantity | Value |
|---|---|
| `validate_file(require_painter=True)` | 132 episodes, 150,296 steps, `agentview_rgb` + `eye_in_hand_rgb` |
| Generation wall time (spawn to last worker exit) | 158.2 s; 950 steps/s over the run |
| Worker setup (scene, renderers, IK) | 1.3 … 1.8 s |
| Steps/s per worker, episode loop only | 110.1 … 115.9 (sum of `EpisodeRunner.run` times) |
| Steps/s per worker, wall | 104.3 … 109.7 |
| Steps/s per episode, episode loop | 77.6 / 120.6 / 137.5 / 167.3 (min / p50 / p95 / max) |
| Canonical write per episode | 0.16 … 0.94 s, 57.6 s of 1,392 s worker time |
| Merge and validation | 1.5 s |
| Peak RSS per worker | 1,651 … 1,900 MiB |
| GPU memory per worker (EGL, two renderers) | 426 MiB, constant through the run |
| GPU memory of the run, peak | 3,834 MiB (9 workers; the main process lists none) |
| Device memory used, peak; minimum free | 19,013 MiB; 13,594 MiB |
| Wall time of the whole script | 670 s, of which LeRobot export 437.6 s and `burger check` 71.1 s |

Each worker drew 14–15 episodes. A worker is one CPU-bound process at 100 % of a core.

### SVG samples: disk

| Quantity | Value |
|---|---|
| `svg_samples.canonical.h5` | 6,137,230,786 B |
| Stored bytes per episode | 17.1 / 46.0 / 79.1 / 104.5 MB (min / p50 / p95 / max), mean 46.5 MB |
| Stored bytes per row | 39,661 / 40,632 / 41,816 / 42,268 B; pooled 40,814 B |
| Images per row | raw 403,200 B, stored 40,390 B (lzf, 9.98×) |
| Non-image data per row | 424 B |
| LeRobot export `lerobot/svg_samples/` | 533,247,763 B (videos 522.9 MB, Parquet 10.0 MB), 3,548 B per row |

### LeRobot export readback

`burger check --expected_episodes 132 --lerobot` passes: all 150,296 rows of `observation.state` and `action` equal
`painter_state_action` of the canonical file (atol 1e−6), and the first, middle and last frame of each episode decode
as RGB. `meta/info.json`:

| Field | Value |
|---|---|
| Episodes / frames / fps | 132 / 150,296 / 20 |
| `observation.image` | video, (180, 320, 3), AV1 yuv420p |
| `observation.wrist_image` | video, (240, 320, 3) |
| `observation.state` | float32 (8): `pen_tip_x`, `pen_tip_y`, `pen_tip_z`, `eef_qw`, `eef_qx`, `eef_qy`, `eef_qz`, `previous_end` |
| `action` | float32 (8): `target_x`, `target_y`, `target_z`, `target_rx`, `target_ry`, `target_rz`, `pen_gripper`, `end` |
| Other features | `timestamp` float32, `frame_index`, `episode_index`, `index`, `task_index` int64 |
| Tasks / videos | 1 / 264 |
| `robot_type` | `panda` |

### SVG samples: per-episode results

Over the 132 episodes, min / p50 / p95 / max (`episodes.csv`, `compare_ink.csv`). Tracking errors are after-step
pen-tip errors in the UR3 frame; "BURGER units" divides them by s = 0.5.

| Quantity | min | p50 | p95 | max |
|---|---|---|---|---|
| Steps | 426 | 1,131.5 | 1,903.5 | 2,531 |
| Tip error mean (mm) | 1.22 | 2.21 | 2.87 | 3.13 |
| Tip error p95 (mm) | 1.65 | 5.64 | 5.92 | 6.00 |
| Tip error max (mm) | 5.65 | 6.01 | 6.10 | 6.16 |
| Tip error pen-down mean (mm) | 0.90 | 1.67 | 1.81 | 1.88 |
| Tip error mean, BURGER units (mm) | 2.45 | 4.43 | 5.74 | 6.26 |
| Tip error p95, BURGER units (mm) | 3.31 | 11.28 | 11.85 | 11.99 |
| ManiSkill run: tip error mean (mm) | 2.75 | 5.02 | 6.37 | 6.88 |
| ManiSkill run: tip error p95 (mm) | 3.64 | 11.66 | 12.18 | 12.35 |
| IK non-converged steps | 0 | 0 | 0 | 0 |
| Steps with arm contacts | 0 | 0 | 0 | 0 |
| Ink dots | 382 | 894.5 | 1,646.5 | 2,045 |
| Ink coverage (4 mm) | 1 | 1 | 1 | 1 |
| Max commanded joint speed (rad/s) | 0.358 | 0.374 | 0.424 | 0.448 |
| Max commanded tip speed (m/s) | 0.075 | 0.079 | 0.080 | 0.080 |
| Min elbow bend (°) | 68.6 | 81.8 | 90.8 | 93.6 |
| Min wrist-axis distance (m) | 0.133 | 0.154 | 0.184 | 0.205 |
| Chamfer UR3 ink ↔ ManiSkill ink, BURGER frame (mm) | 0.058 | 0.155 | 0.270 | 0.319 |
| Chamfer UR3 ink ↔ pen-down targets, BURGER frame (mm) | 0.542 | 0.974 | 1.028 | 1.049 |
| Chamfer ManiSkill ink ↔ pen-down targets (mm) | 0.514 | 0.929 | 0.976 | 0.997 |

- No step violates a speed limit or leaves the rig boundary: 0 joint- and tip-speed violations, 0 steps below or in
  the band of the elbow and wrist-axis limits, in every episode. The commanded wrist_3 stays within −0.857 …
  −0.067 rad.
- In every episode the UR3 dot count equals the number of pen-down targets and the ManiSkill dot count (122,639 dots
  in total).
- The first step's error is at most 0.10 mm (the arm starts at the first target's IK solution). The largest error of
  an episode falls on a step at constant target height in 124 episodes and on a vertical step in 8. The mean error
  of steps 0 … T − 2 recomputed from the recorded pen tips of rows 1 … T − 1 differs from the `tip_error_mean`
  attribute (steps 0 … T − 1) by at most 8.6e−6 m.
- The largest UR3 ↔ ManiSkill Chamfer distances: zebra 0.319, duck 0.314, bottlecap 0.310, frog 0.292, grapes
  0.283 mm.
- The measured joints lag the commanded ones by at most 0.032 rad one step later.

### Frames

`runs/burger/generator/frames/<category>_cam_high.png` and `<category>_wrist.png` for `alarm_clock`, `guitar` and `train`: rows
0, T/4, T/2, 3T/4 and T − 1 side by side (alarm_clock 0, 270, 540, 809, 1079; guitar 0, 290, 579, 868, 1158; train 0,
400, 799, 1198, 1598). In `cam_high` the paper and the drawing lie in the lower left, in front of the right arm; the
left arm stays at home on the right. In the wrist image the pen is at the image centre, the gripper fills the upper
half, and the drawing grows on the paper below the pen.

### Published source

`generate_ur3.py published` on the first 18 episodes (0 … 17) of `painter-libero-single-v6/guitar`, 9 workers, with
export (`runs/burger/generator/published_check/`): language "draw a guitar"; 18 episodes, 22,148 steps, `validate_file` and
`burger check --lerobot` pass. 858 / 1,241 / 1,418 steps (min / p50 / max).

| Quantity | Value |
|---|---|
| Steps/s over the run; per worker, episode loop | 906; 118.1 … 120.6 |
| Peak RSS per worker; GPU per worker | 1,428 … 1,484 MiB; 426 MiB |
| Stored bytes per row | 40,796 … 41,114; pooled 40,941 B (images 9.95×) |
| LeRobot export | 77,896,097 B, 3,517 B per row; 65.6 s |
| Tip error mean / p95 / max (mm) | 2.17 … 2.70 / 5.64 … 5.67 / 5.91 … 6.11 |
| IK non-converged, contacts, limit violations | 0 |
| Ink coverage | 1 in every episode |
| Min elbow bend; max joint speed | 59.1°; 0.485 rad/s |

## Reproduction

From the repository root:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --run svg_samples --name svg_samples --workers 9 \
    --obs-dir runs/burger/generator --hold-check --export --frames alarm_clock,guitar,train
.venv/bin/python scripts/compare_ink.py
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py published \
    --dataset-dir data/burger_hf/painter-libero-single-v6/guitar --category guitar --episodes 18 \
    --run phase6_published_check --name guitar --workers 9 --obs-dir runs/burger/generator/published_check --export
```

Nine workers hold 3,834 MiB of GPU memory, within the 4 GB budget of `PROJECT.md`. The published-source run's
canonical file and export are not kept; its measurements are in `runs/burger/generator/published_check/`.

## Batch

`scripts/generate_ur3_batch.sh` draws the 10 categories of `painter-real/real_10class_100` (alarm_clock, backpack,
bicycle, birthday_cake, butterfly, elephant, guitar, horse, police_car, train; checked against its
`meta/tasks.jsonl`), the first 100 episode indices of each category's `painter-libero-single-v6` directory, read whole.
Run `libero_real10`: one canonical file per category, `data/generated/ur3/libero_real10/<category>.canonical.h5`, its
language the episodes' task ("draw a <category>"), and the LeRobot export
`data/generated/ur3/libero_real10/lerobot/<category>/`. Raw output: `runs/burger/batch/`.

Commands:

- `project`: rows of the selected episodes (`meta/episodes.jsonl`) times the bytes per row of the published-source
  run of Phase 6 (canonical 40,941 B, LeRobot export 3,517 B); `projection.json`; exit status 2 unless the projection
  lies below 150 GB.
- `run [category ...]`: `project`; then per category `generate_ur3.py published --episodes 100` without `--export`,
  with 9 workers, or fewer when the device's free memory minus 12,288 MiB and a 512 MiB margin does not hold 426 MiB
  per worker; then, in the background and after the previous category's export has finished, BURGER's LeRobot export
  and `burger check --lerobot`, beside the next category's generation. Device memory is sampled every second
  (`gpu_device.csv`); each step's start and end go to `timeline.csv`. Then `summary`.
- `summary`: `categories.csv` and `batch_summary.json`: per category the episodes written, the episodes with IK
  non-convergence, rig-boundary or speed violations, band entries and arm contacts, tip error p95, coverage, the
  Chamfer distance from the UR3 ink to the pen-down targets in BURGER's painter frame (as `compare_ink.py`), disk
  bytes, times, GPU peaks and the `burger check` result; totals over the batch.

### Projected size

Recorded before the batch (`runs/burger/batch/projection.json`):

| Category | Rows of the first 100 episodes | Longest episode |
|---|---:|---:|
| alarm_clock | 145,470 | 2,318 |
| backpack | 200,058 | 2,566 |
| bicycle | 143,191 | 1,772 |
| birthday_cake | 131,604 | 1,875 |
| butterfly | 106,897 | 1,334 |
| elephant | 150,914 | 2,066 |
| guitar | 115,253 | 1,418 |
| horse | 168,290 | 2,179 |
| police_car | 162,466 | 2,301 |
| train | 193,102 | 2,515 |
| Total | 1,517,245 | |

Projection: canonical 62.12 GB + LeRobot export 5.34 GB = 67.45 GB, below the 150 GB stop rule.

### Results

Run `libero_real10` (`runs/burger/batch/categories.csv`, `batch_summary.json`, `timeline.csv`, `gpu_device.csv`). The
language of each file is the published task string verbatim (`meta/tasks.jsonl`), e.g. "draw a alarm clock".

| Category | Episodes | Steps | Workers | Tip error p95, p50 / max (mm) | Coverage, min | Chamfer to targets, p50 / max (mm) | Min elbow (°) | Max joint speed (rad/s) | Canonical (GB) | Export (GB) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| alarm_clock | 100 | 145,470 | 9 | 5.66 / 6.00 | 1.000 | 0.96 / 1.01 | 43.6 | 0.623 | 6.05 | 0.55 |
| backpack | 100 | 200,058 | 9 | 5.63 / 5.84 | 1.000 | 0.64 / 1.02 | 52.0 | 0.526 | 8.25 | 0.73 |
| bicycle | 100 | 143,191 | 8 | 5.64 / 5.66 | 1.000 | 0.69 / 0.83 | 66.2 | 0.456 | 5.88 | 0.52 |
| birthday_cake | 100 | 131,604 | 8 | 5.65 / 5.98 | 1.000 | 0.94 / 1.03 | 56.6 | 0.498 | 5.42 | 0.48 |
| butterfly | 100 | 106,897 | 8 | 5.64 / 5.66 | 1.000 | 0.99 / 1.01 | 60.5 | 0.478 | 4.38 | 0.39 |
| elephant | 100 | 150,914 | 7 | 5.66 / 5.98 | 1.000 | 0.96 / 0.98 | 47.6 | 0.560 | 6.27 | 0.57 |
| guitar | 100 | 115,253 | 8 | 5.65 / 5.89 | 1.000 | 0.68 / 1.00 | 56.6 | 0.497 | 4.72 | 0.40 |
| horse | 100 | 168,290 | 9 | 5.66 / 5.94 | 1.000 | 0.96 / 1.00 | 48.2 | 0.554 | 7.09 | 0.65 |
| police_car | 100 | 162,466 | 9 | 5.85 / 5.96 | 1.000 | 1.00 / 1.04 | 55.9 | 0.501 | 6.64 | 0.59 |
| train | 100 | 193,102 | 9 | 5.66 / 5.94 | 1.000 | 0.80 / 1.02 | 41.2 | 0.625 | 7.93 | 0.70 |

- Episodes with IK non-convergence, rig-boundary or speed violations, elbow or wrist-axis band entries, or arm contacts: 0 of 1000.
- `burger check --lerobot` passes for all 10 categories: every numeric row matches, and each episode's start, middle and end video frames decode. The LeRobot exports hold 1,000 episodes and 1,517,245 frames.
- Disk: canonical 62.63 GB, LeRobot export 5.58 GB, 68.21 GB for the run directory, against the projected 67.45 GB.
- Wall time 92.1 min. Generation took 23.1 min; export (76.9 min) and `burger check` (12.6 min) ran in the background beside the next category's generation.
- Generation throughput was 829–1,493 steps/s per category, with 7–9 workers. The worker count drops below 9 when the device's free memory cannot hold another 426 MiB above the 12,288 MiB reserve and a 512 MiB margin.
- GPU: this run peaked at 3,834 MiB. Device peak use was 19,900 MiB with the `ur3_cloth_sim` training running, and minimum free memory was 12,707 MiB over 5,448 one-second samples.
