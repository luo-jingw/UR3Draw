# Plan

Plan Status: approved

# Problem

## Current

- Brush writing (schemes C and D, `docs/brush_learning.md`): the fovea residual reads simulator internals at every
  step.
  - The 9-entry bristle state is read directly. It holds the pressed flag, contact offset (2), bend direction (2),
    press level, depth and lean (2).
  - The ink context and fovea patches are cropped from the exact paper raster: top-down, unoccluded, binary, aligned
    to the handle without error.
- Sketch (`docs/sketch_planning.md`): the loop planner reads the ideal replay ink by default. Camera feedback
  through `cam_high` and `PaperView` exists behind `--feedback camera`.
- Pencil press depth is open loop from the exact paper top and the exact tip length after sharpening (the tip site
  moves back by the known shortening).
- The scene has no force sensor. The pencil force exists only inside the ink model (holder stiffness × penetration).
  The brush model has no force.

## Problem

The controllers of both tools use information a real UR3 workcell cannot measure, so their results overstate what the
real arm can do. The two tools' observations are: what the cameras see; what a force sensor measures; and the commanded
or encoder poses.

## Goal

- Add a simulated force sensor whose readings carry the errors of a real one.
- Feed the brush student and the sketch loop only from camera images, that force sensor and the joint/pose
  readings.
- Measure the IoU, darkness and tracking cost of the change against the privileged versions.
- Brush writing as a pipeline that runs on what the workcell measures:
  - the paper lies anywhere on the table and may move in the plane after each stroke;
  - the paper is located by camera before each stroke;
  - characters follow a given direction and stay consistent;
  - the paper height is calibrated before writing;
  - the existing privileged student runs on inputs reconstructed from the sensors (alignment): a paper-frame ink
    map from the camera, and a simulated twin of the brush driven by the commanded poses, corrected by the camera;
  - the sensitivity of each route to a brush model that differs from the real brush is measured;
  - the brush's footprint parameters are identified from calibration strokes written before the characters, and the
    twin, scheme D and the student use the identified brush;
  - the parts that need semantic judgement go to an agent;
  - the camera images and the videos are rendered by Isaac Sim, close to the real workcell's look, and every
    perception step is measured on them;
  - the glyph's shape is led by an agent that edits it as SVG and judges results by comparison; IoU against the
    agent's SVG measures only how faithfully the brush executes it;
  - every 2–3 characters the brush visits an ink station (dip and groom).
  - the strokes come from the stroke network (`smp3c`, `docs/stroke_net.md`): each stroke of the agent's design
    is written from the network's actions, moved rigidly (shift and turn, no scaling) onto the stroke's place on
    the sheet; characters keep the 70 mm em box the network was trained on; the workcell is the simulated one;
    a written character is reported (IoU, overlay), not rewritten.
  First a run-through to look at, then the metrics.

# Structure

## Modules

- Force sensor: a wrist six-axis F/T between `tool0` and the gripper. Its wrench is the payload's gravity and inertia
  from MuJoCo, plus the tool's contact force from the pencil or brush model, with noise, bias drift and tare.
- Wrist view: the D405 image of the paper around the brush, rectified onto the canvas grid from the tool pose and
  hand-eye extrinsics, with a mask of the pixels hidden by the brush, the gripper or the image border.
- Batch camera model: the same patches made on the GPU from the canvas ink for training, checked against the wrist
  view's renders.
- Sensed brush observation: the student's input without bristle internals (force reading, commanded depth, lean,
  previous action, plan rows) and the camera patches.
- Sketch sensing: camera feedback by default, and the press depth closed on the force reading instead of the exact
  tip length.
- Paper sheet: the paper's in-plane pose on the table, owned by one object. The paper geom, its texture and the
  brush ink's raster follow the pose; shifts are applied between strokes.
- Paper localization: the paper's pose estimated from a `cam_high` image (corners), and the glyph layout along a
  given direction in the paper's frame.
- Ink station: a dish beside the paper; a visit dips and grooms, and resets the bristle state.
- Height calibration: circles at a ladder of commanded heights on a margin of the paper; the paper top from the
  wrist camera's line width per circle and from the force reading per circle, each extrapolated to zero.
- Brush mismatch: brush configs whose footprint parameters differ from the nominal ones by a given relative scale;
  world offsets (paper height, hand-eye transform).
- Twin rollout: two GPU brushes in lockstep, the world (mismatched) and the twin (nominal), driven by the same
  commanded poses; the policy's inputs come from the world (oracle), the twin, the sensors, or a reconstruction.
- Camera ink map: the wrist camera's readings accumulated in the paper frame (latest valid reading per cell, a
  hover reading before each stroke), on the GPU for evaluation and from rendered images on the arm.
- Fused ink map: the camera map where the camera has seen the cell since the twin last inked it, the twin's ink
  elsewhere.
- Brush identification: a calibration pattern of strokes (depth ladder, speeds, turns, holds, flicks, leaned lines)
  written before the characters; the footprint factors fitted so that the simulated pattern matches the observed
  ink; the identifiability of each factor from the pattern.
- Isaac renderer: a render server in the Isaac Sim environment that mirrors the MuJoCo scene; the pipeline's
  camera images come from it through the same renderer interface as MuJoCo's.
- Glyph SVG: the glyph as SVG, one outline and one median per stroke in writing order; the agent's editing surface,
  executed by scheme D.
- Net glyph planner: a glyph design (one SVG per stroke, in writing order) to the glyph's rows on the 100 mm
  canvas: each stroke normalised (`StrokeFrame`), the network's knots, `StrokeRows`, the strokes joined by
  `GlyphWriter`; with the twin's predicted ink and IoU and the canvas target.
- Run directory: the files the steps hand to each other: `calibration.json` (camera poses, paper pose, paper
  top, residuals), `layout.json` (each character's cell in the paper frame), `designs/<char>/`, `rows/<char>.npy`,
  `report/`, `log.jsonl`, videos.
- Glyph review: each written character read by camera in the paper frame and set against its design (IoU,
  overlay), reported per character; the scorer's raster IoU beside it.
- Skills: the steps as agent skills (calibration, glyph design and stroke order, layout, writing, review, video,
  the whole sheet), each reading and writing the run directory.

## Responsibilities

## State Ownership

# Interface

## Interfaces

## Inputs

## Outputs

## State Changes

# Flow

## Main Flow

# Code Mapping

## Modules

## Interfaces

## State

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

A wrist six-axis force sensor in the pencil and brush scenes. Its readings are the payload wrench plus the tool
contact wrench, with a noise model, at the control rate. The brush gets a contact-force model.

### Files

`ur3_draw/runtime/{force_sensor,payload_model,tool_contact,pencil_contact,brush_contact}.py`,
`ur3_draw/config/{force_sensor_config,brush_contact_config}.py`, `configs/{force_sensor,brush_contact}.json`,
`ur3_draw/runtime/{drawing_env,drawing_rig}.py`, `scripts/check_force_sensor.py`, `docs/force_sensor.md`.

### Structures

### Affected Modules

### Dependencies

### Observation

Static and moving readings against the payload masses and the contact force the ink model applies; the noise and
bias statistics after a tare.

## Phase 2

Phase Status: completed

Round: 1

### Goal

The wrist camera's view of the paper during brush writing: render `wrist_cam`, rectify onto the canvas grid around
the handle, mask what the brush and gripper hide.

### Files

`ur3_draw/runtime/{wrist_view,wrist_mask}.py`, `configs/wrist_view.json`, `ur3_draw/brush_learning/arm_stepper.py`
(`world_xy`), `scripts/check_wrist_view.py`, `docs/wrist_view.md`.

### Structures

### Affected Modules

### Dependencies

### Observation

On arm runs of saved glyph rows:
- the visible fraction of the fovea and context windows per step;
- the registration error against the exact raster;
- the read darkness against the exact ink.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Batch camera model for training: GPU patches from the canvas ink with the wrist view's geometry, resolution,
occlusion and noise.

### Files

`ur3_draw/brush_learning/gpu_wrist_view.py`, `ur3_draw/runtime/wrist_geometry.py`, `configs/wrist_geometry.npz`,
`scripts/write_wrist_geometry.py`, `scripts/check_gpu_wrist_view.py`, `docs/wrist_view.md` → GPU reading.

### Structures

### Affected Modules

### Dependencies

Phase 2.

### Observation

Patch-by-patch agreement with the wrist view's renders on the same steps; cost per batch step.

## Phase 4

Phase Status: completed

Round: 3

### Goal

The brush student on sensed observations: no bristle internals, camera patches instead of the raster, the force
reading, in small runs with ablations of the state and the patches, then on the full pool
(`runs/brush_learning/six_axis/sensed/full.sh`; `docs/brush_learning.md` → Sensed observation).

### Files

`ur3_draw/brush_learning/{plan_observer,sensed_observation,observer_choice}.py`; observer factory in
`gpu_plan_observation.py`, `gpu_plan_rollout.py`, `plan_scale_trainer.py`; channels in `fovea_policy.py`,
`stroke_policy.py`; `scripts/brush_learning_plan_scale.py`, `scripts/brush_learning_heldout_eval.py`,
`scripts/brush_learning_arm_policy.py`.

### Structures

### Affected Modules

### Dependencies

Phases 1 and 3.

### Observation

- Held-out whole-glyph and per-stroke IoU against the privileged student `ei_s1_dart`.
- Arm runs that render the real wrist view at every step.

## Phase 5

Phase Status: completed

Round: 2

### Goal

Sketch on sensors: camera feedback by default, and the pencil depth closed on the force reading. The controller does
not know the tip shortening after sharpening or the exact paper top.

### Files

`ur3_draw/runtime/force_loop.py`, `episode_runner.py`, `drawing_rig.py` (`paper_offset`, `physical_canvas`),
`pencil_setup.py` (`length_known`), `pencil_ink.py` (`physical_tip`), `pencil_contact.py`;
`ur3_draw/sketch_planning/{press_force,camera_source,sketch_episode}.py`; `scripts/write_sketches.py`;
`docs/force_sensor.md` → Force loop, `docs/sketch_planning.md` → Sensed copy, `docs/ur3_pencil.md`.

### Structures

### Affected Modules

### Dependencies

Phase 1.

### Observation

Arm copies with grades, wear and sharpening:
- force error and darkness against the open-loop copy;
- strokes and rows against the replay-fed loop.

## Phase 6

Phase Status: completed

Round: 4

### Goal

Paper sheet: the paper's in-plane pose (x, y, rotation) on the table. The paper geom, its texture and the brush ink's
raster follow it, and a shift model moves it after each stroke.

### Files

`ur3_draw/runtime/paper_sheet.py`, `brush_ink.py` (paper frame, `reset_bristles`, `raster`), `drawing_rig.py`,
`ur3_draw/brush/paper_raster.py` (`px_to_world`), `scripts/check_paper_sheet.py`, `docs/brush_pipeline.md`.

### Structures

### Affected Modules

### Dependencies

### Observation

The ink stays on the paper through shifts: the render and the raster agree after moves.

## Phase 7

Phase Status: completed

Round: 5

### Goal

Paper localization from `cam_high` and the layout of characters along a given direction in the paper's frame. The
controller's canvas-to-world map follows the estimate before each stroke.

### Files

`ur3_draw/runtime/paper_locator.py`, `ur3_draw/brush_pipeline/{sheet_layout,glyph_frame}.py`, `docs/brush_pipeline.md`.

### Structures

### Affected Modules

### Dependencies

Phase 6.

### Observation

Pose estimate against the true pose; character placement in the paper frame against the layout.

## Phase 8

Phase Status: completed

Round: 5

### Goal

Ink station: a dish beside the paper, and a visit every N characters that dips, grooms and resets the bristle
state.

### Files

`ur3_draw/config/ink_station_config.py`, `configs/ink_station.json`, `ur3_draw/scene/ink_station_spec.py`,
`scene_factory.py`, `drawing_rig.py` (`ink_station`), `ur3_draw/brush_pipeline/ink_visit.py`.

### Structures

### Affected Modules

### Dependencies

Phase 6.

### Observation

The visit is reachable and collision-free. A character written after a visit equals one written from a fresh brush.

## Phase 9

Phase Status: completed

Round: 6

### Goal

Run-through: several characters along a direction on a shifting paper, localized before each stroke, with ink
visits. The strokes are the existing per-stroke optimised rows. Video and logs for review.

### Files

`ur3_draw/brush_pipeline/{paper_shift,sheet_writer}.py`, `scripts/brush_sheet_run.py`, `docs/brush_pipeline.md`.

### Structures

### Affected Modules

### Dependencies

Phases 7 and 8.

### Observation

The video, the final sheet, and the true and estimated paper poses per stroke.

## Phase 10

Phase Status: completed

Round: 7

### Goal

Paper-height calibration (A): before writing, circles at a ladder of commanded heights on a margin of the paper; the
paper top estimated from the wrist camera's line width per circle (extrapolated to zero width) and from the mean
normal force per circle (extrapolated to zero force). The writer maps depths from the estimate.

### Files

`ur3_draw/brush_pipeline/height_calibration.py` (new), `ur3_draw/brush_pipeline/sheet_session.py` (new: the
workcell setup shared by the two scripts), `ur3_draw/brush_pipeline/sheet_writer.py`,
`scripts/brush_height_calibration.py` (new), `scripts/brush_sheet_run.py`, `docs/brush_pipeline.md`.

### Structures

`HeightCalibration` (circle rows, inspection pose, per-circle readings, fits), `HeightEstimate`.

### Affected Modules

Brush pipeline.

### Dependencies

Phase 9.

### Observation

Estimate error (mm) of the camera and the force readings at paper offsets from −0.3 to +2 mm; arm time of the
calibration.

## Phase 11

Phase Status: completed

Round: 7

### Goal

Brush-model mismatch and the twin (D): a GPU rollout of two brushes in lockstep, the world (perturbed footprint
parameters, a paper-height offset, a hand-eye error of the wrist camera) and the twin (nominal), both driven by the
commanded poses. The policy observes the world (oracle), the twin, or the sensors. Measured: the plan, scheme D's rows
(open loop), the privileged student (oracle and twin) and the sensed student.

### Files

`ur3_draw/brush_learning/brush_mismatch.py` (new), `ur3_draw/brush_learning/input_source.py` (new: the input
sources' protocol, the world and twin sources), `ur3_draw/brush_learning/twin_rollout.py` (new),
`ur3_draw/brush_learning/sensed_observation.py`, `ur3_draw/brush_learning/gpu_wrist_view.py`,
`scripts/brush_alignment_eval.py` (new), `docs/brush_learning.md`, `docs/wrist_view.md`.

### Structures

`BrushMismatch`, `mounted_geometry`, `TwinRollout`, `TwinRecord`, `InputSource` (`WorldSource`, `TwinSource`).

### Affected Modules

Brush learning (evaluation only; training unchanged).

### Dependencies

None.

### Observation

Held-out IoU (192 glyphs; scheme D's rows on its 64 held-out hanzi) per method at brush mismatch 0, 5, 10 and 20 %
(4 draws each), paper-height offsets up to ±0.5 mm and hand-eye errors of 0.5 and 1 mm. With no mismatch the twin's
inputs equal the oracle's and the rollout equals `GpuPlanRollout`'s.

## Phase 12

Phase Status: completed

Round: 8

### Goal

Paper-frame ink map from the camera (B): the wrist camera's readings accumulated per canvas cell (the latest valid
reading; the self mask excluded) with a hover reading before each stroke; the privileged student reads its patches
from the map. GPU version for the evaluation; CPU version from rendered wrist images for the arm.

### Files

`ur3_draw/brush_learning/camera_ink_map.py` (new), `ur3_draw/runtime/paper_ink_map.py` (new),
`ur3_draw/brush_learning/twin_rollout.py`, `scripts/brush_alignment_eval.py`, `scripts/check_ink_map.py` (new),
`docs/brush_learning.md`, `docs/wrist_view.md`.

### Structures

`CameraInkMap`, `PaperInkMap`.

### Affected Modules

Brush learning, runtime.

### Dependencies

Phase 11.

### Observation

Map error against the raster (all ink, the ink of the last five rows); the GPU map against the map from rendered
images on 3 glyphs on the arm; held-out IoU of the privileged student on the map, on the grid of Phase 11.

## Phase 13

Phase Status: completed

Round: 9

### Goal

Twin with camera correction (C): the ink map is the camera's reading where the camera has seen a cell since the twin
last inked it, the twin's ink elsewhere; the bristle state is the twin's. The privileged student is unchanged.

### Files

`ur3_draw/brush_learning/fused_ink_map.py` (new), `ur3_draw/brush_learning/twin_rollout.py`,
`scripts/brush_alignment_eval.py`, `docs/brush_learning.md`.

### Structures

`FusedInkMap`.

### Affected Modules

Brush learning.

### Dependencies

Phase 12.

### Observation

Held-out IoU on the grid of Phase 11 against the oracle, the twin alone, the camera map alone and the sensed
student.

## Phase 14

Phase Status: completed

Round: 10

### Goal

Brush identification, identifiability first. A calibration pattern written before the characters; the footprint
factors of `BrushMismatch` fitted by evolution strategies in the CPU stepper so that the simulated pattern ink
matches the observed one (exact ink first, then the camera's reading). Which factors matter for the glyphs, and which
the pattern determines.

### Files

`ur3_draw/brush_learning/calibration_pattern.py` (new), `ur3_draw/brush_learning/brush_identifier.py` (new),
`ur3_draw/brush_learning/brush_mismatch.py`, `scripts/brush_identify.py` (new), `docs/brush_learning.md`.

### Structures

`CalibrationPattern`, `BrushIdentifier`, `Identification`.

### Affected Modules

Brush learning (evaluation only).

### Dependencies

Phase 11.

### Observation

- Per factor at ±10 and ±20 %: the IoU of the plan's and scheme D's rows (which factors matter).
- Per factor: the pattern ink's change and its correlation with the other factors' (identifiability).
- On the grid's 10 % and 20 % draws: the factors' errors after the fit; the IoU between the world's ink and the
  twin's on glyph rows the fit did not see, with the nominal and with the identified brush.

## Phase 15

Phase Status: completed

Round: 11

### Goal

The identified brush in use: the twin of `TwinRollout` with the identified brush, and scheme D's rows optimised
again on it.

### Files

`scripts/brush_alignment_eval.py`, `scripts/brush_learning_stroke_teachers.py`, `docs/brush_learning.md`.

### Structures

### Affected Modules

Brush learning, brush pipeline.

### Dependencies

Phase 14.

### Observation

Held-out IoU under the grid's draws: twin and fused with the nominal and the identified brush; scheme D from the
nominal and from the identified brush, written by the world brush.

## Phase 16

Phase Status: pending

Round: 12

### Goal

A student for a varying brush: the privileged student trained with a fresh `BrushMismatch` draw per collected
glyph, with and without the factors as an input (the identified ones at evaluation).

### Files

`ur3_draw/brush_learning/plan_scale_trainer.py`, `scripts/brush_learning_plan_scale.py`, `docs/brush_learning.md`.

### Structures

### Affected Modules

Brush learning.

### Dependencies

Phase 14.

### Observation

Held-out IoU on the grid's draws against the nominal-trained student, oracle and twin inputs.

## Phase 17

Phase Status: completed

Round: 14

### Goal

One calibration session on the sheet, the cameras first (ISSUE-079). It fits the cameras and the paper from the
run's own sensing, and the rest of the run reads only the fitted values. The brush factors on the sheet are
Phase 26.
- What is off in the scene:
  - `cam_high` is off the layout's fitted pose;
  - the wrist camera is off the model's hand-eye transform;
  - the paper is thicker than assumed.
- Steps, in this order:
  1. Wrist camera hand-eye, before anything is written:
     - the arm takes N poses above the paper;
     - at each pose the wrist camera's depth image (Phase 21) and colour image give the paper's top plane and its
       edges in the camera frame;
     - the hand-eye transform and the fixed paper pose are fitted jointly, with the flange poses from the joints'
       forward kinematics.
  2. `cam_high` pose by PnP from the paper corners located by the calibrated wrist camera.
  3. Paper pose and paper top:
     - the paper pose by `cam_high` with its fitted pose;
     - the paper top from the ladder's line widths, then `cam_high` fitted again on it.
- Consumers:
  - the locators: the `cam_high` pose and the paper top;
  - `WristView`: the hand-eye transform and the paper top.

### Files

- `ur3_draw/runtime/paper_locator.py`, `ur3_draw/runtime/wrist_view.py`: the believed camera pose as an input, apart
  from the scene's.
- `ur3_draw/runtime/camera_offset.py` (new): `CameraOffset`, the scene's cameras moved off the model.
- `ur3_draw/brush_pipeline/hand_eye_calibration.py`, `cam_high_calibration.py`, `sheet_camera_calibration.py`
  (new): steps 1 and 2.
- `ur3_draw/brush_pipeline/sheet_session.py`: the believed poses, `set_cameras`.
- `scripts/brush_sheet_student.py` (`--calibrate-cameras`), `scripts/brush_camera_calibration.py` (new).
- `docs/brush_pipeline.md` → Camera calibration, `docs/wrist_view.md`.

### Structures

`CameraCalibrationResult` (`sheet_camera_calibration.py`). The fitted poses are owned by `SheetSession`
(`set_cameras`); the locators and `WristView` read them.

### Affected Modules

Brush pipeline, runtime camera readers.

### Dependencies

Phases 14, 19 and 21.

### Observation

Per injected camera error, without and with the session:
- errors left in the camera poses and the paper top;
- the paper pose error;
- the sensed student's glyph IoU;
- the session's arm time.

## Phase 19

Phase Status: completed

Round: 12

### Goal

One glyph on the sheet without privileged inputs. The paper lies off its nominal pose and is thicker than
assumed. It is located by camera and its height calibrated by the wrist camera. The sensed student then writes the
glyph closed loop. Its inputs are the rendered wrist image, the tared force sensor and the tool pose from the joints,
all in the frame of the estimated paper pose and paper top. A video of the run.

### Files

`ur3_draw/brush_pipeline/glyph_frame.py` (the inverse map: world tip and orientation to the canvas row),
`ur3_draw/brush_pipeline/sheet_student.py` (new: `SheetStudent`), `scripts/brush_sheet_student.py` (new),
`docs/brush_pipeline.md`.

### Structures

`SheetStudent`.

### Affected Modules

Brush pipeline (uses the brush-learning student and observer).

### Dependencies

Phases 4, 9 and 10.

### Observation

The glyph's IoU on the paper raster against its target; the paper pose and paper top errors; the rows and wall time;
the video.

## Phase 20

Phase Status: pending

Round: 19

### Goal

The fused route on the sheet, fed by the calibration sessions of Phases 17 and 26. The privileged student writes the glyph
closed loop:
- the bristle state is the twin's: the identified brush, driven by the commanded poses from the calibrated paper top;
- the ink is the fused map: the twin's ink, overwritten by the wrist camera's readings (`PaperInkMap`) projected
  through the fitted hand-eye.

### Files

`ur3_draw/brush_pipeline/sheet_twin_student.py` (new: `SheetTwinStudent`), `scripts/brush_sheet_student.py`,
`docs/brush_pipeline.md`.

### Structures

`SheetTwinStudent`.

### Affected Modules

Brush pipeline (uses the brush-learning twin, fused map and privileged student).

### Dependencies

Phase 26.

### Observation

The glyph's IoU of the fused route and of the sensed student under the same injected errors, with the session's
values and with the starting values.

## Phase 21

Phase Status: completed

Round: 13

### Goal

The wrist camera's depth image.
- `right/wrist_cam`'s depth is rendered by MuJoCo (the depth buffer of the offscreen render) at the D405's depth mode.
- A noise model follows the D405 datasheet: the depth error grows with the distance, and some pixels are invalid.
- On the paper at the hand-eye poses of Phase 17, the plane fitted from the noisy depth is compared with the rendered
  truth.

### Files

- `ur3_draw/runtime/depth_renderer.py` (new): `DepthRenderer`, the depth readout.
- `ur3_draw/runtime/depth_sensor_model.py` (new): `DepthSensorModel`.
- `configs/wrist_depth.json` (new): the datasheet values and their sources.
- `docs/wrist_view.md`.

### Structures

`DepthSensorModel`.

### Affected Modules

Runtime camera readers.

### Dependencies

None.

### Observation

- The depth error against the distance on the paper plane.
- The fitted plane's height and tilt errors per pose.

## Phase 22

Phase Status: completed

Round: 15

### Goal

Isaac Sim renders every camera image the pipeline reads and every video frame. MuJoCo keeps the physics, the brush
model, the ink and the force sensor.
- A render server in the Isaac Sim environment (`third_party/engines/isaacsim`, Python 3.12) holds a USD mirror of
  the MuJoCo scene: every visible geom as a prim, the paper raster as a dynamic texture, the tuft shaped by the
  footprint model.
- Per request it takes the geom poses, the changed region of the paper raster and the camera, and returns the RGB
  image, and the depth image for the wrist camera.
- The pipeline's renderers share one interface. `--renderer mujoco|isaac` picks the implementation in the sheet run
  and in the camera calibration check.

### Files

- `ur3_draw/runtime/image_renderer.py` (new): `ImageRenderer` protocol.
- `ur3_draw/runtime/camera_renderer.py`: the MuJoCo implementation.
- `ur3_draw/runtime/depth_renderer.py`: the true depth from the chosen renderer.
- `ur3_draw/isaac_render/` (new package): `scene_mirror.py` (`SceneMirror`, `TuftShape`, from
  `experiments/engine_compare/isaac_scene_render.py`), `render_messages.py` (request and reply), `render_server.py`
  (the server loop in the Isaac environment), `isaac_camera_renderer.py` (`IsaacCameraRenderer`, the client).
- `ur3_draw/brush_pipeline/sheet_session.py`, `scripts/brush_sheet_student.py`, `scripts/brush_camera_calibration.py`.
- `docs/isaac_rendering.md` (new).

### Structures

`ImageRenderer`, `RenderRequest`, `RenderReply`, `IsaacCameraRenderer`.

### Affected Modules

Runtime camera readers, brush pipeline, Isaac renderer (new).

### Dependencies

None.

### Observation

- Per camera and image size: time per frame, the server's GPU memory.
- World points (paper corners, tip site) projected into both renderers' images of one state: pixel distance between
  MuJoCo's and Isaac's.
- Ink written in one row visible in the next frame.
- The camera calibration check and a sheet run end to end with `--renderer isaac`: their numbers and wall time.

## Phase 23

Phase Status: completed

Round: 16

### Goal

The Isaac images look like the real workcell.
- Brush: the tuft as hair curves from the ferrule, bent by the footprint model, black and wet where inked; bamboo
  handle and metal ferrule materials.
- Ink and paper: ink density varying with press and speed, feathered edges, paper fibre texture. Display only: the
  scored ink stays the model's raster.
- Lighting: area lights and soft shadows; PBR materials for the arm, the gripper and the table.
- Cameras: sensor noise and exposure per camera (D405, `cam_high`).

### Files

- `ur3_draw/isaac_render/`: `scene_mirror.py`, `render_messages.py` (geom labels, simulation time),
  `isaac_camera_renderer.py`, `render_server.py`, `render_views.py` (per-camera exposure); new: `render_config.py`
  (`RenderConfig`), `materials.py` (`MaterialLibrary`), `procedural_textures.py`, `uv_meshes.py`, `ink_appearance.py`
  (`InkAppearance`), `tuft_shape.py` (`TuftShape`, `TuftFrames`), `brush_hair.py` (`HairTuft`), `camera_effects.py`
  (`CameraEffects`), `srgb.py`, `geom_label.py`.
- `configs/isaac_render.json` (new).
- `experiments/engine_compare/scene_replay_record.py` (labels, times), `isaac_scene_render.py` (the look),
  `scene_compare_video.py` (any number of columns).
- `scripts/isaac_render_check.py` (a failed `PaperView.corners` recorded instead of stopping the check).
- `docs/isaac_rendering.md`, `PROJECT.md` (the render server), `issues.md` (ISSUE-082, ISSUE-083).

### Structures

### Affected Modules

Isaac renderer.

### Dependencies

Phase 22.

### Observation

Stills and a comparison video of one recorded run: MuJoCo, Isaac as of Phase 22, Isaac as of this phase. Time per
frame.

## Phase 24

Phase Status: completed

Round: 17

### Goal

The sheet run reads only Isaac images. Each perception step is measured against its result on MuJoCo images and
repaired where it breaks:
- camera calibration (hand-eye, `cam_high` PnP);
- paper localization (`cam_high` corners, wrist);
- the height ladder's line widths;
- the wrist ink map (`PaperInkMap`) against the true ink;
- the sensed student's glyph.

### Files

- `ur3_draw/runtime/paper_view.py`: the paper as the largest convex bright component (`MIN_SOLIDITY`).
- `ur3_draw/runtime/wrist_view.py`: `WristCalibration.linear_light` and `grey`, the grey of linear intensity.
- `ur3_draw/brush_pipeline/sheet_session.py`: `wrist_calibration` per renderer (`WRIST_CALIBRATIONS`), the unit view in
  its grey space; `ur3_draw/brush_pipeline/height_calibration.py` (docstring).
- `configs/wrist_view.json` (`linear_light` false), `configs/wrist_view_isaac.json` (new).
- `scripts/brush_sheet_student.py` (the session's wrist calibration), `scripts/isaac_perception_check.py` (new).
- `docs/isaac_rendering.md`, `docs/wrist_view.md`, `docs/paper_view.md`, `docs/brush_pipeline.md`; `issues.md`
  (ISSUE-082, ISSUE-084).

### Structures

### Affected Modules

Runtime camera readers, brush pipeline.

### Dependencies

Phase 23.

### Observation

Per step: the error on MuJoCo images, on Isaac images, and on Isaac images after the repair.

## Phase 25

Phase Status: active

Round: 15

### Goal

A glyph-agnostic writer fed by an agent that designs the glyph as one SVG per stroke, from datasets and tools.
- Agent side (`ur3_draw/glyph_design/`, `scripts/glyph_design.py`): the agent does not write coordinates by hand.
  - Sources: Make Me a Hanzi strokes (outline and median per stroke, writing order) and the same strokes registered
    onto the project's fonts (`GlyphSourceSet`); the fonts' own outlines as reference images.
  - Tools: look a glyph up as a design (`GlyphDesign`: `stroke_NN.svg` per stroke, `design.json` for the order);
    preview it (strokes in colour, direction arrows, indices, overlay and IoU against a reference); edit one stroke
    (`StrokeEdit`: translate, scale, rotate, width, reverse); borrow a stroke from another glyph or font fitted onto a
    stroke's median ends; reorder; check the design against human writing habits (`WritingHabitCheck`: stroke count,
    order and direction against Make Me a Hanzi, each stroke's shape against its cnchar stroke type), run after
    every change so the agent reads it before handing the design over.
- Writer side (`MaskWriter`): its input is normalised masks in the canvas frame, no font, plan or policy.
  - `write_sequences`: per-stroke masks and medians in writing order (`StrokeSequence`, the design's strokes scaled
    together so the union's bounding box fills the 70 mm em box);
  - `write`: a whole-glyph mask, its strokes found by `MaskStrokes`;
  - then start rows (`MaskPathInit`) and scheme D's optimiser per stroke.
- Placement on the paper and the character's size belong to other skills (the sheet run's `GlyphFrame`).
- IoU against the design measures only how faithfully the brush executes it; the look is judged by comparison and
  by the user.
- Pilot: 永 and 武 from the Ma Shan Zheng registration, against the whole-mask route (the agent's hand-traced 永, 武's
  font raster) and scheme D (font strokes, planner and student start); then on the sheet.

### Files

`ur3_draw/glyph_design/` (new: `stroke_svg.py`, `glyph_design.py`, `stroke_edit.py`, `design_preview.py`),
`scripts/glyph_design.py` (new), `ur3_draw/brush_learning/norm_mask.py`, `glyph_svg.py`, `mask_strokes.py`,
`mask_path_init.py`, `mask_writer.py`, `stroke_sequence.py` (new), `scripts/mask_write.py` (new),
`scripts/brush_sheet_student.py` (`--target`), `docs/mask_writer.md` (new).

### Structures

`StrokeSvg`, `GlyphDesign`, `StrokeSequence`, `NormMask`, `MaskStroke`, `MaskPlan`, `MaskWriteResult`.

### Affected Modules

Glyph design (new), brush learning (glyph inputs, scheme D's optimiser), brush pipeline script.

### Dependencies

None.

### Observation

Per glyph: the design against its reference (IoU); the start rows' and the optimised rows' IoU against the design;
the same for the whole-mask route and scheme D; the sheet run of the optimised rows; time per glyph.

## Phase 26

Phase Status: pending

Round: 18

### Goal

The brush factors on the sheet, read from Isaac images. The scene's brush is a mismatch draw.
- `cam_high` refined with the brush tip held at M known points in the air, off the paper's plane.
- The calibration pattern (`CalibrationPattern`, which holds the ladder) written on a free strip and read by the
  wrist camera through the fitted hand-eye:
  - first the strokes' positions across their direction refine both camera poses; these positions do not depend on
    the brush's lag;
  - then `BrushIdentifier` fits the factors. A mount error shifts the ink along a stroke as the lag factors do, so
    this fit follows the camera refinement.
- Consumers: the twin reads the brush factors.

### Files

`ur3_draw/brush_learning/brush_identifier.py` (readings from rendered images),
`ur3_draw/brush_pipeline/sheet_camera_calibration.py`, `ur3_draw/brush_pipeline/sheet_brush_calibration.py` (new),
`scripts/brush_sheet_student.py`, `docs/brush_pipeline.md`.

### Structures

### Affected Modules

Brush pipeline, brush identification.

### Dependencies

Phase 24.

### Observation

Per brush draw and camera error: the four factors that matter, the camera pose errors left, the glyph's IoU, the
session's arm time.

## Phase 27

Phase Status: completed

Round: 16

### Goal

A learned stroke writer: one forward pass from a normalised stroke of a glyph design to the brush's actions for
that stroke, replacing the per-glyph optimisation of Phase 25 (about 30 min a glyph). Target: whole-glyph IoU 0.95
of the network's output alone (no refinement) on the evaluation glyphs.
- Unit: one stroke; a glyph is its strokes in the design's order, written by `GlyphWriter` (moves in the air that turn
  the tip back to a fresh brush's). The network does not know the character; placement, size and stroke order are the
  caller's.
- Input: the stroke's mask over its square box (`StrokeFrame`), the design's writing direction (its median) on the
  same pixels, the box size, and the rule's knots (`MaskPathInit` from the outline and median) as the base.
- Output: K knots × 6 (x, y, depth, twist, lean x, lean y) in the box's frame, the base plus the network's
  correction; denormalised, the knots are sampled into rows, with the descent and the lift of `MaskPathInit`.
- Training: (1) imitation of optimised knots (`StrokeOptimiser` labels); (2) the soft IoU of the stroke's own ink
  against its mask through `DiffBrushStepper`, on unlabelled strokes.
- Data: designs from the pipeline (kai from three fonts, xing, invented glyphs); the evaluation and held-out
  characters (永, 武, the 12 evaluation hanzi, the 64 held-out hanzi) stay out.

### Files

`ur3_draw/brush_learning/stroke_frame.py` (new: the normalisation), `stroke_net.py` and `sampled_stroke_net.py`
(new: the networks), `stroke_net_data.py` (new: the stroke dataset), `stroke_net_trainer.py` (new),
`glyph_writer.py` (new), `diff_stepper.py` (float32 raster, replay without host sync), `scripts/stroke_net_train.py`
(new), `scripts/stroke_net_eval.py` (new), `scripts/stroke_net_curves.py` (new), `scripts/stroke_data_gen.py` (new),
`docs/stroke_net.md` (new).

### Structures

`StrokeFrame`, `StrokeRows`, `StrokeNet`, `SampledStrokeNet`, `StrokeSample`, `SoftBatch`, `GlyphWriter`.

### Affected Modules

Brush learning.

### Dependencies

Phase 25 (`MaskPathInit`, `StrokeSequence`, `GlyphDesign`).

### Observation

On the validation strokes and the six evaluation glyphs (永 武 鸣 义 孩 龟): per-stroke and whole-glyph IoU (exact
stepper) of the network's rows against `MaskPathInit`'s; the training curves; time per glyph; the sheet run of the
network's rows.

## Phase 28

Phase Status: pending

Round: 17

### Goal

The net glyph planner: a glyph design to the glyph's rows by `smp3c`, out of `scripts/stroke_net_eval.py` into a
module the pipeline calls.
- Input: a design directory (`GlyphDesign`); the network file.
- Output: the rows (T, 6, canvas mm), the stroke index, the canvas target, the twin's predicted ink and IoU (exact
  stepper replay), written to the run directory's `rows/`.

### Files

`ur3_draw/brush_learning/net_glyph_planner.py` (new), `scripts/net_glyph_rows.py` (new), `scripts/stroke_net_eval.py`,
`docs/stroke_net.md`.

### Structures

`NetGlyphPlanner`, `NetGlyphRows`.

### Affected Modules

Brush learning.

### Dependencies

Phase 27.

### Observation

The six evaluation glyphs: rows against `stroke_net_eval.py`'s (largest difference), predicted IoU, time per glyph.

## Phase 29

Phase Status: pending

Round: 18

### Goal

A sheet run from the run directory: calibration, layout and the planned rows to written characters.
- Calibration once before writing (`SheetCameraCalibration`, height calibration), saved to `calibration.json`.
- Layout (`SheetLayout`) of a text along a direction, saved to `layout.json`, with a preview on the paper.
- Per character the planner's rows; per stroke a survey (the paper is located again), the rows mapped by the
  character's `GlyphFrame` and followed at `stretch`; ink visits every few characters.
- Report per character (the scorer's IoU, precision, recall, overlay) and the run's videos: MuJoCo's panels and the
  Isaac re-render of the recorded scene.

### Files

`ur3_draw/brush_pipeline/sheet_run_files.py` (new), `scripts/brush_sheet_write.py` (new), `scripts/sheet_layout.py`
(new), `docs/brush_pipeline.md`.

### Structures

`SheetRunFiles`, `CalibrationRecord`, `LayoutRecord`.

### Affected Modules

Brush pipeline.

### Dependencies

Phase 28.

### Observation

One character and a short text (vertical, right to left): per character IoU, paper pose and paper top errors, IK
solves that did not converge, rows, arm time, wall time; the videos.

## Phase 30

Phase Status: pending

Round: 19

### Goal

The glyph review: each written character read from the camera images in the paper frame, set against its design,
reported (IoU, overlay); no rewriting.

### Files

`ur3_draw/brush_pipeline/glyph_review.py` (new), `scripts/brush_sheet_write.py`, `docs/brush_pipeline.md`.

### Structures

`GlyphReview`, `ReviewReport`.

### Affected Modules

Brush pipeline.

### Dependencies

Phase 29.

### Observation

Per character of Phase 29's runs: the camera IoU against the scorer's raster IoU; the overlays.

## Phase 31

Phase Status: pending

Round: 20

### Goal

The pipeline's steps as agent skills in `.claude/skills/`, each created only after its report (kept, removed and
added concepts) is approved:
- `brush-calibrate`: the calibration and the check of its residuals;
- `glyph-design`: the strokes as SVG and the stroke order, from the datasets (Make Me a Hanzi and the registered
  fonts), else from a web search, else from the agent's own answer; invented glyphs; the writing-habit check;
- `sheet-layout`: where each character and stroke goes on the paper;
- `brush-write` (replaces the current skill): the planner's rows, the mapping and the run;
- `glyph-review` and `brush-video`;
- `brush-sheet`: the whole sheet, calling the others in order.

### Files

`.claude/skills/{brush-calibrate,glyph-design,sheet-layout,brush-write,glyph-review,brush-video,brush-sheet}/SKILL.md`,
`PROJECT.md`.

### Structures

The run directory's files (Phase 29) as the skills' interface.

### Affected Modules

Agent skills.

### Dependencies

Phases 28, 29 and 30.

### Observation

A new short text written by an agent session through `brush-sheet`: the run directory's files, the per character
report, the time per step.

## Phase 32

Phase Status: completed

Round: 19

### Goal

A glyph's rows as a brush-tip path for the real left UR3: the placement on the real table, the segments a robot
executes one at a time, the plan file the robot side reads; checked by the robot server's guard and run through the
virtual robot server.

### Files

`ur3_draw/real_writing/` (new: `tool_plan.py`), `scripts/real_brush_plan.py` (new), `docs/real_writing.md` (new),
`PROJECT.md`.

### Structures

`RealPlacement`, `ToolSegment`, `ToolPlan`.

### Affected Modules

Real writing (new).

### Dependencies

Phase 27 (the rows of `smp3c`).

### Observation

The guard's verdict and time per segment, the tip error of the left arm's mapping, the virtual server run.

