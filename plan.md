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
  - a stroke-level action library is trained with privileged information and runs open loop within a stroke;
  - alignment and the parts that need semantic judgement go to an agent;
  - every 2–3 characters the brush visits an ink station (dip and groom).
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
- Stroke action library: a conditional generative model (CVAE or a better fit) of per-stroke 6-axis rows,
  conditioned on the stroke's geometry, trained on privileged per-stroke optimised rows.
- Agent hook: files a pipeline step writes (images, layout, state) and a decision the agent writes back.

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
reading, in small runs with ablations of the state and the patches. The full-pool comparison is ISSUE-076's next
experiment (`runs/brush_learning/six_axis/sensed/full.sh`).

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

Phase Status: pending

Round: 7

### Goal

Stroke action library: a CVAE (or a better-suited conditional model) of per-stroke rows from privileged per-stroke
teachers, run open loop in the pipeline.

### Files

### Structures

### Affected Modules

### Dependencies

Phase 9.

### Observation

Per-stroke IoU of generated strokes on held-out glyphs against the planner and the teachers, under the servos.

## Phase 11

Phase Status: pending

Round: 7

### Goal

Agent hook for alignment and the semantic steps (layout from an instruction, review of written characters).

### Files

### Structures

### Affected Modules

### Dependencies

Phase 9.

### Observation

The agent's decisions per checkpoint and their effect on placement and consistency.

