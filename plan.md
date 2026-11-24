# Plan

Plan Status: completed

# Problem

## Current

The agent refines a brush glyph only through an adjustment record of a fixed planner (`stroke_adjustment.py`): per
stroke a binary entry kind (exposed / hidden) and exit kind (tapered / returning), width scales and normal offsets at
5 stations along the font's median, and a head / tail extension. The path is the font median; the press depth follows
from the target width; reverse, return and press moves are global presets; the handle is vertical (only a twist about
its axis exists, `set_yaw`), and the IK solves one fixed orientation plus yaw. Arm-judged agent rounds reach arm IoU
0.912 against 0.907 for the formula correction: both turn the same knobs.

## Problem

The agent cannot place turning points, set the press (提按), the direction of travel, the handle's twist or its tilt
along a stroke; brush techniques such as 藏锋 are presets it can only switch on or off.

## Goal

- A stroke program the agent writes per stroke: path keypoints (it may insert turning points anywhere), press depth,
  handle twist and tilt (lean angle and azimuth) per keypoint, dwells and speed; techniques (逆锋入笔 / 藏锋, 回锋,
  顿笔, 折笔) as editable macros of these primitives; compiled to arm rows.
- A tilted handle: IK with a per-row tool orientation, the dragged footprint model's lean anchor
  (`docs/brush_reference_evidence.md` → Mechanisms that need a tilted handle), the episode recording the tilt.
- Agent rounds on the arm with programs on 永我心天风大, against the record-based rounds (0.912 / 0.907).

## Decisions

1. Today's pipeline stays the default; a program exported from today's plan compiles to today's rows.
2. Tilt is a real pose of the arm (IK and reachability), not only a footprint effect; lean 0 keeps today's episodes.
3. Plans stay coarse; details are set per phase.

# Structure

## Modules

Stroke program and its compiler (`ur3_draw/brush_planning/`); tool orientation per row (`ur3_draw/kinematics/pen_ik.py`,
episode runner, environment, canonical output); footprint lean (`ur3_draw/brush/dragged_footprint.py`,
`ur3_draw/runtime/brush_ink.py`); agent tooling (`scripts/`).

## Responsibilities

Filled per phase.

## State Ownership

Filled per phase.

# Interface

## Interfaces

Filled per phase.

## Inputs

## Outputs

## State Changes

# Flow

## Main Flow

Program (agent) → compiler → rows with depth, twist, tilt → IK per row → arm → ink → diagnostics → agent.

# Code Mapping

## Modules

Per phase.

## Interfaces

## State

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Stroke program: schema, compiler to rows (positions, depth, twist; tilt carried for Phase 2), export of today's plan
as a program, technique macros, a program overlay for the agent.

### Files

`ur3_draw/brush_planning/` (new modules), `scripts/` (export, compile, overlay), `docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Brush planning.

### Dependencies

None.

### Observation

Exported program of today's plan compiles to today's rows (bitwise, dense export) and close to them (simplified
export); macros reproduce today's technique rows; replay and arm IoU of edited programs.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Tilted handle: per-row tool orientation through IK and the runner, the dragged model's lean anchor in the ink, tilt in
the episode, reachability of leaned poses over the canvas.

### Files

`ur3_draw/kinematics/pen_ik.py`, `ur3_draw/runtime/` (runner, environment, brush ink, canonical output),
`ur3_draw/brush/dragged_footprint.py`, configs, `docs/ur3_brush.md`, `docs/ur3_kinematics.md`.

### Structures

Set when the phase starts.

### Affected Modules

Kinematics, runtime, footprint model.

### Dependencies

None.

### Observation

Lean 0 reproduces today's episodes; trail deviation against lean on probes; reachable lean range over the canvas;
tip error with lean.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Agent rounds with stroke programs on the arm (正楷 永我心天风大, 7 cm), using turning points, press, twist and tilt.
Wiring from Phase 2: the glyph episode passes the program's per-row lean and azimuth to `EpisodeRunner.run(...,
lean, lean_azimuth)`; the replay (`PlanInkReplay`) carries them to `ink.update(tip, yaw, lean, azimuth)`; the compiler
places pressed tips at plan − t̂ d tan β (the leaned axis meets the paper on the plan). Leans within 15° anywhere in the
15 cm box; above 20° avoid azimuths along painter ±x or return to vertical in the air.
From Phase 1: programs start from a 0.05–0.1 mm simplified export (the 0.2 mm export loses 0.005–0.008 arm IoU); the
contact-path compensation of programs uses the lag r(d) only and needs the lean anchor; `program_glyphs.py arm`
refuses leans until wired.

### Files

`scripts/` (round tooling), `docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Brush refinement.

### Dependencies

Phases 1, 2.

### Observation

Arm IoU, head / tail disc IoU, bend recall per round against the record-based agent (0.912) and automatic (0.907)
rounds; per-stroke decisions recorded.

## Phase 4

Phase Status: completed

Round: 3

### Goal

Records.

### Files

`docs/`, `issues.md`, `opportunities.md`, `PROJECT.md`.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phases 1–3.

### Observation

Docs hold the tables; open problems in `issues.md`.
