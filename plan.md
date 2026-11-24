# Plan

Plan Status: completed

# Problem

## Current

The realism plan (`git show 15816f3:plan.md`) added, as options, models closer to real pencils, cameras and arms:
Archard tip wear, a 2 mm sharpening, the D435i sensor model and the stop rule of the camera-fed loop, a slower brush
step through bends, a command delay, and a JIS-fitted reference grade set. The planner still follows today's HB
calibration, which reads far below the JIS density (ISSUE-057). Open: noise bias of the camera reading (ISSUE-059),
brush stroke heads on the arm (ISSUE-058), the automatic correction at hook tips (ISSUE-060).

## Problem

The realistic options are not the defaults, and the darker, JIS-fitted pencils cannot be used with the planner.

## Goal

- The realistic options become the defaults, today's behaviour stays selectable.
- The loop planner derives its tone ceiling and forces from the selected grade set, so the reference set draws at
  least as well as today's in replay; then the reference set becomes the default.
- The three open issues above get one measured fix each.

## Decisions

1. Defaults: Archard wear, 2 mm sharpening, sensor on whenever the camera feeds the loop, stop rule 0.01, brush
   slow step through bends (1 mm within 6 mm); the command delay stays an option at 0.
2. No work needs the real robot; references come from publications, standards and existing recordings.

# Structure

## Modules

Configs and scripts (defaults); loop planner (`loop_planner.py`, `tone_goal.py`, `force_regions.py`); brush rows and
refinement (`target_builder.py`, `refine_glyphs.py`, the automatic correction); camera source.

## Responsibilities

As today; the planner reads its ceiling and force bands from the layer table of the selected grade set.

## State Ownership

Unchanged.

# Interface

## Interfaces

Filled per phase when it starts.

## Inputs

## Outputs

## State Changes

# Flow

## Main Flow

Defaults first, then the planner on the grade set, then the issue fixes, then records.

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

Switch the defaults of Decision 1; flags keep today's behaviour.

### Files

`configs/pencil.json`, `configs/pencil_grades*.json`, `ur3_draw/sketch_planning/loop_planner.py`,
`scripts/write_sketches.py`, `scripts/write_glyphs.py`, `scripts/refine_glyphs.py`, docs.

### Structures

None new.

### Affected Modules

Configs and scripts.

### Dependencies

None.

### Observation

New defaults equal the earlier optional runs; the old flags reproduce the earlier defaults.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Planner ceiling and forces from the selected grade set; the reference (JIS) set as default when its replays are at
least as good on the four test targets.

### Files

`ur3_draw/sketch_planning/` (loop planner, tone goal, force regions), `scripts/write_sketches.py`, configs, docs.

### Structures

`LoopSettings.calibration` (`calibration_table`), `ForceRule`, `GradeSet(pencil, grades, layers, calibration)`;
`configs/pencil_reference.json`. Outcome: the reference set stays selectable, the default set stays the default.

### Affected Modules

Loop planner.

### Dependencies

Phase 1.

### Observation

Replays of the four test targets per set: strokes, rows, darkest-area layers, dark r and blurred r against the
target; one arm copy.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Brush: a hold at the touch-down (ISSUE-058) and the automatic correction damped at hook tips (ISSUE-060).

### Files

`ur3_draw/brush_planning/`, `scripts/refine_glyphs.py`, docs.

### Structures

To be set when the phase starts.

### Affected Modules

Brush rows and refinement.

### Dependencies

Phase 1.

### Observation

Arm head-disc IoU and arm-judged automatic rounds on 永我心天风大.

## Phase 4

Phase Status: completed

Round: 3

### Goal

Camera reading without the noise bias (ISSUE-059).

### Files

`ur3_draw/sketch_planning/camera_source.py` and what the reading feeds, docs.

### Structures

To be set when the phase starts.

### Affected Modules

Camera source.

### Dependencies

Phase 2.

### Observation

Blank-paper reading, camera-fed arm copy strokes and tone.

## Phase 5

Phase Status: completed

Round: 4

### Goal

Records.

### Files

`docs/`, `PROJECT.md`, `issues.md`, `opportunities.md`.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phases 1–4.

### Observation

Docs hold the tables; resolved issues closed.
