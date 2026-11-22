# Plan

Plan Status: completed

# Problem

## Current

- A subject sketch at the loop defaults is 8.6k–22.7k rows: one tool-tip target per 50 ms control step, so rows are
  arm time (camera: 22,661 rows, 18.9 min at 20 Hz). The plan itself is 328–793 strokes.
- Camera rows by kind (`runs/sketch/consolidate/row_budget.py`): 15,574 pressed drawing rows for 9.87 m of line,
  5,501 in the air, 1,586 at plunges and rises.
- The row builder gives every polyline vertex at least one row. Vertices are denser than the drawing needs:
  contours clipped to the subject are resampled every 0.25 mm and kept so (`LoopPlanner._clipped`), backdrop lines
  carry a force sample every 1 mm with continuous forces (`BackdropHatching`), joined hatch lines a vertex at every
  piece border even where the band does not change (`RegionLines._joined`). Removing them in replay: camera vertices
  6,012 → 2,565, rows 22,661 → 20,102, mean darkness 0.1279 → 0.1278.
- Motion of the loop planner is the level planner's (`SketchSettings.default().motion`): 1 mm per row along a
  stroke (2 cm/s), 4 mm per row in the air, 1 mm per row for plunge and rise. In replay, 4 mm per row drawing,
  10 mm in the air and 2 mm plunge / rise give 10,154 rows (8.5 min) for the camera, mean darkness 0.1252.
- On the arm, 2 mm per row drawing with the level planner raised the mean tip error from 1.50 to 2.27 mm and lowered
  pen-down coverage from 0.987 to 0.883 (OPT-023); force changes press shallow (ISSUE-046).
- `write_sketches.py --spacing` defaults to the level planner's row spacing and overrides the loop planner's.

## Problem

1. Redundant vertices add rows without changing the drawing.
2. The loop planner's motion speeds are not chosen for it; how fast the arm can draw a subject sketch is not measured.

## Goal

- Strokes carry only the vertices the drawing needs: simplified contour pieces, backdrop forces in 0.5 N steps,
  one vertex per band change on joined lines.
- Arm measurements of still_life_012 and camera at drawing 2 and 4 mm per row with 10 mm air travel and 2 mm plunge /
  rise: rows, arm time, tip error, pen-down coverage, executed − planned depth (all pressed rows and in-stroke rows),
  arm against replay; a default chosen from them for the loop planner only (the level planner's motion stays).
- Observed, not asserted: no pass/fail thresholds; the choice is stated with the numbers.

Constraints checked against the goal: OPT-023's 2 mm result was measured on the level planner (2-point strokes, 4 mm
depth); it is a reason to measure, not a limit. The level planner's motion and rows stay unchanged.

# Structure

## Modules

- `ur3_draw/sketch_planning/loop_planner.py`: contour pieces simplified after clipping; `LoopSettings.motion` its own
  default.
- `ur3_draw/sketch_planning/backdrop_hatching.py`: forces rounded to `force_step`, equal neighbours merged.
- `ur3_draw/sketch_planning/region_lines.py`: neighbouring pieces of one band joined into one segment.
- `scripts/write_sketches.py`: `--spacing`, `--travel-step`, `--press-step` override the loop planner's motion only
  when given.
- Records: `docs/sketch_planning.md`, `PROJECT.md`, `opportunities.md` (OPT-023), `issues.md` (ISSUE-046).

## Responsibilities

- Planner modules decide the vertices; `SketchTargetBuilder` turns vertices and motion into rows (unchanged).
- `LoopSettings` owns the loop planner's motion; `SketchSettings` the level planner's.

## State Ownership

- Strokes: `LoopPlanner.plan`; rows: `SketchTargetBuilder.build`; motion defaults: `LoopSettings.default()`.

# Interface

## Interfaces

```python
# ur3_draw/sketch_planning/backdrop_hatching.py
BackdropSettings: + force_step: float  # N, segment forces rounded to multiples of it, equal neighbours merged
# ur3_draw/sketch_planning/loop_planner.py
LoopSettings.default().motion  # the loop planner's own MotionSettings
# scripts/write_sketches.py
--spacing, --travel-step, --press-step  # m; None: the planner's motion
```

## Inputs

Target sets with subjects; `configs/pencil.json`.

## Outputs

Plans with fewer vertices; arm episodes in `data/generated/ur3/sketch_speed/`; summaries in
`runs/sketch/consolidate/speed/`.

## State Changes

Phase statuses as below.

# Flow

## Main Flow

`LoopPlanner.plan` → strokes (contour pieces RDP-simplified, joined lines one vertex per band change, backdrop forces
in 0.5 N steps) → `SketchTargetBuilder.build(LoopSettings.motion)` → replay / arm.

# Code Mapping

## Modules

| Module | File |
|---|---|
| contour pieces, loop motion | `ur3_draw/sketch_planning/loop_planner.py` |
| backdrop forces | `ur3_draw/sketch_planning/backdrop_hatching.py` |
| joined lines | `ur3_draw/sketch_planning/region_lines.py` |
| episode CLI | `scripts/write_sketches.py` |

## Interfaces

`BackdropSettings.force_step` → `backdrop_hatching.py`; `LoopSettings.motion` default → `loop_planner.py`; CLI flags →
`scripts/write_sketches.py`.

## State

Motion defaults → `LoopSettings.default()` (`loop_planner.py`).

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Remove redundant vertices from loop plans.

### Files

`ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/backdrop_hatching.py`,
`ur3_draw/sketch_planning/region_lines.py`, `docs/sketch_planning.md`.

### Structures

`BackdropSettings.force_step`.

### Affected Modules

Loop planner, backdrop, step lines.

### Dependencies

None.

### Observation

Vertices and rows of the four test targets before / after; replay mean darkness and mean pixel difference; level
planner and optimiser rows unchanged (`plan_snapshot.py`); determinism.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Measure arm drawing speed for subject sketches and set the loop planner's motion default.

### Files

`scripts/write_sketches.py`, `ur3_draw/sketch_planning/loop_planner.py`, `docs/sketch_planning.md`, `PROJECT.md`,
`opportunities.md`, `issues.md`.

### Structures

CLI flags `--travel-step`, `--press-step`; `LoopSettings.default().motion`.

### Affected Modules

Episode script, loop planner settings.

### Dependencies

Phase 1.

### Observation

Arm episodes of still_life_012 and camera at the current motion (after Phase 1) and at drawing 2 / 4 mm per row
with 10 mm air travel and 2 mm plunge / rise: rows, episode time, tip error mean / p95, pen-down coverage (ink
coverage), executed − planned depth over pressed and in-stroke rows, arm against replay (blurred 2 mm r, mean
darkness difference), IK / contact / limit events; the arm drawings side by side.
