# Plan

Plan Status: completed

# Problem

## Current

Agent-written stroke programs, judged by the arm, reach arm IoU 0.930 over 永我心天风大 at 7 cm (`docs/ur3_brush.md` →
Agent rounds with stroke programs). The agent saw only the final ink (overlay, per-stroke table), ran one program per
character per round, and left speed, dwell, exits and the air approach as exported; leans were tried only at corners.
Still wrong: the hook bases of 我 5 and 风 2, the 永 3 corner, 永 4's head (ISSUE-053).

## Problem

The agent cannot see why the ink deviates (where the arm lagged, where the bristles pointed), cannot compare
alternatives within a round, and has not used the levers it already has (local speed, dwell, air pre-orientation of the
bristles, exits, lean on side-tip strokes).

## Goal

- Process diagnostics per program run: per keypoint the executed tip against the planned one, the bristle direction and
  press level, the contact path; drawn on the overlay.
- Variant trials: several programs per character in one arm run, measures per stroke per variant, and a composed
  program from the chosen stroke per variant.
- Three agent rounds from the previous round 3 using these, against 0.930.

## Decisions

1. Variant trials are allowed within a round (the comparability rule of the earlier rounds is lifted); every variant
   run is recorded.
2. Plans stay coarse.

# Structure

## Modules

Program diagnostics (`draw_metrics/`), program tooling (`scripts/program_glyphs.py`), docs.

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

Programs (variants) → arm → ink, executed tips, bristle states → diagnostics and overlay → agent chooses per stroke →
composed program → next round.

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

Process diagnostics and variant trials for stroke programs.

### Files

`draw_metrics/` (new module), `ur3_draw/brush_planning/` where the compiler must expose keypoint rows,
`scripts/program_glyphs.py`, `docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Program tooling and diagnostics.

### Dependencies

None.

### Observation

Process tables and overlays of the previous round 3 programs; a variant run with per-stroke measures and a composed
program that compiles and runs.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Three agent rounds from the previous round 3 with process diagnostics, variant trials, local speed, dwell, air
pre-orientation, exits and lean on side-tip strokes.

### Files

`docs/ur3_brush.md`.

### Structures

None.

### Affected Modules

Brush refinement.

### Dependencies

Phase 1.

### Observation

Arm IoU, head / tail / foot discs, replay IoU and rows per round against 0.930; levers used and their measured effects.

## Phase 3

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

Phases 1, 2.

### Observation

Docs hold the tables; open problems in `issues.md`.
