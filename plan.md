# Plan

Plan Status: completed

# Problem

## Current

The handle can lean per row (IK, runner, ink); in the dragged model a lean only moves the contact's anchor to where the
leaned axis meets the paper and changes the trail direction. The footprint keeps its upright outline: no oblique,
asymmetric section, no tip lengthening with tilt (OPT-039). Brush glyphs are judged by IoU against a Kai font outline,
which rewards symmetric, clean strokes. In the agent's best programs (arm IoU 0.951) leans remain only at three corners
(4–8°); 8° on 撇 / 捺 bodies added excess; 侧锋 entries and 切锋 were never tried.

## Problem

Tilt-based techniques (侧锋入笔, 切锋 turning to 中锋, 侧点, 捺 铺毫) have no effect in the model that a lateral shift of
the keypoints could not give, and no measure rewards their marks.

## Goal

- A leaned footprint: the outline and tip respond to tilt as the references describe (oblique, asymmetric section,
  CCD23 static footprints at 0 / 5 / 10°; tip length against tilt, WM21), as a model option.
- A stroke-shape score of brush ink against the brush-written 楷书 statistics (BCSS: end widths, tapers, offsets beyond
  the body such as the 竖 head 0.74 W to the left and the 横 head below with a flush top; 折 corners; hooks), beside IoU.
- Tilt technique macros and agent rounds that use them, judged by IoU and the shape score.

## Decisions

1. Today's footprint stays the default until the leaned footprint is measured; options keep today's outputs.
2. Plans stay coarse.

# Structure

## Modules

Footprint model (`ur3_draw/brush/`), stroke-shape score (`draw_metrics/`), technique macros
(`ur3_draw/brush_planning/technique_macros.py`), program tooling (`scripts/program_glyphs.py`).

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

Program with leans → arm → leaned footprints → ink → IoU and shape score → agent.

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

Leaned footprint in the dragged model, from the references, as an option.

### Files

`ur3_draw/brush/`, `ur3_draw/config/dragged_footprint_config.py`, `configs/`, `scripts/probe_footprint.py`,
`docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Footprint model.

### Dependencies

None.

### Observation

Footprints at lean 0 / 5 / 10 / 15 / 20° against CCD23 and WM21; probe strokes; lean 0 and the option off equal
today's.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Stroke-shape score of brush ink against the BCSS statistics, reported by program runs beside IoU.

### Files

`draw_metrics/` (score module), `scripts/program_glyphs.py`, `docs/stroke_shapes.md`, `docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Brush measures.

### Dependencies

None.

### Observation

Scores of the font outlines, BCSS samples and the agent's round-3 arm ink of 永我心天风大.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Tilt technique macros (侧锋入笔, 切锋 to 中锋, 侧点, 捺 铺毫) and three agent rounds using them, judged by IoU and the
shape score.

### Files

`ur3_draw/brush_planning/technique_macros.py`, `docs/ur3_brush.md`.

### Structures

Set when the phase starts.

### Affected Modules

Brush planning and refinement.

### Dependencies

Phases 1, 2.

### Observation

IoU and shape score per round against the current best (0.951); controlled comparisons of each tilt technique.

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
