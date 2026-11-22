# Plan

Plan Status: completed

# Problem

## Current

- Camera sketch at the loop defaults (`sketch_subject_v4`): 11,810 rows, of which 5,216 press at full depth (about
  10 m of line), 3,881 press while the depth tapers in or out, 2,713 are in the air (4.05 m of hops). Joint travel
  133.4 rad, 77 % of it on pressed rows.
- Tapering rows come from the vertical limit of `GlideTargetBuilder` (z at most 1 mm per row, `plunge_step` /
  `rise_step`), added because a whole lift in one row followed at once by the horizontal hop left the pencil on the
  paper through the hop (911 of 1,024 hop rows pressed on still_life_002, hooks between lines). Nothing requires a
  vertical speed limit; the problem was moving sideways before the tip had left the paper.
- The holder is a 2,000 N/m spring (`configs/pencil.json`): 2.5–6 N need 1.25–3 mm of depth.
- Stroke order per group is greedy nearest neighbour with reversal (`StrokeOrder`); 2-opt with reversal shortens the
  hops by 9–12 % (`runs/sketch/consolidate/order_trial.py`) at 0.2–0.6 % fewer rows.

## Problem

1. About a third of the rows only move the pencil in or out of the paper.
2. Hops are longer than a simple local search finds.

## Goal

- Loop planner strokes ordered by greedy nearest neighbour then 2-opt with reversal, per group.
- Gliding rows without a vertical speed limit and without dragging: after a stroke's exit the tip rises straight up
  to the hop height in one row before moving sideways, and descends straight onto the next start in one row.
- Holder stiffness 2,000 / 4,000 / 6,000 N/m compared on the arm.
- Observed on still_life_012 and camera: rows and arm time, joint travel, rows planned in the air but pressed (split
  into those before a landing and those after a lift), tip error, ink coverage, depth error and the force error it
  means (stiffness x depth error), arm against replay; a default chosen from them. No pass/fail thresholds.
- The level planner keeps its order and rows.

Constraints checked against the goal: the 1 mm-per-row vertical limit is this project's earlier choice, not a
requirement, and is replaced. The holder stiffness is a simulation parameter of the pencil (`configs/pencil.json`);
the graphite model depends on force, not depth (`PencilLayer`, `PencilInk`), so a stiffer holder changes depths, not
tone at a given force.

# Structure

## Modules

- `ur3_draw/sketch_planning/stroke_order.py`: `StrokeOrder.improve(ordered, start)`, 2-opt with reversal.
- `ur3_draw/sketch_planning/loop_planner.py`: groups ordered with `order` then `improve`.
- `ur3_draw/sketch_planning/glide_target_builder.py`: lift-move-land hops, no per-row z limit.
- `scripts/write_sketches.py`: `--holder-stiffness` (pencil, like `--tip-radius`); air-pressed rows in the summary.
- `configs/pencil.json`: holder stiffness, if a stiffer one is chosen.
- Records: `docs/sketch_planning.md`, `docs/ur3_pencil.md` (if the holder changes), `PROJECT.md`, `issues.md`,
  `opportunities.md`; the deck at the end.

## Responsibilities

- `StrokeOrder` orders strokes; the planner decides which groups use `improve`.
- `GlideTargetBuilder` turns strokes into rows; the pencil config owns the holder stiffness.

## State Ownership

- Stroke order: `LoopPlanner.plan`; rows: `GlideTargetBuilder.build`; holder stiffness: `configs/pencil.json`.

# Interface

## Interfaces

```python
# ur3_draw/sketch_planning/stroke_order.py
class StrokeOrder:
    @staticmethod
    def improve(ordered: list[np.ndarray], start: np.ndarray | None) -> list[tuple[int, bool]]: ...
        # 2-opt with reversal of an ordered group: (index into `ordered`, reversed) in the new drawing order
# scripts/write_sketches.py
--holder-stiffness  # N/m, pencil holder; configs/pencil.json when not given
```

## Inputs

Loop plans of the test targets; the pencil config.

## Outputs

Plans, rows, arm copies (`data/generated/ur3/sketch_stiff/`), summaries in `runs/sketch/consolidate/stiff/`.

## State Changes

Phase statuses as below.

# Flow

## Main Flow

`LoopPlanner.plan`: per group `StrokeOrder.order` → `StrokeOrder.improve` (forces of reversed strokes reversed) →
`GlideTargetBuilder.build`: knots of each extended stroke, after its end one row straight up to the hop height, rows
across at the hop height (`travel_step`), one row straight down onto the next extended start → replay / arm.

# Code Mapping

## Modules

| Module | File |
|---|---|
| stroke order | `ur3_draw/sketch_planning/stroke_order.py` |
| loop planner order | `ur3_draw/sketch_planning/loop_planner.py` |
| gliding rows | `ur3_draw/sketch_planning/glide_target_builder.py` |
| episode script | `scripts/write_sketches.py` |
| pencil | `configs/pencil.json` |

## Interfaces

`StrokeOrder.improve` → `stroke_order.py`; `--holder-stiffness` → `scripts/write_sketches.py`.

## State

Holder stiffness → `configs/pencil.json`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

2-opt order for the loop planner's groups.

### Files

`ur3_draw/sketch_planning/stroke_order.py`, `ur3_draw/sketch_planning/loop_planner.py`, `docs/sketch_planning.md`.

### Structures

`StrokeOrder.improve`.

### Affected Modules

Stroke order, loop planner.

### Dependencies

None.

### Observation

Hop length and rows of the four test targets before / after; replay mean tone; level planner rows unchanged.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Lift-move-land hops without a vertical limit; arm comparison with the limited version (measured: the limit stays,
see `docs/sketch_planning.md` → Gliding strokes).

### Files

`ur3_draw/sketch_planning/glide_target_builder.py`, `scripts/write_sketches.py`, `docs/sketch_planning.md`.

### Structures

None new.

### Affected Modules

Gliding rows, episode script.

### Dependencies

Phase 1.

### Observation

Arm copies of still_life_012 and camera: rows, joint travel, air rows pressed before landings and after lifts,
depth of those presses, tip error, ink coverage, arm against replay, zoom of line ends.

## Phase 3

Phase Status: completed

Round: 3

### Goal

Holder stiffness 4,000 and 6,000 N/m against 2,000 N/m on the arm; choose the default.

### Files

`scripts/write_sketches.py`, `configs/pencil.json` (if changed), `docs/sketch_planning.md`, `docs/ur3_pencil.md`.

### Structures

`--holder-stiffness`.

### Affected Modules

Pencil config, episode script.

### Dependencies

Phase 2.

### Observation

Arm copies of still_life_012 and camera at each stiffness: rows, joint travel, depth error and force error
(stiffness x depth error), ink coverage, arm against replay and against the 2,000 N/m copy.

## Phase 4

Phase Status: completed

Round: 4

### Goal

Records and the deck at the chosen defaults.

### Files

`docs/sketch_planning.md`, `PROJECT.md`, `issues.md`, `opportunities.md`, the deck.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phase 3.

### Observation

Arm copies and videos of the four test targets; deck version recorded.
