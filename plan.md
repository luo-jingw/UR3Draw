# Plan

Plan Status: completed

# Problem

## Current

- Rows are 50 ms control steps. At the loop defaults the camera sketch is 13,612 rows (11.3 min): 6,271 drawing rows
  for 9.9 m of line, 2,781 rows pressing straight down or up below the paper top, 4,560 in the air of which 920 move
  in xy. Each stroke stops for about 10 rows of separate vertical moves (`SketchTargetBuilder`: travel at 3 mm, descend,
  approach, plunge, rise, lift; each move at least one row).
- Right-arm joint travel of that episode (sum of |Δq| over rows, rad): base 20.8, shoulder 45.8, elbow 55.2, wrist 1
  31.6, wrist 2 0.2, wrist 3 20.8. Wrist 3 turns back as far as the base turns, to hold the tool yaw, which does not
  matter for the round pencil (`PencilInk` ignores yaw).

## Problem

1. Strokes start and end with stationary vertical moves that take more than half of the rows.
2. The tool yaw is held fixed although the pencil is round, so wrist 3 mirrors every base rotation.

## Goal

- Strokes land and lift while moving: the depth rises from 0 over the first `entry_length` of a stroke and falls to 0
  over its last `exit_length`; between strokes the tip hops along an arc (up to a height growing with the hop
  length) straight to the next start; no stationary plunge, rise or approach.
- For the loop planner the tool yaw follows the base angle (painter-frame atan2 of the tip, relative to the canvas
  centre), so wrist 3 stays still.
- Observed on still_life_012 and camera (replay and arm): rows and arm time, joint travel per joint, tip error, ink
  coverage, depth error, arm against replay, the look of stroke ends; no pass/fail thresholds.
- The level planner and its rows stay unchanged.

Constraints checked against the goal: ISSUE-046 (shallow pressing where the depth changes) applies to the tapered
entries and exits; it is measured, not a reason to keep the stationary plunge. The 1 mm-per-row plunge found
necessary in the speed runs concerned a vertical plunge at a fixed point; a landing in motion is a different motion
and is measured again.

# Structure

## Modules

- `ur3_draw/sketch_planning/glide_target_builder.py` (new): `GlideSettings`, `GlideTargetBuilder` (a
  `SketchTargetBuilder` whose strokes land and lift in motion and whose hops are arcs; optional yaw following the base).
- `ur3_draw/sketch_planning/loop_planner.py`: `LoopSettings.glide`; the planner's own feed uses the glide builder.
- `scripts/write_sketches.py`: the loop planner's episodes use the glide builder.
- `ur3_draw/sketch_planning/__init__.py`: exports.
- Records: `docs/sketch_planning.md`, `PROJECT.md`, `issues.md`, `opportunities.md`; the deck after the last phase.

## Responsibilities

- `GlideTargetBuilder` turns strokes and motion into rows and yaw offsets; it changes no stroke.
- `LoopSettings` owns the glide settings of the loop planner; `SketchTargetBuilder` keeps serving the level planner.

## State Ownership

- Rows and yaw offsets: `GlideTargetBuilder.build` returns a new `SketchPlan`.

# Interface

## Interfaces

```python
# ur3_draw/sketch_planning/glide_target_builder.py
@dataclass(frozen=True)
class GlideSettings:
    entry_length: float   # m, depth rises from 0 to the stroke's depth over this length from the start
    exit_length: float    # m, depth falls to 0 over this length before the end
    hop_ratio: float      # hop height = clip(hop_ratio x hop length, hop_min, hop_max)
    hop_min: float        # m
    hop_max: float        # m
    follow_base: bool     # tool yaw offset = base angle of the tip - base angle of the canvas centre
class GlideTargetBuilder(SketchTargetBuilder):
    def __init__(self, canvas: CanvasConfig, pencil: PencilConfig, motion: MotionSettings, force: float,
                 glide: GlideSettings) -> None: ...
    def build(self, strokes: SketchStrokes) -> SketchPlan: ...
```

## Inputs

Strokes, the loop planner's motion (spacing, travel step, lift height, depth lead), the canvas map (paper top,
canvas centre in the painter frame).

## Outputs

`SketchPlan` with rows, planned depth, stroke index and yaw offsets.

## State Changes

Phase statuses as below.

# Flow

## Main Flow

`LoopPlanner.plan` (own feed through `GlideTargetBuilder`) → `GlideTargetBuilder.build`: first point from
`lift_height` straight down; per stroke knots (start at depth 0, `entry_length` at full depth, vertices and force ramps,
`exit_length` before the end at full depth, end at depth 0), rows between knots every `spacing`; hop to the next
start through the arc's apex at `travel_step`; last point up to `lift_height`; yaw offsets from the rows' base angles
→ replay / `EpisodeRunner` with the yaw offsets.

# Code Mapping

## Modules

| Module | File |
|---|---|
| glide rows | `ur3_draw/sketch_planning/glide_target_builder.py` |
| loop settings, feed | `ur3_draw/sketch_planning/loop_planner.py` |
| episode script | `scripts/write_sketches.py` |
| exports | `ur3_draw/sketch_planning/__init__.py` |

## Interfaces

`GlideSettings`, `GlideTargetBuilder` → `glide_target_builder.py`; `LoopSettings.glide` → `loop_planner.py`.

## State

Rows → `GlideTargetBuilder.build`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Landing and lifting in motion and arc hops for the loop planner, tool yaw fixed.

### Files

`ur3_draw/sketch_planning/glide_target_builder.py` (new), `ur3_draw/sketch_planning/loop_planner.py`,
`ur3_draw/sketch_planning/__init__.py`, `scripts/write_sketches.py`, `docs/sketch_planning.md`.

### Structures

`GlideSettings` (follow_base False in this phase), `GlideTargetBuilder`, `LoopSettings.glide`.

### Affected Modules

Row building of the loop planner.

### Dependencies

None.

### Observation

Replay of the four test targets: rows by kind, mean tone; level planner rows unchanged (`plan_snapshot.py`); arm
copies of still_life_012 and camera: rows, joint travel per joint, tip error, ink coverage, depth error, arm against
replay, zoom of stroke ends.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Tool yaw following the base for the round pencil; set the default from the arm measurements.

### Files

`ur3_draw/sketch_planning/glide_target_builder.py`, `ur3_draw/sketch_planning/loop_planner.py`,
`docs/sketch_planning.md`.

### Structures

`GlideSettings.follow_base`.

### Affected Modules

Row building of the loop planner.

### Dependencies

Phase 1.

### Observation

Arm copies of still_life_012 and camera with yaw following the base: joint travel per joint (wrist 3), tip error,
IK and limit events, arm against replay.

## Phase 3

Phase Status: completed

Round: 3

### Goal

Records and the deck at the new defaults.

### Files

`docs/sketch_planning.md`, `PROJECT.md`, `issues.md`, `opportunities.md`, `.claude/skills/sketch-copy/SKILL.md` (only
if its checks change), the deck.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phase 2.

### Observation

Arm copies and videos of the four test targets at the final defaults; deck version recorded.
