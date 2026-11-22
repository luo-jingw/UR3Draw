# Plan

Plan Status: completed

# Problem

## Current

- The sketch planner (`ur3_draw/sketch_planning/sketch_planner.py`, `SketchPlanner`) blurs the target, splits it
  into 8 absolute darkness levels and draws one hatch layer per level at 8 N with spacing ≥ 1.2 mm (2 mark
  diameters), all levels planned at once; `SketchEpisodeFactory` (`sketch_episode.py`) runs plan → rows → replay →
  arm episode and stores the target and the scores.
- Image-file targets are cropped to their centred square (`sketch_targets/image_file.py`); the drawing box, its
  raster window (`SketchBox`), the stroke optimiser and the video panels (`scripts/sketch_episode_video.py`) assume a
  square box.
- Experiments in `runs/sketch/` (gitignored, indexed in `runs/sketch/EXPERIMENTS.md`; ISSUE-048) measured a loop
  planner that replays the drawing after every step and hatches where it is still lighter than a tone goal:
  - tone remap (target percentiles → drawable range) and a detail-preserving goal (guided-filter base compressed,
    dark detail amplified) fix the misplaced shadows and keep folds in dark areas;
  - per-stroke force from the deficit lets dark areas reach their tone with few layers; mark width is fixed at
    0.625 mm by the pencil model;
  - with a per-step cap of 2 × (remaining budget / steps left) and no zigzag joining, spacings below 1.2 mm are
    widened by the caps (spacing scale up to 9 on the Vermeer target at 2,500 strokes); with half the steps gated
    to target detail, flat dark areas stay unfilled (`still_life_012`: missing share 17 %);
  - a force computed per line from its own mean deficit makes neighbouring lines of one area differ in darkness
    (stroke-to-stroke noise; dark-interior detail r 0.29 → 0.20 on the Vermeer target).

## Problem

1. The loop exists only as experiment scripts; the episode factory, `write_sketches.py`, the videos and the deck use
   the level planner.
2. Each loop step decides per line (force, runs) instead of per area, and the per-step caps and the step-count gate
   decide spacing and coverage instead of the tone.
3. Non-square images are cropped to a square.

## Goal

- A loop planner in `ur3_draw/sketch_planning/` beside `SketchPlanner`, selectable in `SketchEpisodeFactory` and
  `scripts/write_sketches.py`; deterministic; each of k steps runs the same procedure:
  replay → deficit at the step's scale → hatch regions partitioned by force level and cleaned at the step's scale →
  one hatch direction per step, one force per region, no zigzag joining.
- Spacing down to 0.7 mm, k ≥ 16 steps, stroke budget set by the target's tone and the arm's memory, not by
  per-step caps.
- Targets, drawing box, scores and videos of any aspect ratio (the longer side spans the box).
- Arm episodes and videos of `still_life_012`, `still_life_002` and the Vermeer painting (full aspect ratio) with the
  loop planner in the deck; the test portrait of unknown licence stays outside the repository and the deck.
- Measured on replay: soft IoU (1 / 2 mm), missing / excess shares, dark-interior detail r, strokes, rows; on the
  arm: the same plus tip error, IK / contact / limit events, peak RSS.

Constraints checked against the goal: the 1,500-stroke budget and the 1.2 mm minimum gap of the level planner are not
inherited (lifted by the user for the loop planner); the arm's ~0.4 GiB RSS per 1,000 rows (PROJECT.md) on a machine
with about 40 GiB available bounds one episode to about 80k rows, so the budget default is measured against rows.

# Structure

## Modules

- `draw_metrics/tone_overlap.py`: normalised tone overlap (soft IoU, level IoU, residual, shares).
- `draw_metrics/dark_detail.py`: detail band inside dark areas (r, gain) and fill share of strokes.
- `ur3_draw/sketch_planning/pencil_layer.py`: darkness of a hatch layer from force and spacing (calibration table),
  its inverse, saturation.
- `ur3_draw/sketch_planning/tone_goal.py`: target → goal darkness (percentile map, detail-preserving goal, ceiling).
- `ur3_draw/sketch_planning/loop_schedule.py`: the k steps' parameters (`LoopStep`, `LoopSchedule`).
- `ur3_draw/sketch_planning/region_mask.py`: disk structuring element, edge-padded opening and closing.
- `ur3_draw/sketch_planning/guided_filter.py`: edge-preserving smoothing (guided filter).
- `ur3_draw/sketch_planning/force_regions.py`: one step's hatch region and force bands.
- `ur3_draw/sketch_planning/region_lines.py`: lines of one step in its region (lattice runs per direction zone and
  force band; long-axis lines for narrow components), each with its band.
- `ur3_draw/sketch_planning/loop_planner.py`: `LoopSettings`, `LoopPlanner` (contours, zones, the k-step loop with
  its own replay).
- `ur3_draw/sketch_planning/stroke_planner.py`: `StrokePlanner` protocol shared by `SketchPlanner` and
  `LoopPlanner`.
- Changed: `sketch_targets/image_file.py` (full-frame loading), `ur3_draw/sketch_planning/sketch_episode.py`
  (planner protocol, rectangular box and placement), `scripts/write_sketches.py` (planner choice, loop options,
  new scores), `scripts/sketch_episode_video.py` (rectangular panels), `ur3_draw/sketch_planning/__init__.py`.

## Responsibilities

- Metrics read images and return scores; they own no state.
- `PencilLayer`, `ToneGoal`, `LoopSchedule`, `RegionMask`, `ForceRegions`, `RegionLines` are pure functions of their
  inputs and settings.
- `LoopPlanner` owns the planning loop: the strokes so far and its private replay ink.
- `SketchEpisodeFactory` owns one episode's construction; it calls the planner through `StrokePlanner`.

## State Ownership

- Strokes of a plan: `LoopPlanner.plan` builds a list locally and returns an immutable `SketchStrokes`.
- Replay ink used while planning: owned by `LoopPlanner` (its own `PencilInk`, reset before every replay); the
  factory's replay ink and the rig's ink are separate objects.
- Target darkness: `TargetImage` (immutable); goal darkness: computed per plan by `ToneGoal`, not stored.

# Interface

## Interfaces

```python
# draw_metrics/tone_overlap.py
OverlapScores(sigma_m, soft_iou, level_iou)
class ToneOverlap:
    def __init__(self, sigma_m: float, low_pct: float, high_pct: float, levels: tuple[float, ...]) -> None: ...
    def normalise(self, darkness: np.ndarray) -> np.ndarray: ...
    def residual(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> np.ndarray: ...
    def compare(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> OverlapScores: ...
    @staticmethod
    def share(residual: np.ndarray, threshold: float) -> tuple[float, float]: ...

# draw_metrics/dark_detail.py
DarkScores(r_dark, gain_dark, r_all, gain_all, dark_share)
class DarkDetail:
    def __init__(self, fine_sigma, coarse_sigma, mask_sigma, dark_level, erode) -> None: ...   # m, m, m, -, m
    def compare(self, drawn, target, px_per_m) -> DarkScores: ...

# ur3_draw/sketch_planning/pencil_layer.py
class PencilLayer:
    @staticmethod
    def line_integral(force: float) -> float: ...            # m, blurred darkness x spacing of one layer
    @staticmethod
    def force_for(integral: float) -> float: ...              # N, inverse, clipped to the table
    @staticmethod
    def darkness(force: float, spacing: float, paper: np.ndarray | float) -> np.ndarray | float: ...
        # added darkness on paper already at `paper`: (line_integral / spacing)(1 - paper / SATURATION)

# ur3_draw/sketch_planning/tone_goal.py
ToneGoalSettings(low_pct, high_pct, top, guided_radius, guided_eps, base_gain, detail_gain_max, noise_sigma)
class ToneGoal:
    def __init__(self, settings: ToneGoalSettings) -> None: ...
    def mapped(self, target: TargetImage) -> np.ndarray: ...                    # [0, 1]
    def goal(self, target: TargetImage, px_per_m: float) -> np.ndarray: ...    # darkness in [0, top]

# ur3_draw/sketch_planning/loop_schedule.py
LoopStep(turn_deg, spacing, offset, scale, min_length)       # m, -, m (comparison and cleaning scale), m
class LoopSchedule:
    @staticmethod
    def geometric(k, scale_max, scale_min, spacing_max, spacing_min, turns) -> tuple[LoopStep, ...]: ...

# ur3_draw/sketch_planning/region_mask.py
class RegionMask:
    @staticmethod
    def disk(radius_px: float) -> np.ndarray: ...
    @staticmethod
    def open(mask: np.ndarray, radius_px: float) -> np.ndarray: ...
    @staticmethod
    def close(mask: np.ndarray, radius_px: float) -> np.ndarray: ...

# ur3_draw/sketch_planning/guided_filter.py
class GuidedFilter:
    @staticmethod
    def smooth(image: np.ndarray, guide: np.ndarray, radius_px: float, eps: float) -> np.ndarray: ...

# ur3_draw/sketch_planning/force_regions.py
StepRegions(region, band, forces, deficit)                   # (H, W) bool, (H, W) int (-1 outside), N, (H, W)
class ForceRegions:
    def __init__(self, forces, margin, detail_area, detail_delta, compare_eps) -> None: ...
    def regions(self, step: LoopStep, goal: np.ndarray, drawn: np.ndarray, px_per_m: float) -> StepRegions: ...

# ur3_draw/sketch_planning/region_lines.py
RegionLine(points, band)                                     # (2, 2) painter m, index into the step's forces
class RegionLines:
    def __init__(self, max_gap: float, inset: float, coverage_area: float) -> None: ...
    def lines(self, step: LoopStep, regions: StepRegions, zones: DirectionZones, target: TargetImage,
              placement: GlyphPlacement) -> tuple[RegionLine, ...]: ...

# ur3_draw/sketch_planning/loop_planner.py
LoopSettings(line_map, contour_tolerance, min_contour_length, contour_force, goal, schedule, forces, margin,
             detail_area, direction (HatchDirections settings), max_hatch_gap, max_strokes, motion)
class LoopPlanner:
    def __init__(self, settings: LoopSettings, pencil: PencilConfig, cell: Workcell) -> None: ...
    pencil: PencilConfig
    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes: ...
    def settings_record(self) -> dict[str, object]: ...

# ur3_draw/sketch_planning/stroke_planner.py
class StrokePlanner(Protocol):
    pencil: PencilConfig
    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes: ...
    def settings_record(self) -> dict[str, object]: ...     # stored as the episode's `sketch_settings`

# sketch_targets/image_file.py
ImageFileTarget.load(path, size_px, crop: str)   # "square" (as now) or "full" (longer side = size_px)

# ur3_draw/sketch_planning/sketch_episode.py
SketchBox(cell, pencil, placement, shape)        # window over the target's rectangle inside the box
SketchEpisodeFactory.placement(size, shape)      # box of side `size`; the target's rectangle centred on the canvas
```

## Inputs

Target (`TargetImage`, any (H, W)); placement (box side, the longer target side spans it); `LoopSettings`;
`PencilConfig`; the workcell (canvas, frame) for the planner's replay.

## Outputs

`SketchStrokes` (contours at the contour force, hatch strokes each with its region's force); episode attributes
`sketch_settings` = `settings_record()` and `planner` ("level" or "loop"); scores per episode: `BlurredTone`,
`ToneOverlap`, `DarkDetail`.

## State Changes

None outside `LoopPlanner.plan`'s local stroke list and its private ink; episodes are written as before.

# Flow

## Main Flow

1. `write_sketches.py --planner loop` builds `LoopPlanner(LoopSettings.default() with the CLI values, pencil, cell)`
   and passes it to `SketchEpisodeFactory`.
2. `factory.make(job, target)`: placement for the target's shape; `planner.plan(target, placement)`:
   a. goal = `ToneGoal.goal(target)`; contours (`ContourLines` with `line_map`) on the remapped target; zones
      (`HatchDirections`) from the contours; contour strokes first at `contour_force`;
   b. for each `LoopStep` s: build + replay the strokes so far on the planner's ink → drawing on the target grid,
      blurred at the step's scale; deficit = goal − drawing; `ForceRegions.regions` → for each region:
      `RegionLines.lines` at the step's direction and spacing, strokes at the region's force; append in
      `StrokeOrder` order; stop when `max_strokes` is reached (the step that crosses it is trimmed by dropping its
      last regions in order of ascending deficit mass);
   c. return `SketchStrokes`.
3. Rows (`SketchTargetBuilder`), replay, optional arm episode and scores as now, on the rectangular `SketchBox`.
4. `sketch_episode_video.py` shows rectangular panels (fit into the panel square, letterboxed).

`ForceRegions.regions` (the per-area decision): goal and drawing are smoothed at the step's scale with a guided
filter whose guide is the goal (`GuidedFilter`), so neither side of a goal edge borrows tone from the other (a
Gaussian of the drawing alone left light halos beside dark areas; a Gaussian of both drew dark rims on the light
side); deficit = smoothed goal − smoothed drawing; needed layer darkness n = deficit / (1 − drawing / SATURATION).
The step's region is n ≥ d(f_min) / 2 + margin (the lightest layer brings the drawing closer by more than `margin`),
opened at scale / 2 and closed at scale / 4 (`RegionMask`) as one region; its components smaller than `detail_area`
are kept only where the goal is darker than its surroundings at the step's scale. Inside the region each pixel takes
the force whose layer darkness is nearest to n (smoothed at scale / 2): one force per area, the bands tiling the
region. `RegionLines` treats band borders like direction-zone borders: a line is cut there without shortening and
continues at the other band's force. No per-step cap and no step-count gate.

Measured before the plan (experiment `R16`, 16 steps at 1.0 → 0.7 mm, per-stroke force, Vermeer target): budget
2,500 → spacing scales up to 2.9 and missing share 8.6 %; budget 4,000 → no scaling, 1,708 strokes, 47k rows, missing
share 2.8 %, soft IoU 0.851 / 0.910, dark-interior r 0.544.

# Code Mapping

## Modules

| Module | File |
|---|---|
| tone overlap metric | `draw_metrics/tone_overlap.py` |
| dark detail metric | `draw_metrics/dark_detail.py` |
| pencil layer darkness | `ur3_draw/sketch_planning/pencil_layer.py` |
| tone goal | `ur3_draw/sketch_planning/tone_goal.py` |
| step schedule | `ur3_draw/sketch_planning/loop_schedule.py` |
| region morphology | `ur3_draw/sketch_planning/region_mask.py` |
| guided filter | `ur3_draw/sketch_planning/guided_filter.py` |
| force regions | `ur3_draw/sketch_planning/force_regions.py` |
| region lines | `ur3_draw/sketch_planning/region_lines.py` |
| loop planner | `ur3_draw/sketch_planning/loop_planner.py` |
| planner protocol | `ur3_draw/sketch_planning/stroke_planner.py` |

## Interfaces

As in Interface → Interfaces, each in the file of its module; exports in `ur3_draw/sketch_planning/__init__.py` and
`draw_metrics/__init__.py`.

## State

Stroke list and private ink: `loop_planner.py`; target darkness: `sketch_targets/target_image.py`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Metrics `ToneOverlap` and `DarkDetail` in `draw_metrics`.

### Files

`draw_metrics/tone_overlap.py`, `draw_metrics/dark_detail.py`, `draw_metrics/__init__.py`, `docs/blurred_tone.md`
(new sections).

### Structures

`OverlapScores`, `ToneOverlap`, `DarkScores`, `DarkDetail`.

### Affected Modules

draw_metrics.

### Dependencies

None.

### Observation

Scores of stored experiment replays (`runs/sketch/steps/out_pressure/work/`) equal the experiment's `results.json`
values.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Pure building blocks: `PencilLayer`, `ToneGoal`, `LoopSchedule`, `RegionMask`.

### Files

`ur3_draw/sketch_planning/pencil_layer.py`, `tone_goal.py`, `loop_schedule.py`, `region_mask.py`.

### Structures

`PencilLayer`, `ToneGoalSettings`, `ToneGoal`, `LoopStep`, `LoopSchedule`, `RegionMask`.

### Affected Modules

sketch_planning (new files only).

### Dependencies

None.

### Observation

`line_integral(8 N)` = 0.1975 mm and `force_for(line_integral(F))` = F on the table; goal of `still_life_012` and the
Vermeer target equal the experiment's goal images; schedule values printed.

## Phase 3

Phase Status: completed

Round: 1

### Goal

Targets and drawing box of any aspect ratio.

### Files

`sketch_targets/image_file.py`, `ur3_draw/sketch_planning/sketch_episode.py` (`SketchBox`, placement),
`scripts/sketch_episode_video.py` (panels), `runs/sketch/image_copy/make_targets_v2.py` (new set
`image_copy_v2`, full frame, from the licensed sources of `image_copy_v1`).

### Structures

`ImageFileTarget.load(..., crop)`, `SketchBox(..., shape)`, `SketchEpisodeFactory.placement(size, shape)`.

### Affected Modules

sketch_targets, sketch_planning (episode), video script.

### Dependencies

None.

### Observation

Square targets give the same box, placement and scores as before (level planner replay of `still_life_v1` unchanged);
a non-square target's box window equals its rectangle (printed shape, corners).

## Phase 4

Phase Status: completed

Round: 2

### Goal

One step's regions and lines: `ForceRegions`, `RegionLines`.

### Files

`ur3_draw/sketch_planning/force_regions.py`, `region_lines.py`.

### Structures

`ForceRegion`, `ForceRegions`, `RegionLines`.

### Affected Modules

sketch_planning (new files).

### Dependencies

Phase 2.

### Observation

On one target and one step: region areas per force, line counts, a region image.

## Phase 5

Phase Status: completed

Round: 3

### Goal

`LoopPlanner`, `StrokePlanner`, factory integration.

### Files

`ur3_draw/sketch_planning/loop_planner.py`, `stroke_planner.py`, `sketch_episode.py`, `sketch_planner.py`
(`settings_record`), `__init__.py`.

### Structures

`LoopSettings`, `LoopPlanner`, `StrokePlanner`.

### Affected Modules

sketch_planning.

### Dependencies

Phases 2, 3, 4.

### Observation

Replay of `still_life_012` and the Vermeer target: strokes, rows, soft IoU, dark detail r; two plans of one target
are equal (determinism).

## Phase 6

Phase Status: completed

Round: 4

### Goal

`write_sketches.py --planner loop` with the loop options and the new scores; default k, spacing and budget chosen
from a replay grid on `still_life_v1` and `image_copy_v2` (rows ≤ about 80k).

### Files

`scripts/write_sketches.py`, `ur3_draw/sketch_planning/loop_planner.py` (`LoopSettings.default`).

### Structures

CLI options `--planner`, `--steps`, `--spacing-max`, `--spacing-min`, `--edge-epsilon`; `ToneSummary` with
`ToneOverlap` and `DarkDetail` fields.

### Affected Modules

scripts.

### Dependencies

Phases 1, 5.

### Observation

`episodes.jsonl` of the grid; chosen defaults with their rows.

## Phase 7

Phase Status: completed

Round: 5

### Goal

Arm episodes and videos of `still_life_012`, `still_life_002` and the Vermeer painting (full frame) with the loop
planner; deck updated.

### Files

`data/generated/ur3/sketch_loop/`, `runs/sketch/loop/`, deck media and slides.

### Structures

None.

### Affected Modules

None (runs and deck).

### Dependencies

Phase 6.

### Observation

Arm: no IK non-convergence, contacts or limit events; arm vs replay scores; peak RSS. Videos: rebuilt `paper_tone`
equals the stored one (0 px).

## Phase 8

Phase Status: completed

Round: 6

### Goal

Records.

### Files

`docs/sketch_planning.md`, `docs/sketch_targets.md`, `docs/blurred_tone.md`, `PROJECT.md`, `issues.md`,
`opportunities.md`.

### Structures

None.

### Affected Modules

docs.

### Dependencies

Phase 7.

### Observation

Docs state the measured values of phases 5–7.
