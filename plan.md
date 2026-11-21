# Plan

Plan Status: completed

# Problem

## Current

- `Hatching` (`ur3_draw/sketch_planning/hatching.py`) draws each tone level as one layer of straight parallel lines
  at a fixed view angle (`HatchLayer.angle_deg`: 45°, 135°, 0°, 90°, 22.5°, 112.5°, 67.5°, 157.5° for levels 1–8),
  the same angle everywhere in the drawing box. Contours (`ContourLines`) are traced first but do not influence the
  hatching.
- Dark regions therefore carry up to eight global directions crossing at right angles and 22.5° multiples: a
  square/star mesh. Non-periodic gaps (`hatch_gap_spread` 0.5) removed the periodic lattice but not the mesh of fixed
  directions (`docs/sketch_planning.md` → Gap spread and 1,500 strokes; ISSUE-047).
- Level regions are few and large: on the Vermeer target one connected region covers 67–100 % of the box at every
  level, on still_life_012 one region covers 27–96 %, so a single direction per tone region would still be global.

## Problem

Hatch direction does not follow the drawing's structure. The literature (Research
`topics/robot-painting-reproduction/survey.md` §2.5) agrees that hatching follows the form, that a global constant
direction is the condition under which shape judgement is worst (Interrante-Kim01, Kim04), that image-only methods
take direction from contour or edge tangents and keep a single direction for the background (Salisbury97,
Hays-Essa04, FBIA, Yang-Min12, Tong21), and that artists' cross layers need not be perpendicular (Kalogerakis12);
Chinese teaching adds each further layer at a slightly changed angle (朱晓华-于才晟24).

## Goal

Hatch directions derived from the contour polylines of the same plan:

- every hatch line lies in a zone whose base direction is the local contour direction (distance-weighted), or the
  background direction far from contours;
- the layers of darker levels turn by small angles relative to the zone's base direction, so that crossings are
  acute (no right-angle grid) unless a setting asks for it;
- measured on the 24 still lifes and the 6 image files at the default budget: share of hatch length whose direction
  is within 15° of the local base direction, near-right-angle crossing share (pairs of overlapping layers 75–90°
  apart), blurred MAE / r against the current planner, strokes, rows; raw crops; arm copies and videos of
  still_life_012, still_life_002 and the Vermeer target.

# Structure

## Modules

- `ur3_draw/sketch_planning/hatch_directions.py` (new): `HatchDirections`, the zone map of a target from its contour
  polylines.
- `ur3_draw/sketch_planning/hatching.py`: runs of each layer inside each zone at the zone's base direction plus the
  layer's turn.
- `ur3_draw/sketch_planning/sketch_planner.py`: settings; passes the traced contours to the hatching.
- `scripts/write_sketches.py`: line-character measures for the new directions.

## Responsibilities

- `HatchDirections`: base orientation field and zones; nothing about levels, spacing or budget.
- `Hatching`: tone levels, line placement, runs; takes the zone map as input.
- `SketchPlanner`: owns the order contours → zones → hatching → budget fit.

## State Ownership

- Contour polylines: produced by `ContourLines.trace`, owned by the `plan` call (unchanged).
- Zone map (base angle per zone, zone label per target pixel): created by `HatchDirections.zones`, owned by the
  `plan` call, read by `Hatching.lines`.
- Settings: `SketchSettings` (frozen dataclass), owned by the caller.

# Interface

## Interfaces

- `HatchDirections(sigma: float, min_weight: float, background_deg: float, bin_deg: float, min_zone_area: float)`
  - `zones(contours: tuple[np.ndarray, ...], target: TargetImage, placement: GlyphPlacement) -> DirectionZones`
- `DirectionZones` (frozen dataclass): `labels` (H, W) int on the target grid, `angles_deg` (Z,) base view angle of
  each zone, `confidence` (H, W) float, `background` (H, W) bool.
- `HatchLayer(level: int, turn_deg: float, spacing: float, offset: float)`: `angle_deg` is replaced by `turn_deg`,
  the layer's turn relative to the zone's base angle.
- `Hatching.lines(target, placement, spacing_scale, zones: DirectionZones)`.
- `SketchSettings`: new fields `direction_sigma`, `direction_min_weight`, `background_deg`, `direction_bin_deg`,
  `min_zone_area`; `layers` with `turn_deg`.

## Inputs

- Contour polylines in painter m (as traced), the target darkness, the placement.

## Outputs

- Hatch runs per layer as now ((2, 2) painter m each), grouped by layer; the zone of a run is recoverable from its
  midpoint.

## State Changes

- None outside the `plan` call; plans stay deterministic.

# Flow

## Main Flow

1. `ContourLines.trace` → contour polylines (unchanged).
2. `HatchDirections.zones`:
   - doubled-angle vectors (cos 2θ, sin 2θ) of all contour segments, weighted by segment length and
     exp(−d² / 2σ²) of each target pixel's distance d to the segment, summed per pixel;
   - summed weight below `min_weight` → background (angle `background_deg`);
   - elsewhere the base angle is half the angle of the summed vector, quantised to `bin_deg` bins;
   - zones = connected components of equal bins (and the background); zones smaller than `min_zone_area` merge into
     the neighbouring zone they share the longest border with.
3. `Hatching.lines`: for each layer and each zone, lines at base angle + `turn_deg` with the layer's spacing, offset
   and gap sequence, clipped to the zone; runs are the stretches inside both the zone and the layer's level region
   (same sampling, bridging, minimum length and inset as now).
4. `SketchPlanner._fit_hatching`: spacing-scale search as now; order as now (layer by level, nearest neighbour within
   a layer).

# Code Mapping

## Modules

- `HatchDirections`, `DirectionZones` → `ur3_draw/sketch_planning/hatch_directions.py`
- `Hatching` → `ur3_draw/sketch_planning/hatching.py`
- `SketchSettings`, `SketchPlanner` → `ur3_draw/sketch_planning/sketch_planner.py`
- exports → `ur3_draw/sketch_planning/__init__.py`

## Interfaces

- As in Interface, same files.

## State

- Zone map → created in `hatch_directions.py`, held by `SketchPlanner.plan`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

`HatchDirections` and `DirectionZones`: base orientation field and zones from contour polylines.

### Files

`ur3_draw/sketch_planning/hatch_directions.py`, `ur3_draw/sketch_planning/__init__.py`.

### Structures

`HatchDirections`, `DirectionZones`.

### Affected Modules

Sketch planning (new module only).

### Dependencies

None.

### Observation

Overlays of zones and base directions on still_life_012, still_life_002, still_life_005 and the Vermeer target; zone
counts and areas; share of background; for synthetic inputs (one straight contour, two parallel contours, a circle)
the zone angles against the expected tangents; time per target.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Hatching inside zones at base angle + layer turn; settings and planner wiring; measures of direction relative to the
base field and of near-right-angle crossings in `write_sketches.py`.

### Files

`ur3_draw/sketch_planning/hatching.py`, `ur3_draw/sketch_planning/sketch_planner.py`, `scripts/write_sketches.py`
(command-line options for the new settings).

### Structures

`HatchLayer.turn_deg`, new `SketchSettings` fields.

### Affected Modules

Sketch planning, sketch episode script.

### Dependencies

Phase 1.

### Observation

Replays of the 24 still lifes and 6 image files: strokes, rows, MAE / r at 2 / 4 / 8 mm, drawn mean, outside share,
crossing angles within a zone (the pairwise differences of the turns, by construction) and before/after crops, against
the current planner;
plan determinism across two processes; brush plans unchanged.

## Phase 3

Phase Status: completed

Round: 3

### Goal

Choose the defaults by a small replay grid: layer turns (a fan of ±15–45° around the base against right-angle
pairs), `direction_sigma`, `direction_bin_deg`, `background_deg`.

### Files

`ur3_draw/sketch_planning/sketch_planner.py` (defaults), `docs/sketch_planning.md`.

### Structures

None.

### Affected Modules

Sketch planning defaults.

### Dependencies

Phase 2.

### Observation

Grid table (24 + 6 targets) and crops of dark and light regions per setting; the chosen setting with its reasons.

## Phase 4

Phase Status: completed

Round: 4

### Goal

Arm copies and videos of still_life_012, still_life_002 and the Vermeer target at the new defaults, deck media
without the grid look; records.

### Files

`docs/sketch_planning.md`, `PROJECT.md`, `issues.md`.

### Structures

None.

### Affected Modules

None (runs and records).

### Dependencies

Phase 3.

### Observation

Arm − replay MAE / r, tip error, IK / contacts / limits, rebuilt `paper_tone` against stored, video frames.
