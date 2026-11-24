# Plan

Plan Status: completed

# Problem

## Current

- Brush writing: `GlyphPlanner` plans each glyph by fixed rules (stroke medians, width inversion by `PressPlanner`,
  stroke-end technique, contact path). Written glyphs are measured by IoU / precision / recall against the glyph
  raster, per-stroke width error and end-disc overlap (`docs/ur3_brush.md` → Measures). Characters with many short
  strokes stay lowest in every source (ISSUE "brush writing quality per character"). No step revises a plan after
  seeing its ink.
- Pencil: one pencil (`configs/pencil.json`). The tip radius is a constant 0.3 mm, the deposit is `wear_coefficient`
  × F × slide and the darkness saturates at 0.85 (`GraphiteCanvas`). The planner's layer model `PencilLayer` is a
  static table calibrated for that pencil (`FORCE_INTEGRAL`, `LINE_INTEGRAL_8N`, `SATURATION`; `probe_pencil.py`).
  The tip never dulls, the pencil never shortens, and the scene has no other pencil and no place to sharpen or
  exchange one.
- Loop feedback: each loop step reads the drawing from the planner's own `PencilInk` replay of the planned rows
  (`LoopPlanner._feed`, `_drawn_on_grid`): ideal tracking and the exact graphite raster, before any arm motion. The arm
  runs only after the plan is complete; `EpisodeRunner.run` takes the whole row sequence at once.
- Cameras: `cam_high` (D435i, recorded at 640 × 360 on the real rig, vertical FOV 42.6°, its lens 0.97 m from the
  drawing box: 2.9 × 2.0 mm of paper per pixel at 640 × 360, 0.96 × 0.66 mm at 1920 × 1080) and the right wrist D405
  (`right/wrist_cam`, vertical FOV 70.9°, on the tool).
  The paper is A4 (297 × 210 mm) centred at painter (0.295, 0) m; sketches use a 10 cm box at its centre.

## Problem

1. Brush plans are fixed rules. Whether an agent that looks at a written glyph and edits per-stroke parameters does
   better than the rules, and better than a simple automatic correction from the same diagnostics, is unknown.
2. Sketches have one pencil grade; dark areas need four crossing layers at 6 N.
3. The tip state is constant: lines do not widen or lighten as the tip wears, and there is no sharpening or pencil
   exchange.
4. The loop relies on an exact internal raster that a real arm does not have. Reading the drawing from a camera needs a
   perspective rectification of the paper, a photometric mapping to darkness, and a loop that alternates planning and
   execution.

## Goal

- G1, brush planning assisted by an agent: a per-stroke adjustment record (entry and exit technique, offsets of the
  median along its normal, width scale, head and tail extension) that an agent session writes after viewing a glyph's
  ink and diagnostics and the style of its font, applied by code, so that each stroke gets the brush technique of the
  style. Font: 正楷 (regular Kai, the `makemeahanzi` source, Arphic Kai). Observed per round on a small character
  set: IoU, precision, recall, width error and the entry / exit kinds against the
  font's outline, for the agent, the unrefined plan and an automatic correction from the same diagnostics; rounds under
  ideal replay, the last round on the arm.
- G2, pencil grades: HB, 2B and 4B as graphite parameter sets with stated provenance, per-grade layer tables from
  `probe_pencil.py`, and a loop planner that chooses grade and force per area. Observed on the four test targets:
  darkest-area layers, strokes, rows, pencil exchanges, tone against the replay.
- G3, tip wear and stations: the tip radius grows with the graphite it deposits (rate a stated parameter); pencils lie
  in a tray beside the paper; in a sharpening area the tip becomes sharp again and the pencil shorter by a fixed
  length; at a tray slot the held pencil is exchanged. Observed: width and darkness of one long hatch run against its
  length, sharpenings and exchanges per sketch, rows spent at the stations, tip error after shortening.
- G4, camera feedback: the loop reads the drawing from a rendered camera image, rectified by the homography of the
  paper's corners and mapped to darkness by a photometric calibration. Observed: corner error (px, mm), rectified
  darkness against `paper_tone` (blurred r, MAE) per camera and pose; closed-loop arm copies of the test targets
  against replay-fed copies: rows including survey moves, strokes, tone.
- The first pass of every part runs end to end with simple choices and is measured; tuning comes after, as a separate
  plan. The current behaviour stays available and unchanged: with one grade, no wear and replay feedback, plans and rows equal
  today's (`runs/sketch/consolidate/plan_snapshot.py`), and an empty adjustment record gives today's brush plans.

Constraints checked against the goal:
- The GPU free-memory guard of arm runs (`MIN_FREE_MIB`, PROJECT.md) applies to every arm run here; kept.
- Camera images for feedback use modes the real cameras have (D435i up to 1920 × 1080, D405 up to 1280 × 720), so a
  camera loop that works here can work on the rig; arbitrary render sizes would not carry over.
- The agent is an agent session started from this workspace (as the subject-mask reviews); an automated API agent needs
  a project-scoped credential first (OPT-029) and is not planned.
- Grasping a pencil is out of scope: the exchange is a kinematic swap triggered by the tip dwelling at a tray slot.
- No measured data on pencil grades or tip wear exists in the repository (→ Open Decisions).

## Decisions

1. Grade parameters (G2): from published measurements or community measurements (artists' and hobbyists' tests of
   pencil grades) found by a search; each value carries its source; values the search cannot support are marked as
   assumptions.
2. Wear rate (G3): a stated parameter (`dull_rate`), an assumption until measured.
3. Feedback camera (G4): `cam_high` (the top D435i) at 1920 × 1080, a mode of the real camera; the arm leaves its view
   before each image.
4. Font of G1: 正楷 from `makemeahanzi`. 瘦金体 is left out: no font with an open licence exists (ISSUE-051).
5. Flow first: each part first runs end to end with simple choices; optimisation follows separately.

# Structure

## Modules

- Brush refinement: stroke adjustment (record and application), glyph diagnostics (per-stroke errors and the overlay
  the agent reads), refinement script (rounds, agent and automatic modes).
- Pencil grades: grade parameter sets, graphite deposit per grade, per-grade layer tables, probe per grade.
- Pencil tip and stations: tip state (grade, radius, length), wear and sharpening rules, scene stations (tray slots
  with pencils lying beside the paper, sharpening area), dwell detection at the stations in the runtime ink.
- Loop planner: drawing source boundary, grade and force choice, tool events (sharpen, exchange) in the stroke list,
  rows for tool events.
- Execution and camera: segmented episode runner, paper view (render, corners, homography, photometric map), arm and
  camera drawing source.

## Responsibilities

- `StrokeAdjustment` holds bounded edits; `GlyphPlanner` applies them before profiling; it never chooses them.
- `GlyphDiagnostics` measures; the agent or `AutoCorrection` decides edits; `refine_glyphs.py` runs rounds and keeps
  the record of every round.
- `PencilGrade` holds parameters only; `GraphiteCanvas` deposits with the grade and radius it is given; `PencilTip`
  owns the radius and length and changes them only through `wear` and `sharpen`.
- `PencilInk` owns the held tip and the tray and is the only place where a station event changes them.
- `LoopPlanner` reads the drawing only through a `DrawingSource`; it never reads the paper raster of the arm run.
- `PaperView` turns one image into darkness on the drawing box grid; it holds no state between images.
- `SegmentRunner` owns the episode record across segments.

## State Ownership

- Grade parameters: `configs/pencil_grades.json`.
- Per-grade layer tables: `configs/pencil_layers.json`, written by `scripts/probe_pencil.py`.
- Held tip state and tray contents at run time: `PencilInk` (`ur3_draw/runtime/pencil_ink.py`) through its
  `PencilTip` and `PencilTray`.
- Station placement: `configs/stations.json`.
- Photometric calibration of each camera mode: `configs/paper_view.json`.
- Episode rows across segments: `SegmentRunner` (`ur3_draw/runtime/episode_runner.py`).
- Glyph adjustment records: `<run>/adjustments/<font>_<char>_r<round>.json`, written by the agent or `AutoCorrection`,
  read by `GlyphPlanner`.

# Interface

## Interfaces

```python
# ur3_draw/brush_planning/stroke_adjustment.py
@dataclass(frozen=True)
class StrokeAdjustment:
    stroke: int                          # index in the glyph's stroke order
    normal_offset_mm: tuple[float, ...]  # at evenly spaced stations along the median (linear between them)
    width_scale: tuple[float, ...]       # same stations, multiplies the target half-width, in [0.5, 1.5]
    head_extend_mm: float                # in [-3, 3]
    tail_extend_mm: float                # in [-3, 3]
    entry: EntryKind | None              # technique of the head (exposed / hidden); None keeps the planner's choice
    exit: ExitKind | None                # technique of the tail (tapered / returning); None keeps the planner's choice
@dataclass(frozen=True)
class GlyphAdjustment:
    font: str; char: str; round: int; author: str  # "agent" | "auto"
    strokes: tuple[StrokeAdjustment, ...]; note: str
    @staticmethod
    def load(path: Path) -> "GlyphAdjustment": ...
    def save(self, path: Path) -> None: ...
    def apply(self, stroke: int, samples: StrokeSamples, em: float) -> StrokeSamples: ...  # bounds checked

# draw_metrics/glyph_diagnostics.py
@dataclass(frozen=True)
class StrokeDiagnostics:
    stroke: int; width_error_mm: np.ndarray; offset_mm: np.ndarray   # per station
    missing_px: int; excess_px: int; head_overlap: float; tail_overlap: float
class GlyphDiagnostics:
    def measure(self, ink_mask: np.ndarray, glyph: Glyph, plan: BrushPlan) -> tuple[StrokeDiagnostics, ...]: ...
    def overlay(self, ink_mask: np.ndarray, glyph: Glyph, diagnostics: tuple[StrokeDiagnostics, ...]) -> np.ndarray: ...
class AutoCorrection:
    def adjust(self, previous: GlyphAdjustment, diagnostics: tuple[StrokeDiagnostics, ...]) -> GlyphAdjustment: ...

# ur3_draw/config/pencil_grade.py
@dataclass(frozen=True)
class PencilGrade:
    name: str; wear_coefficient: float; saturation_graphite: float; max_darkness: float
    graphite_rgb: tuple[float, float, float]; sharp_tip_radius: float; dull_rate: float; max_tip_radius: float
    sharpen_shortening: float
    @staticmethod
    def load_all(path: Path) -> dict[str, "PencilGrade"]: ...

# ur3_draw/pencil/pencil_tip.py
class PencilTip:
    def __init__(self, grade: PencilGrade, length: float) -> None: ...
    radius: float; length: float; grade: PencilGrade
    def wear(self, graphite: float) -> None: ...   # radius grows with deposited graphite, up to max_tip_radius
    def sharpen(self) -> None: ...                 # radius = sharp_tip_radius, length -= sharpen_shortening

# ur3_draw/pencil/graphite_canvas.py (changed)
def deposit(self, centre_xy: np.ndarray, force: float, slide: float, grade: PencilGrade, radius: float) -> tuple[slice, slice]: ...

# ur3_draw/runtime/pencil_ink.py (changed)
class PencilTray:  # slots: position (painter m) -> PencilTip lying there, or None
    ...
class PencilInk:
    def tip(self) -> PencilTip: ...
    # update(): after the deposit, a dwell of `dwell_rows` with the tip inside the sharpening area sharpens the held
    # tip; a dwell at a tray slot swaps the held tip with the slot's; the tip site and pencil geom follow the length

# ur3_draw/sketch_planning/pencil_layer.py (changed)
class PencilLayer:
    def __init__(self, table: LayerTable) -> None: ...  # from configs/pencil_layers.json, one per grade
    def darkness(self, force: float, spacing: float, paper: np.ndarray | float) -> np.ndarray | float: ...
    def stacked(self, force: float, spacings: tuple[float, ...]) -> float: ...

# ur3_draw/sketch_planning/drawing_source.py
class DrawingSource(Protocol):
    def reset(self) -> None: ...
    def add(self, strokes: SketchStrokes) -> None: ...                     # draw them (replay or arm)
    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray: ...  # darkness on the target grid
    def tip(self) -> PencilTip: ...
class ReplaySource:  # today's PencilInk replay

# ur3_draw/sketch_planning/tool_events.py
@dataclass(frozen=True)
class ToolEvent:
    after_stroke: int; kind: str  # "sharpen" | "exchange"
    grade: str | None             # the grade taken at an exchange

# ur3_draw/runtime/episode_runner.py
class SegmentRunner:
    def run(self, targets: np.ndarray, yaw_offset: np.ndarray) -> None: ...  # BURGER frame, the next segment
    def rows(self) -> int: ...
    def finish(self, source: TargetSource, index: int) -> tuple[Episode, EpisodeMetrics]: ...

# ur3_draw/runtime/paper_view.py
class PaperView:
    def __init__(self, camera: str, size: tuple[int, int], calibration: PhotometricMap,
                 paper_shape: tuple[int, int]) -> None: ...
    def corners(self, image: np.ndarray) -> np.ndarray: ...        # (4, 2) px, detected
    def homography(self, corners: np.ndarray) -> ProjectiveTransform: ...
    def rectify(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # grey on the box grid
    def darkness(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...

# ur3_draw/sketch_planning/camera_source.py
class ArmCameraSource:  # DrawingSource: rows of the new strokes and tool events on SegmentRunner, survey rows, PaperView
```

## Inputs

- Brush: glyphs of `makemeahanzi`, the brush configs, adjustment records.
- Pencil: `configs/pencil.json` (holder, geometry), `configs/pencil_grades.json`, `configs/pencil_layers.json`,
  `configs/stations.json`, `configs/paper_view.json`; the sketch target sets.

## Outputs

- Brush: per-round records, diagnostics, overlays and measures under `runs/brush_refine/`; arm episodes of the final
  round under `data/generated/ur3/brush_refine/`.
- Pencil: probe tables per grade; arm copies under `data/generated/ur3/sketch_grades/` and `sketch_camera/`;
  rectification checks under `runs/sketch/camera/`.

## State Changes

- `PencilTip.radius` grows on every deposit (`wear`) up to `max_tip_radius`; `sharpen` resets it and shortens
  `length`; an exchange swaps the held tip with a tray slot's.
- Phase statuses as below.

# Flow

## Main Flow

Brush refinement round r of one glyph: `GlyphPlanner.plan(glyph, placement, adjustment_r)` → `PlanInkReplay` (rounds
before the last) or `EpisodeRunner` (last) → ink mask → `GlyphDiagnostics.measure` and `overlay` → agent session reads
the overlay and the diagnostics table and writes `adjustment_(r+1)` (or `AutoCorrection.adjust`) →
`GlyphAdjustment.load` → next round. Measures per round: IoU, precision, recall, width error.

Sketch with grades and wear: `LoopPlanner.plan(target, placement, source)`: contours with the starting grade;
per step `source.drawn` → `ForceRegions` with the per-grade layer tables (each pixel takes the grade and force whose
layer darkness is nearest to the need) → lines grouped by grade → `ToolEvent("exchange")` where the grade changes and
`ToolEvent("sharpen")` where `source.tip().radius` passes the threshold → `source.add`. `GlideTargetBuilder` turns a
tool event into a hop to the station, `dwell_rows` at it and a hop back. At run time `PencilInk` sees the dwell and
sharpens or swaps; the tip site moves with the length, so IK keeps the tip on the paper.

Camera loop: `ArmCameraSource.add(plan)` → `SegmentRunner.run` of the plan's rows → survey rows (to the survey pose,
settle) → render the feedback camera → `PaperView.darkness` → `drawn` returns it at the next step. After the plan,
`SegmentRunner.finish` gives the episode; with `ReplaySource` the flow is today's.

# Code Mapping

## Modules

| Module | File |
|---|---|
| stroke adjustment | `ur3_draw/brush_planning/stroke_adjustment.py` (new) |
| glyph planner | `ur3_draw/brush_planning/glyph_planner.py` |
| glyph diagnostics, automatic correction | `draw_metrics/glyph_diagnostics.py` (new) |
| refinement rounds | `scripts/refine_glyphs.py` (new) |
| grades | `ur3_draw/config/pencil_grade.py` (new), `configs/pencil_grades.json` (new) |
| graphite deposit | `ur3_draw/pencil/graphite_canvas.py` |
| tip state | `ur3_draw/pencil/pencil_tip.py` (new) |
| runtime ink, tray, stations | `ur3_draw/runtime/pencil_ink.py` |
| station scene | `ur3_draw/scene/station_spec.py` (new), `ur3_draw/scene/scene_factory.py`, `configs/stations.json` (new) |
| layer tables | `ur3_draw/sketch_planning/pencil_layer.py`, `configs/pencil_layers.json` (new), `scripts/probe_pencil.py` |
| drawing source | `ur3_draw/sketch_planning/drawing_source.py` (new) |
| loop planner | `ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/force_regions.py` |
| tool events | `ur3_draw/sketch_planning/tool_events.py` (new), `ur3_draw/sketch_planning/sketch_planner.py` (`SketchStrokes.events`) |
| rows | `ur3_draw/sketch_planning/glide_target_builder.py` |
| segmented runner | `ur3_draw/runtime/episode_runner.py` |
| paper view | `ur3_draw/runtime/paper_view.py` (new), `configs/paper_view.json` (new), `scripts/check_paper_view.py` (new), `docs/paper_view.md` (new) |
| camera source | `ur3_draw/sketch_planning/camera_source.py` (new) |
| episode script | `scripts/write_sketches.py`, `ur3_draw/sketch_planning/sketch_episode.py` |

## Interfaces

As in Interface; each class in the file of its module.

## State

As in State Ownership.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Segmented episode runner.

### Files

`ur3_draw/runtime/episode_runner.py` (`SegmentRunner` beside `EpisodeRunner`, which becomes one segment),
`docs/ur3_generator.md`.

### Structures

`SegmentRunner`; `EpisodeRecord` with growing buffers.

### Affected Modules

Execution.

### Dependencies

None.

### Observation

A sketch episode run as one segment and as 17 segments (contours + 16 steps) against `EpisodeRunner.run`: equal
observation arrays, ink arrays and metrics (max |difference|).

## Phase 2

Phase Status: completed

Round: 1

### Goal

Pencil grades HB, 2B, 4B: parameters with provenance, deposit per grade, layer tables per grade.

### Files

`ur3_draw/config/pencil_grade.py` (`PencilGrade.apply` turns today's pencil config into a grade's),
`configs/pencil_grades.json`, `configs/pencil_layers.json`, `scripts/probe_pencil.py`, `docs/ur3_pencil.md`.

### Structures

`PencilGrade`; the per-grade layer tables (read by `PencilLayer` from Phase 8 on).

### Affected Modules

Pencil grades, graphite deposit, layer tables.

### Dependencies

None. Starts with the evidence for Open Decision 1 and stops for it if none is found.

### Observation

Probe single lines and hatch fields per grade: darkness against force and passes, line width. The grade equal to
today's pencil reproduces today's probe tables and today's plans exactly.

## Phase 3

Phase Status: completed

Round: 1

### Goal

Stroke adjustments, glyph diagnostics and the automatic correction.

### Files

`ur3_draw/brush_planning/stroke_adjustment.py`, `ur3_draw/brush_planning/glyph_planner.py`,
`draw_metrics/glyph_diagnostics.py`, `scripts/refine_glyphs.py`, `docs/ur3_brush.md`.

### Structures

`StrokeAdjustment`, `GlyphAdjustment`, `StrokeDiagnostics`, `GlyphDiagnostics`, `AutoCorrection`.

### Affected Modules

Brush planning, brush metrics.

### Dependencies

None.

### Observation

An empty adjustment gives byte-identical plans. Three automatic rounds on the character set under ideal replay:
IoU, precision, recall, width error per round; the overlays.

## Phase 4

Phase Status: completed

Round: 1

### Goal

Paper view: corner detection, homography rectification and photometric calibration, measured offline.

### Files

`ur3_draw/runtime/paper_view.py`, `configs/paper_view.json`, `scripts/check_paper_view.py`, `docs/paper_view.md`.

### Structures

`PaperView`, `PhotometricMap`.

### Affected Modules

Execution and camera.

### Dependencies

None.

### Observation

On `cam_high` frames rendered at 1920 × 1080 (and 640 × 360 for comparison) from stored sketch episodes at several
rows, with the arm out of view: detected against projected paper corners (px, mm on the paper), rectified darkness
against `paper_tone` blurred 2 and 4 mm (r, MAE).

## Phase 5

Phase Status: completed

Round: 1

### Goal

Drawing source boundary in the loop planner, with today's replay as `ReplaySource`.

### Files

`ur3_draw/sketch_planning/drawing_source.py`, `ur3_draw/sketch_planning/loop_planner.py`,
`ur3_draw/sketch_planning/__init__.py`, `scripts/write_sketches.py` (passes the source), `docs/sketch_planning.md`.

### Structures

`DrawingSource`, `ReplaySource`.

### Affected Modules

Loop planner.

### Dependencies

None.

### Observation

Plans of the four test targets identical to today's (`plan_snapshot.py`).

## Phase 6

Phase Status: completed

Round: 2

### Goal

Tip wear, the tray of pencils beside the paper and the sharpening area.

### Files

`ur3_draw/pencil/pencil_tip.py`, `ur3_draw/pencil/graphite_canvas.py`, `ur3_draw/runtime/pencil_ink.py`,
`ur3_draw/runtime/pencil_setup.py`, `ur3_draw/runtime/drawing_rig.py`, `ur3_draw/config/station_config.py`,
`ur3_draw/scene/station_spec.py`, `ur3_draw/scene/scene_factory.py`, `configs/stations.json`, `docs/ur3_pencil.md`.

### Structures

`PencilTip`, `PencilTray`.

### Affected Modules

Pencil tip and stations, runtime ink, scene.

### Dependencies

Phase 2 (grades, deposit signature). Wear rate from Open Decision 2.

### Observation

One 2 m hatch run per grade: line width and darkness against run length. A dwell in the sharpening area resets the
radius and shortens the pencil; IK tip error on the paper after shortening; a dwell at a slot swaps grades. Station
reachability (`scripts/scan_reachability.py`) and the rows of one sharpening and one exchange.

## Phase 7

Phase Status: completed

Round: 2

### Goal

Agent-assisted rounds on 正楷 characters (technique and geometry per stroke) and the arm run of the last round;
the stroke index passed explicitly from `BrushTargetBuilder` to the adjustment (ISSUE-052).

### Files

`ur3_draw/brush_planning/target_builder.py`, `ur3_draw/brush_planning/glyph_planner.py`,
`ur3_draw/brush_planning/stroke_adjustment.py`, `scripts/refine_glyphs.py`, `docs/ur3_brush.md`.

### Structures

None new (the stroke index passed explicitly to the adjustment).

### Affected Modules

Brush refinement.

### Dependencies

Phase 3.

### Observation

Agent rounds per character (agent sessions reading overlay and table) against the automatic rounds and the
unrefined plan: IoU, precision, recall, width error per round; the final round on the arm; characters where the
agent and the automatic correction differ most.

## Phase 8

Phase Status: completed

Round: 3

### Goal

Grades and tool events in the loop planner and its rows.

### Files

`ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/force_regions.py`,
`ur3_draw/sketch_planning/pencil_layer.py`, `ur3_draw/sketch_planning/tool_events.py`,
`ur3_draw/sketch_planning/sketch_planner.py`,
`ur3_draw/sketch_planning/glide_target_builder.py`, `scripts/write_sketches.py`, `docs/sketch_planning.md`.

### Structures

`ToolEvent`, `SketchStrokes.events`, per-instance `PencilLayer` from the grade tables.

### Affected Modules

Loop planner, rows, episode script.

### Dependencies

Phases 2, 5, 6.

### Observation

Arm copies of the four test targets with one grade and no wear (equal to today's), with HB / 2B / 4B, and with wear
and sharpening: strokes, rows (stations included), exchanges, sharpenings, darkest-area layers, tone against replay.

## Phase 9

Phase Status: completed

Round: 4

### Goal

Camera-fed loop on the arm.

### Files

`ur3_draw/sketch_planning/camera_source.py`, `ur3_draw/sketch_planning/sketch_episode.py`,
`ur3_draw/sketch_planning/loop_planner.py` (the backdrop group is handed to the source like every other group),
`scripts/write_sketches.py`, `docs/sketch_planning.md`.

### Structures

`ArmCameraSource`, `FeedbackReading` (camera reading against the rig's ink on the target's grid, per reading).

### Affected Modules

Loop planner, execution and camera, episode script.

### Dependencies

Phases 1, 4, 5, 8 (`scripts/write_sketches.py`).

### Observation

The feedback view needs its own 1920 × 1080 context (the base scene's offscreen buffer is 1280 × 720; about 350 MiB),
a texture upload before each survey render, and the survey pose of `docs/paper_view.md` (corner detection fails when
the arm touches the paper outline in the image). Closed-loop arm copies of the four test targets against replay-fed
copies: rows including survey moves, strokes, tone
(blurred r and mean darkness against the target's goal), and the darkness the loop saw against `paper_tone` per step.

## Phase 11

Phase Status: completed

Round: 4

### Goal

Contour shapes on the arm: arm copies at the defaults round the box corners. The worst deviations (2.2–4.5 mm) are at
the starts of contour strokes, where the arm lands still moving the previous stroke's way; the sharp vertices inside
contours are cut by 1.1 mm on average. A contour step of its own and a hold where a contour lands and on its sharp
vertices; defaults chosen from arm copies.

### Files

`ur3_draw/sketch_planning/glide_target_builder.py` (`GlideSettings.contour_spacing`, `corner_dwell`,
`corner_angle`), `scripts/write_sketches.py` (`--contour-spacing`, `--corner-dwell`), `docs/sketch_planning.md`.

### Structures

None new.

### Affected Modules

Row builder of the loop planner.

### Dependencies

None (the defaults keep today's rows until chosen).

### Observation

Arm copies of still_life_012 per setting (`runs/sketch/corners/measure.py`): rows, contour off-path p50 / p95 / max,
cut of each sharp vertex, hatch off-path p95, crops of the box tops.

## Phase 10

Phase Status: completed

Round: 5

### Goal

Records.

### Files

`docs/`, `PROJECT.md`, `issues.md`, `opportunities.md`, `runs/sketch/EXPERIMENTS.md`.

### Structures

None.

### Affected Modules

Records.

### Dependencies

Phases 7, 9, 11.

### Observation

Docs hold the measured tables of every phase; open problems in `issues.md`.
