# Plan

Plan Status: completed

# Problem

## Current

- The brush planner (`ur3_draw/brush_planning/`) resamples each stroke median (`StrokeProfiler`), inverts the
  footprint's swept width into press depth (`PressPlanner`) and builds one target row per sample
  (`BrushTargetBuilder`). Entry: a vertical plunge at the first median sample and a 2-row dwell, the bristles at the
  fixed tip-set direction. Exit: a vertical rise at the last sample. Corners and hooks get no separate motion.
- Make Me a Hanzi medians stop short of the stroke outline: along the end tangent, the gap is 1.5 mm (p50) and
  2.3–3.2 mm (p90–p99) at a 15 cm box, over 112,617 strokes. Under ideal tracking 60–67 % of the missed glyph pixels
  at a 7 cm box lie within 8 mm of a median end (ISSUE-020).
- Registered fonts inherit Make Me a Hanzi's strokes and order, but their outline ends differ (Kai tips, Song
  serifs). No stroke-end shape or technique is extracted from them.
- cnchar (MIT) gives a stroke-type sequence for 6,939 characters; 6,807 of 6,811 shared characters have Make Me a
  Hanzi's stroke count; 5 of its 26 codes merge two types (`docs/brush_technique_sources.md`). Locating 折 / 钩
  corners on the medians by turning angle agrees with cnchar's fold count for at most 50.2 % of characters (fixed
  thresholds, top-k peaks with end windows excluded, chord splitting: 0.1–50 %), because medians curl at heads and
  tails and cut corners diagonally.
- The published methods with named techniques (`docs/brush_technique_sources.md`) model 藏锋 / 露锋 entry and
  出锋 / 回锋 exit as stage rules; none models 转 versus 折 or the hook sequence.

## Problem

The planner produces 提按 by width matching but has no stroke-end technique: it under-draws stroke tips, cannot
show 藏锋 heads or 回锋 ends, and treats every source's ends alike. Stroke types are not attached to strokes, and no
corner localisation exists that a later corner / hook technique could rely on.

## Goal

- Every glyph stroke gets its ends measured from its own outline: the median extended to the outline along the end
  tangent at both ends, and an entry kind (露锋 / 藏锋) and exit kind (出锋 / 回锋) classified from the outline widths
  near each end; distributions per source are reported.
- The planner can write a stroke with stroke-end technique: motion over the extended median (the width inversion
  then tapers the depth into the tip), a 藏锋 entry (short reverse move at shallow depth, press and dwell, then
  forward) and a 回锋 exit (press and dwell at the end, then a short move back along the stroke while lifting).
- Stroke-end metrics: overlap within a radius of each stroke end, width profile against distance from the end, and
  the start–end similarity of Wang & Min 2021 (angular-sector pixel counts, cosine).
- Measured comparison of the current planner and the stroke-end technique planner, under ideal tracking and on the
  arm, for the four main glyph sources at 7 cm and 15 cm boxes: whole-glyph IoU / precision / recall and the
  stroke-end metrics; videos of the same characters written both ways.
- Stroke types attached to Make Me a Hanzi strokes (cnchar, count-matched) and a type-constrained limb segmentation
  that locates corners, with its agreement measured; the corner / hook techniques themselves are not in this plan.

# Structure

## Modules

- Stroke ends (`ur3_draw/brush_planning/stroke_ends.py`): median extension and end classification of one stroke,
  in em-box coordinates.
- Stroke technique (`ur3_draw/brush_planning/stroke_technique.py`): the entry and exit motion of one stroke as
  target rows (painter xy, depth), from the stroke's samples, press profile and ends.
- Target building (`ur3_draw/brush_planning/target_builder.py`): assembles a plan from the strokes; with a
  technique planner it uses the extended samples and the technique rows instead of the vertical plunge, dwell and
  rise.
- Glyph episode wiring (`ur3_draw/brush_planning/glyph_episode.py`, `scripts/write_glyphs.py`): selects the
  technique (`none` or `ends`).
- Stroke-end metrics (`draw_metrics/stroke_end_overlap.py`): metrics of an ink mask against a glyph mask around
  given end points.
- Stroke types (`glyph_sources/stroke_types.py`) and limb segmentation (`glyph_sources/limb_segmentation.py`): the
  type sequence of a character from cnchar and the corner positions of a typed median.
- Reports and videos: `scripts/report_stroke_ends.py`, `scripts/report_stroke_types.py`, `scripts/report_planning.py`,
  `scripts/brush_episode_video.py`.

## Responsibilities

- Stroke ends own the extension and classification rule and its parameters (`StrokeEndSettings`).
- Stroke technique owns the entry / exit motion templates and their parameters (`TechniqueSettings`).
- Target building owns the row sequence and `BrushPlan`; it does not decide techniques.
- Metrics only measure; they take end points as input and do not compute them.
- Stroke types and limb segmentation do not feed the planner in this plan.

## State Ownership

- Extended medians and end kinds: computed per stroke by `StrokeEndAnalyzer`, held in `StrokeEnds`, not stored.
- Technique parameters: `TechniqueSettings` defaults in `stroke_technique.py`; the values used per run are written
  in the episode attribute `motion`.
- cnchar data: `data/glyph_sources/cnchar/`, pinned and verified by `scripts/fetch_glyph_data.sh`.

# Interface

## Interfaces

- `StrokeEndAnalyzer(settings: StrokeEndSettings).analyze(stroke: GlyphStroke) -> StrokeEnds`;
  `StrokeEnds`: `median` (extended, em), `head_extension`, `tail_extension` (em), `head_status`, `tail_status`
  (`ExtensionStatus`: `EXTENDED`, `ON_OUTLINE`, `OUTSIDE`, `FOLDS_BACK`), `head_tangent`, `tail_tangent` (unit
  outward end directions, em), `entry: EntryKind` (`EXPOSED` 露锋, `HIDDEN` 藏锋), `exit: ExitKind` (`TAPERED` 出锋,
  `RETURNING` 回锋), and the outline-distance half-widths used by the rule (`head_half_width`, `body_half_width`,
  `tail_half_width`, em).
- `StrokeTechniquePlanner(settings: TechniqueSettings).plan(samples: StrokeSamples, ends: StrokeEnds, em: float,
  planner: PressPlanner, model: BrushFootprintModel) -> StrokeTechnique`, composed of `path(...) -> TechniquePath`
  (entry, press, hold and return sample indices), `entry_rows`, `body_rows` and `exit_rows` (each `-> TechniqueRows`:
  `xy` (K, 2) painter m, `depth` (K,) m). `TechniqueSettings`: `contact_depth`, `press_step`, `reverse_length`,
  `head_factor`, `head_dwell_rows`, `return_length`, `tail_hold_rows`.
- `BrushTargetBuilder(profiler, planner, model, canvas, motion, technique: StrokeTechniquePlanner | None = None,
  ends: StrokeEndAnalyzer | None = None)` (both or neither); `build` unchanged.
- `GlyphPlanner(cell, motion, planner_mode, technique: TechniqueSettings | None = None)`; `motion_record` is the
  episode attribute `motion`: the `MotionSettings` fields, `technique` (`none` / `ends`), `technique_settings` and
  `end_settings`.
- `stroke_end_overlap(ink_mask, glyph_mask, end_points_px: np.ndarray, radius_px: float) -> EndOverlap`
  (iou, precision, recall and pixel counts per end; `EndOverlap.concatenate`); `own_stroke_ink(ink_mask,
  glyph_mask, stroke_mask)` for the own-stroke reference; `EndWidthProbe(probe, spacing, reach)` with
  `stations(median_xy, from_tail) -> EndStations` and `widths(mask, stations)`; `end_width_profile(ink_width,
  glyph_width, union_width, distance, bin_edges, crossing_margin) -> EndWidthProfile`;
  `start_end_similarity(ink_mask, glyph_mask, end_point_px, radius_px, sectors: int) -> float`.
- `StrokeTypeTable(order_path: Path, table_path: Path).types(char: str, stroke_count: int) -> tuple[StrokeType, ...]
  | None` (None when missing or when the count differs); `StrokeType`: `code`, `names` (one or two), `fold_count`.
- `LimbSegmenter().segment(median: np.ndarray, stroke_type: StrokeType) -> LimbSegmentation` (limb boundaries,
  limb directions, chosen name for merged codes, a fit score).
- `scripts/brush_episode_video.py <canonical.h5> <episode> <title> <out.mp4>`: cam_high | wrist | top-down ink
  rebuilt from the stored tip path, with the agreement against the stored paper mask printed.

## Inputs

Glyphs from `GlyphSourceSet` (Make Me a Hanzi and the registered fonts); cnchar `stroke-order-jian.json` and
`stroke-table.json`; brush config `configs/brush.json`; `ADOPTED_MOTION`.

## Outputs

- `scripts/write_glyphs.py --technique {none,ends}`: episodes with `motion` recording the technique and its
  settings; observation files as today plus per-stroke end points.
- `scripts/report_planning.py`: stroke-end metric tables.
- `scripts/report_stroke_ends.py`, `scripts/report_stroke_types.py`: distributions and overlay images.
- Videos under `runs/technique_eval/videos/`.

## State Changes

New data directory `data/glyph_sources/cnchar/`. No change to the brush footprint model, the ink model or the rig.

# Flow

## Main Flow

1. `write_glyphs.py --technique ends` builds `BrushTargetBuilder` with `StrokeEndAnalyzer` and
   `StrokeTechniquePlanner`.
2. Per stroke: `StrokeEndAnalyzer.analyze` → extended median and end kinds → `StrokeProfiler.samples` on the
   extended median → `StrokeTechniquePlanner.plan`: technique path, bristle direction simulated along the written
   path, `PressPlanner` inversion of the body depths, entry / body / exit rows.
3. Episode on the rig and ideal-tracking replay, as today.
4. `report_planning.py` computes whole-glyph and stroke-end metrics from the observation files;
   `brush_episode_video.py` renders chosen episodes.
5. Separately, `report_stroke_types.py` tags Make Me a Hanzi strokes with `StrokeTypeTable` and segments them with
   `LimbSegmenter`.

# Code Mapping

## Modules

As listed under Structure → Modules.

## Interfaces

- `StrokeEndAnalyzer`, `StrokeEnds`, `StrokeEndSettings`, `EntryKind`, `ExitKind`, `ExtensionStatus` →
  `stroke_ends.py`.
- `StrokeTechniquePlanner`, `TechniqueSettings`, `TechniqueRows`, `TechniquePath`, `StrokeTechnique` →
  `stroke_technique.py`; technique wiring and the `motion` record → `glyph_planner.py`.
- `EndOverlap`, `stroke_end_overlap`, `own_stroke_ink`, `EndWidthProbe`, `EndStations`, `EndWidthProfile`,
  `end_width_profile`, `start_end_similarity` → `draw_metrics/stroke_end_overlap.py`.
- `StrokeTypeTable`, `StrokeType` → `glyph_sources/stroke_types.py`; `LimbSegmenter`, `LimbSegmentation` →
  `glyph_sources/limb_segmentation.py`.
- Episode video → `scripts/brush_episode_video.py`.

## State

- `data/glyph_sources/cnchar/` ← `scripts/fetch_glyph_data.sh`.
- Run outputs: `runs/technique_ends/`, `runs/technique_metrics/`, `runs/stroke_types/`, `runs/technique_eval/`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Median extension and stroke-end classification for every stroke of every source.

### Files

- `ur3_draw/brush_planning/stroke_ends.py` (new), `ur3_draw/brush_planning/__init__.py`
- `scripts/report_stroke_ends.py` (new)

### Structures

`StrokeEnds`, `StrokeEndSettings`, `EntryKind`, `ExitKind`, `StrokeEndAnalyzer`.

### Affected Modules

Stroke ends.

### Dependencies

None.

### Observation

Over GB2312 level 1 for the four main sources: extension lengths (p50 / p90 / p99, mm at 15 cm), the share of ends
with no outline hit, head / body / tail width distributions and the resulting entry / exit class shares per source;
overlay images (outline, original and extended median, end classes) for at least 40 characters per source,
inspected. The classification thresholds are chosen from the measured distributions and stated with them.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Stroke-end technique in the planner: motion over the extended median, 藏锋 entry and 回锋 exit, selectable with
`--technique {none,ends}`; `none` reproduces the current plans exactly.

### Files

- `ur3_draw/brush_planning/stroke_technique.py` (new), `ur3_draw/brush_planning/target_builder.py`,
  `ur3_draw/brush_planning/glyph_planner.py`, `ur3_draw/brush_planning/glyph_episode.py`,
  `ur3_draw/brush_planning/__init__.py`
- `scripts/write_glyphs.py`
- `docs/ur3_brush.md` (brush planning section)

### Structures

`TechniqueSettings`, `TechniqueRows`, `StrokeTechniquePlanner`.

### Affected Modules

Stroke technique; target building; glyph episode wiring.

### Dependencies

Phase 1.

### Observation

- `--technique none` plans equal to the current plans (row arrays bitwise) for a fixed character set.
- Per-stroke plots of planned xy and depth against row for the four entry / exit combinations.
- Ideal-tracking replay of 50 characters × 4 sources at 15 cm for a small grid of the technique settings (reverse
  length, head depth factor and dwell, return length): whole-glyph IoU / precision / recall per setting; the chosen
  defaults are stated with the grid.
- Top-down ink of 永 and two hooked characters per source, `none` and `ends` side by side, inspected.
- On the arm, 20 characters × 4 sources at 6 cm for the exit settings (rows held at the tail before lifting, return
  length): tail-disc recall and precision per setting. On the arm the current planner's tail-disc recall is 0.45
  at 6 cm and 0.69 at 15 cm against 0.78 / 0.82 under ideal tracking, so the exit settings cannot be chosen from
  ideal tracking alone.

## Phase 3

Phase Status: completed

Round: 1

### Goal

Stroke-end metrics, and their values for the current planner on existing Phase 4 / 5 outputs with the unextended
median ends.

### Files

- `draw_metrics/stroke_end_overlap.py` (new), `draw_metrics/__init__.py`
- `scripts/report_planning.py` (an `ends` section)

### Structures

`EndOverlap`.

### Affected Modules

Stroke-end metrics; planning report.

### Dependencies

None.

### Observation

Synthetic masks with known overlap give the expected values (printed, not asserted); on the Phase 5 batch outputs
of the current planner: end-region IoU / recall / precision, width error against distance from the end, and S3, per
source and box, with the radius stated.

## Phase 4

Phase Status: completed

Round: 1

### Goal

cnchar stroke types attached to Make Me a Hanzi strokes and type-constrained limb segmentation, with measured
agreement.

### Files

- `scripts/fetch_glyph_data.sh` (cnchar pin)
- `glyph_sources/stroke_types.py` (new), `glyph_sources/limb_segmentation.py` (new), `glyph_sources/__init__.py`
- `scripts/report_stroke_types.py` (new)
- `docs/glyph_sources.md`

### Structures

`StrokeType`, `StrokeTypeTable`, `LimbSegmenter`, `LimbSegmentation`.

### Affected Modules

Stroke types; limb segmentation.

### Dependencies

None.

### Observation

Tagging coverage over Make Me a Hanzi; per stroke type, the distribution of the segmentation fit score and the
share whose limb directions match the type; the resolution of merged codes; overlays of at least 60 characters
inspected, including the probe's failure cases (竖弯钩, 横折折折钩 / 横撇弯钩, 横折折撇, 撇点).

## Phase 5

Phase Status: completed

Round: 3

### Goal

Measured comparison of `--technique none` and `--technique ends`, with videos.

### Files

- `scripts/brush_episode_video.py` (new)
- `scripts/report_planning.py`: read the `motion` attribute written since Phase 2 (`technique`,
  `technique_settings`, `end_settings`; the `ends` section raises `TypeError` on it today), rebuild plans with the
  recorded technique, and measure at the extended end points as well as the original ones
- `docs/ur3_brush.md` (brush planning section: technique results)

### Structures

None new.

### Affected Modules

Reports; documentation.

### Dependencies

Phase 2, Phase 3.

### Observation

- Ideal tracking: 300 GB2312 level-1 characters × 4 main sources × 7 cm and 15 cm, both techniques. On the arm: 60
  characters × 4 sources × both boxes, both techniques. Per source and box: whole-glyph IoU / precision / recall,
  stroke-end IoU / recall / precision per end kind, width error against distance from the end, S3, steps per
  character; contact sheets of the same characters side by side, inspected.
- Arm videos (cam_high, wrist, top-down ink rebuilt step by step) of 永 and two more characters, written with both
  techniques; the rebuilt ink agrees with the stored paper mask (differing pixels printed).
