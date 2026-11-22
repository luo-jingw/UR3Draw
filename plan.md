# Plan

Plan Status: completed

# Problem

## Current

- Mainline (commit 6fdc38e): the loop planner (`ur3_draw/sketch_planning/loop_planner.py`) copies the whole target.
  Goal = percentile map + guided-filter detail, ceiling 0.62; 16 steps, spacing 1.0 → 0.7 mm, forces 2.5–13 N; a
  hatch line is cut into one stroke per force band; contours first at 8 N. Arm copies of still_life_002 / 012 and the
  Vermeer painting: 877–2,272 strokes, 21.7–47.6k rows, 149–298 s, 9.6–19.3 GiB peak RSS (`docs/sketch_planning.md`
  → Loop planner → Arm).
- Uncommitted: the goal-halo fix in `tone_goal.py` (detail gain faded above `detail_limit` 0.06, base compressed
  pointwise) without its doc section; `pyproject.toml` / `uv.lock` with torch, torchvision, sam2 and mediapipe as core
  dependencies.
- Replay experiments in `runs/sketch/loop/` (`merge_trial.py`, `subject_masks.py`; figures indexed in
  `runs/sketch/EXPERIMENTS.md`) on still_life_012, still_life_002, the Vermeer painting and camera:
  - forces ≤ 6 N and spacing 1.2 → 0.84 mm: dark areas are built from several crossing layers instead of 9–13 N
    strokes;
  - one stroke per hatch line, its force changing along it at band borders: 37–55 % fewer strokes at the same replay
    tone; strokes shorter than 2 mm dropped;
  - goal ceiling from the pencil (darkness of n stacked layers at the largest force): with n = 3 the darkest goal
    pixels take 2–3 layers on average (4.7–5.4 at ceiling 0.62); a per-pixel layer cap on top of it changed ≤ 2
    strokes;
  - subject only, from SAM 2.1 hiera-large automatic masks (a mask touching more than 15 % of the image border is
    background; dark parts of background masks touching the subject are its cast shadows): the border rule fails
    near its threshold (camera: the man touches 14.1 %) and cannot recover parts SAM 2 merged into the background
    (the tripod);
  - subject tone = 4 mm Gaussian base of the whole-image map + detail of a curve fitted to the subject alone
    (subject percentiles 15 / 50 / 95 → 0 / 0.3 / 1) × 1–1.5: dark garments stay dark and their folds show; a
    guided-filter split left the detail empty;
  - backdrop: straight lines parallel to the edges of the subject outline, outside it, gaps growing outwards,
    shorter and lighter outwards: 52–78 strokes;
  - combined (detail × 1.5, 3 layers, backdrop): 210–450 strokes and 5.6–12.9k rows, against 793–1,814 strokes and
    20.3–41.5k rows for the mainline defaults (same replay, halo fix included).
- Records behind the code: `docs/sketch_planning.md` has 1,425 lines, most of them tuning logs of the level planner;
  its defaults table is the mainline's; ISSUE-049 was measured on the old goal; `runs/sketch/` holds about 15
  experiment directories; `data/generated/ur3/sketch_*` holds about 50 GB of superseded episodes on a disk 88 % full;
  the deck (version 33) and the videos show whole-image copies; the project skill `sketch-copy` describes the level
  planner.

## Problem

1. The pipeline the experiments converged on exists only in a 509-line experiment script that copies
   `LoopPlanner.plan`.
2. The subject is chosen by a geometric threshold, and the masks are not stored with the targets, so a plan depends
   on a SAM 2 run.
3. `SketchStroke` has one force, so a hatch line is split wherever its force changes.
4. Model tools (torch, sam2, mediapipe) are core dependencies of the drawing code.
5. Docs, records, runs and data have drifted from the current pipeline.

## Goal

- Mainline sketch pipeline at the loop planner's defaults:
  - draws the subject only; subject masks are target data, proposed by SAM 2 and selected by an agent review;
  - subject tone = whole-image base + subject detail, detail factor 1.8;
  - the darkest flat areas take 4 layers, forces ≤ 6 N, spacing 1.2 → 0.84 mm;
  - one stroke per hatch line with its force along it, strokes ≥ 2 mm;
  - backdrop lines along the outline's tangents: longer than in the experiment, starting 0.6 mm from the outline,
    each line kept only where it is at its own distance from the subject (no crossings at concave corners).
- The targets are preliminary tests: settings are chosen from contact sheets of the four test targets, not tuned to
  scores.
- Observed per target, on replay and on the arm: strokes (contours / subject hatching / backdrop), rows, arm time,
  peak RSS, layers over the darkest subject areas (mean, max), executed − planned depth at in-stroke force changes,
  tip error, IK / contact / limit events; sheets and videos. Soft IoU stays in the summaries as a secondary record.
- Records match the code: docs describe the current pipeline compactly; superseded experiment directories archived;
  superseded data deleted only after an explicit confirmation of the listed directories.

Constraints checked against the goal:

- `max_strokes` 4,000 and about 0.4 GiB RSS per 1,000 arm rows (PROJECT.md): kept; the new plans are below 13k rows.
- "Every hatch line is its own stroke; no zigzag joining" (OPT-023, `docs/sketch_planning.md`): kept — only pieces
  of one straight lattice line are joined; no stroke turns.
- Ceiling 0.62 and forces up to 13 N (mainline defaults): replaced by the layer-derived ceiling and forces ≤ 6 N.
- Level planner and stroke optimiser: kept working and not developed further; their strokes follow the new
  `SketchStroke` interface.
- The test portrait of unknown licence stays outside the repository, `data/`, `runs/` and the deck.
- Subject review by an agent session needs no API credential. An automated VLM call would need a project-scoped
  credential recorded in PROJECT.md first; it is not part of this plan.

# Structure

## Modules

- `sketch_targets/target_image.py` (changed): `TargetImage.subject`, the subject mask.
- `sketch_targets/target_set.py` (changed): subject masks stored beside the targets (`<target>.subject.png`, SHA-256
  in `targets.json`); `set_subjects`.
- `sketch_targets/sam_proposals.py` (new): SAM 2 mask proposals of a target, point-prompted masks, numbered
  overlays. The only module that imports torch or sam2 (not exported by `sketch_targets/__init__.py`).
- `sketch_targets/subject_review.py` (new): `MaskProposals`, the review record per target (selected mask ids, point
  prompts, reviewer, note) and the composition of the subject mask (numpy only, so the planner side never imports
  torch).
- `scripts/segment_subjects.py` (new): `propose` (proposals and overlays of a set) and `apply` (review record →
  subject masks in the set, sheet of the masks).
- `ur3_draw/sketch_planning/sketch_planner.py` (changed): `SketchStroke.forces`, one force per segment.
- `ur3_draw/sketch_planning/sketch_target_builder.py` (changed): press depth per segment, ramp at force changes.
- `ur3_draw/sketch_planning/stroke_optimizer.py` (changed): constant per-segment forces in and out.
- `ur3_draw/sketch_planning/region_lines.py` (changed): pieces of one lattice line joined into one line with a band
  per segment; minimum line length.
- `ur3_draw/sketch_planning/pencil_layer.py` (changed): darkness of stacked layers.
- `ur3_draw/sketch_planning/tone_goal.py` (changed): subject tone (whole-image base + subject detail), ceiling passed
  in, zero outside the subject; the whole-image goal for the backdrop.
- `ur3_draw/sketch_planning/backdrop_hatching.py` (new): backdrop lines along the subject outline.
- `ur3_draw/sketch_planning/layer_count.py` (new): hatch layers over each target pixel and their scores
  (observation only).
- `ur3_draw/sketch_planning/loop_planner.py` (changed): subject-only plan (contours clipped to the subject, ceiling
  from `dark_layers`, backdrop after the steps), new defaults.
- `scripts/write_sketches.py`, `scripts/sketch_episode_video.py` (changed): new defaults, layer and depth
  observations.
- `pyproject.toml`, `uv.lock` (changed): optional dependency group `segment` (torch, torchvision, sam2); mediapipe
  removed.
- Records: `docs/sketch_planning.md`, `docs/sketch_targets.md`, `PROJECT.md`, `issues.md`, `opportunities.md`,
  `runs/sketch/EXPERIMENTS.md`, `.claude/skills/sketch-copy/SKILL.md` (only with approval of the skill change).

## Responsibilities

- SAM 2 proposes masks; the agent review decides which of them (and which point prompts) form the subject;
  `SubjectReview` composes; `TargetSet` stores. The planner reads `TargetImage.subject` and runs no model.
- `ToneGoal` turns target and subject into goal darkness under a given ceiling; `LoopPlanner` derives the ceiling from
  `PencilLayer`, its forces and its spacings.
- `RegionLines` places the lines and gives each segment a band; `LoopPlanner` maps bands to forces;
  `SketchTargetBuilder` maps forces to depths.
- `BackdropHatching` is a function of the subject, the whole-image goal and its settings; its strokes are drawn after
  the steps and do not enter the loop's comparison.
- `LayerCount` and the episode measures observe; they change no plan.

## State Ownership

- Subject masks: files in the target set, written only by `TargetSet.set_subjects` (through `segment_subjects.py
  apply`). Review records: `<set>/subject_review.json`, written by the reviewing agent. Proposals:
  `<set>/proposals/`, regenerable.
- Strokes: built by `LoopPlanner.plan`, returned as immutable `SketchStrokes`; the planner's replay ink stays private
  to `LoopPlanner`.
- Goal darkness and ceiling: computed per plan, not stored.

# Interface

## Interfaces

```python
# sketch_targets/target_image.py
@dataclass(frozen=True, eq=False)
class TargetImage:
    name: str
    darkness: np.ndarray                 # (H, W) float32 in [0, 1]
    source: TargetSource
    subject: np.ndarray | None = None    # (H, W) bool, the part to draw; None: no subject selected

# sketch_targets/target_set.py
class TargetSet:
    def set_subjects(self, name: str, subjects: dict[str, np.ndarray]) -> None: ...  # <target>.subject.png + SHA-256
    def load(self, name: str) -> list[TargetImage]: ...  # attaches the recorded subjects, checks their checksums

# sketch_targets/sam_proposals.py
@dataclass(frozen=True)
class MaskProposals:
    masks: np.ndarray    # (M, H, W) bool, largest first
    scores: np.ndarray   # (M,) SAM 2 predicted IoU
class SamProposals:
    def __init__(self, model_id: str, device: str) -> None: ...
    def propose(self, rgb: np.ndarray) -> MaskProposals: ...
    def from_points(self, rgb: np.ndarray, points: np.ndarray, labels: np.ndarray) -> np.ndarray: ...  # (H, W) bool
    @staticmethod
    def overlay(darkness: np.ndarray, proposals: MaskProposals) -> np.ndarray: ...  # (H, W, 3) uint8, numbered masks

# sketch_targets/subject_review.py
@dataclass(frozen=True)
class SubjectSelection:
    target: str
    mask_ids: tuple[int, ...]                        # proposals joined into the subject
    points: tuple[tuple[float, float, int], ...]     # (x px, y px, 1 add / 0 remove) point prompts
    reviewer: str
    note: str
class SubjectReview:
    @staticmethod
    def load(path: Path) -> dict[str, SubjectSelection]: ...
    @staticmethod
    def save(path: Path, selections: dict[str, SubjectSelection]) -> None: ...
    @staticmethod
    def compose(proposals: MaskProposals, selection: SubjectSelection,
                prompted: np.ndarray | None) -> np.ndarray: ...  # selected masks ∪ prompted, holes filled

# ur3_draw/sketch_planning/sketch_planner.py
@dataclass(frozen=True)
class SketchStroke:
    kind: str
    layer: int
    points: np.ndarray                         # (N >= 2, 2) painter m
    forces: tuple[float, ...] | None = None    # N per segment (N - 1 values); None: the row builder's force

# ur3_draw/sketch_planning/sketch_target_builder.py
FORCE_RAMP: float = 0.001  # m along a segment over which the depth moves to the segment's force

# ur3_draw/sketch_planning/region_lines.py
@dataclass(frozen=True)
class RegionLine:
    points: np.ndarray       # (N >= 2, 2) painter m, on one straight lattice line
    bands: tuple[int, ...]   # band index per segment
class RegionLines:
    def __init__(self, max_gap: float, inset: float, coverage_area: float, min_line: float) -> None: ...

# ur3_draw/sketch_planning/pencil_layer.py
class PencilLayer:
    @staticmethod
    def stacked(force: float, spacings: tuple[float, ...]) -> float: ...  # darkness of layers laid one after another

# ur3_draw/sketch_planning/tone_goal.py
@dataclass(frozen=True)
class ToneGoalSettings:
    low_pct: float; high_pct: float                          # whole-image map
    subject_pcts: tuple[float, float, float]; subject_mid: float   # subject curve anchors → 0, subject_mid, 1
    mix_sigma: float; detail_factor: float                   # base / detail split (m), detail factor
    guided_radius: float; guided_eps: float; base_gain: float; detail_gain_max: float; detail_limit: float
    noise_sigma: float
class ToneGoal:
    def goal(self, target: TargetImage, px_per_m: float, top: float) -> np.ndarray: ...   # 0 outside target.subject
    def whole(self, target: TargetImage, px_per_m: float, top: float) -> np.ndarray: ...  # whole-image goal

# ur3_draw/sketch_planning/backdrop_hatching.py
@dataclass(frozen=True)
class BackdropSettings:
    band: float; min_part: float; outline_smooth: float; outline_tolerance: float; edge_min: float
    first_gap: float; gap_growth: float; shrink: float; overhang: float; length_jitter: float; shift_jitter: float
    seed: int
class BackdropHatching:
    def __init__(self, settings: BackdropSettings) -> None: ...
    def strokes(self, subject: np.ndarray, whole_goal: np.ndarray, spacing: float, forces: tuple[float, ...],
                min_line: float, placement: GlyphPlacement, layer: int) -> tuple[SketchStroke, ...]: ...

# ur3_draw/sketch_planning/layer_count.py
@dataclass(frozen=True)
class LayerScores:
    dark_mean: float   # mean layers over the subject's darkest goal pixels
    dark_max: int
    max: int
class LayerCount:
    @staticmethod
    def counts(strokes: SketchStrokes, spacings: tuple[float, ...], shape: tuple[int, int],
               placement: GlyphPlacement) -> np.ndarray: ...
    @staticmethod
    def scores(counts: np.ndarray, goal: np.ndarray, subject: np.ndarray, dark_pct: float) -> LayerScores: ...

# ur3_draw/sketch_planning/loop_planner.py
# LoopSettings gains dark_layers: int, min_line: float, contour_reach: float, backdrop: BackdropSettings
class LoopPlanner:
    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes: ...  # ValueError without subject
```

## Inputs

- Target sets with subject masks; `configs/pencil.json`.
- `segment_subjects.py` only: the SAM 2 checkpoint `facebook/sam2.1-hiera-large` from the Hugging Face hub (public,
  no token), the `segment` dependency group, the GPU.

## Outputs

- `<set>/<target>.subject.png`, `<set>/subject_review.json`, `<set>/proposals/<target>.npz` and overlay PNGs, a sheet
  of the composed masks.
- Plans and episodes as before; the episode attribute `sketch_settings` records the new settings; no new arrays.
- `write_sketches.py` summaries: `LayerScores` and executed − planned depth at in-stroke force changes, beside the
  existing tone and depth scores.

## State Changes

- A target set goes from "no subjects" to "subjects recorded" through `apply`; a new `apply` replaces masks and
  checksums.
- Phase statuses as below.

# Flow

## Main Flow

1. `segment_subjects.py propose --target-set S`: `SamProposals.propose` per target → `proposals/<t>.npz` and a
   numbered overlay.
2. Review: an agent session reads each overlay with the target and writes `subject_review.json` (mask ids, point
   prompts where a part is missing or extra, a note).
3. `segment_subjects.py apply --target-set S`: `SamProposals.from_points` for point prompts → `SubjectReview.compose`
   → `TargetSet.set_subjects`; a sheet of the composed masks for review.
4. `write_sketches.py --target-set S` → `TargetSet.load` (with subjects) → `SketchEpisodeFactory.make` →
   `LoopPlanner.plan`:
   a. top = `PencilLayer.stacked(max(forces), spacings of the first dark_layers steps)` / base_gain;
   b. goal = `ToneGoal.goal(target, px_per_m, top)`, whole = `ToneGoal.whole(target, px_per_m, top)`;
   c. contours (`ContourLines`) kept within `contour_reach` of the subject; direction zones from them;
   d. k steps: replay → `ForceRegions.regions` → `RegionLines.lines` (joined lines, a band per segment) →
      `SketchStroke` with per-segment forces → `StrokeOrder` → feed the planner's ink;
   e. backdrop: `BackdropHatching.strokes(subject, whole, spacing of step 0, forces, min_line, placement, k)` in
      `StrokeOrder` from the last stroke;
   → `SketchTargetBuilder.build` (depth per segment, `FORCE_RAMP` at changes) → replay → arm episode.
5. Measures: tone scores, `LayerCount.scores`, depth at in-stroke force changes; sheets;
   `sketch_episode_video.py`; deck.

# Code Mapping

## Modules

| Module | File |
|---|---|
| target image, subject field | `sketch_targets/target_image.py` |
| target set storage | `sketch_targets/target_set.py` |
| SAM 2 proposals | `sketch_targets/sam_proposals.py` |
| subject review record and composition | `sketch_targets/subject_review.py` |
| subject segmentation CLI | `scripts/segment_subjects.py` |
| strokes | `ur3_draw/sketch_planning/sketch_planner.py` |
| rows | `ur3_draw/sketch_planning/sketch_target_builder.py` |
| stroke optimiser | `ur3_draw/sketch_planning/stroke_optimizer.py` |
| step lines | `ur3_draw/sketch_planning/region_lines.py` |
| layer darkness | `ur3_draw/sketch_planning/pencil_layer.py` |
| tone goal | `ur3_draw/sketch_planning/tone_goal.py` |
| backdrop | `ur3_draw/sketch_planning/backdrop_hatching.py` |
| layer counts | `ur3_draw/sketch_planning/layer_count.py` |
| loop planner | `ur3_draw/sketch_planning/loop_planner.py` |
| exports | `ur3_draw/sketch_planning/__init__.py`, `sketch_targets/__init__.py` |
| episodes, videos | `scripts/write_sketches.py`, `scripts/sketch_episode_video.py` |
| dependencies | `pyproject.toml`, `uv.lock` |

## Interfaces

- `TargetImage.subject` → `sketch_targets/target_image.py`; `TargetSet.set_subjects` → `sketch_targets/target_set.py`.
- `MaskProposals`, `SamProposals` → `sketch_targets/sam_proposals.py`; `SubjectSelection`, `SubjectReview` →
  `sketch_targets/subject_review.py`.
- `SketchStroke.forces` → `sketch_planner.py`; `FORCE_RAMP` → `sketch_target_builder.py`; `RegionLine.bands`,
  `RegionLines(min_line)` → `region_lines.py`; `PencilLayer.stacked` → `pencil_layer.py`.
- `ToneGoalSettings`, `ToneGoal.goal(top)`, `ToneGoal.whole` → `tone_goal.py`; `BackdropSettings`,
  `BackdropHatching` → `backdrop_hatching.py`; `LayerScores`, `LayerCount` → `layer_count.py`; `LoopSettings`
  fields → `loop_planner.py`.

## State

- Subject masks and checksums → `TargetSet` (`target_set.py`), files under `data/sketch_targets/<set>/`.
- Review records → `<set>/subject_review.json`, format in `subject_review.py`.
- Strokes → `LoopPlanner.plan` (`loop_planner.py`); planner ink → `LoopPlanner`.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Commit the goal-halo fix with its doc section; move torch, torchvision and sam2 into the optional dependency group
`segment`; remove mediapipe.

### Files

`ur3_draw/sketch_planning/tone_goal.py` (docstring only), `docs/sketch_planning.md` (Loop planner → Goal halos,
defaults table), `pyproject.toml`, `uv.lock`, `PROJECT.md` (environment: dependency group, SAM 2 checkpoint cache).

### Structures

Dependency group `segment`.

### Affected Modules

Tone goal (documentation), environment.

### Dependencies

None.

### Observation

Goal images of still_life_012 and the Vermeer painting before and after the fix (light rim width beside shadows);
`uv sync` without the group (no torch imported by `import ur3_draw, sketch_targets`) and with `--extra segment`;
`check_loop_planner.py` replay of the three arm targets.

## Phase 2

Phase Status: completed

Round: 2

### Goal

Subject masks as target data, proposed by SAM 2 and selected by an agent review, for still_life_002, still_life_012
and the six targets of `image_copy_v2`.

### Files

`sketch_targets/target_image.py`, `sketch_targets/target_set.py`, `sketch_targets/sam_proposals.py` (new),
`sketch_targets/subject_review.py` (new), `sketch_targets/__init__.py`, `scripts/segment_subjects.py` (new),
`docs/sketch_targets.md`.

### Structures

`TargetImage.subject`, `TargetSet.set_subjects`, `MaskProposals`, `SamProposals`, `SubjectSelection`,
`SubjectReview`; files `<target>.subject.png`, `subject_review.json`, `proposals/`.

### Affected Modules

Sketch targets.

### Dependencies

Phase 1 (`segment` group).

### Observation

Overlays of the proposals; the review record (mask ids, point prompts, notes); a sheet of the composed masks (the
camera's tripod and the still lifes' cast shadows inside the subject); `TargetSet.load` round trip with checksums;
sets without subjects load unchanged.

## Phase 3

Phase Status: completed

Round: 1

### Goal

Per-segment stroke forces and joined hatch lines: a hatch line is one stroke whose force follows its bands; lines
shorter than `min_line` (2 mm) dropped.

### Files

`ur3_draw/sketch_planning/sketch_planner.py`, `ur3_draw/sketch_planning/sketch_target_builder.py`,
`ur3_draw/sketch_planning/stroke_optimizer.py`, `ur3_draw/sketch_planning/region_lines.py`,
`ur3_draw/sketch_planning/loop_planner.py`, `scripts/write_sketches.py`, `docs/sketch_planning.md`.

### Structures

`SketchStroke.forces`, `FORCE_RAMP`, `RegionLine.bands`, `RegionLines(min_line)`, `LoopSettings.min_line`.

### Affected Modules

Strokes, row builder, stroke optimiser, step lines, loop planner, episode script.

### Dependencies

None (shares `docs/sketch_planning.md` with Phase 1: run after it).

### Observation

Level planner and optimiser plans of still_life_012: rows and replay identical to before (0 differing pixels); loop
planner at the current defaults on the four test targets: strokes and rows before / after, replay sheets; one arm
episode of still_life_012: executed − planned depth over rows at in-stroke force changes, against rows at plunges
and rises (ISSUE-046).

## Phase 4

Phase Status: completed

Round: 3

### Goal

Subject tone and layer ceiling: goal only inside the subject, whole-image base + subject detail (factor 1.8);
ceiling from 4 layers at the largest force; forces 2.5, 4, 6 N; spacing 1.2 → 0.84 mm; contours within 1 mm of the
subject; observation of hatch layers.

### Files

`ur3_draw/sketch_planning/tone_goal.py`, `ur3_draw/sketch_planning/pencil_layer.py`,
`ur3_draw/sketch_planning/loop_planner.py`, `ur3_draw/sketch_planning/layer_count.py` (new),
`ur3_draw/sketch_planning/__init__.py`, `docs/sketch_planning.md`.

### Structures

`ToneGoalSettings` (subject and mix fields), `ToneGoal.goal(top)`, `ToneGoal.whole`, `PencilLayer.stacked`,
`LoopSettings.dark_layers`, `LoopSettings.contour_reach`, `LayerScores`, `LayerCount`.

### Affected Modules

Tone goal, layer darkness, loop planner.

### Dependencies

Phase 1 (`tone_goal.py`), Phase 2 (`TargetImage.subject`), Phase 3 (`loop_planner.py`).

### Observation

On the four test targets: goal images, replay sheets at detail factor 1.5 and 1.8, strokes and rows, `LayerScores`
(darkest mean and max layers), two plans per target equal (determinism).

## Phase 5

Phase Status: completed

Round: 4

### Goal

Backdrop hatching in the mainline: lines parallel to the outline's edges, first at 0.6 mm, gaps × 1.3 outwards,
each line 0.92 × the previous length plus an overhang past the edge's ends, kept only where its distance to the
subject matches its own offset; force from the whole-image goal fading over the band.

### Files

`ur3_draw/sketch_planning/backdrop_hatching.py` (new), `ur3_draw/sketch_planning/loop_planner.py`,
`ur3_draw/sketch_planning/__init__.py`, `docs/sketch_planning.md`.

### Structures

`BackdropSettings`, `BackdropHatching`, `LoopSettings.backdrop`.

### Affected Modules

Backdrop, loop planner.

### Dependencies

Phase 3 (`SketchStroke.forces`), Phase 4 (`ToneGoal.whole`, `loop_planner.py`).

### Observation

Backdrop strokes per target; sheets with and without the backdrop; zooms of concave corners (still_life_002 capsule,
Vermeer collar) and of the line ends.

## Phase 6

Phase Status: completed

Round: 5

### Goal

Episodes, videos and deck of the new pipeline: arm copies of still_life_002, still_life_012, the Vermeer painting and
camera.

### Files

`scripts/write_sketches.py` (defaults, layer and in-stroke depth summaries), `scripts/sketch_episode_video.py`
(backdrop layer index, new settings record), `docs/sketch_planning.md` (Episodes, Arm, Videos).

### Structures

Summary fields for `LayerScores` and in-stroke depth error.

### Affected Modules

Episode and video scripts.

### Dependencies

Phase 5.

### Observation

Per arm episode: strokes, rows, run time, peak RSS, tip error, IK / contact / limit events, executed − planned depth
at in-stroke force changes, arm − replay sheet; videos rebuilt from the stored episodes; the deck updated (version
recorded).

## Phase 7

Phase Status: completed

Round: 6

### Goal

Records and tidy-up: docs describe the current pipeline compactly; superseded experiments archived; records
reconciled; superseded data listed and deleted after confirmation; the `sketch-copy` skill updated after approval.

### Files

`docs/sketch_planning.md` (current pipeline: interfaces, row builder, loop planner, episodes, reproduction; the
superseded whole-image loop measurements removed, git keeps them), `docs/sketch_level_planner.md` (new: the level
planner's design, defaults, measurements and tuning record, moved out of `docs/sketch_planning.md`), `docs/sketch_targets.md`, `PROJECT.md` (data directories, environment),
`issues.md` (ISSUE-049 re-measured or closed; new observations), `opportunities.md` (OPT-023 wording; eye strokes
from face landmarks; automated VLM review; level planner retirement; overlap of the two detail stages),
`runs/sketch/EXPERIMENTS.md`, `runs/sketch/archive/` (superseded experiment directories moved),
`data/generated/ur3/sketch_*` (deletion list), `.claude/skills/sketch-copy/SKILL.md`.

### Structures

None.

### Affected Modules

Records only.

### Dependencies

Phase 6.

### Observation

Line counts of `docs/sketch_planning.md` before and after; every interface named in the docs exists in the code;
`du` of `runs/sketch/` and `data/generated/ur3/` before and after; the list of moved and deleted directories.
