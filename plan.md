# Plan

Plan Status: completed

# Problem

## Current

- A pencil arm episode runs at about 230 rows/s (`docs/sketch_planning.md` → Budget 1,500 and larger zones: 44k
  rows in 247 s). A cProfile of 2,167 rows of `still_life_012` (`runs/sketch/profile/arm60.prof`) spends 9.43 s in
  `EpisodeRunner.run`: `mjr_uploadTexture` 4.97 s (3,170 calls, 53 %), camera rendering 2.2 s (`mjr_readPixels`
  1.25 s, `mjr_render` 0.70 s), `mj_step` 0.99 s, `PencilInk.update` 0.60 s, IK and the rest about 0.7 s.
- The upload cost comes from two facts: `CameraRenderer` keeps one OpenGL context per camera, so every pen-down
  step uploads the paper texture twice; and the paper texture is 2,048 × 2,048 texels (`paper_texture_size` of the
  2,376 × 1,680 pencil raster), about 12.6 MB per upload with mipmaps.
- `scripts/sketch_episode_video.py` takes about 4–5 min per copy. A cProfile of 2,167 rows at `--every 20`
  (`runs/sketch/profile/video60.prof`, 20.0 s) spends 11.3 s in Gaussian filtering (`BlurredTone._blur`, 337 calls:
  the blurred drawing panel and the live score, which blurs the drawing and the target again every frame), 1.8 s in
  SSIM (part of the live score though only MAE and r are shown), 1.2 s in Pillow resizes.
- An arm run holds the whole episode in memory (about 0.4 GiB per 1,000 rows, nearly all camera frames), which limits
  how many copies run in parallel.

## Problem

Video rendering spends most of its time on repeated full-resolution blurs and SSIM per frame. (The episode-loop
speed-ups are recorded in `opportunities.md` → OPT-026.)

## Goal

- video rendering at least 3× faster with the same frames except the live score text (same final scores);
- every change validated by rows/s or wall time and by image or array comparisons against the current outputs.

# Structure

## Modules

- `scripts/sketch_episode_video.py`: the copy video.

## Responsibilities

- Per frame one blur of the drawing, shared by the panel and the live score; the target's blur computed once; the
  live score is MAE and r of the two blurred images (the formulas of `BlurredTone.compare`).
- `--plain`: drawing and target (or original) panels only, larger, no blurred row and no live score.

## State Ownership

- All state is local to one script run.

# Interface

## Interfaces

- `scripts/sketch_episode_video.py <canonical.h5> <episode> <title> <subtitle> <out.mp4> [--every] [--sigma]
  [--original] [--plain]`.

## Inputs

- The stored episode (unchanged).

## Outputs

- The video and `<out>.last.png`; the printed rebuild and stored-score checks (unchanged).

## State Changes

- None.

# Flow

## Main Flow

Rebuild the ink row by row as now; at each frame row crop the drawing box, blur it once (not in `--plain`), draw the
panels, write the frame.

# Code Mapping

## Modules

- Video → `scripts/sketch_episode_video.py`

## Interfaces

- As in Interface.

## State

- None.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Video script: one blur per frame shared by panel and score, target blur once, MAE and r without SSIM; option
`--plain` for a layout without the blurred row and the score (drawing and target or original side by side, larger).

### Files

`scripts/sketch_episode_video.py`.

### Structures

None.

### Affected Modules

Video script only.

### Dependencies

None.

### Observation

Wall time before and after on the same episode; frames compared (identical except the score line, whose values
match the current ones to the printed precision); the final rebuild and score checks unchanged.
