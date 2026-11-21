# Plan

Plan Status: proposed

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

Data generation and video rendering spend most of their time on avoidable work: duplicate texture uploads, an
oversized display texture, and repeated full-resolution blurs and SSIM per video frame.

## Goal

- Episode loop at least 1.5× faster with bitwise-equal camera images (shared context), and a measured speed / image
  difference table for smaller paper textures, from which a default is chosen;
- video rendering at least 3× faster with the same frames except the live score text (same final scores);
- every change validated by rows/s or wall time and by image or array comparisons against the current outputs.

# Structure

## Modules

- `ur3_draw/runtime/camera_renderer.py`: offscreen rendering of the model cameras.
- `ur3_draw/scene/sheet_spec.py`: paper texture size (`paper_texture_size`).
- `scripts/sketch_episode_video.py`: the copy video.

## Responsibilities

- `CameraRenderer`: one OpenGL context and `MjrContext` for all cameras, each camera with its own `MjvScene`,
  `MjvCamera` and viewport; `upload_texture` uploads once.
- `paper_texture_size`: texture side as the raster side divided by a display factor, rounded to a power of two.
- Video script: per frame one blur of the drawing (for the panel and the score), the target blur computed once; MAE and
  r only.

## State Ownership

- OpenGL context and textures: `CameraRenderer`.
- Paper texels: `PencilInk` / `BrushInk` (unchanged; they already map texels to raster pixels for any texture size).

# Interface

## Interfaces

- `CameraRenderer(model, sizes)` unchanged in signature; `render`, `upload_texture`, `close` unchanged.
- `paper_texture_size(raster_shape, display_factor: int)`; the factor comes from the tool config (pencil, brush).
- `scripts/sketch_episode_video.py` unchanged in options.

## Inputs

- Model, camera sizes; raster shape and display factor.

## Outputs

- Camera images (bitwise equal for the shared context; measured differences for smaller textures).

## State Changes

- One GL context per renderer instead of one per camera.

# Flow

## Main Flow

`EpisodeRunner.run` → `DrawingEnv.step` → ink update → `CameraRenderer.upload_texture` (once) → `observe` →
`CameraRenderer.render` per camera into the shared offscreen buffer with that camera's viewport.

# Code Mapping

## Modules

- Renderer → `ur3_draw/runtime/camera_renderer.py`
- Texture size → `ur3_draw/scene/sheet_spec.py`, tool configs (`configs/pencil.json`, `configs/brush*.json`) and their
  dataclasses (`ur3_draw/config/pencil_config.py`, `brush_config.py`)
- Video → `scripts/sketch_episode_video.py`

## Interfaces

- As in Interface.

## State

- GL context → `camera_renderer.py`.

# Implementation

## Phase 1

Phase Status: pending

Round: 1

### Goal

Shared OpenGL context in `CameraRenderer`.

### Files

`ur3_draw/runtime/camera_renderer.py`.

### Structures

`CameraView` without its own GL context.

### Affected Modules

Runtime rendering.

### Dependencies

None.

### Observation

Camera frames of a short pencil episode and a brush episode bitwise equal to the current renderer; rows/s of the
2,167-row profile episode before and after; GPU memory per process.

## Phase 2

Phase Status: pending

Round: 2

### Goal

Display factor for the paper texture; measure upload time, rows/s and camera-image differences (mean absolute and
p99 per pixel, crops of the wrist view) at factors 1, 2 and 4 for pencil and brush; choose the default.

### Files

`ur3_draw/scene/sheet_spec.py`, `ur3_draw/config/pencil_config.py`, `ur3_draw/config/brush_config.py`, configs.

### Structures

Config field `display_factor`.

### Affected Modules

Scene, tool configs.

### Dependencies

Phase 1.

### Observation

Table per factor; with factor 1 the episode is bitwise equal to Phase 1; `paper_tone` / `paper_mask` are unchanged at
every factor (they are the raster, not the texture).

## Phase 3

Phase Status: pending

Round: 1

### Goal

Video script: one blur per frame shared by panel and score, target blur once, MAE and r without SSIM.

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
