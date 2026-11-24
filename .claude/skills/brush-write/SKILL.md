---
name: brush-write
description: Write characters, a word or a poem with the simulated brush on the UR3 arm and make the video — 毛笔写字、写诗、写一段文字并出视频。Covers glyph sources and fonts, size and speed choice, replay check, arm run, video with the speed badge, and records. Not for changing the brush model or planner (use plan / work).
---

# Trigger

Use when asked to write one or more characters, a word, or a short text / poem with the brush, at a given size or
font, and to make or refresh the writing video.

Do not use for changes to the brush footprint model, the planner or the techniques: those are `plan` / `work` tasks.

# Inputs

Read first:
- `docs/ur3_brush.md`: the brush configurations (`configs/brush.json` kinematic, `configs/brush_dragged.json`
  dragged-contact) and the current measured results;
- `docs/glyph_sources.md`: the glyph sources (`makemeahanzi` and the registered fonts), their licences and coverage;
- `PROJECT.md`: data directories, GPU notes, the BURGER ffmpeg binary.

# Procedure

## 1. Text, font, size

- Check every character is covered by the chosen source (`docs/glyph_sources.md` → coverage); a failed registration
  skips the character.
- Size: the em box sets the stroke width the brush must press. Small boxes (a few cm) need a slower pen speed and the
  press command one row ahead; take the sample spacing (speed) and depth lead from `docs/ur3_brush.md` → Small text:
  a poem at a 25 mm box rather than the large-glyph defaults.

## 2. Replay first

- Single characters, several sources or sizes: `scripts/write_glyphs.py --chars ... --fonts ... --sizes ...
  --brush configs/brush_dragged.json --contact-path --technique ends ... --replay-only --obs-dir runs/...`
  (options in its docstring).
- A text on one sheet (columns, right to left): `runs/brush/model_eval/poem/write_poem.py --text ... --columns ...
  --size ... --column-pitch ... --row-pitch ... --out-dir runs/... --replay-only`.
- Check the glyph overlap (IoU, precision, recall) in `episodes.jsonl` / `summary.json` and look at the replay images
  (`replay.png`, per-character overlap for texts).

## 3. Arm run

- Check `nvidia-smi` first; never stop other users' processes.
- Same command with `MUJOCO_GL=egl` and `--run/--name` (`write_glyphs.py`) or `--h5 data/generated/ur3/<run>/
  <name>.canonical.h5` (`write_poem.py`).
- Check: no IK non-convergence, contacts or limit violations; arm IoU against the replay IoU; tip error.

## 4. Video

```bash
.venv/bin/python runs/brush/model_eval/poem/poem_video.py <canonical.h5> "<title>" "<subtitle>" <out.mp4> \
    --every <k> [--episode ep_<i>]
.venv/bin/python scripts/video_speed_badge.py <out.mp4> <deck media>/<name>.mp4 <speed>
```

- `poem_video.py` shows cam_high and the wrist camera beside a large top-down paper panel; it works for any brush
  episode with a `placement` attribute (older files without `arrays/yaw` use the episode's `pen_yaw`).
  `scripts/brush_episode_video.py` gives the wide three-panel layout.
- Speed = every × 40 fps / 20 Hz (1 → 2×, 5 → 10×). Put it on the badge.
- Required check: the printed rebuilt-vs-stored `paper_mask` difference is 0 pixels. Look at `<out>.last.png`.

## 5. Records

- Results to `docs/ur3_brush.md` (or the run's README under `runs/`), data directories to `PROJECT.md`, problems to
  `issues.md`.
- Commit in English, what and why; no agent attribution; do not push unless asked.

# Stop Conditions

- A character is not covered by the chosen source, or the font's licence does not allow the use.
- GPU is not free enough.
- The rebuilt ink differs from the stored mask, or the arm reports IK failures, contacts or limit violations.

# Completion

- Replay and arm outputs, video with badge, records committed.
- Report: text, font, size, speed, rows, replay and arm IoU (whole text and per character for texts), video speed,
  file locations.
