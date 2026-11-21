---
name: sketch-copy
description: Copy an image (photo, painting, rendered still life) as a pencil sketch with the simulated UR3 arm and make the video — 临摹素描、铅笔临摹任意图片、出临摹视频。Covers source licence, target set, replay check, arm run, video with the original and the speed badge, and records. Not for changing the sketch planner itself (use plan / work).
---

# Trigger

Use when asked to sketch-copy one or more images with the pencil, re-run a copy at other settings, or make or refresh
copy videos for a page or report.

Do not use for changes to the planner, the pencil model or the metrics: those are `plan` / `work` tasks. If a copy
shows a planner problem, record it in `issues.md` and report it.

# Inputs

Read first:
- `PROJECT.md`: licences, data directories, RAM and GPU notes for sketch runs, the BURGER ffmpeg binary;
- `docs/sketch_planning.md`: the current defaults (Defaults, Chosen defaults) and the latest measurement section;
- `docs/sketch_targets.md`: image-file targets and target sets.

# Procedure

## 1. Source and licence

- Use only images whose licence allows the use (own work, public domain, CC0 or another stated licence). Unlicensed
  material never goes into the repository, `data/` or `runs/`.
- An image that exists only in the chat is not on disk. Find a lawful copy of the same work (e.g. Wikimedia Commons
  for public-domain paintings) or ask for the file.
- Put a downloaded file in its own directory `data/sketch_sources/<name>/` with `SOURCE.json`: title, author, date,
  source page, download URL, licence, SHA-256, retrieval date.

## 2. Target set

- Load with `ImageFileTarget.load(path, 512)` (centred square crop, Pillow luminance) and save a new set with
  `TargetSet(data/sketch_targets).save(<set>, targets)`; `save` refuses an existing name. Copy
  `runs/sketch/image_copy/make_targets.py` as the pattern for a new set script; it prints crop box, mean darkness and
  tone bands.
- Note the crop: portrait or landscape images lose their top/bottom or sides.

## 3. Replay before the arm

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/write_sketches.py --target-set <set> [--targets a,b] --replay-only \
    --obs-dir runs/sketch/<run>/replay
```

Check per target in `episodes.jsonl` and `png/*_replay.png`:
- strokes and spacing scale: scale 1.0 means the hatching reached the minimum gap; above 1 the stroke budget
  binds and the drawing is lighter. Raise `--max-strokes` when a darker copy is wanted;
- blurred MAE / correlation at 2 mm, drawn mean against the target mean;
- the replay image itself (look at it): contours present, hatch directions following the outlines, no mesh.

## 4. Arm run

- Check `nvidia-smi` and free RAM first. Never stop other users' processes. Arm runs hold roughly 0.4 GiB of RSS
  per 1,000 rows (see `PROJECT.md`); run the largest copies alone.
- Run:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=4 .venv/bin/python scripts/write_sketches.py --target-set <set> --targets <t> \
    --run <run> --name <name> --obs-dir runs/sketch/<run>/arm_<name>
```

- Check in `episodes.jsonl`: no IK non-convergence, contacts or limit violations (`metrics`), the arm − replay MAE
  gap (a few hundredths is expected; larger needs a look), tip error.
- Do not start `pkill -f` with a pattern that also matches the calling shell; stop runs by PID.

## 5. Video

```bash
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py data/generated/ur3/<run>/<name>.canonical.h5 ep_0 \
    "<title>" "<subtitle: method, strokes used, box size>" runs/sketch/<run>/video/<name>.mp4 --every <k> \
    [--original <image file of an image-file target>]
.venv/bin/python scripts/video_speed_badge.py runs/sketch/<run>/video/<name>.mp4 <deck media>/<name>.mp4 <speed>
```

- Choose `--every` so the video lasts about 30–50 s; the speed is every × 40 fps / 20 Hz (e.g. 20 → 40×). Put that
  speed on the badge.
- Required checks in the script's JSON line: `rebuilt_vs_stored_differing_px` 0 and `score_gap_to_stored` 0. Look at
  `<name>.last.png`.
- The subtitle states what the episode used (strokes used, not only the budget).

## 6. Records

- Measurements go to `docs/sketch_planning.md` (settings, commands, raw numbers, run directories); new data
  directories and their sizes to `PROJECT.md`; observed problems to `issues.md`.
- Commit in English, describing what and why; no agent attribution; do not push unless asked.

# Stop Conditions

- The image's licence is unknown or forbids use.
- GPU or RAM is not free enough for the run.
- The rebuilt video tone differs from the stored episode, or the arm reports IK failures, contacts or limit
  violations: report with the numbers instead of publishing the video.

# Completion

- Target set and source record on disk; replay and arm `episodes.jsonl`; video with badge; records committed.
- Report per target: strokes, rows, replay and arm MAE / r at 2 mm, drawn mean against target mean, video speed and
  where the files are.
