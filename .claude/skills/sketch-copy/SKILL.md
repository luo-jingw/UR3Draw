---
name: sketch-copy
description: Copy an image (photo, painting, rendered still life) as a pencil sketch of its subject with the simulated UR3 arm and make the video — 临摹素描、铅笔临摹任意图片、选主体、出临摹视频。Covers source licence, target set, subject masks (SAM 2 proposals + agent review), replay check, arm run, video, and records. Not for changing the sketch planner itself (use plan / work).
---

# Trigger

Use when asked to sketch-copy one or more images with the pencil, re-run a copy at other settings, select or redo a
target's subject, or make or refresh copy videos for a page or report.

Do not use for changes to the planner, the pencil model or the metrics: those are `plan` / `work` tasks. If a copy
shows a planner problem, record it in `issues.md` and report it.

# Inputs

Read first:
- `PROJECT.md`: licences, data directories, RAM and GPU notes for sketch runs, the `segment` dependency group;
- `docs/sketch_planning.md` → Loop planner (Flow, Defaults, Subject sketch: the current defaults and the latest
  measurements);
- `docs/sketch_targets.md` → Image files, Subjects.

# Procedure

## 1. Source and licence

- Use only images whose licence allows the use (own work, public domain, CC0 or another stated licence). Unlicensed
  material never goes into the repository, `data/` or `runs/`.
- An image that exists only in the chat is not on disk. Find a lawful copy of the same work (e.g. Wikimedia Commons
  for public-domain paintings) or ask for the file.
- Put a downloaded file in its own directory `data/sketch_sources/<name>/` with `SOURCE.json`: title, author, date,
  source page, download URL, licence, SHA-256, retrieval date.

## 2. Target set

- Load whole images with `ImageFileTarget.load(path, 512, FULL)` (aspect ratio kept, longer side 512 px, Pillow
  luminance) and save a new set with `TargetSet(data/sketch_targets).save(<set>, targets)`; `save` refuses an
  existing name. `runs/sketch/image_copy/make_targets_v2.py` is the pattern for a new set script.

## 3. Subject masks

The loop planner draws only a target's subject and refuses a target without one.

```bash
uv sync --extra segment                     # once: torch, torchvision, sam2 (GPU)
.venv/bin/python scripts/segment_subjects.py propose --target-set <set> [--targets a,b]
# review: writes data/sketch_targets/<set>/subject_review.json
.venv/bin/python scripts/segment_subjects.py apply --target-set <set>
```

- Review with an agent (a subagent given the overlays `data/sketch_targets/<set>/proposals/<target>.png`, the image
  sizes and the record format of `docs/sketch_targets.md` → Subjects). Rules to give it: the subject is the main
  motif with everything attached or held (clothing, hair, a camera with its tripod) and, for still lifes, the cast
  shadows on the table; sky, ground, walls, distant buildings and backdrops are background; a part no proposal
  covers gets a label-1 point prompt in image pixels on the part's middle, one per separate part; an unwanted region
  inside a selected proposal gets a label-0 point.
- Look at `proposals/subjects.png` after `apply`; redo the review for a target whose subject misses or adds a part.

## 4. Replay before the arm

```bash
OMP_NUM_THREADS=4 .venv/bin/python scripts/write_sketches.py --target-set <set> [--targets a,b] --replay-only \
    --obs-dir runs/sketch/<run>/replay
```

Check per target in `episodes.jsonl` and `png/*_replay.png`:
- strokes, `backdrop_strokes`, rows (an arm copy holds about 1.3 GiB plus 0.4 GiB of RSS per 1,000 rows);
- `layers`: the mean over the subject's darkest goal pixels should be about the planner's `dark_layers` (4);
- the replay image itself (look at it): subject drawn, background white with backdrop lines along the outline,
  contours present, no white rims beside shadows.
- The soft IoU and r in the summary compare with the whole target, background included: they do not measure a
  subject sketch.

## 5. Arm run

- Check `nvidia-smi` and free RAM first. Never stop other users' processes. Run one copy at a time.
- Run:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=4 .venv/bin/python scripts/write_sketches.py --target-set <set> --targets <t> \
    --run <run> --name <name> --obs-dir runs/sketch/<run>/arm_<name>
```

- Check in `episodes.jsonl`: no IK non-convergence, contacts or limit violations (`metrics`), tip error,
  `in_stroke_depth` (force changes along strokes; ISSUE-046), and arm against replay: blur both `png/*_replay.png`
  and `png/*_arm.png` by 2 mm (16 px) and compare (with the 4,000 N/m holder: r 0.995–0.997, the arm 0.006–0.016
  lighter in mean darkness, the larger values for the darker paintings and photos).
- Do not start `pkill -f` with a pattern that also matches the calling shell; stop runs by PID.

## 6. Video

```bash
MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py data/generated/ur3/<run>/<name>.canonical.h5 ep_0 \
    "<title>" "<subtitle: subject sketch, strokes used incl. backdrop, rows>" runs/sketch/<run>/video/<name>.mp4 \
    --every <k> --plain [--original <image file of an image-file target>]
```

- Choose `--every` so the video lasts about 30–80 s; the speed is every × 2 (20 Hz recorded, 40 fps), and the
  script writes it into the header. `scripts/video_speed_badge.py` adds a speed badge where a page needs one.
- Required checks in the script's JSON line: `rebuilt_vs_stored_differing_px` 0 and `score_gap_to_stored` 0. Look at
  `<name>.last.png`.

## 7. Records

- Measurements go to `docs/sketch_planning.md` → Loop planner (settings, commands, raw numbers, run directories); new
  data directories and their sizes to `PROJECT.md`; observed problems to `issues.md`; figures for the user into
  `runs/sketch/<run>/`, indexed in `runs/sketch/EXPERIMENTS.md`.
- Commit in English, describing what and why; no agent attribution; do not push unless asked.

# Stop Conditions

- The image's licence is unknown or forbids use.
- What the subject is cannot be decided from the image and the request (e.g. several equal motifs): ask.
- GPU or RAM is not free enough for the run.
- The rebuilt video tone differs from the stored episode, or the arm reports IK failures, contacts or limit
  violations: report with the numbers instead of publishing the video.

# Completion

- Target set, source record and subject masks with their review on disk; replay and arm `episodes.jsonl`; video;
  records committed.
- Report per target: strokes (backdrop), rows, darkest-area layers, arm time and peak RSS, arm against replay,
  in-stroke depth, video speed and where the files are.
