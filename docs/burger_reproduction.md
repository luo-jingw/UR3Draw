# BURGER Reproduction

## Environment

Measured on 2026-11-19 on the host described in `PROJECT.md` → Environment.

### Source

`third_party/BURGER` is a clean checkout of `dc9f782e432a4b3c2a3a319a4a57286fc8922225`
(`https://github.com/Qxjyqzw/BURGER.git`). `scripts/setup_burger.sh` clones it, checks that the checkout is clean at
that commit, runs BURGER's setup scripts, installs the project environment and runs BURGER's backend verification.
The upstream verification report at this commit (`third_party/BURGER/docs/VERIFICATION.md`, dated 2026-10-28) used
one NVIDIA L40S.

### Virtual environments

| Environment | Python | Created by | Main packages |
|---|---|---|---|
| `third_party/BURGER/.venv-cpu` | 3.10.22 | `setup_cpu.sh` | numpy 1.26.4, h5py 3.14.0, scipy 1.15.3, svgpathtools 1.7.1, opencv-python-headless 4.11.0.86 |
| `third_party/BURGER/.venv-lerobot-export` | 3.10.22 | `setup_export.sh` | lerobot 0.3.3, torch 2.7.1+cpu, datasets 3.6.0, av 17.1.0, numpy 1.26.4 |
| `third_party/BURGER/.venv-maniskill` | 3.10.22 | `setup_maniskill.sh`, then torch replaced | mani-skill 3.0.1, sapien 3.0.3, torch 2.7.0+cu128, numpy 1.26.4 |
| `third_party/BURGER/.venv-libero` | 3.10.22 | `setup_libero.sh` | mujoco 2.3.7, robosuite 1.4.1, LIBERO `8f1084e3`, numpy 1.26.4 |
| `.venv` | 3.12.16 | `uv sync` | mujoco 3.17.0, numpy 2.5.5, h5py 3.16.0, scipy 1.18.1, pyarrow 26.0.1, huggingface_hub 2.4.0, burger (editable) |

Complete package lists: `third_party/BURGER/.venv-*/installed-requirements.txt` (written by the setup scripts) and
`uv.lock`.

The project environment is installed in setuptools `compat` editable mode. Its `.pth` file puts the repository root
on `sys.path`, so `burger_repro`, `ur3_draw` and `draw_metrics` import without reinstalling once they exist.
`burger` imports from `third_party/BURGER/burger`.

### Torch in the ManiSkill environment

BURGER pins torch 2.6.0+cu124. On the RTX 5090 it fails:

| Torch | Compiled architectures | ManiSkill environment creation |
|---|---|---|
| 2.6.0+cu124 (BURGER pin) | sm_50 … sm_90 | `RuntimeError: CUDA error: no kernel image is available for execution on the device` at `torch.zeros(..., device="cuda")` in `mani_skill/envs/sapien_env.py:323` |
| 2.7.0+cu128 | sm_75 … sm_120, compute_120 | verification passes (table below) |

The RTX 5090 reports compute capability (12, 0). mani-skill 3.0.1 declares no torch requirement.
`scripts/setup_burger.sh` therefore installs torch 2.7.0 from the CUDA 12.8 index into `.venv-maniskill` after
BURGER's `setup_maniskill.sh` and rewrites that environment's `installed-requirements.txt`.

### Files written outside the repository

- SAPIEN downloads its PhysX GPU library (`105.1-physx-5.3.1.patch0`, 226 MB) to `~/.sapien/physx/` on the first
  GPU simulation.
- uv keeps downloaded wheels in its user cache.

### Backend verification

`verify_backend.sh <backend> runs/phase1/verify_<backend>`: the three SVGs of `third_party/BURGER/examples/svg`, two
workers, seed 7, 128 × 128 cameras, canonical and LeRobot output, then `burger check` with
`--expected_episodes 3` and LeRobot readback. Both backends pass: `validate_file(require_painter=True)` succeeds and
the readback reports "all numeric rows and each episode's start/middle/end video decoded".

| | ManiSkill | LIBERO |
|---|---|---|
| Robot | `panda_stick` | `panda_gripper_pen` |
| Native action | `maniskill_pd_ee_pose_abs`, 6-D | `libero_osc_pose_delta`, 7-D |
| Episode lengths | 33, 42, 96 (171 rows) | 32, 41, 95 (168 rows) |
| Upstream lengths (`VERIFICATION.md`) | 33, 42, 96 (171 rows) | 32, 41, 95 (168 rows) |
| Ink dots | 13, 22, 49 | 14, 23, 51 |
| Tip error, mean | 14.4, 14.9, 12.7 mm (after step) | 17.9, 26.0, 11.6 mm |
| Tip error, p95 | 30.3, 30.9, 14.2 mm (after step) | 80.5, 111.4, 83.9 mm |
| Tip error, max | not recorded | 94.5, 129.6, 132.2 mm |
| Tip error, pen-down mean | not recorded | 4.4, 9.0, 3.3 mm |
| Ink coverage | not recorded | 1.000, 0.952, 1.000 |
| `agentview_rgb` / `eye_in_hand_rgb` pixel mean | 158.0 / 224.1 (episode 0) | 152.3 / 200.7 (episode 0) |
| Backend wall time | 6.0 s (28.5 steps/s) | 5.4 s (30.9 steps/s) |
| Export wall time | 1.9 s | 1.9 s |

Tip errors are the episode attributes written by each backend. The ManiSkill run in a freshly created environment
took 18.7 s (9.2 steps/s); the table shows the second run.

GPU memory (`nvidia-smi`, 1 s samples, 18 MiB before the run): peak 958 MiB over the whole setup and both
verifications; peak 639 MiB in a run of the ManiSkill verification alone.

## Published data

Measured on 2026-11-19 with `scripts/download_burger_data.sh` and `scripts/profile_published.py`. Raw outputs:
`runs/phase2/download/` (per-file checks), `runs/phase2/profile_published.json`, `runs/phase2/profile_episodes.csv`
(one `EpisodeProfile` per sequence), `runs/phase2/maniskill_terminal.csv`.

### Download

Dataset `Zhaosying66/BURGER` at revision `98ca7f88225faa7048769664db160c7d8af672e6`, downloaded anonymously
(`token=False`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`) into `data/burger_hf/`, which is read-only after the checks.

| Selection | Files | Bytes | Hub tree check | Shipped checksums |
|---|---:|---:|---|---|
| `svg_samples/` | 135 | 2,088,829 | 135 git-blob SHA-1 | `SHA256SUMS`: 132 OK |
| `painter-real/real_10class_100/` without videos | 105 | 10,844,955 | 100 LFS SHA-256, 5 git-blob SHA-1 | none shipped |
| `painter-libero-single-v6/<10 categories>/` without videos | 1,160 | 114,670,191 | 1,110 LFS SHA-256, 50 git-blob SHA-1 | none shipped |
| `maniskill/single/shards/<10 categories>.tar` and `SHA256SUMS`, `archives.json`, `manifest.json` | 13 | 7,290,588,580 | 10 LFS SHA-256, 3 git-blob SHA-1 | `SHA256SUMS`: 10 OK |
| **Total** | 1,413 | 7,418,192,555 | 0 mismatches | |

Every downloaded file matches its size and hash in the Hub tree at the pinned revision. The 10 shards are extracted
next to their archives (`data/burger_hf/maniskill/single/<category>/`): 2,232 members, 7,288,094,700 bytes. Every
member matches the size and SHA-256 listed in its shard's `_archive_manifest.json`. No member is unlisted or missing.
`data/burger_hf/` holds 14.7 GB in total. Downloading took 85 s; verifying the downloaded files again takes 10 s.

### Categories

The 10 tasks of `real_10class_100/meta/tasks.jsonl` ("a backpack", …, "an elephant") name the categories. Each has
10 real episodes and is present in both simulated collections:

| Category | `painter-libero-single-v6` episodes | `maniskill/single` episodes |
|---|---:|---:|
| alarm_clock | 112 | 108 |
| backpack | 102 | 100 |
| bicycle | 112 | 112 |
| birthday_cake | 112 | 109 |
| butterfly | 112 | 112 |
| elephant | 112 | 112 |
| guitar | 112 | 102 |
| horse | 112 | 109 |
| police_car | 112 | 112 |
| train | 112 | 110 |

### Features

`meta/info.json` of every downloaded directory: LeRobot `v2.1`, 20 fps, `robot_type` `panda`. The feature set is
the same across the directories of each collection.

| Collection | Directories | Episodes | Frames | `observation.state` | `action` | Videos (240 × 320 × 3) |
|---|---:|---:|---:|---|---|---|
| `painter-libero-single-v6` | 10 | 1,110 | 1,685,385 | float32 (8) | float32 (8) | `observation.image`, `observation.wrist_image` |
| `maniskill/single` | 10 | 1,086 | 1,266,442 | float32 (8) | float32 (7) | `observation.image` |
| `painter-real/real_10class_100` | 1 | 100 | 140,091 | float32 (8) | float32 (7) | `observation.image` |

All directories also hold `timestamp` (float32) and `frame_index`, `episode_index`, `index`, `task_index` (int64).
`PublishedDatasetReader` reads the state and action columns as float64 and checks the row count against
`meta/episodes.jsonl`, contiguous `frame_index`, and a single `task_index` per episode.

### Action layouts

Over every downloaded episode, compared in float32:

| Collection | Episodes | Layout check | Result |
|---|---:|---|---|
| `painter-libero-single-v6` | 1,110 | dims 3–6 equal (π, 0, 0, 1) on every row; end flag (dim 7) 1 on exactly the last 5 rows | 1,110 |
| `maniskill/single` | 1,086 | end flag (dim 6) 1 on exactly the last 5 rows | 1,086 |
| | | rows T−5 … T−1 equal (0, 0, 0.35, π, 0, 0, 1) | 1,086 |
| | | row T−6: `action[:3] == state[:3]` exactly | 933 |
| `painter-real/real_10class_100` | 100 | dims 3–5 equal (π, 0, 0) on every row; end flag (dim 6) 1 on exactly the last 5 rows | 100 |

`TargetSequenceFactory.from_published` with `MANISKILL_HISTORICAL_7D` accepts 933 `maniskill/single` episodes and
rejects 153. In each of the 153, row T−6 differs from `state[:3]` by 0.83–1.19 µm (maximum over the three axes); the
five raise rows match. Rejections per category: alarm_clock 12, backpack 7, bicycle 16, birthday_cake 6,
butterfly 34, elephant 13, guitar 18, horse 20, police_car 24, train 3.

Hold row (row T−6) action z, m:

| Episodes | n | min | p5 | p50 | p95 | max | z < 0.035 |
|---|---:|---:|---:|---:|---:|---:|---:|
| accepted (exact hold row) | 933 | 0.0295 | 0.0362 | 0.0401 | 0.0571 | 0.0643 | 16 |
| rejected | 153 | 0.0195 | 0.0389 | 0.2269 | 0.4028 | 0.6377 | 3 |

The hold row's action x over all 1,086 episodes ranges from −1.053 m to 0.133 m (p50 −0.067 m), the world-frame TCP
position. Pen-down targets of the accepted episodes lie at x 0.239–0.781 m in the robot-base frame.

Offset between the next state's pen-tip xyz and the action target xyz (`state[t+1, :3] − action[t, :3]`, rows of the
target sequences), m:

| Collection | Rows | p50 (x, y, z) | p5 (x, y, z) | p95 (x, y, z) | xy residual after the p50 offset, p50 / p95 |
|---|---:|---|---|---|---|
| `painter-libero-single-v6` | 1,684,275 | (−0.6151, 0.0000, 0.0000) | (−0.6183, −0.0033, −0.0112) | (−0.6118, 0.0033, 0.0111) | 3.0 / 11.2 mm |
| `maniskill/single` (accepted, trimmed) | 1,096,504 | (−0.6150, 0.0000, 0.0001) | (−0.6185, −0.0034, 0.0000) | (−0.6117, 0.0034, 0.0018) | 3.2 / 8.3 mm |
| `painter-real/real_10class_100` | 139,991 | (−0.6138, −0.0005, 0.0249) | (−0.6305, −0.0112, −0.0752) | (−0.5987, 0.0102, 0.1240) | 10.2 / 28.5 mm |

In all three collections the state position is the action frame shifted by about −0.615 m in x, the ManiSkill world
frame of the painter export.

### Real actions

`painter-real/real_10class_100`, 100 episodes, 140,091 rows. Action layout `[x, y, z, π, 0, 0, end]`:

| Dim | min | p0.5 | p50 | p99.5 | max |
|---|---:|---:|---:|---:|---:|
| 0 (x) | 0.3323 | 0.3522 | 0.5428 | 0.7175 | 0.7347 |
| 1 (y) | −0.1825 | −0.1686 | −0.0037 | 0.1683 | 0.1929 |
| 2 (z) | −0.0400 | −0.0400 | 0.0046 | 0.2080 | 0.2500 |
| 3–5 | π, 0, 0 on every row | | | | |
| 6 (end) | 0 | 0 | 0 | 0 | 1 |

Rows whose target z is below 0.035 m: 121,412 of 139,991. On those rows the target z has p0.5 / p5 / p50 / p95 of
−0.040 / −0.040 / 0.0038 / 0.0105 m, and the next state's z has 0.0215 / 0.0234 / 0.0301 / 0.0890 m. Over all rows the
next state's z exceeds the target z by 0.025 m at p50. The state quaternion (dims 3–6) is near (±1, 0, 0, 0): dim 3
has p0.5 −0.99999 and p99.5 0.99999, and dims 4–6 have p50 within 0.011 of zero. All 100 episodes end at z = 0.25 m
with xy constant over the last 10 rows, without the ManiSkill hold row.

### Target sequence profiles

Published episodes are profiled through `TargetSequenceFactory.from_published` with
`PublishedActionLayout.for_collection`: `painter-libero-single-v6` whole, `maniskill/single` without its six terminal
rows (accepted episodes only). The SVG samples go through `from_svg` with BURGER generate defaults
(`max_draw_dist` 0.008, `end_lift_z` 0.085, rotation on, fixed scaling). Cells are p5 / p50 / p95 over the episodes
of a category; lengths in mm, positions in m.

`painter-libero-single-v6` (1,110 sequences):

| Category | n | Steps | Pen-down fraction | Step p50 | Step p95 | Step max | Pen-down x min | Pen-down x max | Pen-down y min | Pen-down y max |
|---|---:|---|---|---|---|---|---|---|---|---|
| alarm_clock | 112 | 1104 / 1383 / 2004 | 0.718 / 0.780 / 0.859 | 1.05 / 2.12 / 2.17 | 7.50 / 7.76 / 7.91 | 8 / 8 / 8 | 0.341 / 0.359 / 0.376 | 0.671 / 0.688 / 0.702 | −0.166 / −0.148 / −0.127 | 0.126 / 0.148 / 0.170 |
| backpack | 102 | 1366 / 2052 / 2390 | 0.800 / 0.854 / 0.891 | 1.06 / 1.08 / 2.21 | 7.50 / 7.50 / 7.71 | 8 / 8 / 8 | 0.309 / 0.323 / 0.344 | 0.639 / 0.653 / 0.675 | −0.165 / −0.144 / −0.123 | 0.123 / 0.144 / 0.169 |
| bicycle | 112 | 1190 / 1431 / 1702 | 0.759 / 0.808 / 0.851 | 1.05 / 2.05 / 2.11 | 7.50 / 7.50 / 7.73 | 8 / 8 / 8 | 0.348 / 0.398 / 0.416 | 0.590 / 0.599 / 0.635 | −0.187 / −0.166 / −0.160 | 0.146 / 0.165 / 0.170 |
| birthday_cake | 112 | 816 / 1418 / 1760 | 0.747 / 0.804 / 0.918 | 1.06 / 2.18 / 2.21 | 7.50 / 7.60 / 7.89 | 8 / 8 / 8 | 0.311 / 0.340 / 0.414 | 0.615 / 0.653 / 0.681 | −0.167 / −0.163 / −0.146 | 0.146 / 0.163 / 0.167 |
| butterfly | 112 | 931 / 1067 / 1243 | 0.715 / 0.759 / 0.801 | 2.11 / 2.13 / 2.19 | 7.50 / 7.50 / 7.79 | 8 / 8 / 8 | 0.383 / 0.406 / 0.427 | 0.617 / 0.634 / 0.657 | −0.170 / −0.166 / −0.157 | 0.162 / 0.166 / 0.172 |
| elephant | 112 | 1205 / 1528 / 1847 | 0.615 / 0.692 / 0.751 | 2.13 / 2.21 / 2.25 | 7.50 / 7.72 / 7.90 | 8 / 8 / 8 | 0.341 / 0.365 / 0.392 | 0.620 / 0.650 / 0.677 | −0.176 / −0.161 / −0.145 | 0.150 / 0.170 / 0.188 |
| guitar | 112 | 860 / 1178 / 1348 | 0.667 / 0.737 / 0.784 | 1.06 / 2.06 / 2.21 | 7.50 / 7.50 / 7.83 | 8 / 8 / 8 | 0.305 / 0.316 / 0.348 | 0.640 / 0.648 / 0.670 | −0.154 / −0.080 / −0.068 | 0.062 / 0.074 / 0.176 |
| horse | 112 | 1352 / 1691 / 1974 | 0.597 / 0.659 / 0.725 | 2.19 / 2.22 / 2.30 | 7.50 / 7.64 / 7.84 | 8 / 8 / 8 | 0.320 / 0.334 / 0.363 | 0.641 / 0.658 / 0.686 | −0.159 / −0.142 / −0.071 | 0.071 / 0.174 / 0.189 |
| police_car | 112 | 1372 / 1586 / 1981 | 0.660 / 0.723 / 0.772 | 2.15 / 2.22 / 2.24 | 7.59 / 7.82 / 7.93 | 8 / 8 / 8 | 0.357 / 0.384 / 0.410 | 0.606 / 0.628 / 0.646 | −0.175 / −0.166 / −0.161 | 0.156 / 0.164 / 0.170 |
| train | 112 | 1502 / 1958 / 2441 | 0.700 / 0.774 / 0.852 | 1.07 / 2.10 / 2.22 | 7.50 / 7.73 / 7.87 | 8 / 8 / 8 | 0.334 / 0.353 / 0.387 | 0.621 / 0.672 / 0.691 | −0.174 / −0.143 / −0.118 | 0.118 / 0.143 / 0.182 |

Every LIBERO sequence starts at z = 0.11 m and ends at z = 0.25 m. Its five most frequent z levels are 0.02, 0.0275,
0.035, 0.0425 and 0.11 m in all 1,110 episodes except `birthday_cake` episode 57, whose fifth level is 0.05 m. The last 20 rows of every
guitar episode rise vertically from 0.11 m to 0.25 m in 7 mm steps at the last xy.

`maniskill/single`, trimmed (933 sequences):

| Category | n | Steps | Pen-down fraction | Step p50 | Step p95 | Step max | Pen-down x min | Pen-down x max | Pen-down y min | Pen-down y max |
|---|---:|---|---|---|---|---|---|---|---|---|
| alarm_clock | 96 | 871 / 1044 / 1524 | 0.972 / 0.979 / 0.989 | 1.05 / 2.10 / 2.11 | 2.23 / 2.27 / 2.45 | 90 / 93 / 100 | 0.289 / 0.363 / 0.437 | 0.620 / 0.690 / 0.764 | −0.225 / −0.151 / −0.088 | 0.077 / 0.154 / 0.223 |
| backpack | 93 | 1098 / 1785 / 2043 | 0.983 / 0.988 / 0.992 | 1.06 / 1.07 / 2.17 | 2.21 / 2.25 / 2.30 | 90 / 93 / 99 | 0.258 / 0.330 / 0.394 | 0.590 / 0.662 / 0.726 | −0.222 / −0.154 / −0.066 | 0.069 / 0.131 / 0.222 |
| bicycle | 96 | 942 / 1136 / 1383 | 0.977 / 0.983 / 0.988 | 1.05 / 1.05 / 2.08 | 2.24 / 2.27 / 2.39 | 90 / 90 / 98 | 0.311 / 0.386 / 0.470 | 0.533 / 0.591 / 0.684 | −0.238 / −0.181 / −0.095 | 0.094 / 0.150 / 0.233 |
| birthday_cake | 103 | 644 / 1150 / 1484 | 0.977 / 0.984 / 0.995 | 1.06 / 2.10 / 2.16 | 2.21 / 2.24 / 2.36 | 90 / 92 / 99 | 0.271 / 0.338 / 0.444 | 0.579 / 0.657 / 0.732 | −0.229 / −0.166 / −0.096 | 0.090 / 0.158 / 0.224 |
| butterfly | 78 | 717 / 807 / 925 | 0.972 / 0.977 / 0.983 | 2.09 / 2.11 / 2.12 | 2.23 / 2.27 / 2.43 | 90 / 90 / 99 | 0.331 / 0.403 / 0.466 | 0.557 / 0.628 / 0.703 | −0.231 / −0.171 / −0.092 | 0.101 / 0.160 / 0.241 |
| elephant | 99 | 883 / 1079 / 1214 | 0.956 / 0.969 / 0.977 | 2.09 / 2.10 / 2.12 | 2.28 / 2.80 / 63.79 | 90 / 94 / 99 | 0.296 / 0.370 / 0.450 | 0.577 / 0.651 / 0.727 | −0.236 / −0.169 / −0.089 | 0.093 / 0.161 / 0.240 |
| guitar | 84 | 618 / 884 / 994 | 0.962 / 0.974 / 0.981 | 1.05 / 1.05 / 2.10 | 2.31 / 2.79 / 13.52 | 90 / 90 / 99 | 0.265 / 0.323 / 0.401 | 0.599 / 0.652 / 0.726 | −0.179 / −0.090 / −0.008 | 0.004 / 0.081 / 0.165 |
| horse | 89 | 845 / 1120 / 1242 | 0.950 / 0.962 / 0.973 | 2.10 / 2.11 / 2.14 | 2.46 / 24.30 / 76.64 | 90 / 93 / 99 | 0.263 / 0.354 / 0.420 | 0.584 / 0.676 / 0.744 | −0.215 / −0.125 / −0.018 | 0.073 / 0.163 / 0.251 |
| police_car | 88 | 992 / 1140 / 1566 | 0.963 / 0.973 / 0.979 | 1.08 / 2.21 / 2.21 | 2.28 / 2.42 / 13.67 | 90 / 94 / 99 | 0.313 / 0.401 / 0.449 | 0.569 / 0.641 / 0.701 | −0.238 / −0.161 / −0.091 | 0.093 / 0.169 / 0.237 |
| train | 107 | 1147 / 1558 / 1938 | 0.968 / 0.979 / 0.987 | 1.06 / 1.09 / 2.21 | 2.23 / 2.29 / 2.70 | 90 / 94 / 100 | 0.288 / 0.362 / 0.439 | 0.605 / 0.674 / 0.747 | −0.227 / −0.152 / −0.067 | 0.063 / 0.136 / 0.229 |

Every trimmed ManiSkill sequence starts and ends at z = 0.11 m and has exactly two z levels, 0.02 and 0.11 m: lifts
are single steps, not densified, so the step maximum is 90–100 mm and the pen-down fraction is above 0.95. Pen-down
extents are wider than in the LIBERO collection.

`svg_samples` (132 sequences, one per category):

| Field | min | p5 | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|
| Steps | 426 | 590 | 1132 | 1904 | 2531 |
| Pen-down fraction | | 0.682 | 0.834 | 0.924 | |

Every SVG sequence has the z levels 0.02, 0.0275, 0.035 and 0.0425 m (lifts densified at 7.5 mm). 130 sequences end
at z = 0.11 m and 2 continuous single-path drawings end at `end_lift_z` + 0.01 = 0.095 m. The step maximum is at
most 7.999 mm.

### SVG samples against the published episodes

| Category | SVG steps | LIBERO steps p5 / p50 / p95 | ManiSkill trimmed steps p5 / p50 / p95 | LIBERO episodes whose first rows equal the SVG targets |
|---|---:|---|---|---|
| alarm_clock | 1080 | 1103 / 1383 / 2004 | 871 / 1044 / 1524 | episode 0, +20 rows |
| backpack | 2332 | 1366 / 2052 / 2389 | 1098 / 1785 / 2043 | episode 0, +20 rows |
| bicycle | 1483 | 1189 / 1431 / 1701 | 942 / 1136 / 1383 | episode 0, +20 rows |
| birthday_cake | 1380 | 815 / 1417 / 1760 | 644 / 1150 / 1484 | episode 0, +20 rows |
| butterfly | 1196 | 930 / 1067 / 1242 | 717 / 807 / 924 | episode 0, +20 rows |
| elephant | 1547 | 1205 / 1528 / 1846 | 883 / 1079 / 1214 | episode 0, +20 rows |
| guitar | 1159 | 860 / 1178 / 1347 | 618 / 883 / 994 | episode 0, +20 rows |
| horse | 1274 | 1352 / 1691 / 1973 | 844 / 1120 / 1241 | episode 0, +20 rows |
| police_car | 1654 | 1371 / 1586 / 1980 | 991 / 1140 / 1566 | episode 0, +20 rows |
| train | 1599 | 1502 / 1958 / 2441 | 1147 / 1558 / 1937 | episode 0, +20 rows |

In all 10 categories, the `from_svg` targets of `<category>_001.svg` equal the first rows of LIBERO episode 0 after
float32 conversion; the episode then has the 20-row lift ramp. No other LIBERO episode and no ManiSkill episode of
these categories starts with these targets. The ManiSkill z levels show that its historical collector did not
densify lifts, so a ManiSkill episode of the same drawing would have fewer rows.

For all 132 categories, the SVG step count divided by the `maniskill/single` per-category mean trimmed length
(`manifest.json` frames / episodes − 6) has min / p5 / p50 / p95 / max of 0.698 / 0.887 / 1.218 / 1.523 / 1.675.

### Drawing region

`configs/burger_region.json`: per source, the p0.5 and p99.5 of the pen-down target xy (z < 0.035 m), pooled over
all targets of the source; the region takes the minimum of the p0.5 and the maximum of the p99.5. BURGER painter
frame, m.

| Source | Sequences | Pen-down targets | p0.5 (x, y) | p99.5 (x, y) | min (x, y) | max (x, y) |
|---|---:|---:|---|---|---|---|
| `svg_samples` | 132 | 122,639 | (0.3405, −0.1669) | (0.6927, 0.1676) | (0.3050, −0.2116) | (0.7328, 0.1853) |
| `painter-libero-single-v6` | 1,110 | 1,280,359 | (0.3291, −0.1654) | (0.6822, 0.1668) | (0.2973, −0.1902) | (0.7107, 0.1979) |
| **Region** | 1,242 | | xy_min (0.3291, −0.1669) | xy_max (0.6927, 0.1676) | | |

The region spans 0.364 m in x and 0.334 m in y, centred at (0.511, 0.000). For reference, the accepted, trimmed
`maniskill/single` sequences (933, not a region source) have p0.5 (0.2906, −0.2205) and p99.5 (0.7302, 0.2213).
