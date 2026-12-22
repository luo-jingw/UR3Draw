# PROJECT.md

Project-specific context that supplements `AGENTS.md`.

`AGENTS.md` is fixed across projects.
`PROJECT.md` accumulates what is specific to this one.

Update this file when a new project-specific constraint, environment
detail, or convention is discovered during work.

Do not duplicate:
- verified architecture → `docs/`;
- current work → `plan.md`;
- unresolved problems → `issues.md`.

## Template

- Initialized from (source, version, or commit): explicit-agent 0.1.0 (964b9d9c376f)
- Last synced to (source, version, or commit): explicit-agent 0.1.0 (964b9d9c376f)
- Last applied migration id (see the template's `migrations.json`): 0

## Purpose

Simulation of robot drawing and writing as a testbed for learned controllers (VLA, world action models, LLM / VLM
agents), independent of any particular model. The first stage reproduces the released BURGER data-generation pipeline
and adds a drawing scene built from the dual-UR3 workcell assets of `~/workspace/ur3_cloth_sim`, whose
layout matches the real rig. The literature context is the `vla-drawing-writing` topic of
`~/workspace/Research` (`topics/vla-drawing-writing/`).

## Environment

- Platform / hardware: a Linux workstation (host name in `PROJECT.local.md`), 32 CPU threads, 60 GB RAM, one RTX
  5090 (32.6 GB), 812 GB free on `/` (2026-11-18). NVIDIA Vulkan ICD at `/usr/share/vulkan/icd.d/nvidia_icd.json`;
  headless MuJoCo rendering uses `MUJOCO_GL=egl`; OSMesa is not installed, so there is no CPU rendering
  fallback (2026-11-23). uv 0.13.6.
- Shared with (other users or projects on the same account or machine): five other Linux users (`PROJECT.local.md`);
  the same account also runs `~/workspace/ur3_cloth_sim`.
- Remote GPU host: a second RTX 5090 on the host of the real UR3 (its 30 Hz arm control runs there), reached by SSH
  (connection, directories and usage in `PROJECT.local.md`). It runs JAX jobs only (training, solving, policy
  serving); simulation loops run on this workstation. Nothing that drives a robot is started there, the GPU is used
  only when idle, own jobs stop at once when the real arm is to be run, and processes of other users are never
  touched.
- Constraints imposed by the environment:
  - GPU budget: this project's GPU jobs have no fixed memory cap (from 2026-11-20). `nvidia-smi` is checked before a
    GPU job starts, processes are attributed with `ps -o user= -p <pid>`, and processes of other users are never
    stopped. `ur3_cloth_sim` training of this account (openpi, `scripts/train_drift_net.py`, about 15 GB at 94–97 %
    GPU load) may share the GPU; sharing the GPU with that training slows ManiSkill generation by more than 10×.
  - BURGER runs in its own virtualenvs (`third_party/BURGER/.venv-cpu`, `.venv-maniskill`, `.venv-libero`,
    `.venv-lerobot-export`, Python 3.10, created by BURGER's setup scripts through `scripts/setup_burger.sh`). The
    project's own code runs in `.venv` (Python 3.12, MuJoCo 3.17.0, the MuJoCo version of `ur3_cloth_sim`'s `.venv`).
  - The RTX 5090 has compute capability 12.0 (sm_120). CUDA builds of torch need CUDA 12.8 or later (torch 2.7 or
    later); `.venv-maniskill` uses torch 2.7.0+cu128 instead of BURGER's 2.6.0+cu124 (`docs/burger_reproduction.md`).
  - `.venv` core dependencies carry no torch. The optional group `segment` (`uv sync --extra segment`: torch 2.15.0
    +cu132, torchvision 0.29.2, sam2 1.1.0) is needed for subject masks of sketch targets and for the brush
    stroke policy (`scripts/brush_learning_*.py`, `docs/brush_learning.md`, torch only); the SAM 2.1
    hiera-large checkpoint (857 MB) is downloaded from the public Hugging Face repository
    `facebook/sam2.1-hiera-large` without a token into `~/.cache/huggingface/hub/`.
  - SAPIEN stores its PhysX GPU library in `~/.sapien/physx/`, shared by every SAPIEN environment of this account.
  - Engine environments for the comparison in `docs/engine_comparison.md` are created by
    `scripts/setup_engine_envs.sh` under `third_party/engines/` (33 GB in total, of which `isaacsim` 24 GB):
    - `genesis`: Python 3.12, genesis-world 1.4.7, torch 2.9.1+cu128 (Genesis warns that torch below 2.8 is
      unsupported), and mujoco 4.0.1 as Genesis's MJCF parser;
    - `pybullet`: Python 3.11, because PyPI has no cp312 wheel; pybullet 3.2.7;
    - `newton`: Python 3.12, newton[sim] 1.8.0, warp-lang 1.19.0, mujoco-warp 3.17.0, trimesh 5.2.1 (needed by
      `add_mjcf` to load meshes) and pillow 13.0.0; 0.74 GB. Its Warp kernel cache (60 MB) is
      `third_party/engines/newton/warp_cache`.
    - `isaacsim`: Python 3.12, `isaacsim[all,extscache]` 6.2.0.0 (Kit 110.4.0, omni.physx 110.4.4, torch 2.11.0,
      mujoco 3.12.0, mujoco-usd-converter 0.6.1), 23.8 GB; uv needs `--index-strategy unsafe-best-match`. Every run
      needs `OMNI_KIT_ACCEPT_EULA=YES` (NVIDIA Omniverse licence agreement, accepted for this project). Kit reports
      start-up complete after 3.4–4.1 s headless, and a whole throughput process takes 6.5–8.9 s on the GPU; Kit
      holds 2,784 MiB of GPU memory before physics is built and a bench process about 7.5 GB RSS.
      Kit writes its cache and logs inside the venv (`isaacsim/kit/`).
  - Isaac Sim render server of the brush pipeline (`docs/isaac_rendering.md`): `--renderer isaac` in
    `scripts/brush_sheet_student.py` and `scripts/brush_camera_calibration.py` makes the pipeline start
    `third_party/engines/isaacsim/.venv/bin/python -m ur3_draw.isaac_render.render_server --socket PATH --steps 2
    --config configs/isaac_render.json` itself (PYTHONPATH = repository root, `OMNI_KIT_ACCEPT_EULA=YES`, cwd the
    repository root), talks to it over a Unix socket in a private temporary directory, and stops it at the end. The
    server's log is the run's `isaac_server.log`; it holds 3.6–3.8 GB of GPU memory and its socket appears about 5 s
    after start. The dome light's environment map is `photo_studio_01_4k.hdr` from the extscache of the Isaac Sim
    venv (`configs/isaac_render.json` → `environment.map_glob`); the server writes its procedural textures next to
    the socket.
  - Engine quirks met in `experiments/engine_compare/`:
    - Isaac Sim's MJCF converter resolves the meshes of `<attach>`ed models from the top-level file's directory, so the
      UR3 + AG-105 MJCF is first rewritten by MuJoCo with absolute mesh paths; the converted USD needs its "Physics"
      variant set to "physx". PhysX FEM needs the stage in millimetres (it skips tetrahedra with 6·volume ≤ 1e-9
      stage units³). On the GPU pipeline, kinematic targets of rigid-body views and vertex attachments to kinematic
      bodies do not follow the body; nodal kinematic targets do. PhysX articulations allow at most 64 links.
    - Newton's `add_mjcf` silently drops `<attach>`ed models and imports no MJCF cameras; the MuJoCo-flattened MJCF
      plus a mesh resolver loads the full arm and gripper. `SensorCamera` renders headless; `Model.shape_color` changes
      are visible at run time, textures change only through a private path. `SolverVBD` has no joint armature;
      `SolverXPBD` rejects rod joints and applies particle–particle contact whenever `particle_max_radius > 0`.
  - GPU memory of the alternatives:
    - Genesis held 2,668 MiB for one environment even with `QD_DEVICE_MEMORY_GB=0.25`;
    - MuJoCo Warp used 682–1,034 MiB for 1–256 worlds of the bristle tuft;
    - Newton native tufts 600–640 MiB at 1 world and 864–962 MiB at 256 worlds;
    - Isaac Sim 2,892–4,342 MiB per tuft process, of which Kit holds 2,784 MiB before physics;
    - Isaac Sim 6.x requires a GPU with at least 16 GB and 32 GB of RAM.
  - Another Linux user runs GPU jobs of about 2.3–4.8 GB on this machine.
  - Several processes of this project (e.g. parallel phase worktrees) serialise their arm and rendering runs through one
    lock file, `runs/gpu.lock`: `flock runs/gpu.lock bash -c 'until [ "$(nvidia-smi
    --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge <MIN_FREE_MIB + the run's MiB + 100> ]; do
    sleep 20; done; <run>'`, so two runs never pass their free-memory checks at the same moment.
  - `runs/` (gitignored) is grouped by topic: `burger/`, `engines/`, `brush/`, `sketch/`, `realism/` (index
    `runs/README.md`); raw intermediate arrays there were removed on 2026-11-24 except those a doc names, so
    `scripts/check_scene.py` needs `scripts/reference_render_ur3_cloth.py` run again for its reference array.
  - A run queued behind that lock imports the code only when it starts; editing the worktree meanwhile changes what
    it runs. Queued runs take a frozen copy of the code (`runs/realism/round2/brush/scripts/snapshot.sh`).
  - `refine_glyphs.py --ink arm` takes about 7 s per round of six characters on the arm and 1.6 GB RSS; the wrist
    camera of episodes recorded one after another on one rig can differ in a single pixel value.

## Credentials

Services that require a scoped identity in this project (git remotes,
package registries, model hubs, cloud APIs).

| Service | Scope | Source | Notes |
|---|---|---|---|
| Git identity | repository-local | set by the repository owner | no global identity exists on this account; the address appears in the public commit metadata |
| Git remote `origin` | https://github.com/luo-jingw/UR3Draw.git, public | — | data/, runs/ and third_party/ are ignored; machine-specific notes stay in the ignored `PROJECT.local.md` |
| GitHub push (`luo-jingw/UR3Draw`) | this repository's `origin` | token file outside the repository (path in `PROJECT.local.md`), read once per push through `-c credential.helper` | the token is not written to `.git/config` or the remote URL |
| SSH to the remote GPU host | the owner's account on that host | `~/.ssh/config` alias with key login (`PROJECT.local.md`) | → Environment → Remote GPU host; JAX jobs only |
| GitHub (BURGER clone) | public, anonymous | — | `https://github.com/Qxjyqzw/BURGER.git` |
| Hugging Face Hub (BURGER dataset) | public, anonymous | — | `Zhaosying66/BURGER` is not gated; downloads run with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and `token=False` (`huggingface_hub`); unauthenticated requests only raise a rate-limit warning |

Do not assume a global or default identity applies.
See `AGENTS.md` → Credentials and Environment Isolation.

Do not record token values or other secrets here.

The Hugging Face token and deploy credentials of `ur3_cloth_sim` are scoped to that project and are not used here.

## Project-Specific Constraints

Rules that apply only to this project, in addition to `AGENTS.md`.

- Upstream sources are read-only: `third_party/BURGER/` is a clean checkout of the pinned commit. BURGER is used as a
  library (`burger.pipeline.svg_trajectory`, `burger.data.canonical`) and through its CLI (`burger generate`,
  `burger export`).
- Downloaded data under `data/burger_hf/` is read-only after its checksums are verified. Generated data is written
  under `data/generated/`.
  - `scripts/download_burger_data.sh` pins dataset revision `98ca7f88225faa7048769664db160c7d8af672e6` and mirrors the
    repository paths under `data/burger_hf/`; `maniskill/single` shards are extracted to
    `maniskill/single/<category>/` next to `shards/`. The selection takes 14.7 GB on disk (7.42 GB downloaded,
    7.29 GB extracted).
  - The directory is made read-only with `chmod -R a-w`; a re-run of the download script needs
    `chmod -R u+w data/burger_hf` first.
  - BURGER runs on the SVG samples (`scripts/regenerate_svg_samples.sh`) write to
    `data/generated/burger/{maniskill,libero}/svg_samples/<backend>/` (6.8 GB) through 132 links in
    `data/generated/burger/svg_samples_flat/`. They need `--backend_option max_dots` of at least 2,532 (BURGER's
    default 1,500 overflows), and ManiSkill runs with one GPU environment (ISSUE-005).
  - UR3 generation (`scripts/generate_ur3.py`) writes to `data/generated/ur3/<run>/`. Each worker holds 426 MiB of
    GPU memory (two EGL renderers) and up to 1.9 GB of RAM, so the 4 GB budget allows 9 workers. The script stops a
    run when free device memory drops below 12,288 MiB or the run exceeds 4,096 MiB. Canonical files take about
    40.9 KB per row (lzf-compressed images); LeRobot exports about 3.5 KB per row.
  - The UR3 dataset of the 10 `real_10class_100` categories × 100 `painter-libero-single-v6` episodes is
    `data/generated/ur3/libero_real10/` (68.2 GB): `<category>.canonical.h5` and `lerobot/<category>/`, written by
    `scripts/generate_ur3_batch.sh run` in about 92 min.
- Removed on 2026-11-25 to free disk space (the docs' measurements stay; their files are regenerated by the commands
  the docs give): `data/burger_hf/` (re-download with `scripts/download_burger_data.sh`), `third_party/engines/`
  (re-install with `scripts/setup_engine_envs.sh`), and every run under `data/generated/ur3/` except `libero_real10/`
  and `phase5_glyph_cache/` (re-run the generating script named in the doc that cites the run); in
  `runs/brush_learning/` the cloning data, superseded evaluations, code snapshots other than `policy/code_snapshot_p3`
  and the weights of discarded runs (their logs stay).
- Assets copied from `ur3_cloth_sim` are read-only copies. `assets/PROVENANCE.md` records the source path and SHA-256
  of every copied file; `ur3_cloth_sim` is not under version control, so these hashes are the only record of the
  copied version. The copy (2026-11-19) holds only the files the MJCFs reference, 53.5 MB in git, of which the D435i
  meshes are 46 MB.
- `scripts/reference_render_ur3_cloth.py` runs with `~/workspace/ur3_cloth_sim/.venv/bin/python -B` from
  this repository's root, so nothing is written inside `ur3_cloth_sim`.
- Licences:
  - BURGER code: MIT. The BURGER dataset, its SVG samples and data derived from them: CC BY-NC 4.0 (non-commercial).
    Some BURGER robot meshes: CC BY-NC (BURGER `THIRD_PARTY_NOTICES.md`).
  - UR3 MJCF and meshes: BSD-3-Clause (`assets/ur3/LICENSE`, UR ROS2 description). RealSense D435i model: Apache 2.0
    (MuJoCo Menagerie).
  - DH AG-105-145 meshes: no licence stated by the manufacturer download or by the converting package.
  - Sketch image files (`data/sketch_targets/image_copy_v1` centred squares, `runs/sketch/image_copy/make_targets.py`;
    `data/sketch_targets/image_copy_v2` whole images, `make_targets_v2.py`): Vermeer's
    Girl with a Pearl Earring, 1280 × 1516 px from Wikimedia Commons, public domain, kept in
    `data/sketch_sources/vermeer/` with its download URL and SHA-256 in `SOURCE.json`; the scikit-image 0.26.0 sample
    photographs are read where the package installs them: chelsea, coffee and camera CC0, astronaut and rocket public
    domain.
  - Sketch launch photograph (`data/sketch_targets/launch_v1`, `runs/sketch/image_copy/make_targets_launch.py`): NASA,
    Apollo 11 Launch (GPN-2000-000628), 1280 × 1600 px from Wikimedia Commons, public domain, kept in
    `data/sketch_sources/apollo_11_launch/` with its download URL and SHA-256 in `SOURCE.json`.
  - Sketch museum photographs (`data/sketch_targets/museum_v1`, `runs/sketch/image_copy/make_targets_museum.py`): a
    babirusa skull replica and an Apollo command module, 1707 × 1280 px, supplied by the project owner for this
    project, no public licence; kept in `data/sketch_sources/museum/` with `SOURCE.json`.

## Onboarding

What a new contributor must read or know before making the first change.

- `plan.md` holds the current plan; measured results go to `docs/`.
- Real writing (`docs/real_writing.md`): `scripts/real_brush_plan.py` writes a glyph's brush-tip path for the real left
  UR3 as JSON; the robot side is `real_arm/` (`scripts/follow_tool_path.py`; it runs inside the lab's left-arm robot
  stack, `real_arm/README.md`).
- Project skills (`.claude/skills/`): `sketch-copy` (image → pencil copy on the arm → video) and `brush-write`
  (characters or a text → brush writing on the arm → video). `scripts/video_speed_badge.py` burns the playback speed
  into the top-right corner of a video; every published video carries it.
- The project `.venv` is an editable install of the main checkout. Code run from a git worktree needs
  `PYTHONPATH=<worktree root>` to import the worktree's packages. `.venv` has no matplotlib; figures are drawn with
  Pillow.
- Canvas geometry: the paper top is at world z 0.7505 m, i.e. painter z −0.0305 m, with the painter origin at the
  right-arm base (−0.3, −0.36, 0.781). `configs/canvas.json` is written by `scripts/scan_reachability.py`, which takes
  about 2.5 min with 12 processes.
- The BURGER release covers data generation only (SVG → waypoints → simulator replay → canonical HDF5 → LeRobot v2.1).
  Prompt-to-image generation, the paper's data splits, policy training and evaluation, the DINOv3 metric and the
  real-robot code are not released.
- Brush tool (`docs/ur3_brush.md`):
  - `scripts/generate_ur3.py --tool brush` uses `configs/brush.json`.
  - Brush ink appears only where targets lie below the paper top, so it needs planned press depths. Pen-tip
    sequences, whose targets lie on the paper top, leave no brush ink.
  - `CameraRenderer` owns explicit GL contexts, `MjrContext`s and scenes, one per camera, because `mujoco.Renderer`
    keeps its context private. `mjr_uploadTexture` needs that context to be current.
  - Run-time textures use power-of-two sides: a 1188 × 840 texture shifted the minified `cam_high` image by about
    0.5–0.7 px.
- `Workcell(root, brush)` and `DrawingRig` are in `ur3_draw/runtime/drawing_rig.py`. A rig is built with
  `DrawingRig.build(cell, capacity, backend, tool)`.
- Brush writing (`docs/ur3_brush.md` → Brush planning):
  - `scripts/write_glyphs.py` writes one character per episode to `data/generated/ur3/<run>/`.
    - `--technique {none,ends}` is required; it takes `--cache-dir` and writes a per-stroke `ends.npz` beside the
      observation files.
    - 10 arm processes at once take about 1 min each for 20 characters at 6 cm. 15 replay-only processes of 198
      episodes at 15 cm take about 64 s.
    - The `motion` attribute also holds `technique`, `technique_settings` and `end_settings`.
      `scripts/report_planning.py ends` reads them, rebuilds plans with the recorded technique, reports the ORIGINAL
      and EXTENDED end points per end class and refuses a non-default `end_settings`; 0.40–0.44 s per episode with
      16–20 workers.
    - 34 processes at once: an arm process of 60 GB2312 characters takes 291–397 s, a replay process of 300
      characters 68–146 s.
    - Run `data/generated/ur3/technique_phase2/` is 4.3 GB (`none` and default `ends` arm files, 20 characters × 4
      sources at 6 cm). Run `technique_phase5/` holds only the video episodes (158 MB: 永, 心, 我 in LXGW WenKai at
      15 cm, both techniques). Character sets: `runs/brush/technique_eval/phase5/chars300_seed0.txt` (= `phase5_batch`)
      and `chars60_arm.txt`.
    - Episode groups in canonical files are named `ep_<k>`.
  - `scripts/brush_episode_video.py` renders cam_high | wrist | top-down ink rebuilt from `obs/pen_tip_world` (about
    14 s per 600 rows). There is no system ffmpeg and `.venv` has no cv2 or PyAV; it uses the imageio-ffmpeg binary
    under `third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/binaries/`.
  - Every file has the language "write the character with a brush". The character and font are the `char` and
    `font` episode attributes.
  - Each row takes about 43 KB, so a character takes 17 MB at a 6 cm box and 27 MB at 15 cm, images included.
  - Each process holds 432 MiB of GPU memory.
- Footprint models (`docs/ur3_brush.md` → Footprint model):
  - The brush JSON takes an optional `dragged` object; `ur3_draw/brush/footprint_factory.py`
    (`build_footprint_model`) is the only selector. `configs/brush.json` is kinematic, `configs/brush_dragged.json`
    the dragged-contact model, `configs/brush_dragged_lean.json` the dragged-contact model with the leaned footprint.
    The dragged model depends on `substep_dt`, 1/160 s in `BrushInk` (20 Hz, 8 sub-steps).
  - `scripts/probe_footprint.py` runs the canonical motions on the CPU: about 7 s per configuration (16 s wall for
    two), about 8 s more for `--sweep`; `--lean` runs the lean families instead, about 3 s per configuration.
  - The `dragged` object has 8 required and 6 optional keys (`tip_growth`, `tip_compression`, `k_release`,
    `swing_growth`, `twist_gain`, and the nested object `lean_footprint`); records without the optional keys load with
    the behaviour of the model before they existed, so episodes written up to `cbde9db` replay bit for bit. Records
    carry `lean_footprint` only when it is set (`BrushConfig.record`). The Phase 4 dragged parameters are
    `git show cbde9db:configs/brush_dragged.json`.
  - Handle twist: `BrushPlan.yaw` (rad offset from `pen_yaw`, zeros from every current planner),
    `EpisodeRunner.run(sequence, index, yaw_offset, lean=None, lean_azimuth=None)` and
    `InkModel.update(tip_world, tip_yaw, tip_lean=0.0, tip_lean_azimuth=0.0)` are the current signatures; `BrushInk`
    calls `FootprintModel.set_yaw` with the executed tool yaw and `FootprintModel.set_lean` before every sub-step.
  - Handle lean (`docs/ur3_brush.md` → Brush in the scene → Lean): the per-row lean β and azimuth φ (rad; the
    direction in painter xy towards which the handle's top leans, from +x towards +y; β = 0 vertical) are
    `ToolOrientation` (`ur3_draw/kinematics/tool_orientation.py`). Only an episode with a non-zero commanded lean
    gives the ink the simulated lean and records lean arrays, so episodes without one are bitwise those of `49a23c2`.
    `write_glyphs.py --lean-deg B --lean-azimuth-deg A` leans a whole arm run; stroke programs lean per row
    (`program_glyphs.py`, whose replay passes the leans to the ink, `PlanInkReplay.replay(plan, ink, lean,
    lean_azimuth)`); `write_glyphs.py`'s ideal-tracking replay passes no lean. Scratch tools of the lean measurements: `runs/brush/tilt/scripts/` (arm
    scripts take the GPU lock); `scripts/scan_lean_reachability.py` takes about 10 s for 49 orientations × 609
    points with 14 processes (CPU only). Brush
    episodes from `c0df3f7` on carry `arrays/yaw` (executed), glyph episodes `arrays/yaw_planned`, `rows.npz` both
    columns; older files are read with `pen_yaw` on every row.
  - A yaw offset turns only wrist_3, by minus the offset; ±90° keeps the whole 15 cm box reachable with unchanged
    elbow and wrist margins. The wrist_3 servo settles a step to within 10 % in 5–6 rows and lags a ramp by 1 row;
    the 2.5 rad/s joint-speed limit is 7.2° of yaw per row. The wrist camera image rotates with the twist.
  - With zero twist the executed yaw deviates from `pen_yaw` by at most 0.025°; the dragged arm ink differs from a
    constant-yaw rebuild by 0–14 px per glyph (glyph IoU change ≤ 0.0002); kinematic ink is unchanged.
  - A `git archive <commit>` copy with `data` linked to the main checkout serves as a baseline (`CODE_ROOT`, or
    `PYTHONPATH=<copy>`) without a git worktree. Phase 6 scratch tools: `runs/brush/model_eval/phase6/scripts/`.
  - 16 arm processes of 20 characters at 7 cm at once take 100–125 s each; 订 fails registration in Noto Serif SC.
  - The direction planner's plans depend on `k_tip` through its swept width; naive and contact-path plans do not.
  - Calibration grid tools (gitignored, scratch): `runs/brush/model_eval/phase5/scripts/` (`grid.py`,
    `grid_table.py`, `compare_tables.py`, `arm_tables.py`, `glyph_images.py`, `plan_arrays.py`; `CODE_ROOT` points
    `plan_arrays.py` at a worktree for baselines). Per configuration and box (50 characters × 4 sources): glyph shapes
    85–308 s, `ends` 59–253 s, `contact` 60–301 s; replays 10–36 s per 50-character process.
  - Small-text tools (gitignored scratch): `runs/brush/model_eval/poem/` (`write_poem.py`: several characters in
    one episode; `poem_video.py`). The 25 mm poem episode `data/generated/ur3/poem/jingyesi_25mm_1cms.canonical.h5`
    (466 MB) is kept as the source of the report video.
  - Arm runs of 20 characters at 7 cm take 66 s per process with 8 at once on an idle machine; the canonical files
    take 41.6 KB per row (5.09 GB for 122,452 rows).
  - `BrushInk` and `GlyphPlanner` build their models with `build_footprint_model(config, INK_SUBSTEP_DT)`
    (`INK_SUBSTEP_DT` in `brush_ink.py`, from `CONTROL_FREQ`). Brush records go through
    `UR3CanonicalOutput.brush_record`, which omits `dragged` when it is None; files written at `287c0e4`–`b967e85`
    carry `"dragged": null`. `report_planning.py` and `brush_episode_video.py` read both forms.
  - `report_planning.py contact` (contact-to-median distance) takes 26–29 s per 396 episodes with 4 workers; neither
    `ends` nor `contact` separates models or planners, so each is run per configuration.
  - Run `data/generated/ur3/brush_phase3/` holds only `yw_dragged_ends_15.canonical.h5` (226 MB: 永, 我 × 4 sources,
    dragged, `ends`, 15 cm; the LXGW 永 video is `ep_4`).
  - The BURGER ffmpeg binary (v9) takes `-fps_mode` and rejects `-vsync`.
  - `write_glyphs.py --contact-path [--arc-threshold-deg X]` (dragged brush only; default 35°) is recorded as
    `motion.contact_path`, present only when set; `report_planning.py` appends "+path" to the technique label and
    `report_stroke_shapes.py` adds "/dragged" and "+path" to mask labels. `records.csv.gz` has a `boundary` column;
    `report_stroke_shapes.py glyphs` needs one source and one box per obs dir.
  - 30 replay processes of 50 characters at 15 cm take 15–31 s each; 24 arm processes of 20 characters at 7 cm
    take 145–159 s each.
- Stroke programs (`docs/ur3_brush.md` → Stroke programs): `scripts/program_glyphs.py
  export|compile|replay|arm|overlay|process|compose`, `--process` and `--variants` on `replay` and `arm`.
  Program JSON is read with `json.loads(parse_float=Decimal)`; positions and depths stay `Decimal` until the compiler
  converts them, and the overlays name the character as `U+XXXX` (the Pillow default font has no CJK glyphs). Arm
  episodes go to `data/generated/ur3/brush_program/<NAME>.canonical.h5` (about 1 s per character at 7 cm, 1.8 GB
  resident memory for the invocation); `process` rebuilds six stored episodes in about 2 s on the CPU. Scratch tools
  and measurements: `runs/brush/program/`, `runs/brush/program_rounds/` (agent rounds), `runs/brush/program_tools/`
  (process diagnostics and variant trials), `runs/brush/program_rounds2/` (agent rounds with variants; an arm run of
  about 30-40 variant episodes takes 37-54 s and 1.9 GB resident memory, 0.6-0.8 GB on disk).
- Stroke-shape metrics (`docs/stroke_shapes.md`): `scripts/report_stroke_shapes.py glyphs` takes 136–138 s with 16
  processes (`OMP_NUM_THREADS=1`) for 300 characters × 4 sources × 2 boxes plus 16 replay dirs; `bcss` 11.6 s for 100
  images. The BCSS sample images have no redistribution licence: they are passed by path from outside the repository
  and are never copied into it or into `runs/`; only measured numbers and file names are recorded.
- Other GPU users vary widely: on 2026-11-20 another user's vLLM engine held 31.5 of 32.6 GB for several minutes,
  which fails `write_glyphs.py`'s 12 GB free check until it ends; on 2026-11-26/27 another user's training held
  12–26 GB for hours, at times leaving about 1 GB free. Brush-learning runs of hours write their results per batch and
  resume (`brush_learning_ceiling.py --resume`), so a CUDA out-of-memory exit loses at most one batch.
- Brush-learning GPU costs are launch-bound: the exact GPU stepper and the differentiable stepper advance a batch in
  lockstep, so a batch costs about its longest glyph's steps times the per-step time, nearly independent of the batch
  size up to a few thousand brushes. Per-glyph searches run 64 glyphs per batch, sorted by length.
- Glyph batches (`docs/glyph_batch.md`):
  - `scripts/generate_glyph_batch.py run` writes `data/generated/ur3/<run>/<font>/chunk_<k>.canonical.h5` from
    spawned workers.
    - Its GPU limits default to `--gpu-max-mib 3584` and `--min-free-mib 12288`.
    - 8 workers hold 3,456 MiB of GPU memory and peak at 1.5–2.1 GB RSS each.
    - Throughput is about 5,900 characters per hour (about 1,550 steps/s).
  - At a 15 cm box a GB2312 character takes about 945 rows and 40.4 MB, of which images are 96 %.
  - Run `phase5_batch` is 51.8 GB: 300 GB2312 characters (seed 0) × 4 sources, plus 100 characters in Zhi Mang Xing.
  - The registration cache `data/generated/ur3/phase5_glyph_cache/` holds 41 KB per (font, character). Its key
    includes the registration config and the SHA-256 of the template and font files. It holds all GB2312 level-1
    characters of `ma_shan_zheng`, `lxgw_wenkai` and `noto_serif_sc` and 100 of `zhi_mang_xing` (11,365 entries,
    478 MB); filling it took 283 s for 10,278 registrations with 14 processes. Scripts that read registered glyphs
    take `--cache-dir data/generated/ur3/phase5_glyph_cache`; without it they register anew.
  - `scripts/report_stroke_ends.py` (GB2312 level 1 × 4 sources, about 98 s with 14 processes),
    `scripts/report_planning.py ends` (0.33–0.51 s per episode with 8 workers) and `scripts/report_stroke_types.py`
    (about 22 s, one process) run on the CPU with `OMP_NUM_THREADS=1`.
  - `GpuSampler` is in `ur3_draw/runtime/gpu_sampler.py`.
  - `glyph_episode`, `glyph_planner` and `brush_episode_measures` are not exported from their packages'
    `__init__`: exporting them creates the import cycle runtime → `draw_metrics` → `brush_planning` → runtime.
- The episode `source` attribute holds an absolute SVG path. Canonical files from different checkouts therefore
  differ in it, and pen-regression baselines are generated in the same checkout path.
- Glyph data (`docs/glyph_sources.md`):
  - `data/glyph_sources/` (88 MB, gitignored) is filled by `bash scripts/fetch_glyph_data.sh`. Pins:
    - Make Me a Hanzi at `bddc96d41bef78427ed0e034e9f7e31d71fd1b92`;
    - google/fonts at `cc5661d43cd4f9aad5567033a8e15ca28dc35c86`, for Ma Shan Zheng, Zhi Mang Xing and Noto Serif
      SC;
    - LXGW WenKai v1.530;
    - cnchar at `b8397db3e08e88ebbf8acf92b5cbab1a7e4c1550` (2026-08-02), `cnchar/stroke-order-jian.json`,
      `stroke-table.json` and `LICENSE` (MIT).

    The script checks every file's SHA-256.
  - Licences: Make Me a Hanzi `graphics.txt` is Arphic Public License; the four fonts are SIL OFL 1.1. LXGW WenKai
    reserves the names 霞鹜, 霞鶩, 落霞孤鹜, 落霞孤鶩 and LXGW.
  - Noto Serif SC is the variable font from google/fonts (weight 200–900), read at weight 400. The system Noto CJK
    `.ttc` files are not used.
  - Stroke order and count of every registered font are Make Me a Hanzi's (PRC).
  - cnchar stroke types are attached only where cnchar's stroke count equals Make Me a Hanzi's: 6,807 of 9,574
    characters, all of GB2312 level 1. 47 typed characters have a stroke order different from Make Me a Hanzi's
    (`scripts/report_stroke_types.py` flags them).
  - Pool runs of `scripts/profile_glyph_sources.py` use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
- `python -I` ignores `PYTHONPATH`, so in a worktree it imports the main checkout's packages. Scripts run from a
  worktree without `-I`. `python -c` and `python -` put the current directory before `PYTHONPATH`, so run from the
  main checkout's root they import its packages even with `PYTHONPATH=<worktree>`; scripts run by path do not.
- In `nvidia-smi`, EGL rendering processes appear with type "G".
- The workcell frame is the `ur3_cloth_sim` sim world: x across the table away from the robot bases, y towards the
  left arm, z up, table top at z = 0.75 m (`assets/workcell/real_20261103.json`).
- Pencil sketching (`docs/ur3_pencil.md`, `docs/sketch_targets.md`, `docs/blurred_tone.md`):
  - `Workcell(root, brush, pencil=None)`; the pencil tool needs `PencilConfig.load(root / PENCIL)`
    (`configs/pencil.json`). Pencil arm runs take about 320 steps/s and 432 MiB of GPU memory per process; rows take
    41.7 KB plus 4 MB of uncompressed `paper_tone` per episode.
  - `scripts/probe_pencil.py --out-dir runs/sketch/phase1/probe` rebuilds the hatch calibration
    (`hatch_calibration.json`, gitignored) in about 10 s on the CPU. The kept example arm episode is
    `data/generated/ur3/sketch_phase1/pencil_hatch.canonical.h5` (71.4 MB); scratch tools are in
    `runs/sketch/phase1/scripts/`.
  - `scripts/render_targets.py` needs `MUJOCO_GL=egl`; 24 targets take 3.8 s, 182 MiB of GPU memory per 512² renderer.
    Target sets live in `data/sketch_targets/<name>/` (gitignored) and are loaded from the stored PNGs, not
    re-rendered (ISSUE-041); subject masks, their review record and the SAM 2 proposals sit beside them.
  - MuJoCo removes a shadow-casting light's ambient term inside its shadows; the still lifes take their ambient fill
    from the headlight.
  - `BlurredTone.compare` takes about 0.46 s per 800 × 800 pair at σ 2 / 4 / 8 mm, almost all of it Gaussian blurs;
    `scripts/check_blurred_tone.py` writes `runs/sketch/phase3/` in about 33 s.
  - Sketch planning (`docs/sketch_planning.md`, level planner `docs/sketch_level_planner.md`): plans are deterministic
    (the hatch line gaps come from numpy generators with the fixed seed `hatch_gap_seed`), and so are the arm episodes
    written from them (two processes gave bitwise-equal files with the planner of `fab74ee`). Hatch directions follow
    the contours (direction zones, `hatch_directions.py`) and the default budget is 1,500 strokes; a copy is about
    30–64k rows, and an arm run holds about 0.4 GiB of RSS per 1,000 rows (19.8 GiB at 50k rows; 36.6 GiB at 94k rows
    with a 3,500-stroke budget). Plan, build and replay of one target take about 3.1 s; the 24-target replay takes about
    65 s with 6 processes on a loaded machine. Phase 4 scratch tools are in `runs/sketch/archive/phase4/scripts/`; the
    crop of `paper_tone` to the drawing box and the resampling of the target are `SketchBox`
    (`ur3_draw/sketch_planning/sketch_episode.py`).
  - Sketch episodes: `scripts/write_sketches.py` (`docs/sketch_planning.md` → Episodes) and
    `scripts/sketch_episode_video.py`. `--replay-only` takes about 0.9 GB RSS per process and 53–150 s for 24 targets
    per process with 16 in parallel. On the arm, a rule-based whole copy is 18–24k rows, 88–163 s, 0.85–1.07 GB on disk
    and 7.9–10.1 GiB peak RSS; an optimised one 23–30.5k rows, 107–192 s plus 39–53 s of optimisation, 1.05–1.45 GB and
    9.8–13.5 GiB. Both take 486 MiB of GPU memory and about 47 KB per row (camera images are 98.6 % of still_life_012);
    three arm processes run at 147–284 steps/s each. The video script takes 4.5–5.3 min and about 1.0 GB RSS per whole
    copy at `--every 15`. Scratch tools of the current measurements: `runs/sketch/archive/deterministic/scripts/` (raw
    output beside them); kept episodes: `data/generated/ur3/sketch_deterministic/` (4.0 GB: still_life_012 and 002,
    rule-based and optimised). The other arm copies of the level planner (earlier jittered hatching, the Vermeer image
    copies at 450 and 900 strokes, 1,500 strokes with fixed view angles, the contour-tied-direction stages; about
    41 GB) and of the whole-image loop defaults (4.3 GB) were deleted on 2026-11-22; their measurements stay in
    `docs/sketch_level_planner.md`, and the commands of its Reproduction section write them again.
  - Loop planner (`docs/sketch_planning.md` → Loop planner): the default of `scripts/write_sketches.py`; documented runs
    of the level planner need `--planner level`. It draws a target's subject, so a target set needs subject masks first
    (`scripts/segment_subjects.py`, `docs/sketch_targets.md` → Subjects): `still_life_v1` has them for still_life_002
    and still_life_012, `image_copy_v2` for all six targets. Planning takes 2–4 s per target. Its motion is 2 mm per row
    along a stroke and 10 mm in the air, strokes landing and lifting in motion with the pencil's yaw following the base
    (`docs/sketch_planning.md` → Loop planner → Arm speed, Gliding strokes, Holder stiffness): the four test targets
    are 3.9k–10.3k rows (3.3–8.6 min of arm time at 20 Hz), 13–34 s of simulation and 2.8–5.2 GiB peak RSS on the arm.
    `data/generated/ur3/sketch_speed/` (4.1 GB: still_012 and camera at five motions) holds the speed measurements. Kept
    arm copies: `data/generated/ur3/sketch_subject_v5/` (1.1 GB: the four test targets at the current defaults),
    `data/generated/ur3/sketch_subject_v4/` (1.3 GB: the same with the 2,000 N/m holder and greedy order),
    `data/generated/ur3/sketch_presam/` (6.7 GB: whole-image copies of the rocket, the Apollo 11 launch, the Gemini
    capsule and the Apollo command module with the planner of commit 6fdc38e, → Whole image against subject),
    `data/generated/ur3/sketch_stiff/` (3.3 GB: hops without a vertical limit and the holder-stiffness runs,
    → Gliding strokes, Holder stiffness), `data/generated/ur3/sketch_subject_v2/` (1.5 GB: the four test targets
    with the stationary plunge), `data/generated/ur3/sketch_glide/` (2.2 GB) and `sketch_subject_v3/` (0.3 GB: gliding
    trials, → Gliding strokes),
    `data/generated/ur3/sketch_subject/` (2.3 GB: still_002, still_012, vermeer, camera at 1 mm per row, before the
    vertex cleanup) and `data/generated/ur3/sketch_consolidate/` (0.9 GB: still_012 with joined lines at the earlier
    whole-image settings, for the in-stroke depth check). Scratch tools: `runs/sketch/consolidate/`,
    `runs/sketch/loop/`; design experiments before the loop planner in
    `runs/sketch/archive/{stages,detail,graded,steps}/` (indexed in `runs/sketch/EXPERIMENTS.md`); none is used by the
    package.
  - `StrokeOptimizer` (`OptimizerSettings.default()`): about 38 s per target at 450 strokes on one core
    (`OMP_NUM_THREADS=1`); 24 targets × 3 budgets take about 450 s with 12 workers. Its `builder_force` must equal the
    force given to `SketchTargetBuilder`. Phase 5 scratch tools: `runs/sketch/archive/phase5/scripts/`.
