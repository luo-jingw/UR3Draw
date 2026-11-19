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
