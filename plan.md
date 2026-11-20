# Plan

Plan Status: completed

# Problem

## Current

- `docs/engine_comparison.md` compares bristle-tuft models on one shared scenario (`experiments/engine_compare/scenario.py`: `TuftGeometry`, `BristleDynamics`, `HandlePath`, case sets `full` / `reduced` / `sensitivity`). Each engine writes one `EngineTrace` per case (`trace_record.py`), and `analyze_engines.py` with `FootprintAnalyzer` (`footprint_metrics.py`) turns traces into width, tail, lead, turn-response and stability tables.
- Measured engines: MuJoCo 3.17 CPU (dry/wet bristle chains, cable, tetrahedral flex), MuJoCo Warp, Genesis, PyBullet. The chains switch between a radial splay and a folded-back tuft; the flex tuft is the most stable but does not converge along the bristle axis; parameters fitted to it lower the robot IoU (0.666 against 0.736).
- Isaac Sim was evaluated from documentation only: its 16 GB minimum exceeded the former 4 GB project GPU cap. Newton 1.8.0 is installed in `third_party/engines/newton/.venv`, but only its MuJoCo Warp solver was run; `add_rod`, `add_soft_mesh`, `SolverVBD`, `SolverXPBD`, `SensorTiledCamera` were not exercised.
- The project's GPU jobs no longer have a fixed memory cap (RTX 5090, 32.6 GB).

## Problem

There is no measured evidence on whether Isaac Sim 6.2 (PhysX articulations and FEM deformables) or Newton 1.8 (Cosserat rods and tetrahedral FEM with VBD / XPBD) gives a physical bristle tuft that is stable across headings and depths and converges with resolution, nor whether either can host the UR3 + AG-105 drawing pipeline (MJCF load, camera rendering, run-time paper texture update, deterministic replay).

## Goal

For Isaac Sim 6.2 and Newton 1.8 native solvers, on the existing scenario and metrics:
- `EngineTrace` files for the `reduced` case set (and `full` where a variant runs at ≥ 50 steps/s) of every bristle variant, analysed by `analyze_engines.py` beside the Phase 3 MuJoCo rows: swept width, tail, lead, isotropy across headings, turn response, mode switches (splay / fold-back), resolution convergence;
- whole-pipeline results: UR3 + AG-105 load, rendered camera image, run-time texture change visible in a second render, replay difference;
- throughput (steps/s, batched world-steps/s where supported) and GPU memory, measured with the GPU otherwise idle;
- an updated engine recommendation in `docs/engine_comparison.md`.

# Structure

## Modules

- Engine environments: `scripts/setup_engine_envs.sh` creates one virtualenv per engine under `third_party/engines/`.
- Isaac Sim bristle benchmark: builds the shared tuft as PhysX articulation chains and as a PhysX FEM volume deformable, drives the ferrule along `HandlePath`, writes `EngineTrace`.
- Isaac Sim pipeline check: UR3 + AG-105 import, camera render, run-time texture update, replay.
- Newton bristle benchmark: builds the tuft as Cosserat rods (`add_rod`) and as a tetrahedral soft mesh (`add_soft_mesh`, mesh from `mujoco_flex_model.flex_mesh`), solved with `SolverVBD` (and `SolverXPBD` for the soft mesh), writes `EngineTrace`; batched worlds through `ModelBuilder.replicate`.
- Newton pipeline check: `add_mjcf` of the UR3 + AG-105, `SensorTiledCamera` render, run-time texture update, replay.
- Engine analysis: existing `analyze_engines.py`, `footprint_images.py`, `fit_footprint.py`, run with the new trace directories.

## Responsibilities

- Benchmarks own only their engine's model construction and stepping; scenario, trace format and metrics stay in the shared modules and are read, not modified.
- Pipeline checks report each step's outcome or error text; they do not change `ur3_draw/`.
- `docs/engine_comparison.md` holds measured results and the recommendation.

## State Ownership

- Scenario definitions: `experiments/engine_compare/scenario.py` (unchanged).
- Trace format: `experiments/engine_compare/trace_record.py` (unchanged).
- Isaac Sim environment: `third_party/engines/isaacsim/` (created by the setup script).
- Traces and pipeline outputs: `runs/engine_isaac/`, `runs/engine_newton/`; analysis: `runs/engine_isaac_newton/`.

# Interface

## Interfaces

- `experiments/engine_compare/isaac_tuft_model.py`: `build_isaac_tuft(stage, variant: str, tuft: TuftGeometry, dynamics: BristleDynamics, options) -> IsaacTuft` with `node_positions() -> np.ndarray` (n_bristles, segments + 1, 3) and `set_ferrule(position: np.ndarray, velocity: np.ndarray) -> None`.
- `experiments/engine_compare/isaac_bench.py`: CLI `traces --variant {chains,fem} --cases {reduced,full,sensitivity} --out DIR` and `throughput --variant ... --out DIR`.
- `experiments/engine_compare/isaac_pipeline_check.py`: CLI `--out DIR` → `pipeline.json` plus images.
- `experiments/engine_compare/newton_tuft_model.py`: `build_newton_tuft(builder: newton.ModelBuilder, variant: str, tuft, dynamics, options) -> NewtonTuft` with node-index mapping to (n_bristles, segments + 1).
- `experiments/engine_compare/newton_bench.py`: CLI `traces --variant {rods,vbd_fem,xpbd_fem} --cases ... --out DIR`, `batch --variant ... --nworld N... --out DIR`.
- `experiments/engine_compare/newton_pipeline_check.py`: CLI `--out DIR` → `pipeline.json` plus images.

## Inputs

- `TuftGeometry`, `BristleDynamics`, `MotionSettings`, case sets from `scenario.py`; flex mesh from `mujoco_flex_model.flex_mesh`; `assets/ur3/ur3_ag105.xml`.

## Outputs

- `EngineTrace` `.npz` per case with `TraceMeta.engine` = `isaacsim` or `newton` and `TraceMeta.variant` = the variant id.
- `pipeline.json` per engine: per step `ok`, measured values (load time, image shape, texture-change pixel difference, replay max difference) or error text.

## State Changes

- New virtualenv `third_party/engines/isaacsim/.venv` (Python 3.12, `isaacsim[all,extscache]==6.2.0.0` from `https://pypi.nvidia.com`); the NVIDIA Omniverse licence agreement is accepted through `OMNI_KIT_ACCEPT_EULA=YES` for runs of this environment.
- No change to `ur3_draw/` or the project `.venv`.

# Flow

## Main Flow

1. Setup script creates the engine environment (Isaac Sim) or reuses it (Newton).
2. Bench: for each case, build the tuft, drive the ferrule from `HandlePath.position(t)` / `velocity(t)`, sample nodes and bristle-plane contacts every `record_interval`, write `EngineTrace`.
3. Pipeline check: load arm, render, change the paper texture, render again, replay a tuft case twice, write `pipeline.json`.
4. Analysis: `analyze_engines.py --label isaac_chains=... --label newton_rods=... --label mujoco_flex_qs=...` → tables and footprint images; throughput reruns of both benches sequentially on an idle GPU.
5. `docs/engine_comparison.md` and `PROJECT.md` updated with the measured results.

# Code Mapping

## Modules

- Engine environments → `scripts/setup_engine_envs.sh`.
- Isaac Sim → `experiments/engine_compare/{isaac_tuft_model,isaac_bench,isaac_pipeline_check}.py`.
- Newton → `experiments/engine_compare/{newton_tuft_model,newton_bench,newton_pipeline_check}.py`.
- Analysis → `experiments/engine_compare/{analyze_engines,footprint_images,fit_footprint}.py` (run; modified only if a new node layout needs it).

## Interfaces

As listed under Interface, one file each.

## State

- `third_party/engines/isaacsim/` ← `scripts/setup_engine_envs.sh`.
- `runs/engine_isaac/` ← Isaac scripts; `runs/engine_newton/` ← Newton scripts; `runs/engine_isaac_newton/` ← analysis.

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Isaac Sim 6.2 installed in its own environment; shared tuft as PhysX articulation chains (`chains`) and PhysX FEM volume deformable (`fem`, same mesh resolution as MuJoCo `flex_qs` plus one finer axial resolution); traces for the `reduced` set of each variant that runs; whole-pipeline check.

### Files

- `scripts/setup_engine_envs.sh` (new `isaacsim` target)
- `experiments/engine_compare/isaac_tuft_model.py` (new)
- `experiments/engine_compare/isaac_bench.py` (new)
- `experiments/engine_compare/isaac_pipeline_check.py` (new)

### Structures

`IsaacTuft` (stage handles, node layout), `IsaacRunOptions` (timestep, solver iterations, resolution).

### Affected Modules

Engine environments; Isaac Sim benchmark and pipeline check.

### Dependencies

None.

### Observation

Install log (time, size); `pipeline.json` and rendered images (arm visible, texture change visible, replay difference); traces with `finite`, steps/s, GPU MiB per case; one footprint image per variant inspected; a case that fails to run is reported with its error text.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Newton 1.8 native solvers on the shared tuft: Cosserat rods with `SolverVBD` (`rods`), tetrahedral soft mesh with `SolverVBD` (`vbd_fem`) and `SolverXPBD` (`xpbd_fem`); traces for the `reduced` set; batched throughput at 1 / 64 / 256 worlds for the best variant; whole-pipeline check.

### Files

- `experiments/engine_compare/newton_tuft_model.py` (new)
- `experiments/engine_compare/newton_bench.py` (new)
- `experiments/engine_compare/newton_pipeline_check.py` (new)

### Structures

`NewtonTuft` (particle / body index map to the trace node layout), `NewtonRunOptions` (timestep, iterations, resolution).

### Affected Modules

Newton benchmark and pipeline check.

### Dependencies

None.

### Observation

`pipeline.json` and images; traces with `finite`, steps/s, GPU MiB; batch world-steps/s; one footprint image per variant inspected; failures reported with error text.

## Phase 3

Phase Status: completed

Round: 2

### Goal

Compare the new variants with the Phase 3 MuJoCo rows on the existing metrics, rerun throughput sequentially on an idle GPU, fit the kinematic footprint to the best physical variant if it is stable and converged, and update the recommendation.

### Files

- `docs/engine_comparison.md`
- `experiments/engine_compare/analyze_engines.py`, `footprint_images.py`, `fit_footprint.py` (only if a new node layout needs a change)

### Structures

None new.

### Affected Modules

Engine analysis; documentation.

### Dependencies

Phase 1, Phase 2.

### Observation

Analysis tables and footprint images in `runs/engine_isaac_newton/`; throughput table with the GPU idle except for the measured job; the recommendation states which variant, if any, is stable across headings and converged with resolution.
