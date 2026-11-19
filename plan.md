# Plan

Plan Status: completed

# Problem

## Current

- The repository holds only the explicit-agent template files. Its git repository has no commits and no code.
- BURGER upstream (`github.com/Qxjyqzw/BURGER`, MIT, HEAD `dc9f782e432a4b3c2a3a319a4a57286fc8922225`, pushed
  2026-10-30) releases the data-generation pipeline only: SVG → pen-tip waypoints
  (`burger/pipeline/svg_trajectory.py`) → simulator replay (ManiSkill, LIBERO, Isaac Sim backends) → canonical HDF5
  (`burger/data/canonical.py`) → LeRobot v2.1 (`burger export`).
  - The backend registry is closed. `burger/backends/base.py` builds `VENV_FOR_BACKEND` from the directories under
    `burger/backends/`, and `get_backend` imports `burger.backends.<name>.backend`. A backend outside the BURGER tree
    cannot be registered without editing BURGER.
  - Waypoints: 1024 px map to 0.45 m; canvas centre at x = 0.515 m in the robot base frame; draw height z = 0.02 m
    (canvas top), lift height z = 0.11 m; segments densified at 8 mm; the orientation is fixed.
  - Ink (LIBERO backend): after every control step, if the pen tip is below canvas top + 15 mm, one dot (radius 4 mm,
    thickness 3 mm) from a pool of 1500 moves under the tip. Coverage is the fraction of pen-down targets with a dot
    within 8 mm.
  - Canonical contract (version 1.0): cameras are a subset of `agentview_rgb`, `eye_in_hand_rgb`; required
    observations are `agentview_rgb`, `eef_pos`, `eef_quat_wxyz`; `obs/joint_pos` must be (T, 7) when present.
    `validate_file(require_painter=True)` also requires `obs/pen_tip_painter`, `obs/pen_tip_world`,
    `arrays/targets_world`, and a constant translation between `pen_tip_world` and `pen_tip_painter`.
  - LeRobot export (convention `painter-absolute-target-v1`, `burger/data/exporters/writers.py`) reads only those
    keys and the images:
    - state (8) = `pen_tip_painter` + (−0.615, 0, 0), `eef_quat_wxyz`, previous end flag;
    - action (8) = target in the painter frame, Euler (π, 0, 0), pen flag 1, end flag (last 5 steps).
    The backend's native actions are not exported.
  - The LIBERO backend records `obs[t]` before applying the target of step t; the tracking error of step t is
    measured after the step against `targets[t]`.
- BURGER dataset (`huggingface.co/datasets/Zhaosying66/BURGER`, revision
  `98ca7f88225faa7048769664db160c7d8af672e6`, 293.6 GB in total, not gated, CC BY-NC 4.0): LeRobot v2.1, 20 fps,
  320 × 240 AV1 video.

  | Collection | Content | State / action |
  |---|---|---|
  | `painter-libero-single-v6/<category>` | 132 categories, 14,751 episodes, with wrist video | 8 / 8 |
  | `maniskill/single/shards/<category>.tar` | 132 categories, 14,506 episodes, no wrist video, 78.1 GB | 8 / 7 |
  | `painter-real/<subset>` | 200 real-robot episodes in four subsets (`real_10class_100` has 100) | 8 / 7 |
  | `svg_samples/single/<category>/` | 132 source SVGs, one per category, without per-episode alignment | — |

  Published action layouts (measured on `guitar` episodes; BURGER `docs/PUBLISHED_DATASET_REVIEW.md`):
  - `painter-libero-single-v6`: painter-absolute-target-v1, `[x, y, z, π, 0, 0, 1, end]`, end on the last 5 rows.
    Episodes end with a vertical lift ramp to z = 0.25 m.
  - `maniskill/single`: historical converter, `[x, y, z, π, 0, 0, end]`, targets in the robot-base frame. Every
    episode the upstream review inspected (one per task) ends with six rows that are not drawing targets: a hold row
    whose xyz is the world-frame TCP position (x off by 0.615 m), then five rows `(0, 0, 0.35)` with end = 1.
  - `painter-real`: `[x, y, z, π, 0, 0, end]` without the hold row; action z reaches −0.04 m.
- The download selection of Flow step 2 is 7.42 GB, of which the 10 `maniskill/single` shards are 7.29 GB.

- `ur3_cloth_sim` assets (MuJoCo 3.17.0, not under version control):
  - `assets/ur3/ur3_ag105.xml`: UR3 (CB3) with the DH AG-105-145 (`assets/dh_ag105/ag105.xml`) and the D405 wrist
    camera `wrist_cam` on `tool0`. Joints are position servos (kp 1000 on the shoulder and elbow, 300 on the wrist).
    The `gripper/pinch` site is 0.248 m from `gripper/base_mount` along that body's z axis. Pinch-site z is the
    approach axis.
  - `assets/workcell/real_20261103.json`: bases at (−0.3, ±0.36, 0.781) with yaw −π/2, 0.031 m above the table
    top (z = 0.75); table x −0.275 to 0.685, y −0.95 to 0.65; `cam_high` 640 × 360 with a vertical FOV of 42.57°;
    teleoperation home joints.
  - `scenes/pick_place.xml`: physics base scene, timestep 1/600 s.
  - `ur3_cloth/workcell_spec.py` assembles the workcell with `MjSpec`. `ur3_cloth/arm_branch.py` defines the
    inner-shoulder, elbow-up seeds.
  - Real-rig boundary (ur3-2arm commit 67819be, as used in `pick_place_sim/arm_solver.py`): elbow bend ≥ 15° with
    a 5° band; wrist centre (`wrist_1_link` origin) ≥ 0.05 m from the base z axis with a 0.02 m band.
  - Real-rig command limits: linear 0.5 m/s, angular 2.0 rad/s, joint 2.5 rad/s.
  - Real dataset joint layout (14): left 6 joints, left gripper closure, right 6 joints, right gripper closure
    (1 = closed).

## Problem

- BURGER's pipeline has not run on this machine. The conventions of its published data have been read from code
  and dataset cards but not measured.
- No drawing scene exists for the UR3 workcell. BURGER's canvas (0.8 × 1.2 m, centred 0.515 m in front of a Franka
  base) lies outside UR3 reach, and its fixed orientation is a Franka convention. Drawing data in the real rig's
  geometry cannot be produced.

## Goal

1. BURGER's ManiSkill and LIBERO backends run here and regenerate episodes from the 132 SVG samples. A table
   compares regenerated and published episodes per category: episode length, target z levels, pen-down fraction,
   step length, pen-down xy extent, ink count.
2. A UR3 drawing generator turns a pen-tip target sequence in BURGER's painter frame into canonical episodes. The
   output passes `burger.data.canonical.validate_file(require_painter=True)`, converts with
   `burger export --format lerobot`, and carries the 14-D joint stream in the real dataset's layout.
3. For the 132 SVG samples drawn on UR3, the following are measured per episode:
   - pen-tip tracking error (mean, p95, max, pen-down mean) and IK non-convergence count;
   - rig-boundary and speed violations with minimum margins, and steps with arm contacts;
   - ink coverage, and the Chamfer distance from UR3 ink (mapped back to BURGER's frame) to ManiSkill ink of the
     same SVG.
4. A UR3 dataset covering the 10 categories of `painter-real/real_10class_100`, 100 episodes each, retargeted from
   `painter-libero-single-v6` and summarised per category.

## Constraints

- No policy model is trained or evaluated. Outputs follow BURGER's model-independent data contract.
- Published target sequences: `painter-libero-single-v6` episodes are used whole. `maniskill/single` episodes are
  used without their six terminal rows, and only when those rows match the hold-and-raise pattern. `painter-real`
  actions are profiled per dimension and are not converted to target sequences.
- Retargeting source for the UR3 dataset: `painter-libero-single-v6`. It follows the current export contract, needs
  no row removal and has at least 100 episodes in each of the 10 categories.
- Drawing arm: the right arm (base at −y). The table extends 0.59 m beyond its base on the −y side and 1.01 m on
  the +y side. The layout's wrist-camera fit is stronger for this arm, and the `ur3_cloth` seeds are written for it.
  The left arm holds the teleoperation home joints.
- Pen: held by the closed AG-105, axis along the gripper approach axis (pinch-site z). The pen tip lies `tip_offset`
  beyond the pinch site. `configs/pen.json` holds the pen geometry (tip offset 0.05 m, BURGER's LIBERO pen length;
  diameter 0.012 m). The real pen mount is not measured.
- Paper: a white box 0.5 mm thick lying flat on the table top.
- Orientation: fixed within an episode, as in BURGER. The pen axis is vertical. The yaw ψ about it is 90°, the
  right hand's yaw at teleoperation home (pinch y along world +y). The reachability scan does not separate yaws
  (ISSUE-003); the fit checks that ψ lies in the set of yaws tied for the best fit.
- Scan heights: the paper top, BURGER's lift height and the top of the `painter-libero-single-v6` end ramp
  (BURGER z 0.11 and 0.25, i.e. 0.09 s_max and 0.23 s_max above the paper with s_max = 0.5), so every target the
  generator draws lies in ok cells (ISSUE-004).
- Canvas: a similarity map from BURGER's painter frame to the UR3 painter frame, with uniform scale s and a
  translation.
  - z is scaled about the canvas top. The ink threshold (15 mm), dot radius (4 mm) and dot thickness (3 mm) scale
    with s, so under perfect tracking a step inks on UR3 exactly when it inks in BURGER.
  - Episodes keep BURGER's step count.
- Painter frame of the UR3: origin at the drawing arm's base position, axes equal to the world axes. This makes
  `pen_tip_world − pen_tip_painter` the constant translation the canonical contract requires.
- Control: 20 Hz, matching BURGER. Each step converts the target to IK joint targets on the position servos, with
  30 physics substeps of 1/600 s. The real teleoperation data's 30 Hz is not reproduced; the 14-D joint stream is
  recorded at 20 Hz.
- Episode start: the arm starts at the IK solution of the first target. BURGER's LIBERO backend starts from the
  previous episode's post-lift arm instead.
- The pen has no collision geometry, and ink depends only on tip height, as in BURGER. Contact force and
  force-dependent ink are not part of this plan.
- Images: `cam_high` is stored at 320 × 180 and the right `wrist_cam` at 320 × 240, half of the real 640 × 360 and
  640 × 480. Both are generation options. `wrist_cam` keeps the MJCF's vertical field of view (70.88°, 4:3).
- Gravity compensation: the workcell compensates gravity on the arm bodies only. With the grippers uncompensated the
  arm scene sags at teleoperation home (3.9 mrad, pen tip 4.1 mm; `docs/ur3_scene.md`). The drawing scene sets
  `gravcomp` 1 on every body of both arms, grippers included, as `ur3_cloth_sim`'s `pick_place_sim/sim_scene.py`
  does. The arm scene keeps the workcell's values.
- Gripper values in the 14-D stream: the lookup command c (0 = open, 1 = closed), the convention of the real
  recordings. The pen closure is c = `gripper_pen_ctrl` / 0.931244 (the `fingers_actuator` upper control limit),
  0.925355.
- Not installed: BURGER's Isaac Sim backend. Not implemented: the DINOv3 metric (unreleased).
- The GPU budget is the one in `PROJECT.md`.

# Structure

## Modules

| Module | Path | Kind |
|---|---|---|
| BURGER upstream | `third_party/BURGER/` | external, read-only |
| Published-data access | `burger_repro/` | package |
| Workcell assets | `assets/`, `scenes/drawing_base.xml` | copied data, read-only |
| Configuration | `ur3_draw/config/`, `configs/` | package + JSON |
| UR3 scene | `ur3_draw/scene/` | package |
| UR3 kinematics | `ur3_draw/kinematics/` | package |
| UR3 runtime | `ur3_draw/runtime/` | package |
| Drawing metrics | `draw_metrics/` | package |
| Entry points | `scripts/` | thin scripts |

Dependency direction: `config` ← `scene` ← `kinematics` ← `runtime`. `burger_repro` and `draw_metrics` depend on
BURGER only. Scripts depend on the packages.

## Responsibilities

- BURGER upstream: SVG parsing and waypoints, the canonical schema and writer, the ManiSkill and LIBERO backends,
  LeRobot export.
- Published-data access:
  - reads published LeRobot episodes;
  - builds pen-tip target sequences from an SVG (through BURGER) or from a published episode's actions;
  - profiles target sequences.
- Workcell assets: UR3 + AG-105 MJCF and meshes, the D435i model, the workcell layout, the physics base scene, with
  provenance.
- Configuration: pen geometry and canvas placement as typed records with JSON load and save.
- UR3 scene: loads the layout and composes the MuJoCo model.
  - Arm scene: workcell plus pen.
  - Drawing scene: arm scene plus paper and the ink pool.
  - Builds the index of model ids.
- UR3 kinematics: painter-frame transform, pen-tip IK at fixed orientation, rig-boundary and speed monitor,
  reachability scan and canvas fit.
- UR3 runtime: physics stepping, camera rendering, the ink pool, the episode loop, canonical output.
- Drawing metrics: ink coverage and Chamfer distance.

## State Ownership

| State | Owner | Written by | Read by |
|---|---|---|---|
| BURGER source | `third_party/BURGER/` (pinned commit) | `scripts/setup_burger.sh` | all BURGER calls |
| Downloaded dataset | `data/burger_hf/` | `scripts/download_burger_data.sh` | `PublishedDatasetReader`, `scripts/regenerate_svg_samples.sh` |
| BURGER drawing region | `configs/burger_region.json` | `scripts/profile_published.py` | `CanvasFit` |
| Copied assets | `assets/`, `scenes/drawing_base.xml` | Phase 4 copy, recorded in `assets/PROVENANCE.md` | `SceneFactory` |
| Pen geometry | `configs/pen.json` | by hand | `PenConfig.load` |
| Canvas placement | `configs/canvas.json` | `scripts/scan_reachability.py` (fit step) | `CanvasConfig.load` |
| Physics state of a run | `UR3DrawingEnv` (its `MjData`) | `UR3DrawingEnv.reset`, `.step` | `EpisodeRunner` via `UR3DrawingEnv.observe` |
| Ink dots of a run | `InkPool` | `InkPool.reset`, `.update` | `EpisodeRunner`, `UR3DrawingEnv.observe` |
| IK warm start | `EpisodeRunner` | `EpisodeRunner.run` | `PenIK.solve` (argument) |
| Generated datasets | `data/generated/` | `burger generate`, `scripts/generate_ur3.py`, `burger export` | profile and compare scripts |
| Measured results | `docs/*.md` | the phase that measured them | — |

# Interface

## Interfaces

Published-data access (`burger_repro/`):

```python
@dataclass(frozen=True)
class PublishedEpisode:
    collection: str            # "painter-libero-single-v6" | "maniskill/single" | "painter-real/<subset>"
    category: str
    episode_index: int
    task: str
    fps: int
    state: np.ndarray          # (T, 8) float64
    action: np.ndarray         # (T, A) float64

class PublishedDatasetReader:  # one LeRobot v2.1 directory: meta/info.json, meta/tasks.jsonl, data/chunk-*/episode_*.parquet
    def __init__(self, dataset_dir: Path, collection: str, category: str) -> None: ...
    def episode_indices(self) -> list[int]: ...
    def load(self, episode_index: int) -> PublishedEpisode: ...

class PublishedActionLayout(Enum):
    PAINTER_TARGET_8D = "painter-absolute-target-v1"   # painter-libero-single-v6: every row is a target
    MANISKILL_HISTORICAL_7D = "maniskill-historical-7d"  # maniskill/single: the last 6 rows are hold + raise rows
    @staticmethod
    def for_collection(collection: str) -> "PublishedActionLayout": ...  # raises for painter-real

@dataclass(frozen=True)
class TargetSource:
    kind: Literal["svg", "published"]
    path: str                  # SVG file or published dataset directory
    episode_index: int         # -1 for an SVG
    trimmed_rows: int          # terminal rows removed from the published actions; 0 for an SVG

@dataclass(frozen=True)
class TargetSequence:
    targets: np.ndarray        # (T, 3) pen-tip targets, BURGER painter frame, m
    language: str
    source: TargetSource

@dataclass(frozen=True)
class SvgWaypointSettings:     # BURGER generate defaults
    max_draw_dist: float = 0.008
    end_lift_z: float = 0.085
    rot_image: bool = True
    scale_mode: Literal["fixed", "max"] = "fixed"

class TargetSequenceFactory:
    def from_svg(self, svg_file: Path, language: str, settings: SvgWaypointSettings) -> TargetSequence: ...
    def from_published(self, episode: PublishedEpisode, dataset_dir: Path, layout: PublishedActionLayout) -> TargetSequence: ...
    # PAINTER_TARGET_8D: requires A == 8, returns action[:, :3].
    # MANISKILL_HISTORICAL_7D: requires A == 7, row T-6 with action[:3] == state[:3] and rows T-5..T-1 equal to
    # (0, 0, 0.35, π, 0, 0, 1); returns action[:T-6, :3]. Raises when the pattern is absent.

@dataclass(frozen=True)
class EpisodeProfile:
    steps: int
    pen_down_fraction: float           # targets z < 0.035 (BURGER TOUCH_Z_THRESHOLD)
    z_levels: tuple[float, ...]        # most frequent target z values, 0.1 mm bins, up to 5
    step_length_p50: float
    step_length_p95: float
    step_length_max: float
    pen_down_xy_min: tuple[float, float]
    pen_down_xy_max: tuple[float, float]
    start: tuple[float, float, float]
    end: tuple[float, float, float]

class EpisodeProfiler:
    def profile(self, sequence: TargetSequence) -> EpisodeProfile: ...
```

Configuration (`ur3_draw/config/`):

```python
@dataclass(frozen=True)
class PenConfig:               # configs/pen.json
    tip_offset: float          # m, pen tip beyond the pinch site along the pinch-site z axis
    diameter: float            # m
    length: float              # m, visible pen length measured back from the tip
    rgba: tuple[float, float, float, float]
    @staticmethod
    def load(path: Path) -> "PenConfig": ...

@dataclass(frozen=True)
class CanvasMap:
    scale: float
    burger_centre_xy: tuple[float, float]   # BURGER painter frame
    ur3_centre_xy: tuple[float, float]      # UR3 painter frame
    paper_top_z: float                      # UR3 painter frame
    def to_ur3(self, p: np.ndarray) -> np.ndarray: ...     # (N, 3): xy -> c_u + s (xy - c_b); z -> paper_top + s (z - 0.02)
    def to_burger(self, p: np.ndarray) -> np.ndarray: ...  # inverse of to_ur3

@dataclass(frozen=True)
class PaperPlacement:
    size_xy: tuple[float, float]            # m
    centre_xy: tuple[float, float]          # UR3 painter frame
    thickness: float                        # m

@dataclass(frozen=True)
class CanvasConfig:            # configs/canvas.json
    arm: Literal["right"]
    pen_yaw: float             # rad, about world z
    canvas_map: CanvasMap
    paper: PaperPlacement
    @staticmethod
    def load(path: Path) -> "CanvasConfig": ...
    def save(self, path: Path) -> None: ...
```

UR3 scene (`ur3_draw/scene/`):

```python
@dataclass(frozen=True)
class WorkcellLayout:          # subset of assets/workcell/real_20261103.json
    arm_mjcf: Path
    finger_lookup: Path
    left: MountLayout          # pos, yaw, wrist_camera_yaw
    right: MountLayout
    mount_plate: tuple[float, float, float]
    table: TableLayout         # centre_xy, size, top_z, rgba
    cam_high: CameraLayout     # lens, look_at, fovy_deg, resolution, post_size
    backdrop: BackdropLayout   # centre, size, rgba
    home_left: np.ndarray      # (6,) teleoperation home
    home_right: np.ndarray     # (6,)
    @staticmethod
    def load(path: Path) -> "WorkcellLayout": ...

class WorkcellSpecBuilder:     # same elements and parameters as ur3_cloth/workcell_spec.py
    def __init__(self, layout: WorkcellLayout) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...  # table, plates, arms "left/" "right/", wrist camera yaw, cam_high + D435i, backdrop

class PenSpecBuilder:
    def __init__(self, arm: str, pen: PenConfig) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...  # visual cylinder + site "<arm>/pen_tip" under "<arm>/gripper/base_mount", no collision

class SheetSpecBuilder:
    def __init__(self, canvas: CanvasConfig, base_world: np.ndarray, capacity: int) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...  # paper box; ink geoms "ink_<i>", contype 0, alpha 0, below the table

@dataclass(frozen=True)
class ArmIndex:
    qpos_adr: np.ndarray       # (6,)
    dof_adr: np.ndarray        # (6,)
    actuator_ids: np.ndarray   # (6,)
    gripper_actuator_id: int
    gripper_qpos_adr: int      # left_main_joint
    pinch_site_id: int
    pen_tip_site_id: int       # -1 on the parked arm
    base_body_id: int
    wrist_1_body_id: int
    geom_ids: np.ndarray       # collision geoms of the arm and gripper

@dataclass(frozen=True)
class ArmScene:
    model: mujoco.MjModel
    left: ArmIndex
    right: ArmIndex
    gripper_pen_ctrl: float    # closure whose finger gap equals the pen diameter (finger_lookup.npz)

@dataclass(frozen=True)
class DrawingScene:
    arm_scene: ArmScene
    ink_geom_ids: np.ndarray   # (capacity,)
    canvas: CanvasConfig

class SceneFactory:
    def __init__(self, layout: WorkcellLayout, pen: PenConfig, base_scene: Path) -> None: ...
    def workcell_scene(self) -> mujoco.MjModel: ...    # base + workcell, for the comparison with ur3_cloth_sim
    def arm_scene(self) -> ArmScene: ...               # base + workcell + pen
    def drawing_scene(self, canvas: CanvasConfig, ink_capacity: int) -> DrawingScene: ...  # arm scene + paper + ink pool; gravcomp 1 on all arm and gripper bodies
```

UR3 kinematics (`ur3_draw/kinematics/`):

```python
@dataclass(frozen=True)
class PainterFrame:
    origin_world: np.ndarray   # (3,) drawing-arm base position; axes = world axes
    def to_world(self, p: np.ndarray) -> np.ndarray: ...
    def to_painter(self, p: np.ndarray) -> np.ndarray: ...

@dataclass(frozen=True)
class IKResult:
    q: np.ndarray              # (6,)
    converged: bool
    pos_err: float
    rot_err: float

class PenIK:                   # damped least squares on the pen-tip site; owns a scratch MjData
    def __init__(self, scene: ArmScene, iterations: int, tol_pos: float, tol_rot: float, damping: float, max_step: float) -> None: ...
    @staticmethod
    def pen_down_quat(yaw: float) -> np.ndarray: ...   # site z -> world -z, site y -> (cos yaw, sin yaw, 0)
    def solve(self, target_world: np.ndarray, quat: np.ndarray, q_init: np.ndarray) -> IKResult: ...
    def solve_from_seeds(self, target_world: np.ndarray, quat: np.ndarray) -> IKResult: ...  # right-arm seeds of ur3_cloth/arm_branch.py; branch-checked
    def on_branch(self, q: np.ndarray) -> bool: ...    # elbow in (0.05, 3.1) and upper arm on the inner side

@dataclass(frozen=True)
class RigLimits:
    joint_speed: float = 2.5          # rad/s
    tip_speed: float = 0.5            # m/s
    elbow_min_deg: float = 15.0
    elbow_band_deg: float = 5.0
    wrist_axis_min: float = 0.05      # m, wrist_1_link origin from the base z axis
    wrist_axis_band: float = 0.02

@dataclass(frozen=True)
class LimitReport:
    steps: int
    max_joint_speed: float
    joint_speed_violations: int
    max_tip_speed: float
    tip_speed_violations: int
    min_elbow_deg: float
    elbow_below_min: int
    elbow_in_band: int
    min_wrist_axis: float
    wrist_axis_below_min: int
    wrist_axis_in_band: int

class LimitMonitor:
    def __init__(self, scene: ArmScene, limits: RigLimits) -> None: ...
    def within_boundary(self, q: np.ndarray) -> bool: ...  # elbow >= min + band and wrist axis >= min + band
    def measure(self, q: np.ndarray, tip_world: np.ndarray, dt: float) -> LimitReport: ...  # q (T, 6), tip (T, 3)

@dataclass(frozen=True)
class ScanGrid:
    x: np.ndarray              # painter frame, m
    y: np.ndarray
    z_draw: float              # paper top, painter frame
    z_lift: float              # paper top + 0.09 * s_max, s_max = 0.5
    z_ramp: float              # paper top + 0.23 * s_max, top of the painter-libero-single-v6 end ramp
    yaws: np.ndarray           # rad

@dataclass(frozen=True)
class ReachabilityMap:
    grid: ScanGrid
    ok: np.ndarray             # (n_yaw, n_x, n_y) bool: all three heights converge, on branch, within boundary, no arm contacts
    elbow_margin: np.ndarray   # (n_yaw, n_x, n_y) deg, minimum over the three heights
    wrist_margin: np.ndarray   # (n_yaw, n_x, n_y) m

class ReachabilityScan:
    def __init__(self, scene: ArmScene, ik: PenIK, monitor: LimitMonitor, frame: PainterFrame, left_q: np.ndarray) -> None: ...
    def run(self, grid: ScanGrid) -> ReachabilityMap: ...

@dataclass(frozen=True)
class BurgerRegion:            # configs/burger_region.json
    xy_min: tuple[float, float]  # BURGER painter frame: minimum over sources of each source's p0.5 of pen-down targets
    xy_max: tuple[float, float]  # maximum over sources of each source's p99.5
    sources: tuple[str, ...]     # "svg_samples", "painter-libero-single-v6"
    episodes: int                # sequences behind the region, all sources

class CanvasFit:
    def __init__(self, reach: ReachabilityMap, cam_high: CameraLayout, frame: PainterFrame, limits: RigLimits) -> None: ...
    def yaw_fits(self, region: BurgerRegion, paper_top_z: float) -> tuple[YawFit, ...]: ...  # best fit per scan yaw
    def fit(self, region: BurgerRegion, paper_top_z: float, pen_yaw: float) -> CanvasConfig: ...
    # at pen_yaw: largest s (then largest minimum margin) such that the mapped region lies in ok cells and its corners
    # project inside cam_high; paper = smallest ISO A5-A2 sheet holding the region plus 1 cm. Raises when pen_yaw is
    # not tied with the best yaw's fit.
```

UR3 runtime (`ur3_draw/runtime/`):

```python
class CameraRenderer:          # one mujoco.Renderer per (camera, height, width)
    def __init__(self, model: mujoco.MjModel, sizes: dict[str, tuple[int, int]]) -> None: ...
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray: ...  # (H, W, 3) uint8, top-down rows
    def close(self) -> None: ...  # releases the EGL contexts

class InkPool:                 # owns ink count, positions and the dot geoms' pose and alpha
    def __init__(self, model: mujoco.MjModel, geom_ids: np.ndarray, canvas: CanvasConfig, frame: PainterFrame) -> None: ...
    def reset(self) -> None: ...
    def update(self, tip_world: np.ndarray) -> bool: ...  # place one dot when tip z < paper top + 0.015 s; raises when full
    def count(self) -> int: ...
    def positions_world(self) -> np.ndarray: ...          # (N, 3)

@dataclass(frozen=True)
class StepObservation:
    cam_high: np.ndarray       # (H, W, 3) uint8
    wrist: np.ndarray          # (h, w, 3) uint8
    eef_pos: np.ndarray        # (3,) world, drawing arm's pinch site
    eef_quat_wxyz: np.ndarray  # (4,)
    pen_tip_world: np.ndarray  # (3,)
    joint_state: np.ndarray    # (14,) real dataset layout
    ink_count: int

class UR3DrawingEnv:           # owns MjData of the drawing scene
    def __init__(self, scene: DrawingScene, renderer: CameraRenderer, ink: InkPool, substeps: int, left_home: np.ndarray) -> None: ...  # left_home = WorkcellLayout.home_left
    def reset(self, q_right: np.ndarray) -> None: ...       # left arm at home, grippers at the pen closure, ink cleared
    def step(self, q_target_right: np.ndarray) -> None: ...  # ctrl, substeps, then InkPool.update
    def observe(self) -> StepObservation: ...
    def arm_contacts(self) -> int: ...                       # contacts of right-arm geoms with table or left arm
    def command(self, q_target_right: np.ndarray) -> np.ndarray: ...  # (14,) action: left home, gripper command c, right targets

@dataclass(frozen=True)
class EpisodeMetrics:
    tip_error_mean: float
    tip_error_p95: float
    tip_error_max: float
    tip_error_pen_down_mean: float
    ik_nonconverged: int
    contact_steps: int
    limits: LimitReport
    ink_count: int
    ink_coverage: float        # BURGER definition, radius 8 mm * s

class EpisodeRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig, frame: PainterFrame, ink: InkPool) -> None: ...
    def run(self, sequence: TargetSequence, index: int) -> tuple[canonical.Episode, EpisodeMetrics]: ...

class UR3CanonicalOutput:
    def __init__(self, path: Path, language: str, backend_config: UR3BackendConfig) -> None: ...  # wraps burger.data.canonical.CanonicalWriter
    def add(self, episode: canonical.Episode) -> None: ...
    def close(self) -> dict[str, int]: ...  # validate_file(require_painter=True) result: num_episodes, total_steps
```

`UR3BackendConfig` is a dataclass holding the layout path and SHA-256, the pen and canvas configs, the MuJoCo
version, substeps, image sizes and the IK settings. It is serialised into the canonical `backend_config` attribute.

Drawing metrics (`draw_metrics/ink_metrics.py`):

```python
class InkMetrics:
    @staticmethod
    def coverage(target_xy: np.ndarray, ink_xy: np.ndarray, radius: float) -> float: ...  # fraction of targets with ink within radius
    @staticmethod
    def chamfer(a_xy: np.ndarray, b_xy: np.ndarray) -> float: ...  # symmetric mean nearest-neighbour distance, m
```

## Inputs

- SVG files (`data/burger_hf/svg_samples/single/<category>/*.svg`) and a language string per run.
- Published LeRobot directories under `data/burger_hf/`.
- `assets/workcell/real_20261103.json`, `configs/pen.json`, `configs/canvas.json`, `configs/burger_region.json`.

## Outputs

- BURGER runs: `data/generated/burger/<backend>/svg_samples/<backend>/svg_samples.canonical.h5` and LeRobot export
  (BURGER's output layout).
- UR3 runs: `data/generated/ur3/<run>/<name>.canonical.h5` and `data/generated/ur3/<run>/lerobot/<name>/`.
- UR3 canonical episode content:

  | Key | Content |
  |---|---|
  | `obs/agentview_rgb` | `cam_high` |
  | `obs/eye_in_hand_rgb` | right `wrist_cam` |
  | `obs/eef_pos`, `obs/eef_quat_wxyz` | right pinch site |
  | `obs/pen_tip_world`, `obs/pen_tip_painter` | pen-tip site |
  | `obs/ink_count` | dots placed so far |
  | `obs/ur3_joint_state` | (T, 14), real dataset layout |
  | `actions` | (T, 14), joint position targets and gripper commands c, same layout |
  | `arrays/targets_world` | (T, 3) |
  | `arrays/waypoints_painter` | (T, 3), UR3 painter frame |
  | `arrays/burger_targets_painter` | (T, 3), the input sequence |
  | `arrays/ink_dots_xyz` | (N, 3), world |
  | attributes | source, `svg_index`, `EpisodeMetrics` fields, canvas map |

  `DatasetInfo`: backend `ur3_mujoco`, robot `ur3_ag105145_pen`, control_freq 20, action_space
  `{type: ur3_bimanual_joint_position, dim: 14}`. The UR3 joints use their own key because `obs/joint_pos` must be
  (T, 7).
- Measurement tables and figures recorded in `docs/burger_reproduction.md`, `docs/ur3_scene.md`,
  `docs/ur3_kinematics.md`, `docs/ur3_generator.md`. Large raw outputs go to `runs/<phase>/`.

## State Changes

- `UR3DrawingEnv.reset`: sets right-arm qpos to the given q, left arm to home, both grippers to `gripper_pen_ctrl`,
  zero velocities, `InkPool.reset`, `mj_forward`.
- `UR3DrawingEnv.step`: writes the right arm's 6 actuator controls, runs the substeps, calls `InkPool.update` with
  the post-step pen tip, then `mj_kinematics` so the new dot is visible.
- `InkPool.update`: when the tip is below the threshold, moves geom `ink_<count>` to (tip x, tip y, paper top +
  thickness / 2), sets its alpha to 1, increments the count.
- `EpisodeRunner.run`: the warm start begins at `PenIK.solve_from_seeds(first target)` and becomes each step's
  solution.

# Flow

## Main Flow

BURGER reproduction:

1. `scripts/setup_burger.sh` clones BURGER at the pinned commit and runs BURGER's `setup_cpu.sh`,
   `setup_export.sh`, `setup_maniskill.sh` and `setup_libero.sh`, then `verify_backend.sh` for maniskill and libero.
2. `scripts/download_burger_data.sh` downloads anonymously and checks SHA-256 where the dataset ships checksums:
   - all of `svg_samples/`;
   - `painter-real/real_10class_100/` (meta and data);
   - for the 10 categories listed in `real_10class_100/meta/tasks.jsonl`: `painter-libero-single-v6/<category>/`
     (meta and data) and the `maniskill/single` shards.
3. `scripts/profile_published.py` → `PublishedDatasetReader.load` → `TargetSequenceFactory.from_published` (layout
   from `PublishedActionLayout.for_collection`) → `EpisodeProfiler.profile`, and `TargetSequenceFactory.from_svg`
   on the 132 SVG samples. It writes the per-collection table and `configs/burger_region.json` from the sequences
   the UR3 generator draws: the SVG samples (Phase 6) and the `painter-libero-single-v6` episodes of the 10
   categories (Phase 7). The 7-D real actions are profiled per dimension.
4. `scripts/regenerate_svg_samples.sh` links the 132 SVGs into one flat directory and runs `burger generate` once
   per backend (maniskill, libero). `scripts/profile_regenerated.py` reads the canonical files
   (`burger.data.canonical.iter_episodes`), profiles `arrays/targets_world` in the painter frame, and compares each
   category with its published distribution.

UR3:

1. `SceneFactory(WorkcellLayout.load(...), PenConfig.load(configs/pen.json), scenes/drawing_base.xml)`.
2. Scan: `ArmScene` → `PenIK`, `LimitMonitor` → `ReachabilityScan.run(ScanGrid)` → `ReachabilityMap` →
   `CanvasFit.fit(BurgerRegion, paper_top_z, pen_yaw)` → `CanvasConfig.save(configs/canvas.json)`.
3. Generation (`scripts/generate_ur3.py`, N worker processes over disjoint sequence indices):
   - `SceneFactory.drawing_scene(CanvasConfig.load(...), capacity)` → `UR3DrawingEnv`.
   - Per `TargetSequence`, `EpisodeRunner.run`:
     1. `CanvasMap.to_ur3(targets)` → `PainterFrame.to_world` → `targets_world`.
     2. `PenIK.solve_from_seeds(targets_world[0])`, then `UR3DrawingEnv.reset(q0)`.
     3. For t in 0..T−1: `observe()` → record; `PenIK.solve(targets_world[t], pen_down_quat(ψ), q_prev)` →
        `step(q)` → tip error against `targets_world[t]`.
     4. `LimitMonitor.measure`, then `InkMetrics.coverage` on pen-down targets.
   - The resulting `canonical.Episode` goes to `UR3CanonicalOutput.add`.
   - Parts are merged with `burger.data.canonical.merge_parts(order_key="svg_index")`, then validated.
4. Export: `third_party/BURGER/.venv-lerobot-export/bin/python -m burger.data.exporters.export` on the canonical
   file with format `lerobot`.
5. Comparison (`scripts/compare_ink.py`): for each SVG, UR3 `ink_dots_xyz` → `PainterFrame.to_painter` →
   `CanvasMap.to_burger`, then `InkMetrics.chamfer` against the ManiSkill run's ink for the same SVG and against
   the pen-down targets.

# Code Mapping

## Modules

| Module | Files |
|---|---|
| Project base | `.gitignore`, `pyproject.toml`, `scripts/setup_burger.sh` |
| Published-data access | `burger_repro/__init__.py`, `published_dataset.py`, `target_sequence.py`, `episode_profile.py` |
| Workcell assets | `assets/ur3/`, `assets/dh_ag105/`, `assets/realsense_d435i/`, `assets/workcell/real_20261103.json`, `assets/PROVENANCE.md`, `scenes/drawing_base.xml` |
| Configuration | `ur3_draw/config/__init__.py`, `pen_config.py`, `canvas_config.py`; `configs/pen.json`, `configs/canvas.json`, `configs/burger_region.json` |
| UR3 scene | `ur3_draw/scene/__init__.py`, `workcell_layout.py`, `workcell_spec.py`, `pen_spec.py`, `sheet_spec.py`, `arm_index.py`, `scene_factory.py` |
| UR3 kinematics | `ur3_draw/kinematics/__init__.py`, `painter_frame.py`, `pen_ik.py`, `rig_limits.py`, `reachability.py`, `canvas_fit.py` |
| UR3 runtime | `ur3_draw/runtime/__init__.py`, `camera_renderer.py`, `ink_pool.py`, `drawing_env.py`, `episode_runner.py`, `canonical_output.py` |
| Drawing metrics | `draw_metrics/__init__.py`, `ink_metrics.py` |
| Entry points | `scripts/download_burger_data.sh`, `profile_published.py`, `regenerate_svg_samples.sh`, `profile_regenerated.py`, `reference_render_ur3_cloth.py`, `check_scene.py`, `scan_reachability.py`, `generate_ur3.py`, `compare_ink.py`, `generate_ur3_batch.sh` |

`scenes/drawing_base.xml` is a copy of `ur3_cloth_sim/scenes/pick_place.xml`. `scripts/reference_render_ur3_cloth.py`
runs with `~/workspace/ur3_cloth_sim/.venv/bin/python` and imports `ur3_cloth.workcell_spec` read-only.
It writes only under this repository's `runs/`.

## Interfaces

| Interface | File |
|---|---|
| `PublishedEpisode`, `PublishedDatasetReader` | `burger_repro/published_dataset.py` |
| `PublishedActionLayout`, `TargetSource`, `TargetSequence`, `SvgWaypointSettings`, `TargetSequenceFactory` | `burger_repro/target_sequence.py` |
| `EpisodeProfile`, `EpisodeProfiler` | `burger_repro/episode_profile.py` |
| `PenConfig` | `ur3_draw/config/pen_config.py` |
| `CanvasMap`, `PaperPlacement`, `CanvasConfig` | `ur3_draw/config/canvas_config.py` |
| `WorkcellLayout`, `MountLayout`, `TableLayout`, `CameraLayout`, `BackdropLayout` | `ur3_draw/scene/workcell_layout.py` |
| `WorkcellSpecBuilder` | `ur3_draw/scene/workcell_spec.py` |
| `PenSpecBuilder` | `ur3_draw/scene/pen_spec.py` |
| `SheetSpecBuilder` | `ur3_draw/scene/sheet_spec.py` |
| `ArmIndex`, `build_arm_index` | `ur3_draw/scene/arm_index.py` |
| `ArmScene`, `DrawingScene`, `SceneFactory` | `ur3_draw/scene/scene_factory.py` |
| `PainterFrame` | `ur3_draw/kinematics/painter_frame.py` |
| `IKResult`, `PenIK` | `ur3_draw/kinematics/pen_ik.py` |
| `RigLimits`, `LimitReport`, `LimitMonitor` | `ur3_draw/kinematics/rig_limits.py` |
| `ScanGrid`, `ReachabilityMap`, `ReachabilityScan` | `ur3_draw/kinematics/reachability.py` |
| `BurgerRegion`, `CanvasFit` | `ur3_draw/kinematics/canvas_fit.py` |
| `CameraRenderer` | `ur3_draw/runtime/camera_renderer.py` |
| `InkPool` | `ur3_draw/runtime/ink_pool.py` |
| `StepObservation`, `UR3DrawingEnv` | `ur3_draw/runtime/drawing_env.py` |
| `EpisodeMetrics`, `EpisodeRunner` | `ur3_draw/runtime/episode_runner.py` |
| `UR3BackendConfig`, `UR3CanonicalOutput` | `ur3_draw/runtime/canonical_output.py` |
| `InkMetrics` | `draw_metrics/ink_metrics.py` |

## State

| State | Owner file |
|---|---|
| BURGER commit pin | `scripts/setup_burger.sh` |
| Download selection | `scripts/download_burger_data.sh` |
| BURGER drawing region | `configs/burger_region.json` (written by `scripts/profile_published.py`) |
| Copied-asset hashes | `assets/PROVENANCE.md` |
| Pen geometry | `configs/pen.json` |
| Canvas placement | `configs/canvas.json` (written by `scripts/scan_reachability.py`) |
| Physics state | `ur3_draw/runtime/drawing_env.py` (`UR3DrawingEnv`) |
| Ink state | `ur3_draw/runtime/ink_pool.py` (`InkPool`) |
| IK warm start | `ur3_draw/runtime/episode_runner.py` (`EpisodeRunner`) |

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

Repository under git with the project environment, and BURGER installed at the pinned commit with its ManiSkill,
LIBERO and export environments verified.

### Files

- `.gitignore` (`.venv/`, `third_party/`, `data/`, `runs/`, `__pycache__/`)
- `pyproject.toml`: packages `burger_repro`, `ur3_draw`, `draw_metrics`; Python 3.12. Dependencies: numpy, h5py,
  scipy, pillow, svgpathtools, pyarrow, huggingface_hub, mujoco 3.17.0, and `burger` as an editable path source at
  `third_party/BURGER`.
- `scripts/setup_burger.sh`
- `docs/burger_reproduction.md` (environment section)

### Structures

The project `.venv` and BURGER's `.venv-maniskill`, `.venv-libero`, `.venv-lerobot-export`.

### Affected Modules

Project base, BURGER upstream.

### Dependencies

None. The first commit needs the repository-local git identity (`PROJECT.md` → Credentials).

### Observation

- Output of `verify_backend.sh maniskill` and `verify_backend.sh libero`.
- Installed versions (`uv pip freeze` per venv).
- `import burger.pipeline.svg_trajectory, burger.data.canonical, mujoco` in `.venv`, with the versions printed.
- GPU memory peak during the ManiSkill verification (`nvidia-smi` sampled at 1 s).

## Phase 2

Phase Status: completed

Round: 2

### Goal

Selected published data downloaded and checked; published episodes read as target sequences and profiled; BURGER's
drawing region measured.

### Files

- `scripts/download_burger_data.sh`
- `burger_repro/__init__.py`, `published_dataset.py`, `target_sequence.py`, `episode_profile.py`
- `scripts/profile_published.py`
- `configs/burger_region.json`
- `docs/burger_reproduction.md` (published-data section)

### Structures

`PublishedEpisode`, `PublishedDatasetReader`, `PublishedActionLayout`, `TargetSource`, `TargetSequence`,
`SvgWaypointSettings`, `TargetSequenceFactory`, `EpisodeProfile`, `EpisodeProfiler`.

### Affected Modules

Published-data access, entry points.

### Dependencies

Phase 1.

### Observation

- Checksum results and downloaded bytes per collection.
- Features and shapes of each downloaded collection, read from `meta/info.json`.
- Per-collection profile table, with p5 / p50 / p95 per category for each `EpisodeProfile` field.
- Action layouts over every downloaded episode:
  - `painter-libero-single-v6`: episodes with dims 3–6 constant at (π, 0, 0, 1) and the end flag (dim 7) on exactly
    the last 5 steps;
  - `maniskill/single`: episodes with the six-row terminal pattern, episodes without it, and the hold row's z.
- The 10 categories of `real_10class_100` and their presence in `maniskill/single` and `painter-libero-single-v6`.
- The 7-D real actions: per-dimension range, and their relation to the state's pen-tip position.
- `configs/burger_region.json` values, each source's p0.5 / p99.5, and the sequence count behind them.
- `TargetSequenceFactory.from_svg` on the 132 SVG samples: step count and z levels, compared with the published
  per-category distribution.

## Phase 3

Phase Status: completed

Round: 3

### Goal

The 132 SVG samples regenerated on the ManiSkill and LIBERO backends and compared with the published episodes.

### Files

- `scripts/regenerate_svg_samples.sh`
- `scripts/profile_regenerated.py`
- `docs/burger_reproduction.md` (regeneration section)

### Structures

None new. Uses `EpisodeProfiler` on canonical `arrays/targets_world` converted to the painter frame.

### Affected Modules

Entry points.

### Dependencies

Phase 1 (backends), Phase 2 (`EpisodeProfiler`, published profiles).

### Observation

- `generation_summary.json` per backend: wall time, steps/s.
- GPU memory peak.
- `validate_file` result.
- Per category: regenerated step count against the published p5 / p50 / p95; z levels; ink count; tip error
  mean / p95 from the episode attributes. Published `maniskill/single` profiles use the trimmed sequences; BURGER at
  the pinned commit uses the corrected ManiSkill collector: its episodes end with one hold row in the robot-base frame
  and no raise rows.
- Rendered first and last frames of 5 categories per backend, as PNG.

## Phase 4

Phase Status: completed

Round: 2

### Goal

UR3 assets copied with provenance; the arm scene (workcell plus pen) built in this repository and matched against
`ur3_cloth_sim`.

### Files

- `assets/ur3/` (`ur3_ag105.xml`, `meshes/`, `LICENSE`)
- `assets/dh_ag105/` (`ag105.xml`, `meshes/`, `finger_lookup.npz`, `PROVENANCE.txt`)
- `assets/realsense_d435i/`
- `assets/workcell/real_20261103.json`
- `assets/PROVENANCE.md`
- `scenes/drawing_base.xml`
- `configs/pen.json`
- `ur3_draw/__init__.py`, `ur3_draw/config/__init__.py`, `ur3_draw/config/pen_config.py`
- `ur3_draw/scene/__init__.py`, `workcell_layout.py`, `workcell_spec.py`, `pen_spec.py`, `arm_index.py`,
  `scene_factory.py` (`workcell_scene`, `arm_scene`)
- `scripts/reference_render_ur3_cloth.py`, `scripts/check_scene.py`
- `docs/ur3_scene.md`

### Structures

`PenConfig`, `WorkcellLayout` and its parts, `WorkcellSpecBuilder`, `PenSpecBuilder`, `ArmIndex`, `ArmScene`,
`SceneFactory`.

### Affected Modules

Workcell assets, configuration, UR3 scene, entry points.

### Dependencies

Phase 1.

### Observation

- SHA-256 of every copied file, against its source.
- Forward kinematics: maximum body-position difference over same-named bodies between `workcell_scene()` and the
  `ur3_cloth_sim` reference. Joint sets: teleoperation home, `reference_pose`, and 20 random configurations
  (seed 0).
- `cam_high` render at teleoperation home: mean and maximum absolute pixel difference against the reference, and
  the fraction of differing pixels.
- Pen-tip site offset from the pinch site in the pinch frame.
- `gripper_pen_ctrl` and the measured finger gap after 1 s of settling.
- Model sizes (nbody, ngeom, nq, timestep).

## Phase 5

Phase Status: completed

Round: 3

### Goal

Pen-tip IK, rig-boundary monitor, reachability maps over yaw, and the fitted canvas in `configs/canvas.json`.

### Files

- `ur3_draw/config/__init__.py`, `ur3_draw/config/canvas_config.py`
- `ur3_draw/kinematics/__init__.py`, `painter_frame.py`, `pen_ik.py`, `rig_limits.py`, `reachability.py`,
  `canvas_fit.py`
- `scripts/scan_reachability.py`
- `configs/canvas.json`
- `docs/ur3_kinematics.md`

### Structures

`CanvasMap`, `PaperPlacement`, `CanvasConfig`, `PainterFrame`, `IKResult`, `PenIK`, `RigLimits`, `LimitReport`,
`LimitMonitor`, `ScanGrid`, `ReachabilityMap`, `ReachabilityScan`, `BurgerRegion`, `CanvasFit`.

Scan grid:
- painter-frame x from 0.03 m (table edge) to 0.55 m and y from −0.55 m to 0.55 m, in 0.01 m steps;
- 24 yaws in 15° steps;
- heights: paper top, and paper top + 0.045 m.

### Affected Modules

Configuration, UR3 kinematics, entry points.

### Dependencies

Phase 4 (`ArmScene`), Phase 2 (`configs/burger_region.json`).

### Observation

- Per yaw: number of ok cells and maps as PNG (ok, elbow margin, wrist-axis margin).
- IK convergence rate and time per solve.
- Fitted yaw, scale, centre and paper size; minimum margins inside the fitted region.
- `cam_high` render of the arm scene at the region centre, with the region outline drawn.
- Stop rule: if the fitted scale is below 0.2 (drawings under about 9 cm), the phase is blocked. The plan then
  returns to `plan` for a different canvas placement or yaw-free IK.

## Phase 6

Phase Status: completed

Round: 5

### Goal

UR3 drawing generator producing validated canonical files and LeRobot exports, measured on the 132 SVG samples
against the ManiSkill run.

### Files

- `ur3_draw/scene/__init__.py`, `ur3_draw/scene/sheet_spec.py`
- `ur3_draw/scene/scene_factory.py` (`drawing_scene`)
- `ur3_draw/runtime/__init__.py`, `camera_renderer.py`, `ink_pool.py`, `drawing_env.py`, `episode_runner.py`,
  `canonical_output.py`
- `draw_metrics/__init__.py`, `ink_metrics.py`
- `scripts/generate_ur3.py`, `scripts/compare_ink.py`
- `docs/ur3_generator.md`

### Structures

`SheetSpecBuilder`, `DrawingScene`, `CameraRenderer`, `InkPool`, `StepObservation`, `UR3DrawingEnv`,
`EpisodeMetrics`, `EpisodeRunner`, `UR3BackendConfig`, `UR3CanonicalOutput`, `InkMetrics`.

### Affected Modules

UR3 scene, UR3 runtime, drawing metrics, entry points.

### Dependencies

Phase 8 (canvas), Phase 5 (IK, monitor), Phase 3 (ManiSkill canonical of the SVG samples), Phase 2 (`TargetSequenceFactory`).

### Observation

- `validate_file(require_painter=True)` result.
- Hold at teleoperation home in the drawing scene: maximum joint error and pen-tip displacement after 1 s.
- LeRobot export readback: episodes, frames, feature names and shapes.
- Per-episode table for the 132 SVGs: `EpisodeMetrics` fields, Chamfer to ManiSkill ink, Chamfer to the pen-down
  targets (BURGER frame, mm).
- Bytes per episode on disk; steps/s per worker; peak RSS and GPU memory per worker.
- Frames of `cam_high` and the wrist camera at 5 time points for 3 categories, as PNG.

## Phase 7

Phase Status: completed

Round: 6

### Goal

UR3 dataset of the 10 `real_10class_100` categories × 100 episodes, retargeted from `painter-libero-single-v6`.

### Files

- `scripts/generate_ur3_batch.sh`
- `docs/ur3_generator.md` (batch section)

### Structures

None new.

### Affected Modules

Entry points.

### Dependencies

Phase 6, Phase 2 (downloaded `painter-libero-single-v6` categories).

### Observation

- Projected size (Phase 6 bytes per episode × 1000), recorded before the batch starts. Stop rule: the batch runs
  only if the projection is below 150 GB; otherwise the phase is blocked and the plan returns to `plan`.
- Per category: episodes written; episodes with IK non-convergence or boundary violations; tip error p95; coverage;
  Chamfer to the targets; disk size.
- LeRobot export summary and total wall time.

## Phase 8

Phase Status: completed

Round: 4

### Goal

Canvas refit with the end-ramp height in the scan and ψ = 90°; `configs/canvas.json` rewritten.

### Files

- `ur3_draw/kinematics/reachability.py` (`ScanGrid.z_ramp`, three heights)
- `ur3_draw/kinematics/canvas_fit.py` (`fit(..., pen_yaw)`)
- `scripts/scan_reachability.py`
- `configs/canvas.json`
- `docs/ur3_kinematics.md`

### Structures

`ScanGrid.z_ramp`; `CanvasFit.fit` with `pen_yaw`.

### Affected Modules

UR3 kinematics, configuration, entry points.

### Dependencies

Phase 5.

### Observation

- Per yaw: ok cells over the three heights.
- Fit at ψ = 90°: scale, centre, paper, minimum margins, the best yaw's score and whether ψ = 90° is tied with it.
- Warm-started IK and `LimitMonitor` over the 1,242 sequences of `configs/burger_region.json`: non-converged steps,
  minimum elbow bend, steps below and inside the elbow band, maximum joint and tip speeds, the wrist_3 range.
- `cam_high` render with the region and paper outlines, and the `right/wrist_cam` render at the region centre.

Rounds: Phase 1 → Phases 2 and 4 → Phases 3 and 5 → Phase 8 → Phase 6 → Phase 7. Phases 2 and 4, and Phases 3 and 5,
modify disjoint files and can run through `parallelize`.
