# UR3 Kinematics

The package `ur3_draw.kinematics` holds the kinematics of the right (drawing) arm of the UR3 scene: the painter frame,
pen-tip inverse kinematics at a fixed pen-down orientation, the real-rig boundary and speed monitor, the reachability
scan, and the fit of BURGER's drawing region onto the reachable area. The fit writes `configs/canvas.json`, the
canvas placement read through `ur3_draw.config.CanvasConfig`. The scene itself is described in `docs/ur3_scene.md`.

## Frames and canvas

### Painter frame

The UR3 painter frame has its origin at the right arm's base position, (−0.3, −0.36, 0.781) m in the workcell frame,
and the world axes. `PainterFrame.to_world` and `.to_painter` add and subtract the origin, so the translation between
`pen_tip_world` and `pen_tip_painter` is the same at every step. The origin equals the world position of body
`right/base` in the arm scene.

The paper is a box 0.5 mm thick (`PAPER_THICKNESS`) on the table top (z = 0.75 m). Its top is at world z = 0.7505 m,
painter z = −0.0305 m.

### Canvas map

`CanvasMap` maps BURGER's painter frame to the UR3 painter frame with a uniform scale s:

- xy: c_u + s (xy − c_b), where c_b is the centre of BURGER's drawing region and c_u the fitted UR3 centre;
- z: paper_top_z + s (z − 0.02), scaled about BURGER's canvas top (z = 0.02 m, `BURGER_CANVAS_TOP_Z`).

`to_burger` is the inverse.

### `configs/canvas.json`

Written by `scripts/scan_reachability.py` through `CanvasConfig.save`; `CanvasConfig.load` requires exactly the keys
below and `arm` = "right". The saved file reloads to an equal `CanvasConfig`.

| Key | Value |
|---|---|
| `arm` | `right` |
| `pen_yaw` | 0.0 rad: the pen-tip site y axis (finger closing axis) along world +x |
| `canvas_map.scale` | 0.5 |
| `canvas_map.burger_centre_xy` | (0.510892, 0.000320) m, BURGER painter frame |
| `canvas_map.ur3_centre_xy` | (0.335, 0.0) m, UR3 painter frame; world (0.035, −0.36) |
| `canvas_map.paper_top_z` | −0.0305 m, UR3 painter frame |
| `paper.size_xy` | (0.297, 0.21) m: A4, long side along x |
| `paper.centre_xy` | (0.335, 0.0) m |
| `paper.thickness` | 0.0005 m |

At this map BURGER's lift height (z = 0.11 m) lands 0.045 m above the paper top (painter z = 0.0145 m), and the top of
the `painter-libero-single-v6` end ramp (z = 0.25 m) 0.115 m above it (painter z = 0.0845 m, world z = 0.8655 m).

## Pen-tip IK (`PenIK`)

- Target: the pen-tip site `right/pen_tip` at a world position with the orientation `pen_down_quat(yaw)`: site z
  along world −z, site y along (cos yaw, sin yaw, 0).
- `solve(target, quat, q_init)`: damped least squares with stacked position and orientation error, as
  `ur3_cloth_sim/ur3_cloth/arm_ik.py`. Per iteration dq = Jᵀ (J Jᵀ + λ I)⁻¹ e, the step norm capped at `max_step`,
  limited joints clipped to their range (wrist_3 has no range). The orientation error is the rotation from the site
  frame to the target, in the world frame. Convergence: position error below `tol_pos` and orientation error below
  `tol_rot`. `pos_err` and `rot_err` belong to the returned q.
- Settings used by the scan and the measurements: 200 iterations, `tol_pos` 1e-4 m, `tol_rot` 1e-3 rad, damping
  1e-4, `max_step` 0.2 rad (the `ArmIK` defaults of `ur3_cloth_sim`).
- `on_branch(q)`: the inner-shoulder, elbow-up branch of `ur3_cloth_sim/ur3_cloth/arm_branch.py`: elbow joint in
  (0.05, 3.1) rad and the upper arm's collision geom on the +y side of the base (towards the left arm).
- `solve_from_seeds(target, quat)`: `RIGHT_SEEDS` of `arm_branch.py` (written for base yaw 0) with the shoulder pan
  turned by −base yaw; the base yaw, −π/2, is read from the model. Seeds in order:

  | Seed | shoulder_pan | shoulder_lift | elbow | wrist_1 | wrist_2 | wrist_3 |
  |---|---|---|---|---|---|---|
  | 0 | 1.5708 | −1.9 | 1.9 | −1.57 | −1.57 | 0 |
  | 1 | 2.5708 | −1.4 | 1.6 | −1.8 | −1.57 | 0 |
  | 2 | 0.5708 | −1.4 | 1.6 | −1.8 | −1.57 | 0 |
  | 3 | 1.5708 | −1.0 | 1.2 | −1.8 | −1.57 | 0 |

  It returns the first seed's solution that converges on the branch, with wrist_3 wrapped into [−π, π): the wrist_3
  servo's control range is ±6.2831 rad, and the wrapped angle is the same pose. When no seed converges on the branch,
  it returns the attempt with the smallest position error with `converged` False; `converged` of this method means
  converged on the branch.
- The pen axis is the wrist_3 axis: at the teleoperation home the pen tip is 3.0 µm from the wrist_3 axis and the pen
  axis is 2.1e-6° from it. For a vertical pen, the yaw therefore changes wrist_3 only.

## Rig limits (`RigLimits`, `LimitMonitor`)

Values of the real rig (ur3-2arm commit 67819be, as used in `ur3_cloth_sim/pick_place_sim/arm_solver.py`):

| Limit | Minimum | Band | Measured as |
|---|---|---|---|
| Elbow bend | 15° | 5° | \|elbow joint\| wrapped into [−π, π) |
| Wrist axis | 0.05 m | 0.02 m | horizontal distance of the `wrist_1_link` origin from the base origin (the base z axis is vertical) |
| Joint speed | 2.5 rad/s | — | largest \|Δq\| / dt over the six joints between consecutive steps |
| Tip speed | 0.5 m/s | — | \|Δ tip\| / dt between consecutive steps |

- `margins(q)` returns `BoundaryMargins`: elbow bend − (15° + 5°) in degrees, wrist-axis distance − (0.05 + 0.02) m.
- `within_boundary(q)`: both margins ≥ 0.
- `measure(q, tip_world, dt)` returns a `LimitReport` over a sequence: maxima and violation counts of both speeds,
  minimum elbow bend and wrist-axis distance, steps below the minimum, and steps in the band (minimum ≤ value <
  minimum + band).

## Reachability scan (`ReachabilityScan`)

Grid (`ScanGrid`): painter x 0.03 … 0.55 m (53 points; the table edge is at painter x = 0.025 m), y −0.55 … 0.55 m
(111 points), 0.01 m steps; 24 yaws, 0° … 345° in 15° steps; draw height z_draw = paper top (−0.0305 m), lift height
z_lift = paper top + 0.045 m (0.0145 m), BURGER's 0.09 m lift scaled by s_max = 0.5.

Per yaw and grid point:

1. draw height: `solve_from_seeds`;
2. lift height: `solve` warm-started from the draw solution, then `on_branch`;
3. `margins` at both heights; the stored margins are the minimum over the two heights, NaN where a height does not
   converge on the branch;
4. contacts (`mj_collision`) of the right arm's 17 collision geoms with `table_top` or the left arm's collision geoms,
   at both solutions. The left arm is at the teleoperation home; both grippers hold the pen closure:
   `left_main_joint` at `gripper_pen_ctrl` (0.861731) and the coupled finger joints from the model's joint equalities
   (±0.861731), the configuration `finger_lookup.npz` gives at that closure.

A point is ok when both heights converge on the branch, both margins are ≥ 0 at both heights, and neither solution
has such a contact.

## Canvas fit (`CanvasFit`)

The region is `configs/burger_region.json` (`BurgerRegion.load`): xy_min (0.329071, −0.166916), xy_max (0.692713,
0.167557) m in BURGER's painter frame, from the SVG samples and the `painter-libero-single-v6` episodes (1,242
sequences). Under scale s it maps to a rectangle 2s × (0.181821, 0.167237) m centred on c_u at the paper top.

- Feasibility of (yaw, s, c_u): every scan point of the grid-aligned box enclosing the mapped rectangle exists and is
  ok at that yaw; the four corners project inside the 640 × 360 `cam_high` image. The projection is a pinhole camera
  at the layout's `lens` with `CameraLayout.axes()`, vertical field of view 42.57° and square pixels
  (`CanvasFit.project`).
- Search: s from s_max = (z_lift − z_draw) / 0.09 = 0.5 down in steps of 0.01; c_u on a 1 mm grid over the scanned
  area. The largest feasible s is taken.
- Among the feasible (yaw, c_u) at that s, the score of a candidate is the minimum over its enclosing box of
  min(elbow margin / 5°, wrist-axis margin / 0.02 m), in band units. Candidates within 0.05 band units (0.25°, 1 mm)
  of the best score are tied; the smallest tied yaw index is taken, then the tied centre nearest the centroid of that
  yaw's tied centres.
- Paper: the smallest ISO sheet from A5 to A2 (portrait or landscape) holding the mapped rectangle plus 0.01 m on each
  side, centred on it; when both orientations hold it, the long side runs along the rectangle's longer side.

## Interfaces

```python
# ur3_draw/config/canvas_config.py
BURGER_CANVAS_TOP_Z: float = 0.02
CanvasMap(scale, burger_centre_xy, ur3_centre_xy, paper_top_z)
    def to_ur3(self, p: np.ndarray) -> np.ndarray: ...      # (N, 3) BURGER painter -> UR3 painter
    def to_burger(self, p: np.ndarray) -> np.ndarray: ...   # inverse
PaperPlacement(size_xy, centre_xy, thickness)
CanvasConfig(arm: Literal["right"], pen_yaw, canvas_map, paper)
    @staticmethod
    def load(path: Path) -> "CanvasConfig": ...
    def save(self, path: Path) -> None: ...

# ur3_draw/kinematics/painter_frame.py
PainterFrame(origin_world)
    def to_world(self, p: np.ndarray) -> np.ndarray: ...    # (3,) or (N, 3)
    def to_painter(self, p: np.ndarray) -> np.ndarray: ...

# ur3_draw/kinematics/pen_ik.py
IKResult(q, converged, pos_err, rot_err)
class PenIK:                   # owns a scratch MjData
    def __init__(self, scene: ArmScene, iterations: int, tol_pos: float, tol_rot: float, damping: float,
                 max_step: float) -> None: ...
    @staticmethod
    def pen_down_quat(yaw: float) -> np.ndarray: ...
    def seeds(self) -> tuple[np.ndarray, ...]: ...
    def solve(self, target_world: np.ndarray, quat: np.ndarray, q_init: np.ndarray) -> IKResult: ...
    def solve_from_seeds(self, target_world: np.ndarray, quat: np.ndarray) -> IKResult: ...
    def on_branch(self, q: np.ndarray) -> bool: ...

# ur3_draw/kinematics/rig_limits.py
RigLimits(joint_speed=2.5, tip_speed=0.5, elbow_min_deg=15.0, elbow_band_deg=5.0, wrist_axis_min=0.05,
          wrist_axis_band=0.02)
BoundaryMargins(elbow_deg, wrist_axis)
LimitReport(steps, max_joint_speed, joint_speed_violations, max_tip_speed, tip_speed_violations, min_elbow_deg,
            elbow_below_min, elbow_in_band, min_wrist_axis, wrist_axis_below_min, wrist_axis_in_band)
class LimitMonitor:            # owns a scratch MjData
    def __init__(self, scene: ArmScene, limits: RigLimits) -> None: ...
    def elbow_bend_deg(self, q: np.ndarray) -> float: ...
    def wrist_axis(self, q: np.ndarray) -> float: ...
    def margins(self, q: np.ndarray) -> BoundaryMargins: ...
    def within_boundary(self, q: np.ndarray) -> bool: ...
    def measure(self, q: np.ndarray, tip_world: np.ndarray, dt: float) -> LimitReport: ...  # (T, 6), (T, 3)

# ur3_draw/kinematics/reachability.py
ScanGrid(x, y, z_draw, z_lift, yaws)
ReachabilityMap(grid, ok, elbow_margin, wrist_margin)   # (n_yaw, n_x, n_y)
class ReachabilityScan:        # owns a scratch MjData for the contact check
    def __init__(self, scene: ArmScene, ik: PenIK, monitor: LimitMonitor, frame: PainterFrame,
                 left_q: np.ndarray) -> None: ...
    def run(self, grid: ScanGrid) -> ReachabilityMap: ...
    def contacts(self, q_right: np.ndarray) -> int: ...

# ur3_draw/kinematics/canvas_fit.py
BurgerRegion(xy_min, xy_max, sources, episodes)
    @staticmethod
    def load(path: Path) -> "BurgerRegion": ...
    def centre_xy(self) -> tuple[float, float]: ...
    def half_size_xy(self) -> tuple[float, float]: ...
GridBox(i0, i1, j0, j1)        # inclusive scan-grid index ranges
class CanvasFit:
    def __init__(self, reach: ReachabilityMap, cam_high: CameraLayout, frame: PainterFrame, limits: RigLimits) -> None: ...
    def fit(self, region: BurgerRegion, paper_top_z: float) -> CanvasConfig: ...
    def region_box(self, region: BurgerRegion, canvas_map: CanvasMap) -> GridBox | None: ...
    def region_corners(self, region: BurgerRegion, canvas_map: CanvasMap) -> np.ndarray: ...  # (4, 3) world
    def project(self, world: np.ndarray) -> np.ndarray: ...  # (..., 3) -> (..., 3): u, v px, depth m
    def paper(self, region: BurgerRegion, canvas_map: CanvasMap) -> PaperPlacement: ...
```

`ReachabilityScan` takes the painter frame and the left arm's configuration as arguments; neither is part of
`ArmScene`, whose model carries no keyframe. `CanvasFit` takes `RigLimits` for the bands that normalise the margins.

## Measurements

Measured on 2026-11-19 with MuJoCo 3.17.0 (`.venv`), EGL rendering on the RTX 5090, by
`scripts/scan_reachability.py` with 12 worker processes on the shared 32-thread host while another 12-process job
ran (load average up to 11.6). Raw output: `runs/phase5/` (`scan_reachability.json`, `reachability.npz`,
`trajectories.csv`, `map_ok.png`, `map_elbow_margin.png`, `map_wrist_margin.png`, `cam_high_region.png`).

### Scan

141,192 cells (5,883 grid points × 24 yaws), 83.3 s wall time; 5.97 ms of worker time per cell (two IK solves, the
margins and two contact checks, or four failing seeded solves).

| Yaw (°) | ok | Converged at both heights | Within the boundary | Elbow below the boundary | Wrist axis below the boundary | Failing on contacts only |
|---|---|---|---|---|---|---|
| 0 … 150, 240 … 345 (17 yaws) | 2,791 | 2,883 | 2,791 | 92 | 0 | 0 |
| 165 | 2,790 | 2,883 | 2,791 | 92 | 0 | 1 |
| 180 | 2,783 | 2,883 | 2,791 | 92 | 0 | 8 |
| 195 | 2,779 | 2,883 | 2,791 | 92 | 0 | 12 |
| 210 | 2,777 | 2,883 | 2,791 | 92 | 0 | 14 |
| 225 | 2,783 | 2,883 | 2,791 | 92 | 0 | 8 |

- The reachable set at both heights is the same 2,883 points (49.0 % of the grid) at every yaw: part of an annulus
  about the base (`map_ok.png`). On the −y side it ends at painter y −0.27 … −0.33 m (depending on x); beyond, the IK
  converges with the upper arm on the outer side of the base, off the branch. The 92 points outside the boundary form
  the outer rim, 0.478 … 0.485 m from the base axis (ok points reach 0.477 m), where the elbow straightens.
- The wrist-axis distance stays at least 0.042 m above its boundary (minimum margin 0.0424 m) at every reachable point.
- Contacts appear only at yaws 165° … 225°, at painter x 0.03 … 0.08 m, y 0.45 … 0.47 m, far from the fitted region.
- Margins of one point at different yaws: largest difference 0.110° (elbow) and 0.446 mm (wrist axis) over the grid,
  0.0031° and 0.087 mm inside the fitted region's box. These are IK-tolerance differences: the joints other than
  wrist_3 do not depend on the yaw.

### Seeded IK

`solve_from_seeds` at the draw height on all 5,883 grid points at yaw 0°, one process:

| Quantity | Value |
|---|---|
| Converged on the branch | 3,159 (53.7 %) |
| Time per call, converged | mean 0.202 ms, p95 0.300 ms |
| Time per call, not converged (4 seeds × 200 iterations) | mean 10.6 ms |
| First converging seed | seed 0 for all 3,159 points |
| wrist_3 of the solutions | −0.657 … 2.855 rad |

276 of the converged points do not converge on the branch at the lift height; they lie 0.13 … 0.51 m from the base
axis.

### Yaw and pen visibility

With the pen tip at the region centre, per yaw (`solve_from_seeds`, segmentation render of `cam_high`):

| Yaw (°) | 0 | 15 | 30 | 45 | 60 | 75 | 90 | 105 | 120 | 135 | 150 | 165 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wrist_3 (rad) | 1.229 | 0.967 | 0.705 | 0.443 | 0.182 | −0.080 | −0.342 | −0.604 | −0.866 | −1.127 | −1.389 | −1.651 |
| Pen pixels | 111 | 109 | 109 | 108 | 123 | 205 | 309 | 411 | 417 | 341 | 229 | 139 |

| Yaw (°) | 180 | 195 | 210 | 225 | 240 | 255 | 270 | 285 | 300 | 315 | 330 | 345 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wrist_3 (rad) | −1.913 | −2.175 | −2.436 | −2.698 | −2.960 | 3.061 | 2.799 | 2.538 | 2.276 | 2.014 | 1.752 | 1.491 |
| Pen pixels | 112 | 108 | 109 | 108 | 124 | 205 | 311 | 412 | 417 | 341 | 230 | 140 |

At every yaw all 12 sample points on the lowest 15 mm of the pen axis show the pen: the pen tip is visible from
`cam_high` at every yaw. The visible pen area varies with the yaw from 108 to 417 pixels, with a period of 180°.

### Fit

| Quantity | Value |
|---|---|
| Pen yaw | 0° (all 24 yaws tie; the smallest index is taken) |
| Scale | 0.5, the search maximum s_max |
| UR3 centre | (0.335, 0.0) m painter, (0.035, −0.36) m world |
| Mapped region | 0.1818 × 0.1672 m (x × y) |
| Enclosing box | x 0.24 … 0.43 m, y −0.09 … 0.09 m: 380 points, all ok |
| Minimum elbow margin in the box | 28.14° (bend 48.14°), at the far corner (0.43, 0.09) m |
| Minimum wrist-axis margin in the box | 0.0994 m (distance 0.169 m), at the near edge (0.24, 0.0) m |
| Score | 4.97 band units (limited by the wrist axis) |
| Paper | A4, 0.297 × 0.21 m (x × y), painter x 0.1865 … 0.4835 m, y −0.105 … 0.105 m |
| Paper clearance | table edges: near (x) 0.1615 m, far 0.5015 m, −y 0.485 m, +y 0.905 m; right mounting plate 0.0715 m (along x); left plate 0.50 m |
| Region corners in `cam_high` (px) | (127.3, 170.0), (94.6, 232.8), (190.0, 232.2), (208.5, 169.5); depth 0.81 … 0.96 m |

### Camera model

At the teleoperation home the left pinch site covers 19 pixels of a segmentation render of `cam_high` with every site
group shown; their centroid is (467.71, 131.61) px and `CanvasFit.project` gives (467.14, 131.43) px, 0.60 px apart.

### `cam_high` render at the region centre

`runs/phase5/cam_high_region.png`: arm scene, left arm at the teleoperation home, both grippers at the pen closure,
right arm at `solve_from_seeds` of the region centre at the paper top, yaw 0°. Drawn on the image: the region outline
(blue), the paper outline (white), the projected pen tip (orange circle). The region lies in the lower left of the
image, in front of the right arm.

| Quantity | Value |
|---|---|
| q_right (rad) | (1.2288, −1.4815, 1.6927, −1.7821, −1.5708, 1.2288) |
| Position error | 4.2e-6 m |
| Pen tip, painter frame | (0.33500, 0.00000, −0.03050) m |
| Pen tip in the image | (156.2, 198.6) px |
| Margins | elbow 76.99°, wrist axis 0.186 m |
| Contacts with the table or the left arm | 0 |

### Target sequences through the fitted map

Each sequence is mapped with `CanvasMap.to_ur3` and `PainterFrame.to_world`. The first target is solved with
`solve_from_seeds`; every target is then solved with `solve` warm-started from the previous step's solution, at yaw 0°.
`LimitMonitor.measure` runs on the solutions with the targets as tip positions and dt = 0.05 s. A target is outside
the ok cells when its nearest grid point at the fitted yaw is not ok.

| Quantity | SVG samples | `painter-libero-single-v6` (10 categories) |
|---|---|---|
| Sequences / steps | 132 / 150,296 | 1,110 / 1,685,385 |
| First target converged (seeded), mean time | 132 / 132, 0.263 ms | 1,110 / 1,110, 0.253 ms |
| Warm-started steps not converged / off the branch | 0 / 0 | 0 / 0 |
| Largest position error | 9.91e-5 m | 9.998e-5 m |
| Time per warm-started solve | mean 0.026 ms; largest per-sequence p95 0.071 ms; max 2.08 ms | mean 0.027 ms; largest per-sequence p95 0.047 ms; max 3.14 ms |
| Pen-down targets (BURGER z < 0.035 m) / outside ok cells | 122,639 / 0 | 1,280,359 / 0 |
| Targets outside the scan grid | 0 | 0 |
| Highest target, painter z | 0.0145 m | 0.0845 m |
| Steps above the scanned lift height / not converged | 0 / 0 | 22,199 / 0 |
| Max joint speed / steps above 2.5 rad/s | 0.571 rad/s / 0 | 2.929 rad/s / 2 |
| Max tip speed / steps above 0.5 m/s | 0.080 m/s / 0 | 0.080 m/s / 0 |
| Min elbow bend / steps below 15° / steps in the band | 52.3° / 0 / 0 | 3.83° / 14 / 20 |
| Min wrist-axis distance / steps below 0.05 m / in the band | 0.163 m / 0 / 0 | 0.160 m / 0 / 0 |

Every elbow and joint-speed violation of the published episodes lies on the end ramp (targets above the scanned lift
height). The 14 steps below 15° are in 10 episodes, the 20 band steps and 2 joint-speed violations in 19 episodes
(2 in `alarm_clock`, 17 in `train`) whose last target is 0.424 … 0.433 m from the base axis: at the far edge of the
canvas the ramp's top, 0.115 m above the paper, nearly straightens the elbow.

## Reproduction

From the repository root:

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/scan_reachability.py --workers 12
```

It writes `configs/canvas.json` and `runs/phase5/`; the scan takes about 1.5 min with 12 workers and the remaining
steps about 1 min. `--reuse-scan` loads `runs/phase5/reachability.npz` instead of scanning. When the fitted scale is
below 0.2 the config is written to `runs/phase5/canvas_candidate.json` only and the script exits with status 2.
