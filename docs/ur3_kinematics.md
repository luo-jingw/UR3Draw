# UR3 Kinematics

The package `ur3_draw.kinematics` holds the kinematics of the right (drawing) arm of the UR3 scene: the painter frame,
pen-tip inverse kinematics at a pen-down orientation, the tool orientation with a twist and a lean, the real-rig
boundary and speed monitor, the reachability scan, and the fit of BURGER's drawing region onto the reachable area at
the pen yaw. The fit writes
`configs/canvas.json`, the canvas placement read through `ur3_draw.config.CanvasConfig`. The scene itself is described
in `docs/ur3_scene.md`.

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
| `pen_yaw` | π/2 (1.5707963) rad: the pen-tip site y axis (finger closing axis) along world +y, the right hand's yaw at the teleoperation home |
| `canvas_map.scale` | 0.5 |
| `canvas_map.burger_centre_xy` | (0.510892, 0.000320) m, BURGER painter frame |
| `canvas_map.ur3_centre_xy` | (0.295, 0.0) m, UR3 painter frame; world (−0.005, −0.36) |
| `canvas_map.paper_top_z` | −0.0305 m, UR3 painter frame |
| `paper.size_xy` | (0.297, 0.21) m: A4, long side along x |
| `paper.centre_xy` | (0.295, 0.0) m |
| `paper.thickness` | 0.0005 m |

At this map BURGER's lift height (z = 0.11 m) lands 0.045 m above the paper top (painter z = 0.0145 m), and the top of
the `painter-libero-single-v6` end ramp (z = 0.25 m) 0.115 m above it (painter z = 0.0845 m, world z = 0.8655 m).

## Pen-tip IK (`PenIK`)

- Target: the pen-tip site `right/pen_tip` at a world position with the orientation `pen_down_quat(yaw)`: site z
  along world −z, site y along (cos yaw, sin yaw, 0); with a lean, `ToolOrientation(yaw, lean, lean_azimuth).quat()`
  (section Tool orientation), which is `pen_down_quat(yaw)` at lean 0.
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

## Tool orientation (`ToolOrientation`)

`ToolOrientation(yaw, lean, lean_azimuth)` (`ur3_draw/kinematics/tool_orientation.py`) is the orientation target of
a row: the lean β (rad, [0, π/2)) is the angle of the tool axis from vertical, the lean azimuth φ (rad) the direction
in the UR3 painter xy plane (the world axes) towards which the tool's top (site −z, away from the tip) leans, from
+x towards +y, and the yaw the twist of `pen_down_quat` (the vertical tool's site y axis along (cos yaw, sin yaw, 0)).
β = 0 is the vertical tool whatever φ.

- `quat()`: R = R_lean(β, φ) · R_down(yaw), with R_down the rotation of `PenIK.pen_down_quat(yaw)` and R_lean the
  rotation by β about (−sin φ, cos φ, 0), which takes world +z to (sin β cos φ, sin β sin φ, cos β). At β = 0 it
  returns `pen_down_quat(yaw)` itself: over 2,003 yaws × 4 azimuths the quaternions are equal byte for byte.
- `from_rotation(R)`: the swing-twist split of any site rotation about world z: a = −R[:, 2] gives
  β = atan2(|a_xy|, a_z) and φ = atan2(a_y, a_x) (0 when a_xy = 0); R_lean(β, φ) is the smallest rotation taking +z
  to a, so R_lean(β, φ)ᵀ R has its site z along world −z and the yaw is the angle of its site y axis in world xy. Over
  5,000 random (yaw, β ≤ 0.6 rad, φ) the round trip returns the angles within 4.5e−16 rad and the axis within
  6.7e−16.
- Because R_lean · R_z(yaw) = (R_lean R_z(yaw) R_leanᵀ) · R_lean, a yaw at a fixed lean is a rotation about the leaned
  tool axis, the wrist_3 axis: it changes wrist_3 only (the lean reachability below is the same at every yaw offset).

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
(111 points), 0.01 m steps; 24 yaws, 0° … 345° in 15° steps. Three heights, each BURGER height above the canvas top
mapped at s_max = 0.5:

| Height | BURGER z | Above the paper top | Painter z |
|---|---|---|---|
| `z_draw` | 0.02 (canvas top, drawing height) | 0 | −0.0305 m |
| `z_lift` | 0.11 (lift height) | 0.045 m | 0.0145 m |
| `z_ramp` | 0.25 (top of the `painter-libero-single-v6` end ramp) | 0.115 m | 0.0845 m |

Per yaw and grid point:

1. `z_draw`: `solve_from_seeds`;
2. `z_lift`: `solve` warm-started from the `z_draw` solution, then `on_branch`;
3. `z_ramp`: `solve` warm-started from the `z_lift` solution, then `on_branch`;
4. `margins` at the three heights; the stored margins are the minimum over the three, NaN where a height does not
   converge on the branch;
5. contacts (`mj_collision`) of the right arm's 17 collision geoms with `table_top` or the left arm's collision geoms,
   at the three solutions. The left arm is at the teleoperation home; both grippers hold the pen closure:
   `left_main_joint` at `gripper_pen_ctrl` (0.861731) and the coupled finger joints from the model's joint equalities
   (±0.861731), the configuration `finger_lookup.npz` gives at that closure.

A point is ok when all three heights converge on the branch, both margins are ≥ 0 at every height, and no solution
has such a contact. Every target of a sequence mapped at s ≤ 0.5 lies between `z_draw` and `z_ramp`.

## Canvas fit (`CanvasFit`)

The region is `configs/burger_region.json` (`BurgerRegion.load`): xy_min (0.329071, −0.166916), xy_max (0.692713,
0.167557) m in BURGER's painter frame, from the SVG samples and the `painter-libero-single-v6` episodes (1,242
sequences). Under scale s it maps to a rectangle 2s × (0.181821, 0.167237) m centred on c_u at the paper top.

- Feasibility of (yaw, s, c_u): every scan point of the grid-aligned box enclosing the mapped rectangle exists and is
  ok at that yaw; the four corners project inside the 640 × 360 `cam_high` image. The projection is a pinhole camera
  at the layout's `lens` with `CameraLayout.axes()`, vertical field of view 42.57° and square pixels
  (`CanvasFit.project`).
- Search per yaw: s from s_max down in steps of 0.01, s_max = min((z_lift − z_draw) / 0.09, (z_ramp − z_draw) / 0.23)
  = 0.5; c_u on a 1 mm grid over the scanned area. A yaw's fit is its largest feasible s and, at that s, its score:
  the largest over feasible centres of the minimum over the enclosing box of min(elbow margin / 5°, wrist-axis margin
  / 0.02 m), in band units.
- The best fit is the largest s over all yaws, then the largest score. A yaw is tied with it when it reaches the same
  s and its score lies within 0.05 band units (0.25°, 1 mm) of the best score; the tolerance lies above the
  yaw-to-yaw differences of the margins, which come from the IK tolerance. `CanvasFit.yaw_fits` returns every yaw's
  fit with its tie.
- `CanvasFit.fit(region, paper_top_z, pen_yaw)` raises unless `pen_yaw` is a yaw of the map and tied with the best
  fit. At `pen_yaw` it takes, among the centres whose score lies within the tolerance of the best score, the centre
  nearest their centroid.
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

# ur3_draw/kinematics/tool_orientation.py
ToolOrientation(yaw, lean, lean_azimuth)  # rad; lean in [0, pi / 2)
    def quat(self) -> np.ndarray: ...  # (4,) wxyz; PenIK.pen_down_quat(yaw) itself at lean 0
    @staticmethod
    def lean_quat(lean: float, lean_azimuth: float) -> np.ndarray: ...  # world +z -> the leaned top
    @staticmethod
    def from_rotation(rotation: np.ndarray) -> "ToolOrientation": ...  # (3, 3) or (9,) site rotation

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
ScanGrid(x, y, z_draw, z_lift, z_ramp, yaws)
ReachabilityMap(grid, ok, elbow_margin, wrist_margin)   # (n_yaw, n_x, n_y), over the three heights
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
YawFit(yaw, scale, score, tied)
GridBox(i0, i1, j0, j1)        # inclusive scan-grid index ranges
class CanvasFit:
    def __init__(self, reach: ReachabilityMap, cam_high: CameraLayout, frame: PainterFrame, limits: RigLimits) -> None: ...
    def fit(self, region: BurgerRegion, paper_top_z: float, pen_yaw: float) -> CanvasConfig: ...
    def yaw_fits(self, region: BurgerRegion, paper_top_z: float) -> tuple[YawFit, ...]: ...
    def region_box(self, region: BurgerRegion, canvas_map: CanvasMap) -> GridBox | None: ...
    def region_corners(self, region: BurgerRegion, canvas_map: CanvasMap) -> np.ndarray: ...  # (4, 3) world
    def project(self, world: np.ndarray) -> np.ndarray: ...  # (..., 3) -> (..., 3): u, v px, depth m
    def paper(self, region: BurgerRegion, canvas_map: CanvasMap) -> PaperPlacement: ...
```

`ReachabilityScan` takes the painter frame and the left arm's configuration as arguments; neither is part of
`ArmScene`, whose model carries no keyframe. `CanvasFit` takes `RigLimits` for the bands that normalise the margins.

## Measurements

Measured on 2026-11-19 with MuJoCo 3.17.0 (`.venv`), EGL rendering on the RTX 5090, by
`scripts/scan_reachability.py` (pen yaw 90°) with 12 worker processes on the 32-thread host. Raw output:
`runs/burger/reachability_p8/` (`scan_reachability.json`, `reachability.npz`, `trajectories.csv`, `map_ok.png`,
`map_elbow_margin.png`, `map_wrist_margin.png`, `cam_high_region.png`, `wrist_cam_region.png`).

### Scan

141,192 cells (5,883 grid points × 24 yaws), 70.2 s wall time; 5.82 ms of worker time per cell (three IK solves,
the margins and three contact checks, or four failing seeded solves).

| Yaw | ok | Converged at the three heights | Within the boundary | Elbow below the boundary | Wrist axis below the boundary | Failing on contacts only |
|---|---|---|---|---|---|---|
| each of the 24 yaws | 2,182 | 2,280 | 2,182 | 98 | 0 | 0 |

- The ok set is the same 2,182 points (37.1 % of the grid) at every yaw: part of an annulus about the base, 0.113 …
  0.424 m from the base axis, painter x 0.03 … 0.42 m (`map_ok.png`). For painter x 0.08 … 0.23 m it ends on the −y
  side at y −0.26 … −0.31 m, 0.27 … 0.39 m from the base axis; beyond, the IK converges with the upper arm on the
  outer side of the base, off the branch. The 98 points outside the boundary form the outer rim, 0.424 … 0.433 m from
  the base axis, where the elbow straightens at the ramp height.
- The wrist-axis distance stays at least 0.042 m above its boundary (minimum margin 0.0424 m) at every point that
  converges at the three heights.
- Margins of one point at different yaws: largest difference 0.234° (elbow) and 0.21 mm (wrist axis) over the grid,
  0.0033° and 0.087 mm inside the fitted region's box. These are IK-tolerance differences: the joints other than
  wrist_3 do not depend on the yaw.

### Yaw fits

Every yaw fits at s = 0.5 with the centre (0.295, 0.0) m and a score of 3.3972 … 3.3994 band units. The best score,
3.39937, is at 30°; all 24 yaws are tied with it. ψ = 90° scores 3.39919 and is tied.

### Seeded IK

`solve_from_seeds` at the draw height on all 5,883 grid points at yaw 90°, one process:

| Quantity | Value |
|---|---|
| Converged on the branch | 3,159 (53.7 %); 2,280 of them converge on the branch at the three heights |
| Time per call, converged | mean 0.151 ms, p95 0.246 ms |
| Time per call, not converged (4 seeds × 200 iterations) | mean 10.3 ms |
| First converging seed | seed 0 for all 3,159 points |
| wrist_3 of the solutions | −2.232 … 1.285 rad |

### Yaw and pen visibility in `cam_high`

With the pen tip at the canvas centre, per yaw (`solve_from_seeds`, segmentation render of `cam_high`):

| Yaw (°) | 0 | 15 | 30 | 45 | 60 | 75 | 90 | 105 | 120 | 135 | 150 | 165 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wrist_3 (rad) | 1.180 | 0.918 | 0.656 | 0.395 | 0.133 | −0.129 | −0.391 | −0.653 | −0.914 | −1.176 | −1.438 | −1.700 |
| Pen pixels | 106 | 105 | 105 | 105 | 120 | 204 | 303 | 389 | 390 | 311 | 211 | 126 |

| Yaw (°) | 180 | 195 | 210 | 225 | 240 | 255 | 270 | 285 | 300 | 315 | 330 | 345 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wrist_3 (rad) | −1.961 | −2.223 | −2.485 | −2.747 | −3.009 | 3.013 | 2.751 | 2.489 | 2.227 | 1.965 | 1.704 | 1.442 |
| Pen pixels | 106 | 104 | 105 | 105 | 120 | 204 | 305 | 389 | 389 | 311 | 211 | 126 |

At every yaw all 12 sample points on the lowest 15 mm of the pen axis show the pen: the pen tip is visible from
`cam_high` at every yaw. The visible pen area varies with the yaw from 104 to 390 pixels, with a period of 180°.

### Fit at ψ = 90°

| Quantity | Value |
|---|---|
| Scale | 0.5, the search maximum s_max |
| UR3 centre | (0.295, 0.0) m painter, (−0.005, −0.36) m world |
| Mapped region | 0.1818 × 0.1672 m (x × y) |
| Enclosing box | x 0.20 … 0.39 m, y −0.09 … 0.09 m: 380 points, all ok |
| Minimum elbow margin in the box | 17.62° (bend 37.62°), at the far corner (0.39, 0.09) m |
| Minimum wrist-axis margin in the box | 0.0680 m (distance 0.138 m), at the near edge (0.20, 0.0) m |
| Score | 3.3992 band units (limited by the wrist axis) |
| Paper | A4, 0.297 × 0.21 m (x × y), painter x 0.1465 … 0.4435 m, y −0.105 … 0.105 m |
| Paper clearance | table edges: near (x) 0.1215 m, far 0.5415 m, −y 0.485 m, +y 0.905 m; right mounting plate 0.0315 m (along x); left plate 0.50 m |
| Region corners in `cam_high` (px) | (133.2, 158.6), (102.7, 217.2), (194.6, 216.6), (211.8, 158.1); depth 0.84 … 0.99 m |

### Camera model

At the teleoperation home the left pinch site covers 19 pixels of a segmentation render of `cam_high` with every site
group shown; their centroid is (467.71, 131.61) px and `CanvasFit.project` gives (467.14, 131.43) px, 0.60 px apart.

### Renders at the canvas centre

Arm scene, left arm at the teleoperation home, both grippers at the pen closure, right arm at `solve_from_seeds` of
the canvas centre at the paper top, yaw 90°. The arm scene holds no paper; the region outline (blue), the paper
outline (white) and the pen tip (orange circle) are drawn on the images from their projections.

| Quantity | Value |
|---|---|
| q_right (rad) | (1.1801, −1.6574, 1.8690, −1.7824, −1.5708, −0.3907) |
| Position error | 3.0e-6 m |
| Pen tip, painter frame | (0.29500, 0.00000, −0.03050) m |
| Margins | elbow 87.08°, wrist axis 0.149 m |
| Contacts with the table or the left arm | 0 |
| `cam_high_region.png` (640 × 360) | pen tip at (161.6, 185.3) px; the region lies in the lower left of the image, in front of the right arm |
| `wrist_cam_region.png` (`right/wrist_cam`, 320 × 240) | pen tip at (160.0, 128.3) px, 0.254 m from the camera; all 12 samples on the lowest 15 mm of the pen axis show the pen (460 pen pixels); all 4 region corners and 2 of the 4 paper corners inside the image; the projected paper covers 36.3 % of the image, the gripper the upper part of it |

The wrist camera has the MJCF's vertical field of view (70.88°, no sensor size); the projection uses the camera's pose
in the rendered state. The camera turns with wrist_3 about the pen axis, so the pen tip has the same pixel at every
yaw; at 0°, 90° and 120° it is at (160.0, 128.3) px (`runs/burger/reachability_p5/exp/e2/`).

### Target sequences through the fitted map

Each sequence is mapped with `CanvasMap.to_ur3` and `PainterFrame.to_world`. The first target is solved with
`solve_from_seeds`; every target is then solved with `solve` warm-started from the previous step's solution, at yaw
90°. `LimitMonitor.measure` runs on the solutions with the targets as tip positions and dt = 0.05 s. A target is
outside the ok cells when its nearest grid point at the fitted yaw is not ok. Ramp steps are targets above BURGER's
lift height, which in these sequences are the `painter-libero-single-v6` end ramps.

| Quantity | SVG samples | `painter-libero-single-v6` (10 categories) |
|---|---|---|
| Sequences / steps | 132 / 150,296 | 1,110 / 1,685,385 |
| First target converged (seeded), mean time | 132 / 132, 0.213 ms | 1,110 / 1,110, 0.186 ms |
| Warm-started steps not converged / off the branch | 0 / 0 | 0 / 0 |
| Largest position error | 9.98e-5 m | 9.99e-5 m |
| Time per warm-started solve | mean 0.024 ms; largest per-sequence p95 0.042 ms; max 2.03 ms | mean 0.023 ms; largest per-sequence p95 0.046 ms; max 3.03 ms |
| Targets outside ok cells / outside the scan grid | 0 / 0 | 0 / 0 |
| Pen-down targets (BURGER z < 0.035 m) | 122,639 | 1,280,359 |
| Highest target, painter z | 0.0145 m | 0.0845 m |
| Ramp steps / not converged | 0 / 0 | 22,199 / 0 |
| wrist_3 | −0.857 … −0.067 rad | −0.881 … −0.047 rad |
| Max joint speed / steps above 2.5 rad/s | 0.448 rad/s / 0 | 0.625 rad/s / 0 |
| Max tip speed / steps above 0.5 m/s | 0.080 m/s / 0 | 0.080 m/s / 0 |
| Min elbow bend / steps below 15° / steps in the band | 68.6° / 0 / 0 | 41.2° / 0 / 0 |
| Min wrist-axis distance / steps below 0.05 m / in the band | 0.133 m / 0 / 0 | 0.130 m / 0 / 0 |

### Reachability with lean

`scripts/scan_lean_reachability.py` (2026-11-24, raw output `runs/brush/tilt/reach/yaw0/` and
`runs/brush/tilt/reach/yaw_offsets/`: `lean_reach.npz`, `lean_reach.json`, `lean_reach.md`, `map_ok.png`): the
brush scene (`configs/brush_dragged.json`), orientation `ToolOrientation(pen_yaw + offset, β, φ)` with β 0 … 30° in
5° steps and φ 0 … 315° in 45° steps (β = 0 once), grid points every 1 cm over the A4 paper aligned to the canvas
centre (painter x 0.155 … 0.435 m, y −0.10 … 0.10 m: 29 × 21 = 609 points), three heights: the deepest press (paper
top − `max_depth`, painter z −0.0445 m), the paper top (−0.0305 m) and the glyph planner's lift height above it
(+0.0145 m). Per cell: `solve_from_seeds` at the press height, `solve` warm-started upwards with `on_branch`; the rig
margins (`LimitMonitor.margins`), joint ranges, the distance of wrist_2 from its singular angles (0, ±π), contacts with
the table top or the left arm (`ReachabilityScan.contacts`) and the clearance of the right arm's collision geoms to the
table top at the press height (`mj_geomDistance`, the paper top is 0.5 mm above the table). A cell is ok when the
three heights converge on the branch within the boundary without contacts, write-ok when the press height and the
paper top do (travel in the air may use another lean). 49 orientations × 609 points take 10 s with 14 processes.

Per lean over the 8 azimuths; the boxes are the em boxes centred on the canvas centre (painter (0.295, 0) m), where
glyphs are placed:

| Lean (°) | 7 cm box: azimuths all ok (write-ok) | 15 cm box: azimuths all ok (write-ok) | 15 cm box: least ok (write-ok) share, at azimuth | Paper: least ok share | 15 cm box, ok points: min elbow margin (°) | min wrist-axis margin (m) | min wrist_2 from singular (°) | max \|wrist_3\| (rad) | min clearance (mm) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 (1) of 1 | 1 (1) of 1 | 1.000 (1.000) | 1.000 | 55.2 | 0.0869 | 90.0 | 0.80 | 30.8 |
| 5 | 8 (8) | 8 (8) | 1.000 (1.000) | 0.990 | 41.8 | 0.0625 | 85.0 | 0.96 | 30.8 |
| 10 | 8 (8) | 8 (8) | 1.000 (1.000) | 0.859 | 25.5 | 0.0457 | 80.0 | 1.14 | 30.8 |
| 15 | 8 (8) | 8 (8) | 1.000 (1.000) | 0.750 | 0.4 | 0.0424 | 75.0 | 1.39 | 30.8 |
| 20 | 8 (8) | 4 (6) | 0.791 (0.920), 0° | 0.642 | 0.3 | 0.0424 | 70.0 | 2.13 | 27.9 |
| 25 | 6 (7) | 4 (4) | 0.596 (0.702), 0° | 0.540 | 0.0 | 0.0424 | 65.0 | 1.95 | 19.1 |
| 30 | 4 (6) | 2 (2) | 0.400 (0.502), 0° | 0.442 | 0.4 | 0.0424 | 60.0 | 2.02 | 10.0 |

15 cm box, ok (write-ok) points of 225 per azimuth (φ 0° leans the top towards painter +x, away from the arm base and
down the writer's page; 180° towards the base; 90° / 270° to the writer's right / left):

| Lean (°) | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---|---|---|---|---|---|---|---|
| ≤ 15 | 225 | 225 | 225 | 225 | 225 | 225 | 225 | 225 |
| 20 | 178 (210) | 220 (225) | 225 | 225 | 207 (207) | 225 | 225 | 217 (225) |
| 25 | 134 (165) | 194 (220) | 225 | 225 | 158 (158) | 225 | 225 | 182 (216) |
| 30 | 90 (125) | 158 (193) | 225 | 224 (224) | 113 (113) | 224 (224) | 225 | 145 (183) |

- Up to 15° every azimuth is ok over the whole 15 cm box. Outside it the paper's far rim leaves the ok set from 5° on
  (6 points at x 0.435 m, φ 0°), and at 15° the far side from x 0.365–0.375 m (φ 0°, 45°, 315°: 89–152 points) and
  the near side up to x 0.175–0.205 m (φ 135°, 180°, 225°: 27–89 points) (`map_ok.png`).
- A lean towards +x (φ 0°, 45°, 315°) stretches the arm: the cells fail first at the lift height and then at the
  writing heights (20° at 0°: of 609 paper points 474 converge at the press height, 459 also at the paper top, 409
  also at the lift height), and the elbow margin falls to 0 at the far side. A lean towards the base (φ 180°) folds the wrist over the base: at 30° the canvas centre is out of reach for
  every configuration (300 random seeds: none converges, best position error 6.79 mm), the cells failing at the press
  height already. Sideways leans (90°, 270°) stay ok over the whole 15 cm box up to 30°.
- No cell has a contact. The clearance of the arm's collision geoms to the table falls from 30.8 mm (vertical) to
  27.9 / 19.1 / 10.0 mm at 20 / 25 / 30°; wrist_2 stays 60° or more from its singular angles; on ok cells a limited
  joint comes within 0.38 rad of its range at most (30°, φ 135°).
- Twist offsets −90°, −45°, +45°, +90° from `pen_yaw` (`yaw_offsets/`, 196 orientations, 31 s) give the same ok and
  write-ok counts per (β, φ) as the offset 0: the twist turns wrist_3 only (section Tool orientation).

### End-ramp height in the ok criterion

The two-height scan (paper top and lift height only, `runs/burger/reachability_p5/`) has 2,791 ok points at 17 of the 24 yaws and
fits the canvas at (0.335, 0.0) m. At that fit the end ramps of 19 `painter-libero-single-v6` episodes, all ending
0.424 … 0.433 m from the base axis, leave the rig boundary: 14 steps with the elbow bend below 15° (lowest 3.83°),
20 steps in the band and 2 steps above 2.5 rad/s (2.93 rad/s). With the ramp height in the ok criterion the canvas
lies 0.04 m closer to the base and no step leaves the boundary.

## Reproduction

From the repository root:

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/scan_reachability.py --workers 12 --yaw-deg 90
```

It writes `configs/canvas.json` and `runs/burger/reachability_p8/`; the scan takes about 1.2 min with 12 workers and the remaining
steps about 1 min. `--reuse-scan` loads `reachability.npz` from `--out` instead of scanning. `--yaw-deg` must be a
scan yaw tied with the best fit, otherwise the fit raises. When the fitted scale is below 0.2 the config is written
to `canvas_candidate.json` under `--out` only and the script exits with status 2.

Reachability with lean (CPU only):

```bash
PYTHONPATH=. .venv/bin/python scripts/scan_lean_reachability.py --workers 14 --out runs/brush/tilt/reach/yaw0
PYTHONPATH=. .venv/bin/python scripts/scan_lean_reachability.py --workers 14 --yaw-offsets-deg=-90,-45,45,90 \
    --out runs/brush/tilt/reach/yaw_offsets
```
