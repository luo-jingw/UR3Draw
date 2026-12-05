# Wrist View

`WristView` (`ur3_draw/runtime/wrist_view.py`) reads the brush's ink around the handle from one rendered image of the
drawing arm's D405 (`right/wrist_cam`). It works on any grid of paper points, such as the student's context and
fovea windows:
- each point on the paper top is projected into the image through the camera pose;
- its grey is read bilinearly and turned into ink coverage;
- each point is marked inside the image or not, and valid or not, by the self mask: the pixels that show the robot
  itself.

The camera pose is the flange pose from the joints' forward kinematics times the hand-eye transform, which is the
camera's fixed pose relative to `right/tool0` in the model. The view does not use the scene's camera pose directly.

Files:
- `ur3_draw/runtime/wrist_view.py` (`WristView`, `WristCalibration`, `WristPatch`);
- `ur3_draw/runtime/wrist_mask.py` (`wrist_self_mask`);
- `configs/wrist_view.json` (the grey of paper and ink on MuJoCo's images), `configs/wrist_view_isaac.json` (on Isaac
  Sim's images, in linear intensity);
- `scripts/check_wrist_view.py`;
- `ur3_draw/runtime/paper_ink_map.py` (`PaperInkMap`), `ur3_draw/brush_learning/camera_ink_map.py` (`CameraInkMap`),
  `scripts/check_ink_map.py`: the readings accumulated over a glyph (Ink map).

## Camera and what it sees

`right/wrist_cam` sits on body `right/d405` under `tool0`, with a vertical field of view of 70.88° (the D405 of the
arm model). Its image is rendered at 1280 × 720, the D405's colour mode.

With the brush on the paper, tool vertical:
- the camera is 0.24 m above the paper;
- its view axis points 18° from vertical, towards painter +x, the gripper's front;
- the paper around the tip is imaged at about 2.1 px/mm: the 40 mm context window spans about 85 × 84 px.

Images: `runs/wrist_view/explore/` (`wrist_writing.png`, `wrist_behind.png`) and
`runs/wrist_view/check_v1/frames/`.

Occlusion:
- Painter −x of the tip lies behind the gripper fingers in the image. That side shows the paper only on the far side
  of the gripper.
- The handle and the tuft hide a band below the tip.
- A stroke the brush writes towards painter +x trails behind the handle and is hidden. A stroke written towards −x
  lies ahead of the camera and is seen.

Self mask (`wrist_self_mask`):
- Method: a ray through every pixel centre from the camera (`mj_multiRay`, every geom group, the camera body
  excluded). A pixel whose first hit belongs to the arm's own tree is masked: arm links, D405 bracket, gripper, and
  the brush at rest. The mask is then dilated by 2 px.
- Coverage: 23.1 % of the image, computed with the brush lifted at a glyph's first row.
- Validity: the camera is fixed to the flange, so the mask holds at every pose of the arm.

## Reading

- Grey (`WristCalibration.grey`): the luminance 0.2125 R + 0.7154 G + 0.0721 B of the image's values
  (`skimage.color.rgb2gray`), or with `linear_light` of the values decoded from sRGB to linear intensity; read
  bilinearly at the projected point. A camera that integrates light linearly and encodes it in sRGB (Isaac Sim's
  renderer, a real camera) mixes ink and paper linearly in the decoded intensity, so a pixel that a stroke's edge
  crosses has coverage linear there; MuJoCo's renderer mixes the encoded texture values.
- Ink coverage: clip((paper_grey − grey) / (paper_grey − ink_grey), 0, 1).
- `inside`: in front of the camera and at least one pixel within the image border.
- `valid`: inside and outside the self mask (at the nearest pixel). Ink is 0 where not inside.

Calibration (`configs/wrist_view.json`), the median grey over the steps of 月:
- paper grey 0.7372: the median over truly seen cells whose exact ink is 0;
- ink grey 0.0678: the median over truly seen cells whose exact ink is 1.

The same medians over the wrist images of the calibrated sheet run of 武 (`scripts/isaac_perception_check.py` →
photometry: every fourth cell of each 48 mm read window, through the true camera and paper poses, the cells the
camera really sees, 647 images; `runs/isaac_render/perception/`):

| Images | Encoded grey: paper, ink | Linear intensity: paper, ink |
|---|---|---|
| MuJoCo | 0.7372, 0.0681 | 0.5030, 0.0058 |
| Isaac Sim (look of Phase 23) | 0.8792, 0.1095 | 0.7471, 0.0119 |

`configs/wrist_view_isaac.json` holds Isaac Sim's linear values with `linear_light`. `SheetSession.wrist_calibration`
is the file of its renderer (`WRIST_CALIBRATIONS`); its `wrist_view` (read by the locators and the height ladder) has
a unit calibration in the same grey space.

## Interfaces

```python
# ur3_draw/runtime/wrist_view.py
@dataclass(frozen=True)
class WristCalibration:
    paper_grey: float; ink_grey: float
    def ink(self, grey: np.ndarray) -> np.ndarray: ...  # coverage in [0, 1]
@dataclass(frozen=True)
class WristPatch:
    ink: np.ndarray; inside: np.ndarray; valid: np.ndarray  # (...) at the points
class WristView:
    def __init__(self, model: mujoco.MjModel, arm: str, size: tuple[int, int], paper_top: float,
                 calibration: WristCalibration, self_mask: np.ndarray) -> None: ...
    hand_eye: tuple[np.ndarray, np.ndarray]  # camera rotation (3, 3), position (3,) in the flange frame
    focal: float  # px
    @staticmethod
    def hand_eye_of(model: mujoco.MjModel, arm: str) -> tuple[np.ndarray, np.ndarray]: ...
    def camera_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]: ...  # world rotation, position
    def project(self, data: mujoco.MjData, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # px, front
    def paper_points(self, xy_world: np.ndarray) -> np.ndarray: ...  # (..., 3) on the paper top
    def read(self, image: np.ndarray, data: mujoco.MjData, xy_world: np.ndarray) -> WristPatch: ...

# ur3_draw/runtime/wrist_mask.py
def wrist_self_mask(model: mujoco.MjModel, data: mujoco.MjData, arm: str, size: tuple[int, int],
                    dilation: int) -> np.ndarray: ...  # (H, W) bool
```

`ArmBrushStepper.world_xy(xy_mm)` maps canvas mm to world xy for the grids.

## Measurements

Measured on 2026-12-01 with MuJoCo 3.17.0, EGL:

```
scripts/check_wrist_view.py --rows runs/brush_learning/six_axis/rl/smooth/poem_own_width/rows --chars 月我光 \
    --out runs/wrist_view/check_v1 --every 2 --write-config
```

Raw outputs: `summary.json`, `<char>_steps.npz`, and every 100 rows a frame with a sheet of exact ink | camera ink |
seen | valid.

The rows are scheme D's own-width rows. They run on the scene's servos (`ArmBrushStepper`, commanded anchor) and are
measured every second row. Two grids sit around the commanded handle, placed as the student's patches:
- context: 80 × 80 cells over 40 mm;
- fovea: 64 × 64 cells over 16 mm.

The measures:
- Seen: the ray from the camera to the cell's paper point first hits the paper there, within 0.5 mm.
- Exact ink: the canvas raster averaged over the cell.
- MAE: |camera ink − exact ink| over seen context cells.
- New ink: context cells that received ink in the last 5 rows.

Means over pressed rows, with p10–p90 in brackets:

| Glyph | Pressed rows measured | Context seen | Context valid | Fovea seen | Fovea valid | MAE on seen | New ink seen |
|---|---|---|---|---|---|---|---|
| 月 | 74 | 0.576 (0.531–0.624) | 0.527 (0.483–0.576) | 0.572 (0.454–0.696) | 0.420 (0.308–0.547) | 0.016 (0.007–0.027) | 0.24 (0–0.67) |
| 我 | 120 | 0.572 (0.516–0.632) | 0.523 (0.465–0.585) | 0.563 (0.419–0.716) | 0.410 (0.259–0.573) | 0.021 (0.007–0.034) | 0.29 (0–0.83) |
| 光 | 102 | 0.575 (0.534–0.625) | 0.526 (0.484–0.575) | 0.569 (0.466–0.690) | 0.416 (0.313–0.538) | 0.016 (0.007–0.026) | 0.20 (0–0.77) |

- Every cell of both windows projects inside the image.
- The camera sees a little over half of each window.
- The self mask is conservative: on 我月光 no valid cell lies where the paper is not seen. The brush is never read as
  ink on a valid cell.
- Where the paper is seen, the reading follows the exact ink within 0.016–0.021 on average. The difference is mostly
  the camera's resolution: about 2.1 px/mm against the raster's 4 px/mm, so the edges of strokes blur.
- Of the ink written in the last five rows, a fifth to a quarter is seen on average. The share depends on the
  stroke's direction: none at p10, two thirds to five sixths at p90.

Hand-eye calibration error (`--hand-eye-error MM DEG`, 月, every 4th row). The view's estimate is moved, not the
scene's camera, and the calibration is read through that estimate:

| Error | MAE on seen | Context valid | Pressed rows with valid cells not seen | Mean ink read on those cells |
|---|---|---|---|---|
| none | 0.016 | 0.527 | 0 of 74 (every 2nd row) | — |
| 1 mm along camera x | 0.059 | 0.527 | 16 of 38 | 0.38 |
| 0.5° about camera x | 0.036 | 0.583 | 38 of 38 | 0.17 |
| 2 mm and 1° | 0.078 | 0.643 | 38 of 38 | 0.16 |

The self mask is fixed in the image, so an error in the estimate moves the paper relative to it. Cells that show the
robot then count as valid, and the robot is read as ink there.

## GPU reading for training

`GpuWristView` (`ur3_draw/brush_learning/gpu_wrist_view.py`) makes the same reading for a batch of brushes from the
canvas ink, without rendering. It places the camera from the brush's 6-axis canvas pose and the stored geometry, and
reads per cell:
- Camera pose: the tool-tip site's rotation is that of `ToolOrientation.quat`, from the pen yaw plus the twist and
  the world lean vector (canvas lean y, canvas lean x). The camera's fixed pose relative to the tip site comes from
  the scene (`WristView.tip_to_camera`).
- Image: over a square of `patch_px` image pixels covering the window's projection, 3 × 3 sub-pixel centres per
  pixel are back-projected onto the paper. The canvas ink is read there bilinearly and averaged over the pixel.
  Optional Gaussian noise per pixel is added, then the value is clipped to [0, 1].
- Cell: read bilinearly at its projection. Valid as in `WristView`: inside the image and outside the self mask.

The reading is linear in the ink, so gradients reach soft ink.

Geometry (`WristGeometry`, `ur3_draw/runtime/wrist_geometry.py`, `configs/wrist_geometry.npz`, written by
`scripts/write_wrist_geometry.py` from the brush scene at 月's first row):
- image 720 × 1280;
- focal length 505.81 px;
- the camera's pose relative to the tip site;
- the self mask (23.06 % of the image, packed bits).

Against the rendered view on the same states:
- Command: `scripts/check_gpu_wrist_view.py --chars 月我光 --every 2 --out runs/wrist_view/gpu_check_v2`, no noise.
- States: 705 measured rows, 296 of them pressed. The GPU reading takes the arm's simulated 6-axis tip pose and its
  canvas ink.

| Measure (pressed rows) | Context (80 × 80 over 40 mm) | Fovea (64 × 64 over 16 mm) |
|---|---|---|
| Camera position | equal (0.0 mm) | — |
| Camera rotation | 5e-6° mean, 6e-6° max | — |
| IoU of the valid masks | 1.0 at every row | 1.0 at every row |
| Mean \|GPU − render\| on cells valid in both | 0.0081 (p95 0.020, max 0.046) | 0.0089 (p95 0.023, max 0.048) |
| Mean GPU − render | −0.0041 | −0.0043 |

Time on the RTX 5090, a batch of 256 random states: 51 ms (context, 112-px image patches) and 19 ms (fovea, 48 px).
The GPU was shared with another user's training at 90 % load.

Mount error: `GpuWristView(..., imaging)` forms the image with the camera mount `imaging` and projects the cells with
`geometry`, the mount the controller believes, as a hand-eye calibration error does. `mounted_geometry`
(`ur3_draw/brush_learning/brush_mismatch.py`) moves the mount by a translation along a random direction and a turn
about a random axis.

## Ink map

The readings of a glyph accumulate on the canvas grid (4 px/mm):
- Map: ink 0 / 1 and the cells seen so far.
- Step reading: the cells of a 48 mm square around the commanded handle are read. Where a reading is valid, the cell
  becomes the reading thresholded at 0.5 and is marked seen; elsewhere it keeps its value.
- Arm side: `PaperInkMap` reads rendered images (`WristView.read`).
- GPU side: `CameraInkMap.step_read` reads the canvas ink (`GpuWristView`).

`CameraInkMap` adds a hover reading: before each pressed run of the plan it reads every canvas cell from 120 mm
above the run's first row, where the pipeline locates the paper before a segment.

Against the exact ink on the arm:
- Command: `scripts/check_ink_map.py --rows runs/brush_learning/six_axis/rl/smooth/poem_own_width/rows --chars 月我光
  --out runs/brush_learning/six_axis/alignment/ink_map_check`.
- Setup: the rows on the servos, a render after every row, no hover readings, no noise.
- Ink held: the share of the exact ink the map holds.
- False ink: the share of the map's ink that is not ink.
- Last 5 rows: the mean over steps of the share of the ink written in the last 5 rows that the map holds.
- Older ink: the same for the ink before those 5 rows.

| Glyph | Rows | Map IoU at the end | Ink held | False ink | GPU map vs rendered map (IoU) | Last 5 rows | Older ink |
|---|---|---|---|---|---|---|---|
| 月 | 345 | 0.837 | 0.843 | 0.008 | 0.987 | 0.091 | 0.624 |
| 我 | 574 | 0.925 | 0.932 | 0.008 | 0.984 | 0.133 | 0.721 |
| 光 | 493 | 0.785 | 0.790 | 0.009 | 0.969 | 0.134 | 0.630 |

The ink missing at the end is the last part of strokes that the gripper and the brush covered while writing them,
and that the camera did not see again (`<out>/<glyph>.png`: exact ink, rendered map, GPU map). The GPU map misses the
same parts.


## Depth image

`DepthRenderer` (`ur3_draw/runtime/depth_renderer.py`) renders `right/wrist_cam`'s metric depth along the optical axis
(`mujoco.Renderer` depth). The depth uses the colour image's pinhole, because the D405 forms both from the same imager.
`DepthSensorModel` (`depth_sensor_model.py`, `configs/wrist_depth.json`) adds the sensor's errors:
- a scale: the depth reads 1.4 % long (FRAMOS: ±1.4 % at 20 cm; Intel lists ±2 % at 50 cm);
- per-pixel Gaussian noise of 0.5 % of the depth. This value is assumed: the D405 datasheet's RMS figure was not
  retrieved;
- invalid pixels nearer than 7 cm, or without a surface.

The hand-eye calibration fits the scale back as 1.0127 (`docs/brush_pipeline.md` → Camera calibration). It also takes
the self mask from the depth: the robot rides with the camera, so its pixels lie in front of the table plane in every
shot.
