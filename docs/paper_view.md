# Paper View

`PaperView` (`ur3_draw/runtime/paper_view.py`) reads the darkness of the drawing from one rendered `cam_high` image:
it detects the paper's four corners in the image, rectifies the paper onto the grid of the sketch's drawing box by the
homography of those corners, and maps rendered grey to darkness with the photometric calibration of the camera mode
(`PhotometricMap`, `configs/paper_view.json`). `scripts/check_paper_view.py` places the right arm at the survey pose,
writes the calibration and measures the view on stored sketch episodes against their graphite raster.

Files: `ur3_draw/runtime/paper_view.py`, `configs/paper_view.json`, `scripts/check_paper_view.py`.

## Camera

`cam_high` is the D435i of the workcell layout (`assets/workcell/real_20261103.json`): lens at world
(0.706, −0.0535, 1.3297) m, vertical field of view 42.57°, square pixels, principal point at the image centre. Two
modes of the real camera are used, with the same field of view:

| Mode | Focal length (px) | Paper in the image (px) | Paper mm per px at the box centre, along world x / y | Paper thickness in the image at the corners (px) |
|---|---|---|---|---|
| 1920 × 1080 | 1386.1 | 93,710 | 0.96 / 0.66 | 0.58, 0.56, 0.62, 0.67 |
| 640 × 360 | 462.0 | 10,434 | 2.89 / 1.97 | 0.19, 0.19, 0.21, 0.22 |

- The camera aims at the table centre between the arms; the A4 paper lies in front of the right arm (world
  x −0.1535 … 0.1435 m, y −0.465 … −0.255 m) and fills the left part of the image, a trapezoid about 440 px wide and
  290 px high at 1920 × 1080. The lens is 0.967 m from the centre of the drawing box.
- The paper's raster rows (world +x) run down the image and its columns (world +y) to the right.
- The drawing scene has no light besides the headlight (`scenes/drawing_base.xml`), a directional light along the
  camera axis without specular: the paper's shading is uniform and nothing casts a shadow on it.
- `scenes/drawing_base.xml` sets the offscreen buffer to 1280 × 720. A 1920 × 1080 render needs a larger buffer:
  the check sets `model.vis.global_.offwidth` / `offheight` of the compiled model to the image size before it opens
  the `CameraRenderer`.

## Survey pose

The right arm leaves the camera's view of the paper at the survey pose: pencil tip at painter xy (0.25, −0.19) m
(world (−0.05, −0.55) m), 0.10 m above the paper top (world z 0.8505 m), pencil down at the canvas yaw
(`PenIK.solve_from_seeds`, `PenIK.pen_down_quat(pen_yaw)`), the left arm at the teleoperation home. The tip lies
85 mm beside the paper's −y edge, 45 mm from the paper centre line towards the arm base along x.

| Quantity | Value |
|---|---|
| Joints (rad), shoulder pan … wrist 3 | 0.5550, −1.5643, 1.3070, −1.3136, −1.5708, −1.0158 |
| IK | converged, 0.068 mm |
| Rig boundary margins | elbow 54.9°, wrist axis 0.166 m |
| Contacts of the right arm with the table top or the left arm | 0 |
| Paper pixels whose ray first hits something else (1920 × 1080 / 640 × 360) | 0 of 93,710 / 0 of 10,434 |
| Pixels showing the right arm without its base link | 82,494 / 9,176 |
| Distance of the nearest such pixel from the paper outline | 175 px / 59 px |

The occlusion is checked by a ray through every pixel centre from the camera position (`mj_multiRay`, every geom
group, the camera body excluded); the paper outline is the projection of the paper's top corners. The finger joints
are at the model's `qpos0` in the check. At the teleoperation home the pencil hangs beside the paper's far right
corner in the image; the paper, pencil and arm then form one bright component that reaches the image border, and
`PaperView.corners` returns the corners of another component.

## Method

Image coordinates (x, y) px have their origin at the image's top-left corner; pixel (row r, column c) has its centre at
(c + 0.5, r + 0.5). Grey is the luminance of `skimage.color.rgb2gray` (0.2125 R + 0.7154 G + 0.0721 B, in [0, 1]).
Paper raster coordinates are the continuous (row, column) of the graphite raster (`arrays/paper_tone`, 2376 × 1680
at 0.125 mm), pixel (i, j) centred at (i + 0.5, j + 0.5); the paper's corners are (0, 0), (0, 1680), (2376, 1680),
(2376, 0).

Corners (`PaperView.corners`):
1. Otsu threshold of the grey image; 4-connected bright components touching the image border (floor, robot parts)
   are dropped; the largest remaining component is the paper; its holes (the drawing) are filled.
2. Coarse corners: the component's outline, started at its point farthest from the centroid and simplified by
   Douglas-Peucker with the tolerance doubled from 1 px until four vertices remain.
3. Edge level: the mean of the paper's median grey (mask eroded by 3 px) and the table's (a ring 3–8 px outside);
   the interior is set to the paper's grey so that the drawing has no level crossing.
4. Sub-pixel edge points at that level (`find_contours`) within 3 px of a coarse side, without 5 % of the side's
   length (at least 3 px) at each end; one total least-squares line per side; corners are the intersections of
   consecutive lines, ordered clockwise from the one with the smallest x + y, which in `cam_high` is the order of the
   raster corners.

Rectification (`PaperView.rectify`): the homography from raster coordinates to image coordinates through the four
corner pairs (`skimage.transform.ProjectiveTransform.from_estimate`) maps every pixel centre of the drawing box window
(`SketchBox.rows` × `SketchBox.cols`, 0.125 mm) into the image, where the grey is read bilinearly
(`scipy.ndimage.map_coordinates`, order 1). `PaperView.darkness` applies the photometric map to that grey. Every call
detects the corners of its own image; `PaperView` keeps nothing between images.

Photometric map (`PhotometricMap`): piecewise-linear grey → darkness through knots of increasing grey and
non-increasing darkness, constant beyond the end knots.

## Calibration

`scripts/check_paper_view.py calibrate` writes the map of one camera mode into `configs/paper_view.json` (the maps of
other modes are kept). The calibration box is the drawing box of a square target at the canvas centre (10 cm, raster
rows 788–1588 and columns 440–1240). For each level D of 0, 0.05, …, 0.80 and for 0.85 the box is filled through
`PencilInk.update` with ideal tips (the arm at the survey pose): lines along the raster columns through the centre of
every raster row of the box, 1 mm per update so that each sub-step advances one raster pixel, alternately in opposite
directions and joined pressed, at the force F = −ln(1 − D / 0.85) · `saturation_graphite` · `paper_px_per_m` /
`wear_coefficient` (lines one pixel apart deposit F · `wear_coefficient` / `paper_px_per_m` graphite units on every
pixel); the last level uses the largest force, 40 N. The texture written by `PencilInk` is uploaded, the frame
rendered and rectified onto the box grid. A knot pairs the mean `paper_tone` / 255 with the mean rectified grey over
the box without 5 mm at each side, where the raster darkness is uniform (standard deviation 0 at every level).

| Level | Force (N) | Raster darkness | Grey, 1920 × 1080 | Grey, 640 × 360 | Grey std, 640 × 360 |
|---|---|---|---|---|---|
| 0 | 0 | 0.000 | 0.5848 | 0.5848 | 0.0000 |
| 0.05 | 0.19 | 0.051 | 0.5577 | 0.5578 | 0.0004 |
| 0.10 | 0.40 | 0.102 | 0.5322 | 0.5322 | 0.0002 |
| 0.15 | 0.62 | 0.149 | 0.5061 | 0.5063 | 0.0005 |
| 0.20 | 0.86 | 0.200 | 0.4823 | 0.4824 | 0.0004 |
| 0.25 | 1.11 | 0.251 | 0.4515 | 0.4517 | 0.0007 |
| 0.30 | 1.39 | 0.298 | 0.4280 | 0.4281 | 0.0007 |
| 0.35 | 1.70 | 0.349 | 0.4008 | 0.4010 | 0.0010 |
| 0.40 | 2.04 | 0.400 | 0.3762 | 0.3763 | 0.0007 |
| 0.45 | 2.41 | 0.451 | 0.3490 | 0.3492 | 0.0010 |
| 0.50 | 2.84 | 0.502 | 0.3218 | 0.3221 | 0.0012 |
| 0.55 | 3.33 | 0.549 | 0.2983 | 0.2986 | 0.0011 |
| 0.60 | 3.92 | 0.600 | 0.2709 | 0.2711 | 0.0012 |
| 0.65 | 4.63 | 0.651 | 0.2437 | 0.2440 | 0.0013 |
| 0.70 | 5.55 | 0.698 | 0.2193 | 0.2196 | 0.0014 |
| 0.75 | 6.85 | 0.749 | 0.1927 | 0.1930 | 0.0015 |
| 0.80 | 9.07 | 0.800 | 0.1655 | 0.1659 | 0.0017 |
| 0.85 | 40 | 0.851 | 0.1412 | 0.1414 | 0.0012 |

- Grey falls linearly with darkness: a line grey = 0.585 − 0.523 D fits the knots of both modes within 0.0023. The
  texture colour is linear in the tone (`PencilInk`) and the uniform headlight shading scales it.
- At 1920 × 1080 the grey over the inner box is uniform (standard deviation 0 to rounding at every level); at
  640 × 360 its standard deviation is up to 0.0017, mapped darkness up to 0.0031.
- A calibration takes 130–133 s per mode, almost all of it the 80,800 ink updates of each level.

## Interfaces

```python
# ur3_draw/runtime/paper_view.py
@dataclass(frozen=True)
class PhotometricMap:
    camera: str
    size: tuple[int, int]          # px: height, width of the camera mode
    grey: tuple[float, ...]        # knots, strictly increasing, in [0, 1]
    darkness: tuple[float, ...]    # darkness at each knot, non-increasing
    def darkness_of(self, grey: np.ndarray) -> np.ndarray: ...
    @staticmethod
    def fit(camera: str, size: tuple[int, int], grey: np.ndarray, darkness: np.ndarray) -> "PhotometricMap": ...
    @staticmethod
    def load(path: Path, camera: str, size: tuple[int, int]) -> "PhotometricMap": ...
    def save(self, path: Path) -> None: ...  # replaces the map of the same camera mode, keeps the others

class PaperView:
    def __init__(self, camera: str, size: tuple[int, int], calibration: PhotometricMap,
                 paper_shape: tuple[int, int]) -> None: ...  # camera "cam_high"; paper_shape: raster (rows, cols)
    paper_corners: np.ndarray  # (4, 2) raster (row, column) of the paper corners
    def corners(self, image: np.ndarray) -> np.ndarray: ...  # (4, 2) (x, y) px, detected, in paper_corners order
    def homography(self, corners: np.ndarray) -> ProjectiveTransform: ...  # raster (row, column) -> image (x, y)
    def rectify(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # grey on the box grid
    def darkness(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # darkness on the box grid
```

`configs/paper_view.json`: `{"maps": [{"camera", "height", "width", "grey", "darkness"}, …]}`, one entry per camera
mode, written by `scripts/check_paper_view.py calibrate`. `PaperView` raises `ValueError` for an image of another
shape or dtype than (height, width, 3) uint8, a calibration of another camera mode, a camera other than `cam_high`,
an outline that does not simplify to four vertices and a side with fewer than 10 edge points.

## Measurements

Measured on 2026-11-23 with MuJoCo 3.17.0 (`.venv`), EGL on the RTX 5090 while another user's training held
19–29 GB of it at 99 % load, load average 5–11 on 32 threads. Raw output: `runs/sketch/camera/` (`calibration_*.json`,
`measure_*.json`, logs, the frames of three calibration levels, the last frame of each episode with the projected
(blue) and detected (red) corners, and per episode a sheet of view darkness | raster darkness at each measured row).

Episodes: the four test targets of `data/generated/ur3/sketch_subject_v5/` (`ep_0`, 10 cm drawing box at the canvas
centre). The ink is rebuilt row by row from `obs/pen_tip_world` as `scripts/sketch_episode_video.py` does; at the
last row the rebuilt `paper_tone` equals the stored one (0 differing pixels in each episode).

### Corners

Detected against projected corners (the paper's top corners projected with the camera pose and field of view); mm is
the detected corner mapped to the paper through the homography of the projected corners. Ranges over the 16 episode
rows and the 18 calibration levels of a mode:

| Mode | Corner (raster) | Error (px) | Error on the paper (mm) |
|---|---|---|---|
| 1920 × 1080 | (0, 0), far left | 0.007 | 0.009 |
| | (0, C), far right | 0.048–0.070 | 0.036–0.051 |
| | (R, C), near right | 0.61–0.70 | 0.48–0.55 |
| | (R, 0), near left | 0.69–0.81 | 0.48–0.56 |
| 640 × 360 | (0, 0) | 0.095 | 0.30 |
| | (0, C) | 0.018–0.023 | 0.055–0.062 |
| | (R, C) | 0.30–0.32 | 0.71–0.76 |
| | (R, 0) | 0.11–0.15 | 0.22–0.31 |

- The near corners are detected beyond the top face by about the image extent of the paper's 0.5 mm thick side face
  facing the camera (0.62 and 0.67 px at 1920 × 1080), which faces the headlight more directly than the top and
  belongs to the bright component.
- MuJoCo maps the texture onto every face of the paper box, so a side face shows the whole texture minified and its
  grey follows the texture's mean: the near-corner error falls as the drawing darkens (corner (R, 0) at
  1920 × 1080: 0.81 px on blank paper, 0.69 px with the calibration box at 0.85; 0.79–0.80 px over the episode
  rows).
- Registration inside the drawing box (largest displacement of the box corners and centre between the detected and
  the projected homography): 0.37 mm at 1920 × 1080 and 0.35–0.36 mm at 640 × 360 over the episode rows, 0.32–0.38
  mm over the calibration levels.

### Darkness

View darkness (`PaperView.darkness` on the episode's drawing box) against the raster darkness (`paper_tone` / 255 on
the same grid), both blurred by σ (`BlurredTone.compare`); rows at 25, 50, 75 and 100 % of the episode.

1920 × 1080:

| Episode | Row (of T) | Raster mean | View mean | r, σ 1 / 2 / 4 mm | MAE, σ 1 / 2 / 4 mm |
|---|---|---|---|---|---|
| still_002 | 988 (3,952) | 0.0164 | 0.0164 | 0.9967 / 0.9992 / 0.9997 | 0.0010 / 0.0005 / 0.0004 |
| still_002 | 1,976 | 0.0266 | 0.0265 | 0.9983 / 0.9993 / 0.9996 | 0.0013 / 0.0009 / 0.0007 |
| still_002 | 2,963 | 0.0315 | 0.0315 | 0.9984 / 0.9993 / 0.9996 | 0.0015 / 0.0010 / 0.0008 |
| still_002 | 3,951 | 0.0360 | 0.0361 | 0.9986 / 0.9994 / 0.9997 | 0.0016 / 0.0011 / 0.0009 |
| still_012 | 984 (3,936) | 0.0141 | 0.0142 | 0.9949 / 0.9986 / 0.9995 | 0.0013 / 0.0007 / 0.0004 |
| still_012 | 1,968 | 0.0226 | 0.0226 | 0.9968 / 0.9987 / 0.9994 | 0.0017 / 0.0011 / 0.0007 |
| still_012 | 2,951 | 0.0274 | 0.0274 | 0.9972 / 0.9987 / 0.9994 | 0.0019 / 0.0014 / 0.0009 |
| still_012 | 3,935 | 0.0329 | 0.0330 | 0.9976 / 0.9989 / 0.9995 | 0.0021 / 0.0015 / 0.0010 |
| vermeer | 2,219 (8,877) | 0.0382 | 0.0385 | 0.9964 / 0.9991 / 0.9996 | 0.0025 / 0.0012 / 0.0007 |
| vermeer | 4,438 | 0.0708 | 0.0710 | 0.9982 / 0.9994 / 0.9997 | 0.0029 / 0.0015 / 0.0010 |
| vermeer | 6,657 | 0.0847 | 0.0847 | 0.9983 / 0.9993 / 0.9997 | 0.0034 / 0.0019 / 0.0011 |
| vermeer | 8,876 | 0.0985 | 0.0986 | 0.9980 / 0.9992 / 0.9997 | 0.0040 / 0.0023 / 0.0014 |
| camera | 2,576 (10,303) | 0.0476 | 0.0479 | 0.9976 / 0.9995 / 0.9998 | 0.0021 / 0.0010 / 0.0007 |
| camera | 5,151 | 0.0861 | 0.0858 | 0.9986 / 0.9995 / 0.9998 | 0.0026 / 0.0016 / 0.0012 |
| camera | 7,726 | 0.1049 | 0.1046 | 0.9989 / 0.9995 / 0.9998 | 0.0031 / 0.0021 / 0.0014 |
| camera | 10,302 | 0.1163 | 0.1161 | 0.9990 / 0.9995 / 0.9998 | 0.0032 / 0.0021 / 0.0015 |

640 × 360:

| Episode | Row (of T) | Raster mean | View mean | r, σ 1 / 2 / 4 mm | MAE, σ 1 / 2 / 4 mm |
|---|---|---|---|---|---|
| still_002 | 988 (3,952) | 0.0164 | 0.0166 | 0.9750 / 0.9942 / 0.9991 | 0.0034 / 0.0017 / 0.0007 |
| still_002 | 1,976 | 0.0266 | 0.0268 | 0.9868 / 0.9959 / 0.9991 | 0.0046 / 0.0027 / 0.0013 |
| still_002 | 2,963 | 0.0315 | 0.0318 | 0.9874 / 0.9956 / 0.9990 | 0.0053 / 0.0032 / 0.0016 |
| still_002 | 3,951 | 0.0360 | 0.0364 | 0.9891 / 0.9961 / 0.9991 | 0.0054 / 0.0033 / 0.0017 |
| still_012 | 984 (3,936) | 0.0141 | 0.0143 | 0.9600 / 0.9894 / 0.9979 | 0.0045 / 0.0024 / 0.0010 |
| still_012 | 1,968 | 0.0226 | 0.0228 | 0.9756 / 0.9918 / 0.9979 | 0.0061 / 0.0036 / 0.0017 |
| still_012 | 2,951 | 0.0274 | 0.0275 | 0.9789 / 0.9923 / 0.9979 | 0.0073 / 0.0044 / 0.0021 |
| still_012 | 3,935 | 0.0329 | 0.0333 | 0.9822 / 0.9933 / 0.9981 | 0.0073 / 0.0046 / 0.0022 |
| vermeer | 2,219 (8,877) | 0.0382 | 0.0385 | 0.9685 / 0.9921 / 0.9984 | 0.0084 / 0.0041 / 0.0016 |
| vermeer | 4,438 | 0.0708 | 0.0709 | 0.9848 / 0.9958 / 0.9988 | 0.0095 / 0.0049 / 0.0022 |
| vermeer | 6,657 | 0.0847 | 0.0843 | 0.9860 / 0.9952 / 0.9986 | 0.0116 / 0.0065 / 0.0029 |
| vermeer | 8,876 | 0.0985 | 0.0982 | 0.9828 / 0.9942 / 0.9983 | 0.0138 / 0.0078 / 0.0035 |
| camera | 2,576 (10,303) | 0.0476 | 0.0479 | 0.9782 / 0.9952 / 0.9992 | 0.0073 / 0.0036 / 0.0015 |
| camera | 5,151 | 0.0861 | 0.0852 | 0.9889 / 0.9962 / 0.9989 | 0.0091 / 0.0055 / 0.0031 |
| camera | 7,726 | 0.1049 | 0.1040 | 0.9911 / 0.9967 / 0.9990 | 0.0109 / 0.0069 / 0.0037 |
| camera | 10,302 | 0.1163 | 0.1154 | 0.9929 / 0.9971 / 0.9990 | 0.0101 / 0.0065 / 0.0038 |

- At σ 2 mm, 1920 × 1080 gives r ≥ 0.9986 and MAE ≤ 0.0023; 640 × 360 r ≥ 0.989 and MAE ≤ 0.0078, 3.0–3.6 times
  the MAE of 1920 × 1080 on the same row. At σ 1 mm the difference grows (r ≥ 0.994 against ≥ 0.960): a 640 × 360
  pixel covers 2.9 × 2.0 mm of paper at the box, a 1920 × 1080 pixel 0.96 × 0.66 mm.
- The mean darkness over the box agrees within 0.0003 at 1920 × 1080 and 0.0009 at 640 × 360. The drawings are light
  on the box (mean 0.014–0.116); the MAE at σ 2 mm is 1.8–5.0 % of the mean at 1920 × 1080 and 5.6–17 % at
  640 × 360.
- The sheets show the view as the raster blurred by the camera's pixel footprint; single hatch lines are not resolved
  at either mode.

### Time and memory

Per observation, median of 20 on the last frame (camera, 100 %), the upload a single one; the darkness time
includes the corner detection:

| Mode | Render (ms) | Corners (ms) | Darkness (ms) | Render + darkness (ms) | Texture upload (ms) | GPU memory of the process (MiB) |
|---|---|---|---|---|---|---|
| 1920 × 1080 | 2.59 | 82.9 | 102.3 | 105 | 1.49 | 346 |
| 640 × 360 | 1.38 | 15.5 | 43.5 | 45 | 2.28 | 298 |

The render is `CameraRenderer.render` (scene update, render, read, flip) of the `cam_high` context alone; the upload
is one `mjr_uploadTexture` of the 2048 × 2048 paper texture into that context. Corner detection dominates at
1920 × 1080 (labelling and contours of the whole image); the rectification samples the 640,000 pixels of the box grid.

## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`); each command opens one renderer and needs
`--min-free-mib` (default 2,048) of free device memory:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 1080 --width 1920 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 1080 --width 1920 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 360 --width 640 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 360 --width 640 --out-dir runs/sketch/camera
```

`calibrate` takes about 130 s, `measure` about 20 s per mode.
