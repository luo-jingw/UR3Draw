# Paper View

`PaperView` (`ur3_draw/runtime/paper_view.py`) reads the darkness of the drawing from one rendered `cam_high` image:
it detects the paper's four corners in the image, rectifies the paper onto the grid of the sketch's drawing box by the
homography of those corners, and maps rendered grey to darkness with the photometric calibration of the camera mode
(`PhotometricMap`, `configs/paper_view.json`). `scripts/check_paper_view.py` places the right arm at the survey pose,
writes the calibration and measures the view on stored sketch episodes against their graphite raster. Optionally the
image is first passed through a model of the real D435i colour sensor (`SensorModel`), and `PaperView` then divides
the image by a flat field of blank paper before the photometric map (→ Sensor model); both are off by default.

Files: `ur3_draw/runtime/paper_view.py`, `configs/paper_view.json`, `scripts/check_paper_view.py`; sensor model:
`ur3_draw/runtime/sensor_model.py`, `configs/sensor.json`, `configs/paper_view_sensor.json`,
`configs/paper_view_sensor_flat.json`, `configs/paper_view_sensor_flat_1920x1080.png`.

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
   are dropped; the paper is the largest remaining component whose holes-filled area is at least 0.9 of its convex
   hull's (`MIN_SOLIDITY`); its holes (the drawing) are filled. The paper's image is a convex quadrilateral; a lit
   floor seen between other objects is not (on Isaac Sim's `cam_high` image of `docs/isaac_rendering.md` → Current
   look: the floor patch between the arms 176,593 px at 0.756, the paper 95,785 px at 0.993). On the renders of this
   page the paper is the largest component either way (0.995 at 1920 × 1080, 0.986 at 640 × 360), and the corners on
   blank paper are unchanged (0.007, 0.07, 0.70, 0.81 px; 0.095, 0.023, 0.32, 0.155 px).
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
detects the corners of its own image; `PaperView` keeps nothing between images besides its flat field.

Photometric map (`PhotometricMap`): piecewise-linear grey → darkness through knots of increasing grey and
non-increasing darkness, constant beyond the end knots. Its largest grey knot (`paper_grey`) is the calibration's
blank paper.

Flat field (`PaperView(..., flat)`, optional): an image of blank paper taken by the same camera, sensor and pose.
`PaperView.flat_ratio` reads the image's grey and the flat's grey at the same image positions (the homography of the
image's corners) and divides them; `PaperView.darkness` then maps ratio × `paper_grey` instead of the grey. Shading
that the drawing image and the flat share cancels, and the corrected grey stays on the calibration's scale. The map
used with a flat field is fitted on flat-corrected grey (→ Sensor model → Calibration through the sensor).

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

## Sensor model

`SensorModel(settings, seed).apply(image)` (`ur3_draw/runtime/sensor_model.py`, settings `configs/sensor.json`) turns
an ideal 1920 × 1080 `cam_high` render into the image of the real D435i colour camera. It applies, in this order,
the effects that are on (each has its own `on` in the settings): lens distortion, optical blur, uneven light, tone,
noise; the result is quantised to uint8. With every effect off it returns the render unchanged. The settings carry
the camera mode they apply to (1080 × 1920, vertical field of view 42.57°); `ArmCameraSource` and
`check_paper_view.py` refuse a sensor of another size or field of view than their camera.

Every value is an assumption chosen inside the references of `docs/real_references.md` → Camera (no image of the
real camera at 1920 × 1080 is in the repository); the reference and what is assumed:

| Effect | Model and value | Reference | Assumed |
|---|---|---|---|
| Lens distortion | Brown radial: an ideal point at normalised coordinates p appears at p (1 + k1 \|p\|²), p = (x − 960, y − 540) / f, f = 1386.1 px (the 42.57° field of view); k1 = −0.0014: 0.97 px at the image corners, 0.02–0.30 px at the paper corners. The image is resampled bilinearly at the ideal position of each pixel (`LensModel.undistort`, fixed-point iteration) | stored coefficients zero, residual distortion "about 1 pixel at extremes" (\|k1\| ≈ 0.0014); datasheet ≤ 1.5 % (\|k1\| ≈ 0.024: 16.7 px at the image corners, 0.35–5.2 px at the paper corners) | the maintainer's magnitude; the sign (barrel) |
| Optical blur | Gaussian, σ 0.6 px per channel (FWHM 1.4 px) | no MTF published; diffraction (Airy diameter about 1.9 px at f/2) and defocus (≤ 1.3 px at 0.97 m) give 1–2 px FWHM | the value inside the range |
| Uneven light | multiplicative S = (1 + 0.05 u + 0.08 v)(1 − 0.10 ρ²), u, v from −1 to 1 across the image (right, down), ρ = 1 at the corners, S = 1 at the centre: 0.78–1.06 over the image (±15 %), 0.93–0.99 over the paper, 0.946–0.974 over the calibration box | real top frames: the table's brightness varies about ±15 % across the image away from the right edge, brighter downwards and to the right | the shape (plane times radial falloff); the real field mixes room light and lens shading |
| Tone | linear gain 184 / 149.13 = 1.234 on every channel: blank paper (render grey 0.5848, 149.1 DN) → 184 DN, 176 DN with the uneven light at the calibration box; graphite at darkness 0.85 (36.0 DN) → 44 DN; the dark table (40 DN) → 49 DN | printed chart under auto exposure (10 cameras): white 183–186 DN, black 46–50 DN; the curve between is not published | linear (no gamma); fixed exposure (real drift within an episode 0.16 / 0.64 DN p50 / p95) |
| Noise | Gaussian, σ 8.0 DN, independent per pixel and channel; the k-th image of a model draws from `np.random.default_rng([seed, k])` | temporal noise of the real 640 × 360 JPEG frames 1.78 DN (median, grey); independent channels average down to 0.669 σ in grey and a 640 × 360 pixel averages about 3 × 3 sensor pixels: 1.78 × 3 / 0.669 ≈ 8.0 DN | independent channels, no dependence on the signal |
| Quantisation | round to nearest, clip to 0–255 (always: the output is uint8) | 8-bit YUY2 output | — |

Not modelled: the YUY2 4:2:2 chroma subsampling and its BT.601 conversion, ISP sharpening, the spread of the
intrinsics between units (focal length 1357–1392 px, principal point within about ±15 / ±18 px; the corner
homography absorbs both), rolling shutter, fixed-pattern noise and auto exposure.

Seeds: `check_paper_view.py` uses 1 for `calibrate` (its level-0 frame is the flat field), 2 for `measure` and 3 for
the noise frames; `ArmCameraSource` starts a new model with its seed at every episode (`write_sketches.py` 4), so an
episode's noise does not depend on the episodes before it.

### Flat field and calibration through the sensor

`check_paper_view.py calibrate --sensor on` passes every calibration frame through the sensor (seed 1) and writes
three files: the map of the plain reading (`configs/paper_view_sensor.json`, sensor on, no flat field), the level-0
frame (blank paper) as the flat field (`configs/paper_view_sensor_flat_1920x1080.png`, 3.9 MB: the noise makes the
PNG nearly incompressible), and the map of flat-corrected grey (`configs/paper_view_sensor_flat.json`): per level the
mean of `flat_ratio` × the level-0 mean grey over the same inner box. The calibration of the ideal render
(`configs/paper_view.json`) is not touched. Knots at 1920 × 1080, k1 = −0.0014 (mapped darkness: mean and standard
deviation over the inner box of the fitted map applied to the level's own frame; per raster pixel, 0.125 mm):

| Level | Raster darkness | Grey, sensor | Flat-corrected grey | Mapped mean, plain / flat | Mapped std, plain / flat |
|---|---|---|---|---|---|
| 0 | 0.000 | 0.6924 | 0.6924 | 0.0071 / 0.0000 | 0.0105 / 0.0000 |
| 0.05 | 0.051 | 0.6602 | 0.6603 | 0.0514 / 0.0517 | 0.0184 / 0.0233 |
| 0.10 | 0.102 | 0.6299 | 0.6300 | 0.1013 / 0.1011 | 0.0179 / 0.0231 |
| 0.20 | 0.200 | 0.5710 | 0.5711 | 0.1982 / 0.1978 | 0.0179 / 0.0220 |
| 0.30 | 0.298 | 0.5065 | 0.5066 | 0.2977 / 0.2976 | 0.0179 / 0.0212 |
| 0.40 | 0.400 | 0.4451 | 0.4452 | 0.3993 / 0.3992 | 0.0182 / 0.0210 |
| 0.50 | 0.502 | 0.3812 | 0.3813 | 0.5023 / 0.5023 | 0.0179 / 0.0200 |
| 0.60 | 0.600 | 0.3206 | 0.3207 | 0.6001 / 0.6001 | 0.0169 / 0.0184 |
| 0.70 | 0.698 | 0.2594 | 0.2595 | 0.6981 / 0.6981 | 0.0175 / 0.0184 |
| 0.80 | 0.800 | 0.1959 | 0.1960 | 0.8008 / 0.8008 | 0.0177 / 0.0182 |
| 0.85 | 0.851 | 0.1672 | 0.1672 | 0.8436 / 0.8434 | 0.0111 / 0.0114 |

- The levels in between follow the same line: grey = 0.692 − 0.619 D fits all 18 knots of both maps within 0.0028.
  The sensor's grey is the ideal grey times 1.183–1.185 at every level: the tone gain 1.234 times the uneven light
  0.959 at the box. With k1 = −0.024 every knot is within 0.00015 of these.
- The map is constant beyond its end knots, so pixel noise that falls beyond the paper knot reads 0 and noise below
  it reads positive: blank paper reads 0.0071 on average, the darkest level 0.8436 for 0.851. With the flat field the
  flat's own noise adds to the image's, and the mapped standard deviation per raster pixel rises from 0.017–0.019 to
  0.018–0.023.
- A calibration through the sensor takes 164–165 s.

Feedback in the loop: `write_sketches.py --feedback camera` (with `--sensor on`, its default) passes every feedback
image through the sensor (`configs/sensor.json`, seed 4 per episode) and reads it with the flat field and the map of
flat-corrected grey; `--sensor off` is the ideal render read with `configs/paper_view.json`. A wiring check of
`ArmCameraSource` (one plan of air rows, blank paper; `runs/realism/round1/camera/smoke_arm_camera_sensor.py`): the ideal
paper patch is RGB (152, 149, 142) with no spread, the sensor's (179.8, 176.3, 168.0) with a standard deviation of
5.5–5.7 DN, and the blank paper reads 0.0000 without the sensor and 0.0093 on average with it. With noise 8.0 DN and
the map linear past its end knots, blank paper on the 512 × 512 grid of a 10 cm box reads −0.0002 on average as the
planner is handed it by default (signed) and +0.0113 clipped to [0, 1], with a pixel spread of 0.029 (32 images;
`docs/sketch_planning.md` → Camera-fed loop → Reading).

## Interfaces

```python
# ur3_draw/runtime/paper_view.py
@dataclass(frozen=True)
class PhotometricMap:
    camera: str
    size: tuple[int, int]          # px: height, width of the camera mode
    grey: tuple[float, ...]        # knots, strictly increasing, in [0, 1]
    darkness: tuple[float, ...]    # darkness at each knot, non-increasing
    paper_grey: float              # property: the largest grey knot, the calibration's blank paper
    def darkness_of(self, grey: np.ndarray) -> np.ndarray: ...
    @staticmethod
    def fit(camera: str, size: tuple[int, int], grey: np.ndarray, darkness: np.ndarray) -> "PhotometricMap": ...
    @staticmethod
    def load(path: Path, camera: str, size: tuple[int, int]) -> "PhotometricMap": ...
    def save(self, path: Path) -> None: ...  # replaces the map of the same camera mode, keeps the others

class PaperView:
    def __init__(self, camera: str, size: tuple[int, int], calibration: PhotometricMap,
                 paper_shape: tuple[int, int], flat: np.ndarray | None = None) -> None: ...
        # camera "cam_high"; paper_shape: raster (rows, cols); flat: (height, width, 3) uint8 blank paper or None
    paper_corners: np.ndarray  # (4, 2) raster (row, column) of the paper corners
    flat: np.ndarray | None  # (height, width) grey of the flat field
    def corners(self, image: np.ndarray) -> np.ndarray: ...  # (4, 2) (x, y) px, detected, in paper_corners order
    def homography(self, corners: np.ndarray) -> ProjectiveTransform: ...  # raster (row, column) -> image (x, y)
    def rectify(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # grey on the box grid
    def flat_ratio(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # grey / flat grey on the box grid
    def darkness(self, image: np.ndarray, box: SketchBox) -> np.ndarray: ...  # darkness on the box grid

# ur3_draw/runtime/sensor_model.py
@dataclass(frozen=True)
class SensorSettings:
    height: int; width: int; fovy_deg: float  # the camera mode
    distortion: DistortionSettings  # on, k1
    blur: BlurSettings  # on, sigma_px
    shading: ShadingSettings  # on, gradient_x, gradient_y, falloff
    tone: ToneSettings  # on, render_white_dn, paper_white_dn
    noise: NoiseSettings  # on, sigma_dn
    size: tuple[int, int]  # property: (height, width)
    @staticmethod
    def load(path: Path) -> "SensorSettings": ...

class LensModel:
    def __init__(self, k1: float, fovy_deg: float, size: tuple[int, int]) -> None: ...
    def distort(self, xy: np.ndarray) -> np.ndarray: ...  # (N, 2) ideal image px -> where the lens shows them
    def undistort(self, xy: np.ndarray) -> np.ndarray: ...  # the inverse

class SensorModel:
    def __init__(self, settings: SensorSettings, seed: int) -> None: ...
    lens: LensModel
    def apply(self, image: np.ndarray) -> np.ndarray: ...  # (H, W, 3) uint8 render -> (H, W, 3) uint8 sensor image
    def images(self) -> int: ...  # images applied so far (the next one's noise index)

# ur3_draw/sketch_planning/camera_source.py
SIGNED: str = "signed"; CLIP: str = "clip"; READINGS: tuple[str, str] = (SIGNED, CLIP)
class ArmCameraSource:
    def __init__(self, rig: DrawingRig, cell: Workcell, builder: GlideTargetBuilder, view: PaperView, capacity: int,
                 sensor: SensorSettings | None = None, sensor_seed: int = 0, reading: str = SIGNED) -> None: ...
    @staticmethod
    def on_grid(darkness: np.ndarray, px_per_m: float, shape: tuple[int, int], reading: str) -> np.ndarray: ...
        # darkness on the box grid -> (H, W) on the target's grid (`sample_on_grid`), as sampled or clipped to [0, 1]
```

`configs/paper_view.json` (the ideal render), `configs/paper_view_sensor.json` (sensor on) and
`configs/paper_view_sensor_flat.json` (sensor on, flat-corrected grey): `{"maps": [{"camera", "height", "width",
"grey", "darkness"}, …]}`, one entry per camera mode, written by `scripts/check_paper_view.py calibrate` (the latter
two with `--sensor on`). `configs/sensor.json`: `height`, `width`, `fovy_deg` and the blocks `distortion` (`on`,
`k1`), `blur` (`on`, `sigma_px`), `shading` (`on`, `gradient_x`, `gradient_y`, `falloff`), `tone` (`on`,
`render_white_dn`, `paper_white_dn`), `noise` (`on`, `sigma_dn`). `PaperView` raises `ValueError` for an image or flat
field of another shape or dtype than (height, width, 3) uint8, a calibration of another camera mode, a camera other
than `cam_high`, an outline that does not simplify to four vertices, a side with fewer than 10 edge points and a flat
field of grey 0 inside the box; `SensorModel.apply` for an image of another size than its settings'.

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

### With the sensor model

Measured on 2026-11-24 with MuJoCo 3.17.0 (`.venv`), EGL on the RTX 5090 with about 32 GB of it free, at
1920 × 1080 on the episodes and rows above. Raw output: `runs/realism/round1/camera/` (`off/`: sensor off; `on/`: the sensor
of `configs/sensor.json`, k1 = −0.0014; `k024/`: the same with k1 = −0.024, `sensor_k1_-0.024.json`, calibrated into
its own files there; tables `phase4_tables.py`, clamp share `clip_bias.py`). Each sensor setting has its own
calibration through the same sensor (→ Sensor model); `measure --sensor on` reads every frame twice, plain (map of
the sensor, no flat field) and with the flat field.

Sensor off reproduces the sections above exactly: the calibration's 18 levels and `configs/paper_view.json` bit for
bit, and every corner, mean, MAE, r and SSIM of the 16 rows equal to `runs/sketch/camera/measure_1920x1080.json`.

Corners (16 episode rows): with distortion the expected corner is the projected one moved by the lens, and the mm
errors map image points to the paper through `LensModel.undistort` before the homography of the projected corners;
the box error is the largest displacement on the paper of the box corners and centre read through the homography of
the detected corners.

| Sensor | Corner (raster) | Error (px) | Error (mm) | Box error (mm) |
|---|---|---|---|---|
| off | (0, 0), far left | 0.01 | 0.01 | 0.37 |
| | (0, C), far right | 0.07 | 0.05 | |
| | (R, C), near right | 0.68–0.69 | 0.54–0.55 | |
| | (R, 0), near left | 0.79–0.80 | 0.55–0.56 | |
| on, k1 −0.0014 | (0, 0) | 0.03–0.06 | 0.05–0.08 | 0.38–0.39 |
| | (0, C) | 0.06–0.09 | 0.04–0.06 | |
| | (R, C) | 0.75–0.77 | 0.60–0.61 | |
| | (R, 0) | 0.78–0.81 | 0.54–0.56 | |
| on, k1 −0.024 | (0, 0) | 0.08–0.12 | 0.06–0.09 | 0.45–0.47 |
| | (0, C) | 0.06–0.09 | 0.08–0.12 | |
| | (R, C) | 0.80–0.83 | 0.64–0.66 | |
| | (R, 0) | 0.88–0.92 | 0.58–0.60 | |

- With k1 = −0.0014 the corner errors change by at most 0.09 px and the box error by at most 0.02 mm; the near
  corners keep the offset of the paper's side face.
- k1 = −0.024 moves the paper corners by 0.35–5.2 px, but the paper's edges bow by at most 0.19 px from the lines
  through the moved corners (the paper lies within 0.68 of the half diagonal from the image centre), so the
  homography of the four detected corners absorbs nearly all of the distortion: the registration inside the box
  grows from 0.37–0.39 to 0.45–0.47 mm.

Darkness, all 16 rows (r and MAE: `BlurredTone` at σ 1 / 2 / 4 mm, the smallest r and the largest MAE; mean: view
− raster mean on the box; grid: as `FeedbackReading`, on the 512-pixel target grid, MAE, smallest r, and the dark bias
over the ink ≥ 0.4):

| Sensor | Reading | r, σ 1 / 2 / 4 mm | MAE, σ 1 / 2 / 4 mm | View − raster mean | Grid MAE | Grid r | Dark bias |
|---|---|---|---|---|---|---|---|
| off | plain | 0.9949 / 0.9986 / 0.9994 | 0.0040 / 0.0023 / 0.0015 | −0.0002 … +0.0003 | 0.0068–0.0260 | 0.878 | −0.200 … −0.054 |
| on, k1 −0.0014 | plain | 0.9817 / 0.9891 / 0.9878 | 0.0104 / 0.0080 / 0.0071 | +0.0026 … +0.0066 | 0.0142–0.0328 | 0.842 | −0.219 … −0.057 |
| on, k1 −0.0014 | flat | 0.9834 / 0.9950 / 0.9981 | 0.0105 / 0.0093 / 0.0084 | +0.0043 … +0.0084 | 0.0159–0.0331 | 0.828 | −0.216 … −0.057 |
| on, k1 −0.024 | plain | 0.9791 / 0.9879 / 0.9871 | 0.0111 / 0.0083 / 0.0073 | +0.0027 … +0.0066 | 0.0144–0.0332 | 0.833 | −0.224 … −0.058 |
| on, k1 −0.024 | flat | 0.9811 / 0.9940 / 0.9977 | 0.0109 / 0.0096 / 0.0086 | +0.0044 … +0.0084 | 0.0161–0.0334 | 0.819 | −0.217 … −0.057 |

Per row at σ 2 mm, k1 = −0.0014 (plain / flat field):

| Episode | Row | Raster mean | View mean | r | MAE | Dark bias |
|---|---|---|---|---|---|---|
| still_002 | 988 | 0.0164 | 0.0227 / 0.0244 | 0.9905 / 0.9953 | 0.0072 / 0.0085 | −0.211 / −0.205 |
| still_002 | 3,951 | 0.0360 | 0.0419 / 0.0434 | 0.9973 / 0.9985 | 0.0074 / 0.0084 | −0.057 / −0.057 |
| still_012 | 984 | 0.0141 | 0.0206 / 0.0225 | 0.9891 / 0.9950 | 0.0074 / 0.0088 | −0.191 / −0.188 |
| still_012 | 3,935 | 0.0329 | 0.0386 / 0.0401 | 0.9964 / 0.9976 | 0.0076 / 0.0086 | −0.067 / −0.065 |
| vermeer | 2,219 | 0.0382 | 0.0424 / 0.0444 | 0.9938 / 0.9964 | 0.0074 / 0.0075 | −0.219 / −0.216 |
| vermeer | 8,876 | 0.0985 | 0.1011 / 0.1028 | 0.9979 / 0.9985 | 0.0078 / 0.0071 | −0.091 / −0.087 |
| camera | 2,576 | 0.0476 | 0.0529 / 0.0537 | 0.9962 / 0.9976 | 0.0061 / 0.0072 | −0.187 / −0.189 |
| camera | 10,302 | 0.1163 | 0.1203 / 0.1209 | 0.9987 / 0.9991 | 0.0062 / 0.0073 | −0.072 / −0.076 |

- With the sensor, r at σ 2 mm falls from ≥ 0.9986 to ≥ 0.989 (plain) and ≥ 0.995 (flat field), and the MAE at
  σ 2 mm rises from 0.0005–0.0023 to 0.0061–0.0080 (plain) and 0.0071–0.0093 (flat field), the same on light and
  dark drawings: it is mostly an offset, every reading 0.003–0.008 darker than the raster.
- The flat field removes the uneven light across the box: r at σ 4 mm rises from 0.988–0.999 to 0.998–0.9997. It adds
  the flat's own noise, which raises the offset by about 0.002.
- The offset is the map's clamp at the paper knot (→ Sensor model). On the last rows, with the map's end segments
  extended linearly (noise keeps zero mean; darkness clipped to [0, 1] after the 2 mm blur), the flat-field reading's
  offset falls from +0.0043 … +0.0074 to +0.0008 … +0.0015 and its MAE at σ 2 mm from 0.0071–0.0086 to
  0.0029–0.0041; the plain reading's MAE falls to 0.0049–0.0063, the rest being the uneven light (`clip_bias.py`):

| Episode | Reading | Offset, clamped / extended | MAE σ 2 mm, clamped / extended | r σ 2 mm, clamped / extended |
|---|---|---|---|---|
| still_002 | plain | +0.0060 / +0.0029 | 0.0074 / 0.0049 | 0.9973 / 0.9971 |
| still_002 | flat | +0.0074 / +0.0015 | 0.0084 / 0.0029 | 0.9985 / 0.9987 |
| still_012 | plain | +0.0056 / +0.0024 | 0.0076 / 0.0050 | 0.9964 / 0.9961 |
| still_012 | flat | +0.0072 / +0.0010 | 0.0086 / 0.0031 | 0.9976 / 0.9977 |
| vermeer | plain | +0.0027 / +0.0007 | 0.0078 / 0.0063 | 0.9979 / 0.9978 |
| vermeer | flat | +0.0043 / +0.0008 | 0.0071 / 0.0041 | 0.9985 / 0.9985 |
| camera | plain | +0.0040 / +0.0021 | 0.0062 / 0.0049 | 0.9987 / 0.9986 |
| camera | flat | +0.0047 / +0.0008 | 0.0073 / 0.0037 | 0.9991 / 0.9991 |

- Over the ink's dark pixels the reading stays 0.05–0.22 lighter than the ink with or without the sensor (the camera
  pixel averages lines with their gaps); the sensor makes it up to 0.033 lighter still.
- k1 = −0.024 against −0.0014: r at σ 2 mm lower by 0.0002–0.0012, MAE higher by 0.0001–0.0006.

Noise of blank paper (32 frames of one render, ITU-R 601 luma, per-pixel standard deviation over the frames; 79,488
paper pixels, 8,676 after 3 × 3 block means; mean luma 176.7 DN), against the real top camera
(`docs/real_references.md` → Camera: real top camera images):

| | Model, 1920 × 1080 | Model, 3 × 3 block means (640 × 360) | Real, 640 × 360 JPEG |
|---|---|---|---|
| Median (DN) | 3.52 | 1.22 | 1.78 (1.69–1.92 in the 160–192 DN bins) |
| 90th percentile (DN) | 4.11 | 1.42 | 2.19 |

The noise is independent per channel, so it averages in the luma (weights 0.299, 0.587, 0.114: σ × 0.669 = 3.61 DN)
as well as over the 3 × 3 block: the model's 640 × 360 noise is 0.68 of the real one. k1 = −0.024 gives the same
noise.

Time per image (median of 20, CPU of one process): `SensorModel.apply` 191 ms; `PaperView.darkness` 99–101 ms plain
and 118–130 ms with the flat field; render 2.9 ms; GPU memory of the process 346 MiB as without the sensor.

The tables above were measured with noise σ 5.4 DN and a map held constant past its end knots. Two changes followed:
`PhotometricMap.darkness_of` is linear past its end knots along the end segments (pixel noise about the paper's grey
keeps a zero mean, so blank paper no longer reads as drawn; values may leave [0, 1]), and the sensor's noise is 8.0 DN
per channel, so that the grey after 3 × 3 block means matches the real 1.78 DN. Readers on the target's grid blur
before any clip: `ArmCameraSource.drawn` hands the loop planner sample_on_grid(darkness) as it is (`--reading signed`,
the default) or clipped to [0, 1] (`--reading clip`; `docs/sketch_planning.md` → Camera-fed loop → Reading), and
the grid measures of `check_paper_view.py measure` read it the same way (`--grid-reading signed|clip`, signed by
default); `sample_on_grid` blurs with `BlurredTone.blur_values`, the same blur without the range check. The
blurred-tone scores of `measure` are of the darkness clipped before blurring. Recalibrated and measured again, the
grid measures with the clipped reading (`runs/realism/round1/camera/on8/`, `recal_noise8.sh`):

| Sensor setting | Reading | Grid MAE | Grid r | Dark bias (ink ≥ 0.4) |
|---|---|---|---|---|
| noise 5.4 DN, clamped map | plain | 0.0142–0.0328 | 0.842–0.955 | −0.219 … −0.057 |
| noise 5.4 DN, clamped map | flat | 0.0159–0.0331 | 0.828–0.952 | −0.216 … −0.057 |
| noise 8.0 DN, unclamped map | plain | 0.0155–0.0340 | 0.813–0.949 | −0.227 … −0.057 |
| noise 8.0 DN, unclamped map | flat | 0.0178–0.0351 | 0.780–0.946 | −0.224 … −0.056 |

Grid measures: the reading and the ink sampled on the target's grid (`sample_on_grid`, 0.25 mm blur), as the loop
planner sees them with `--reading clip`. Blank-paper noise at 8.0 DN: 5.21 / 6.08 DN median / p90 at 1920 × 1080,
1.77 / 2.06 DN after 3 × 3 block means (real 1.78 / 2.19). With the sensor off the measurement is unchanged (every
non-timing field equal).

## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`); each command opens one renderer and needs
`--min-free-mib` (default 2,048) of free device memory:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 1080 --width 1920 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 1080 --width 1920 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 360 --width 640 --out-dir runs/sketch/camera
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 360 --width 640 --out-dir runs/sketch/camera
# sensor model (1920 x 1080 only): writes configs/paper_view_sensor.json, _sensor_flat.json, _sensor_flat_1920x1080.png
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 1080 --width 1920 --out-dir runs/realism/round1/camera/on --sensor on
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py measure --height 1080 --width 1920 --out-dir runs/realism/round1/camera/on --sensor on
# another sensor setting into its own calibration files
MUJOCO_GL=egl .venv/bin/python scripts/check_paper_view.py calibrate --height 1080 --width 1920 --out-dir runs/realism/round1/camera/k024 \
    --sensor on --sensor-config runs/realism/round1/camera/k024/sensor_k1_-0.024.json --map runs/realism/round1/camera/k024/paper_view_sensor.json \
    --flat-map runs/realism/round1/camera/k024/paper_view_sensor_flat.json --flat-image runs/realism/round1/camera/k024/paper_view_sensor_flat_1920x1080.png
```

`calibrate` takes about 130 s (160–165 s on 2026-11-24, with or without the sensor), `measure` about 20 s per mode
(about 45 s with the sensor: two readings per row and the noise frames). `measure` takes the same `--sensor-config`,
`--map`, `--flat-map` and `--flat-image` as the `calibrate` it reads.
