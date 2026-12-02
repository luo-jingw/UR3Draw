# UR3 Pencil

The pencil is the third tool of the UR3 drawing scene, beside the pen (`docs/ur3_generator.md`) and the brush
(`docs/ur3_brush.md`). A vertical pencil in a compliant holder deposits graphite along its path in proportion to the
normal force and the sliding length. The graphite of each paper pixel turns into a darkness that saturates, and the
darkness is shown through the paper texture that `cam_high` and the right wrist camera render. The arm, IK, rig
limits and canvas fit are those of the pen: the pencil tip is the same site at the same offset.

Files: `configs/pencil.json`, `configs/pencil_reference.json`, `ur3_draw/config/pencil_config.py`,
`configs/pencil_grades.json`, `ur3_draw/config/pencil_grade.py`, `configs/pencil_layers.json`,
`configs/pencil_grades_reference.json`, `configs/pencil_layers_reference.json`, `ur3_draw/pencil/graphite_canvas.py`,
`ur3_draw/pencil/pencil_tip.py`, `ur3_draw/runtime/pencil_setup.py`,
`ur3_draw/runtime/pencil_ink.py`, `ur3_draw/scene/scene_factory.py` (`pencil_scene`),
`ur3_draw/runtime/drawing_rig.py` (tool `"pencil"`), `ur3_draw/runtime/ink_model.py` (`InkRecord.paper_tone`),
`ur3_draw/runtime/episode_runner.py`, `ur3_draw/runtime/canonical_output.py`, `scripts/probe_pencil.py`.

## Pencil in the scene

`SceneFactory.pencil_scene(canvas, pencil)` builds the workcell, the pencil on the right arm, the textured paper and
`gravcomp` 1 on every arm and gripper body, as the pen's `drawing_scene`. The pencil is added by `PenSpecBuilder` with
a `PenConfig` of the pencil's `tip_offset`, `diameter`, `length` and `rgba`. The paper texture is sized by
`paper_texture_size` from the `GraphiteCanvas` over the paper. The scene has no ink-dot pool.

| Element | Content |
|---|---|
| Tip site `right/pen_tip` | 0.05 m beyond the pinch site, pinch-site orientation; site 6, as in the pen and brush scenes |
| Pencil `right/pen` | cylinder of diameter 7.5 mm from the tip back 130 mm to 80 mm behind the pinch site (the pen body's end); colour (0.93, 0.74, 0.16); geom 91, group 2, contype 0, conaffinity 0, no mass |
| Paper | geom `paper` with material and 2D texture `paper_ink`, 2048 × 2048 texels, flat (247, 243, 232) when compiled |
| Gripper closure | pad gap = pencil diameter 7.5 mm: `gripper_pen_ctrl` 0.887764, closure command 0.953310 |

The pencil scene has 33 bodies, 124 geoms and 3 textures. Both arms' `ArmIndex` equal those of the pen drawing scene.
`DrawingScene.pencil_geom_id` is the pencil geom; it is −1 in the pen and brush scenes, and `tuft_geom_id` is −1 in
the pencil scene.

## Configuration

`configs/pencil.json` (`PencilConfig`; `load` requires exactly these keys, `save` writes them all):

| Field | Value | Meaning and source of the value |
|---|---|---|
| `tip_offset` | 0.05 m | tip site beyond the pinch site, the pen's |
| `diameter` | 0.0075 m | held diameter, a pencil's (about 7–8 mm) |
| `length` | 0.13 m | visible length back from the tip; the body ends 80 mm behind the pinch site, where the pen and brush bodies end |
| `rgba` | (0.93, 0.74, 0.16, 1) | yellow pencil body |
| `holder_stiffness` | 4000 N/m | force F = 4 N per mm of press depth: 2–16 N at depths of 0.5–4 mm; stiffer than the 2,000 N/m of the measurements below so that subject sketches spend fewer rows pressing in and out (`docs/sketch_planning.md` → Loop planner → Holder stiffness) |
| `max_depth` | 0.010 m | depths above it give its force, 40 N |
| `tip_radius` | 0.0003 m | contact disc radius; lines 0.625 mm wide on the raster |
| `wear_coefficient` | 2500 per N per m | graphite units deposited per N of force per m of sliding |
| `min_slide` | 1e−5 m | sliding length counted for a stationary deposit (plunge and rise) |
| `saturation_graphite` | 1.0 | graphite units per pixel of the darkness scale |
| `max_darkness` | 0.85 | darkness of saturated graphite, below black (graphite sheen) |
| `graphite_rgb` | (0.10, 0.10, 0.11) | texture colour at darkness 1 |
| `paper_px_per_m` | 8000 | graphite raster: 0.125 mm per pixel, 2376 × 1680 px over the A4 paper |
| `wear_model` | "archard" | how a worn tip grows when tips wear (section Tip wear and stations): "archard" (worn cone, the default) or "graphite" (per graphite unit, `dull_rate`; `write_sketches.py --wear-model graphite`) |
| `cone_half_angle_deg` | 10.0 | half-angle of the sharpened lead's cone, read by the archard model; assumption inside the references' 8.5–11.5° (`docs/real_references.md` → Pencil) |

Records written before `wear_model` and `cone_half_angle_deg` existed (the `generation` attribute of earlier
canonical files, read by `scripts/sketch_episode_video.py` and `scripts/check_paper_view.py`) build with the dataclass
defaults "graphite" and 10.0, the model they were drawn with.

The measurements in the sections below were made with the holder at 2,000 N/m. The graphite model depends on the
force, not the depth, so the force calibration holds at any stiffness; the depth of a given force halves at
4,000 N/m, and a given depth error means twice the force error.

`force(d)` = `holder_stiffness` · clip(d, 0, `max_depth`) (N); `depth_for(F)` = F / `holder_stiffness` for F in
[0, 20] N.

Literature anchors (`Research/topics/robot-painting-reproduction/survey.md` and `papers.md`, snapshot 2026-11-20):

- Piktor-o-bot (IMEKO 2024 / Measurement: Sensors 2025; marked † in `papers.md`, its metadata or content not fully
  verified there): a robot pencil gives about 4 stable grey levels between 2 and 16 N.
- Sousa & Buchanan (Graphics Interface 1999, Computer Graphics Forum 2000): graphite accumulates per paper position,
  the deposit depends on tip shape, pressure and hardness, and tone saturates with the accumulated lead.

The deposit and saturation parameters are set so that one pass at 8 N (the middle of 2–16 N on a log scale) gives a
core darkness of 0.41, about half of `max_darkness`, and one pass at 2, 4, 8 and 16 N gives 0.13, 0.24, 0.41 and
0.62: four levels at least 0.1 apart (section Probe: single lines). Only the ratio `wear_coefficient` /
`saturation_graphite` changes the darkness.

## Graphite model

`GraphiteCanvas(centre_xy, size_xy, px_per_m, config)` (`ur3_draw/pencil/graphite_canvas.py`) holds graphite units
per pixel (float64) on the grid of `PaperRaster`: rows along world +x, columns along world +y, round(size · px_per_m)
pixels per side, pixel (i, j) centred at continuous (i + 0.5, j + 0.5) of `world_to_px`.

- `deposit(centre_xy, force, slide)`: `wear_coefficient` · force · max(slide, `min_slide`) units, spread evenly over
  the n pixels whose centres lie within `tip_radius` of `centre_xy` (boundary included). n counts disc pixels off the
  paper as well; their share is not recorded. It returns the slices of the touched on-paper pixels. At 0.3 mm and
  8 px/mm the disc holds 16–21 pixels depending on the centre's position in the pixel.
- `tone(rows, cols)`: darkness D = `max_darkness` · (1 − exp(−g / `saturation_graphite`)), float32 in [0, 0.85], of a
  window (the whole raster by default); `tone_uint8` = round(255 · D). Both are pure reads; `deposit` is the only
  writer and `reset` clears the field.

The deposit is linear in force × sliding length and graphite adds, so N passes at force F leave the graphite of one
pass at N · F: the probe gives equal darkness for 2 N × 2 passes and 4 N × 1 pass (0.239), and for 4 N × 2 and
8 N × 1 (0.408). The graphite a line leaves does not depend on the row spacing, because each deposit counts its own
sliding length.

## Runtime

`PencilInk(model, texture_id, pencil_geom_id, canvas, frame, config)` (`ur3_draw/runtime/pencil_ink.py`) implements
`InkModel`. Press depth d = paper-top height − tip-site z; the pencil is pressed when d > 0. Per `update` with the
post-step tip (the yaw is not used):

1. 8 sub-steps (`INK_SUBSTEPS` of `brush_ink.py`) from the previous step's tip, one for the first update after
   `reset`. The tip xy is interpolated. The depth is interpolated while pressed at both ends; otherwise the
   sub-steps before the last have depth 0 and the last has the step's depth.
2. Each pressed sub-step deposits at its xy with F = `force(depth)` and slide = |xy − xy_prev| / 8, the xy length of
   each sub-step; the first update after `reset` has slide 0 and counts `min_slide`.
3. The texels over the touched pixels' bounding box are written into `model.tex_data`. Each texel shows the raster
   pixel under its centre (the mapping of `BrushInk`): with T = `tone_uint8` of that pixel and a = T / 255, texel =
   round(paper · (1 − a) + 255 · `graphite_rgb` · a) per channel (float64, half to even). The texture thus shows the
   recorded `paper_tone`. `texture_id` is returned when a deposit touched the raster.
4. The pencil geom moves back along its axis by the step's depth clipped to [0, `max_depth`], so its lower end stays
   at the paper top while the tip site lies below it. `kinematics` is returned when it moved.
5. Recorded: press depth after the step (0 in the air).

`count()` counts the updates with a pressed sub-step. `coverage` is the share of points on raster pixels holding
graphite. `PencilInk` owns the sub-step state, its `GraphiteCanvas`, the paper texture's `model.tex_data`, the
pencil geom's `geom_pos` and the step records.

`Workcell(root, brush, pencil=None)` holds the pencil config of the pencil tool (`configs/pencil.json`, constant
`PENCIL` in `drawing_rig.py`). `DrawingRig.tool_scene` and `tool_ink` with tool `"pencil"` build `pencil_scene` and
`PencilInk`; they raise `ValueError` when the workcell has no pencil. `TOOLS` is ("pen", "brush", "pencil").

### Episode outputs

Pencil episodes carry the pen episode keys, without `arrays/ink_dots_xyz`, plus:

| Key | Shape, dtype | Content |
|---|---|---|
| `arrays/press_depth` | (T,) float64 | m, after each step, 0 in the air |
| `arrays/paper_tone` | (2376, 1680) uint8 | final darkness round(255 · D), rows along world +x, uncompressed (3.99 MB) |
| `obs/ink_count` | (T,) int32 | pressed updates before row t |

`InkRecord.paper_tone` is None for the pen and the brush, so their episodes have no `paper_tone`. The canonical
file's robot is `ur3_ag105145_pencil` and its `generation` attribute is `{"tool": "pencil", "pencil": <PencilConfig
fields>}` (`UR3CanonicalOutput(path, language, backend_config, None, pencil=pencil)`); a brush and a pencil together
raise `ValueError`.

## Interfaces

```python
# ur3_draw/config/pencil_config.py
PencilConfig(tip_offset, diameter, length, rgba, holder_stiffness, max_depth, tip_radius, wear_coefficient,
             min_slide, saturation_graphite, max_darkness, graphite_rgb, paper_px_per_m,
             wear_model: str = GRAPHITE_WEAR, cone_half_angle_deg: float = CONE_HALF_ANGLE_DEG)
GRAPHITE_WEAR = "graphite"; ARCHARD_WEAR = "archard"; WEAR_MODELS = (GRAPHITE_WEAR, ARCHARD_WEAR)
CONE_HALF_ANGLE_DEG = 10.0
    def force(self, depth: float) -> float: ...  # N, holder_stiffness * clip(depth, 0, max_depth)
    def depth_for(self, force: float) -> float: ...  # m, inverse on [0, holder_stiffness * max_depth]
    @staticmethod
    def load(path: Path) -> "PencilConfig": ...
    def save(self, path: Path) -> None: ...

# ur3_draw/config/pencil_grade.py
@dataclass(frozen=True)
class PencilGrade:
    name: str; wear_coefficient: float; saturation_graphite: float; max_darkness: float
    graphite_rgb: tuple[float, float, float]; sharp_tip_radius: float; dull_rate: float; max_tip_radius: float
    sharpen_shortening: float; archard_rate: float; lead_radius: float
    def apply(self, config: PencilConfig) -> PencilConfig: ...  # graphite fields, tip_radius = sharp_tip_radius
    @staticmethod
    def load_all(path: Path) -> dict[str, "PencilGrade"]: ...

# ur3_draw/pencil/pencil_tip.py
TipState(grade: str, radius: float, length: float)
class PencilTip:
    def __init__(self, grade: PencilGrade, length: float, wear_model: str, cone_half_angle_deg: float) -> None: ...
    @staticmethod
    def fixed(config: PencilConfig) -> "PencilTip": ...  # never wears
    def state(self) -> TipState: ...
    def wear(self, graphite: float) -> None: ...  # by wear_model (section Tip wear and stations)
    def sharpen(self) -> None: ...

# ur3_draw/pencil/graphite_canvas.py
class GraphiteCanvas:
    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float, config: PencilConfig) -> None: ...
    shape: tuple[int, int]  # property: rows along world +x, columns along world +y
    def reset(self) -> None: ...
    def deposit(self, centre_xy: np.ndarray, force: float, slide: float) -> tuple[slice, slice]: ...
    def tone(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray: ...  # float32 darkness
    def tone_uint8(self, rows: slice = WHOLE, cols: slice = WHOLE) -> np.ndarray: ...  # round(255 * darkness)
    def world_to_px(self, xy: np.ndarray) -> np.ndarray: ...  # continuous (row, column)

# ur3_draw/runtime/pencil_ink.py
class PencilInk:  # InkModel
    def __init__(self, model: mujoco.MjModel, texture_id: int, pencil_geom_id: int, canvas: CanvasConfig,
                 frame: PainterFrame, config: PencilConfig) -> None: ...

# ur3_draw/scene/scene_factory.py
DrawingScene(arm_scene, ink_geom_ids, canvas, paper_texture_id, tuft_geom_id, pencil_geom_id)
class SceneFactory:
    def pencil_scene(self, canvas: CanvasConfig, pencil: PencilConfig) -> DrawingScene: ...

# ur3_draw/runtime/drawing_rig.py
class Workcell:
    def __init__(self, root: Path, brush: BrushConfig, pencil: PencilConfig | None = None) -> None: ...

# ur3_draw/runtime/canonical_output.py
class UR3CanonicalOutput:
    def __init__(self, path: Path, language: str, backend_config: UR3BackendConfig, brush: BrushConfig | None,
                 pencil: PencilConfig | None = None) -> None: ...
```

State ownership: `GraphiteCanvas` owns the graphite field. `PencilInk` owns its canvas, the sub-step state, the paper
texture's `model.tex_data`, the pencil geom's `geom_pos` and the step records. The grade parameters live in
`configs/pencil_grades.json`; the per-grade layer tables in `configs/pencil_layers.json`, written by
`scripts/probe_pencil.py` (section Grades); the reference grade set in `configs/pencil_grades_reference.json` and
`configs/pencil_layers_reference.json` (section Grades → Reference grade set).

## Measurements

Measured on 2026-11-21 with MuJoCo 3.17.0 (`.venv`), code at `8658833`, EGL on the RTX 5090 (idle apart from these
runs), load average below 4 on 32 threads. Raw output: `runs/sketch/phase1/` (`probe/`, `arm/`, `regression/`, scratch tools in
`scripts/`).

### Probe: single lines

`scripts/probe_pencil.py` drives the episodes' own `PencilInk` on the pencil scene with ideal tips, on the CPU
without the arm. A line from a to b at depth d = `depth_for(F)` is one row at the paper top above a, the plunge at
0.5 mm per row, the line at 1 mm per row, the rise at 0.5 mm per row and one row 5 mm above b. The 30 mm line runs
along view right (world +y), 0.3 px off the raster grid across and along the line. Each force is drawn 6 times over
the same path in the same direction. Core darkness is the darkness of the raster row nearest the line centre, mean
over the line without 5 mm at each end (`lines.json`, `lines.png`):

| Force (N) | Depth (mm) | 1 pass | 2 passes | 3 passes | 4 passes | 5 passes | 6 passes |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 0.067 | 0.129 | 0.184 | 0.239 | 0.286 | 0.329 |
| 2 | 1 | 0.129 | 0.239 | 0.329 | 0.408 | 0.478 | 0.533 |
| 4 | 2 | 0.239 | 0.408 | 0.533 | 0.624 | 0.686 | 0.733 |
| 6 | 3 | 0.329 | 0.533 | 0.655 | 0.733 | 0.776 | 0.808 |
| 8 | 4 | 0.408 | 0.624 | 0.733 | 0.788 | 0.820 | 0.835 |
| 10 | 5 | 0.478 | 0.686 | 0.776 | 0.820 | 0.835 | 0.843 |
| 12 | 6 | 0.533 | 0.733 | 0.808 | 0.835 | 0.843 | 0.847 |
| 14 | 7 | 0.580 | 0.765 | 0.824 | 0.843 | 0.847 | 0.851 |
| 16 | 8 | 0.624 | 0.788 | 0.835 | 0.847 | 0.847 | 0.851 |

Width, cross integral (sum of darkness across the line times the pixel size) and the caps, one pass:

| Force (N) | Width with graphite (mm) | Width at half maximum (mm), 1 / 6 passes | Cross integral (mm) | Start cap / end cap |
|---|---|---|---|---|
| 1 | 0.625 | 0.500 / 0.500 | 0.032 | 0.067 / 0.067 |
| 2 | 0.625 | 0.500 / 0.625 | 0.062 | 0.129 / 0.141 |
| 4 | 0.625 | 0.500 / 0.625 | 0.117 | 0.247 / 0.282 |
| 6 | 0.625 | 0.500 / 0.625 | 0.164 | 0.376 / 0.416 |
| 8 | 0.625 | 0.500 / 0.625 | 0.205 | 0.490 / 0.533 |
| 10 | 0.625 | 0.625 / 0.625 | 0.242 | 0.592 / 0.627 |
| 12 | 0.625 | 0.625 / 0.625 | 0.274 | 0.671 / 0.698 |
| 14 | 0.625 | 0.625 / 0.625 | 0.301 | 0.729 / 0.753 |
| 16 | 0.625 | 0.625 / 0.625 | 0.326 | 0.773 / 0.788 |

- The caps are the largest darkness within 1 mm of each end; the plunge and rise deposit at a fixed xy with
  `min_slide`, so from 4 N on both caps are darker than the core (8 N, one pass: 0.49 and 0.53 against 0.41).
- The width with graphite is 5 pixels in every case, the 2 · 0.3 mm disc on a 0.125 mm grid.
- At 1 mm per row each sub-step moves exactly 1 px along the raster columns, so the deposits repeat with the pixel
  period and the core darkness is constant along the line (standard deviation 0 in every case).

### Probe: hatch calibration

Hatch fields of 20 × 20 mm at the paper centre: a layer is the parallel lines at offsets k · spacing from the field
centre across the lines (k integer), clipped to the field and drawn alternately in opposite directions, with the line
motion above. Layers 1–4 are drawn at the view angles 0°, 90°, 45°, 135° (counter-clockwise from view right = world
+y; view up = world −x) and measured after each layer, which equals drawing L layers alone because graphite adds.
Measured on the inner 10 × 10 mm square: the mean darkness after a Gaussian blur of σ = 2 mm (`gaussian_filter` of a
crop 8 mm larger than the field on each side, so the blur over the window equals that of the whole raster).

Blurred mean darkness at 8 N (depth 4 mm):

| Spacing (mm) | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| 0.6 | 0.340 | 0.544 | 0.665 | 0.739 |
| 0.8 | 0.255 | 0.434 | 0.558 | 0.646 |
| 1.0 | 0.198 | 0.350 | 0.469 | 0.560 |
| 1.25 | 0.158 | 0.287 | 0.394 | 0.481 |
| 1.5 | 0.132 | 0.243 | 0.341 | 0.422 |
| 2.0 | 0.099 | 0.186 | 0.266 | 0.335 |
| 2.5 | 0.079 | 0.151 | 0.218 | 0.278 |
| 3.0 | 0.066 | 0.127 | 0.185 | 0.239 |
| 4.0 | 0.050 | 0.096 | 0.142 | 0.185 |

At 4 N (depth 2 mm):

| Spacing (mm) | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| 0.6 | 0.193 | 0.343 | 0.457 | 0.546 |
| 0.8 | 0.145 | 0.265 | 0.365 | 0.447 |
| 1.0 | 0.114 | 0.213 | 0.299 | 0.374 |
| 1.25 | 0.091 | 0.172 | 0.246 | 0.312 |
| 1.5 | 0.076 | 0.145 | 0.209 | 0.267 |
| 2.0 | 0.057 | 0.110 | 0.160 | 0.207 |
| 2.5 | 0.045 | 0.089 | 0.130 | 0.169 |
| 3.0 | 0.038 | 0.074 | 0.109 | 0.143 |
| 4.0 | 0.028 | 0.056 | 0.083 | 0.109 |

At 12 N (depth 6 mm):

| Spacing (mm) | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| 0.6 | 0.453 | 0.665 | 0.761 | 0.808 |
| 0.8 | 0.340 | 0.544 | 0.665 | 0.739 |
| 1.0 | 0.259 | 0.439 | 0.569 | 0.658 |
| 1.25 | 0.207 | 0.364 | 0.486 | 0.578 |
| 1.5 | 0.172 | 0.310 | 0.425 | 0.516 |
| 2.0 | 0.129 | 0.239 | 0.336 | 0.417 |
| 2.5 | 0.103 | 0.194 | 0.278 | 0.351 |
| 3.0 | 0.086 | 0.164 | 0.238 | 0.304 |
| 4.0 | 0.065 | 0.125 | 0.183 | 0.237 |

- The blurred field is flat: the standard deviation over the window is at most 0.0015 in every case.
- One layer at spacing s has a blurred darkness close to the line's cross integral / s (8 N: 0.205 / 0.6 = 0.342
  against 0.340; 0.205 / 4 = 0.051 against 0.050). The unblurred window mean departs from it where the 10 mm window
  holds a non-integer number of periods (8 N, one layer: 0.059 at 3 mm and at 4 mm spacing).
- Single layers at each angle alone (8 N): 0° and 90° give equal values, 45° and 135° equal values; the diagonal
  layers differ from the axis-aligned ones by −0.6 % to +2.8 %:

| Spacing (mm) | 0° and 90° | 45° and 135° |
|---|---|---|
| 0.6 | 0.3401 | 0.3379 |
| 1.0 | 0.1979 | 0.2030 |
| 2.0 | 0.0990 | 0.1015 |
| 4.0 | 0.0496 | 0.0510 |

`runs/sketch/phase1/probe/hatch_calibration.json` holds the calibration: the pencil and motion, the blur σ, the field
and window sizes, the layer angles and their convention, and one entry per (force, spacing, layer count) with the
blurred mean, standard deviation, minimum and maximum, the unblurred mean, the lines, the drawn length and the rows
(and the single-layer angle check). `calibration.png` plots the blurred darkness against spacing per layer count and
force; `hatch_<F>N.png` and `hatch_<F>N_blurred.png` show the fields. The probe takes 10.4 s (85,874 ink updates,
0.081 ms each).

### Texture and pencil visual

After 36 lines of 30 mm (9 forces × 4 angles), the texture written step by step equals the texture computed whole
from the recorded `paper_tone` (texel centres mapped to world coordinates, then to the raster pixel under them):
0 differing texels of 2048 × 2048, 31,477 of them showing graphite (`texture.json`).

Tip placed by `PenIK` at the paper centre at each depth, then `PencilInk.update` and `mj_kinematics`:

| Target depth (mm) | 0 | 2 | 4 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| Tip-site depth after IK (mm) | 0.002 | 2.002 | 4.002 | 8.003 | 10.003 | 12.003 |
| Pencil lower end − paper top (mm) | 0.000 | −0.000 | −0.000 | −0.000 | −0.003 | −2.003 |

Up to `max_depth` the pencil's lower end stays at the paper top; beyond it the geom stops moving and its end goes
below the paper.

### Hatch episode on the arm

Scratch tools: `runs/sketch/phase1/scripts/arm_hatch.py` and `rebuild_tone.py`. Rows in the UR3 painter frame: a
20 × 20 mm field at the canvas centre, 4 layers (0°, 90°, 45°, 135°) at 2.5 mm spacing, 8 N (depth 4 mm), 40 lines.
Per line: travel 5 mm above the paper at 4 mm per row, descent to 2 mm, approach to the paper top at 1 mm per row,
plunge at 0.5 mm per row, the line at 1 mm per row, rise to 2 mm at 0.5 mm per row, lift to 5 mm. The commanded z
leads the planned z by one row. 1,712 rows. The same rows ran on the pencil and the brush (`configs/brush.json`),
twice each in the order pencil, brush, pencil, brush; the first pencil episode is
`data/generated/ur3/sketch_phase1/pencil_hatch.canonical.h5` (71.4 MB, 41.7 KB per row, `validate_file` passes).

| Quantity | Value |
|---|---|
| Rebuild of `paper_tone` from `obs/pen_tip_world` (rows 1 … T−1) | 0 differing pixels of 2376 × 1680; 17,520 pixels with graphite; rebuilt press depths equal the stored ones; the last row's stored depth is 0 |
| Second pencil run | `paper_tone` bitwise equal to the first |
| Executed − planned depth, steady rows (planned depth equal to the previous and next row's, 658 rows) | mean −0.039 mm, p5 −0.254, p50 −0.010, p95 −0.000, min −0.258, max 0.000 |
| Executed − planned depth, other pressed rows (plunge, rise, 680 rows) | mean −0.087 mm, p5 −0.461, p50 −0.187, p95 +0.248, min −0.500, max +0.249 |
| Force error, steady rows | mean −0.078 N, p5 −0.508 N |
| Tip error (3-D, against the commanded targets) | mean 1.19 mm, p95 2.02 mm, max 5.98 mm |
| IK non-converged, arm contacts, joint- and tip-speed violations, elbow and wrist-axis band entries | 0 |
| Max joint speed; max tip speed; min elbow; min wrist axis | 0.534 rad/s; 0.100 m/s; 103.5°; 0.209 m |
| Inking updates; coverage of the pen-down targets | 1,335; 0.998 |
| Blurred darkness (σ 2 mm, inner 10 mm): arm; ideal replay of the planned tips; calibration entry (8 N, 2.5 mm, 4 layers) | 0.2771; 0.2783; 0.278 |

Time per step on the same rows (`cam_high` 180 × 320 and wrist 240 × 320; both runs per tool within 1 %):

| Tool | Steps/s | Step (ms) | Ink update (ms/step) | Upload (ms per upload) | Uploads per step | Render (ms/step) | GPU (MiB) |
|---|---|---|---|---|---|---|---|
| pencil | 318–320 | 3.12–3.15 | 0.095–0.096 | 2.65–2.67 | 0.780 | 0.43 | 432 |
| brush | 531 | 1.88 | 0.35 | 0.73 | 0.780 | 0.44 | 378 |

The pencil's step is 1.24–1.27 ms longer than the brush's. The upload of its 2048 × 2048 texture into the two
camera contexts takes 1.50 ms more per step than the brush's 1024 × 1024 upload; the pencil's ink update takes
0.26 ms less. Frames: `runs/sketch/phase1/arm/pencil_cam_high_last.png`,
`pencil_wrist_mid.png`, `pencil_wrist_last.png`.

### Pen and brush regression

Pen (`generate_ur3.py svg --limit 3`: alarm_clock, apple, backpack; 4,808 steps) and brush (`write_glyphs.py --chars
永我口 --fonts lxgw_wenkai --sizes 0.07 --planner naive --technique ends`; 1,200 steps) ran on the pencil code and on a
`git archive 36ff033` copy (the commit before it, `data` and `third_party` linked to the main checkout,
`PYTHONPATH=<copy>`), with the same absolute `--svg-root` and `--cache-dir`. Every dataset and every attribute of
the canonical files is bitwise equal: pen 39 datasets and 55 attributes, brush 60 datasets and 82 attributes, 0
differences; the brush runs' `samples.npz`, `rows.npz` and `ends.npz` are equal as well
(`runs/sketch/phase1/regression/compare_*.log`). A control comparison of a brush file with the pencil file reports
90 differences. The canonical files were removed after the comparison.

## Grades

HB, 2B and 4B are parameter sets in `configs/pencil_grades.json` (`PencilGrade`, `ur3_draw/config/pencil_grade.py`).
`apply(config)` puts a grade's graphite fields (`wear_coefficient`, `saturation_graphite`, `max_darkness`,
`graphite_rgb`) and `tip_radius` = `sharp_tip_radius` into a `PencilConfig`; holder, geometry and raster stay. HB is
the reference grade: its values are those of `configs/pencil.json`, and `apply` with HB returns that config unchanged.
`dull_rate`, `max_tip_radius`, `sharpen_shortening`, `archard_rate` and `lead_radius` belong to the tip wear
(section Tip wear and stations: `dull_rate` and `max_tip_radius` to the "graphite" wear model, `archard_rate` and
`lead_radius` to the "archard" wear model); the deposit (section Graphite model) does not read them. Every value in the
file carries a `source` string, a URL or "assumption: …" with its reasoning; `load_all` requires exactly the ten
fields per grade, each as {"value", "source"} with a non-empty source.

Two grade sets exist. The default set (`configs/pencil_grades.json`, layer tables `configs/pencil_layers.json`) is
described in the sections Parameters to Reference grade check; the reference grade set
(`configs/pencil_grades_reference.json`, `configs/pencil_layers_reference.json`) refits the deposit to the published
measurements (section Reference grade set). `scripts/write_sketches.py --grade-set default|reference` chooses the set:
its plain pencil, its grades and the table the loop planner is calibrated on (default: `default`;
`docs/sketch_planning.md` → Loop planner → Pencil calibration).

### Parameters

| Field | HB | 2B | 4B | Rule |
|---|---|---|---|---|
| `wear_coefficient` (per N per m) | 2500 | 2847.2 | 3878.4 | 2500 · clay(HB) / clay(grade) |
| `saturation_graphite` | 1.0 | 1.0 | 1.0 | property of the paper |
| `max_darkness` | 0.85 | 0.892 | 0.973 | 0.85 · graphite(grade) / graphite(HB) |
| `graphite_rgb` | (0.10, 0.10, 0.11) | (0.10, 0.10, 0.11) | (0.10, 0.10, 0.11) | one graphite colour |
| `sharp_tip_radius` | 0.3 mm | 0.3 mm | 0.3 mm | one sharpening |
| `dull_rate` (m per graphite unit) | 1.0e−8 | 1.0e−8 | 1.0e−8 | HB at 6 N reaches 0.6 mm after 2 m of line |
| `max_tip_radius` | 1.0 mm | 1.0 mm | 1.0 mm | radius of a 2 mm lead |
| `sharpen_shortening` | 2.0 mm | 2.0 mm | 2.0 mm | fixed length per sharpening; derived from re-pointing a worn tip (1.5–2.3 mm, `docs/real_references.md` → Pencil); 0.5 mm before (`--sharpen-shortening 0.0005`) |
| `archard_rate` (mm³ per N per m) | 0.04 | 0.0723 | 0.205 | HB assumed inside the references' range; 2B, 4B: HB · hardness(HB) / hardness(grade) |
| `lead_radius` | 1.0 mm | 1.0 mm | 1.25 mm | Staedtler Mars Lumograph 100 lead diameters 2.0 / 2.0 / 2.5 mm |

Lead composition (% by mass) behind the 2B and 4B rules:

| Grade | Graphite | Clay | Source |
|---|---|---|---|
| HB | 59.3 | 28.7 | [1] Table 1 |
| 2B | 62.2 | 25.2 | [1] Table 1 |
| 4B | 67.9 | 18.5 | [1]'s 2B plus two grade steps of the least-squares slope over its six grades 2H–2B (graphite +2.83 %, clay −3.35 % per step) |

Rules (assumptions built on the measured composition; no source measured the darkness or wear of grades at a
controlled force):

- Deposit: graphite units count lead coverage of the paper. The lead left per N per m is inversely proportional to the
  lead's clay share (clay is the hard binder, and the clay/graphite ratio sets the grade [1]):
  `wear_coefficient` = 2500 · clay(HB) / clay(grade), a factor 1.139 (2B) and 1.551 (4B).
- Darkness limit: graphite particles are black and clay and wax optically neutral [2], so saturated lead is as dark as
  its graphite share, scaled so that HB keeps 0.85: factors 1.049 (2B) and 1.145 (4B).
- `saturation_graphite`: the coverage a paper location holds is a property of the paper ([2], TotalLead), the same
  for every grade.
- The darkness one pass adds at low coverage scales as `max_darkness` · `wear_coefficient` / `saturation_graphite`,
  the lead's graphite-to-clay ratio: 1.195 (2B) and 1.775 (4B) times HB.
- `dull_rate`: the tip radius grows by `dull_rate` per graphite unit the tip deposits (a deposit adds
  `wear_coefficient` · F · slide units). HB at 6 N doubles its sharp radius (0.3 → 0.6 mm) over 2 m of line:
  0.3 mm / (2500 · 6 N · 2 m) = 1.0e−8 m per unit. With the same value per unit, a softer grade, which deposits more
  units per N per m, dulls faster per metre of line: 0.6 mm at 6 N after 2.0 m (HB), 1.76 m (2B), 1.29 m (4B).
  Softer pencils needing sharpening more often is reported without numbers in [5].
- `max_tip_radius`: a tip worn flat to the full radius of a 2 mm lead stops widening.
- `sharpen_shortening`: 2.0 mm per sharpening (0.5 mm before), independent of the worn radius.
- `archard_rate`, `lead_radius`: the "archard" wear model, its values and their reference ranges in section Tip wear
  and stations → Archard wear model.

Spread the sources leave open:

- 4B is extrapolated: [1] stops at 2B, and its author notes that the linear trend may not be significant. The HB → 2B
  change per step alone (clay −1.75 % per step, 4B 21.7 %) gives a 4B deposit factor of 1.32; the clay shares of
  Sousa & Buchanan 2000 quoted in [7] (2B 20 %, 6B 10 %, about 15 % for 4B between them) give 1.91; the file uses 1.55.
- Grades are not standardised: two pencils of one grade from different makers need not make the same tone, and the
  graphitic carbon of pencils of one designation ranges from about 30 to about 65 ([6], Petroski 1990, p. 229),
  wider than the steps between HB, 2B and 4B in [1].
- [3] and [4] give only the direction: softer leads leave darker traces, and a B pencil pressed at 16 N by a robot
  leaves a near-black shade.

Sources (read 2026-11-23):

| | Source | Measured or stated |
|---|---|---|
| [1] | F. Bulian, "Catas study on the composition of pencil leads", CATAS, November 2020, <https://catas.com/uploads/media/catas-pencil-test-study-eng.pdf> | Thermogravimetry (Perkin-Elmer TGA 7, 25–900 °C, about 15 mg, one sample per lead) of the six leads of one lot used by the laboratory, maker not named. Additives / graphite / clay (%): 2H 10.1 / 49.3 / 40.6, H 10.6 / 52.2 / 37.2, F 9.7 / 53.8 / 36.5, HB 12 / 59.3 / 28.7, B 11.7 / 61.9 / 26.4, 2B 12.6 / 62.2 / 25.2. The clay/graphite ratio sets the hardness; the mark darkens as the hardness decreases. |
| [2] | M. C. Sousa, J. W. Buchanan, "Observational Model of Blenders and Erasers in Computer-Generated Pencil Rendering", Graphics Interface 1999, <https://graphicsinterface.org/wp-content/uploads/gi1999-21.pdf> | §2.3, a model without measurement: the lead left depends on tip shape, pressure and hardness; graphite particles are black, clay and wax optically neutral; reflected intensity 1 − Gt / TotalLead, TotalLead the lead that covers a paper location (about 1000 units), set by the paper. |
| [3] | C.-W. Lin, Z. Zhao, J. Kim, J. Huang, "Pencil Drawn Strain Gauges and Chemiresistors on Paper", Scientific Reports 4, 3812 (2014), <https://doi.org/10.1038/srep03812> | EDS of six leads: harder leads hold more clay, softer more graphite; under similar writing conditions 9H leaves the lightest trace and 9B the darkest; base resistance of hand-drawn traces (Blick studio pencils): 9B 200 kΩ, 6B 500 kΩ, 2B 2 MΩ, HB 20 MΩ, with HB near the percolation threshold, so resistance does not scale with the graphite left. |
| [4] | J. Csempesz, T. Cserteg, K. Abai, J. Nacsa, "Programming and Control Challenges of the Portrait Drawing Piktor-o-bot", XXIV IMEKO World Congress 2024, <https://eprints.sztaki.hu/10844/1/Csempesz_1_35472126_ny.pdf> | Force-controlled UR5 shading: the lighter intensities with an H pencil tilted 60° at 2–8 N, the darker with a B pencil held perpendicular at 8–16 N; four grey intensities robust; "A type B pencil pushed with 16N force leaves a near black shade on paper." |
| [5] | The Gentleman Stationer, "Join the Dark Side: Grades of Pencil Graphite from HB to 4B", 2022-03-23, <https://www.gentlemanstationer.com/blog/2022/3/23/join-the-dark-side-grades-of-graphite-from-hb-to-4b> | Writing comparison without numbers: the darkness rises from HB to 4B; softer pencils need sharpening more often; 3B and 4B smear a little. |
| [6] | Wikipedia, "Pencil", <https://en.wikipedia.org/wiki/Pencil> | No common grading standard; pencils of one grade from different makers need not make a mark of identical tone; graphitic carbon from about 30 to about 65 in pencils of one designation (Petroski 1990, p. 229). |
| [7] | A. Majumder, S. K. Pradhan, K. Saha, S. Tallur, "Low cost passive pH sensor fabricated on scotch tape", arXiv 2001.04291, <https://arxiv.org/abs/2001.04291> | Quotes Sousa & Buchanan, Computer Graphics Forum 19: 27–49 (2000): clay 20 % in 2B and 10 % in 6B pencils. |

### Layer tables

`scripts/probe_pencil.py --grade <name>` (default HB) runs the probe of section Measurements on `configs/pencil.json`
with the grade applied, then a stack check, and writes the grade's entry of `configs/pencil_layers.json`; a run
replaces its own grade's entry and keeps the others. An entry (`LayerTable` in the probe) holds:

| Key | Content |
|---|---|
| `grade` | the grade parameters the table was probed with |
| `max_darkness` | the darkness limit (as `SATURATION` of `PencilLayer`) |
| `force_integral_m` | (N, m) single-line cross integral of one pass at 1, 2, 4, 6, 8, 10, 12, 14, 16 N (as `FORCE_INTEGRAL`) |
| `line_integral_8n_m` | m, blurred darkness × spacing of one 8 N layer, mean over the spacings 1–4 mm (as `LINE_INTEGRAL_8N`) |
| `line_integral_spacings_mm` | the spacings of that mean |

`LayerTable.estimate(force, spacing, layers)` is the layer model of `PencilLayer` with a table: a line integral linear
in force between the table forces, scaled so that 8 N gives `line_integral_8n_m`; each layer adds
(integral / spacing)(1 − d / `max_darkness`) to the darkness d so far. `PencilLayer` keeps its own constants and does
not read the tables.

Measured on 2026-11-23 with MuJoCo 3.17.0 (`.venv`), CPU only, code at the commit of this section. Raw output:
`runs/sketch/grades/<grade>/` (`lines.json`, `hatch_calibration.json`, `stack.json`, `layer_table.json`, the PNGs);
`runs/sketch/grades/scripts/grade_report.py` prints the tables below. One probe run takes 27–35 s (68,604 ink
updates, 0.10–0.19 ms each) with a load average of 17–26 from other processes on the machine.

Single-line cross integral, one pass (mm), and its ratio to HB:

| Force (N) | HB | 2B | 4B | 2B / HB | 4B / HB |
|---|---|---|---|---|---|
| 1 | 0.0319 | 0.0373 | 0.0559 | 1.169 | 1.754 |
| 2 | 0.0623 | 0.0735 | 0.1064 | 1.181 | 1.709 |
| 4 | 0.1167 | 0.1368 | 0.1922 | 1.172 | 1.647 |
| 6 | 0.1637 | 0.1907 | 0.2627 | 1.165 | 1.605 |
| 8 | 0.2049 | 0.2373 | 0.3201 | 1.158 | 1.562 |
| 10 | 0.2417 | 0.2770 | 0.3672 | 1.146 | 1.519 |
| 12 | 0.2735 | 0.3123 | 0.4049 | 1.142 | 1.480 |
| 14 | 0.3010 | 0.3417 | 0.4377 | 1.135 | 1.454 |
| 16 | 0.3265 | 0.3681 | 0.4632 | 1.128 | 1.419 |

Core darkness of a single line, one pass / six passes over the same path:

| Force (N) | HB | 2B | 4B |
|---|---|---|---|
| 1 | 0.067 / 0.329 | 0.078 / 0.384 | 0.118 / 0.522 |
| 2 | 0.129 / 0.533 | 0.153 / 0.604 | 0.220 / 0.761 |
| 4 | 0.239 / 0.733 | 0.278 / 0.796 | 0.388 / 0.929 |
| 6 | 0.329 / 0.808 | 0.384 / 0.863 | 0.522 / 0.965 |
| 8 | 0.408 / 0.835 | 0.471 / 0.882 | 0.624 / 0.973 |
| 10 | 0.478 / 0.843 | 0.541 / 0.890 | 0.702 / 0.973 |
| 12 | 0.533 / 0.847 | 0.604 / 0.890 | 0.761 / 0.973 |
| 14 | 0.580 / 0.851 | 0.651 / 0.890 | 0.812 / 0.973 |
| 16 | 0.624 / 0.851 | 0.694 / 0.890 | 0.847 / 0.973 |

- The ratio to HB falls with force, from about the low-coverage factor (1.195, 1.775) at 1 N, because the line core
  saturates towards each grade's limit.
- Line width: 0.625 mm with graphite for every grade and force (one tip radius); at half maximum 0.500 mm up to 8 N
  (HB, 2B) or 6 N (4B) and 0.625 mm above.
- Caps at 8 N, one pass (start / end): HB 0.424 / 0.475, 2B 0.486 / 0.537, 4B 0.639 / 0.698.

Hatch line integral (one 8 N layer, blurred darkness × spacing) and darkness limit:

| Grade | `line_integral_8n_m` (mm) | Range over 1–4 mm | Ratio to HB | `max_darkness` |
|---|---|---|---|---|
| HB | 0.1979 | 0.1977–0.1982 | 1 | 0.85 |
| 2B | 0.2273 | 0.2271–0.2277 | 1.149 | 0.892 |
| 4B | 0.3018 | 0.3015–0.3023 | 1.525 | 0.973 |

Blurred darkness of 8 N hatch fields at 1 mm spacing, layers 1–4 (0°, 90°, 45°, 135°):

| Grade | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| HB | 0.198 | 0.350 | 0.469 | 0.560 |
| 2B | 0.227 | 0.397 | 0.526 | 0.622 |
| 4B | 0.302 | 0.509 | 0.659 | 0.761 |

Stack check: layers at 6 N and 1.2 mm spacing (0°, 90°, 45°, 135°), blurred darkness measured / `estimate` of the
grade's table:

| Grade | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| HB | 0.1358 / 0.1318 | 0.2500 / 0.2431 | 0.3451 / 0.3372 | 0.4253 / 0.4167 |
| 2B | 0.1580 / 0.1522 | 0.2878 / 0.2785 | 0.3941 / 0.3832 | 0.4819 / 0.4701 |
| 4B | 0.2176 / 0.2064 | 0.3865 / 0.3690 | 0.5161 / 0.4972 | 0.6175 / 0.5981 |

- The estimate is low by 3.0 % (HB), 3.7 % (2B) and 5.1 % (4B) at one layer and by 2.0 %, 2.4 % and 3.1 % at four.
  One 6 N layer at 1.2 mm gives a blurred darkness × spacing 0.5–0.6 % below the 6 N single-line cross integral
  (HB 0.1630 against 0.1637 mm), while the 8 N layers at 1–4 mm give 3.4 % (HB), 4.2 % (2B) and 5.7 % (4B) less
  than the 8 N single-line integral; the table's scaling to the 8 N layers carries that gap to every force.

### Reference grade check

- `PencilGrade` HB `.apply(configs/pencil.json)` equals the loaded config (dataclass equality: every field).
- The HB probe and the probe of the commit before the grades (run from the main checkout into
  `runs/sketch/grades/today/`) give equal `lines.json` measures (54), `hatch_calibration.json` entries (108) and
  angle checks (16), and an equal `texture.json`; the PNGs are byte-identical.
- HB table against the constants of `ur3_draw/sketch_planning/pencil_layer.py`:

| Constant | Constant value | HB table | Relative difference |
|---|---|---|---|
| `FORCE_INTEGRAL` (9 forces) | 0.032 … 0.326 mm | 0.03186 … 0.32647 mm | at most 0.43 % (1 N) |
| `LINE_INTEGRAL_8N` | 0.1975 mm | 0.19791 mm | 0.21 % |
| `SATURATION` | 0.85 | 0.85 | 0 |
| `PencilLayer.line_integral(F)`, the scaled integral the planner uses | | | at most 0.67 % |
| `PencilLayer.stacked(6 N, 1.2 mm × 1–4)` | 0.1317, 0.2429, 0.3370, 0.4164 | estimate 0.1318, 0.2431, 0.3372, 0.4167 | at most 0.09 % |

  `FORCE_INTEGRAL` holds the probe values rounded to 3 decimals in mm. With the default set the loop planner is
  calibrated on these constants (`LayerTable.reference()`), not on the HB table, and reads the tables only for the
  bands of a step's grade (`docs/sketch_planning.md` → Loop planner → Pencil calibration).

### Reference grade set

`configs/pencil_grades_reference.json` holds HB, 2B and 4B refitted to the references of `docs/real_references.md` →
Pencil ([S1] JIS S 6006, [S2] Archambault et al., [S3] 武士俣, 岩井 there), in the format of
`configs/pencil_grades.json` with a source per value. `configs/pencil_layers_reference.json` holds their layer tables,
written by `scripts/probe_pencil.py --grades configs/pencil_grades_reference.json --layers
configs/pencil_layers_reference.json --grade <name>` (section Layer tables). Its plain pencil,
`configs/pencil_reference.json`, is `configs/pencil.json` with the reference HB's `wear_coefficient` 13,920: the
reference HB applied to `configs/pencil.json` equals it (dataclass equality), and applied to it leaves it unchanged.
`scripts/write_sketches.py --grade-set reference` draws with that pencil, or with `--grades …` with these grades
(`PencilSetup.grades`) and their tables (`LoopSettings.layer_tables`); with or without grades the loop planner is
calibrated on the set's HB table (`LoopSettings.calibration`) and scales its forces by the force rule
(`docs/sketch_planning.md` → Loop planner → Pencil calibration). `configs/pencil.json`, the default set and today's
calibration `LayerTable.reference()` are unchanged.

| Field | HB | 2B | 4B | Source |
|---|---|---|---|---|
| `wear_coefficient` (per N per m) | 13,920 | 25,156.6 | 71,384.6 | HB: fitted to JIS S 6006 method A ([S1], below); 2B, 4B: HB × 600 / 332 and × 600 / 117 MPa, the lead hardness ratios of [S2] Table I. [S2] finds the covered paper fraction ≈ 6.6 F / (σp A0); graphite units count coverage, so the deposit per N per m scales as 1 / σp (× 1.807, × 5.128) |
| `max_darkness` | 0.85 | 0.892 | 0.973 | the default set's values, assumptions: no reference gives the darkest value of any grade |
| `saturation_graphite`, `graphite_rgb` | 1.0, (0.10, 0.10, 0.11) | as HB | as HB | the default set's, assumptions |
| `sharp_tip_radius` | 0.3 mm | 0.3 mm | 0.3 mm | the default set's; HB's disc 0.6 mm across is the JIS method A tip (0.6 ± 0.1 mm, [S1] Table 8) |
| `dull_rate` (m per graphite unit) | 1.796e−9 | 1.796e−9 | 1.796e−9 | the default set's assumption kept per metre of line: HB at 6 N reaches 0.6 mm after 2 m, 0.0003 m / (13,920 · 6 N · 2 m); 2B and 4B grow as much per unit and so reach 0.6 mm after 1.11 m and 0.39 m at 6 N |
| `max_tip_radius`, `sharpen_shortening`, `archard_rate`, `lead_radius` | as the default set | as the default set | as the default set | the default set's sources (`archard_rate` is per N per m and does not depend on the deposit) |

With these values the darkness one pass adds at low coverage, `max_darkness` · `wear_coefficient` /
`saturation_graphite`, is 5.57 (HB), 10.6 (2B) and 32.7 (4B) times the default HB's; the hardness ratio is applied
to the deposit, and the per-grade darkness limits add their own factor (2B 1.049, 4B 1.145).

#### JIS method A in the simulation

[S1] method A writes HB at 3 N, 75° and 50 mm/s in a spiral of 0.5 mm pitch with a 17° cone cut to a 0.6 mm tip on
Kent paper and reads the optical density OD = −log10 R (R the reflectance relative to the paper) over a spot of
3.4–4.0 mm; HB must lie at 0.25–0.45 (1 − R = 0.44–0.65). The simulated measurement (`runs/realism/round1/grades/`,
`jis_density.py` on `grade_bench.py`, the probe's `PencilBench` with ideal tips, CPU only):

- a 30 × 30 mm square of 61 lines along view right (world +y), 0.5 mm apart across, drawn once at 3 N in alternating
  directions with the probe's line motion (`ProbeMotion`), the vertical pencil, centred 0.3 px off the raster grid
  at the paper centre;
- R per raster pixel = Y(texel) / Y(paper), texel = round(paper (1 − a) + 255 `graphite_rgb` a) with a = `paper_tone`
  / 255 and paper (247, 243, 232), the texture `PencilInk` writes (section Runtime), and Y = 0.2125 R + 0.7154 G +
  0.0721 B (the grey of `PaperView`); the texel values are taken as reflectances, because MuJoCo shades the texture
  linearly and a rendered image's dark-to-paper ratio is that of the texels. Then 1 − R = 0.894 D, and the darkness
  limits 0.85, 0.892 and 0.973 are OD 0.62, 0.69 and 0.89;
- R of the spot is the mean over the raster pixels whose centres lie in a circle of 3.4 or 4.0 mm at the square's
  centre (the light a densitometer collects); OD = −log10 R.

The column "OD, sRGB reading" decodes the texel values from sRGB to linear light before Y, as an image viewer shows
the texture.

| Set | Grade | `wear_coefficient` | Mean darkness | 1 − R | OD | OD, sRGB reading |
|---|---|---|---|---|---|---|
| default | HB | 2,500 | 0.176 | 0.158 | 0.075 | 0.168 |
| default | 2B | 2,847.2 | 0.210 | 0.188 | 0.091 | 0.204 |
| default | 4B | 3,878.4 | 0.296 | 0.264 | 0.133 | 0.298 |
| reference | HB | 13,920 | 0.619 | 0.553 | 0.350 | 0.770 |
| reference | 2B | 25,156.6 | 0.804 | 0.718 | 0.550 | 1.182 |
| reference | 4B | 71,384.6 | 0.972 | 0.870 | 0.886 | 1.802 |

- The default HB reads OD 0.075, below the JIS range 0.25–0.45; its 2B and 4B (0.091, 0.133) are below it as well.
- Fit: bisection on HB's `wear_coefficient` with every other HB value kept, to OD 0.35, the middle of the range. The
  OD moves in steps of 0.001–0.003, because the pixels of the periodic field cross a step of the uint8 `paper_tone`
  together: 13,900 and 13,915 give 0.349, 13,916–14,000 give 0.350, 14,040 gives 0.353. The file takes 13,920, near
  the bisection's boundary, 5.57 times the default. The target darkness 0.619 lies below HB's limit 0.85, so
  `max_darkness` stays.
- The 3.4 and 4.0 mm spots give the same OD to four decimals; the square centred on the raster grid gives 0.074
  (default HB) and 0.351 (reference HB).
- Under the sRGB reading the default HB reads 0.168, and a fit to 0.35 would give `wear_coefficient` ≈ 5,400 (2.16
  times the default) instead of 13,920.
- The comparison leaves out the pencil angle (75° against vertical), the spiral against parallel lines, the writing
  speed, the paper and humidity.

#### One pass against force

One pass per force (`force_sweep.py`): the core darkness of one 30 mm line (the raster row nearest its centre, mean
without 5 mm at each end, as the probe) and the 4.0 mm spot of the 0.5 mm square above; darkness D / 1 − R.

Line core:

| Force (N) | default HB | default 2B | default 4B | reference HB | reference 2B | reference 4B |
|---|---|---|---|---|---|---|
| 1 | 0.067 / 0.061 | 0.078 / 0.070 | 0.118 / 0.106 | 0.314 / 0.279 | 0.502 / 0.448 | 0.878 / 0.786 |
| 2 | 0.129 / 0.115 | 0.153 / 0.136 | 0.220 / 0.197 | 0.510 / 0.456 | 0.722 / 0.646 | 0.965 / 0.864 |
| 3 | 0.184 / 0.165 | 0.220 / 0.197 | 0.310 / 0.276 | 0.635 / 0.568 | 0.816 / 0.728 | 0.973 / 0.871 |
| 4 | 0.239 / 0.214 | 0.278 / 0.251 | 0.388 / 0.346 | 0.714 / 0.638 | 0.859 / 0.768 | 0.973 / 0.871 |
| 6 | 0.329 / 0.296 | 0.384 / 0.345 | 0.522 / 0.465 | 0.796 / 0.711 | 0.886 / 0.793 | 0.973 / 0.871 |
| 8 | 0.408 / 0.365 | 0.471 / 0.420 | 0.624 / 0.559 | 0.827 / 0.740 | 0.890 / 0.797 | 0.973 / 0.871 |
| 10 | 0.478 / 0.428 | 0.541 / 0.485 | 0.702 / 0.628 | 0.843 / 0.753 | 0.890 / 0.797 | 0.973 / 0.871 |
| 12 | 0.533 / 0.477 | 0.604 / 0.539 | 0.761 / 0.679 | 0.847 / 0.757 | 0.890 / 0.797 | 0.973 / 0.871 |
| 14 | 0.580 / 0.519 | 0.651 / 0.583 | 0.812 / 0.728 | 0.847 / 0.757 | 0.890 / 0.797 | 0.973 / 0.871 |
| 16 | 0.624 / 0.559 | 0.694 / 0.621 | 0.847 / 0.757 | 0.851 / 0.760 | 0.890 / 0.797 | 0.973 / 0.871 |

The 0.5 mm square (4.0 mm spot) reads 0–0.021 lower in darkness than the line core
(`runs/realism/round1/grades/sweep_*.json`). The reference HB reaches 0.97 of its 16 N darkness at 8 N, its 2B its limit
at 8 N and its 4B its limit at 3 N: from these forces on, one pass of the reference set is at its grade's limit.

HB's shape against [S3] (HB, one pass, flat lead ⌀ 2.20 mm (brand A) and 2.10 mm (brand B), 100 mm/s, tracing
paper, transmittance T through a 1 mm aperture, read off the plots): each curve divided by its value at 15.7 N,
1 − R for the simulation and 1 − T for [S3]; "same pressure" draws at F × (0.3 mm / lead radius)², the force that
puts the [S3] pressure on the 0.6 mm contact disc (0.29, 0.58, 0.88, 1.17 N for brand A):

| Curve | at 3.9 N | 7.8 N | 11.8 N | 15.7 N | Values (1 − R or 1 − T) |
|---|---|---|---|---|---|
| [S3] brand A | 0.24 | 0.52 | 0.78 | 1 | 0.14 … 0.58 |
| [S3] brand B | 0.37 | 0.73 | 0.90 | 1 | 0.26 … 0.71 |
| default HB, same force | 0.37 | 0.66 | 0.86 | 1 | 0.206 … 0.551 |
| reference HB, same force | 0.83 | 0.97 | 1.00 | 1 | 0.632 … 0.760 |
| reference HB, same pressure as brand A | 0.30 | 0.56 | 0.80 | 1 | 0.094 … 0.316 |
| default HB, same pressure as brand A | 0.24 | 0.53 | 0.76 | 1 | 0.016 … 0.070 |

- At the same force the default HB lies between the two brands; the reference HB is nearly flat, because its one pass
  saturates.
- At the same pressure on the contact face the reference HB follows brand A's shape (within 0.06) at 0.54–0.67 of
  its 1 − T; the default HB's 1 − R there is 0.016–0.070, a few steps of the uint8 tone.
- In OD the normalised curves are [S3] 0.17 / 0.41 / 0.69 (A) and 0.24 / 0.59 / 0.83 (B); default HB 0.29 / 0.56 /
  0.80; reference HB 0.70 / 0.94 / 0.99 at the same force and 0.26 / 0.51 / 0.76 at brand A's pressure.
- JIS method A's 3 N on a 0.6 mm tip is 10.6 N/mm², 2.1 times [S3]'s largest pressure (5.2 N/mm² at 19.6 N); the
  fit is made at a pressure that [S3] does not cover.

#### Layer tables of the reference set

`configs/pencil_layers_reference.json`, probed on 2026-11-24 with code at the commit of this section, 10.7–11.4 s per
grade on the CPU (`runs/realism/round1/grades/probe_reference/<grade>/`). Single-line cross integral, one pass (mm):

| Force (N) | HB | 2B | 4B |
|---|---|---|---|
| 1 | 0.1539 | 0.2544 | 0.4882 |
| 2 | 0.2603 | 0.3863 | 0.5770 |
| 4 | 0.3868 | 0.4961 | 0.6044 |
| 6 | 0.4505 | 0.5328 | 0.6074 |
| 8 | 0.4838 | 0.5461 | 0.6078 |
| 10 | 0.5029 | 0.5520 | 0.6078 |
| 12 | 0.5137 | 0.5544 | 0.6078 |
| 14 | 0.5191 | 0.5554 | 0.6078 |
| 16 | 0.5240 | 0.5559 | 0.6078 |

| Grade | `line_integral_8n_m` (mm) | Range over 1–4 mm | Below the 8 N single line | Blurred 8 N fields at 1 mm, layers 1–4 |
|---|---|---|---|---|
| HB | 0.4115 | 0.4111–0.4122 | 15.0 % | 0.411, 0.624, 0.748, 0.804 |
| 2B | 0.4449 | 0.4444–0.4456 | 18.5 % | 0.445, 0.667, 0.799, 0.853 |
| 4B | 0.4860 | 0.4856–0.4868 | 20.0 % | 0.486, 0.729, 0.877, 0.935 |

Stack check (6 N, 1.2 mm, layers 1–4), blurred darkness measured / `estimate`:

| Grade | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| HB | 0.3676 / 0.3193 | 0.5761 / 0.5187 | 0.6906 / 0.6431 | 0.7600 / 0.7208 |
| 2B | 0.4304 / 0.3617 | 0.6526 / 0.5768 | 0.7624 / 0.7046 | 0.8257 / 0.7806 |
| 4B | 0.4864 / 0.4047 | 0.7292 / 0.6411 | 0.8447 / 0.7791 | 0.9107 / 0.8598 |

- The 4B line saturates across its whole width from 4 N: its cross integral approaches 0.625 mm × 0.973 = 0.608 mm.
  One pass at 1 N already gives core darkness 0.314 (HB), 0.502 (2B), 0.878 (4B); six passes reach the limits.
- The 8 N hatch line integral lies 15–20 % below the 8 N single line (default set: 3.4–5.7 %). The hatch lines of
  the probe lie at integer pixel offsets from the paper centre, a pixel corner, so each covers 4 raster rows; the
  single lines lie 0.3 px off the grid and cover 5. The same 8 N line centred on the grid gives 0.4118 mm (reference
  HB) and 0.1980 mm (default HB), the hatch values; the more the deposit saturates, the more graphite the 4 rows lose.
  The table's scaling carries this to every force, and the estimate is low by 13.1 % (HB), 16.0 % (2B) and 16.8 %
  (4B) at one layer and 5.2–5.6 % at four.
- The plain reference pencil probed as such (`scripts/probe_pencil.py --pencil configs/pencil_reference.json --grades
  configs/pencil_grades_reference.json --grade HB`, 2026-11-24, `runs/realism/round2/grades/probe_plain/`) gives the HB entry's
  `max_darkness`, `force_integral_m`, `line_integral_8n_m` and `line_integral_spacings_mm` exactly: the HB entry is
  the plain pencil's table. The entries' `grade` records hold the `sharpen_shortening` they were probed with (0.5 mm),
  which the probe does not use.

#### Replays with the reference set

With the loop planner calibrated on the set's HB and its forces scaled (bands 1 / 1.6 / 2.4 N, contours 3.2 N,
ceiling 0.676), the reference set replays the four test targets as follows (means over still_life_012,
still_life_002, Vermeer and camera; the tables per target, the arm copy and the choice of the default in
`docs/sketch_planning.md` → Loop planner → Pencil calibration):

| Setting | Set | Strokes | Rows | Darkest-area layers | Replay dark r | Replay r 2 mm | Mean replay darkness |
|---|---|---|---|---|---|---|---|
| no grades | default | 516 | 7,328 | 4.04 | 0.434 | 0.399 | 0.081 |
| no grades | reference | 492 | 6,660 | 3.89 | 0.480 | 0.387 | 0.116 |
| grades HB, 2B, 4B, wear, sharpen above 0.45 mm | default | 427 | 6,221 | 2.68 | 0.480 | 0.399 | 0.081 |
| grades HB, 2B, 4B, wear, sharpen above 0.45 mm | reference | 322 | 4,546 | 1.42 | 0.443 | 0.398 | 0.135 |

- With grades the reference set takes the 4B for the darkest steps (43–115 strokes per target) and 2B in no step;
  its 4B lays near-black lines at every band force (section One pass against force), and the darkest areas take one
  to two layers.
- With wear on, the reference HB dulls per metre of line as the default HB (`dull_rate` rescaled, above), its 2B and
  4B 1.81 and 5.13 times as fast; no plan of the reference set sharpened.
- The default set's plans are those before the calibration existed (`docs/sketch_planning.md` → Loop planner →
  Pencil calibration); `configs/pencil.json`, `configs/pencil_grades.json` and `configs/pencil_layers.json` are
  unchanged.

## Tip wear and stations

State of the held pencil (`ur3_draw/pencil/pencil_tip.py`, `PencilTip(grade, length, wear_model,
cone_half_angle_deg)`): its grade, the radius of its graphite contact disc and its length; `PencilSetup` builds the
tips with the pencil config's `length`, `wear_model` and `cone_half_angle_deg`. When the setup lets tips wear,
`wear(graphite)` grows the radius after each deposit of G graphite units, by the pencil's `wear_model`:

- "graphite" (the default of `configs/pencil.json`): by the grade's `dull_rate` per graphite unit, r → min(r +
  `dull_rate` · G, `max_tip_radius`). The values are set, not measured.
- "archard": the vertical pencil's tip is a cone of half-angle α = `cone_half_angle_deg` worn to a round flat face.
  The deposit wears off the volume dV = `archard_rate` · F · s (Archard wear, `docs/real_references.md` → Pencil), with
  F · s = G / `wear_coefficient` the force times the sliding length the deposit counted (a stationary deposit counts
  `min_slide`). After a volume V worn since the last sharpening the face radius is
  r = (r0³ + 3 V tan α / π)^(1/3), r0 = `sharp_tip_radius`, up to `lead_radius` (the cone worn down to the lead);
  the tip adds 3 tan α dV / π to r³ per deposit.

`sharpen()` returns the radius to `sharp_tip_radius` and shortens the pencil by `sharpen_shortening`.
`PencilTip.fixed(config)` is today's pencil as a tip that never wears (`dull_rate` and `archard_rate` 0).
`scripts/write_sketches.py --wear-model graphite|archard` replaces the config's `wear_model` (recorded in the
episodes' `generation` attribute), and `--sharpen-shortening` (m) every grade's `sharpen_shortening`.

`GraphiteCanvas.deposit(centre_xy, force, slide, grade, radius)` deposits with the tip's grade and current radius
and returns a `Deposit` (touched slices and the graphite that left the tip). Each pixel keeps a darkness limit, the
graphite-weighted mean of the limits of the grades deposited on it, so a drawing can mix grades; graphite of one
grade keeps its limit exactly.

`PencilSetup(held, wear, stations, grades, length_known)` (`ur3_draw/runtime/pencil_setup.py`) is what a `PencilInk`
starts from: the held grade (None: the config's fixed tip), whether tips wear, the stations, and whether the tool-tip
site follows the pencil's length (True by default). `Workcell(root, brush, pencil,
pencil_setup)` carries it (default `PencilSetup.plain()`); the pencil scene adds the stations and `PencilInk` owns the
held tip and the tray's tips.

Stations (`configs/stations.json`, `StationLayout`, painter frame): a tray beside the paper at y = +0.15 m with three
slots (x = 0.255 / 0.295 / 0.335 m, HB / 2B / 4B lying in them, the tray top 12 mm above the paper top) and a
sharpening pad at (0.295, −0.15) m, its top 20 mm above the paper top. The scene shows them as visual geoms
(`StationSpecBuilder`: "station_tray", "station_slot_<i>", "station_sharpener"). A tip within a station's radius
(slot 8 mm, pad 15 mm) and within 3 mm of its top for `dwell_rows` (5) consecutive rows makes it act once per visit:
the pad sharpens the held pencil; a slot holding a pencil exchanges it with the held one (tip state and body colour).
A shortened pencil keeps its grip: the body keeps its gripper end. With `PencilSetup.length_known` (the default of
`PencilSetup`) the tip site moves back along the pencil by the shortening and IK follows the moved site. Without it
the site stays at the configured length and the real tip lies the shortening above it (`PencilInk.physical_tip`): the
ink deposits, the stations and the recorded depth use the real tip, and the controller places the pencil as if it
were not shortened (`docs/force_sensor.md` → Force loop).

Measurements of the "graphite" wear model and the stations (`runs/sketch/wear/check_wear.py`, on the ink and the IK
without rendering, `runs/sketch/wear/`):

- With `PencilSetup.plain()` the replay of still_life_012 at the loop defaults is byte-identical to the pencil before
  tip state (replay PNG and summary).
- Dulling: 20 lines of 10 cm at 4 N and 2 mm per row with wear on, per grade (line width = run of pixels darker than
  0.01 across the line, peak and line integral across it at the line's middle):

| Grade | Radius after 0.1 / 1.0 / 2.0 m | Width after 0.1 / 2.0 m | Peak darkness after 0.1 / 2.0 m | Line integral after 0.1 / 2.0 m |
|---|---|---|---|---|
| HB | 0.31 / 0.40 / 0.50 mm | 0.50 / 1.00 mm | 0.228 / 0.149 | 0.114 / 0.123 mm |
| 2B | 0.31 / 0.41 / 0.53 mm | 0.50 / 1.00 mm | 0.267 / 0.177 | 0.133 / 0.145 mm |
| 4B | 0.32 / 0.45 / 0.61 mm | 0.50 / 1.25 mm | 0.373 / 0.220 | 0.186 / 0.213 mm |

  A dull tip spreads the same graphite wider: lines widen and lighten while their integral stays within 8–14 %. The
  softer grades dull faster per metre because they deposit more (the same `dull_rate` per unit, an assumption).
- Stations: after 0.3 m of HB line the radius is 0.345 mm; 5 rows on the pad reset it to 0.300 mm and shorten the
  pencil from 130.0 to 129.5 mm (the tip site moves back 0.50 mm); more rows on the pad do nothing until the tip
  leaves; 5 rows at the 2B slot leave 2B held and HB in that slot, colours exchanged.
- IK at the stations: every slot and the pad, at their touch heights and 20 mm above, converges (position error at
  most 0.09 mm) with no joint in the elbow or wrist-axis limit bands.

The arm's tracking after a sharpening is measured with the sketches that use the stations.

### Archard wear model

Values of the "archard" model. Each is an assumption inside the range the references give (`docs/real_references.md`
→ Pencil), except the lead radius, a manufacturer's product value:

| Parameter | Value | Reference range | Status |
|---|---|---|---|
| `archard_rate` HB (`configs/pencil_grades.json`, m³ per N per m) | 0.04 mm³/(N·m) (4e−11 m³/(N·m)) | 0.0017–0.017 mm³/(N·m) on printer paper (Archard K 10⁻³–10⁻² over the hardness 600 MPa, [S2]); 0.1–0.15 mm³/(N·m) for HB drafting leads on tracing paper, flat lead, 19.6 N, 40 %RH ([S3], read off plots) | assumption between the printer-paper upper end and the tracing-paper values |
| `archard_rate` 2B | 0.0723 mm³/(N·m) | 0.003–0.03 on printer paper | assumption: HB × 600 / 332 MPa, the same K for every grade with the lead hardness of [S2] Table I |
| `archard_rate` 4B | 0.205 mm³/(N·m) | 0.0085–0.085 on printer paper | assumption: HB × 600 / 117 MPa, as 2B |
| `cone_half_angle_deg` (`configs/pencil.json`) | 10° | 8.5° (JIS 17° test cone), 10.4° (robot-drawing pencil, cone slope 5.45), 11.5° (sharpener taper 23° read as the apex angle) | assumption inside 8.5–11.5° |
| `lead_radius` HB, 2B / 4B | 1.0 / 1.25 mm | Staedtler Mars Lumograph 100 lead diameter 2.0 mm (10H–2B), 2.5 mm (3B–5B); other makers differ | product value of one maker |
| sharpening shortening (`--sharpen-shortening 0.002`) | 2.0 mm | 1.5–2.3 mm to re-point a 0.6 mm worn radius to 0.25–0.3 mm at 8.5–11.5°, 3.4–4.7 mm from a fully flat 1.0 mm (cone geometry, not measured) | assumption; the files keep 0.5 mm |

The "graphite" model keeps its own values: `max_tip_radius` 1.0 mm for every grade, also 4B. With the "archard"
values the radius reaches 0.45 mm (the sharpening radius of the sketches) after 3.17 / 1.59 m of line at 3 / 6 N for
HB, 1.76 / 0.88 m for 2B and 0.62 / 0.31 m for 4B, and the lead after 48 / 24, 27 / 13 and 19 / 9 m (formula).

Measurements (2026-11-24, code at `26c0f49`, `runs/realism/round1/wear/`, replay only, no GPU). Lines: `check_wear_models.py`, 20 lines of
10 cm (2 m) at 2 mm per row, 10 mm apart, wear on, no stations, per grade, force and model; width, peak and line
integral across the line at its middle as in `check_wear.py`; the reference is the formula r(s) with the grade's
values and s the line drawn so far. Tables by `wear_tables.py`.

| Grade | Force | Model | Radius after 0.1 / 1.0 / 2.0 m | Reference r(s) after 0.1 / 1.0 / 2.0 m | Width after 0.1 / 2.0 m | Peak after 0.1 / 2.0 m | Line integral after 0.1 / 2.0 m |
|---|---|---|---|---|---|---|---|
| HB | 3 N | graphite | 0.308 / 0.375 / 0.450 mm | 0.307 / 0.361 / 0.407 mm | 0.500 / 1.000 mm | 0.176 / 0.133 | 0.0882 / 0.0931 mm |
| HB | 3 N | archard | 0.307 / 0.361 / 0.407 mm | 0.307 / 0.361 / 0.407 mm | 0.500 / 0.750 mm | 0.176 / 0.137 | 0.0882 / 0.0922 mm |
| HB | 6 N | graphite | 0.315 / 0.450 / 0.600 mm | 0.314 / 0.407 / 0.476 mm | 0.500 / 1.250 mm | 0.318 / 0.204 | 0.1588 / 0.1794 mm |
| HB | 6 N | archard | 0.314 / 0.407 / 0.476 mm | 0.314 / 0.407 / 0.476 mm | 0.500 / 1.000 mm | 0.318 / 0.247 | 0.1588 / 0.1755 mm |
| 2B | 3 N | graphite | 0.309 / 0.385 / 0.471 mm | 0.313 / 0.399 / 0.464 mm | 0.500 / 1.000 mm | 0.208 / 0.157 | 0.1039 / 0.1108 mm |
| 2B | 3 N | archard | 0.313 / 0.399 / 0.464 mm | 0.313 / 0.399 / 0.464 mm | 0.500 / 1.000 mm | 0.208 / 0.157 | 0.1039 / 0.1108 mm |
| 2B | 6 N | graphite | 0.317 / 0.471 / 0.642 mm | 0.325 / 0.464 / 0.557 mm | 0.500 / 1.250 mm | 0.369 / 0.208 | 0.1843 / 0.2127 mm |
| 2B | 6 N | archard | 0.325 / 0.464 / 0.557 mm | 0.325 / 0.464 / 0.557 mm | 0.500 / 1.000 mm | 0.369 / 0.220 | 0.1843 / 0.2078 mm |
| 4B | 3 N | graphite | 0.312 / 0.416 / 0.533 mm | 0.334 / 0.507 / 0.616 mm | 0.500 / 1.000 mm | 0.298 / 0.196 | 0.1490 / 0.1608 mm |
| 4B | 3 N | archard | 0.334 / 0.507 / 0.616 mm | 0.334 / 0.507 / 0.616 mm | 0.500 / 1.250 mm | 0.298 / 0.169 | 0.1490 / 0.1627 mm |
| 4B | 6 N | graphite | 0.323 / 0.533 / 0.765 mm | 0.363 / 0.616 / 0.761 mm | 0.500 / 1.500 mm | 0.502 / 0.259 | 0.2510 / 0.3108 mm |
| 4B | 6 N | archard | 0.363 / 0.616 / 0.761 mm | 0.363 / 0.616 / 0.761 mm | 0.750 / 1.500 mm | 0.502 / 0.247 | 0.2706 / 0.3137 mm |

HB with the "archard" model at the ends of the reference range (bounds):

| `archard_rate` | Radius after 0.1 / 1.0 / 2.0 m at 3 N | at 6 N | Width after 2.0 m at 3 / 6 N | Peak after 2.0 m at 3 / 6 N |
|---|---|---|---|---|
| 0.0017 mm³/(N·m), printer paper, lower end | 0.300 / 0.303 / 0.306 mm | 0.301 / 0.306 / 0.312 mm | 0.500 / 0.500 mm | 0.176 / 0.318 |
| 0.017, printer paper, upper end | 0.303 / 0.329 / 0.354 mm | 0.306 / 0.354 / 0.394 mm | 0.750 / 0.750 mm | 0.176 / 0.251 |
| 0.04, the HB value | 0.307 / 0.361 / 0.407 mm | 0.314 / 0.407 / 0.476 mm | 0.750 / 1.000 mm | 0.137 / 0.247 |
| 0.1, tracing paper | 0.318 / 0.426 / 0.504 mm | 0.334 / 0.504 / 0.612 mm | 1.000 / 1.250 mm | 0.114 / 0.184 |
| 0.15, tracing paper | 0.326 / 0.468 / 0.563 mm | 0.348 / 0.563 / 0.691 mm | 1.000 / 1.250 mm | 0.098 / 0.165 |

- The simulated "archard" radius equals the formula: largest relative difference 3.1e−5 over all lines with s the
  line length, 3.6e−12 when s also counts the `min_slide` (10 µm) of each line's landing.
- The "archard" radius grows fastest right after sharpening and then as s^(1/3); the "graphite" radius grows linearly
  in the graphite deposited. Against the "graphite" values the "archard" ones dull HB more slowly (2 m at 6 N: 0.476
  against 0.600 mm), 2B about equally at 3 N and more slowly at 6 N, and 4B faster over the first metre (1 m at 3 N:
  0.507 against 0.416 mm), about equally at 2 m and 6 N (0.761 / 0.765 mm).
- HB at 6 N over 2 m: 0.312–0.394 mm on the printer-paper range and 0.612–0.691 mm on the tracing-paper values; the
  "graphite" model's 0.600 mm lies at the tracing-paper end, the "archard" HB value's 0.476 mm between the two.
- A worn tip spreads the same graphite wider in both models: over 2 m the width grows from 0.5 mm to 0.75–1.5 mm and
  the peak darkness falls by 22–51 %, while the line integral rises by 4–24 % (less saturation on the wider line).

Replays of still_life_012 with `--grades HB,2B,4B --wear on --sharpen-radius 0.00045` and the model and shortening of
the row (`scripts/write_sketches.py --replay-only`, the job line; planned exchanges and sharpenings are the plan's
`ToolEvent`s). The ideal-tracking replay (`PlanInkReplay.tips_world`) puts every row at z = paper top − planned depth,
so the air rows of a station visit, 12–20 mm above the paper, lie at the paper top and no replay ink reaches a
station: neither the planner's `ReplaySource` nor the final replay performs an exchange or a sharpening, the held HB
pencil draws every stroke, and the planner, reading an unchanged held pencil, plans an exchange before each group of
another grade and a sharpening before every group once the HB radius exceeds 0.45 mm. The rows "visits act" come from
`runs/realism/round1/wear/replay_visits.py`, which runs `write_sketches.py` with the replay's air rows at their commanded
height max(commanded z, paper top) (pressed rows unchanged), so the visits act in both the planner's source and the
final replay; it also logs the sharpenings performed and the contact radius of the final replay's deposits.

| Visits | Wear model | Strokes | Rows | Exchanges | Sharpenings planned / performed | Strokes HB / 2B / 4B | Darkest-area layers | Replay dark r | Mean contact radius HB / 4B (largest) |
|---|---|---|---|---|---|---|---|---|---|
| (default, no grades) | — | 330 | 4,288 | 0 | 0 / 0 | — | 4.02 | 0.704 | 0.300 mm |
| replay at the paper top | graphite | 358 | 5,937 | 3 | 11 / 0 | 202 / 55 / 101 | 4.00 | 0.869 | 0.489 (0.677) mm / — |
| replay at the paper top | archard | 359 | 5,987 | 3 | 11 / 0 | 203 / 55 / 101 | 4.00 | 0.861 | 0.421 (0.507) mm / — |
| visits act | graphite | 277 | 3,667 | 2 | 0 / 0 | 182 / 0 / 95 | 2.32 | 0.767 | 0.339 (0.388) / 0.401 (0.501) mm |
| visits act | archard | 285 | 3,814 | 2 | 1 / 1 | 191 / 0 / 94 | 2.45 | 0.788 | 0.334 (0.371) / 0.414 (0.523) mm |

- `--sharpen-shortening 0.002` against the files' 0.5 mm changes no replay (PNGs byte-identical in all four
  settings): the replay follows the planned tip, and a shortening moves only the tip site that IK follows on the arm.
  It changes the pencil lengths: with visits acting and the "archard" model the 4B pencil ends at 128.0 mm after its
  one sharpening, against 129.5 mm at 0.5 mm.
- With visits acting, both models exchange HB → 4B and back to the other HB of the tray (2 exchanges performed, the
  final tray holding the worn 4B and HB), and draw no 2B stroke; the "archard" 4B passes 0.45 mm within a group,
  reaches 0.52 mm and is sharpened before its next group.

Default unchanged (same date and code):

- `scripts/write_sketches.py --replay-only --target-set still_life_v1 --targets still_life_012` without the new
  options: 330 strokes, 4,288 rows, replay PNG byte-identical to `runs/sketch/corners/replay_new_default/` and to the
  same run on the main checkout at `bf47096` (SHA-256 80ada29e…).
- The grades, wear and sharpening replay above with the default model, without `--wear-model`, with
  `--wear-model graphite`, and with `--sharpen-shortening 0.002`: PNGs byte-identical to the same run on the main
  checkout (SHA-256 3999c1e6…; 358 strokes, 5,937 rows, 3 exchanges, 11 sharpenings planned).
- `runs/sketch/wear/check_wear.py runs` and `stations`: `runs.json` byte-identical and `stations.json` equal to the
  outputs in `runs/sketch/wear/`.
- `runs/sketch/consolidate/plan_snapshot.py` on still_life_012 (copy run from each code root,
  `runs/realism/round1/wear/plan_snapshot_cwd.py`): level 38,330, optimised level 38,392 and loop 4,665 rows, targets and
  depths identical to the main checkout's.

## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`):

```bash
.venv/bin/python scripts/probe_pencil.py --grade HB --out-dir runs/sketch/grades/HB
.venv/bin/python scripts/probe_pencil.py --grade 2B --out-dir runs/sketch/grades/2B
.venv/bin/python scripts/probe_pencil.py --grade 4B --out-dir runs/sketch/grades/4B
.venv/bin/python runs/sketch/grades/scripts/grade_report.py --root . --runs runs/sketch/grades
.venv/bin/python scripts/probe_pencil.py --out-dir runs/sketch/phase1/probe
MUJOCO_GL=egl .venv/bin/python runs/sketch/phase1/scripts/arm_hatch.py --root . \
    --h5 data/generated/ur3/sketch_phase1/pencil_hatch.canonical.h5 --out-dir runs/sketch/phase1/arm
.venv/bin/python runs/sketch/phase1/scripts/rebuild_tone.py --root . \
    data/generated/ur3/sketch_phase1/pencil_hatch.canonical.h5 ep_0
.venv/bin/python runs/sketch/phase1/scripts/compare_h5.py <a.canonical.h5> <b.canonical.h5> [<a.npz> <b.npz> ...]
PYTHONPATH=. .venv/bin/python runs/realism/round1/wear/check_wear_models.py runs/realism/round1/wear/models
.venv/bin/python runs/realism/round1/wear/wear_tables.py runs/realism/round1/wear/models
.venv/bin/python scripts/write_sketches.py --replay-only --target-set still_life_v1 --targets still_life_012 \
    --grades HB,2B,4B --wear on --sharpen-radius 0.00045 --wear-model archard --sharpen-shortening 0.002 \
    --obs-dir runs/realism/round1/wear/wt_gws_archard_s2
PYTHONPATH=.:scripts .venv/bin/python runs/realism/round1/wear/replay_visits.py runs/realism/round1/wear/visits_act_archard.json act \
    --replay-only --target-set still_life_v1 --targets still_life_012 --grades HB,2B,4B --wear on \
    --sharpen-radius 0.00045 --wear-model archard --obs-dir runs/realism/round1/wear/visits_act_archard
# reference grade set: JIS fit, the grade file, layer tables (one grade after another: each run rewrites the file)
PYTHONPATH=.:scripts .venv/bin/python runs/realism/round1/grades/jis_density.py --root . fit configs/pencil_grades.json \
    runs/realism/round1/grades/jis_fit.json
.venv/bin/python runs/realism/round1/grades/make_reference_grades.py . 13920
for g in HB 2B 4B; do .venv/bin/python scripts/probe_pencil.py --grade $g \
    --grades configs/pencil_grades_reference.json --layers configs/pencil_layers_reference.json \
    --out-dir runs/realism/round1/grades/probe_reference/$g; done
PYTHONPATH=.:scripts .venv/bin/python runs/realism/round1/grades/jis_density.py --root . measure \
    configs/pencil_grades_reference.json runs/realism/round1/grades/jis_reference.json
PYTHONPATH=.:scripts .venv/bin/python runs/realism/round1/grades/force_sweep.py --root . configs/pencil_grades_reference.json \
    runs/realism/round1/grades/sweep_reference.json
.venv/bin/python runs/realism/round1/grades/sweep_tables.py runs/realism/round1/grades
# the plain reference pencil's table (compared with the HB entry); replays: docs/sketch_planning.md → Reproduction
.venv/bin/python scripts/probe_pencil.py --pencil configs/pencil_reference.json \
    --grades configs/pencil_grades_reference.json --grade HB --layers runs/realism/round2/grades/probe_plain/layers.json \
    --out-dir runs/realism/round2/grades/probe_plain
.venv/bin/python scripts/write_sketches.py --replay-only --target-set image_copy_v2 --targets camera \
    --grades HB,2B,4B --wear on --sharpen-radius 0.00045 --grade-set reference --obs-dir OUT
```
