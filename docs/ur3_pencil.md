# UR3 Pencil

The pencil is the third tool of the UR3 drawing scene, beside the pen (`docs/ur3_generator.md`) and the brush
(`docs/ur3_brush.md`). A vertical pencil in a compliant holder deposits graphite along its path in proportion to the
normal force and the sliding length. The graphite of each paper pixel turns into a darkness that saturates, and the
darkness is shown through the paper texture that `cam_high` and the right wrist camera render. The arm, IK, rig
limits and canvas fit are those of the pen: the pencil tip is the same site at the same offset.

Files: `configs/pencil.json`, `ur3_draw/config/pencil_config.py`, `configs/pencil_grades.json`,
`ur3_draw/config/pencil_grade.py`, `configs/pencil_layers.json`, `ur3_draw/pencil/graphite_canvas.py`,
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
             min_slide, saturation_graphite, max_darkness, graphite_rgb, paper_px_per_m)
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
    sharpen_shortening: float
    def apply(self, config: PencilConfig) -> PencilConfig: ...  # graphite fields, tip_radius = sharp_tip_radius
    @staticmethod
    def load_all(path: Path) -> dict[str, "PencilGrade"]: ...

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
`scripts/probe_pencil.py` (section Grades).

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
`dull_rate`, `max_tip_radius` and `sharpen_shortening` belong to the tip-wear model; the graphite model does not read
them. Every value in the file carries a `source` string, a URL or "assumption: …" with its reasoning; `load_all`
requires exactly the eight fields per grade, each as {"value", "source"} with a non-empty source.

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
| `sharpen_shortening` | 0.5 mm | 0.5 mm | 0.5 mm | fixed length per sharpening |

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
- `sharpen_shortening`: 0.5 mm per sharpening, independent of the worn radius.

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

  `FORCE_INTEGRAL` holds the probe values rounded to 3 decimals in mm. The planner reads neither the grades nor the tables, so its plans are those of the reference
  pencil.

## Tip wear and stations

State of the held pencil (`ur3_draw/pencil/pencil_tip.py`, `PencilTip`): its grade, the radius of its graphite
contact disc and its length. `wear(graphite)` grows the radius by the grade's `dull_rate` per graphite unit that left
the tip, up to `max_tip_radius`; `sharpen()` returns it to `sharp_tip_radius` and shortens the pencil by
`sharpen_shortening`. `PencilTip.fixed(config)` is today's pencil as a tip that never wears.

`GraphiteCanvas.deposit(centre_xy, force, slide, grade, radius)` deposits with the tip's grade and current radius
and returns a `Deposit` (touched slices and the graphite that left the tip). Each pixel keeps a darkness limit, the
graphite-weighted mean of the limits of the grades deposited on it, so a drawing can mix grades; graphite of one
grade keeps its limit exactly.

`PencilSetup(held, wear, stations, grades)` (`ur3_draw/runtime/pencil_setup.py`) is what a `PencilInk` starts from:
the held grade (None: the config's fixed tip), whether tips wear, and the stations. `Workcell(root, brush, pencil,
pencil_setup)` carries it (default `PencilSetup.plain()`); the pencil scene adds the stations and `PencilInk` owns the
held tip and the tray's tips.

Stations (`configs/stations.json`, `StationLayout`, painter frame): a tray beside the paper at y = +0.15 m with three
slots (x = 0.255 / 0.295 / 0.335 m, HB / 2B / 4B lying in them, the tray top 12 mm above the paper top) and a
sharpening pad at (0.295, −0.15) m, its top 20 mm above the paper top. The scene shows them as visual geoms
(`StationSpecBuilder`: "station_tray", "station_slot_<i>", "station_sharpener"). A tip within a station's radius
(slot 8 mm, pad 15 mm) and within 3 mm of its top for `dwell_rows` (5) consecutive rows makes it act once per visit:
the pad sharpens the held pencil; a slot holding a pencil exchanges it with the held one (tip state and body colour).
A shortened pencil keeps its grip: the tip site moves back along the pencil by the shortening, the body keeps its
gripper end, and IK follows the moved site.

Measurements (`runs/sketch/wear/check_wear.py`, on the ink and the IK without rendering, `runs/sketch/wear/`):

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
```
