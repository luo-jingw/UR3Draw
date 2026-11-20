# Plan

Plan Status: completed

# Problem

## Current

- The UR3 drawing scene has one tool, a rigid pen. Its geometry is a visual cylinder with no collision.
- Its ink is BURGER's dot pool: while the tip is below the paper top + 7.5 mm, one dot of radius 2 mm is placed per
  control step (`ur3_draw/runtime/ink_pool.py`, `docs/ur3_scene.md`).
- Line width is constant within an episode.
- A brush prototype outside the package (`runs/demo_brush/brush_demo.py`) used the existing `DrawingRig` and recorded:
  - **Targets.** The target press depth d below the paper top comes from the Make Me a Hanzi outline half-width r
    along each stroke median, d = r / 0.5.
  - **Tracking.** For 永 (15 cm box) and 你好世界 (7.5 cm boxes), depths were 0.9–13 mm. Depth error was mean
    0.60–0.71 mm and p95 1.28–1.41 mm. There was no IK non-convergence and no limit or speed violation.
  - **Ink.** A kinematic footprint, rendered offline from the recorded tip, so the cameras do not show it. The
    footprint is a belly disc of radius 0.5 d plus a bristle tip at r + 0.6 d along the bristle direction u. u
    relaxes over 4 mm of travel towards a blend of the trailing direction and a fixed tip-set direction.
  - **Planning gap.** Depth is planned without the direction term, so with a tip set the strokes come out wider than
    the font.
- Glyph data: Make Me a Hanzi `graphics.txt` is the only stroke-segmented source used so far.
  - 9,574 characters in PRC stroke order, with a per-stroke outline and median.
  - Arphic Public License; one Kai style.
- Simulator: MuJoCo 3.17 on the CPU. There is no physical bristle model, and no other engine has been evaluated for
  brush simulation.

## Problem

1. Brush ink is not part of the simulation: the cameras and the recorded data show only the rigid pen and its dots.
2. Pressure planning ignores how the footprint depends on direction, and the footprint parameters are not calibrated.
3. The engine for brush simulation has not been chosen. The criteria are bristle deformation, contact with the paper,
   dynamic ink, robot-asset integration and throughput.
4. There is no established way to produce brush trajectories for many characters in several fonts. That needs stroke
   segmentation and order per font, and measured batch throughput, storage and quality.

## Goal

- A brush tool in the UR3 drawing scene, with the pen tool unchanged:
  - brush geometry;
  - ink from a footprint model, stamped into a paper texture that both cameras render;
  - per-step press depth, bristle direction and footprint radius recorded.
- A glyph-to-brush target planner that inverts the footprint model, including direction, and reports the overlap
  (IoU) between the simulated ink and the font glyph per character.
- An engine comparison with measured bristle-tuft benchmarks and a recommendation. The footprint parameters are
  fitted to a physical bristle simulation where that simulation is stable.
- Stroke-segmented, ordered glyph sources for several fonts, plus a measured batch generation of characters × fonts
  with an analysis of throughput, storage and quality.
- Model-agnostic outputs: no policy and no policy-specific format.

## Constraints

- **Tool.** Selected per scene, `pen` or `brush`.
  - The brush tip site keeps the name `<arm>/pen_tip` and the tip offset of 0.05 m beyond the pinch site, so IK,
    limits and the canvas fit apply unchanged.
  - Pen-tool outputs stay bit-identical.
- **Press depth.** Defined as the paper-top height minus the tip-site z.
  - The arm stays position-controlled. The brush has no collision.
  - Brush ink is a function of tip position and press depth, not of contact force.
- **Orientation.** The brush is vertical with yaw ψ = 90°, as the pen. Active tilt or rotation is not part of this
  plan: the reachability scan covers only the vertical tool.
- **Frames.** Brush planning uses metres in the UR3 painter frame. `TargetSequence` targets stay in BURGER's painter
  frame, converted with `CanvasMap.to_burger`, so `EpisodeRunner` and the canonical writer are reused.
- **Control.** 20 Hz with 30 substeps, as in the pen scene. Pressing speed is 2 mm per control step (4 cm/s) by
  default.
- **GPU budget** (`PROJECT.md`): this project's jobs use at most 4 GB together, and at least 12 GB of the device stay
  free. Round 1 runs three phases at once with these caps:
  - Phase 1: 1 GB;
  - Phase 3: 2.5 GB;
  - Phase 2: CPU only.
- **Other engines.** Engines other than MuJoCo are installed in separate environments under `third_party/engines/`
  and are not dependencies of the project package. An engine whose documented minimum GPU memory exceeds the budget
  is evaluated from documentation only.
- **Glyph data and fonts.**
  - Downloaded at pinned versions into `data/glyph_sources/` (gitignored).
  - Only sources with an open license (APL, OFL, CC, GPL-licensed data) are used.
  - Each source's license is recorded in `docs/glyph_sources.md`.
- **Shared state files.** Phases that run in the same round do not edit `plan.md`, `PROJECT.md`, `issues.md` or
  `opportunities.md`. They report facts and issues, and the integration step after the merge records them.

# Structure

## Modules

| Module | Path | Kind |
|---|---|---|
| Brush configuration | `ur3_draw/config/brush_config.py`, `configs/brush.json` | package + JSON |
| Brush model | `ur3_draw/brush/` | package, engine independent |
| UR3 scene | `ur3_draw/scene/` | package (brush spec, paper texture) |
| UR3 runtime | `ur3_draw/runtime/` | package (ink interface, brush ink, texture upload) |
| Glyph sources | `glyph_sources/` | package |
| Brush planning | `ur3_draw/brush_planning/` | package |
| Drawing metrics | `draw_metrics/` | package (glyph overlap) |
| Engine comparison | `experiments/engine_compare/` | standalone scripts, own environments |
| Entry points | `scripts/` | thin scripts |

Dependencies point one way:
- `config` ← `brush` ← `scene` ← `runtime` ← `brush_planning`;
- `brush_planning` also uses `glyph_sources` and `draw_metrics`;
- `experiments/engine_compare` depends on nothing in the package except, for the footprint fit, `ur3_draw.brush`.

## Responsibilities

- **Brush configuration:** the geometry and footprint parameters as a typed record with JSON load and save.
- **Brush model:**
  - the bristle state and the footprint polygon for each (tip xy, press depth) update;
  - the swept width for a given depth, heading and bristle direction;
  - the paper ink raster in world coordinates.
- **UR3 scene:**
  - brush visuals: handle and tuft, plus the tip site;
  - the paper texture and material when the tool is the brush;
  - the tool choice in the scene factory.
- **UR3 runtime:**
  - the `InkModel` protocol, with two implementations: pen (`InkPool`) and brush (`BrushInk`);
  - texture upload to every camera context;
  - ink records in the episode output.
- **Glyph sources:**
  - `Glyph` and `GlyphStroke` records;
  - the Make Me a Hanzi reader;
  - TrueType and OpenType outline reading;
  - stroke registration of a template glyph onto another font's outline, with a quality report.
- **Brush planning:**
  - glyph placement on the paper;
  - the width profile along each median;
  - direction-aware press-depth inversion;
  - target sequences with approach and lift.
- **Drawing metrics:** the glyph raster and the overlap between ink and glyph (IoU, precision, recall).
- **Engine comparison:** bristle-tuft press-and-drag benchmarks per engine and a fit of the footprint parameters.

## State Ownership

| State | Owner | Written by | Read by |
|---|---|---|---|
| Brush parameters | `configs/brush.json` | by hand; Phase 4 may adopt fitted values | `BrushConfig.load` |
| Bristle direction, last tip xy | `BrushFootprintModel` | `reset`, `advance` | `BrushInk` |
| Paper ink mask | `PaperRaster` | `reset`, `stamp` | `BrushInk`, episode output |
| Paper texture pixels (`model.tex_data`) | `BrushInk` | `BrushInk.update`, `.reset` | `CameraRenderer.upload_texture` |
| Tuft visual size and position | `BrushInk` | `BrushInk.update` | rendering |
| Planned press depth per target | `BrushPlan` | `BrushTargetBuilder.build` | runner caller, episode output |
| Downloaded glyph data and fonts | `data/glyph_sources/` | `scripts/fetch_glyph_data.sh` | glyph sources |
| Engine environments | `third_party/engines/<engine>/` | `scripts/setup_engine_envs.sh` | `experiments/engine_compare/` |
| Measured results | `docs/*.md` | the phase that measured them | — |

# Interface

## Interfaces

Brush configuration (`ur3_draw/config/brush_config.py`):

```python
@dataclass(frozen=True)
class BrushConfig:
    tip_offset: float          # m beyond the pinch site, 0.05 (as the pen)
    handle_diameter: float     # m
    tuft_length: float         # m, rest length of the visible tuft
    tuft_diameter: float       # m, at the ferrule
    k_radius: float            # belly radius per press depth
    k_tail: float              # bristle-tip reach beyond the belly per press depth
    turn_length: float         # m of travel over which the bristles turn
    tip_set_bias: float        # 0 = centred brush, (0, 1] = tip held towards tip_set_angle
    tip_set_angle_deg: float   # top-down view angle of the tip set (0 = view right, 90 = view up)
    max_depth: float           # m
    ink_rgb: tuple[float, float, float]
    paper_px_per_m: float      # paper raster resolution
    @staticmethod
    def load(path: Path) -> "BrushConfig": ...
    def save(self, path: Path) -> None: ...
```

Brush model (`ur3_draw/brush/`):

```python
@dataclass(frozen=True)
class BrushFootprint:
    centre_xy: np.ndarray      # (2,) world m, handle axis
    radius: float              # m, belly radius
    tip_xy: np.ndarray         # (2,) world m, bristle tip
    bristle_dir: np.ndarray    # (2,) unit, world
    polygon_xy: np.ndarray     # (K, 2) convex outline, world m

class BrushFootprintModel:                       # footprint_model.py
    def __init__(self, config: BrushConfig) -> None: ...
    def reset(self) -> None: ...
    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None: ...  # None when depth <= 0
    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float: ...

class PaperRaster:                               # paper_raster.py
    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float) -> None: ...  # world m
    def reset(self) -> None: ...
    def stamp(self, polygon_xy: np.ndarray) -> None: ...
    def mask(self) -> np.ndarray: ...            # (H, W) uint8, rows along world +x, columns along world +y
    def world_to_px(self, xy: np.ndarray) -> np.ndarray: ...
```

UR3 runtime (`ur3_draw/runtime/`):

```python
@dataclass(frozen=True)
class InkChange:                                 # ink_model.py
    kinematics: bool                             # geom poses changed: mj_kinematics before rendering
    texture_id: int | None                       # texture changed: upload before rendering

@dataclass(frozen=True)
class InkRecord:                                 # per-episode ink arrays; None where the tool has no such data
    dots_xyz: np.ndarray | None                  # (N, 3) pen
    press_depth: np.ndarray | None               # (T,) m, brush, after each step
    bristle_dir: np.ndarray | None               # (T, 2) brush
    footprint_radius: np.ndarray | None          # (T,) m, brush
    paper_mask: np.ndarray | None                # (H, W) uint8, brush, final

class InkModel(Protocol):
    def reset(self) -> InkChange: ...
    def update(self, tip_world: np.ndarray) -> InkChange: ...
    def count(self) -> int: ...                  # inking updates so far
    def coverage(self, pressed_targets_xy: np.ndarray) -> float: ...
    def record(self) -> InkRecord: ...

class CameraRenderer:
    def upload_texture(self, texture_id: int) -> None: ...  # every camera context
```

`UR3DrawingEnv` and `EpisodeRunner` take an `InkModel`. `EpisodeRunner` writes the non-None `InkRecord` fields as
`arrays/ink_dots_xyz`, `arrays/press_depth`, `arrays/bristle_dir`, `arrays/footprint_radius` and
`arrays/paper_mask`.

Glyph sources (`glyph_sources/`):

```python
@dataclass(frozen=True)
class GlyphStroke:
    outline: np.ndarray        # (N, 2) closed polygon, em box [0, 1]^2, x right, y down
    median: np.ndarray         # (M, 2) polyline in writing direction, em box

@dataclass(frozen=True)
class Glyph:
    char: str
    font: str                  # source id
    strokes: tuple[GlyphStroke, ...]   # writing order

class GlyphSource(Protocol):
    font: str
    def chars(self) -> list[str]: ...
    def glyph(self, char: str) -> Glyph: ...

class MakeMeAHanziSource: ...         # graphics.txt
class FontOutlineReader: ...          # TrueType/OpenType outline rings of a character, em box
class StrokeRegistrar: ...            # template Glyph + target outline -> Glyph + RegistrationReport
class RegisteredFontSource: ...       # GlyphSource of a font through a template source and the registrar
```

Brush planning (`ur3_draw/brush_planning/`):

```python
@dataclass(frozen=True)
class GlyphPlacement:
    top_left_xy: np.ndarray    # (2,) UR3 painter m of the em box corner shown at the top left of the view
    size: float                # m, em box side

@dataclass(frozen=True)
class StrokeSamples:
    xy: np.ndarray             # (N, 2) UR3 painter m along the median, `spacing` apart
    half_width: np.ndarray     # (N,) m, outline half-width

@dataclass(frozen=True)
class BrushPlan:
    targets_burger: np.ndarray # (T, 3) BURGER painter frame
    depth: np.ndarray          # (T,) m, planned press depth, 0 in the air
    stroke_index: np.ndarray   # (T,) int, -1 in the air

class StrokeProfiler:   def samples(self, stroke: GlyphStroke, placement: GlyphPlacement, spacing: float) -> StrokeSamples: ...
class PressPlanner:     def depths(self, samples: StrokeSamples, model: BrushFootprintModel) -> np.ndarray: ...
class BrushTargetBuilder: def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]]) -> BrushPlan: ...
```

Drawing metrics (`draw_metrics/glyph_overlap.py`):

```python
class GlyphRasterizer: def mask(self, glyph: Glyph, placement: GlyphPlacement, raster: PaperRaster) -> np.ndarray: ...
@dataclass(frozen=True)
class GlyphOverlap: iou: float; precision: float; recall: float
def glyph_overlap(ink_mask: np.ndarray, glyph_mask: np.ndarray) -> GlyphOverlap: ...
```

## Inputs

- `configs/brush.json`, `configs/canvas.json`, `configs/pen.json`, `assets/workcell/real_20261103.json`.
- `data/glyph_sources/`:
  - Make Me a Hanzi `graphics.txt` at a pinned commit;
  - fonts at pinned versions.
- Character lists, for example GB2312 level 1 intersected with each source's coverage.

## Outputs

- Brush canonical episodes in `data/generated/ur3/<run>/<name>.canonical.h5`: the pen episode keys plus the brush
  arrays above, with `char`, `font`, placement and glyph overlap as episode attributes.
- `docs/ur3_brush.md`, `docs/glyph_sources.md`, `docs/engine_comparison.md`, `docs/glyph_batch.md`.
- Raw measurements in `runs/<phase>/`.

## State Changes

- `UR3DrawingEnv.reset`: as before, then `InkModel.reset`. A returned texture is uploaded.
- `UR3DrawingEnv.step`: as before, then `InkModel.update(post-step tip)`. Then `mj_kinematics` when
  `kinematics` is set, and `CameraRenderer.upload_texture` when `texture_id` is set.
- `BrushInk.update`:
  - interpolates the tip from the previous step in sub-steps;
  - advances `BrushFootprintModel` and stamps each footprint into `PaperRaster`;
  - writes the raster into `model.tex_data`;
  - sets the tuft visual from the press depth;
  - appends depth, bristle direction and radius.

# Flow

## Main Flow

Brush writing of one character:

1. `GlyphSource.glyph(char)` returns the strokes in writing order.
2. `GlyphPlacement` places the em box on the paper.
3. `StrokeProfiler` samples each median at 2 mm and measures the outline half-width.
4. `PressPlanner` simulates the bristle direction along the samples with `BrushFootprintModel`. It solves each
   sample's depth so that `swept_width(depth, heading, bristle_dir)` equals twice the half-width, clipped to
   `[0, max_depth]`.
5. `BrushTargetBuilder` adds approach and lift rows and converts the targets to BURGER's painter frame. The result is
   a `BrushPlan`.
6. `DrawingRig` is built with the brush tool, and `EpisodeRunner.run(TargetSequence)` tracks the targets. `BrushInk`
   stamps the ink, and both cameras render the textured paper.
7. The canonical writer stores the episode. `GlyphRasterizer` and `glyph_overlap` compare `paper_mask` with the
   glyph.

The engine comparison runs separately, and its fitted footprint parameters are an input to Phase 4.

# Code Mapping

## Modules

| Module | Files |
|---|---|
| Brush configuration | `ur3_draw/config/brush_config.py`, `ur3_draw/config/__init__.py`, `configs/brush.json` |
| Brush model | `ur3_draw/brush/__init__.py`, `footprint_model.py`, `paper_raster.py` |
| UR3 scene | `ur3_draw/scene/brush_spec.py`, `sheet_spec.py`, `scene_factory.py`, `__init__.py` |
| UR3 runtime | `ur3_draw/runtime/ink_model.py`, `brush_ink.py`, `ink_pool.py`, `camera_renderer.py`, `drawing_env.py`, `episode_runner.py`, `__init__.py` |
| Glyph sources | `glyph_sources/__init__.py`, `glyph.py`, `hanzi_graphics.py`, `font_outline.py`, `stroke_registration.py`, `registered_font.py` |
| Brush planning | `ur3_draw/brush_planning/__init__.py`, `glyph_placement.py`, `stroke_profile.py`, `press_planner.py`, `target_builder.py` |
| Drawing metrics | `draw_metrics/glyph_overlap.py`, `draw_metrics/__init__.py` |
| Engine comparison | `experiments/engine_compare/*.py`, `scripts/setup_engine_envs.sh` |
| Entry points | `scripts/check_brush.py`, `scripts/fetch_glyph_data.sh`, `scripts/profile_glyph_sources.py`, `scripts/write_glyphs.py`, `scripts/generate_glyph_batch.py`, `scripts/generate_ur3.py` (tool option) |

## Interfaces

| Interface | File |
|---|---|
| `BrushConfig` | `ur3_draw/config/brush_config.py` |
| `BrushFootprint`, `BrushFootprintModel` | `ur3_draw/brush/footprint_model.py` |
| `PaperRaster` | `ur3_draw/brush/paper_raster.py` |
| `InkChange`, `InkRecord`, `InkModel` | `ur3_draw/runtime/ink_model.py` |
| `BrushInk` | `ur3_draw/runtime/brush_ink.py` |
| `CameraRenderer.upload_texture` | `ur3_draw/runtime/camera_renderer.py` |
| `BrushSpecBuilder` | `ur3_draw/scene/brush_spec.py` |
| `GlyphStroke`, `Glyph`, `GlyphSource` | `glyph_sources/glyph.py` |
| `MakeMeAHanziSource` | `glyph_sources/hanzi_graphics.py` |
| `FontOutlineReader` | `glyph_sources/font_outline.py` |
| `StrokeRegistrar`, `RegistrationReport` | `glyph_sources/stroke_registration.py` |
| `RegisteredFontSource` | `glyph_sources/registered_font.py` |
| `GlyphPlacement`, `StrokeSamples`, `BrushPlan` and the planners | `ur3_draw/brush_planning/*.py` |
| `GlyphRasterizer`, `GlyphOverlap`, `glyph_overlap` | `draw_metrics/glyph_overlap.py` |

## State

| State | Owner file |
|---|---|
| Bristle direction | `ur3_draw/brush/footprint_model.py` |
| Paper ink mask | `ur3_draw/brush/paper_raster.py` |
| Paper texture pixels, tuft visual | `ur3_draw/runtime/brush_ink.py` |
| Brush parameters | `configs/brush.json` |
| Glyph data and fonts | `data/glyph_sources/` |

# Implementation

## Phase 1

Phase Status: completed

Round: 1

### Goal

A brush tool in the drawing scene whose footprint ink is stamped into a paper texture that `cam_high` and the wrist
camera render. Press depth, bristle direction and footprint radius are recorded per step. Pen-tool outputs are
unchanged.

### Files

- `configs/brush.json`, `ur3_draw/config/brush_config.py`, `ur3_draw/config/__init__.py`
- `ur3_draw/brush/__init__.py`, `ur3_draw/brush/footprint_model.py`, `ur3_draw/brush/paper_raster.py`
- `ur3_draw/scene/brush_spec.py`, `ur3_draw/scene/sheet_spec.py`, `ur3_draw/scene/scene_factory.py`,
  `ur3_draw/scene/__init__.py`
- `ur3_draw/runtime/ink_model.py`, `ur3_draw/runtime/brush_ink.py`, `ur3_draw/runtime/ink_pool.py`,
  `ur3_draw/runtime/camera_renderer.py`, `ur3_draw/runtime/drawing_env.py`, `ur3_draw/runtime/episode_runner.py`,
  `ur3_draw/runtime/__init__.py`
- `scripts/generate_ur3.py` (tool option, default pen), `scripts/check_brush.py`
- `docs/ur3_brush.md`

### Structures

`BrushConfig`, `BrushFootprint`, `BrushFootprintModel`, `PaperRaster`, `InkChange`, `InkRecord`, `InkModel`,
`BrushInk`, `BrushSpecBuilder`.

### Affected Modules

Brush configuration, brush model, UR3 scene, UR3 runtime, entry points.

### Dependencies

None.

### Observation

- Footprint model alone: swept width against depth for straight moves in 8 headings, and width against heading on a
  constant-depth circle, for a centred brush and a tip-set brush (tables).
- Texture placement: stamp an asymmetric marker at known world points, then render `cam_high` and a top-down check
  camera. Report the pixel error between the rendered ink and the projected world points.
- Brush episodes on synthetic sequences (lines in 8 headings with depth ramps; a constant-depth circle):
  - steps/s with brush ink against pen ink;
  - texture upload time per step;
  - GPU MiB;
  - limits.
- Pen regression: three SVG episodes generated before and after the change, with arrays, observations and images
  compared bit for bit.
- Frames from both cameras showing brush ink.

## Phase 2

Phase Status: completed

Round: 1

### Goal

Stroke-segmented, ordered glyphs for several fonts:
- Make Me a Hanzi as the template;
- at least two further fonts with open licenses, at least one of them a brush or Kai style, registered stroke by
  stroke onto the template.

The phase also surveys other stroke-segmented sources and their licenses.

### Files

- `pyproject.toml`, `uv.lock` (fonttools and any registration dependency; package `glyph_sources`)
- `glyph_sources/__init__.py`, `glyph_sources/glyph.py`, `glyph_sources/hanzi_graphics.py`,
  `glyph_sources/font_outline.py`, `glyph_sources/stroke_registration.py`, `glyph_sources/registered_font.py`
- `scripts/fetch_glyph_data.sh`, `scripts/profile_glyph_sources.py`
- `docs/glyph_sources.md`

### Structures

`GlyphStroke`, `Glyph`, `GlyphSource`, `MakeMeAHanziSource`, `FontOutlineReader`, `StrokeRegistrar`,
`RegistrationReport`, `RegisteredFontSource`.

### Affected Modules

Glyph sources, project base (dependencies).

### Dependencies

None.

### Observation

- Character coverage per source and the intersection with GB2312 level 1, plus a license table.
- Registration quality on a sample of at least 300 characters per font:
  - share of the font's ink area assigned to a stroke;
  - per-stroke area ratio to the template;
  - share of median samples inside their stroke outline;
  - stroke-count agreement;
  - failure list with reasons.
- Overlay images (template strokes over registered strokes) for a fixed character set.
- Throughput in glyphs per second.

## Phase 3

Phase Status: completed

Round: 1

### Goal

A measured comparison of simulation engines for brush writing, with a recommendation, and a fit of the kinematic
footprint parameters to a physical bristle-tuft simulation.

### Files

- `scripts/setup_engine_envs.sh` (environments under `third_party/engines/<engine>/`)
- `experiments/engine_compare/*.py`: one bristle-tuft benchmark per engine with a shared scenario definition, plus
  `fit_footprint.py`
- `docs/engine_comparison.md`

### Structures

A shared scenario: a tuft of bristles fixed to a rigid handle, pressed into a plane to depths 0–14 mm, then dragged
along straight lines in several headings and around a turn. Footprints are taken from the contact points of the
bristles with the plane.

### Affected Modules

Engine comparison, entry points.

### Dependencies

None.

### Observation

Per engine (MuJoCo 3.17 required; Genesis, PyBullet and others as installable within the budget; Isaac Sim and
SAPIEN at least from documentation):
- versions, install size and time, and license;
- bristle model (bodies, joints, contact type);
- steps/s and real-time factor, on CPU and on GPU where available;
- GPU MiB;
- stability (penetration, explosions, parameter sensitivity);
- footprint width against depth;
- trailing offset against heading;
- response at a turn;
- whether the engine loads the UR3 MJCF or URDF, renders cameras and updates a texture at run time.

Plus the fitted `k_radius`, `k_tail` and `turn_length`, with their residuals.

## Phase 4

Phase Status: completed

Round: 2

### Goal

Glyph-to-brush target planning that inverts the footprint model, including direction, and a script that writes
brush canonical episodes for given characters and fonts. The phase reports the glyph overlap per character and
decides whether to adopt the footprint parameters fitted in Phase 3.

### Files

- `ur3_draw/brush_planning/__init__.py`, `glyph_placement.py`, `stroke_profile.py`, `press_planner.py`,
  `target_builder.py`
- `draw_metrics/glyph_overlap.py`, `draw_metrics/__init__.py`
- `ur3_draw/runtime/drawing_rig.py`, `ur3_draw/runtime/__init__.py`: `Workcell` and `DrawingRig` moved out of
  `scripts/generate_ur3.py`, so the brush scripts build the same rig; `scripts/generate_ur3.py`,
  `scripts/check_brush.py` import them
- `scripts/write_glyphs.py`
- `configs/brush.json` (when the fitted values are adopted)
- `docs/ur3_brush.md` (planning section)

### Structures

`GlyphPlacement`, `StrokeSamples`, `BrushPlan`, `StrokeProfiler`, `PressPlanner`, `BrushTargetBuilder`,
`GlyphRasterizer`, `GlyphOverlap`.

### Affected Modules

Brush planning, drawing metrics, entry points.

### Dependencies

Phases 1, 2 and 3.

### Observation

For a fixed set of characters (永, 你好世界 and 20 more) in the Make Me a Hanzi source and the Phase 2 fonts, compare
planning without and with the direction term, and with the default and the fitted parameters:
- glyph overlap (IoU, precision, recall);
- per-stroke width error;
- press-depth tracking error;
- limits.

Images of the ink rendered by the simulation cameras, beside the font glyph.

The planner's handling of ISSUE-009 (headings near the tip-set direction) and ISSUE-012 (depth lag at plunge and
rise) is measured: depth error against the planned depth rate, width error near the tip-set heading.

Pen-tool outputs stay bit-identical after the rig move: the three-SVG check of Phase 1 is rerun.

## Phase 5

Phase Status: completed

Round: 3

### Goal

Batch generation of brush episodes over characters × fonts, with measured throughput, storage and quality, and an
analysis of how to scale to full character sets and more fonts.

### Files

- `scripts/generate_glyph_batch.py` (workers, GPU sampling and budget stop as in `scripts/generate_ur3.py`)
- `docs/glyph_batch.md`

### Structures

One canonical file per (font, chunk of characters); `char` and `font` are episode attributes.

### Affected Modules

Entry points.

### Dependencies

Phase 4.

### Observation

A batch of at least 300 characters × all available fonts, or a time-bounded run reported as such:
- steps/s and characters per hour per worker and in total;
- GPU MiB and RAM;
- bytes per character with and without images;
- the distribution of glyph overlap per font;
- failure categories with examples;
- projected time and storage for GB2312 level 1 (3,755 characters) and for all 9,574 characters per font.
