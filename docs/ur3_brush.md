# UR3 Brush

The brush is the second tool of the UR3 drawing scene, beside the pen (`docs/ur3_generator.md`). Its ink is a
kinematic footprint model driven by the tip position and the press depth. The footprints are stamped into a paper
ink raster, and the raster is shown through a paper texture that `cam_high` and the right wrist camera render. The
arm, IK, rig limits and canvas fit are those of the pen: the brush tip is the same site at the same offset.

Files: `configs/brush.json`, `ur3_draw/config/brush_config.py`, `ur3_draw/brush/` (`footprint_model.py`,
`paper_raster.py`), `ur3_draw/scene/brush_spec.py`, `ur3_draw/scene/sheet_spec.py`, `ur3_draw/scene/scene_factory.py`,
`ur3_draw/runtime/` (`ink_model.py`, `brush_ink.py`, `ink_pool.py`, `camera_renderer.py`, `drawing_env.py`,
`episode_runner.py`, `canonical_output.py`), `scripts/generate_ur3.py` (`--tool`), `scripts/check_brush.py`. Brush
planning from glyphs: section Brush planning.

## Brush in the scene

`SceneFactory.brush_scene(canvas, brush)` builds the workcell, the brush on the right arm (`BrushSpecBuilder`), the
textured paper (`SheetSpecBuilder.add_textured_paper`) and `gravcomp` 1 on every arm and gripper body, as the pen's
`drawing_scene`. It has no ink-dot pool. Distances along the brush axis (the pinch-site z axis) are measured from the
pinch site towards the tip.

| Element | Content |
|---|---|
| Tip site `right/pen_tip` | at `tip_offset` = 0.05 m, pinch-site orientation (the pen's site) |
| Tuft `right/brush_tuft` | ellipsoid, semi-axes (5, 5, 15) mm at rest, from the ferrule at 0.02 m to the tip; colour (0.11, 0.10, 0.09) |
| Handle `right/brush_handle` | cylinder of diameter 12 mm from the ferrule back to 0.08 m behind the pinch site (the pen body's end); colour (0.62, 0.45, 0.24) |
| Paper | geom `paper` with material and 2D texture `paper_ink`, 1024 × 1024 texels, flat (247, 243, 232) when compiled |
| Gripper closure | pad gap = handle diameter 12 mm: `gripper_pen_ctrl` 0.861731, as with the pen |

Tool geoms: group 2, contype 0, conaffinity 0, density 0. The brush scene has 125 geoms and 3 textures: handle geom
91, tuft geom 92, `right/pen_tip` site 6. Both arms' `ArmIndex` equal the pen drawing scene's, except the right arm's
collision geom ids. Those ids follow the tool geoms and shift by one, because the brush adds two geoms where the pen
adds one.

## Configuration

`configs/brush.json` (`BrushConfig`; `load` requires exactly these keys):

| Field | Value | Meaning |
|---|---|---|
| `tip_offset` | 0.05 m | tip site beyond the pinch site |
| `handle_diameter` | 0.012 m | held diameter |
| `tuft_length`, `tuft_diameter` | 0.03 m, 0.01 m | rest tuft |
| `k_radius` | 0.5 | belly radius per press depth |
| `k_tail` | 0.6 | bristle-tip reach beyond the belly per press depth |
| `turn_length` | 0.004 m | travel over which the bristles turn |
| `tip_set_bias` | 0.5 | weight of the tip-set direction in the bristles' equilibrium direction |
| `tip_set_angle_deg` | 150 | tip-set direction in the top-down view: view left, 30° above horizontal; world (−0.5, −0.866) |
| `max_depth` | 0.014 m | depths above it give its footprint |
| `ink_rgb` | (24, 22, 20) / 255 | ink |
| `paper_px_per_m` | 4000 | paper raster resolution: 1188 × 840 px over the A4 paper |

The top-down view has view right = world +y and view up = world −x. View angles are counter-clockwise from view
right.

## Footprint model

`BrushFootprintModel` (`ur3_draw/brush/footprint_model.py`), world xy in metres, press depth d = paper top − tip-site
z, d clipped to `max_depth`:

- belly: disc of radius r = k_radius · d centred on the tip xy;
- bristle tip at distance R = r + k_tail · d along the bristle direction u;
- outline: convex hull of the disc and the bristle tip, sampled with 32 arc segments;
- u is the tip-set direction u_set at touch-down. While pressed, each move δ turns u towards
  u_eq = normalize((1 − b) · (−δ / |δ|) + b · u_set) by min(1, |δ| / turn_length). A lift (d ≤ 0) resets u to
  u_set.
- `swept_width(d, h, u)` = r + max(r, R · |u · n|), n ⊥ h: the outline's extent across the heading.

For b = 0.5, u_eq is undefined when the heading equals u_set (view angle 150°) and turns by 180° across it. The
bristles then swing over about `turn_length` of travel (Measurements, circle).

## Paper raster and texture

- `PaperRaster(centre, size, px_per_m)` (`ur3_draw/brush/paper_raster.py`): uint8 mask, 0 paper, 255 ink. Rows run
  along world +x and columns along world +y, and the raster covers the paper exactly. `stamp(polygon)` inks every
  pixel whose centre lies inside a convex polygon, by a scan-line fill of the rows the polygon spans. Each stamp at
  4 px/mm takes about 27 µs. A disc of radius 5 mm inks 1,264 px, against an area of 1,256.6 px.
- Texture mapping on the paper box (MuJoCo 3.17, `texuniform` false, `texrepeat` 1 × 1): the texture is stretched
  once over each face. On the top face texture columns run along world +x and texture rows along world −y. Probe:
  markers written at texels (row 0, col 0), (row 0, col W−1) and (row H−1, col 0) of a 297 × 210 texture render at
  paper-relative (−138.8, +95.3), (+138.8, +95.3) and (−138.8, −95.3) mm. The texel centres are at (∓138.5, ±95.0)
  mm (`runs/phase1_brush/probes/tex_probe.txt`).
- Texture size: `paper_texture_size` takes the power of two nearest to the raster's pixel count per side (log scale):
  1188 × 840 px → 1024 × 1024 texels. Each texel shows the raster pixel under its centre. With a texture of the
  raster's own size (1188 × 840), the minified ink in `cam_high` is offset by a mean of (+0.50, −0.71) px (row, column)
  at 640 × 360. With 1024 × 1024 or 2048 × 2048 texels the offset is at most 0.08 px. Disc geoms at the same points,
  rendered without a texture, are offset by 0.01 px, so the camera projection is exact
  (`runs/phase1_brush/probes/offset_probe.txt`). Mipmap levels of a texture with an odd side are a hypothesis for the
  shift; it is not verified.

## Runtime

- `InkModel` (`ur3_draw/runtime/ink_model.py`): `reset() → InkChange`, `update(tip_world) → InkChange`, `count()`,
  `coverage(pressed_targets_xy)`, `record() → InkRecord`. `InkChange.kinematics` asks for `mj_kinematics`;
  `InkChange.texture_id` asks for `CameraRenderer.upload_texture`. `UR3DrawingEnv` and `EpisodeRunner` take an
  `InkModel`. `InkPool` (pen) implements it with its previous behaviour.
- `BrushInk(model, texture_id, tuft_geom_id, canvas, frame, config)`, per `update` with the post-step tip:
  1. 8 sub-steps from the previous step's tip (one for the first update after `reset`). The tip xy is interpolated.
     The depth is interpolated while pressed at both ends; otherwise the sub-steps before the last have depth 0 and
     the last has the step's depth.
  2. `BrushFootprintModel.advance` per sub-step; each footprint is stamped into the `PaperRaster`.
  3. The texels over the stamped bounding box are written into `model.tex_data`; `texture_id` is returned.
  4. Tuft visual from the step's depth d (clipped to `max_depth`): the visible length is L − d and the radius grows by
     √(L / (L − d)) (constant ellipsoid volume). The centre moves d / 2 towards the ferrule, so the tuft ends at the
     paper top. The geom's `geom_size` and `geom_pos` change and `kinematics` is returned.
  5. Recorded: press depth after the step (0 in the air), the last footprint's bristle direction ((0, 0) in the air)
     and its belly radius (0 in the air).
  `count()` counts the updates that stamped a footprint. `coverage` is the share of points on inked raster pixels.
- `CameraRenderer` owns one explicit view per camera: GL context, `MjrContext` (font scale 150, offscreen),
  `MjvScene`, default `MjvOption`, fixed `MjvCamera`. It renders with the steps of `mujoco.Renderer`.
  `upload_texture(id)` runs `mjr_uploadTexture` in every camera's context.

### Episode outputs

Brush episodes carry the pen episode keys, without `arrays/ink_dots_xyz`, plus:

| Key | Shape, dtype | Content |
|---|---|---|
| `arrays/press_depth` | (T,) float64 | m, after each step, 0 in the air |
| `arrays/bristle_dir` | (T, 2) float64 | world unit vector while pressed, (0, 0) in the air |
| `arrays/footprint_radius` | (T,) float64 | m, belly radius, 0 in the air |
| `arrays/paper_mask` | (1188, 840) uint8 | final raster, rows along world +x, uncompressed (1.0 MB) |
| `obs/ink_count` | (T,) int32 | inking updates before row t |

The canonical file's robot is `ur3_ag105145_brush` and its `generation` attribute is
`{"tool": "brush", "brush": <BrushConfig>}`. Pen files keep robot `ur3_ag105145_pen` and generation `{}`.
`scripts/generate_ur3.py --tool brush` writes such files.

## Interfaces

```python
# ur3_draw/config/brush_config.py
BrushConfig(tip_offset, handle_diameter, tuft_length, tuft_diameter, k_radius, k_tail, turn_length, tip_set_bias,
            tip_set_angle_deg, max_depth, ink_rgb, paper_px_per_m)
    @staticmethod
    def load(path: Path) -> "BrushConfig": ...
    def save(self, path: Path) -> None: ...

# ur3_draw/brush/footprint_model.py
BrushFootprint(centre_xy, radius, tip_xy, bristle_dir, polygon_xy)
class BrushFootprintModel:
    def __init__(self, config: BrushConfig) -> None: ...
    def reset(self) -> None: ...
    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None: ...  # None when depth <= 0
    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float: ...

# ur3_draw/brush/paper_raster.py
class PaperRaster:
    def __init__(self, centre_xy: np.ndarray, size_xy: np.ndarray, px_per_m: float) -> None: ...
    def reset(self) -> None: ...
    def stamp(self, polygon_xy: np.ndarray) -> None: ...
    def mask(self) -> np.ndarray: ...  # (H, W) uint8 read-only view, rows along world +x
    def world_to_px(self, xy: np.ndarray) -> np.ndarray: ...  # continuous (row, column), pixel centres at +0.5

# ur3_draw/scene/brush_spec.py
def tuft_geom_name(arm: str) -> str: ...
class BrushSpecBuilder:
    def __init__(self, arm: str, brush: BrushConfig) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...

# ur3_draw/scene/scene_factory.py
class SceneFactory:
    def brush_scene(self, canvas: CanvasConfig, brush: BrushConfig) -> DrawingScene: ...

# ur3_draw/runtime/brush_ink.py
class BrushInk:  # InkModel
    def __init__(self, model: mujoco.MjModel, texture_id: int, tuft_geom_id: int, canvas: CanvasConfig,
                 frame: PainterFrame, config: BrushConfig) -> None: ...
```

`SheetSpecBuilder`, `DrawingScene`, `CameraRenderer`, `InkModel`, `InkPool`, `UR3DrawingEnv`, `EpisodeRunner` and
`UR3CanonicalOutput` are listed in `docs/ur3_generator.md`.

State ownership: `BrushFootprintModel` owns the bristle direction and the last tip xy. `PaperRaster` owns the mask.
`BrushInk` owns the paper texture's `model.tex_data`, the tuft's `geom_size` and `geom_pos`, and the step records.

## Measurements

Measured on 2026-11-20 with MuJoCo 3.17.0 (`.venv`), EGL on the RTX 5090. Two other phases of this project and
another user's jobs ran beside the measurements: load average 11–12 on 32 threads, 4.3–7.6 GB of the device in use,
GPU utilisation 31–100 %. Raw output: `runs/phase1_brush/` (`footprint*.{json,csv}`, `texture.json`,
`texture_*.png`, `episodes.json`, `frames/`, `pen_regression.json`, `brush_svg_obs/`, `probes/`).

### Pen regression

Three SVG episodes (`generate_ur3.py svg --limit 3`: alarm_clock, apple, backpack; 4,808 steps) were generated
before the change (`data/generated/ur3/phase1_baseline/pen3.canonical.h5`) and after it
(`data/generated/ur3/phase1_after/pen3.canonical.h5`). All 39 datasets, including images, observations, actions and
arrays, are equal byte for byte in dtype, shape and content. All 55 attributes are equal
(`check_brush.py pen-regression`).

### Footprint: straight strokes

60 mm strokes at constant depth, advanced in 0.25 mm steps (2 mm per control step / 8 sub-steps). The measured width
is the inked area of the band 10–20 mm past the stroke centre, divided by 10 mm. It is measured on a 20 px/mm raster
and compared with `swept_width` at the window's bristle direction (`footprint_lines.csv`).

Centred brush (b = 0): the width equals the depth (2 k_radius d) at every heading. Measured − predicted:
−0.03 … +0.02 mm.

Tip-set brush (b = 0.5), measured / predicted (mm):

| Heading (view °) | Bristle (view °) | d 2 mm | 6 mm | 10 mm | 14 mm |
|---:|---:|---|---|---|---|
| 0 | 165.0 | 2.00 / 2.00 | 6.00 / 6.00 | 10.00 / 10.00 | 14.00 / 14.00 |
| 45 | 187.5 | 2.32 / 2.34 | 6.98 / 7.02 | 11.68 / 11.70 | 16.30 / 16.37 |
| 90 | 210.0 | 2.82 / 2.91 | 8.63 / 8.72 | 14.45 / 14.53 | 20.25 / 20.34 |
| 135 | 232.5 | 3.07 / 3.18 | 9.42 / 9.54 | 15.80 / 15.91 | 22.14 / 22.27 |
| 180 | 75.0 | 3.01 / 3.13 | 9.27 / 9.38 | 15.52 / 15.63 | 21.76 / 21.88 |
| 225 | 97.5 | 2.69 / 2.75 | 8.16 / 8.24 | 13.67 / 13.73 | 19.15 / 19.22 |
| 270 | 120.0 | 2.10 / 2.10 | 6.30 / 6.30 | 10.50 / 10.50 | 14.67 / 14.70 |
| 315 | 142.5 | 2.02 / 2.00 | 5.98 / 6.00 | 10.01 / 10.00 | 13.97 / 14.00 |

- Over both brushes, 8 headings and 7 depths (2–14 mm), measured − predicted is −0.128 … +0.017 mm at 20 px/mm.
- Where the bristle tip sets the width (s = R · |u · n| > r), the measured width is 0.02–0.13 mm below the
  prediction. The gap is about the same at every depth of a heading and largest at headings 135–180° (0.10–0.13 mm).
- At the scene's 4 px/mm the error is −0.25 … +0.16 mm, within one pixel (0.25 mm).

### Footprint: circle

Radius 40 mm, depth 8 mm, clockwise in the view, measured as the ink extent along the radius at 16 polar angles
(`footprint_circle.csv`). The centred brush gives 8.00 mm at every heading. Tip-set brush, measured / predicted (mm)
by heading (view °):

| 270 | 292.5–22.5 | 45 | 67.5 | 90 | 112.5 | 135 | 157.5 | 180 | 202.5 | 225 | 247.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8.76 / 8.78 | 8.00 / 8.00 | 9.06 / 9.01 | 10.28 / 10.32 | 11.40 / 11.41 | 12.06 / 12.31 | 11.40 / 8.00 | 12.64 / 12.80 | 12.40 / 12.60 | 11.98 / 12.07 | 11.26 / 11.23 | 10.06 / 10.12 |

At heading 135° the heading passes the tip-set direction (150°). There the bristle direction swings by about 170° over
about 16 mm of arc. The footprint at the ray has its tail along the motion (predicted 8.00 mm), while the ink across
the ray comes from neighbouring footprints with the tail swung sideways (11.40 mm). Elsewhere measured − predicted is
−0.25 … +0.05 mm.

### Texture placement

The brush scene, right arm raised (joints (0, −π/2, 0, −π/2, 0, 0)), left arm at home. `BrushInk.update` stamps six
touch-down footprints at depths 4–14 mm, at asymmetric points over the paper. They are uploaded and rendered. Each
ink region (pixels that differ from the render before the stamping by more than 60 in summed RGB) is compared with
the projection of its footprint's area centroid (`texture.json`, `texture_*.png`):

| Camera | Size | mm per px along world x at the markers | Regions matched | Error mean / max (px) |
|---|---|---|---|---|
| `cam_high` | 640 × 360 | 2.4–3.5 | 6 of 6, 0 unmatched | 0.21 / 0.39 |
| `cam_high` | 320 × 180 | 4.8–7.0 | 6 of 6, 0 unmatched | 0.14 / 0.22 |
| top-down free camera, arms hidden | 800 × 600 | 0.55 | 6 of 6, 0 unmatched | 0.27 / 0.36 |

The texels written step by step equal the texture computed whole from the final mask (0 differing texels). The two
`cam_high` contexts hold 352 MiB of GPU memory.

### Tuft visual

Tip placed by IK at the paper centre at each depth, then `BrushInk.update` and `mj_kinematics`:

| Press depth (mm) | 0.00 | 4.00 | 8.00 | 14.00 | 20.00 |
|---|---|---|---|---|---|
| Visible tuft length (mm) | 30.0 | 26.0 | 22.0 | 16.0 | 16.0 |
| Tuft radius (mm) | 5.00 | 5.37 | 5.84 | 6.85 | 6.85 |
| Tuft lower end − paper top (mm) | 0.0000 | −0.0000 | −0.0000 | −0.0035 | −6.0 |

Beyond `max_depth` the visual stops shortening and its lower end goes below the paper.

### Texture upload cost

`mjr_uploadTexture` of one RGB texture into one context, mean of 50 uploads (`probes/upload_bench.txt`): 594 × 420
0.12 ms, 891 × 630 0.21 ms, 1188 × 840 0.37 ms, 1782 × 1260 0.81 ms, 2376 × 1680 1.40 ms. In the brush episodes
(1024 × 1024 texels, two contexts) one upload took 0.80–1.35 ms.

### Synthetic episodes, pen against brush

Sequences in the UR3 painter frame, converted to BURGER's frame:

- `lines`: 8 strokes radiating from the paper centre (view headings 0–315°, 15–75 mm from the centre), with target
  depth ramps 1 → 14 mm. Each stroke has a 4 mm/step travel at lift height (45 mm), a descent to 8 mm above the
  paper, a 0.5 mm/step plunge, a 2 mm/step stroke and a 2 mm/step rise. 996 steps.
- `circle`: radius 40 mm at depth 8 mm, clockwise. 197 steps.

Each sequence ran 3 times per process, in four processes alternating pen, brush, pen, brush (`episodes.json`). Per
step (ms) and steps/s of the episode loop, min … max over the 6 runs per tool:

| Tool | Sequence | Steps/s | Ink update | Upload | Uploads per step | Render (2 cameras) |
|---|---|---|---|---|---|---|
| pen | lines | 491 … 520 | 0.002–0.004 | 0 | 0 | 1.24–1.31 |
| pen | circle | 666 … 712 | 0.003–0.004 | 0 | 0 | 0.71–0.75 |
| brush | lines | 175 … 481 | 0.33–0.58 | 0.45–0.75 | 0.555 | 0.66–4.29 |
| brush | circle | 184 … 420 | 0.43–0.47 | 0.60–0.73 | 0.746 | 0.67–3.72 |

- The pen scene of this check has a 996-dot pool, and its render time includes those geoms.
- The brush render time ranged from 0.66 to 4.3 ms between runs. The highest values coincide with 100 % GPU
  utilisation by other processes.
- In earlier sequential runs, brush render was 0.47–0.90 ms per step.
- GPU memory per process: pen 426 MiB, brush 432 MiB.
- Setup (scene, renderers, IK): 0.56–0.64 s.

Identical in every run of both tools (the tool is visual only):

| Quantity | lines | circle |
|---|---|---|
| Tip error mean / p95 (mm) | 2.63 / 5.79 | 2.96 / 5.54 |
| IK non-converged, arm contacts, joint- and tip-speed violations, elbow and wrist-axis band entries | 0 | 0 |
| Max joint speed (rad/s); min elbow (°) | 0.411; 75.8 | 0.357; 95.3 |

Brush only:

| Quantity | lines | circle |
|---|---|---|
| Pressed target steps | 544 | 145 |
| Press-depth error mean / p95 (mm) | 0.52 / 2.37 | 0.14 / 0.75 |
| p95, steady rows (target-depth change ≤ 0.5 mm per step) / other pressed rows | 0.41 / 2.89 | 0.59 / 2.21 |
| Max press depth (mm) | 13.67 (target 14) | 8.00 |
| Inking updates; coverage of pen-down targets | 552; 1.0 | 146; 1.0 |
| Inked raster pixels | 82,906 | 39,952 |

Frames (`runs/phase1_brush/frames/`): `brush_{lines,circle}_{cam_high,wrist}.png` (rows 0, T/4, T/2, 3T/4, T − 1),
`brush_*_paper_top_down.png` (final paper, arms hidden), `brush_*_paper_mask.png`, and the pen strips
`pen_*_{cam_high,wrist}.png`. The ink appears in both cameras as the strokes are drawn.

### Generator with the brush on pen sequences

`generate_ur3.py svg --limit 3 --tool brush --hold-check` (`runs/phase1_brush/brush_svg_obs/`) writes a valid
canonical file: 3 episodes, 4,808 steps, `validate_file` passes, with the brush arrays above. The SVG targets lie on
the paper top, so the press depth stays at most 0.01 mm. 112, 406 and 479 steps are pressed, but no raster pixel is
inked (coverage 0). Brush episodes need planned depths below the paper.

- The hold check gives the pen scene's values: joint errors 7.7e−14 (left) and 6.3e−14 rad (right), tip
  displacement 2.6e−14 m.
- One worker: 541 steps/s in the episode loop and 432 MiB of GPU memory. The pen baseline run of the same three SVGs
  gave 370 steps/s and 426 MiB; its pool held 2,332 dots, at different machine load.

## Brush planning

Glyph-to-brush planning turns a stroke-segmented glyph (`docs/glyph_sources.md`) into tool-tip targets with planned
press depths, and `scripts/write_glyphs.py` runs them on the brush rig and writes brush canonical episodes, one
character each.

Files: `ur3_draw/brush_planning/` (`glyph_placement.py`, `stroke_profile.py`, `press_planner.py`,
`target_builder.py`, `plan_replay.py`, `glyph_planner.py`, `glyph_episode.py`), `draw_metrics/glyph_overlap.py`,
`draw_metrics/stroke_width.py`, `draw_metrics/brush_episode_measures.py`, `ur3_draw/runtime/drawing_rig.py`
(`Workcell`, `DrawingRig`, `docs/ur3_generator.md`), `scripts/write_glyphs.py`, `scripts/report_planning.py`. The
episode of one glyph (`GlyphEpisodeFactory`) is shared with the batch generator (`docs/glyph_batch.md`).

### Placement

`GlyphPlacement(top_left_xy, size)` places the em box (x right, y down) in the UR3 painter frame: painter x =
top_left_x + size · em_y, painter y = top_left_y + size · em_x. The top-down view has view right = world +y and view
down = world +x, so the characters read upright in `arrays/paper_mask` (rows along world +x) and in `cam_high`
(verified on rendered episodes, `runs/phase4_planning/images/`). `GlyphPlacement.centred(centre, size)` centres the em
box on a painter point; `write_glyphs.py` centres it on the canvas centre (`configs/canvas.json` `ur3_centre_xy`).

### Stroke profile

`StrokeProfiler.samples(stroke, placement, spacing)` resamples the placed median at N = max(2, ⌈L / spacing⌉ + 1)
points evenly spaced in arc length (at most `spacing` apart) and gives each sample the half-width w/2 = its distance
to the stroke's own outline polygon.

### Press planner

`PressPlanner(config, direction, substeps).profile(samples, model)` → `PressProfile`; `depths` returns its depth.

- Heading h_k: from sample k − 1 to k (sample 0: towards sample 1).
- `direction` False (naive, the prototype's rule): bristles taken to trail the heading, swept width 2 k_radius d, so
  d = (w/2) / k_radius.
- `direction` True: the footprint model is advanced along the samples as `BrushInk` advances it (touch-down at
  sample 0 with the bristles at the tip set, then `substeps` = 8 interpolated updates per sample interval). Each
  sample is inverted with its own simulated bristle direction u_k: d_k = w_k / (`swept_width(max_depth, h_k, u_k)` /
  `max_depth`). The swept width is proportional to the depth up to `max_depth`.
- d is clipped to [0, `max_depth`]; a sample whose width exceeds the swept width at `max_depth` is clipped.

Where the heading passes the tip-set direction (ISSUE-009), the simulated bristle direction swings across the stroke.
The per-sample inversion follows the swing, because each sample uses its own simulated direction (ISSUE-009
measurement below). A swing guard was measured and not kept: it used the most sideways bristle direction within a
window of arc length around each sample (commit `0f44374`).

### Target rows

`BrushTargetBuilder(profiler, planner, model, canvas, motion).build([(glyph, placement), ...])` → `BrushPlan`. Per
stroke, one row per control step in the UR3 painter frame (z = paper top − depth):

| Segment | `MotionSettings` field | `write_glyphs.py` value |
|---|---|---|
| travel at lift height to above the first sample | `lift_height`, `travel_step` | 45 mm (BURGER's `LIFT_Z` at scale 0.5), 4 mm/step |
| descent to the approach height | `approach_height`, `travel_step` | 8 mm, 4 mm/step |
| slow final approach to the paper top | `approach_step` | 2 mm/step |
| plunge to the first sample's depth | `plunge_step` | 0.5 mm/step |
| hold at the first sample | `dwell_steps` | 2 rows |
| one row per further sample | `spacing` | 2 mm (4 cm/s) |
| rise to the approach height, then to the lift height | `rise_step`, `travel_step` | 0.5 mm/step, 4 mm/step |
| z of row t commanded from planned row t + lead | `depth_lead_steps` | 0 |

The rows are converted with `CanvasMap.to_burger`. `BrushPlan` holds `targets_burger` (T, 3), `depth` (T,) (planned
press depth after each row, max(0, paper top − row z)), `stroke_index` (T,) (−1 in the air) and `strokes`
(`PlannedStroke`: glyph and stroke index, `StrokeSamples`, `PressProfile`, the row of each sample).

`PlanInkReplay(canvas, frame).replay(plan, ink)` feeds the planned tip path (row xy at the paper top minus the planned
depth) to an ink model without the arm: the ink under ideal tracking.

### Measures

- `GlyphRasterizer(frame).mask(glyph, placement, raster)`: the union of the stroke outlines (nonzero winding per
  outline) on the grid of a `PaperRaster` (pixel centres), i.e. the grid of `arrays/paper_mask`; `stroke_masks` per
  stroke.
- `glyph_overlap(ink, glyph)` → `GlyphOverlap(iou, precision, recall)`: |I ∩ G| / |I ∪ G|, |I ∩ G| / |I| and
  |I ∩ G| / |G|.
- `StrokeWidthProbe(raster, step, reach).runs(mask, points, normals)`: along the normal through each point, the
  inked run nearest to the point (sampled every 0.05 mm up to 30 mm each side): its length and its centre's offset.
- Width error (`write_glyphs.py`): at each stroke sample, the ink run across the heading minus the run of the
  stroke's own glyph outline. Samples where the whole glyph's run is more than 0.3 mm longer than the own stroke's
  (crossings) are excluded. The tip-set band is the samples whose heading lies within 20° of the tip-set direction
  (view 150°). The per-stroke width error is the mean over a stroke's samples.
- Depth error: |press depth after step t − planned depth of row t| over rows with planned depth > 0. The planned
  depth rate is |d_t − d_(t−1)| per row.

### `scripts/write_glyphs.py`

Characters × sources (`makemeahanzi` and the registered fonts of the font catalog) × em box sizes, one character
per episode, with `--planner naive|direction` and `--brush <config>`. Each episode carries the brush episode keys
plus `arrays/press_depth_planned` (T,) and `arrays/stroke_index` (T,), and the attributes `char`, `font`,
`placement` (top-left painter xy, size), `planner`, `motion`, `glyph_overlap`, `replay_overlap`, `clipped_share` and
`width_error`. The file's language is "write the character with a brush"; the character is the attribute `char`.
The episode source is `{"kind": "svg", "path": "glyph:<font>:<char>"}`. A failed registration skips the job
(`failures.json`). `--replay-only` measures the replay ink without the arm and writes no canonical file. Per-episode
measures: `episodes.jsonl`; per sample: `samples.npz`; per row: `rows.npz`.

### Interfaces

```python
# ur3_draw/brush_planning/glyph_placement.py
@dataclass(frozen=True)
class GlyphPlacement:
    top_left_xy: np.ndarray    # (2,) UR3 painter m of the em corner shown at the top left of the view
    size: float                # m
    @staticmethod
    def centred(centre_xy: np.ndarray, size: float) -> "GlyphPlacement": ...
    def to_painter(self, em: np.ndarray) -> np.ndarray: ...  # (N, 2) em -> (N, 2) painter xy

# ur3_draw/brush_planning/stroke_profile.py
StrokeSamples(xy: np.ndarray, half_width: np.ndarray)  # (N, 2) painter m, (N,) m
class StrokeProfiler:
    def samples(self, stroke: GlyphStroke, placement: GlyphPlacement, spacing: float) -> StrokeSamples: ...

# ur3_draw/brush_planning/press_planner.py
PressProfile(depth, target_width, heading, bristle_dir, width_per_depth, clipped)  # per sample
class PressPlanner:
    def __init__(self, config: BrushConfig, direction: bool, substeps: int) -> None: ...
    def depths(self, samples: StrokeSamples, model: BrushFootprintModel) -> np.ndarray: ...
    def profile(self, samples: StrokeSamples, model: BrushFootprintModel) -> PressProfile: ...

# ur3_draw/brush_planning/target_builder.py
MotionSettings(spacing, travel_step, lift_height, approach_height, approach_step, plunge_step, rise_step,
               dwell_steps, depth_lead_steps)
PlannedStroke(glyph, stroke, samples, profile, rows)
BrushPlan(targets_burger, depth, stroke_index, strokes)
class BrushTargetBuilder:
    def __init__(self, profiler: StrokeProfiler, planner: PressPlanner, model: BrushFootprintModel,
                 canvas: CanvasConfig, motion: MotionSettings) -> None: ...
    def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]]) -> BrushPlan: ...

# ur3_draw/brush_planning/plan_replay.py
class PlanInkReplay:
    def __init__(self, canvas: CanvasConfig, frame: PainterFrame) -> None: ...
    def tips_world(self, plan: BrushPlan) -> np.ndarray: ...  # (T, 3)
    def replay(self, plan: BrushPlan, ink: InkModel) -> InkRecord: ...

# draw_metrics/glyph_overlap.py
GlyphOverlap(iou: float, precision: float, recall: float)
def glyph_overlap(ink_mask: np.ndarray, glyph_mask: np.ndarray) -> GlyphOverlap: ...
class GlyphRasterizer:
    def __init__(self, frame: PainterFrame) -> None: ...
    def mask(self, glyph: Glyph, placement: GlyphPlacement, raster: PaperRaster) -> np.ndarray: ...  # (H, W) uint8
    def stroke_masks(self, glyph: Glyph, placement: GlyphPlacement, raster: PaperRaster) -> list[np.ndarray]: ...

# draw_metrics/stroke_width.py
BandRuns(width: np.ndarray, offset: np.ndarray)  # (N,) m, NaN without ink within reach
class StrokeWidthProbe:
    def __init__(self, raster: PaperRaster, step: float, reach: float) -> None: ...
    def runs(self, mask: np.ndarray, points_xy: np.ndarray, normals: np.ndarray) -> BandRuns: ...
```

State ownership: `BrushPlan` owns the planned depth per row and is written only by `BrushTargetBuilder.build`.
With the direction term, `PressPlanner` resets the footprint model it is given before and after the simulation.

### Measurements

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090 (other users' jobs held 5.0–5.6 GB of the device). Six
episode processes or eight replay processes ran at once (load average up to 7 on 32 threads). Raw output:
`runs/phase4_planning/` (`pen_regression/`, `replay/`, `robot/`, `arc_issue009_head.json`, `images/`,
`brush_fitted.json`). Episodes: `data/generated/ur3/phase4_planning/grid_<brush>_<planner>_<size cm>_<font>.canonical.h5`.

Character set (25): 永 你 好 世 界 plus 一 二 人 口 山 中 心 水 木 月 天 风 东 书 学 我 爱 道 德 赢 (1–17 strokes).
Sources: `makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc`; `zhi_mang_xing` as a stress case
(心 fails registration there). Brush parameters: `configs/brush.json` ("default") and the Phase 3 fit to flex_qs
("fitted": k_radius 0.202, k_tail 0.431, turn_length 7.93 mm, the rest as default;
`runs/phase4_planning/brush_fitted.json`).

#### Pen regression after the rig move

`generate_ur3.py svg --limit 3` (alarm_clock, apple, backpack; 4,808 steps) with the script before the move and with
`DrawingRig.build`, in the same checkout path: all 39 datasets and all 55 attributes are equal byte for byte
(`runs/phase4_planning/pen_regression/pen_regression.json`). Against the Phase 1 baseline
(`data/generated/ur3/phase1_baseline/pen3.canonical.h5`) the only differences are the three episodes' `source`
attributes, whose absolute SVG path contains the checkout directory. `check_brush.py footprint` reproduces the Phase 1
footprint tables byte for byte. `check_brush.py episodes` (now built on `DrawingRig`) gives the Phase 1 tip error,
depth error, ink count, inked pixels, IK and joint-speed values in all 24 runs.

#### Planner under ideal tracking

`write_glyphs.py --replay-only`, the 25 characters × 5 sources (124 episodes per row), ink of `PlanInkReplay`:

| Brush | Planner | Box | IoU | Precision | Recall | Width error mean / mean abs / p95 abs (mm) | Per-stroke abs p50 / p95 (mm) | Tip-set band: samples, mean / mean abs (mm) | Clipped |
|---|---|---|---|---|---|---|---|---|---|
| default | naive | 6 cm | 0.844 | 0.918 | 0.913 | +0.50 / 0.78 / 2.50 | 0.37 / 2.23 | 171, +2.86 / 3.03 | 0 |
| default | direction | 6 cm | 0.837 | 0.962 | 0.865 | −0.14 / 0.44 / 1.35 | 0.21 / 0.97 | 171, +0.66 / 1.31 | 0 |
| default | naive | 7 cm | 0.849 | 0.922 | 0.915 | +0.50 / 0.83 / 2.55 | 0.38 / 2.39 | 203, +3.31 / 3.75 | 0 |
| default | direction | 7 cm | 0.842 | 0.964 | 0.868 | −0.21 / 0.49 / 1.50 | 0.24 / 1.00 | 203, +0.31 / 1.60 | 0 |
| default | naive | 8 cm | 0.854 | 0.925 | 0.917 | +0.56 / 0.91 / 2.80 | 0.42 / 2.52 | 233, +3.87 / 4.45 | 0 |
| default | direction | 8 cm | 0.845 | 0.965 | 0.871 | −0.21 / 0.55 / 1.60 | 0.26 / 1.20 | 233, +0.24 / 1.70 | 0 |
| default | naive | 15 cm | 0.854 | 0.934 | 0.909 | +0.60 / 1.43 / 4.75 | 0.61 / 3.55 | 444, +5.20 / 6.18 | 0.061 |
| default | direction | 15 cm | 0.846 | 0.968 | 0.870 | −0.51 / 0.94 / 3.05 | 0.43 / 2.08 | 443, −0.27 / 2.52 | 0.042 |
| fitted | naive | 6 cm | 0.734 | 0.792 | 0.910 | +1.97 / 2.19 / 9.60 | 1.64 / 6.74 | 171, +8.41 / 8.51 | 0.057 |
| fitted | direction | 6 cm | 0.742 | 0.904 | 0.804 | −0.06 / 0.65 / 2.10 | 0.24 / 1.31 | 171, +1.17 / 1.85 | 0.021 |
| fitted | naive | 7 cm | 0.735 | 0.803 | 0.897 | +1.90 / 2.26 / 9.81 | 1.66 / 5.75 | 203, +8.46 / 8.84 | 0.113 |
| fitted | direction | 7 cm | 0.740 | 0.909 | 0.799 | −0.15 / 0.76 / 2.50 | 0.30 / 1.60 | 203, +0.82 / 2.21 | 0.047 |
| fitted | naive | 8 cm | 0.732 | 0.815 | 0.881 | +1.84 / 2.34 / 9.84 | 1.71 / 5.72 | 233, +7.98 / 8.67 | 0.183 |
| fitted | direction | 8 cm | 0.737 | 0.913 | 0.791 | −0.24 / 0.86 / 3.05 | 0.32 / 2.10 | 233, +0.84 / 2.56 | 0.083 |

- Samples not at a crossing: 10,005 (6 cm) to 23,795 (15 cm) per row; the tip-set band holds 1.7–1.9 % of them.
- The direction term roughly halves the width error and its per-stroke p95. It raises precision by 0.04 (default)
  and 0.10–0.11 (fitted) and lowers recall by 0.04–0.11. The naive planner's extra width covers glyph area the median
  path does not reach, so IoU changes by −0.009 (default) to +0.008 (fitted).
- Missed glyph ink, default brush with the direction term (`makemeahanzi`, `lxgw_wenkai`): 11.4 % and 11.2 % of the
  glyph at 7 cm. Of the missed pixels, 60 % and 67 % lie within 8 mm of a median end point. At 15 cm the shares are
  9.7 % and 10.1 %, with 26 % and 36 % of the missed pixels within 8 mm of a median end.
- Per source, default brush, 7 cm, direction (naive): IoU `lxgw_wenkai` 0.872 (0.873), `makemeahanzi` 0.866
  (0.874), `ma_shan_zheng` 0.859 (0.868), `noto_serif_sc` 0.820 (0.826), `zhi_mang_xing` 0.788 (0.805). Width error
  mean abs: 0.38 (0.77), 0.39 (0.60), 0.61 (1.13), 0.38 (0.57), 0.92 (1.40) mm.

#### ISSUE-009: headings through the tip-set direction

`report_planning.py arc`: an arc of radius 30 mm and constant width 6 mm, drawn clockwise in the view over 330°.
Its heading passes the tip-set direction mid-way. Default brush, ink of `PlanInkReplay`, widths across the heading
after the first 15 mm of travel (`runs/phase4_planning/arc_issue009_head.json`):

| Heading − tip set | −112.5° | −67.5° | −37.5° | −22.5° | −7.5° | +7.5° | +37.5° | +67.5° | +112.5° |
|---|---|---|---|---|---|---|---|---|---|
| naive: width (mm), depth (mm) | 6.30, 6.00 | 8.20, 6.00 | 9.24, 6.00 | 7.45, 6.00 | 9.15, 6.00 | 9.53, 6.00 | 9.31, 6.00 | 8.75, 6.00 | 7.16, 6.00 |
| direction: width (mm), depth (mm) | 6.01, 5.61 | 5.88, 4.31 | 5.80, 3.82 | 5.84, 5.08 | 6.02, 4.22 | 5.89, 3.75 | 5.98, 3.84 | 6.01, 4.14 | 5.83, 5.18 |

- Mean absolute width error over the arc: naive 1.93 mm, direction 0.20 mm; within ±30° of the tip set: 2.88 and
  0.19 mm; maximum width 9.70 and 6.40 mm.
- The direction planner raises the depth from 3.8 to 5.1 mm where the simulated bristles swing through the heading
  (−22.5°). The swing is part of the simulation, so the planned depth follows it.
- The swing guard (commit `0f44374`, window 4 or 8 mm around each sample) gave 0.48 and 0.54 mm within ±30°. On the
  glyphs (default, 7 cm) applied to every sample it lowered IoU from 0.842 to 0.828 and 0.810 and the width error
  mean from −0.21 to −0.39 and −0.54 mm. Applied only within ±30° of the tip set, it changed the band's mean error
  from +0.31 to +0.20 mm and its mean absolute error from 1.60 to 1.65 mm.
- On the glyphs, the tip-set band error under ideal tracking (+0.24 to +0.66 mm mean, 1.3–1.7 mm mean abs at
  6–8 cm) is larger than elsewhere and does not respond to the guard. It is not explained by the bristle swing.

#### ISSUE-012: press depth at plunge and rise

Factorial on the arm, `makemeahanzi`, 25 characters, 7 cm, default brush, direction planner
(`runs/phase4_planning/robot/lag_*`):

| Plunge (mm/step) | Rise (mm/step) | Dwell rows | z lead rows | IoU | Recall | Width error mean / mean abs (mm) | Depth error mean / p95 (mm) | Depth error at 1.0–1.5 mm/step: mean / p95 | Steps per character |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0 | 0 | 0.731 | 0.762 | −0.19 / 0.84 | 0.56 / 1.50 | 1.15 / 1.81 | 402 |
| 0.5 | 0.5 | 0 | 1 | 0.716 | 0.751 | −0.26 / 0.91 | 0.29 / 0.82 | 0.63 / 1.65 | 402 |
| 0.5 | 0.5 | 2 | 0 | 0.741 | 0.774 | −0.16 / 0.79 | 0.52 / 1.24 | 0.98 / 1.59 | 414 |
| 0.5 | 0.5 | 2 | 1 | 0.718 | 0.757 | −0.22 / 0.91 | 0.29 / 0.75 | 0.53 / 1.58 | 414 |
| 0.5 | 2 | 0 | 0 | 0.722 | 0.752 | −0.16 / 0.86 | 0.54 / 1.55 | 1.15 / 1.81 | 320 |
| 0.5 | 2 | 0 | 1 | 0.699 | 0.733 | −0.18 / 0.97 | 0.29 / 0.84 | 0.61 / 1.65 | 320 |
| 0.5 | 2 | 2 | 0 | 0.732 | 0.765 | −0.13 / 0.81 | 0.50 / 1.27 | 0.98 / 1.59 | 332 |
| 0.5 | 2 | 2 | 1 | 0.701 | 0.739 | −0.14 / 0.97 | 0.28 / 0.75 | 0.50 / 1.58 | 332 |
| 2 | 0.5 | 0 | 0 | 0.715 | 0.743 | −0.21 / 0.91 | 0.64 / 2.16 | 1.44 / 2.48 | 391 |
| 2 | 0.5 | 0 | 1 | 0.710 | 0.741 | −0.31 / 0.94 | 0.36 / 1.21 | 0.87 / 1.77 | 391 |
| 2 | 0.5 | 2 | 0 | 0.736 | 0.767 | −0.18 / 0.82 | 0.58 / 1.55 | 1.15 / 1.88 | 403 |
| 2 | 0.5 | 2 | 1 | 0.718 | 0.754 | −0.25 / 0.90 | 0.32 / 1.09 | 0.74 / 1.52 | 403 |
| 2 | 2 | 0 | 0 | 0.706 | 0.734 | −0.19 / 0.93 | 0.63 / 2.22 | 1.44 / 2.48 | 309 |
| 2 | 2 | 0 | 1 | 0.693 | 0.723 | −0.23 / 0.99 | 0.35 / 1.23 | 0.86 / 1.77 | 309 |
| 2 | 2 | 2 | 0 | 0.727 | 0.758 | −0.16 / 0.84 | 0.57 / 1.60 | 1.15 / 1.88 | 321 |
| 2 | 2 | 2 | 1 | 0.701 | 0.736 | −0.17 / 0.96 | 0.32 / 1.14 | 0.72 / 1.52 | 321 |

- Depth error against the planned depth rate, first row (rows; mean / p95 mm): < 0.1 mm/step 675; 0.14 / 0.54,
  0.1–0.5 1,711; 0.52 / 1.13, 0.5–1.0 357; 0.82 / 1.43, 1.0–1.5 216; 1.15 / 1.81, 1.5–2.5 152; 1.35 / 2.16. Over
  the 16 cells the press is 0.14–0.33 mm shallower than planned on average.
- A one-row z lead halves the depth error against the planned row (mean 0.28–0.36 mm in every cell) and lowers IoU
  by 0.005–0.031. The arm's xy lags its target, so a z lead puts the planned depth ahead of the tip along the path.
- Without the lead, the dwell (+0.010 to +0.021 IoU), the slow plunge (+0.005 to +0.016) and the slow rise (+0.009)
  add up. The slow rise costs 82 rows per character (25 %). `write_glyphs.py` uses the best cell: plunge and rise
  0.5 mm/step, dwell 2 rows, no lead.

#### Episodes on the arm

`write_glyphs.py`, 25 characters per source and cell, motion as above. Pooled over the four sources
(`makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc`; 100 episodes per row):

| Brush | Planner | Box | IoU | Precision | Recall | Width error mean / mean abs / p95 abs (mm) | Per-stroke abs p50 / p95 (mm) | Tip-set band mean / mean abs (mm) | Lateral offset (mm) | Clipped | Depth error mean / p95 (mm) | Tip error mean / p95 (mm) | Steps per character | Seconds per character |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | naive | 6 cm | 0.747 | 0.901 | 0.812 | +0.41 / 0.98 / 3.69 | 0.49 / 1.76 | +4.97 / 5.37 | 1.02 | 0 | 0.52 / 1.35 | 2.92 / 5.55 | 416 | 1.69 |
| default | direction | 6 cm | 0.736 | 0.942 | 0.770 | −0.13 / 0.77 / 2.80 | 0.37 / 1.15 | +2.54 / 2.96 | 0.94 | 0 | 0.49 / 1.28 | 2.93 / 5.55 | 412 | 1.68 |
| fitted | naive | 6 cm | 0.668 | 0.777 | 0.825 | +1.63 / 2.04 / 8.45 | 1.34 / 4.32 | +9.80 / 10.06 | 1.39 | 0.041 | 0.90 / 2.71 | 2.77 / 5.55 | 468 | 1.97 |
| fitted | direction | 6 cm | 0.666 | 0.885 | 0.727 | −0.03 / 0.91 / 3.26 | 0.40 / 1.46 | +3.18 / 3.71 | 1.02 | 0.017 | 0.82 / 2.40 | 2.83 / 5.55 | 448 | 1.90 |
| default | naive | 15 cm | 0.836 | 0.936 | 0.887 | +0.46 / 1.41 / 4.30 | 0.69 / 2.85 | +5.83 / 6.51 | 0.93 | 0.044 | 0.61 / 1.86 | 3.01 / 5.78 | 644 | 2.93 |
| default | direction | 15 cm | 0.827 | 0.971 | 0.848 | −0.58 / 1.02 / 3.50 | 0.60 / 1.88 | +0.63 / 2.67 | 0.74 | 0.033 | 0.60 / 1.82 | 3.04 / 5.79 | 635 | 2.71 |

IoU per source (direction / naive):

| Source | default 6 cm | fitted 6 cm | default 15 cm |
|---|---|---|---|
| `makemeahanzi` | 0.710 / 0.721 | 0.642 / 0.648 | 0.837 / 0.848 |
| `ma_shan_zheng` | 0.747 / 0.762 | 0.665 / 0.672 | 0.811 / 0.822 |
| `lxgw_wenkai` | 0.772 / 0.779 | 0.708 / 0.702 | 0.856 / 0.860 |
| `noto_serif_sc` | 0.717 / 0.727 | 0.647 / 0.648 | 0.804 / 0.813 |
| `zhi_mang_xing` (24 characters) | 0.673 / 0.700 | 0.609 / 0.639 | 0.748 / 0.766 |

- `zhi_mang_xing`: width error mean abs 1.36 / 1.70 mm (default 6 cm, direction / naive), 2.29 / 2.61 mm at 15 cm,
  with 9.3 % / 15.0 % of the samples clipped at 15 cm.
- In every cell: IK non-converged 0, arm contacts 0, joint- and tip-speed violations, elbow and wrist-axis
  entries 0.
- Depth error against the planned depth rate, default brush, direction, 6 cm (rows; mean / p95 mm): < 0.1 mm/step
  4,037; 0.21 / 0.66, 0.1–0.5 7,116; 0.49 / 1.13, 0.5–1.0 1,218; 0.63 / 1.30, 1.0–1.5 578; 0.91 / 1.81, 1.5–2.5
  481; 1.34 / 2.11. At 15 cm: 0.17 / 0.55, 0.56 / 1.19, 0.71 / 1.56, 1.15 / 2.21, 1.69 / 2.94.
- Ideal tracking against the arm on the same episodes (`replay_overlap` against `glyph_overlap`, mean IoU): default
  6 cm 0.850 → 0.736 (direction) and 0.855 → 0.747 (naive); default 15 cm 0.861 → 0.827 and 0.868 → 0.836; fitted
  6 cm 0.754 → 0.666 and 0.741 → 0.668. The tip error over all rows is 2.8–3.0 mm mean and 5.6–5.8 mm p95; the ink
  run's centre lies 0.74–1.02 mm (default) and 1.02–1.39 mm (fitted) from the planned sample.
- On the arm, the tip-set band error is +2.5 mm (direction) and +5.0 mm (naive) at 6 cm, against +0.66 and +2.86 mm
  under ideal tracking (five sources).
- Throughput with six processes at once: the episode loop runs 290–357 steps/s per process. Seconds per character
  1.7 (default, 6 cm), 1.9–2.0 (fitted, 6 cm) and 2.7–2.9 (15 cm), of which the stroke registration of a font glyph takes 0.32 s (0.001 s for
  `makemeahanzi`), the replay 0.06–0.15 s and the episode write 0.19–0.28 s. Setup (scene, renderers, sources)
  about 1.0 s. GPU memory 432 MiB per process.
- Storage: 42.2–43.0 KB per row including the 1 MB paper mask per episode. 17.3 MB per character at 6 cm
  (408 rows), 26.8 MB at 15 cm (624 rows). The 30 grid files take 15 GB.

#### Fitted footprint parameters

`configs/brush.json` keeps the default parameters. With the fitted parameters every measure above is worse or equal.
- IoU on the arm at 6 cm is 0.666 against 0.736 (direction) and 0.668 against 0.747 (naive); under ideal tracking
  0.742 against 0.837.
- Clipping starts at 6 cm (1.7–4.1 % of the samples on the arm, 2.1–18.3 % under ideal tracking at 6–8 cm). The
  maximum width with the bristles trailing is 5.7 mm at 14 mm depth.
- The depth error rises from 0.49 to 0.82 mm mean (direction), because the same widths need deeper presses.
- The fitted model's residuals against flex_qs remain large (lead RMS 7.6 mm, swept IoU 0.61, `docs/engine_comparison.md`),
  and flex_qs is not converged axially (ISSUE-017).

#### Images

`runs/phase4_planning/images/` (永 你 好 世 界 per source, crops of the paper mask around the em box; glyph pixels
the ink misses are tinted):
- `sim_6cm/<source>.png`, `sim_15cm/<source>.png`: glyph raster, simulated ink (direction, default brush), and the
  `cam_high` and wrist frames of the last row;
- `direction_vs_naive_6cm/`, `direction_vs_naive_15cm/`: glyph, direction, naive;
- `default_vs_fitted_6cm/`: glyph, default brush, fitted brush (direction).

## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`):

```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --limit 3 --run phase1_after --name pen3 \
    --obs-dir runs/phase1_brush/after_obs
.venv/bin/python scripts/check_brush.py pen-regression --before data/generated/ur3/phase1_baseline/pen3.canonical.h5 \
    --after data/generated/ur3/phase1_after/pen3.canonical.h5
MUJOCO_GL=egl .venv/bin/python scripts/check_brush.py all
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --limit 3 --tool brush --run phase1_brush_svg \
    --name brush3 --obs-dir runs/phase1_brush/brush_svg_obs --hold-check --frames alarm_clock
```

The baseline file was written by the same first command, with run `phase1_baseline`, from the commit before the
brush tool. `check_brush.py all` takes about 1 min and holds at most 432 MiB of GPU memory per process.

Brush planning (`CH=永你好世界一二人口山中心水木月天风东书学我爱道德赢`; one invocation per source and cell, six at
once in the measurements):

```bash
.venv/bin/python scripts/write_glyphs.py --chars "$CH" \
    --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc,zhi_mang_xing --sizes 0.06,0.07,0.08,0.15 \
    --planner direction --replay-only --obs-dir runs/phase4_planning/replay/default_dir_w0
MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars "$CH" --fonts lxgw_wenkai --sizes 0.06 \
    --planner direction --run phase4_planning --name grid_default_direction_6_lxgw_wenkai \
    --obs-dir runs/phase4_planning/robot/grid_default_direction_6_lxgw_wenkai
MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars "$CH" --fonts makemeahanzi --sizes 0.07 \
    --planner direction --plunge-step 0.002 --rise-step 0.002 --dwell-steps 0 --depth-lead 1 \
    --run phase4_planning --name lag_p002_r002_d0_l1 --obs-dir runs/phase4_planning/robot/lag_p002_r002_d0_l1
.venv/bin/python scripts/report_planning.py table --by size --ink ink --pool default_direction_6 \
    --dirs runs/phase4_planning/robot/grid_default_direction_6_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}
.venv/bin/python scripts/report_planning.py arc --out runs/phase4_planning/arc_issue009_head.json
.venv/bin/python scripts/report_planning.py images --chars 永你好世界 --out-dir runs/phase4_planning/images/sim_6cm \
    --canonical data/generated/ur3/phase4_planning/grid_default_direction_6_lxgw_wenkai.canonical.h5
```

The fitted brush is `--brush runs/phase4_planning/brush_fitted.json`. The replay grid used the cells naive and
direction for both brushes. The canonical files of the motion factorial (`lag_*`) were removed after measuring; their
measures are in `runs/phase4_planning/robot/lag_*/`.
