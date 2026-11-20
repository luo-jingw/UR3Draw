# UR3 Brush

The brush is the second tool of the UR3 drawing scene, beside the pen (`docs/ur3_generator.md`). Its ink is a
kinematic footprint model driven by the tip position and the press depth. The footprints are stamped into a paper
ink raster, and the raster is shown through a paper texture that `cam_high` and the right wrist camera render. The
arm, IK, rig limits and canvas fit are those of the pen: the brush tip is the same site at the same offset.

Files: `configs/brush.json`, `ur3_draw/config/brush_config.py`, `ur3_draw/brush/` (`footprint_model.py`,
`paper_raster.py`), `ur3_draw/scene/brush_spec.py`, `ur3_draw/scene/sheet_spec.py`, `ur3_draw/scene/scene_factory.py`,
`ur3_draw/runtime/` (`ink_model.py`, `brush_ink.py`, `ink_pool.py`, `camera_renderer.py`, `drawing_env.py`,
`episode_runner.py`, `canonical_output.py`), `scripts/generate_ur3.py` (`--tool`), `scripts/check_brush.py`.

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
