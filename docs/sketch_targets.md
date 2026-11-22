# Sketch Targets

The `sketch_targets` package provides grey-level target images for pencil sketching and their line maps. A target is
a darkness image; the set `still_life_v1` holds 24 seeded still lifes of simple primitives (spheres, boxes,
cylinders, capsules, ellipsoids) rendered in MuJoCo: white forms on a grey table in front of a backdrop, under one
directional light with shadows, so each image has large light and shade masses and readable outer contours. Image
files supplied locally become targets through the same type. The line map is the target's XDoG line mask and its
one-pixel skeleton, from which contour lines are traced.

## Conventions

- Darkness: (H, W) float32 in [0, 1]; 0 is the paper white, 1 black.
- Pixel grid: row 0 at the top, column 0 at the left; image x (columns) to the right, image y (rows) down, the em-box
  convention of `glyph_sources.glyph`. Placed with `GlyphPlacement`, image x maps to painter +y and image y to
  painter +x, so a target appears upright in the top-down view of the paper.
- Stored form: `TargetImage.darkness_uint8()` = round(255 darkness); `TargetImage.checksum()` is the SHA-256 of its
  row-major bytes.

## Package

| File | Content |
|---|---|
| `target_image.py` | `TargetImage` (frozen; `name`, `darkness`, `source`, `subject`; darkness and subject are copied and made read-only), `TargetSource` (protocol: `kind`) |
| `still_life.py` | `StillLifeSettings`, `StillLifeSource` (`seed`, `settings`; kind `still_life`), `StillLifeObject`, `StillLifeScene`, `StillLifeRenderer` |
| `image_file.py` | `ImageFileSource` (`path`, `sha256`, `file_size_px`, `crop_box`, `size_px`; kind `image_file`), `ImageFileTarget` |
| `target_set.py` | `TargetSet`: named sets on disk, with subject masks |
| `subject_review.py` | `MaskProposals`, `SubjectSelection`, `SubjectReview`: proposals, the reviewed choice of the subject, its mask |
| `sam_proposals.py` | `SamProposals`: SAM 2 proposals, point-prompted masks, overlays (the `segment` dependency group; not exported by `__init__.py`) |
| `line_map.py` | `LineMapSettings`, `LineMapResult` (`mask`, `skeleton`, (H, W) bool), `LineMap` |

```python
class StillLifeRenderer:
    def __init__(self, settings: StillLifeSettings) -> None: ...
    def compose(self, seed: int) -> StillLifeScene: ...          # objects, backdrop grey, light direction
    def render(self, seed: int) -> TargetImage: ...              # name still_life_<seed:03d>
    def luminance(self, scene: StillLifeScene) -> np.ndarray: ... # (H, W) float64 in [0, 1]
    def spec(self, scene: StillLifeScene) -> mujoco.MjSpec: ...

class ImageFileTarget:
    @staticmethod
    def load(path: Path, size_px: int) -> TargetImage: ...

class TargetSet:
    def __init__(self, root: Path) -> None: ...                  # sets in <root>/<name>/
    def save(self, name: str, targets: list[TargetImage]) -> Path: ...
    def set_subjects(self, name: str, subjects: dict[str, np.ndarray]) -> None: ...
    def load(self, name: str) -> list[TargetImage]: ...

class LineMap:
    def __init__(self, settings: LineMapSettings) -> None: ...
    def response(self, target: TargetImage) -> np.ndarray: ...   # D, (H, W) float64
    def compute(self, target: TargetImage) -> LineMapResult: ...
```

## Still lifes

`StillLifeRenderer.compose(seed)` draws every random quantity from `numpy.random.default_rng(seed)`; `render(seed)`
builds the scene as an `MjSpec`, compiles it, renders the camera `view` with `mujoco.Renderer` (`MUJOCO_GL=egl`
headless) and maps luminance to darkness. The same seed and settings give the same scene; the rendered image is the
same up to rare differences of a few pixels (Measurements → Render time and determinism).

Scene (metres, z up):

- Table: a plane at z = 0, grey `table_grey`. Backdrop: a vertical plane at y = `backdrop_y_m` facing -y, grey
  drawn from `backdrop_grey`. Both are matte (material specular 0).
- Objects: their number is drawn from `object_count`, each primitive uniformly from `primitives`, each dimension from
  `DIMENSIONS_M` (sphere radius 45–85 mm; box half extents 35–75, 35–75, 30–90 mm; cylinder radius 30–60 mm and half
  length 40–110 mm; capsule radius 25–45 mm and half length 30–80 mm; ellipsoid semi-axes 40–85, 35–70, 30–75 mm),
  yaw uniformly in [0, π), grey from `object_grey`; material specular `material_specular`, shininess
  `material_shininess`. Every object rests on the table: boxes and ellipsoids turn about z; cylinders and capsules
  stand upright with probability `upright_probability`, otherwise they lie on the table with their axis horizontal.
- Placement: each object's footprint circle (around its vertical projection) lies inside `region_x_m` x
  `region_y_m`, and footprint circles keep `min_gap_m` apart. A centre is drawn up to 200 times
  (`PLACEMENT_ATTEMPTS`); when an object finds no place, the whole object list is drawn again from the same
  generator, up to 100 times (`SCENE_ATTEMPTS`, then `RuntimeError`).
- Light: one directional light with shadows (`castshadow`), diffuse `light_diffuse`, specular `light_specular`, no
  ambient term. The horizontal direction towards the light makes an azimuth drawn from `light_azimuth_deg` with -y
  (the direction from the scene towards the camera), on the +x or -x side with equal probability, at an elevation
  drawn from `light_elevation_deg`. MuJoCo removes a shadow-casting light's ambient term inside its shadows (cast
  shadows rendered at luminance 0 with the ambient on the light); the fill is therefore the headlight's ambient term
  `ambient`, with headlight diffuse and specular 0, which also reaches the shadows.
- Camera: looks along +y at `camera_target_m` from `camera_distance_m`, `camera_elevation_deg` above the table, field
  of view `camera_fovy_deg` (square image, so equal horizontally); image right is world +x. The table–backdrop
  junction is at image row 116–117 of 512.
- Rendering: offscreen buffer `size_px` square, shadow map `shadow_size`, sphere and cylinder tessellation
  `mesh_slices` x `mesh_stacks`.

Tone: luminance L = (0.299 R + 0.587 G + 0.114 B) / 255 (the ITU-R 601 weights of Pillow's "L" mode), darkness =
clip((`tone_white` - L) / (`tone_white` - `tone_black`), 0, 1) ^ `tone_gamma`, the same curve for every seed.

| Setting | Value | Setting | Value |
|---|---|---|---|
| `size_px` | 512 | `camera_target_m` | (0, 0.02, 0.07) |
| `object_count` | 2–4 | `camera_distance_m` | 1.25 |
| `object_grey` | 0.92–1.00 | `camera_elevation_deg` | 35 |
| `upright_probability` | 0.6 | `camera_fovy_deg` | 24 |
| `region_x_m` | −0.22–0.22 | `light_azimuth_deg` | 35–70 |
| `region_y_m` | −0.14–0.20 | `light_elevation_deg` | 40–60 |
| `min_gap_m` | 0.01 | `light_diffuse` | 0.9 |
| `table_grey` | 0.75 | `light_specular` | 0.15 |
| `backdrop_grey` | 0.55–0.95 | `ambient` | 0.15 |
| `backdrop_y_m` | 0.45 | `material_specular`, `material_shininess` | 0.2, 0.3 |
| `shadow_size` | 4096 | `tone_white`, `tone_black`, `tone_gamma` | 0.85, 0.12, 1.0 |
| `mesh_slices`, `mesh_stacks` | 96, 64 | | |

With these values the lit table has luminance 0.75 (0.9 sin e + 0.15) = 0.55–0.70 for light elevations e of
40–60°, i.e. darkness 0.21–0.42; light-facing object surfaces reach luminance ≥ 0.85 (darkness 0); the top faces of
boxes and cylinders, lit like the table, have 1.23–1.33 times its luminance; surfaces lit only by the ambient term
(cast shadows, object shade sides) have luminance 0.08–0.15, darkness 0.96–1.

## Image files

`ImageFileTarget.load(path, size_px, crop)` reads the file with Pillow, composites an alpha channel (modes RGBA, LA,
PA) over white, converts to "L" luminance and takes either the centred square of side min(W, H) (`crop` "square",
offsets floor((W − side) / 2), floor((H − side) / 2)), resized to `size_px` × `size_px`, or the whole image (`crop`
"full"), resized so that its longer side is `size_px` and the shorter round(`size_px` × shorter / longer), with
Lanczos filtering (no resize when the size already matches), and returns darkness = 1 − L / 255. The EXIF
orientation tag is not applied. The name is the file name without its suffix; the source records the absolute path,
the file's SHA-256, its size, the part of the file used (crop box) and the target's longer side.

Targets of any aspect ratio are drawn with their longer side spanning the drawing box and their rectangle centred on
the canvas centre (`SketchEpisodeFactory.placement(size, shape)`); the drawing-box window, the scores and the videos
cover that rectangle (`SketchBox(cell, pencil, placement, shape)`, `docs/sketch_planning.md` → Episodes).

## Target sets on disk

`TargetSet(root)` keeps a set in `<root>/<name>/`; the repository's sets are under `data/sketch_targets/`
(gitignored):

- `<target name>.png`: 8-bit greyscale PNG of the stored darkness (0 paper white, 255 black, so the PNG shows the
  target inverted);
- `targets.json`: `name` and `targets`, per target in order `name`, `file`, `height`, `width`, `sha256`
  (`TargetImage.checksum()`) and `source` (`kind` plus the source's fields; a still-life source holds its seed and
  every `StillLifeSettings` field).

Subject masks (→ Subjects) add `<target name>.subject.png` (8-bit, 255 inside the subject) and, in the target's
record, `subject` (`file`, `sha256` of the PNG's bytes); `subject_review.json` and `proposals/` sit beside them.

`save` refuses an existing directory (`FileExistsError`) and names outside `[A-Za-z0-9_.-]+` or duplicated
(`ValueError`). `load` returns the targets in saved order with darkness = stored uint8 / 255 and raises `ValueError`
when a PNG's checksum differs from `targets.json`. Loaded darkness differs from the rendered float32 darkness by the
quantisation, at most 0.5 / 255 (measured 0.00193).

## Set `launch_v1`

NASA's photograph of the Apollo 11 launch (GPN-2000-000628, 1969-07-16: the Saturn V climbing through a blue sky
with its exhaust plume), 1280 × 1600 px from Wikimedia Commons, public domain, in `data/sketch_sources/apollo_11_launch/`
with `SOURCE.json`; loaded whole with `ImageFileTarget.load(path, 512, "full")` and saved by
`runs/sketch/image_copy/make_targets_launch.py`; the stored checksum equals the loaded one.

| Target | Shape (H × W px) | Mean darkness | Bands |
|---|---|---|---|
| `apollo_11_launch` | 512 × 410 | 0.731 | 0.015, 0.028, 0.089, 0.630, 0.239 |

## Set `museum_v1`

Two photographs of museum exhibits supplied by the project owner (no public licence; kept in
`data/sketch_sources/museum/` with `SOURCE.json`), loaded whole with `ImageFileTarget.load(path, 512, "full")` and
saved by `runs/sketch/image_copy/make_targets_museum.py`; the stored checksums equal the loaded ones.

| Target | Shape (H × W px) | Mean darkness | Bands |
|---|---|---|---|
| `babirusa_skull` | 384 × 512 | 0.501 | 0.121, 0.271, 0.270, 0.165, 0.173 |
| `apollo_capsule` | 384 × 512 | 0.721 | 0.036, 0.139, 0.163, 0.156, 0.506 |

## Subjects

`TargetImage.subject` ((H, W) bool or None) is the part of a target the loop planner draws. It is chosen once per
target and stored with the set, so a plan depends on the stored mask, not on a model run:

1. `scripts/segment_subjects.py propose --target-set S [--targets a,b]`: SAM 2.1 hiera-large automatic masks
   (`SamProposals.propose`, default generator settings) of the image the model sees (an `image_file` target: its
   source file in colour, crop box resized to the target's shape; a still life: the grey target), largest first →
   `S/proposals/<target>.npz` and an overlay, the image beside the proposals painted and numbered by id.
2. Review: an agent session reads the overlays and writes `S/subject_review.json` (`SubjectReview`): per target the
   proposal ids that make up the subject, point prompts (x, y image px; label 1 adds, 0 removes the region SAM 2
   segments from the point, best of its three masks) for parts the proposals miss or add, and a note.
3. `segment_subjects.py apply --target-set S`: the union of the selected proposals and the added regions, holes
   filled, minus the removed ones (so a removal prompt also clears background the subject encloses, such as the wall
   between two tusks) (`SubjectReview.compose`) → `TargetSet.set_subjects`; `S/proposals/subjects.png` shows every
   subject. The reviews of `still_life_v1`, `image_copy_v2` and `launch_v1` have no removal prompts, so their
   subjects do not depend on the order.

SAM 2 needs `uv sync --extra segment`; it runs on the GPU or, with `--device cpu` and `CUDA_VISIBLE_DEVICES=` (SAM 2
builds its position encoding on a visible GPU), on the CPU: 6 s for one point prompt. The drawing code imports
neither torch nor sam2.

Subjects recorded (2026-11-22; review by an agent session, `subject_review.json` of each set; sheets in
`runs/sketch/consolidate/p2/`):

| Set, target | Proposals | Selected | Point prompts | Subject share |
|---|---|---|---|---|
| `still_life_v1`, still_life_002 | 6 | 4 (objects, cast shadows) | 0 | 0.143 |
| `still_life_v1`, still_life_012 | 9 | 6 (objects, cast shadows) | 0 | 0.134 |
| `image_copy_v2`, girl_with_a_pearl_earring | 7 | 6 | 2 (neck shadow, back) | 0.441 |
| `image_copy_v2`, chelsea | 11 | 6 | 0 | 0.777 |
| `image_copy_v2`, coffee | 10 | 6 | 2 (cup wall, rim) | 0.471 |
| `image_copy_v2`, camera | 22 | 7 | 8 (tripod head, column, legs, plate, strap) | 0.361 |
| `image_copy_v2`, astronaut | 39 | 16 | 8 (suit, collar, gloves, helmet kept) | 0.529 |
| `image_copy_v2`, rocket | 8 | 1 (pad) | 2 (body, fairing) | 0.030 |
| `launch_v1`, apollo_11_launch | 2 | 1 (exhaust plume) | 1 (rocket body) | 0.199 |
| `museum_v1`, babirusa_skull | 31 | 4 (skull, three tusks) | 3 removal (the wall the upper tusks enclose) | 0.134 |
| `museum_v1`, apollo_capsule | 13 | 7 (hatch, windows, fittings) | 4 (body, top, cradle, leg foot); 2 removal (the capsule behind) | 0.233 |

A prompt's best mask can reach beyond the part: the command module's body prompts also covered the Gemini capsule
behind it (removed with two prompts on that capsule), and a prompt in a 6 px gap between the babirusa's tusks
returned the whole skull (so the removal prompts sit on the open wall, where the best mask is the wall). The
automatic proposals miss parts that differ little from their surroundings (the camera's tripod merged into the
grass, the astronaut's orange suit, the coffee cup's wall); the point prompts recover them. Thin parts (tripod cross
braces of 2–5 px, the launch tower's lattice, whiskers) stay outside the subjects.

## Line map

`LineMap(settings).compute(target)` on the lightness I = 1 − darkness:

    D = G(sigma_px) * I − tau G(k sigma_px) * I        (scipy.ndimage.gaussian_filter, mode "nearest")
    mask = D < epsilon                                 (XDoG threshold 1 + tanh(phi (D − epsilon)) as phi → ∞)

then 8-connected mask components of fewer than `min_component_px` pixels are removed and the rest is thinned with
`skimage.morphology.skeletonize`. Measured on a unit step of darkness (k = 1.6, tau = 1): the negative band of D lies
on the dark side, its minimum is −0.110 to −0.113 for sigma 1–3 px and lies 1.5 px (sigma 1 and 1.5), 2.5 px
(sigma 2) and 3.5 px (sigma 3) from the edge; D < −0.01 is 4 px wide at sigma 1 and 7 px at sigma 2. An edge of
darkness contrast c therefore becomes a line where about 0.11 c > |epsilon|.

With tau < 1 flat regions get D = (1 − tau) I > 0, which raises the contrast a line needs in light regions. On the
loaded `still_life_v1`, the fine setting with tau = 0.98 instead of 1 gives 1,458 skeleton px per target on average
(min 577) instead of 1,874 (min 1,256). The 9,474 line pixels it loses (farther than 3 px from its skeleton) are
edges between light and mid tones: median darkness 0.22 on their light side and 0.44 on their dark side (7 x 7
minimum and maximum), against 0.32 and 0.96 for the kept pixels, which are mostly shadow outlines. Both settings
below use tau = 1 (flat regions give D = 0).

| Setting | sigma_px | k | tau | epsilon | min_component_px | weakest line contrast |
|---|---|---|---|---|---|---|
| fine (`LineMapSettings()` default) | 1.0 | 1.6 | 1.0 | −0.01 | 20 | about 0.09 |
| coarse | 2.0 | 1.6 | 1.0 | −0.02 | 60 | about 0.18 |

## Script

```
MUJOCO_GL=egl PYTHONPATH=<repository> .venv/bin/python scripts/render_targets.py [--name still_life_v1]
    [--count 24] [--first-seed 0] [--root data/sketch_targets] [--out runs/sketch/phase2]
```

renders the seeds twice in one process, writes the set when it does not exist (otherwise compares the stored
checksums), loads it back, measures tone bands and both line maps, and writes `summary.json`, `tables.txt`,
`contact_sheet.png`, `tone_bands.png`, `line_maps_fine.png`, `line_maps_coarse.png` and `line_maps/<name>.png`
(target | fine overlay | coarse overlay at full resolution; mask light red, skeleton blue) into `--out`. A run of
24 targets takes 3.8 s wall time.

## Measurements: `still_life_v1`

Set: seeds 0–23 with the default settings, `data/sketch_targets/still_life_v1/` (24 PNGs and `targets.json`,
392 KB). Report: `runs/sketch/phase2/`.

### Content

- 72 objects: 14 spheres, 11 boxes, 15 cylinders, 17 capsules, 15 ellipsoids; 2 objects in 9 scenes, 3 in 6, 4 in 9.
- Every object's lowest point lies at z = 0 within 1e-9 m.
- The object list was drawn once for 17 seeds, twice for 3 (seeds 2, 4, 7) and three times for 4 (seeds 0, 18, 19,
  22).

### Tone

Share of pixels per darkness band, mean darkness, render time of the first pass, skeleton length (skeleton pixels)
of both line maps:

| Target | Primitives | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 | Mean | Render s | Skeleton px fine | Skeleton px coarse |
|---|---|---|---|---|---|---|---|---|---|---|
| `still_life_000` | ellipsoid, cylinder | 3.5 % | 2.1 % | 87.6 % | 0.9 % | 5.9 % | 0.455 | 0.126 | 1,256 | 1,067 |
| `still_life_001` | cylinder, capsule, cylinder | 5.0 % | 63.5 % | 24.2 % | 1.0 % | 6.4 % | 0.444 | 0.049 | 2,119 | 1,475 |
| `still_life_002` | cylinder, capsule | 2.7 % | 66.4 % | 25.2 % | 1.4 % | 4.3 % | 0.333 | 0.047 | 1,615 | 1,020 |
| `still_life_003` | sphere, box, sphere, ellipsoid | 6.5 % | 63.1 % | 24.5 % | 1.1 % | 4.8 % | 0.416 | 0.049 | 1,947 | 1,286 |
| `still_life_004` | box, capsule | 5.7 % | 57.4 % | 1.0 % | 29.6 % | 6.3 % | 0.495 | 0.047 | 2,154 | 2,020 |
| `still_life_005` | ellipsoid, sphere, ellipsoid, box | 8.8 % | 51.1 % | 1.9 % | 1.4 % | 36.8 % | 0.507 | 0.046 | 2,509 | 2,269 |
| `still_life_006` | cylinder, capsule, capsule | 3.7 % | 66.5 % | 1.1 % | 23.5 % | 5.2 % | 0.477 | 0.047 | 1,961 | 1,895 |
| `still_life_007` | cylinder, sphere | 4.2 % | 67.5 % | 1.2 % | 23.7 % | 3.4 % | 0.384 | 0.048 | 1,297 | 1,260 |
| `still_life_008` | box, cylinder, cylinder, sphere | 8.9 % | 52.1 % | 1.3 % | 30.4 % | 7.2 % | 0.509 | 0.047 | 2,486 | 2,327 |
| `still_life_009` | ellipsoid, capsule, cylinder | 6.3 % | 57.3 % | 1.3 % | 1.0 % | 34.1 % | 0.521 | 0.047 | 2,078 | 1,928 |
| `still_life_010` | ellipsoid, cylinder, ellipsoid, box | 5.6 % | 4.0 % | 58.6 % | 24.0 % | 7.8 % | 0.484 | 0.047 | 2,129 | 1,447 |
| `still_life_011` | sphere, cylinder | 4.9 % | 61.6 % | 2.2 % | 24.5 % | 6.8 % | 0.394 | 0.047 | 1,555 | 1,482 |
| `still_life_012` | box, box, ellipsoid | 5.0 % | 66.4 % | 0.6 % | 0.4 % | 27.6 % | 0.398 | 0.047 | 1,900 | 1,619 |
| `still_life_013` | ellipsoid, sphere, ellipsoid, capsule | 6.1 % | 2.2 % | 82.3 % | 1.4 % | 7.9 % | 0.471 | 0.047 | 2,040 | 1,678 |
| `still_life_014` | ellipsoid, capsule | 4.2 % | 68.6 % | 24.0 % | 0.7 % | 2.4 % | 0.311 | 0.047 | 1,389 | 1,227 |
| `still_life_015` | capsule, capsule, cylinder, capsule | 6.2 % | 2.7 % | 59.9 % | 23.1 % | 8.1 % | 0.509 | 0.047 | 2,267 | 2,141 |
| `still_life_016` | cylinder, ellipsoid, sphere | 4.4 % | 63.7 % | 24.5 % | 1.2 % | 6.2 % | 0.455 | 0.046 | 1,718 | 1,610 |
| `still_life_017` | ellipsoid, sphere, sphere, cylinder | 6.6 % | 62.0 % | 23.4 % | 1.7 % | 6.2 % | 0.377 | 0.047 | 1,995 | 1,785 |
| `still_life_018` | sphere, capsule | 3.9 % | 68.3 % | 1.1 % | 23.5 % | 3.2 % | 0.434 | 0.048 | 1,363 | 1,311 |
| `still_life_019` | sphere, box, box | 7.1 % | 58.4 % | 4.1 % | 26.6 % | 3.8 % | 0.355 | 0.048 | 2,264 | 1,899 |
| `still_life_020` | box, ellipsoid, cylinder, sphere | 6.9 % | 60.8 % | 24.3 % | 0.9 % | 7.1 % | 0.420 | 0.047 | 2,200 | 2,086 |
| `still_life_021` | capsule, capsule | 3.0 % | 1.0 % | 67.4 % | 23.5 % | 5.1 % | 0.495 | 0.047 | 1,328 | 1,290 |
| `still_life_022` | capsule, capsule, box, ellipsoid | 4.7 % | 62.1 % | 24.1 % | 3.6 % | 5.5 % | 0.406 | 0.048 | 2,149 | 1,970 |
| `still_life_023` | capsule, sphere | 3.9 % | 69.4 % | 23.9 % | 0.6 % | 2.2 % | 0.340 | 0.046 | 1,297 | 712 |
| all (mean) | | 5.3 % | 49.9 % | 24.6 % | 11.2 % | 8.9 % | 0.433 | | 1,876 | 1,617 |

Each image consists of flat masses and the objects. Measured per target (median of the top and bottom 20 rows,
share of pixels within ±0.01 of it): the table has darkness 0.22–0.41 and covers 49–68 % of the image (band 0.2–0.4
in 19 targets, 0.4–0.6 in 5); the backdrop band has darkness 0.42–0.86 and covers 21–23 %. Cast shadows and object
shade sides (darkness ≥ 0.95) cover 1.9–7.8 %, light-facing object surfaces (darkness ≤ 0.05) 0.3–6.3 %. The band
0.8–1 reaches 27.6–36.8 % in 005, 009 and 012, where the backdrop is also that dark. Mean darkness per target
0.311–0.521.

### Render time and determinism

- Render time per image (`StillLifeRenderer.render`: scene draw, spec compile, GL context, render, read-back, tone):
  first image of a process 0.126 s, the others 0.046–0.049 s (median 0.047 s); second pass median 0.047 s. One
  `mujoco.Renderer` context at 512 x 512 holds 182 MiB of GPU memory (`nvidia-smi` type "G"); the process peaks at
  211 MB RSS.
- Re-rendering a seed reproduces the stored checksum in most renders, not in all:
  - four runs of the script with these settings (four processes, two passes each): every first pass gave the 24
    checksums of `targets.json`; the second pass matched 24 of 24 in three runs and 23 of 24 in one
    (`still_life_023`);
  - 20 passes over the 24 seeds in one process: 2 of 480 renders differed from the stored image (`still_life_023`
    both times), in at most 10 pixels by at most 2 / 255; another such process gave variants of `still_life_005`
    (2 and 5 pixels, at most 2 / 255) and `still_life_023` (2 pixels, 1 / 255);
  - `still_life_023` rendered 60 times: 4 distinct images (53, 4, 2 and 1 renders); with the light's `castshadow`
    off, 60 identical images; `still_life_005`: 60 identical images either way;
  - the differing pixels lie in smooth shading on curved object surfaces, not on outlines: the 13 distinct pixels of
    80 further renders of 023 have stored darkness 0.03–0.11 and 0.63–0.69 and a 3 x 3 darkness range of at most
    0.08; those of 005 lie in a gradient of darkness 0.52–0.77.

  `TargetSet` fixes a set's content: `load` returns the stored images and checks them against `targets.json`.
- Loading the set back matches every checksum; the largest |loaded − rendered| darkness is 0.00193 (< 0.5 / 255).

SHA-256 of the stored darkness (`targets.json`):

| Target | SHA-256 |
|---|---|
| `still_life_000` | `f601906ec688427e6419263a60c2ab3190f4352a68f446ef72c874d1957c2c4d` |
| `still_life_001` | `11f5de0ec396cb80e2a18e226eaf849383d4249a2485144f885162cce803817b` |
| `still_life_002` | `c3c18419ec5e27c817dee99ac596f8f8f6bb5a3045c38ba93f2676a928bce8f6` |
| `still_life_003` | `14c3e68bf01d250948dc4f61878ea3e5d3a0496bc92b84872eae431b38bb8a59` |
| `still_life_004` | `fa61f0c45c9846f79264b61e48b7b05ea93b5ad913711ed96acf640a12ba8503` |
| `still_life_005` | `9ea929e46efdcd98881fa8fd4a1c9abcdeeba762fe04c657d3fe4063ce87539c` |
| `still_life_006` | `eabfff417f021f782470e4d492bdb61a583286ef4f6c1374a9a3bbee45d80deb` |
| `still_life_007` | `49c1ee8168689c3e0d2cfaded144eeb4474b440e28c2b43c2d25ee2fb8ef0c71` |
| `still_life_008` | `d1b14262db4cb715b8940519fee1b6bef450f5b4bdc292a48f085222ba9a65a9` |
| `still_life_009` | `34c650fa4625cc3db2ee4413264e4ff733ec256265711c6e6dcbb2d7ae763aa9` |
| `still_life_010` | `d3f8912d80053fba16ecbc1ea14ac4eb81d1c1756933c579ba083fbfb16f0d3e` |
| `still_life_011` | `e85f0b4f82ebc71fa81d967906f2e5449bfa4ac6ec4cc568c4c360ace820290f` |
| `still_life_012` | `4c11905f5c0862ea4f9dc0acbeb5d52065d64383edc7995c6bb100cddb54c726` |
| `still_life_013` | `d3242a4ecc45b5715173e68d5c0a5e8395ebbcb14724ebb501e3e61bfed5cec2` |
| `still_life_014` | `31e38b4cbfc7f4286415924a196bbb4884bec795497e4a1d2b261bffaa90c0cc` |
| `still_life_015` | `044d3a444d06faf02ae03a779a849e72dbb795fc6f8751f01b778c14fd685b1c` |
| `still_life_016` | `af883a0e97e61b046caa22b0e91523c581bc1d3433b63234dc93f8e899220e97` |
| `still_life_017` | `0b77527041d4d4c2e2ca25f2ca3cc025f7537d4c35403c3df4c3e669474300d4` |
| `still_life_018` | `32cf32bda2e5da8ffd2f168b79669546c9327cb1b500c3254cc8a90cfece2681` |
| `still_life_019` | `940d07f36901cff8177b771a3911bf780952dc73093703e22e23c80cf4cfdd90` |
| `still_life_020` | `a728718cfb5fbf2192a720b33441fb4fbebe925e3d969f9a4ac10f9b4dd4741f` |
| `still_life_021` | `bef7b4c2ae8b6bec85a3913b76a5a51fa06edfd78d11143acfa325e201c7beca` |
| `still_life_022` | `00f14055bdcbf440254e05c454c52a2e6dffab73103dc0e6da64a1f72500c670` |
| `still_life_023` | `7bb7648117ec10396e0a04c1931b70884b80ddd416294ac52cd2f79552b708b3` |

### Line maps

| | fine | coarse |
|---|---|---|
| skeleton px per target, mean (min–max) | 1,876 (1,256–2,509) | 1,617 (712–2,327) |
| mask px per target, mean (min–max) | 5,789 (3,530–8,228) | 8,013 (3,708–12,510) |
| skeleton components per target | 2–10 (mean 5.4) | 3–11 (mean 6.4) |
| components of fewer than 30 px, all targets | 11 | 5 |
| end points per target | 2–23 (mean 12.4) | 6–26 (mean 15.5) |
| junction pixels (≥ 3 neighbours) per target | 3–34 | 1–39 |
| targets whose skeleton covers ≥ 90 % of the columns at the table–backdrop junction (rows 110–123, loaded set) | 20 | 14 |
| targets with < 50 % coverage there | 1 (000) | 7 |
| time per target | 6.8 ms | 8.3 ms |

Observations from the overlays (`runs/sketch/phase2/line_maps/`):

- Fine: the outlines of the objects against the table and backdrop, the box face edges, the cylinder cap ellipses,
  the cast-shadow outlines and the table–backdrop junction are lines; smooth shading inside spheres, ellipsoids and
  cylinder bodies gives no line. Every line lies on the dark side of its edge (inside the shadow along a shadow
  outline, on the backdrop side of a lit object's outline against a darker backdrop).
- The shade side of an object and its cast shadow have nearly the same darkness (0.96–1, both lit by the ambient
  term only), so the object's outline between them is absent in both maps: the shade-side contours of the spheres in
  003 and the inner contours of the shadow cluster in 013 are examples. The end cap of the lying cylinder in 009
  (darkness 0.89) against its cast shadow (1.0) is partly a line in the fine map and absent in the coarse map.
- No edge gives two parallel lines in the fine map. Close parallel lines occur where two real edges are close: a
  cylinder's cap rim and its body silhouette (010), both sides of a thin cast-shadow sliver (003).
- The coarse map has wider masks (mask pixels +38 % on average), lines about 2.5 px from the edge, and misses edges
  of contrast below about 0.18: the table–backdrop junction in 000, 001, 002, 003 and 023 (coverage 0–8 %; wall–table
  step 0.09–0.17) and partly in 010 and 013, and the lit-face edges of the right-hand boxes in 012 and 019. Where two
  edges are closer than its mask width, the masks merge and the skeleton forms small loops and short side branches
  (junction pixels up to 39).
- The fine map's short components (11) are pieces of edges whose contrast is near the threshold. In 000 the
  wall–table step is 0.09, at the fine threshold: the junction line breaks into pieces, those under 20 px are
  removed, and 35 % of the width remains (columns 0–134 and pieces between 327 and 397). In the render the junction
  row (row 117) is darker than both planes (0.56, wall 0.50, table 0.41) at most columns and table-coloured (0.43)
  at others; where it changes, the 1-px skeleton steps between rows 116 and 118.
- At the junction the three fine-map targets with 83–84 % coverage (005, 015, 017) have objects in front of it.
- The renders have no texture noise; the fine map's line pixels are all contours, shadow outlines or face edges.
- The script computes the line maps on the rendered float32 targets. On the loaded set (darkness quantised to 1/255)
  the fine skeletons total 1,874 px per target on average (max 2,499) instead of 1,876 (max 2,509).

### Image-file loader and set round trip

Measured with still life 005 (scratch files, Pillow):

- a 640 x 512 RGB PNG of its lightness with 64 px white margins left and right: `load(path, 512)` crops (64, 0, 576,
  512), and the stored darkness equals the original exactly (largest uint8 difference 0);
- the same image enlarged 2x (nearest) inside a 1024 x 1280 portrait canvas: crop (0, 128, 1024, 1152), Lanczos
  down to 512; |darkness − original| mean 0.0015, 99th percentile 0.019, maximum 0.110 (at edges);
- an RGBA PNG with a transparent border and an opaque black square: darkness 0 in the border, 1 in the square;
- `TargetSet` save and load of these three image-file targets and of a still-life target: every source record and
  checksum is equal after loading; a second `save` to the same name raises `FileExistsError`.

## Set `image_copy_v1`

Six image files loaded with `ImageFileTarget.load(path, 512, "square")` and saved with `TargetSet` by
`runs/sketch/image_copy/make_targets.py`; every stored checksum equals the loaded one. Files and licences are in
`PROJECT.md` → Licences. Darkness bands are the shares of pixels in [0, 0.2), [0.2, 0.4), …, [0.8, 1].

| Target | File (W × H px) | Crop box | Mean darkness | Bands |
|---|---|---|---|---|
| `girl_with_a_pearl_earring` | Vermeer, Girl with a Pearl Earring (1280 × 1516) | (0, 118, 1280, 1398) | 0.716 | 0.032, 0.107, 0.115, 0.171, 0.575 |
| `chelsea` | scikit-image `chelsea.png` (451 × 300) | (75, 0, 375, 300) | 0.540 | 0.000, 0.096, 0.641, 0.220, 0.043 |
| `coffee` | scikit-image `coffee.png` (600 × 400) | (100, 0, 500, 400) | 0.620 | 0.071, 0.110, 0.240, 0.315, 0.264 |
| `camera` | scikit-image `camera.png` (512 × 512) | (0, 0, 512, 512) | 0.494 | 0.162, 0.324, 0.193, 0.037, 0.284 |
| `astronaut` | scikit-image `astronaut.png` (512 × 512) | (0, 0, 512, 512) | 0.547 | 0.110, 0.266, 0.227, 0.118, 0.279 |
| `rocket` | scikit-image `rocket.jpg` (640 × 427) | (106, 0, 533, 427) | 0.736 | 0.009, 0.018, 0.057, 0.600, 0.316 |

All six are darker on average than `still_life_v1` (0.31–0.52). The Vermeer crop drops 7.8 % of the painting at the
top and at the bottom.

## Set `image_copy_v2`

The files of `image_copy_v1` loaded whole (`ImageFileTarget.load(path, 512, "full")`, aspect ratio kept, longer side
512 px) and saved by `runs/sketch/image_copy/make_targets_v2.py`; every stored checksum equals the loaded one.

| Target | Shape (H × W px) | Mean darkness | Bands |
|---|---|---|---|
| `girl_with_a_pearl_earring` | 512 × 432 | 0.732 | 0.027, 0.094, 0.115, 0.163, 0.602 |
| `chelsea` | 341 × 512 | 0.531 | 0.000, 0.143, 0.587, 0.238, 0.033 |
| `coffee` | 341 × 512 | 0.594 | 0.052, 0.137, 0.312, 0.288, 0.211 |
| `camera` | 512 × 512 | 0.494 | 0.162, 0.324, 0.193, 0.037, 0.284 |
| `astronaut` | 512 × 512 | 0.547 | 0.110, 0.266, 0.227, 0.118, 0.279 |
| `rocket` | 342 × 512 | 0.761 | 0.006, 0.013, 0.047, 0.499, 0.436 |
