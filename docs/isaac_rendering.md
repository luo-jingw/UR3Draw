# Isaac Sim Rendering

Isaac Sim 6.2 renders the camera images of the brush sheet pipeline. MuJoCo keeps the physics, the brush footprint
model, the ink and the force sensor; each image is of a MuJoCo state. `--renderer isaac` picks it in
`scripts/brush_sheet_student.py` and `scripts/brush_camera_calibration.py`; `--renderer mujoco` (the default) keeps
MuJoCo's `CameraRenderer`.

## Structure

Two processes:
- the pipeline (`.venv`, MuJoCo) holds the client (`ur3_draw/isaac_render/isaac_camera_renderer.py`);
- the render server (`ur3_draw/isaac_render/render_server.py`) runs in the Isaac Sim venv
  (`third_party/engines/isaacsim/.venv`, Python 3.12) with the repository root on PYTHONPATH. The client starts it
  (`python -m ur3_draw.isaac_render.render_server --socket PATH --steps N --config configs/isaac_render.json`, its
  output to a log file) and stops it. The server writes its procedural textures to a "textures" folder beside the
  socket.

They talk over a Unix socket (`multiprocessing.connection`, no authentication) in a private temporary directory. Each
message is a JSON header followed by the raw bytes of its arrays (`render_messages.py`, `MessageCodec`); nothing is
pickled. The header and every array are padded to multiples of 16 bytes: USD's `Vt.Vec3fArray.FromNumpy` refuses an
unaligned float32 array ("Unsupported format '=f'"), which a decoded array becomes when the header's length is not a
multiple of 4. Messages:

| Kind | Direction | Content |
|---|---|---|
| `SceneSetup` | client → server, once | the visible geoms (`geom_group` < 3: type, size, rgba, meshes, label), the paper and tuft geoms, the tuft's length and diameter, the paper texture |
| `TexturePatch` | client → server | the rectangle of the paper texture that changed since the last one sent |
| `RenderRequest` | client → server | the simulation time, the geoms' world poses, the tip site pose, the ink's last footprint, the paper top; one camera: name, size, vertical field of view, world pose, with or without depth |
| `RenderReply` | server → client | RGB (H, W, 3) uint8; depth (H, W) float32 m along the optical axis, inf where nothing was hit; the server's time |
| `CLOSE` | client → server | the server stops |

Interfaces (`ur3_draw/runtime/image_renderer.py`):
- `ImageRenderer`: `render(data, camera)`, `upload_texture(texture_id)`, `close()`. Implementations: `CameraRenderer`
  (MuJoCo) and `IsaacCameraRenderer` (`upload_texture` sends the changed rectangle of the paper texture; the server
  mirrors no other texture).
- `DepthSource`: `true_depth(data)`, `far`, `close()`. Implementations: `MujocoDepthSource` and `IsaacDepthSource`
  (`far` = 50 m, the server cameras' far clip; inf becomes `far`). `DepthRenderer(source, sensor, seed)` applies the
  D405 model (`DepthSensorModel`) to either.

`SheetSession(..., renderer, render_log)`: with `ISAAC_RENDERER` it starts one `IsaacRenderServer` (2 steps per image,
`ISAAC_STEPS`) after the scene is built and the sheet is placed; `survey_renderer` (`cam_high` 1080 × 1920, wrist
720 × 1280) and `video_renderer` (both 360 × 640) are `IsaacCameraRenderer`s on it, `depth_source(camera, size)` an
`IsaacDepthSource`; `close()` stops the server. With `MUJOCO_RENDERER`, `video_renderer` is the rig's own renderer;
the sheet run with MuJoCo images is unchanged (`brush_sheet_student.py --char 孩 --calibrate-cameras` with the default
camera offsets: IoU 0.7423, the same camera errors as before).

### Scene mirror

`SceneMirror` (`scene_mirror.py`), built from the `SceneSetup`, stage in metres with z up. Its look comes from
`configs/isaac_render.json` (`RenderConfig`, `render_config.py`); section Look gives the values.
- Each geom a prim: meshes as `UsdGeom.Mesh`; geoms whose material has a texture as meshes with texture coordinates
  (`UvMeshes`, `uv_meshes.py`: boxes, cylinders, the plane a 20 m square); other boxes, cylinders and ellipsoids as
  scaled unit primitives.
- Materials (`MaterialLibrary`, `materials.py`): `UsdPreviewSurface`. Each geom's label (`geom_label`: "<geom>|<body>|
  <material>" names, sent with the `SceneSetup`) picks the first matching rule of the config: colour (or the geom's
  rgba), roughness, metallic, and a procedural texture (`ProceduralTextures`, `procedural_textures.py`: "concrete",
  "laminate", "bamboo", written as PNGs and read as sRGB). Colours are written as the linear values of the sRGB colour.
- Brush handle (the `brush_handle` cylinder): a cylinder mesh with the bamboo texture once around and along it, and a
  brass ferrule ring 9 mm tall and 0.6 mm proud of the handle at its tuft end.
- Paper: a quad 0.05 mm above the paper geom's top face carries a dynamic texture (`omni.ui`) of twice the paper
  texture's resolution per axis (`InkAppearance`, `ink_appearance.py`). Texture row r, column c lies at
  x = −hx + (c + 0.5) 2hx / W, y = hy − (r + 0.5) 2hy / H in the paper geom's frame, as MuJoCo maps `model.tex_data`
  onto the box's top face. Display only; the scored ink is MuJoCo's raster:
  - the paper base: a warm white with a low-frequency mottle, per-pixel grain and fibres (random short polylines,
    half lighter and half darker);
  - ink pixels are the texture's pixels darker than mid-grey. A pixel that turns dark takes, at the next render
    request, a density from the brush's state then: 1 minus a speed fade (from the footprint centre's speed between
    requests, using the request's simulation time) minus a press fade (from the belly radius), the loss spread over
    lanes along the bristle direction (dry-brush streaks);
  - the opacity: the density averaged over nearby ink (σ 1 mm), upsampled and blurred (σ 0.8 display px, 0.1 mm), or
    where larger a halo (the ink blurred by σ 2.5 display px, times 0.18 and a fibre noise); the colour mixes the
    paper base and the ink colour by it.
- Tuft (`TuftShape`, `tuft_shape.py`; `HairTuft`, `brush_hair.py`): the tuft geom hidden. From the ferrule
  (`tuft_length` up the tool axis from the tip site) the tuft hangs straight down the axis when the footprint is NaN,
  and otherwise bends to the footprint's belly centre and lies on the paper to its tip. Along these sections: a core
  tube of 0.78 of the section in the wet hair's colour, and 700 hairs as linear `BasisCurves` (0.12 mm wide,
  per-vertex colour: dry brown over the first 30 % from the ferrule, wet black after), each at a fixed place in the
  section, 0.82–1 of the tuft's length, wandering up to 8 % of the section sideways.
- Lights: a dome light with `photo_studio_01_4k.hdr` (shipped in Isaac Sim's extscache) and three 0.6 × 0.6 m
  rectangular lights 2.6 m above the floor, emitting down.

### Cameras

`RenderViews` (`render_views.py`):
- one USD camera per camera name: a pinhole of the requested vertical field of view, square pixels, focal length
  18 mm, clipping 0.005–50 m;
- one render product (Replicator), made at the first request, with an "rgb" annotator, and a
  "distance_to_image_plane" annotator from the first depth request on. Before each image its camera relationship and
  resolution (`UsdRender.Product`, session layer) are set to the requested camera and size;
- exposure: making the render product gives its first camera Replicator's exposure (the `OmniRtx` camera exposure
  schemas, f-stop 5, ISO 100, exposure time 0.02 s); every other camera gets the same schemas and values before its
  first image. A camera left at USD's defaults (f-stop 1, 1 s) renders almost white (mean 255 against 225). Then its
  `exposure:time` is set from the config (0.02 s for `cam_high` and the wrist camera);
- each image takes `steps` Replicator steps that do not advance the timeline
  (`rep.orchestrator.step(rt_subframes=1, delta_time=0)`);
- sensor noise (`CameraEffects`, `camera_effects.py`) on the server's RGB images per camera name: in linear intensity
  x, Gaussian noise of variance read² + shot · x (`cam_high` read 0.0025, shot 0.0006; wrist read 0.002, shot
  0.0004; other cameras none), drawn from a pool of 2²⁴ standard normals at a random offset per image. On flat grey
  images the result's standard deviation is 4.7 / 3.2 / 2.8 levels at grey 40 / 128 / 230 (`cam_high`) and
  3.8 / 2.6 / 2.3 (wrist); applying it takes 21 ms at 1080 × 1920, 7.6 ms at 720 × 1280 and 1.8 ms at 360 × 640.

Facts measured on test stages while building it:
- after a pose or texture change, the annotator returned the earlier image at the first step and the changed one from
  the second; with `rt_subframes` 2 a texture change showed at the first step, a pose change still did not;
- one render product per camera and size, all but the requested one switched off (`set_updates_enabled`): the renderer
  stopped with `[Fatal] [omni.rtx] Out of resource descriptors!` after 200–300 switches between two 640 × 360
  products, also in the sheet run after 29 video frames and the calibration shots. One product switching its camera
  and resolution ran 400 alternations without it; all products always on took 339 ms per image against 129 ms
  (both with another process on the GPU);
- switching the single product between two cameras and sizes left no difference to an image rendered after 8 steps
  without switching, at 2 steps.

`experiments/engine_compare/isaac_scene_render.py` re-renders a recorded run (`SceneReplayRecorder`) with the same
`SceneMirror` and `RenderViews`: frames 0, 300 and 569 of `runs/brush_pipeline/camera_calibration/calibrated_scene`
differ from the earlier renders by 0.8–1.9 grey levels on average (`runs/isaac_render/rerender_check`).

## Measurements

Run on 2026-12-03, RTX 5090, render mode `RealTimePathTracing` (the Isaac Sim 6.2 default). The renderer's times
depend on what else uses the GPU: with another user's training process on it, the same images took 2.4–3.2 times
longer.

The measurements of this section up to section Current look, and section Pipeline on Isaac images, were made with the
earlier look: every geom in the plain colour of its rgba (roughness 0.6), the plane 0.55 grey, the paper texture as
sent, the tuft a black tube, a dome light (700, no map) and a distant light (1800), no exposure override, no sensor
noise.

`scripts/isaac_render_check.py --out runs/isaac_render/check` (states: the tool vertical 12 cm above the paper's
centre, and the 8 hand-eye shot poses), idle GPU otherwise:

| Image | Isaac, 2 steps (ms) | Isaac, 3 steps (ms) | MuJoCo (ms) |
|---|---|---|---|
| `cam_high` 1080 × 1920 | 53 | 74 | 1.4 |
| `cam_high` 360 × 640 | 36 | 52 | 1.1 |
| wrist 720 × 1280 | 46 | 60 | 1.4 |
| wrist 720 × 1280 with depth | 45 | 63 | 2.4 |
| wrist 360 × 640 | 40 | 54 | 1.2 |
| 600 images cycling through the five | 60 | 75 | |

Medians, client wall time per image including the socket; the server's own time is 0.5–2.5 ms less. The 3-step
column is the same script with `ISAAC_STEPS` = 3 (`runs/isaac_render/check_steps3`).
- Server start to socket: 5.1 s (Kit's extension cache already built). Server GPU memory: 3,604–3,620 MiB.
- The 600 images in a row all completed; per kind the mean grey of the first and the last image differ by at most
  0.7 levels. Isaac's images are brighter than MuJoCo's: mean grey 138 against 63 (`cam_high`), 122 against 61
  (wrist), with the lights above and the materials unchanged.
- Pose change: at each shot pose, three wrist images (720 × 1280) of the same state. Pixels whose largest channel
  difference exceeds 10 levels, of 921,600:

  | Steps | First vs second | Second vs third |
  |---|---|---|
  | 2 | 2,553–9,181 (mean 0.77–1.21 levels) | 775–1,722 (mean 0.53–0.66) |
  | 3 | 1,732–4,207 (mean 0.78–0.92) | 238–909 (mean 0.51–0.57) |

  The second-vs-third difference is the frame-to-frame noise of the renderer; the first image after a pose change
  keeps a residue of the earlier state above that noise, smaller with a third step.
- Ink: 4 mm squares written into the paper texture (77 markers, a 25 mm grid, 20 mm in from the edges) were all
  found in the first Isaac image after `upload_texture`.
- Alignment (the markers' dark centroids at the survey pose; markers hidden behind the arm or gripper by MuJoCo's
  depth left out):

  | Camera | Markers | MuJoCo vs Isaac (px) | MuJoCo vs pinhole (px) | Isaac vs pinhole (px) |
  |---|---|---|---|---|
  | `cam_high` 1080 × 1920 | 77 | 0.34 median, 0.61 p90; 75 within 1 px, largest 5.1 | 0.16, 0.32; all within 0.43 | 0.25, 0.60; 76 within 1 px |
  | wrist 720 × 1280 | 53 | 0.42, 0.69; 52 within 1 px, one at 19.4 | 0.18, 0.36; 51 within 1 px | 0.34, 0.62; 52 within 1 px |

  The outliers are markers next to the arm or the gripper's edge, where the nearest dark component in the window is
  not the marker (`runs/isaac_render/check/markers_wrist.png`). `PaperView.corners` on `cam_high` finds the paper
  corners 0.42, 0.59, 1.35 and 1.06 px apart in the two images.
- Wrist depth at the survey pose, 734,962 pixels between 0.07 and 1 m: Isaac minus MuJoCo median +0.07 mm (5th to
  95th percentile −0.10 to +0.12 mm), median ratio 1.0002.
- The server log reports `DLSS increasing input dimensions: Render resolution of (320, 180) is below minimal input
  resolution of 300` for the 360 × 640 images: the renderer upscales them from a lower internal resolution.

### Current look

Measured on 2026-12-04 with the look of section Scene mirror. The GPU was shared with another process of this
project (a CUDA optimisation, 2.7 GB) throughout.

`scripts/isaac_render_check.py --out runs/isaac_render/realism/check_no_noise`, the cameras' noise set to 0 for this
run (pose-change residue, markers and timing without the noise), against the earlier look (`runs/isaac_render/check`,
idle GPU):

| | Earlier look | Current look |
|---|---|---|
| `cam_high` 1080 × 1920 (ms) | 53 | 54 |
| `cam_high` 360 × 640 (ms) | 36 | 41 |
| wrist 720 × 1280 (ms) | 45 | 44 |
| wrist 720 × 1280 with depth (ms) | 45 | 50 |
| wrist 360 × 640 (ms) | 40 | 45 |
| 600 images cycling through the five (ms) | 60 | 64 |
| Server GPU memory (MiB) | 3,604 | 3,828 |
| Mean grey, `cam_high` / wrist (MuJoCo 63 / 61) | 138 / 122 | 94 / 84 |
| Pose change, pixels over 10 levels: first vs second | 2,553–9,181 | 1,343–6,437 |
| Pose change, pixels over 10 levels: second vs third | 775–1,722 | 419–1,316 |
| Markers, `cam_high`: MuJoCo vs Isaac (px) | 0.34 median, 75 of 77 within 1 px | 0.28 median, 77 of 77 within 1 px |
| Markers, wrist: MuJoCo vs Isaac (px) | 0.42 median, 52 of 53 within 1 px | 0.30 median, 52 of 53 within 1 px |
| Wrist depth, Isaac minus MuJoCo (median, mm) | +0.07 | +0.07 |
| `PaperView.corners` on the `cam_high` image with the markers | found (0.4–1.35 px from MuJoCo's) | fails: "the paper outline simplifies to 3 vertices, expected 4" |

Times are client medians per image. The first image after a pose change still keeps a residue of the earlier state
(first-vs-second above second-vs-third), not more than with the earlier look.

With the cameras' noise (`runs/isaac_render/realism/check`): `cam_high` 1080 × 1920 73 ms, 360 × 640 45 ms; wrist
720 × 1280 51 ms, with depth 56 ms, 360 × 640 43 ms; 600 images cycling 66 ms. The pose-change counts then measure the
noise (102,172–179,008 pixels over 10 levels between any two images of a state).

On this look the largest bright component away from the image border is not the paper: Otsu's threshold on the
`cam_high` image (0.459) also passes the concrete floor, and the floor seen between the two arms (176,593 px at
1080 × 1920, not touching the border) is larger than the paper (95,785 px) (the tool vertical 12 cm above the
paper's centre; `runs/isaac_render/realism/corner_diag/`: the image, and the mask with that component in yellow).
The row above is for the rule that took the largest component; `PaperView` takes the largest convex one (holes-filled
area over convex hull area: floor 0.756, paper 0.993; `docs/paper_view.md` → Method), and the sheet run completes
(section Pipeline on Isaac images).

Recorded run (`runs/isaac_render/realism/wu_run/`): `brush_sheet_student.py --char 武 --rows <scheme D's 武>
--stretch 3 --calibrate-cameras` with the camera offsets above and `--record-scene` (MuJoCo images; glyph IoU 0.887,
1,545 video frames), re-rendered by `experiments/engine_compare/isaac_scene_render.py` with the earlier look (tag
`isaac22`) and the current look (tag `isaac23`): `cam_high` at 720 × 1280 downsized to the video's 360 × 640, and the
tracking close-up at 720 × 960. With both re-renders and the other project process on the GPU at once: 997 s
(earlier look) and 1,104 s (current look) for the 1,545 frames, 0.65 and 0.71 s per frame of two images.
- `runs/isaac_render/realism/realism_compare.mp4` (`scene_compare_video.py --columns`): MuJoCo | earlier look |
  current look, `cam_high` above and the close-up below, 51.5 s at 3 times the arm's speed;
  `realism_compare_still.png` is frame 1,000;
- `runs/isaac_render/realism/stills/frame_{000060,000330,001000,001500}.png`: the hand-eye shots, the height ladder,
  writing, the finished glyph, in the same layout.

Wrist camera (`runs/isaac_render/realism/wu_run_wrist/`, 2026-12-07): the same run recorded with the wrist camera too
(`SceneReplayRecorder` keeps its true pose, mount offset included, and MuJoCo's wrist video frames; glyph IoU 0.887 and
1,545 frames, as `wu_run`), re-rendered with the current look (`isaac_scene_render.py --tag isaac23 --views high
wrist`; the wrist camera at 720 × 1280, downsized to the video's 360 × 640, its noise after): 660 s for the 1,545
frames, 0.43 s per frame of two images, with 18 GB of the GPU's memory held by other processes.
- `runs/isaac_render/realism/realism_compare_wrist.mp4` (`scene_compare_video.py --rows high wrist`): MuJoCo | current
  look, `cam_high` above and the wrist camera below, 51.5 s; `realism_compare_wrist_still.png` is frame 1,500 (the
  finished glyph). The gripper fills the upper half of the wrist image and hides the ink under the brush while it
  writes.
- The earlier look has no wrist-camera render: the package as it was before the look was added was not kept.

### Pipeline on Isaac images

Measured on 2026-12-04 with the look of section Current look (sensor noise on), the GPU shared with other processes
of this project. `scripts/isaac_perception_check.py` runs the calibrated sheet run of 武 and measures each
perception step against the scene's truth: camera offsets `cam_high` 5, −3, 4 mm and 0.3°, −0.2°, 0.25°, wrist 1,
−0.5, 0.5 mm and 0.4°, 0.2°, −0.2°; the paper at (6, −4) mm and 3° from its nominal pose and 1 mm thicker than
assumed; scheme D's rows of 武 followed three times slower; no video frames. Outputs: `runs/isaac_render/perception/`
(`mujoco/`, `isaac_before/`, `isaac_measure/`, `isaac_after/`: `summary.json`, `corners.png`, `ladder_<k>.png`,
`ink_map.png`).

Repairs:
1. `PaperView.corners` takes the largest convex bright component (`docs/paper_view.md` → Method). Without it the run
   stops at the `cam_high` image (section Current look).
2. The wrist camera's grey is read in linear intensity on Isaac's images, with the calibration measured on them
   (`configs/wrist_view_isaac.json`; `docs/wrist_view.md` → Reading). `SheetSession.wrist_calibration` is the
   renderer's; MuJoCo's images keep `configs/wrist_view.json` and their results are unchanged.

| Step | MuJoCo images | Isaac, repair 1 | Isaac, repairs 1 and 2 |
|---|---|---|---|
| `cam_high` corners against the true projection (px) | 0.01, 0.12, 1.95, 2.16 | 0.31, 0.28, 0.78, 0.65 | 0.31, 0.27, 0.75, 0.61 |
| Hand-eye error after (mm, deg) | 0.61, 0.061 | 0.41, 0.015 | 0.40, 0.015 |
| `cam_high` error after (mm, deg) | 3.64, 0.197 | 3.16, 0.088 | 2.98, 0.089 |
| Hand-eye fit: paper (mm, mm, deg) | 0.23, 0.10, −0.040 | 0.21, −0.10, −0.010 | 0.21, −0.06, −0.012 |
| Hand-eye fit: paper top (mm) | −0.97 | −0.78 | −0.70 |
| Hand-eye fit: depth scale (true 1.014) | 1.0127 | 1.0150 | 1.0150 |
| Hand-eye fit: edge RMS (mm), points | 0.42, 3,409 | 0.40, 3,429 | 0.40, 3,424 |
| `cam_high` PnP RMS (px) | 0.149 | 0.048 | 0.038 |
| First survey: `cam_high` estimate error (mm) | 0.18, 0.08 | −0.11, −0.22 | −0.21, −0.21 |
| First survey: wrist estimate error (mm) | 0.48, 0.08 | 0.44, −0.09 | 0.45, −0.04 |
| Height ladder: paper top error (mm) | +0.15 | −0.33 | −0.04 |
| `cam_high` error after the refit (mm, deg) | 3.93, 0.197 | 2.85, 0.088 | 2.55, 0.089 |
| Survey before writing: `cam_high` estimate error (mm) | 0.22, 0.09 | 0.13, −0.12 | 0.13, −0.07 |
| Survey before writing: wrist estimate error (mm) | 0.51, −0.04 | 0.27, −0.10 | 0.29, −0.04 |
| Wrist ink map against the true ink: IoU, ink held, false ink | 0.919, 0.938, 0.022 | 0.875, 0.883, 0.010 | 0.927, 0.946, 0.021 |
| Glyph IoU | 0.887 | 0.857 | 0.897 |
| Wall time (s) | 34 | 130 | 130 |

- Every survey took `cam_high`'s estimate, at the first hover point.
- Repeats on Isaac's images (the noise differs per image): with repair 1 the ladder gave −0.37, −0.33, −0.33 mm and
  the glyph 0.854, 0.863, 0.857; with both repairs and the provisional calibration (`isaac_measure/`: 0.746, 0.0116)
  −0.09 mm and 0.891.
- Ladder line widths (mm, commanded −0.5 to 3.0 mm): the raster in each line's reading window 0.50, 1.00, 1.49, 1.98,
  2.47, 2.96, 3.44, 3.90; read on MuJoCo's images 0.62, 1.03, 1.65, 1.85, 2.45, 2.86, 3.45, 3.84; on Isaac's in
  encoded grey 0.12, 0.59, 1.08, 1.50, 2.09, 2.44, 2.97, 3.33; in linear intensity 0.22, 0.88, 1.39, 1.83, 2.31,
  2.72, 3.28, 3.69 (raster 0.50, 1.00, 1.48, 1.97, 2.45, 2.93, 3.38, 3.83).
- The glyph's IoU is the raster's: the ladder's paper top sets how deep the rows press.

Video frames: the runs above render no video frames. With the sheet run's (`--video-every 2`: `cam_high` and the
wrist camera at 360 × 640 every two rows, `isaac_after_video/`) the ladder reads −0.48 mm (widths 0.19, 0.60, 0.88,
1.23, 1.82, 2.19, 2.79, 3.20) and the glyph is 0.830; the ink map is 0.930. With the same frames at the survey sizes
(`--video-with survey`, `isaac_after_survey_frames/`) the ladder reads −0.31 mm (widths 0.25, 0.73, 1.21, 1.56, 2.11,
2.57, 3.18, 3.66) and the glyph is 0.856. The inspection images show the ladder lines lighter and narrower
(`isaac_after_video/ladder_<k>.png` against `isaac_after/`). MuJoCo's ladder reads +0.15 mm with the video frames too
(the sheet run below). ISSUE-084.

The sheet runs (`brush_sheet_student.py --char 武 --calibrate-cameras` with the same offsets and paper, video frames
every two rows, `--renderer isaac`; `runs/isaac_render/perception/sheet_rows_isaac/`, `sheet_student_isaac/`,
`sheet_student_mujoco/`):

| Run | Glyph IoU (precision, recall) | Paper top error (mm) | Paper estimate (mm, mm, deg; true 6, −4, 3) | Wall time (s) |
|---|---|---|---|---|
| Scheme D's rows, stretch 3, Isaac | 0.829 (0.838, 0.988) | −0.49 | 6.12, −4.08, 3.00 | 531 |
| Scheme D's rows, stretch 3, MuJoCo (`runs/brush_pipeline/rows_glyph/武_x3`) | 0.887 (0.942, 0.938) | +0.15 | 6.22, −3.91, 2.96 | 67 |
| Sensed student, Isaac | 0.847 (0.901, 0.934) | −0.54 | 6.15, −4.12, 3.00 | 458 |
| Sensed student, MuJoCo | 0.790 (0.934, 0.836) | +0.15 | 6.22, −3.91, 2.96 | 60 |

The Isaac runs press about 0.6 mm deeper than the MuJoCo runs (ISSUE-084): recall up, precision down.

## Reproduction

```bash
MUJOCO_GL=egl .venv/bin/python scripts/isaac_render_check.py --out runs/isaac_render/check
MUJOCO_GL=egl .venv/bin/python scripts/brush_camera_calibration.py --out runs/isaac_render/camera_calibration \
    --renderer isaac
MUJOCO_GL=egl .venv/bin/python scripts/isaac_perception_check.py --out runs/isaac_render/perception/isaac_after \
    --renderer isaac [--video-every 2] [--write-calibration FILE]
MUJOCO_GL=egl .venv/bin/python scripts/isaac_perception_check.py --out runs/isaac_render/perception/mujoco
MUJOCO_GL=egl .venv/bin/python scripts/brush_sheet_student.py --char 武 --out runs/isaac_render/perception/sheet_rows_isaac \
    --rows runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/ma_shan_zheng_武.npy --stretch 3 \
    --calibrate-cameras --cam-high-offset 5 -3 4 0.3 -0.2 0.25 --wrist-offset 1 -0.5 0.5 0.4 0.2 -0.2 --renderer isaac
PYTHONPATH=$PWD OMNI_KIT_ACCEPT_EULA=YES third_party/engines/isaacsim/.venv/bin/python \
    experiments/engine_compare/isaac_scene_render.py --scene runs/isaac_render/rerender_check --frames 0 300 569
MUJOCO_GL=egl .venv/bin/python scripts/brush_sheet_student.py --char 武 --out runs/isaac_render/realism/wu_run \
    --rows runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/ma_shan_zheng_武.npy --stretch 3 \
    --calibrate-cameras --cam-high-offset 5 -3 4 0.3 -0.2 0.25 --wrist-offset 1 -0.5 0.5 0.4 0.2 -0.2 --record-scene
PYTHONPATH=$PWD OMNI_KIT_ACCEPT_EULA=YES third_party/engines/isaacsim/.venv/bin/python \
    experiments/engine_compare/isaac_scene_render.py --scene runs/isaac_render/realism/wu_run/scene --tag isaac23
.venv/bin/python experiments/engine_compare/scene_compare_video.py --scene runs/isaac_render/realism/wu_run/scene \
    --columns mujoco=MuJoCo isaac22=... isaac23=... --name realism_compare --still 1000
MUJOCO_GL=egl .venv/bin/python scripts/brush_sheet_student.py --char 武 --out runs/isaac_render/realism/wu_run_wrist \
    --rows runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/ma_shan_zheng_武.npy --stretch 3 \
    --calibrate-cameras --cam-high-offset 5 -3 4 0.3 -0.2 0.25 --wrist-offset 1 -0.5 0.5 0.4 0.2 -0.2 --record-scene
PYTHONPATH=$PWD OMNI_KIT_ACCEPT_EULA=YES third_party/engines/isaacsim/.venv/bin/python \
    experiments/engine_compare/isaac_scene_render.py --scene runs/isaac_render/realism/wu_run_wrist/scene --tag isaac23 \
    --views high wrist
.venv/bin/python experiments/engine_compare/scene_compare_video.py --scene runs/isaac_render/realism/wu_run_wrist/scene \
    --columns mujoco=MuJoCo isaac23=... --rows high wrist --name realism_compare_wrist --still 1500
```
The earlier look's frames (`isaac22`) were rendered by the package as it was before the look was added.
