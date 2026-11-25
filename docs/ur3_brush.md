# UR3 Brush

The brush is the second tool of the UR3 drawing scene, beside the pen (`docs/ur3_generator.md`). Its ink comes from a
footprint model driven by the tip position and the press depth: the kinematic model or the dragged-contact model,
selected by the brush configuration (section Footprint model). The footprints are stamped into a paper ink raster,
and the raster is shown through a paper texture that `cam_high` and the right wrist camera render. The arm, IK, rig
limits and canvas fit are those of the pen: the brush tip is the same site at the same offset. The handle may lean
per row (section Brush in the scene → Lean).

Files: `configs/brush.json`, `configs/brush_dragged.json`, `configs/brush_dragged_lean.json`,
`ur3_draw/config/brush_config.py`, `ur3_draw/config/dragged_footprint_config.py`,
`ur3_draw/config/lean_footprint_config.py`, `ur3_draw/brush/` (`footprint_protocol.py`, `footprint_model.py`,
`dragged_footprint.py`, `lean_section.py`, `footprint_factory.py`, `paper_raster.py`), `ur3_draw/scene/brush_spec.py`,
`ur3_draw/scene/sheet_spec.py`, `ur3_draw/scene/scene_factory.py`, `ur3_draw/runtime/` (`ink_model.py`, `brush_ink.py`,
`ink_pool.py`, `camera_renderer.py`, `drawing_env.py`, `episode_runner.py`, `canonical_output.py`),
`scripts/generate_ur3.py` (`--tool`), `scripts/check_brush.py`, `scripts/probe_footprint.py`. Brush planning from
glyphs: section Brush planning.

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

### Lean

The orientation target of a row is `ToolOrientation(yaw, lean, lean_azimuth).quat()`
(`ur3_draw/kinematics/tool_orientation.py`, `docs/ur3_kinematics.md` → Tool orientation): the handle's top leans by β
from vertical towards the painter-xy azimuth φ (from +x towards +y); β = 0 is the vertical handle of
`PenIK.pen_down_quat`. The IK places the tip site, which lies on the brush axis; the ferrule lies `tuft_length`
(0.03 m) back up the axis from it. With the tip site at the press depth d (paper top minus tip-site z) and
t = (cos φ, sin φ):

| Point | World xy | Height above the paper top |
|---|---|---|
| tip site h | the IK target | −d |
| anchor A, the axis at the paper plane | h + t d tan β | 0 |
| ferrule F | h + t 0.03 sin β | k_o = 0.03 cos β − d |

A lean moves the handle and the ferrule towards t while the axis meets the paper d tan β from the tip site, also
towards t: 1.41 / 2.91 / 4.62 mm at d 8 mm and β 10 / 20 / 30°. The tuft visual shortens along the axis by d / cos β
and ends at the paper top (section Runtime). Leans reachable over the canvas: `docs/ur3_kinematics.md` → Reachability
with lean.

## Configuration

`configs/brush.json` (`BrushConfig`; `load` requires exactly these keys, plus the optional `dragged` object of
section Footprint model, which `save` writes only when it is set):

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

`FootprintModel` (`ur3_draw/brush/footprint_protocol.py`) is the interface of the footprint models: `reset()`,
`advance(tip_xy, depth) → BrushFootprint | None` (None when d ≤ 0), `swept_width(depth, heading, bristle_dir)`,
`set_yaw(yaw)` (the handle's absolute yaw about world z, rad, before the next `advance`) and `set_lean(lean,
lean_azimuth)` (the handle's lean β from vertical and its azimuth φ, rad, before the next `advance`; 0 is vertical).
The kinematic model ignores the yaw and the lean.
`BrushFootprint` holds `centre_xy` (belly centre), `radius` (belly radius), `tip_xy`, `bristle_dir` (unit, from the
belly centre towards the bristle tip), `polygon_xy` (convex outline, counter-clockwise) and `handle_xy` (the handle
axis at the paper plane). `build_footprint_model(config, substep_dt)` (`ur3_draw/brush/footprint_factory.py`) is the only place that
selects a model: `BrushFootprintModel(config)` when `BrushConfig.dragged` is None, otherwise
`DraggedFootprintModel(config.dragged, config.max_depth, substep_dt, config.tuft_length)`. `substep_dt` is the time of one update. World
xy in metres, press depth d = paper top − tip-site z, d clipped to `max_depth`; the xy given to `advance` is the tip
site's xy (for a vertical handle the handle axis at the paper plane), the handle yaw the tip site's yaw about world z
(the angle of its y axis in world xy, the convention of `PenIK.pen_down_quat` and `CanvasConfig.pen_yaw`; for a
leaned handle the twist of `ToolOrientation`) and the lean β towards φ that of section Brush in the scene → Lean.

### Model selection

`BrushConfig.dragged` selects the model: absent from the brush JSON (`configs/brush.json`), the kinematic model;
present (`configs/brush_dragged.json`), the dragged-contact model with its parameters; present with the nested
`lean_footprint` object (`configs/brush_dragged_lean.json`), the dragged-contact model with the leaned footprint
(section Dragged-contact model, Leaned footprint). Every consumer builds the model
with `build_footprint_model` or receives it as a `FootprintModel`:

| Consumer | Model |
|---|---|
| `BrushInk` (`ur3_draw/runtime/brush_ink.py`) | `build_footprint_model(config, INK_SUBSTEP_DT)`; `INK_SUBSTEP_DT` = 1 / (`CONTROL_FREQ` · `INK_SUBSTEPS`) = 1 / 160 s, from the control rate of `ur3_draw/runtime/episode_runner.py` (20 Hz) and the 8 ink sub-steps per control step |
| `GlyphPlanner` | `build_footprint_model(cell.brush, INK_SUBSTEP_DT)`, passed to its `BrushTargetBuilder` |
| `BrushTargetBuilder`, `PressPlanner.profile` / `depths`, `StrokeTechniquePlanner.plan` | a `FootprintModel` argument |
| `scripts/report_planning.py` (`arc`; `ends`, `contact` and `images` rebuild the recorded brush) | the factory, or `BrushInk` / `GlyphPlanner` of the recorded brush |
| `scripts/brush_episode_video.py` | `BrushInk` of the recorded brush; the panel outline is `BrushInk.footprint().polygon_xy` |
| `scripts/probe_footprint.py` | the factory per configuration |

`scripts/write_glyphs.py --brush configs/brush_dragged.json` writes episodes with the dragged model; `write_glyphs.py`,
`program_glyphs.py` and `refine_glyphs.py` take `--brush configs/brush_dragged_lean.json` for the leaned footprint.
`scripts/generate_ur3.py --tool brush` and `scripts/generate_glyph_batch.py` read `configs/brush.json`.

Records: the `generation` attribute of a brush file and the `brush` object of `write_glyphs.py`'s `summary.json` hold
`UR3CanonicalOutput.brush_record(brush)` = `BrushConfig.record()`: the `BrushConfig` fields, plus the `dragged` object
only when it is set and its `lean_footprint` object only when that is set, so a kinematic brush is recorded as before
the dragged model existed (files written at commits `287c0e4` to `b967e85` carry `"dragged": null`) and a dragged brush
without the leaned footprint as before it existed. `report_planning.py` (`EndInputs.brush`) and `brush_episode_video.py`
rebuild the `dragged` object as a `DraggedFootprintConfig` and read a record without it, or with null, as kinematic.

### Kinematic model

`BrushFootprintModel` (`ur3_draw/brush/footprint_model.py`, `configs/brush.json`):

- belly: disc of radius r = k_radius · d centred on the tip xy, so `handle_xy` equals `centre_xy`;
- bristle tip at distance R = r + k_tail · d along the bristle direction u;
- outline: convex hull of the disc and the bristle tip, sampled with 32 arc segments;
- u is the tip-set direction u_set at touch-down. While pressed, each move δ turns u towards
  u_eq = normalize((1 − b) · (−δ / |δ|) + b · u_set) by min(1, |δ| / turn_length). A lift (d ≤ 0) resets u to
  u_set.
- `swept_width(d, h, u)` = r + max(r, R · |u · n|), n ⊥ h: the outline's extent across the heading.

For b = 0.5, u_eq is undefined when the heading equals u_set (view angle 150°) and turns by 180° across it. The
bristles then swing over about `turn_length` of travel (Measurements, circle).

### Dragged-contact model

`DraggedFootprintModel(config, max_depth, substep_dt, ferrule_length)` (`ur3_draw/brush/dragged_footprint.py`),
parameters `DraggedFootprintConfig` (`ur3_draw/config/dragged_footprint_config.py`), `ferrule_length` the distance from
the tip site back along the axis to the ferrule (`BrushConfig.tuft_length`). The model owns the contact c (belly
centre on the paper, cleared while lifted), the deflection u (unit, from the handle axis towards the contact and the
tip, kept across lifts), the press level p ∈ [0, 1], the last pressed handle xy (the anchor, paragraph Lean), the
handle yaw and the lean. Per update with handle xy h and depth d, lag r = lag_touch + k_lag · d (the steps for a
vertical handle; paragraph Lean for a leaned one):

1. lift (d ≤ 0): no footprint; c is cleared, p = 0, u is kept.
2. touch-down (first d > 0 after a lift or `reset`): c = h + r · u. The touch-down update grows p as a held handle
   (step 3).
3. tension (|h − c| > r + 1 nm): c ← h + r · (c − h) / |c − h|, a discrete pursuit whose limit for small steps is the
   tractrix; p falls by the contact's travel / L(d), to at least 0, with the release length
   L(d) = release_length + k_release · d. The update is defined for any handle step, also one longer than the lag or
   one that crosses the contact. Loose (|h − c| ≤ r + 1 nm: the handle held, moving into the bristles, swinging about
   the contact at the lag, or pressing deeper in place): c stays; p rises by w · substep_dt / press_time, to at most
   1, with the growth weight w = 1 for a held handle (handle step s of at most 1 nm) and
   w = swing_growth + (1 − swing_growth) · |s · u| / |s| otherwise, u before the update: a step along the trail line
   (into the bristles or away from them) grows p at the full rate, a step across it (a swing about the contact) at
   swing_growth. The 1 nm tolerance keeps a towed contact, which sits at the lag up to rounding, from reading as
   tension while the handle is held.
4. u = (c − h) / |c − h|; u is kept when the handle is exactly over the contact.
5. footprint: belly disc of radius ρ = k_width · d · (1 + (press_ratio − 1) · p) centred on c; bristle tip at c + R · u
   with the reach R = k_tip · d · (1 + tip_growth · (press_ratio − 1) · p) · (1 − tip_compression ·
   (1 − min(1, q / r))), q = |c − h|: the tip grows with the press (tip_growth 1 keeps the pressed footprint's length / width at the
   dragged teardrop's) and folds into the belly as the handle reaches the contact (tip_compression 1: R = 0 at q = 0).
   The outline is the convex hull of disc and tip as in the kinematic model, or the disc alone (32 segments) when R ≤ ρ.
6. `reset()` lifts the brush, sets u to the view angle `init_angle_deg` (the convention of `tip_set_angle_deg`) and
   clears the yaw reference.

Twist (`set_yaw(ψ)`): the first call after `reset` sets the reference yaw; each later call with the change
Δψ = ψ − previous ψ (wrapped to [−π, π]) rotates, while pressed, the contact about the last handle position and u with
it by twist_gain · Δψ (p unchanged; the next update continues from the rotated contact, so the pursuit pulls a twisted
contact back towards trailing over about one lag of travel), and, while lifted, the kept deflection u by Δψ: in the air
the bunch hangs from the ferrule and turns with the handle, and twist_gain describes the planted contact turning
against the paper's friction. `BrushInk` passes the tool's simulated yaw to `set_yaw` before every update (section
Runtime); the episode runner's IK turns the tool to `CanvasConfig.pen_yaw` + `BrushPlan.yaw` per row. The planners
plan no twist (`BrushPlan.yaw` 0), so the yaw of their episodes stays within 0.03° of `pen_yaw` (Measurements →
Handle twist from the plan to the ink).

Lean (`set_lean(β, φ)`, given before every update; vertical after `reset`): the model follows the scene's geometry
(section Brush in the scene → Lean). The contact pursues the anchor A = h + t d tan β, the axis at the paper plane, in
place of h: touch-down at A + r · u, towing towards A, growth weights from the steps of A, compression with
q = |c − A|, the twist about the last A, `handle_xy` = A. The deflection is taken from the ferrule's xy
F = h + t · ferrule_length · sin β through the contact, u = (c − F) / |c − F|, after every pressed update (touch-down
included): the hair leaves the handle along its axis. This is the lean anchor of `docs/brush_reference_evidence.md`
(Mechanisms that need a tilted handle), A = F + o with o = −t k_o tan β, with its h at the ferrule and k_o =
ferrule_length · cos β − d the ferrule's height above the paper, from the scene's tuft geometry (not a fitted
constant). In steady drag along m the contact trails A by r, and u lies at atan2(o⊥, r + o∥) from −m (o∥ along −m):
a sideways lean turns the tip away from the lean side and widens the band, a lean along the motion (top forward)
keeps it trailing, and a lean against the motion with k_o tan β > r puts the contact ahead of the ferrule, so u points
forward and the tip leads the contact. At the evidence's posture (sideways lean 20–26°, d 8 mm, W = 8 mm)
k_o tan β = 7.35–9.25 mm, 0.92–1.16 W, against the 十 竖's contact about 1 W beside the ferrule. With β = 0, A = F = h
and the model runs the operations of the vertical handle, bit for bit (Measurements → Handle lean).

Leaned footprint (`DraggedFootprintConfig.lean_footprint`, `LeanFootprintConfig`, `configs/brush_dragged_lean.json`):
without it a lean moves only the anchor and the trail, and the footprint keeps its upright outline. With it and
β > 0, step 5 also depends on the lean (`ur3_draw/brush/lean_section.py`). The tilt in the deflection plane is
β_u = β (−u · t): β when the handle's top leans away from the tip, −β when it leans over the tip, 0 across it.
- Tip: R ← R (1 + tip_gain β_u), the tip length against tilt of WM21.
- Belly radius: ρ ← ρ (1 + width_gain β_u), the belly half-width against tilt of WM21.
- Belly outline: the oblique section of the contact cone, scaled by ρ. The cone has its apex at the tip site (d below
  the paper), its axis along the handle and the half-angle atan(k_width), so its vertical section at the paper is the
  dragged belly disc; it leans by β′ = section · β towards t. The paper cuts it in an ellipse symmetric about the lean
  plane, with the semi-axes ρ · along(β′) along t and ρ · across(β′) across t, centred at c + ρ · offset(β′) · t
  (`SectionShape`; c, the contact, is the cone's axis point).
- Outline: the convex hull of the ellipse and the tip c + R u (the tip, the two tangent points and the far arc in 32
  segments), or the ellipse alone when the tip lies inside it (`SectionOutline`). `BrushFootprint.radius` is the
  scaled ρ, and `centre_xy` stays the contact.

For k_width 0.5, along / across / offset are 1.010 / 1.005 / 0.044 at 5°, 1.039 / 1.019 / 0.092 at 10°,
1.091 / 1.045 / 0.146 at 15° and 1.171 / 1.082 / 0.213 at 20°. The belly therefore reaches 1.13 / 1.38 ρ on the lean
side (under the ferrule, where the cone's lowest generator lies flattest) and 0.95 / 0.96 ρ on the other side at
10 / 20°. A sideways lean thus widens the band on its own side with the round belly and on the far side with the tip
corner (Measurements → Leaned footprint). The contact, the deflection, the press level and the anchor evolve as without
the option. `set_lean` rejects a lean at which tip_gain β or width_gain β reaches 1, or section β + atan(k_width)
reaches 90°: 52.5° and 63.4° with the values of `configs/brush_dragged_lean.json`. At β = 0, or without
`lean_footprint`, step 5 is unchanged, bit for bit. `swept_width` ignores the lean, as before.

`swept_width(d, h, u)` = ρ₀ + max(ρ₀, k_tip · d · |u · n|) with ρ₀ = k_width · d (p = 0, no compression). In
`BrushInk` a touch-down or a lift happens at a row boundary (the sub-steps of a row that starts or ends lifted are
lifted except the last), so a touch-down while moving is a touch-down at the row's end point followed by the pursuit.
Press growth depends on time per update, so the model depends on `substep_dt`; the kinematic model does not.

The optional parameters (tip_growth, tip_compression, k_release, swing_growth, twist_gain) default to 0, 0, 0, 1 and
1, the model before they existed: a brush record without them (episodes written up to commit `cbde9db`) loads and
replays bit for bit as before (`runs/brush/model_eval/phase5/bitwise/`).

### Parameters of `configs/brush_dragged.json`

`configs/brush_dragged.json` is `configs/brush.json` plus the `dragged` section. Evidence keys are those of
`docs/brush_reference_evidence.md`; "fig." marks values read from a published figure, not from text or tables. The
values were chosen with the canonical-motion probe and the calibration grid (Measurements → Revised and calibrated
dragged model); "grid" cites its four sources pooled under ideal tracking with the contact path, around the
configuration `rev` (the Phase 4 parameters plus the four new mechanisms at their evidence values).

| Parameter | Value | Evidence | Choice |
|---|---|---|---|
| `k_width` | 0.5 | dragged width W / d: WANG20 about 1.17 (fig.); LIN20 0.8–1.1 just after pressing, 0.28–0.75 steady (brush pens); ZIN23 0.75–0.8 plus 2.7 mm at contact and ARTS18 0.75–0.8 (fig.), painting brushes; CALLI24 about 2 | W = d, the kinematic model's scale (k_radius 0.5), so `max_depth` 14 mm keeps the stroke widths the planner uses; inside the published range, in its upper middle |
| `lag_touch`, `k_lag` | 1.5 mm, 0.6 | LIN20 steady front 1.2–2.2 mm behind the handle at z 1–3 mm; LIN20 Fig. 18 read as a tractrix: lag about 3 mm and 1–1.2 mm at z 1 mm (fig.); KAR24 handle to tip about 1 → 18 mm and handle to force centre about 3 → 13 mm over z 0–10 mm (fig.); ZIN23 handle to tip 7 + 1.2 p mm (painting brush, fig.) | front r − ρ = 1.5 + 0.1 d = 1.6–1.8 mm at d 1–3 mm (LIN20); r(1 mm) = 2.1 mm inside LIN20's 1–3 mm. Grid: lag_touch 1.0 / 2.0 mm and k_lag 0.3 / 0.9 change the whole-glyph IoU by at most 0.002 and the shape score by at most 0.004 at either box (the contact path cancels the lag under ideal tracking); kept at the evidence values |
| `k_tip` | 0.9 | CCD-BSM pressed footprints 1.4–1.7 times as long as wide (median 1.56), widest at 0.69–0.79 of the length from the tip; KAR24 tip to force centre 0.52 z (Eq. 26), tip to widest point 0.63–0.87 z for z 2–10 mm (Eq. 24) | (k_width + k_tip) / (2 k_width) = 1.40, the lower end of CCD-BSM. Grid, k_tip 0.7 / 0.8 / 0.9 / 1.06 / 1.3: 15 cm IoU (`ends`) 0.906 / 0.902 / 0.894 / 0.877 / 0.841, shape score (`ends`) 0.058 / 0.058 / 0.061 / 0.082 / 0.110; the tip that sweeps round a planted contact during a corner arc sets most of the 折 shoulder and hook bend. 0.8 (length / width 1.30, outside CCD-BSM) gains 0.008 IoU. Handle to tip 1.5 + 1.5 d mm (16.5 mm at 10 mm against KAR24's 18 mm); at full press (tip_growth 1) the handle-to-tip distance 1.5 + 2.4 d mm reaches 25.4 mm, the reach of a straight 30 mm tuft whose ferrule is 16 mm above the paper, at d = 10 mm |
| `press_ratio` | 2.0 | pressed or unsettled footprints 1.4–2.9 times the steady dragged width (LIN20, derived); a straight-down press leaves "a big blob" (ZIN23); 横 end blobs of 1.31, 1.39, 1.90, 1.95, 1.95 W after stops of 0.28, 0.32, 0.54, 0.55, 0.56 s before the lift, two of them with a back-move (IJCAI18 videos) | inside LIN20's range; 1.5 caps every blob at 1.5 W, below the three long-stop video blobs. Grid: 1.5 / 2 / 2.5 give 15 cm IoU 0.861 / 0.832 / 0.798 (`none`) and 0.883 / 0.877 / 0.867 (`ends`) |
| `press_time` | 0.9 s | as `press_ratio` | the end blob grows by 1.11 W per s: 1.31 / 1.36 W after 0.28 / 0.32 s (video 1.31 / 1.39 W) and 1.60–1.62 W after 0.54–0.56 s (video 1.90–1.95 W; the videos do not measure the depth during the stop, and a deeper press widens the blob through k_width d). The least-squares rate through all five ends, 1.61 W per s, is press_time 0.6 s. Grid: 0.3 / 0.6 / 0.9 / 1.2 s give 15 cm IoU 0.811 / 0.832 / 0.846 / 0.857 (`none`) and 0.851 / 0.877 / 0.881 / 0.883 (`ends`), shape score 0.154 / 0.096 / 0.069 / 0.062 (`none`) |
| `release_length`, `k_release` | 1.75 mm, 1.58 | after a press the footprint stabilises after 3, 5 and 6 mm of travel at z 1, 2 and 3 mm (LIN20, checked): 1.67 + 1.5 z mm (least squares) | the probe's width settles within 5 % after 0.95 L(d) of travel at press_ratio 2: 3.0 / 4.5 / 6.0 mm at d 1 / 2 / 3 mm. Grid: a fixed 5 mm (k_release 0) raises the 15 cm `none` IoU by 0.016 (the head blobs of the plain entry release sooner) and leaves `ends` unchanged; kept at LIN20 |
| `tip_growth` | 1 | CCD-BSM pressed footprints are teardrops of 1.4–1.7 | the pressed footprint keeps the dragged teardrop's length / width (probe: 1.40 after holds of 0–0.6 s, against 1.54 → 1.03 without). Grid: alone it lowers the 15 cm IoU from 0.856 to 0.814 (`none`) and from 0.875 to 0.842 (`ends`): the plunge and dwell of a plain entry press a teardrop whose tip grows back along the stroke past the head. Around `rev`, tip_growth 0.5 gives 0.844 / 0.878 against 0.832 / 0.877 at 1 |
| `tip_compression` | 1 | KAR24: when the motion turns by more than 90° the bunch "loses tension and bends due to compressive forces" while the tip still points away from the root; their model blends the footprint toward the pressed footprint | the tip folds into the belly as the handle reaches the contact: the one-sided ink of a back-move past the held contact returning 0.5 / 1 / 2 mm beside it falls from 2.35 / 3.35 / 5.25 to 0.95 / 1.90 / 3.75 mm at d 8 mm (probe); a remainder is the pursuit of a contact displaced sideways by the offset. No measurable effect on the grid (the contact path never moves the handle into the bristles) |
| `swing_growth` | 0 | the press-growth evidence comes from holds with the handle standing (IJCAI18); brush-written hook bends do not swell (BCSS 1.13 [1.04, 1.20] W, below the 1.32 W of a constant-width bend) and 横折 outer corners carry almost no shoulder (BCSS 0.06 W) | a swing about the planted contact (the contact path's corner arcs) no longer grows the belly: largest belly during a probe arc 1.02–1.04 of steady against 1.33–1.75. Grid: alone it raises the 15 cm IoU from 0.856 to 0.861 (`none`) and 0.875 to 0.879 (`ends`) and moves the hook bend from +0.22 to +0.08 W against its target. Around `rev`, swing_growth 0.5 gives 0.813 / 0.859 against 0.832 / 0.877 at 0 |
| `twist_gain` | 1 | rotating a running brush by 30° about its axis rotated the footprint by 30° (LO06, one trial); GUO25 sets the tip angle through the handle's self-rotation (assumption); CS25, WM21 (practice) | LO06's gain; probe: at rest the deflection turns by exactly the yaw step. The planners plan no twist yet (`BrushPlan.yaw` 0) |
| `init_angle_deg` | 150 | a vertical press leaves a teardrop pointing as the brush's state sets it (WM21 Fig. 2); the tip points left-front at 起笔 (WM21); deflection persists after a stroke (KAR24) | the kinematic tip-set direction: view left, 30° above horizontal |

### Parameters of the leaned footprint

`configs/brush_dragged_lean.json` is `configs/brush_dragged.json` plus `dragged.lean_footprint`. WM21 (full text, read
on 2026-11-24) fits static presses (tilt the brush, descend to the depth h, lift) at h 8–20 mm and tilts α 0–10° with a
footprint of two cubic Bézier curves defined by the tip length Lt (笔锋长度), the root length Lh (笔根长度) and the belly
length Lr (笔肚长度); with the control points at 4 Lr / 3 (Eq. 2), Lr is the curves' largest offset from their axis, the
half-width. Its Eq. 3 is a linear regression, α in degrees:
Lt = 0.2055 h + 0.0405 α + 0.4814, Lh = 0.0011 h² + 0.0048 α + 0.2407, Lr = 0.0575 h + 0.0097 α + 0.4134.
The units of the lengths and the brush are not stated, and the tilt's direction against the tip is not varied. CCD23's
abstract describes its stroke model as an oblique section of a cone and two tangent curves, dilated by a fixed
coefficient. Its full text was not available for this record, so its tilted-footprint dimensions (tilts 0 / 5 / 10°)
are not used: no CCD23 number enters the parameters.

| Parameter | Value | Evidence | Choice |
|---|---|---|---|
| `tip_gain` | 1.092 per rad (1.91 % per degree) | WM21 Lt: 0.0405 per degree against Lt(h 8 mm) = 2.125: +9.5 % at 5°, +19.1 % at 10°; the relative rate is 1.21 % per degree at h 14 mm and 0.88 % at 20 mm | WM21's relative rate at h 8 mm, where WM21's (Lt + Lh) / (2 Lr) = 1.40 equals the dragged teardrop's length / width (1.40 at k_tip 0.9). Assumptions: the rate does not depend on the depth; the lean acts through its component in the deflection plane, linearly and with the opposite sign when the top leans over the tip; the line continues beyond 10° |
| `width_gain` | 0.515 per rad | WM21 Lr: +1.11 % per degree at h 8 mm (+5.6 % at 5°, +11.1 % at 10°) | together with the section's own widening across t (×1.019 at 10°), the footprint of a press with the tip away from the lean widens by WM21's 11.1 % at 10° (5.0 % at 5°); same assumptions as `tip_gain`. 0 keeps only the section's widening (`runs/brush/lean_footprint/configs/lean_no_width.json`) |
| `section` | 1 | CCD23: a cone cut obliquely, asymmetric along the tilt plane (form only, from its abstract) | the cone leans with the handle. The half-angle atan(k_width) and the apex at the tip site, which make the vertical section the dragged belly disc, are assumptions of this model, not CCD23 values. 0 keeps the belly a disc |

### Canonical-motion probe

`scripts/probe_footprint.py --brush configs/brush.json runs/brush/model_eval/phase5/configs/{dragged_phase4,
m_tip_growth,m_compression,m_release,m_swing,revised}.json configs/brush_dragged.json --out
runs/brush/model_eval/phase5/probe --sweep` (about 8 s per configuration and 8 s per sweep, 105 s for the eight with
their sweeps, CPU) drives each model through `FootprintModel` with 20 Hz rows expanded into 8 updates per row as
`BrushInk` does: 2 mm per row (40 mm/s), in-place depth changes 0.5 mm per row (`ADOPTED_MOTION`), stamped at
20 px/mm. W is the steady body width of the same run, measured on the ink; headings are view angles (0 = view right).
"Primed" runs first drag 40 mm along the stroke heading elsewhere, lift and travel through the air, so a model that
keeps its deflection across lifts starts trailing the stroke. Each row carries a handle yaw (0 except in the twist
motions), passed to `set_yaw` before each update. Raw output: `measurements.csv`, `summary.md` (every row for every
configuration), `sweep.csv`, images `<family>_{<config>,compare}.png` (ink grey, contact path red, handle path blue).
Configurations: kinematic (`configs/brush.json`); "Phase 4" (`dragged_phase4.json`: the parameters up to commit
`cbde9db`, `git show cbde9db:configs/brush_dragged.json`, the optional ones absent, i.e. at their defaults); the
Phase 4 parameters plus one mechanism at its evidence value (`m_tip_growth`: tip_growth 1; `m_compression`:
tip_compression 1; `m_release`: 1.75 mm + 1.58 d; `m_swing`: swing_growth 0); all four (`revised`); calibrated
(`configs/brush_dragged.json`).

`--lean` runs the lean families instead, on every configuration with a `dragged` section: static footprints at
leans 0–20° and five azimuths against the kept deflection, primed 横 / 竖 / 撇 strokes and 点 with leans along, against
and across the motion (`lean.csv`, `lean.md`, `lean_{static,stroke,dot}_<config>.png`; the probe's docstring defines
every quantity; results in Measurements → Leaned footprint). Without `--lean` the probe's outputs are those of the
code before the lean families (byte-equal, Measurements → Leaned footprint).

Measured on 2026-11-20:

| Behaviour | Evidence | Kinematic (`brush.json`) | Dragged, Phase 4 parameters | Dragged, calibrated |
|---|---|---|---|---|
| W / d at d 1, 2, 4, 8, 14 mm, heading 0 | slopes 0.28–2, mostly 0.75–1.17 | 1.00 at every depth | 1.00 at every depth | 1.00 at every depth |
| W / d at d 1, 4, 14 mm, heading 270 | isotropic (vertical, non-rotating handle) | 1.05 | 1.00 | 1.00 |
| Dragged footprint length / width, d 2 and 8 mm | LO06 steady ellipse 1.5–2.3 (derived) | 1.60 | 1.56 | 1.40 |
| Static footprint length / width, d 8 mm: touch-down; held 0.15 / 0.3 / 0.6 s; plunge at 0.5 mm per row | CCD-BSM 1.56 [1.4, 1.7] | 1.59 in every case | 1.54; 1.34 / 1.20 / 1.03; 1.03 | 1.40; 1.40 / 1.40 / 1.40; 1.00 |
| Static footprint width, d 8 mm: touch-down; held 0.3 / 0.6 s; plunge (mm) | pressed 1.4–2.9 × dragged (LIN20, derived) | 8.03 in every case | 8.12; 12.11 / 16.03; 16.03 | 8.09; 10.75 / 13.41; 15.64 |
| Static footprint: ink past the handle axis away from the tip, touch-down / held 0.6 s (mm) | LIN20: front 0.3–2.0 mm ahead of the handle after pressing (z 1–3 mm) | 1.00 / 1.00 at d 2; 4.00 / 4.00 at d 8 | −1.70 / −0.70 at d 2; −2.27 / +1.69 at d 8 | −1.71 / −1.04 at d 2; −2.28 / +0.39 at d 8 |
| Contact lag \|contact − handle\| at d 1, 2, 4, 8, 14 mm (mm) | LIN20 tractrix ≈1–3 at z 1 (fig.); KAR24 force centre ≈3 → 13 over z 0–10 (fig.) | 0 | 2.10, 2.70, 3.90, 6.30, 9.90 | as Phase 4 |
| Footprint front behind the handle at d 1, 2, 3 mm (mm) | LIN20 1.2–2.2 | −0.50, −1.00, −1.50 (ahead) | 1.60, 1.70, 1.80 | as Phase 4 |
| Handle to bristle tip at d 2, 4, 10 mm (mm) | KAR24 ≈1 → 18 over z 0–10 (fig.) | 2.20, 4.40, 11.00 | 4.82, 8.14, 18.10 | 4.50, 7.50, 16.50 |
| Width stabilises after a 1 s press, handle travel at d 1, 2, 3, 4, 8 mm (mm) | LIN20 3 / 5 / 6 at z 1 / 2 / 3 | 0 (width within 5 % at once) | 4.75 at every depth | 3.00, 4.50, 6.00, 7.50, 13.50 |
| First / steady footprint width after the 1 s press | LIN20 1.4–2.9 (derived) | 1.03 | 1.95 | 1.92–1.98 |
| 90° turn at d 1 mm: angle of the bristles from trailing after 1 / 2 / 4 / 7 / 12 mm (°) | LIN20 Fig. 18 (fig.): pen 1 ≈75 / 52 / 29 / 12 / 0, pen 2 37 / 22 / ≈0 | 65 / 58 / 47 / 38 / 32 | 64 / 43 / 18 / 4.7 / 0.5 | as Phase 4 |
| 90° turn: travel until the bristles stay within 10° of their final direction at d 1, 2, 4, 8, 12 mm (mm) | grows with the lag (KAR24 tractrix: 10° after 2.43 r) | 5.75 at every depth | 5.25, 6.75, 9.50, 14.75, 18.50 | as Phase 4 |
| Final bristle angle from trailing on leg 2, d 4 / 8 mm (°) | 0 (LIN20, KAR24) | 30.0 / 30.0 | 0.06 / 1.06 | as Phase 4 |
| 90° corner, d 8 mm: outermost ink inside the outer mitre / W, plain / 0.3 s hold / 提-转-按 / 2 mm back-move | BCSS 横折 0.58 [0.36, 0.86] | 0.20 / 0.20 / 0.20 / 0.20 | 0.70 / 0.51 / −0.12 / 0.68 | 0.70 / 0.58 / −0.07 / 0.69 |
| 90° corner, d 8 mm: shoulder above the 横 top edge / W, same order | BCSS 0.06 | 0.00 / 0.00 / 0.00 / 0.26 | 0.10 / 0.24 / 0.46 / 0.10 | 0.01 / 0.16 / 1.06 / 0.04 |
| Contact-path corner (35° arcs), 90° at d 4 / 8 mm and 150° at d 4 / 8 mm: shoulder before the corner / W | BCSS 横折 0.06; glyph targets 0.08 | 0.00 / 0.00 / 0.00 / 0.10 | 0.55 / 0.56 / 0.55 / 0.28 | 0.41 / 0.41 / 0.39 / 0.21 |
| Same: outer cut / W | BCSS 横折 0.58 | 0.20 / 0.20 / 1.41 / 0.71 | −0.04 / −0.04 / 0.89 / 0.45 | 0.05 / 0.06 / 1.02 / 0.51 |
| Same: largest inscribed disc within W of the bend / W | BCSS hooks 1.13 [1.04, 1.20]; constant width 1.17 (90°), 1.59 (150°) | 1.33 / 1.23 / 1.51 / 0.98 | 1.47 / 1.49 / 1.75 / 0.93 | 1.29 / 1.30 / 1.51 / 0.79 |
| Same: largest belly during the arc / steady belly | hook bends do not swell (BCSS) | 1 | 1.33 / 1.42 / 1.50 / 1.75 | 1.02 / 1.02 / 1.04 / 1.04 |
| Same: ink outside the round constant-width corner on the outer side (mm²) | — | 0 | 9.0 / 40.5 / 14.0 / 3.8 | 3.9 / 16.5 / 6.8 / 0 |
| Reversal at d 8 mm (primed), e 1 / 2 / 4 mm: contact travel during the back-move (mm) | contact holds (KAR24) | 1.00 / 2.00 / 4.00 | 0 / 0 / 0 | 0 / 0 / 0 |
| Same: largest head belly / steady belly | blends towards the pressed footprint (KAR24) | 1.00 | 1.14 / 1.18 / 1.34 | 1.09 / 1.12 / 1.23 |
| Same, e 0 / 1 / 2 / 4 mm: ink beyond the band edge, larger side / one-sided part (mm) | no sideways knob (KAR24) | 0.40 / 0.40, 2.05 / 2.05, 3.30 / 3.30, 4.45 / 4.45 | 0.05 / 0, 0.55 / 0, 0.70 / 0, 1.35 / 0 | 0 / 0, 0.35 / 0, 0.45 / 0, 0.90 / 0 |
| Same from the reset deflection (150°), e 0 / 1 / 2 / 4 mm | evidence doc, kinematic: 2.1 / 3.3 / 4.4 at e 1 / 2 / 4 | as primed | 3.35 / 3.85, 4.00 / 4.55, 4.80 / 5.50, 6.70 / 7.65 | 3.10 / 3.60, 3.40 / 3.95, 3.50 / 4.20, 3.70 / 4.65 |
| Same (primed): head width / W, e 0 / 1 / 2 / 4 mm | BCSS 横 head 1.04 [0.92, 1.16] | 1.01 / 1.04 / 1.14 / 1.47 | 1.01 / 1.14 / 1.18 / 1.34 | 1.00 / 1.09 / 1.11 / 1.23 |
| Back-move past the held contact (primed), returning to H / 0.5 / 1 / 2 mm beside H: one-sided part at d 8 mm (e 8 mm); at d 2 mm (e 4 mm) (mm) | no sideways knob | 4.80 / 4.45 / 4.15 / 3.40; 1.10 / 0.60 / 0.15 / 0.85 | 0 / 2.35 / 3.35 / 5.25; 0 / 1.70 / 2.35 / 3.55 | 0 / 0.95 / 1.90 / 3.75; 0 / 0.90 / 1.45 / 2.95 |
| Held press at a stroke end, d 8 mm: end blob / W after 0 / 0.1 / 0.2 / 0.3 / 0.45 / 0.6 s | IJCAI18 1.31–1.39 at 0.28–0.32 s, 1.90–1.95 at 0.54–0.56 s; BCSS 横 tail 1.27 [1.10, 1.46] | 1.00 for every hold | 1.00 / 1.16 / 1.34 / 1.50 / 1.75 / 2.00 | 1.00 / 1.11 / 1.23 / 1.34 / 1.50 / 1.66 (the same at d 4 mm) |
| Deflection change across a lift: rise in place; 出锋 (°) | deflection persists (KAR24) | 14.9; 15.0 | 0; 0 | 0; 0 |
| 出锋 at d 8 mm, lift ramp 0 / 2 / 5 / 10 / 20 mm: ink end minus the handle's lift point (mm) | the tip trails: the ink ends behind the lifting handle | +4.00 / +4.00 / +1.32 / +0.80 / +0.40 | −1.55 / −2.30 / −1.78 / −1.65 / −1.60 | as Phase 4 |
| Same: taper length / W | BCSS 撇 tail 1.89 [1.63, 2.27]; 悬针 1.5–2 (IJCAI18) | 0.32 / 0.32 / 0.40 / 0.92 / 2.09 | 0.42 / 0.32 / 0.80 / 1.40 / 2.60 | as Phase 4 |
| 回锋 at d 8 mm, back 2 / 4 / 8 / 16 mm while rising; 0.3 s hold then back 8 mm: ink outside the plain rise (mm²) | back-moves of 0.15–2 W at 横 ends with the hair on the paper (IJCAI18) | 0 / 0 / 0.80 / 4.83; 0.80 | 0 / 0 / 0.82 / 1.14; 42.4 | 0 / 0 / 0 / 0; 24.7 |
| Same: end blob / W (plain rise first) | BCSS 横 tail 1.27 [1.10, 1.46] | 1.00; 1.00 / 1.00 / 1.07 / 1.25; 1.07 | 1.00; 1.00 / 1.00 / 1.03 / 1.03; 1.50 | 1.00; 1.00 / 1.00 / 1.00 / 1.00; 1.34 |
| Dwell of 0.3 s mid-stroke at d 8 mm: widest chord / W; ink added (mm²) | pressed footprints are wider (ZIN23, LIN20) | 1.00; 0 | 1.50; 24.6 | 1.34; 14.4 |

Each mechanism alone, added to the Phase 4 parameters (the calibrated column also has k_tip 0.9 and press_time 0.9 s):

| Probe value | Phase 4 | + tip_growth 1 | + tip_compression 1 | + release 1.75 mm + 1.58 d | + swing_growth 0 | all four | calibrated |
|---|---|---|---|---|---|---|---|
| Static length / width, d 8 mm, held 0.6 s; plunge | 1.03; 1.03 | 1.56; 1.56 | 1.03; 1.00 | 1.03; 1.03 | 1.03; 1.03 | 1.56; 1.00 | 1.40; 1.00 |
| Back-move past the held contact, 0.5 / 1 / 2 mm beside, d 8 mm: one-sided part (mm) | 2.35 / 3.35 / 5.25 | 6.60 / 7.60 / 9.50 | 0.95 / 1.90 / 3.75 | 2.35 / 3.35 / 5.25 | 2.65 / 3.90 / 6.20 | 0.95 / 1.90 / 3.70 | 0.95 / 1.90 / 3.75 |
| Reversal from the reset deflection, e 2 / 4 mm, d 8 mm: one-sided part (mm) | 5.50 / 7.65 | 6.05 / 9.05 | 4.50 / 5.35 | 5.50 / 7.65 | 5.50 / 7.65 | 4.65 / 5.30 | 4.20 / 4.65 |
| Width settles after a 1 s press, d 1 / 2 / 3 / 8 mm (mm) | 4.75 at every depth | 4.75 | 4.75 | 3.00 / 4.50 / 6.00 / 13.50 | 4.75 | 3.00 / 4.50 / 6.00 / 13.50 | 3.00 / 4.50 / 6.00 / 13.50 |
| Contact-path arc, 90° d 8 / 150° d 4: belly during the arc / steady | 1.42 / 1.50 | 1.42 / 1.50 | 1.42 / 1.50 | 1.42 / 1.50 | 1.03 / 1.05 | 1.03 / 1.05 | 1.02 / 1.04 |
| Same: shoulder / W | 0.56 / 0.55 | 0.99 / 0.86 | 0.56 / 0.54 | 0.56 / 0.55 | 0.56 / 0.55 | 0.59 / 0.56 | 0.41 / 0.39 |
| Same: bend inscribed disc / W | 1.49 / 1.75 | 1.62 / 1.89 | 1.48 / 1.73 | 1.53 / 1.75 | 1.39 / 1.52 | 1.39 / 1.53 | 1.30 / 1.51 |
| Same, 90° d 8: outer-side ink outside the round corner (mm²) | 40.5 | 68.3 | 40.0 | 41.2 | 25.9 | 27.3 | 16.5 |
| 90° corner, d 8 mm, 提-转-按: shoulder / W | 0.46 | 1.49 | 0.44 | 0.46 | 0.46 | 1.46 | 1.06 |
| 回锋, back 16 mm while rising: ink outside the plain rise (px, 400 px = 1 mm²) | 456 | 3,290 | 348 | 456 | 456 | 786 | 0 |

- The pressed footprint stays a teardrop: with tip_growth 1 the tip grows with the belly and the static length /
  width stays at the dragged value (1.40 calibrated; 1.03 after 0.6 s without). A plunge from 0.5 mm stays round
  (1.00): the contact touched down at the lag of 0.5 mm, the lag grows with the depth while the handle stands, and
  q / r falls to 0.29 at 8 mm, so compression folds the tip ("a big blob" for a straight-down press, ZIN23).
- Compression removes the swing of the tip round a contact the handle passes over or beside: the one-sided ink of a
  back-move returning 0.5 mm beside the held contact falls from 2.35 to 0.95 mm at d 8 mm and from 1.70 to 0.90 mm
  at d 2 mm. The remainder grows with the offset: a contact displaced sideways by the offset is pursued back towards
  the handle's line, and the tip follows the pursuit.
- The contact-path corner arcs hold the handle at the lag (the arc rows on the circle of radius r, their sub-steps on
  chords, at q / r ≥ 0.976 in these cases), so compression does not act there (shoulder 0.56 → 0.56 W). swing_growth 0
  removes the press growth of the arc rows (belly 1.42 → 1.03 at 90°, d 8 mm) and lowers the bend disc (1.49 → 1.39).
  The remaining shoulder and outer-side ink come from the bristle tip, which turns with the handle and sweeps the sector
  of radius R about the planted contact; it scales with k_tip (0.56–0.59 W at 1.06, 0.41 W at 0.9) and grows with
  tip_growth wherever the press level is above 0 during the sweep (提-转-按: 0.46 → 1.06–1.49 W).
- The settling travel grows with depth as LIN20's: 3.0 / 4.5 / 6.0 mm at d 1 / 2 / 3 mm against 3 / 5 / 6 mm, and
  13.5 mm at d 8 mm (extrapolated: LIN20 measured z 1–3 mm on brush pens).
- The calibrated press growth (1.11 W per s) puts the end blob at 1.34 W after 0.3 s (video 1.31–1.39 W after
  0.28–0.32 s) and 1.66 W after 0.6 s (video 1.90–1.95 W after 0.54–0.56 s). The 回锋 back-moves while rising no
  longer add ink: compression folds the tip as the handle moves back over the contact.
- The static ink lies further behind the handle axis at shallow depth than before (−1.04 mm at d 2 mm after 0.6 s,
  LIN20 0.3–2.0 mm ahead): the slower growth leaves the belly smaller round the contact placed at the full lag.

Trail direction and twist (calibrated model; the Phase 4 parameters give the same values, the lag being unchanged;
the kinematic model's values are in `summary.md`):

| Behaviour | Evidence | Measured |
|---|---|---|
| Steady trail inward of −motion on a handle circle of radius 10 / 20 / 40 mm, d 2 mm (°) | pursuit: asin(r / ρ) = 15.7 / 7.8 / 3.9 (r 2.7 mm) | 16.4 / 8.1 / 4.1 |
| Same, d 8 mm | asin(r / ρ) = 39.1 / 18.4 / 9.1 (r 6.3 mm) | 39.9 / 18.7 / 9.2 |
| After a lift, second stroke at 90° to the first: angle from trailing after 0 / 2 / 4 / 7 / 12 mm, d 2 mm; d 8 mm (°) | deflection persists (KAR24), then the pursuit | 90 / 51 / 27 / 9.3 / 1.6; 90 / 72 / 56 / 37 / 17 (tractrix after 4 mm: 25.6; 56.1) |
| After a lift, second stroke reversed (180°) | — | the handle runs into the bristles, passes the held contact and flips the trail once it has travelled the lag: 0° after 4 mm at d 2 mm, still 179° at d 8 mm |
| Twist at rest, yaw step 15 / 45 / 90° at d 2 and 8 mm: turn of the deflection and of the contact about the handle (°) | LO06: footprint turned with a 30° twist | 15 / 45 / 90 |
| Twist during travel, yaw step 45° over one 2 mm row: angle from trailing after 0 / 2 / 4 / 7 / 12 mm, d 2 mm; d 8 mm (°) | twist decay not measured | 31 / 16 / 7.7 / 2.7 / 0.5; 38 / 28 / 21 / 13 / 6.1 (tractrix after 4 mm from the first value: 7.3; 20.8) |
| Same, yaw steps 15 / 45 / 90°: travel until within 10° of trailing, d 2 mm; d 8 mm (mm) | — | 0 / 3.25 / 5.50; 1.50 / 8.75 / 14.00 |
| Same: ink beyond the steady band, d 2 mm; d 8 mm (mm) | — | 0.50 / 1.40 / 3.05; 1.40 / 4.05 / 9.15 |
| 90° corner (handle path), d 8 mm: plain / 0.2 s hold / handle twisted by the turn (−90°) over 4 rows standing at the corner / over the first 4 rows of leg 2: outer cut / W; shoulder / W | GUO25 折笔: self-rotation equal to the turn (assumption); BCSS 0.58; 0.06 | 0.69 / 0.63 / −0.63 / −0.15; 0.00 / 0.11 / 1.38 / 0.59 |
| Contact-path 90° arc, d 8 mm, with the yaw turned by −90° over the arc rows (orbit plus self-rotation): shoulder / W, outer cut / W, contact off the path (mm), without / with the twist | GUO25: the tip stays planted | 0.41 / 0.59, 0.06 / −0.63, 0 / 5.99 |
| Yaw of 90° in the air before a touch-down: deflection turn (°) | the bunch turns with the handle | 90 |

- The steady trail on a circle lies 0.2–0.9° above asin(r / ρ).
- The deflection is kept across a lift without decay, and the second stroke re-aligns on the tractrix of its lag.
- A twist turns the planted contact and the trail with it; the pursuit then relaxes the trail towards trailing as a
  tractrix of the lag (2.5–14 mm to within 10° for 15–90° steps). The twisted contact moves sideways by up to
  r sin(twist), painting ink up to 9 mm beyond the band at d 8 mm for 90°.
- Twisting by the turn angle at a corner does not plant the tip in this model: the twist rotates the contact about
  the handle axis, so at a standing corner it swings the contact across the outer corner (shoulder 1.38 W), and with
  the contact path's orbit (which already keeps the contact planted) it moves the contact off the path by about the
  lag (5.99 mm at d 8 mm).

Sensitivity of the calibrated configuration (`sweep.csv`, 36 variants; one parameter changed, the others as
configured):

| Varied | Reversal e 2 / 4 mm: head belly / steady | Reversal: contact travel; one-sided part (mm) | End blob / W after 0.3 / 0.6 s | 90° corner: outer cut / W; re-alignment (mm); angle after 4 mm (°) |
|---|---|---|---|---|
| `k_lag` 0.3 | 1.12 / 1.23 | 0; 0 | 1.34 / 1.66 | 0.51; 9.50; 40.0 |
| `k_lag` 0.6 (configured) | 1.12 / 1.23 | 0; 0 | 1.34 / 1.66 | 0.70; 14.75; 56.0 |
| `k_lag` 0.9 | 1.12 / 1.23 | 0; 0 | 1.34 / 1.66 | 0.88; 18.50; 64.3 |
| `press_ratio` 1.5 | 1.06 / 1.11 | 0; 0 | 1.16 / 1.34 | 0.70; 14.75; 56.0 |
| `press_ratio` 3.0 | 1.24 / 1.46 | 0; 0 | 1.66 / 2.33 | 0.70; 14.75; 56.0 |
| `press_time` 0.6 s | 1.18 / 1.34 | 0; 0 | 1.50 / 2.00 | 0.70; 14.75; 56.0 |
| `press_time` 1.2 s | 1.09 / 1.17 | 0; 0 | 1.25 / 1.50 | 0.70; 14.75; 56.0 |

`k_lag` sets the corner and re-alignment and nothing in the reversal or the end hold, since the back-moves stay
within the lag and the press grows with time, not with travel; `press_ratio` and `press_time` set the reversal head
and the end blob and nothing at the plain corner. The end-blob reading is the widest chord within 1.5 W of the ink
end, so a blob of radius 1.5 W reads below 3.

## Paper raster and texture

- `PaperRaster(centre, size, px_per_m)` (`ur3_draw/brush/paper_raster.py`): uint8 mask, 0 paper, 255 ink. Rows run
  along world +x and columns along world +y, and the raster covers the paper exactly. `stamp(polygon)` inks every
  pixel whose centre lies inside a convex polygon, by a scan-line fill of the rows the polygon spans. Each stamp at
  4 px/mm takes about 27 µs. A disc of radius 5 mm inks 1,264 px, against an area of 1,256.6 px.
- Texture mapping on the paper box (MuJoCo 3.17, `texuniform` false, `texrepeat` 1 × 1): the texture is stretched
  once over each face. On the top face texture columns run along world +x and texture rows along world −y. Probe:
  markers written at texels (row 0, col 0), (row 0, col W−1) and (row H−1, col 0) of a 297 × 210 texture render at
  paper-relative (−138.8, +95.3), (+138.8, +95.3) and (−138.8, −95.3) mm. The texel centres are at (∓138.5, ±95.0)
  mm (`runs/brush/runtime/probes/tex_probe.txt`).
- Texture size: `paper_texture_size` takes the power of two nearest to the raster's pixel count per side (log scale):
  1188 × 840 px → 1024 × 1024 texels. Each texel shows the raster pixel under its centre. With a texture of the
  raster's own size (1188 × 840), the minified ink in `cam_high` is offset by a mean of (+0.50, −0.71) px (row, column)
  at 640 × 360. With 1024 × 1024 or 2048 × 2048 texels the offset is at most 0.08 px. Disc geoms at the same points,
  rendered without a texture, are offset by 0.01 px, so the camera projection is exact
  (`runs/brush/runtime/probes/offset_probe.txt`). Mipmap levels of a texture with an odd side are a hypothesis for the
  shift; it is not verified.

## Runtime

- `InkModel` (`ur3_draw/runtime/ink_model.py`): `reset() → InkChange`, `update(tip_world, tip_yaw) → InkChange`,
  `count()`, `coverage(pressed_targets_xy)`, `record() → InkRecord`. `InkChange.kinematics` asks for `mj_kinematics`;
  `InkChange.texture_id` asks for `CameraRenderer.upload_texture`. `UR3DrawingEnv` and `EpisodeRunner` take an
  `InkModel`. `InkPool` (pen) implements it with its previous behaviour.
- `BrushInk(model, texture_id, tuft_geom_id, canvas, frame, config)`, per `update(tip_world, tip_yaw, tip_lean,
  tip_lean_azimuth)` with the post-step tip, its yaw ψ and its lean β towards φ (`UR3DrawingEnv`: in an episode
  without a commanded lean `tool_yaw`, the tip site's yaw in (−π, π], and lean 0; in a leaned episode the twist, lean
  and azimuth of `tool_orientation`; `PlanInkReplay`: pen_yaw + `BrushPlan.yaw` and lean 0, the defaults):
  1. 8 sub-steps from the previous step's tip (one for the first update after `reset`). The tip xy is interpolated.
     The depth is interpolated while pressed at both ends; otherwise the sub-steps before the last have depth 0 and
     the last has the step's depth. The yaw is interpolated over the change wrapped to [−π, π]:
     ψ_prev + a · remainder(ψ − ψ_prev, 2π), a = k / 8. The lean is interpolated as the vector β (cos φ, sin φ), so a
     lean through vertical has no azimuth jump and a vertical tool at both ends stays exactly vertical.
  2. Per sub-step the footprint model's `set_yaw` (the first call after `reset` sets the model's reference),
     `set_lean` and `advance` (`build_footprint_model(config, INK_SUBSTEP_DT)`, section Footprint model); each
     footprint is stamped into the `PaperRaster`.
  3. The texels over the stamped bounding box are written into `model.tex_data`; `texture_id` is returned.
  4. Tuft visual from the step's depth d (clipped to `max_depth`) along the axis, a = d / cos β: the visible length is
     L − a and the radius grows by √(L / (L − a)) (constant ellipsoid volume). The centre moves a / 2 towards the
     ferrule, so the tuft ends at the paper top. The geom's `geom_size` and `geom_pos` change and `kinematics` is
     returned.
  5. Recorded: press depth after the step (0 in the air), the last footprint's bristle direction ((0, 0) in the air),
     its belly radius (0 in the air) and ψ as given.
  `count()` counts the updates that stamped a footprint. `footprint()` is the footprint of the latest update's last
  sub-step (None after `reset` and in the air). `coverage` is the share of points on inked raster pixels.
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
| `arrays/yaw` | (T,) float64 | rad, the tool yaw after each step as given to the ink (`UR3DrawingEnv.tool_yaw`; in a leaned episode the twist of `UR3DrawingEnv.tool_orientation`) |
| `arrays/lean_planned`, `arrays/lean_azimuth_planned` | (T,) float64 | rad, leaned episodes only: the commanded lean and azimuth of each row (`EpisodeRunner.run`) |
| `arrays/lean`, `arrays/lean_azimuth` | (T,) float64 | rad, leaned episodes only: the lean and azimuth after each step as given to the ink (`UR3DrawingEnv.tool_orientation`; 0 on rows of segments before the first leaned one) |
| `obs/ink_count` | (T,) int32 | inking updates before row t |

An episode is leaned when a row has a non-zero commanded lean; the other episodes carry no lean arrays and are
written as before the lean existed.

The canonical file's robot is `ur3_ag105145_brush` and its `generation` attribute is
`{"tool": "brush", "brush": <brush record>}` (`UR3CanonicalOutput.brush_record`: the `BrushConfig` fields, `dragged`
only when set). Pen files keep robot `ur3_ag105145_pen` and generation `{}`.
`scripts/generate_ur3.py --tool brush` writes such files.

## Interfaces

```python
# ur3_draw/config/brush_config.py
BrushConfig(tip_offset, handle_diameter, tuft_length, tuft_diameter, k_radius, k_tail, turn_length, tip_set_bias,
            tip_set_angle_deg, max_depth, ink_rgb, paper_px_per_m, dragged: DraggedFootprintConfig | None = None)
    @staticmethod
    def load(path: Path) -> "BrushConfig": ...
    def record(self) -> dict[str, object]: ...  # without dragged when None; dragged as DraggedFootprintConfig.record
    def save(self, path: Path) -> None: ...  # writes record()

# ur3_draw/config/dragged_footprint_config.py
DraggedFootprintConfig(k_width, lag_touch, k_lag, k_tip, press_ratio, press_time, release_length, init_angle_deg,
                       tip_growth=0.0, tip_compression=0.0, k_release=0.0, swing_growth=1.0, twist_gain=1.0,
                       lean_footprint: LeanFootprintConfig | None = None)
    def release_at(self, depth: float) -> float: ...  # release_length + k_release * depth
    def record(self) -> dict[str, object]: ...  # the fields, without lean_footprint when None
    @staticmethod  # the 8 REQUIRED_KEYS and any OPTIONAL_KEYS
    def from_record(record: dict[str, object]) -> "DraggedFootprintConfig": ...

# ur3_draw/config/lean_footprint_config.py
LeanFootprintConfig(tip_gain, width_gain, section)  # per rad, per rad, [0, 1]
    @staticmethod
    def from_record(record: dict[str, object]) -> "LeanFootprintConfig": ...  # exactly the 3 REQUIRED_KEYS

# ur3_draw/brush/footprint_protocol.py
BrushFootprint(centre_xy, radius, tip_xy, bristle_dir, polygon_xy, handle_xy)
class FootprintModel(Protocol):
    def reset(self) -> None: ...
    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None: ...  # None when depth <= 0
    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float: ...
    def set_yaw(self, yaw: float) -> None: ...  # absolute handle yaw about world z (rad); kinematic model: no-op
    def set_lean(self, lean: float, lean_azimuth: float) -> None: ...  # rad, [0, pi / 2); kinematic model: no-op

# ur3_draw/brush/footprint_model.py
class BrushFootprintModel(FootprintModel):
    def __init__(self, config: BrushConfig) -> None: ...

# ur3_draw/brush/dragged_footprint.py
class DraggedFootprintModel(FootprintModel):
    def __init__(self, config: DraggedFootprintConfig, max_depth: float, substep_dt: float,
                 ferrule_length: float) -> None: ...

# ur3_draw/brush/lean_section.py
SectionShape(along, across, offset)  # per upright belly radius
    @staticmethod
    def of(lean: float, k: float) -> "SectionShape": ...  # cone of half-angle atan(k) leaned by lean (rad)
class SectionOutline:
    @staticmethod
    def polygon(contact: np.ndarray, radius: float, lean_dir: np.ndarray, shape: SectionShape, tip: np.ndarray,
                vertices: int) -> np.ndarray: ...  # (K, 2) hull of the section and the tip, counter-clockwise

# ur3_draw/brush/footprint_factory.py
def build_footprint_model(config: BrushConfig, substep_dt: float) -> FootprintModel: ...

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
INK_SUBSTEPS: int = 8  # footprint updates per control step
INK_SUBSTEP_DT: float  # 1 / (CONTROL_FREQ * INK_SUBSTEPS) s, the substep_dt of the footprint model
class BrushInk:  # InkModel
    def __init__(self, model: mujoco.MjModel, texture_id: int, tuft_geom_id: int, canvas: CanvasConfig,
                 frame: PainterFrame, config: BrushConfig) -> None: ...  # build_footprint_model(config, INK_SUBSTEP_DT)
    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange: ...  # tip (3,) m, yaw rad about world z, lean, azimuth rad
    def footprint(self) -> BrushFootprint | None: ...  # last sub-step's footprint of the latest update
```

`SheetSpecBuilder`, `DrawingScene`, `CameraRenderer`, `InkModel`, `InkPool`, `UR3DrawingEnv`, `EpisodeRunner` and
`UR3CanonicalOutput` are listed in `docs/ur3_generator.md`.

State ownership: `BrushFootprintModel` owns the bristle direction and the last tip xy. `DraggedFootprintModel` owns
the contact, the deflection, the press level, the last pressed anchor, the handle yaw, the lean and the leaned
footprint's section shape of that lean. `build_footprint_model`
alone maps a `BrushConfig` to a model. `PaperRaster` owns the mask.
`BrushInk` owns its footprint model, the paper texture's `model.tex_data`, the tuft's `geom_size` and `geom_pos`, the
previous update's lean and the step records (depth, bristle direction, belly radius, yaw).

## Measurements

Measured on 2026-11-20 with MuJoCo 3.17.0 (`.venv`), EGL on the RTX 5090. Two other phases of this project and
another user's jobs ran beside the measurements: load average 11–12 on 32 threads, 4.3–7.6 GB of the device in use,
GPU utilisation 31–100 %. Raw output: `runs/brush/runtime/` (`footprint*.{json,csv}`, `texture.json`,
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

Frames (`runs/brush/runtime/frames/`): `brush_{lines,circle}_{cam_high,wrist}.png` (rows 0, T/4, T/2, 3T/4, T − 1),
`brush_*_paper_top_down.png` (final paper, arms hidden), `brush_*_paper_mask.png`, and the pen strips
`pen_*_{cam_high,wrist}.png`. The ink appears in both cameras as the strokes are drawn.

### Generator with the brush on pen sequences

`generate_ur3.py svg --limit 3 --tool brush --hold-check` (`runs/brush/runtime/brush_svg_obs/`) writes a valid
canonical file: 3 episodes, 4,808 steps, `validate_file` passes, with the brush arrays above. The SVG targets lie on
the paper top, so the press depth stays at most 0.01 mm. 112, 406 and 479 steps are pressed, but no raster pixel is
inked (coverage 0). Brush episodes need planned depths below the paper.

- The hold check gives the pen scene's values: joint errors 7.7e−14 (left) and 6.3e−14 rad (right), tip
  displacement 2.6e−14 m.
- One worker: 541 steps/s in the episode loop and 432 MiB of GPU memory. The pen baseline run of the same three SVGs
  gave 370 steps/s and 426 MiB; its pool held 2,332 dots, at different machine load.

### Handle lean

Measured on 2026-11-24 with `configs/brush_dragged.json` (raw output `runs/brush/tilt/`, scripts in its `scripts/`).

Lean 0 against master (`49a23c2`, a `git archive` copy run beside the lean code; `lean0/`):

| Run | Compared | Result |
|---|---|---|
| `probe_footprint.py --sweep`, `brush.json` and `brush_dragged.json` | `measurements.csv`, `sweep.csv`, `summary.md`, 42 PNGs | byte-equal |
| `write_glyphs.py --replay-only`: 永我心天风大 × LXGW WenKai, `makemeahanzi` × 7 / 15 cm, dragged, direction, `ends`, contact path (24 episodes); LXGW WenKai 7 cm, kinematic, naive, `none` (6) | `samples.npz`, `ends.npz`, `failures.json`; `episodes.jsonl` | byte-equal; equal except the timing fields |
| `write_glyphs.py` on the arm: 永 (LXGW WenKai, 7 cm, dragged, direction, `ends`, contact path, 527 rows); 永我 (kinematic, naive, `none`, 1,072 rows) | canonical files: every dataset (camera images included) and every attribute; `samples.npz`, `rows.npz`, `ends.npz` | 20 and 40 datasets, 0 differences; byte-equal |
| `write_sketches.py --replay-only` still_life_012 (pencil) | replay and target PNGs; `episodes.jsonl` | byte-equal; equal except the timing fields |
| `check_brush.py episodes` (pen and brush episodes through `TimedInk`) | 12 frames; `episodes.json` | byte-equal; equal except its 128 timing and device-memory fields |

On the arm the executed tool leans by up to 0.056° on the pressed rows of a vertical command (the probe below at lean
0); an episode without a commanded lean gives the ink lean 0, not this executed tilt.

Probe (`probe_lean.py`): straight strokes of 60 mm at 2 mm per row through the canvas centre, 横 along painter +y
(the writer's right) and 竖 along painter +x (down the page), primed by a 40 mm stroke of the same heading, plunged at
1 mm per row and held 2 rows; lean 0 / 10 / 20 / 30° along the stroke (the top leaning forward), against it, across
it (竖: to the writer's right; 横: down the page) and to the writer's lower right (φ 45°, the posture of the IJCAI18
videos); d 8 and 4 mm (W = d). Steady values over 30–50 mm of travel; δ is the trail deviation of
`docs/brush_reference_evidence.md` (signed from −m, counter-clockwise in the writer's frame: a 竖 tip to the writer's
left positive, a 横 tip up the page negative), "side" offsets carry δ's sign. Ink alone (ideal tracking, `probe/ink/`),
竖, d 8 / 4 mm:

| Lean (°) | Azimuth | δ steady (°) | atan2(o⊥, r + o∥) (°) | δ at entry (°) | contact − ferrule: behind (mm) | side (mm) | side / W | contact − tip site: side (mm) | width / W |
|---|---|---|---|---|---|---|---|---|---|
| 0 | — | 0.0 / 0.0 | 0.0 / 0.0 | +0.1 / 0.0 | 6.30 / 3.90 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 10 | along | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 10.10 / 8.40 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 10 | against | 0.0 / 180 | 0.0 / 180 | 180 / 180 | 2.50 / −0.60 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 10 | across | +31.2 / +49.1 | +31.1 / +49.1 | +82.9 / +83.0 | 6.30 / 3.90 | +3.82 / +4.50 | +0.48 / +1.13 | −1.39 / −0.70 | 1.02 / 1.24 |
| 10 | lower right | +16.7 / +24.2 | +16.6 / +24.2 | +40.2 / +40.6 | 8.99 / 7.08 | +2.70 / +3.19 | +0.34 / +0.80 | −0.99 / −0.50 | 1.02 / 1.04 |
| 20 | along | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 13.65 / 12.70 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 20 | against | 180 / 180 | 180 / 180 | 180 / 180 | −1.05 / −4.90 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 20 | across | +49.5 / +66.1 | +49.4 / +66.1 | +88.0 / +87.9 | 6.30 / 3.90 | +7.38 / +8.81 | +0.92 / +2.20 | −2.88 / −1.45 | 1.20 / 1.34 |
| 20 | lower right | +24.4 / +31.6 | +24.3 / +31.6 | +43.0 / +43.3 | 11.50 / 10.13 | +5.21 / +6.23 | +0.65 / +1.56 | −2.04 / −1.03 | 1.02 / 1.04 |
| 30 | along | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 16.68 / 16.59 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 30 | against | 180 / 180 | 180 / 180 | 180 / 180 | −4.08 / −8.79 | 0 / 0 | 0 / 0 | 0 / 0 | 1.02 / 1.04 |
| 30 | across | +58.8 / +72.9 | +58.7 / +72.9 | +89.3 / +89.0 | 6.30 / 3.90 | +10.42 / +12.69 | +1.30 / +3.17 | −4.58 / −2.31 | 1.27 / 1.36 |
| 30 | lower right | +28.3 / +34.9 | +28.3 / +34.9 | +43.9 / +44.0 | 13.64 / 12.87 | +7.36 / +8.97 | +0.92 / +2.24 | −3.25 / −1.63 | 1.02 / 1.10 |

- 横 gives the same values with δ and the side offsets of the opposite sign (largest difference 0.1); the model has no
  preferred direction besides the lean.
- The steady deviation is the pursuit of the anchor seen from the ferrule: δ equals atan2(o⊥, r + o∥) within 0.1°, and
  falls with depth as r grows (across 20°: 66° at 4 mm, 49° at 8 mm). The contact itself trails the anchor along −m:
  against the tip-site path it lies d tan β towards the lean (side −1.39 / −2.88 / −4.58 mm at d 8 mm), and the ink
  band's centre moves with it (−1.45 / −2.20 / −3.45 mm).
- Across the stroke the tip turns away from the lean and the band widens where the tip's sideways reach exceeds the
  belly (k_tip d |sin δ| > k_width d): 1.20–1.36 W from 20° on, 1.24 W at 10° and 4 mm; along, against and lower right
  the width stays within 0.08 W of the vertical handle's.
- At touch-down the deflection turns to −t: δ at entry 83–89° across, 40–44° to the lower right (the tip points away
  from the lean before travel; evidence: 竖 entry tips +45 to +58° at touch-down, +6 to +24° once pressed; 横 entry
  tips −13 to −31°).
- Against the motion the contact runs ahead of the ferrule once k_o tan β exceeds the lag (10° at 4 mm, 20° at 8 mm):
  u flips forward (δ 180°) and the tip leads the contact; the heads turn round and the tails pointed
  (`probe/ink/strokes_d8.png`).
- Evidence (the 十 竖, contact about 1 W to the writer's left of the ferrule at a sideways lean of 20–26°): across 20°
  at 8 mm gives 0.92 W, 30° 1.30 W; the lower-right lean of 30° (sideways part 22°) 0.92 W. At 4 mm the ferrule stands
  higher over a narrower stroke: 2.20 W at 20°.

On the arm (`probe/arm/`, the same cases through `EpisodeRunner` with constant lean arrays, one row per segment to read
the footprint; 13.6 s for 52 episodes on the GPU): 46 of 52 cases converge on every row and reproduce the ink-alone
values within 0.42° (δ), 0.03 mm (contact offsets), 0.06 W (width) and 0.13 mm (band centre); δ at entry within 2.8°.
Their pen-down tip error is 2.71–3.09 mm (vertical: 2.71–2.99 mm), the executed lean is within 0.05° of the command
and its azimuth within 0.31° on the pressed rows; no contacts. The 6 others are the poses outside the reachable set
(`docs/ur3_kinematics.md` → Reachability with lean): 30° with φ 0° (竖 along: 39–42 rows not converged, the elbow
straightened to 0° bend; 横 across: 7 rows at the lift height, elbow bend 0°) and with φ 180° (竖 against: 71–79 rows,
tip error 97–103 mm, the arm does not reach the paper).

Constant lean through `write_glyphs.py` (`cli/`: 永我心天风大, LXGW WenKai, 7 cm, dragged, direction, `ends`, contact
path, lean to the lower right, φ 45°), and the ink alone with the plans' tips (`replay_lean.py`, `probe/replay_lean.md`):

| Lean (°) | Arm IoU, mean (per glyph) | Arm tip error, pen-down mean (mm) | Ink alone, tips at the plan | Ink alone, anchor on the plan (tips moved by −t d tan β) |
|---|---|---|---|---|
| 0 | 0.877 (0.831–0.915) | 1.73 | 0.913 | — |
| 10 | 0.818 (0.810–0.823) | 1.73 | 0.821 | 0.902 |
| 20 | 0.704 (0.681–0.735) | 1.73 | 0.698 | 0.887 |
| 30 | — | — | 0.566 | 0.879 |

The plans place the tip site; leaned, the ink lands d tan β towards the lean, which costs most of the IoU. Moving each
pressed tip by −t d tan β (the axis meeting the paper on the plan) recovers 0.902 / 0.887 / 0.879; the rest is the
deflection taken from the ferrule. The leaned arm runs have no IK failures or contacts (min elbow bend 49.5° at 20°),
`arrays/lean` stays within 19.965–20.025° and its azimuth within 44.91–45.11°, the twist within 0.023° of
`yaw_planned`, and `brush_episode_video.py` rebuilds the 20° 永 from the stored tips, yaw and lean with 0 differing px.

### Leaned footprint

Measured on 2026-11-24 with `configs/brush_dragged.json` (option off) and `configs/brush_dragged_lean.json` (option
on). Variants in `runs/brush/lean_footprint/configs/` isolate the mechanisms: `lean_no_width` (width_gain 0),
`lean_tip_only` (tip_gain only) and `lean_section_only` (section only). Raw output in `runs/brush/lean_footprint/`:
`probe/` (`probe_footprint.py --lean`, about 3 s per configuration on the CPU), `identity/`, `replay/` and `arm/`.
Scripts are in its `scripts/`.

Option off, and lean 0 with the option on, against master (`8c7d178`, a `git archive` copy):

| Run | Compared | Result |
|---|---|---|
| Model alone: 6,000 updates of a random path with lifts and twists (`dump_footprints.py`); per footprint the outline, contact, tip, deflection, anchor and radius | option off without `set_lean`, at lean 0 with random azimuths, and at leans 0–25°; option on without `set_lean` and at lean 0, against master's `brush_dragged.json` | byte-equal, 5,700 footprints each |
| `probe_footprint.py --sweep`, `brush.json` and `brush_dragged.json`; and `brush_dragged_lean.json` in place of `brush_dragged.json` | `measurements.csv`, `sweep.csv`, 42 PNGs; `summary.md` | byte-equal; equal except the sweep's timing line |
| `probe_lean.py --mode ink` (`BrushInk` at constant leans 0–30°, 52 cases), option off | `cases.csv`, `masks.npz`, PNGs | byte-equal |
| `write_glyphs.py --replay-only`: 永我心天风大 × LXGW WenKai, `makemeahanzi` × 7 / 15 cm, dragged, direction, `ends`, contact path (24 episodes), option off and on; LXGW WenKai 7 cm, kinematic, naive, `none` (6) | `samples.npz`, `ends.npz`, `failures.json`; `episodes.jsonl`; `summary.json` | byte-equal; equal except the timing fields; equal except timing, `args` and, option on, the record's `lean_footprint` |
| Arm, `write_glyphs.py --lean-deg 10 --lean-azimuth-deg 45`, 永 (LXGW WenKai, 7 cm, dragged, direction, `ends`, contact path, 527 rows), option off | canonical file; `samples.npz`, `rows.npz`, `ends.npz` | 24 datasets (camera images included) and every attribute equal; byte-equal |
| Arm, the same 永 without a lean, option on against master's option off | canonical file; npz files | 20 datasets equal, the file's `generation` attribute differs (the record's `lean_footprint`); byte-equal |
| `BrushConfig.load` then `save` of the three brush JSONs | file bytes; records of `brush.json` and `brush_dragged.json` against master's | byte-equal |

Static footprints (`lean_static`, d 8 mm, the touch-down footprint; ψ is the azimuth of the handle's top from −u0, the
kept deflection reversed; ψ 0 is WM21's static press with the tip away from the lean). Without the option the
footprint keeps length / width 1.40, tip reach 7.25 mm, width 8.05 mm, root 4.03 mm, widest chord at 0.63 of the
length from the tip and tip half-angle 33.7° at every lean and azimuth; only its direction turns. Option on, ψ 0, with
ratios against lean 0:

| β (°) | Length / width | Tip reach | Width | Root (outline behind the contact) | Widest chord from the tip | Tip half-angle (°) | Length / width, `lean_no_width` / `lean_tip_only` / `lean_section_only` |
|---|---|---|---|---|---|---|---|
| 0 | 1.40 | 1 | 1 | 1 | 0.63 | 33.7 | 1.40 / 1.40 / 1.40 |
| 5 | 1.46 | 1.095 | 1.051 | 1.10 | 0.65 | 31.4 | 1.51 / 1.49 / 1.42 |
| 10 | 1.52 | 1.191 | 1.112 | 1.23 | 0.66 | 29.9 | 1.61 / 1.57 / 1.44 |
| 15 | 1.57 | 1.286 | 1.187 | 1.40 | 0.67 | 28.9 | 1.70 / 1.66 / 1.46 |
| 20 | 1.61 | 1.381 | 1.278 | 1.63 | 0.66 | 28.4 | 1.79 / 1.75 / 1.47 |
| WM21 at h 8 mm, 5 / 10° | 1.44 / 1.49 ((Lt + Lh) / (2 Lr)) | Lt 1.095 / 1.191 | Lr 1.056 / 1.111 | Lh 1.077 / 1.154 | — | — | |
| CCD-BSM pressed footprints (tilt not given) | 1.4–1.7, median 1.56 | | | | 0.69–0.79 | 15–33 | |

- The tip and the width follow WM21 at 5 and 10°, by construction of the two gains at h 8 mm; at h 14 mm WM21's
  relative rates are about two thirds of these (Lt 1.060 / 1.121, Lr 1.040 / 1.080).
- The root (WM21's Lh) is not fitted. It grows faster than WM21's, ×1.23 against ×1.15 at 10°, because the section
  reaches 1.13 ρ on the lean side (×1.13) and the width gain scales it (×1.09).
- Length / width stays inside CCD-BSM's range up to 20° (1.46–1.61), and the tip half-angle stays inside 15–33°. The
  widest chord moves from 0.63 to 0.65–0.67 of the length, still below CCD-BSM's 0.69–0.79.
- The same ratios hold at d 4 mm and after a 0.3 s hold, since the tip and the belly grow together with the press
  (tip_growth 1).

Other azimuths (d 8 mm, option on; the off model turns the tip the same way and keeps length / width 1.40):

| β (°) | ψ 90: tip from −t (°) | Length / width | Width | Belly centroid towards the lean (mm) | Outline beyond the contact, lean side / far side (ρ₀) | ψ 180: tip from −t (°) | Length / width | Tip reach |
|---|---|---|---|---|---|---|---|---|
| 5 | 73 | 1.41 | 1.022 | 0.16 | 1.07 / 0.98 | 180 | 1.33 | 0.905 |
| 10 | 59 | 1.43 | 1.082 | 0.30 | 1.18 / 1.02 | 180 | 1.25 | 0.809 |
| 15 | 48 | 1.46 | 1.167 | 0.43 | 1.35 / 1.43 | 180 | 1.16 | 0.714 |
| 20 | 41 | 1.49 | 1.274 | 0.57 | 1.57 / 1.76 | 0 | 1.61 | 1.381 |

- A sideways lean makes the footprint asymmetric across its axis (half-widths differing by 4–12 % of the width), with
  the belly bulging towards the lean.
- A lean over the tip shortens it, by the sign-symmetric extrapolation of WM21. At 20° and 8 mm the anchor's offset
  k_o tan β (7.35 mm) exceeds the lag (6.3 mm), so the touch-down turns the deflection away from the lean (ISSUE-061's
  regime) and the footprint is that of ψ 0. At d 4 mm this happens from 10° on.

Probe strokes (`lean_stroke`, primed, d 8 mm, steady 35–50 mm of travel). W / d by lean; 横, 竖 and 撇 agree within
0.01 (撇 0.996 vertical). Across is towards the writer's lower right.

| Lean | Off | On | `lean_no_width` | `lean_section_only` | `lean_tip_only` | δ (°) |
|---|---|---|---|---|---|---|
| vertical | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 |
| along 10 / 20° | 1.00 / 1.00 | 1.11 / 1.27 | 1.01 / 1.07 | 1.01 / 1.07 | 1.00 / 1.00 | 0 / 0 |
| against 10 / 20° | 1.00 / 1.00 | 0.93 / 1.27 | 1.01 / 1.07 | 1.01 / 1.07 | 1.00 / 1.00 | 0 / 180 |
| across 10 / 20° | 1.00 / 1.18 | 1.10 / 1.66 | 1.07 / 1.57 | 1.04 / 1.37 | 1.01 / 1.38 | 31 / 49 |
| across 10 / 20°, d 4 mm (竖) | 1.18 / 1.30 | 1.36 / 1.89 | 1.32 / 1.76 | 1.24 / 1.49 | 1.26 / 1.57 | 49 / 66 |

Edges of the across leans, 竖 at d 8 mm (横 and 撇 within 0.03 W, the sides mirrored); lean side / far side. The
outline radius and the contact-time rise come from the steady footprint: the rise is the distance inwards from the
edge until the footprint's chord along the motion, the contact time of a steady drag at that offset, reaches half its
largest value. The corners come from the ink: the travel from the stroke's end until the edge stays within 0.05 W of
its steady offset, and the largest excess beyond the steady edge within 3 W of the end.

| Quantity | Off 10° | On 10° | Off 20° | On 20° |
|---|---|---|---|---|
| band edge from the anchor line (mm) | 3.96 / 3.99 | 4.71 / 4.04 | 3.96 / 5.44 | 6.26 / 6.99 |
| part of the footprint at the edge | belly / belly | belly / tip | belly / tip | belly / tip |
| outline radius there (mm) | 4.00 / 4.00 | 4.19 / 0 | 4.00 / 0 | 4.55 / 0 |
| contact-time rise (mm) | 0.67 / 0.15 | 0.72 / 0.09 | 0.55 / 1.18 | 0.74 / 2.06 |
| head corner (W) | 2.54 / 2.54 | 2.28 / 2.20 | 2.01 / 1.66 | 1.33 / 0.01 |
| head excess beyond the steady edge (W) | −0.03 / 1.22 | −0.02 / 1.27 | −0.01 / 0.93 | 0.00 / 0.77 |
| tail corner (W) | 0.38 / 0.40 | 0.35 / 0.38 | 0.34 / 0.86 | 0.21 / 0.69 |

- Across the motion, the leaned footprint puts the round belly edge on the lean side and the tip corner on the far
  side from 10° on; the off model reaches the tip corner only at 20°. The band widens on both sides, by 0.75 / 2.30 mm
  on the lean side and 0.05 / 1.55 mm on the far side at 10 / 20°.
- The far side's contact time rises over 2.06 mm at 20° (0.26 W), the lean side's over 0.74 mm. The binary ink shows
  both edges as straight lines; which edge a wet ink would render crisp is not modelled.
- At the head the tip side reaches its steady edge at once, while the belly side rounds in over 1.33 W at 20°. Both
  models show the entry spur on the tip side (0.77–1.27 W beyond the edge): the touch-down turns the tip to −t.
- Along the motion the side edges are the section's flanks, with radius 4.62 / 5.98 mm at 10 / 20° (off 4.00) and
  contact-time rise 1.33 / 1.52 mm (off 1.09). Against the motion at 10° the band narrows to 0.93 W, and the head blob
  grows to 1.68 W (off 1.46 W).

Dots (`lean_dot`, 点 towards the writer's lower right, d 8 mm, 0.2 s hold; vertical 13.7 × 9.8 mm, length / width
1.40, 87 mm²):

| Lean | Off: length × width (mm), length / width, area (mm²) | On |
|---|---|---|
| along 10 / 20° | 13.7 × 9.8, 1.40, 87 / the same | 16.5 × 10.9, 1.52, 114 / 20.1 × 12.5, 1.61, 160 |
| against 10 / 20° | 10.7 × 10.7, 1.00, 90 / the same | 12.1 × 11.9, 1.02, 113 / 14.8 × 13.7, 1.08, 158 |
| across 10 / 20° | 14.2 × 10.4, 1.38, 96 / 13.9 × 9.9, 1.40, 90 | 16.7 × 11.4, 1.47, 122 / 20.0 × 12.6, 1.59, 161 |

Glyph replay at a constant lean (`replay_lean_cfg.py`). The six characters (LXGW WenKai, 7 cm, direction, `ends`,
contact path) are fed to the ink alone at φ 45°, towards the writer's lower right, with every pressed tip moved by
−t d tan β so that the anchor lies on the plan. Mean IoU, vertical 0.913:

| β (°) | Off | On | `lean_no_width` | Off, tips at the plan | On, tips at the plan |
|---|---|---|---|---|---|
| 5 | 0.911 | 0.914 | 0.909 | 0.871 | 0.861 |
| 10 | 0.902 | 0.868 | 0.887 | 0.821 | 0.791 |
| 15 | 0.893 | 0.796 | 0.842 | 0.761 | 0.719 |
| 20 | 0.887 | 0.716 | 0.781 | 0.698 | 0.652 |

The planners choose depths for the upright footprint, so under a constant lean the leaned footprint thickens every
stroke: with the anchor compensated it loses 0.034 IoU against the off model at 10° and 0.17 at 20°. A program that
leans has to press less where the lean widens the footprint.

Arm, option on: `write_glyphs.py --lean-deg 10 --lean-azimuth-deg 45` on 永 (7 cm, 527 rows; `arm/on_lean10`). The
run had no IK non-convergence and no contacts, a pen-down tip error of 1.50 mm, and an executed lean of
9.992–10.007° on the pressed rows. Against option off at the same lean, the joints, tips and lean arrays are equal;
only the ink and the images that show it differ (`paper_mask`, `footprint_radius`, camera images, the glyph measures):

| 永, 7 cm | IoU | Precision | Recall | Inked px | Width error, mean (mm) |
|---|---|---|---|---|---|
| vertical (option off and on alike) | 0.855 | 0.984 | 0.868 | 13,098 | −0.77 |
| lean 10°, option off | 0.822 | 0.938 | 0.870 | 13,764 | −0.45 |
| lean 10°, option on | 0.805 | 0.870 | 0.915 | 15,608 | +0.55 |

`brush_episode_video.py` rebuilds the option-on episode's ink from the file's brush record, tips, yaw and lean with 0
differing px.

## Brush planning

Glyph-to-brush planning turns a stroke-segmented glyph (`docs/glyph_sources.md`) into tool-tip targets with planned
press depths, and `scripts/write_glyphs.py` runs them on the brush rig and writes brush canonical episodes, one
character each.

Files: `ur3_draw/brush_planning/` (`glyph_placement.py`, `stroke_profile.py`, `press_planner.py`,
`stroke_ends.py`, `stroke_technique.py`, `contact_path.py`, `target_builder.py`, `plan_replay.py`, `glyph_planner.py`,
`glyph_episode.py`, `stroke_adjustment.py`; stroke programs: `stroke_program.py`, `program_frame.py`,
`program_rows.py`, `program_contact.py`, `program_compiler.py`, `program_export.py`, `technique_macros.py`),
`draw_metrics/glyph_overlap.py`, `draw_metrics/stroke_width.py`, `draw_metrics/program_overlay.py`,
`draw_metrics/stroke_end_overlap.py`, `draw_metrics/brush_episode_measures.py`, `draw_metrics/glyph_diagnostics.py`,
`ur3_draw/runtime/drawing_rig.py` (`Workcell`, `DrawingRig`, `docs/ur3_generator.md`), `scripts/write_glyphs.py`,
`scripts/report_stroke_ends.py`, `scripts/report_planning.py`, `scripts/brush_episode_video.py`,
`scripts/refine_glyphs.py`, `scripts/program_glyphs.py`. The episode of one glyph (`GlyphEpisodeFactory`) is
shared with the batch generator (`docs/glyph_batch.md`).

### Placement

`GlyphPlacement(top_left_xy, size)` places the em box (x right, y down) in the UR3 painter frame: painter x =
top_left_x + size · em_y, painter y = top_left_y + size · em_x. The top-down view has view right = world +y and view
down = world +x, so the characters read upright in `arrays/paper_mask` (rows along world +x) and in `cam_high`
(verified on rendered episodes, `runs/brush/planning/images/`). `GlyphPlacement.centred(centre, size)` centres the em
box on a painter point; `write_glyphs.py` centres it on the canvas centre (`configs/canvas.json` `ur3_centre_xy`).

### Stroke profile

`StrokeProfiler.samples(stroke, placement, spacing)` resamples the placed median at N = max(2, ⌈L / spacing⌉ + 1)
points evenly spaced in arc length (at most `spacing` apart) and gives each sample the half-width w/2 = its distance
to the stroke's own outline polygon.

### Press planner

`PressPlanner(config, direction, substeps).profile(samples, model)` → `PressProfile`; `depths` returns its depth.
`model` is the brush's `FootprintModel` (section Footprint model → Model selection).

- Heading h_k: from sample k − 1 to k (sample 0: towards sample 1).
- `direction` False (naive, the prototype's rule): bristles taken to trail the heading, `swept_width(d, h, −h)`:
  2 k_radius d for the kinematic model, so d = (w/2) / k_radius; 2 k_width d for the dragged model (its belly at
  press level 0), so d = (w/2) / k_width.
- `direction` True: the footprint model is advanced along the samples as `BrushInk` advances it (touch-down at
  sample 0 in the model's reset state: the kinematic tip set, the dragged `init_angle_deg` deflection; then
  `substeps` = 8 interpolated updates per sample interval), all at the probe depth `max_depth`. Each sample is
  inverted with its own simulated bristle direction u_k: d_k = w_k / (`swept_width(max_depth, h_k, u_k)` /
  `max_depth`). The swept width is proportional to the depth up to `max_depth`. The kinematic turning does not
  depend on the depth, so the simulated direction is the one `BrushInk` produces (Measurements, existing planner with
  the dragged-contact model: 0.00° under ideal tracking). The dragged deflection follows the contact's pursuit at the
  lag of the probe depth (9.9 mm at 14 mm), longer than the lag at the written depth, so it re-aligns more slowly
  than in `BrushInk` (9.4–9.7° apart on average at 15 cm).
- d is clipped to [0, `max_depth`]; a sample whose width exceeds the swept width at `max_depth` is clipped.

Where the heading passes the tip-set direction (ISSUE-009), the simulated bristle direction swings across the stroke.
The per-sample inversion follows the swing, because each sample uses its own simulated direction (ISSUE-009
measurement below). A swing guard was measured and not kept: it used the most sideways bristle direction within a
window of arc length around each sample (commit `0f44374`).

### Stroke ends

`StrokeEndAnalyzer(StrokeEndSettings.default()).analyze(stroke)` → `StrokeEnds`, in the em box
(`ur3_draw/brush_planning/stroke_ends.py`):

- End tangent at each median end: the unit chord from the median point `tangent_arc` = 0.02 em of arc from the end
  to the end point, pointing out of the stroke.
- Extension (`ExtensionStatus`): an end within 1e-9 em of the outline is `ON_OUTLINE`; an end outside the outline
  polygon (even-odd rule) is `OUTSIDE`; otherwise the ray along the end tangent leaves the outline at its first
  crossing. The crossing is added to the median (`EXTENDED`) unless another median point is nearer to it than the
  end point (`FOLDS_BACK`: the end curls back and the ray runs along the stroke). Only `EXTENDED` ends move.
- Half-widths along the extended median (resampled every 0.002 em, distance to the stroke's own outline): body b =
  median over 25–75 % of the arc length; head = largest within 3 b of the head end; tail = largest within 1.5 b of
  the tail end.
- Entry `HIDDEN` (藏锋, a pressed head) when head / b > 1.15, else `EXPOSED` (露锋). Exit `TAPERED` (出锋) when
  tail / b < 0.70, else `RETURNING` (回锋).

The thresholds come from the ratio densities over GB2312 level 1 (`scripts/report_stroke_ends.py`,
`runs/brush/technique_ends/report.txt`, bins of 0.025 with a 3-bin moving average):
- tail / body: a valley at 0.59–0.74 per source (0.69 pooled) between a tapered mode at 0.41–0.51 and a blunt mode at
  0.86–1.04;
- head / body: Make Me a Hanzi and Noto Serif SC have a valley at 1.16 between a plain-head mode at 0.94–1.01 and a
  pressed-head mode at 1.31–1.46; LXGW WenKai and Ma Shan Zheng have no second mode.

Over GB2312 level 1 (36,397–36,670 strokes per source; registrations failed for 0 / 8 / 7 / 31 characters):

| Source | Head extension p50 / p90 / p99 (mm at 15 cm) | Tail extension p50 / p90 / p99 (mm) | EXTENDED heads / tails | OUTSIDE heads / tails | FOLDS_BACK heads / tails |
|---|---|---|---|---|---|
| `makemeahanzi` | 1.60 / 2.16 / 2.80 | 1.51 / 2.41 / 3.22 | 99.88 % / 99.96 % | 0.11 % / 0.03 % | 0 % / 0.01 % |
| `ma_shan_zheng` | 1.13 / 5.13 / 7.63 | 2.23 / 6.38 / 11.02 | 96.19 % / 97.12 % | 3.38 % / 2.48 % | 0.43 % / 0.40 % |
| `lxgw_wenkai` | 3.33 / 5.21 / 10.55 | 3.66 / 7.50 / 14.73 | 98.25 % / 98.37 % | 1.54 % / 1.34 % | 0.21 % / 0.28 % |
| `noto_serif_sc` | 2.72 / 6.50 / 16.58 | 3.19 / 8.11 / 25.62 | 95.38 % / 97.25 % | 4.38 % / 2.29 % | 0.24 % / 0.46 % |

92–97 % of the registered fonts' `OUTSIDE` ends lie within 0.3 mm of the outline (at 15 cm). Class shares:

| Source | HIDDEN | TAPERED | EXPOSED + RETURNING | EXPOSED + TAPERED | HIDDEN + RETURNING | HIDDEN + TAPERED |
|---|---|---|---|---|---|---|
| `makemeahanzi` | 0.443 | 0.353 | 0.444 | 0.113 | 0.203 | 0.240 |
| `ma_shan_zheng` | 0.270 | 0.241 | 0.589 | 0.141 | 0.170 | 0.100 |
| `lxgw_wenkai` | 0.235 | 0.267 | 0.633 | 0.132 | 0.100 | 0.135 |
| `noto_serif_sc` | 0.245 | 0.321 | 0.588 | 0.167 | 0.091 | 0.154 |

Exits follow the calligraphic convention for most stroke types (撇, 提 and hooks `TAPERED`; 横 and dots
`RETURNING`); `HIDDEN` separates pressed heads mainly in Make Me a Hanzi and Noto Serif SC (ISSUE-027).

### Stroke-end technique

`StrokeTechniquePlanner(settings).plan(samples, ends, em, planner, model)` → `StrokeTechnique`
(`ur3_draw/brush_planning/stroke_technique.py`). `samples` are the `StrokeProfiler` samples of the stroke over its
extended median (N samples, s_k the arc length of sample k, L = s_(N−1)); `em` is the em box side, so the body
half-width is b = `ends.body_half_width` · em.

- Body: every sample 0 … N − 1 forward, one row each, from the head end to the tail end of the extended median. The
  width inversion tapers the depth into ends that lie on the outline (half-width 0 there).
- `EXPOSED` (露锋): the body's first row (sample 0) is the touch-down.
- `HIDDEN` (藏锋, 逆锋起笔): touch-down at the sample nearest to s = `reverse_length` · b, then the reverse move back
  along the samples to sample 1, before the body. Press sample p: nearest to s = head half-width (the centre of the
  largest disc touching the head end). After the body row at p: the press from the body depth to d_h =
  min(`head_factor` · d_p, `max_depth`) in rows of at most `press_step`, then `head_dwell_rows` rows at d_h.
- `TAPERED` (出锋): `tail_hold_rows` rows at the last body row (the tail end), then the rise.
- `RETURNING` (回锋): hold sample t nearest to s = L − tail half-width (the centre of the end cap); after the body row
  at t, `tail_hold_rows` rows at its depth; after the body, the return move back along the samples to the sample
  nearest to s = L − `return_length` · b, row j of n at D_k (1 − j / n), so the depth falls to 0.
- Depths: D_k = max(d_k, `contact_depth`) for body sample k; the touch-down and the reverse move at
  `contact_depth`.
- End statuses: the rules use the end points of `ends.median` for every status. `EXTENDED` and `ON_OUTLINE` ends lie
  on the outline; `OUTSIDE` ends are the original median end just outside the outline; `FOLDS_BACK` ends are the
  original median end inside the stroke, and the stroke beyond them is not written.
- Bristle direction through the entry: the press planner inverts the widths along the written path (the entry
  samples, then the body samples; `PressPlanner.profile` of those samples), so its simulated bristle direction starts
  at the touch-down and runs through the reverse move as `BrushInk` advances it. Held rows (press, dwell, hold) do not
  move the tip and do not turn the bristles. Under ideal tracking the bristle direction `BrushInk` records at each body
  row matches the planned one to 1.2e-6° (永我心中 × the four main sources, 15 cm, reverse 1 b, head factor 1.2,
  return 1 b; 25 strokes with a reverse move; `runs/brush/technique_eval/phase2/scripts/bristle_check.py`). In the
  footprint model a reverse move leaves the bristles at the bisector of the stroke direction and the tip-set
  direction (for a 横: view 75°, across the stroke), so the inversion presses shallower after a reverse move than
  after a touch-down.

`TechniqueSettings.default()`, chosen from the measurements below:

| Field | Default | Reason |
|---|---|---|
| `contact_depth` | 1.0 mm | on the arm, 0.5 mm leaves `EXPOSED` heads under-inked (recall 0.508 against 0.655 for `none`); 1.0 mm gives the highest arm head- and tail-disc IoU of 0.5–1.0 mm; 1.5 mm lowers `TAPERED` tail precision to 0.624 |
| `press_step` | 0.5 mm | the adopted plunge rate |
| `reverse_length` | 0 b | a reverse move lowers `HIDDEN`-head recall under ideal tracking (0.925, 0.914, 0.900 at 0, 0.5, 1 b) |
| `head_factor` | 1.0 | 0.8 is equivalent under ideal tracking; 1.2 lowers `HIDDEN`-head precision from 0.832 to 0.774 |
| `head_dwell_rows` | 2 | no effect under ideal tracking; on the arm `HIDDEN`-head recall 0.762 with 2 rows, 0.569 without |
| `return_length` | 0 b | no effect under ideal tracking; on the arm a 1 b return lowers tail-disc recall (0.797 → 0.772 at 1.0 mm) |
| `tail_hold_rows` | 4 | no effect under ideal tracking; on the arm tail-disc recall 0.453 / 0.622 / 0.705 / 0.733 with 0 / 2 / 4 / 6 rows (0.5 mm contact) |

Disc values in this table are for 0.04 em discs around the extended median ends, under ideal tracking at 15 cm and on
the arm at 6 cm (Measurements → Stroke-end technique). With these defaults the `HIDDEN` entry is the dwell at the
press sample and the `RETURNING` exit is the hold at the end cap; the reverse and return moves are available through
the settings.

### Target rows

`BrushTargetBuilder(profiler, planner, model, canvas, motion).build([(glyph, placement), ...], adjustments)` →
`BrushPlan`, with `adjustments` one `GlyphAdjustment` or None per glyph, or None for no adjustment (section
Adjustments, diagnostics and refinement rounds). Per stroke, one row per control step in the UR3 painter frame (z =
paper top − depth):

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

With a technique, `BrushTargetBuilder(profiler, planner, model, canvas, motion, technique, ends)` gets a
`StrokeTechniquePlanner` and a `StrokeEndAnalyzer` (both or neither). Each stroke's contact rows are the technique's
entry, body and exit rows: the travel and approach go to above the first contact row, the plunge goes to its depth at
`plunge_step`, the further contact rows follow one per control step, and the rise starts from the last contact row.
`dwell_steps` is not used. Without a technique (`None, None`) the rows are those of the table above, over the glyph's
own medians.

The rows are converted with `CanvasMap.to_burger`. `BrushPlan` holds `targets_burger` (T, 3), `depth` (T,) (planned
press depth after each row, max(0, paper top − row z)), `stroke_index` (T,) (−1 in the air), `strokes`
(`PlannedStroke`: glyph and stroke index, `StrokeSamples` written forward, their `PressProfile` with the planned
depth of their rows, the row of each sample) and `yaw` (T,) (rad, the tool's turn about its own vertical axis from
`CanvasConfig.pen_yaw` per row; 0 on every row of `build`). With a technique the samples are the body samples over
the extended median.

`PlanInkReplay(canvas, frame).replay(plan, ink)` feeds the planned tip path (row xy at the paper top minus the planned
depth) and the planned yaw (`yaws(plan)` = pen_yaw + `plan.yaw`) to an ink model without the arm: the ink under ideal
tracking. The episode runner turns the tool to the same yaw: its IK target of row t is
`PenIK.pen_down_quat(pen_yaw + plan.yaw[t])`.

### Contact path

With the dragged model the handle path is not the ink path: the contact trails the handle by the lag
r(d) = lag_touch + k_lag · min(d, max_depth) (section Footprint model). The contact path places the handle so that the
contact follows the stroke samples instead. It is selected per plan: `BrushTargetBuilder(..., contact_path)` with a
`ContactPathPlanner`, `GlyphPlanner(..., contact_path)` with `ContactPathSettings`, `write_glyphs.py --contact-path`.
It needs the dragged model (`BrushConfig.dragged`, which sets the lag); without it the rows are those of the sections
above, and plans of either model without a contact path are bitwise unchanged.

`ContactPathPlanner(spacing, arc_threshold_deg).handle_rows(contact_xy, depth, lag)` → `ContactRows`
(`ur3_draw/brush_planning/contact_path.py`; `spacing` = `MotionSettings.spacing`, 2 mm):

- Inverse pursuit. Under tension the model tows the contact along the line to the handle until it is at the lag
  (step 3 of the model). A handle at h = c + r t, with t the path's unit tangent at the contact c, pulls the contact
  along t, i.e. along the path. On a straight segment from c_(k−1) to c_k the rows c_(k−1) + r_(k−1) t and
  c_k + r_k t and every sub-step between them lie on the segment's line, at distance r_(k−1) + a (|c_k − c_(k−1)| +
  r_k − r_(k−1)) from c_(k−1) while the interpolated lag is r_(k−1) + a (r_k − r_(k−1)), a ∈ (0, 1]: the contact
  is under tension and reaches c_k exactly, for any depth profile along the segment.
- Tangent: the bisector t_k = unit(e_k + e_(k+1)) of the incoming and outgoing segment directions at an interior
  sample; sample 0 takes its outgoing segment, the last sample its incoming one. Synthetic paths at 2 mm samples,
  driven through the model at 8 sub-steps per row from a trailing touch-down (`runs/brush/model_eval/phase4/
  tangent_probe.txt`, threshold 35°): on straight lines the contact lands on every sample (0.000 mm, also with the
  depth ramped 2 → 10 → 0.5 mm); on half circles of radius 5–40 mm at depths 2, 5 and 10 mm it stays 0.016–0.24 mm
  (mean per path) and at most 0.34 mm from its sample, 0.10 mm mean with the depth varying 2 → 10 → 2 mm on a 10 mm
  radius; at corners of 30–135° at most 0.32 mm. The incoming chord as tangent gives 2–4 times the error on circles
  (0.049–0.47 mm mean, 0.82 mm at most). A lateral contact error decays over about one lag of travel (the tractrix
  of the pursuit).
- Corner: at an interior sample whose turn θ_k from e_k to e_(k+1) exceeds `arc_threshold_deg`, the sample's row puts
  the handle on the incoming direction, c_k + r_k e_k, and n = ⌈r_k |θ_k| / spacing⌉ arc rows swing it on the circle
  of radius r_k about the planted contact, row j at c_k + r_k R(θ_k j / n) e_k, at the sample's depth (GUO25 折笔).
  The sub-steps between arc rows run on chords inside that circle, so the contact reads as loose and holds at c_k;
  after the arc the handle leads along e_(k+1). A reversal (θ = 180°) swings counter-clockwise.
- `ContactRows`: `handle_xy` (M, 2), `depth` (M,) (the depth of the sample a row serves), `sample_of_row` (M,),
  `arc` (M,) — per sample its row, then its arc rows.

Limits of the construction:
- It holds the contact on the path only when the contact starts on c_0 with the deflection trailing −t_0; the
  builder's touch-down below establishes this under ideal tracking.
- Depth changes along a curve change the lag between samples; only straight segments are exact for any depth
  profile.
- Where the lag shrinks faster than the path advances (r_k − r_(k−1) < −|c_k − c_(k−1)|: the depth falls by more
  than |c_k − c_(k−1)| / k_lag, 3.3 mm per 2 mm sample), the handle moves back towards the contact; the contact holds
  and the press level grows. This happens at 0.8 % (`none`) and 1.1 % (`ends`) of the body sample steps of the 50
  characters × 4 sources at 15 cm.
- An arc keeps the contact planted only while each arc row stays within the lag of the actual contact: it swings
  about the planned c_k, so a contact displaced from c_k by e (tracking error, an earlier deviation) is towed by up
  to e.
- The arc rows are loose, and the press level grows on them at the model's swing rate (Footprint model, step 3):
  per row by 8 sub-steps × 1/160 s / press_time times the growth weight of the arc's handle steps, swing_growth plus
  (1 − swing_growth) times their radial share. With swing_growth 1 and press_time 0.6 s (the parameters up to commit
  `cbde9db`) that is 0.083 per row, so a corner of turn θ at depth d grew the belly by up to 0.083 ⌈r(d) θ /
  spacing⌉ (a 90° corner at d = 5 mm: 4 rows, +0.33; a 150° hook at d = 7 mm: 7 rows, +0.58); with
  `configs/brush_dragged.json` (swing_growth 0) the belly grows by 2–4 % over an arc (probe). The bristle tip turns
  with the handle and sweeps the sector of radius R (the tip reach) about c_k from −e_k to −e_(k+1), on the outer
  side behind the corner.
- Turns at or below the threshold are taken without an arc and pull the contact off the path by an amount that grows
  with the turn. A polyline vertex of the median usually falls between two samples, so a sharp corner can be split
  into two turns of about half its angle (a 90° corner into two of about 45°).

`BrushTargetBuilder` with a contact path (`target_builder.py`). The contact samples of a stroke are its written
samples: without a technique the samples of the median; with a technique the entry samples, the body samples and the
exit samples (`StrokeTechnique` rows that move). Rows held at a sample (the `dwell_steps` rows of `none`; the press,
dwell and hold rows of `ends`) follow that sample's row. The entry and exit templates are kept and placed as
follows, with u the deflection the brush keeps from the previous stroke and t_0 the lead direction of the first
contact sample c_0 (depth d_0):

1. touch-down: travel and approach to above h = c_0 − r(d_t) u, d_t = min(`plunge_step`, d_0), one row down to d_t
   there; the contact lands on c_0 (model step 2). u is the planning model's deflection after `reset` for the first
   stroke of a plan (read as the bristle direction of a touch-down footprint), and −t of the last pressed row of the
   previous stroke afterwards;
2. at d_t the handle swings about c_0 on the circle of radius r(d_t) from −u to t_0 (the shorter way; ⌈r(d_t) |angle|
   / spacing⌉ rows), then plunges to d_0 at `plunge_step` per row with the handle at c_0 + r(d) t_0, so the contact
   stays planted while the lag grows; the last plunge row is the first contact row. The swing runs at the touch depth
   so that the bristle tip sweeps a radius of k_tip d_t (0.53 mm) rather than k_tip d_0;
3. per contact sample its `ContactRows` row, the rows held at it (depth d′ at c_k + r(d′) t_k, t_k the lead of its
   row, so a deeper press leaves the contact planted), then its arc rows;
4. rise: from the last row's depth d_L to 0 at `rise_step` per row with the handle at c + r(d) t of the last contact
   sample (the contact stays planted while the lag shrinks), then up to `approach_height` at `rise_step` and to
   `lift_height` at `travel_step`.

Without this placement the touch-down contact lands r(d_t) u from the handle and the rise in place tows the contact
forward by r(d_L) − r(0.5 mm). A stroke whose first contact sample has depth 0 starts above its first row and touches
down at the first pressed row with the kept deflection (none occurred in the measured sets). The rows of
`PlannedStroke.rows` are the rows of the body samples (the contact is on its sample there), the samples and profiles
are those of the plan without a contact path.

Depth inversion with the contact path: along the body rows the contact moves along the path and the deflection is
−t_k, the trailing direction the naive inversion assumes (`PressPlanner`, `direction` False). The direction planner
simulates the deflection with the handle on the samples at the probe depth `max_depth`, a path the handle does not
take with the contact path. Measured with `BrushInk` on the contact-path rows (20 characters × 4 sources, 15 cm,
`runs/brush/model_eval/phase4/bristle_check.txt`): the naive deflection differs from the replayed one by 1.2–1.3°
mean, 6.6–6.8° p95, 17° at most (the bisector against the incoming heading), with the replayed swept width per depth
equal to the planned one (ratio 1.000 at p5 and p95); the direction planner's by 15.4–16.1° mean, 52–55° p95, up to
179°, with ratio 0.97 mean and 0.75–0.76 at p5. The contact path therefore uses the naive inversion; the direction
planner remains selectable and is measured below.

`ContactPathSettings.default()`: `arc_threshold_deg` 35°, chosen from the sweep in Measurements → Contact path:
vertex contact error 0.08 mm mean (0.01 / 0.21 / 0.33 mm at 20 / 50 / 70°) with 5.3 arc samples and 24 arc rows per
character at 15 cm, against 15.0 and 42 at 20°; 20° brings the 折 outer corner 0.1 W closer to its target and swells
hooks and shoulders slightly more; 50° and above leave corners split into two turns of about 45° without an arc.

### Arm lag

The arm follows its rows with a lag (`docs/ur3_generator.md` → Command delay): at 2 mm per row the pressed tip runs
2.0 mm, about one row, behind its row on average (Measurements → Arm lag at landings and bends). `ArmLagSettings` (`target_builder.py`) adds rows for it: `BrushTargetBuilder(...,
contact_path, arm_lag)`, `GlyphPlanner(..., contact_path, arm_lag)`. With None no row is added; plans of every brush,
technique and contact path are then bitwise those of the builder without the option, and so are plans with settings
whose holds are 0 and whose slow step is off.

The arm also reaches the paper late: the approach comes down at 2 mm per row and the tip lags it by about 3.3 mm, so
without a hold the first three rows planned below the paper top (the touch-down, the swing at the touch depth and the
start of the plunge) are never pressed (Measurements → Touch-down hold).

The written path of a stroke is its written samples in writing order: without a technique the samples; with a
technique the entry, body and exit samples (the contact samples of the contact path), so the reversals at the end of a
reverse move and at the start of a return move are part of it. s_k is the arc length of written sample k along it.

| Field | Rows |
|---|---|
| `touch_dwell` | more rows at the last row of the approach, at the paper top above the point where the stroke touches down (with a contact path above h, before the touch-down row of Contact path step 1; without one above the first sample, before the plunge), so that the arm reaches the paper top before the brush is to press; these rows lie at depth 0, so the ink under ideal tracking does not change |
| `landing_dwell` | more rows at the first contact row, the row the plunge reaches; without a technique after the `dwell_steps` rows there (dwell_steps + landing_dwell rows in all) |
| `bend_dwell` | more rows at each bend sample, right after its row (before the technique's press, dwell or hold rows at the same sample) |
| `bend_angle`, `bend_window` | bends: the turn at an interior written sample k is the angle between the chords from the point at s_k − `bend_window` to c_k and from c_k to the point at s_k + `bend_window` (points on the polyline of the written samples, clipped to its ends); a run of consecutive samples turning by at least `bend_angle` holds one bend sample, the one of the largest turn, so a vertex of the median that falls between two samples gives one bend |
| `bend_spacing` | slow step: the move into the row of written sample k is split into rows of at most `bend_spacing` in xy (xyz linear) when sample k or k − 1 lies within `bend_window` of arc of a bend sample; None: one row per sample |

With a contact path the rows of both holds are rows held at their contact sample (Contact path, step 3: depth d_k of
the sample's row, handle at c_k + r(d_k) t_k), as the dwell and the technique's held rows, so the contact stays planted
on c_k while the arm catches up. At a corner with an arc they come before the arc rows, with the handle on the
incoming direction. The slow step also splits the arc rows of a sample within `bend_window` of a bend. A split row
lies on the line between two rows (between arc rows on the chord inside the arc's circle), the path the ink model's
sub-steps take between them, so the contact path's construction holds as without the split. `PlannedStroke.rows`
stay the rows on the samples.

`write_glyphs.py` and `refine_glyphs.py` take `--arm-lag on|off` (default on), `--touch-dwell N` (default
`ARM_LAG_TOUCH_DWELL` of the scripts, 5), `--landing-dwell N`, `--bend-dwell N`, `--bend-angle-deg X` (default
`DEFAULT_BEND_ANGLE_DEG`, 45°), `--bend-window M` (m, default `ARM_LAG_WINDOW` of the scripts, 0.006) and
`--bend-spacing M` (m, default `ARM_LAG_SPACING`, 0.001). With `--arm-lag on` the rows take the slower step through
bends (Arm lag at landings and bends: arm IoU 0.841 against 0.812 at the same replay), the touch-down hold (Touch-down
hold: arm IoU 0.851 and head disc IoU 0.791 against 0.841 and 0.674, the replay unchanged; `--touch-dwell 0` gives the
rows without it) and the other holds given; `--arm-lag off` gives the rows without arm lag (the earlier default) and
refuses the other arm-lag options. The `motion` attribute records the settings as `arm_lag` (the `ArmLagSettings`
fields), absent with `--arm-lag off`; records written before `touch_dwell` existed have no such field and correspond
to `touch_dwell` 0. `report_planning.py` and `report_stroke_shapes.py` refuse a `motion` record with `arm_lag` (an
unknown field), as they rebuild plans without it.

Measured on the agent-round setting (Measurements → Arm lag at landings and bends): a landing hold does not change the
arm's ink, because the brush descends vertically above its first contact row (about 18 rows at the same xy) and the arm
has stopped in xy before it lands; a bend hold raises the arm's IoU and bend recall but grows the dragged belly under
ideal tracking (held rows grow the press level); the slow step raises the arm's IoU without changing the replay, more
the more of the path it slows; 1 mm per row on the whole written path closes most of the gap between arm and replay.
The touch-down hold lets every stroke press from its first planned-pressed row and raises the head disc IoU on the arm
without changing the replay (Measurements → Touch-down hold).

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
- End discs (`draw_metrics/stroke_end_overlap.py`): `stroke_end_overlap(ink, glyph, end_points_px, radius_px)` gives
  IoU, precision and recall of the ink against the whole-glyph raster within a disc around each given end point
  (radius 0.04 em: 2.4 mm at 6 cm, 6.0 mm at 15 cm). End points are either the original median ends or the extended
  median ends (`StrokeEnds.median`). The tail width error is the ink width minus the own-outline width across the
  median at stations within 0.01 em of the tail end, with the share of inked stations.
- Stroke-shape score (`draw_metrics/stroke_shape_score.py`, `docs/stroke_shapes.md` → Shape score): per measured
  end, 折 corner and hook of each stroke's ink (`own_stroke_ink`, the parts listed by the stroke's own outline) the
  two-sided tail probability of each feature under a split normal with the BCSS median and quartiles of its category,
  1 at the median and 0.5 at a quartile; part, stroke and glyph scores are means, a part the ink lacks scores 0. It
  sits beside IoU: the BCSS samples score 0.48 on average, the Make Me a Hanzi outlines 0.52, and the ink of the
  agent rounds 0.46–0.54.
- `report_planning.py ends` rebuilds each episode's plan from its `motion` attribute (the technique and its settings
  where recorded; a `motion` without `technique` is `none`) and reports every end measure at both end-point sets
  (`original`, `extended`), per end class (`exposed` / `hidden` heads, `tapered` / `returning` tails, from
  `StrokeEndAnalyzer(StrokeEndSettings.default())` for either technique), with the steps per character, grouped by
  technique ("none", "ends", or "ends(...)" listing the settings that differ from `TechniqueSettings.default()`,
  followed by "+path" for a contact path with `ContactPathSettings.default()` or "+path(...)" for another),
  end points, source and box. It refuses a recorded `end_settings` other than the default, which `GlyphPlanner` uses.
  The groups do not separate brushes or planner modes, so runs of different models or planners are measured in
  separate invocations.
- Contact (`report_planning.py contact`, same inputs as `ends`): the plans are rebuilt as in `ends`, their tips and
  yaw are fed to `BrushInk` of the recorded brush (ideal tracking, `PlanInkReplay`), and for canonical files the stored
  tips `obs/pen_tip_world` with the stored yaw `arrays/yaw` (arm; row t from the observation of row t + 1 and
  `arrays/yaw[t]`, the last row not rebuilt; files written before the yaw was stored are rebuilt with the episode's
  `pen_yaw` on every row; the rebuilt mask is compared with `arrays/paper_mask`). On the row of each body sample the
  contact is `BrushInk.footprint().centre_xy` (the belly centre; the handle axis for the kinematic model). Per sample:
  its distance to the stroke's planned sample polyline (the median the handle follows without a contact path and the
  contact follows with one, extended for `ends`) and to the sample itself; NaN (lifted) without a footprint on the row.
  Corners: the turn at a sample is the angle between the chords over 4 mm of arc before and after it (none within 4 mm
  of an end); a run of samples turning more than 45° holds one vertex (its largest turn); a corner window holds the
  samples from a vertex to 10 mm of arc after it. Per (model, technique, ink, box, source) and the four main sources
  pooled: samples and lifted samples, mean / p95 / max of the distance to the median over all samples, at the vertices
  and in the windows, and of the distance to the own sample.

### `scripts/write_glyphs.py`

Characters × sources (`makemeahanzi` and the registered fonts of the font catalog) × em box sizes, one character
per episode, with `--planner naive|direction`, `--technique none|ends` and `--brush <config>` (the footprint model:
`configs/brush.json` kinematic, `configs/brush_dragged.json` dragged; `summary.json` records the brush as the
`generation` attribute does). With `ends`, the
technique options `--contact-depth`, `--press-step`, `--reverse-length`, `--head-factor`, `--head-dwell-rows`,
`--return-length` and `--tail-hold-rows` set `TechniqueSettings` (defaults `TechniqueSettings.default()`).
`--contact-path` (dragged brush) plans with the contact path, `--arc-threshold-deg` setting its threshold (default
`ContactPathSettings.default()`). `--touch-dwell`, `--landing-dwell`, `--bend-dwell`, `--bend-angle-deg`,
`--bend-window` and `--bend-spacing` set the arm-lag rows (section Arm lag; the slower step through bends and the
touch-down hold by default, none with `--arm-lag off`). `--command-delay N` runs the arm with a
command delay of N control steps (`docs/ur3_generator.md` → Command delay, default 0). `--lean-deg B
--lean-azimuth-deg A` (default 0, 0) lean the handle by B° towards the painter azimuth A° on every row of every arm
episode (`ConstantLeanRunner` in the script, which hands `EpisodeRunner.run` constant lean arrays): the episodes are
leaned (their lean arrays, and `lean`, `lean_azimuth` in `rows.npz`). The replay keeps the handle vertical, so a lean
is refused with `--replay-only` and a leaned run's replay measures are those of the vertical handle.
`--cache-dir` reads registered glyphs through the registration cache. Each episode carries the brush episode keys
plus `arrays/press_depth_planned` (T,), `arrays/yaw_planned` (T,) (rad about world z, pen_yaw + `BrushPlan.yaw`)
and `arrays/stroke_index` (T,), and the attributes `char`, `font`,
`placement` (top-left painter xy, size), `planner`, `motion`, `glyph_overlap`, `replay_overlap`, `clipped_share` and
`width_error`. `motion` (`GlyphPlanner.motion_record`, also in `summary.json`) holds the `MotionSettings` fields,
`technique` ("none" or "ends"), and `technique_settings` and `end_settings` (`TechniqueSettings`,
`StrokeEndSettings`; null for "none"); with a contact path also `contact_path` (`ContactPathSettings`), absent
without one; with arm-lag settings also `arm_lag` (`ArmLagSettings`), absent without them. The file's language is "write the character with a brush"; the character is
the attribute `char`. The episode source is `{"kind": "svg", "path": "glyph:<font>:<char>"}`. A failed registration
skips the job (`failures.json`). `--replay-only` measures the replay ink without the arm and writes no canonical
file. Per-episode measures: `episodes.jsonl`; per sample: `samples.npz`; per row: `rows.npz` (planned and actual
depth, stroke index, `yaw_planned` and `yaw`); per glyph stroke
(`ends.npz`, either technique): the original and extended median end points (painter m), the extension statuses,
the entry and exit kinds, the extensions and the head, body and tail half-widths (m).

### `scripts/brush_episode_video.py`

`brush_episode_video.py <canonical.h5> <episode> <title> <out.mp4>` renders one stored brush episode (`<episode>` a
group under `episodes`, e.g. `ep_0`) as 1520 × 450 frames: header "UR3 brush <title> step i/N" with the recording rate,
then `cam_high` (scaled 2×), the wrist camera (1.5×) and a 400 px top-down panel of the paper around the em box (1 cm
margin). Frame t is observation row t, the state before step t. The top-down ink is the episode's own ink model:
`BrushInk` of the brush scene with the file's generation brush (the footprint model of the recorded brush, section
Footprint model → Model selection), reset before row 0 and updated at row t ≥ 1 with `obs/pen_tip_world[t]`, the tip
after step t − 1, and `arrays/yaw[t − 1]`, the tool yaw after step t − 1 (the episode's `pen_yaw` on every row in files
written before the yaw was stored). While the brush presses, the footprint of that update's last sub-step
(`BrushInk.footprint()`) is drawn from the model's own outline `polygon_xy` in red, with the handle axis `handle_xy` as
a blue dot: the dot is the belly centre for the kinematic model and leads the trailing footprint for the dragged model.
The video runs at twice the control rate (40 fps), holds the last frame for 1 s and is encoded as H.264 yuv420p with
`+faststart` (CRF 23) by the ffmpeg binary of `third_party/BURGER/.venv-lerobot-export` (imageio-ffmpeg). The tip after
the last step is not stored, so the last update is not rebuilt; the script prints the stored press depth after the last
step, the count of pixels where the rebuilt mask differs from `arrays/paper_mask`, both inked pixel counts and the
largest difference between the rebuilt and stored press depth per step.

### Adjustments, diagnostics and refinement rounds

A plan can be revised per stroke after its ink is seen: an adjustment record edits the samples of each stroke before
the press planner inverts their widths and may override the entry and exit kinds; diagnostics measure each stroke's
ink against its target; an agent session or the automatic correction writes the next round's record.

Adjustment (`ur3_draw/brush_planning/stroke_adjustment.py`). `StrokeAdjustment` of one stroke holds K >= 1 station
values of a normal offset (mm) and a width scale, a head and a tail extension (mm) and optional entry and exit kinds.
The stations lie at the arc-length fractions j / (K − 1) of the samples (j = 0 at the head; one value applies to the
whole stroke); between them the values are linear in arc length. `StrokeAdjustment.apply(samples, spacing)`:
1. each sample moves by its offset along the unit normal n = (−t_y, t_x) of the samples' central-difference tangent
   t; in the top-down view n points to the left of the writing direction (up for a stroke written left to right,
   right for one written top to bottom). With every offset 0 the samples do not move;
2. each half-width is multiplied by its width scale;
3. a head or tail extension e continues the samples straight along the end segment by e (e > 0, half-width of the end
   sample) or cuts them short by |e| (e < 0), and the samples are resampled at most `spacing` apart (N = max(2,
   ⌈length / spacing⌉ + 1)); with both extensions 0 they are not resampled.
`GlyphAdjustment.ends` replaces the analyser's entry and exit kinds of a stroke where the adjustment sets them; they
act only with technique `ends`. Bounds, checked on construction (`ValueError`): width scale in [0.5, 1.5], |offset| <=
3 mm, extensions in [−3, 3] mm, as many offsets as scales. `GlyphAdjustment` (font, char, round, author "agent" |
"auto", strokes, note) is saved as JSON with one line per stroke (`save`, `load`; a stroke absent from the record is
not adjusted). `GlyphAdjustment.neutral` gives every stroke offsets 0, scales 1, no extension and no kind override.

Planning with a record: `GlyphPlanner.plan(glyph, placement, adjustment)` passes the record to its builder,
`BrushTargetBuilder.build([(glyph, placement)], [adjustment])` (`target_builder.py`). The builder checks each record
against its glyph (`check_glyph`: a record of another glyph or with a stroke index beyond the glyph's strokes raises
`ValueError`) and plans stroke s of the glyph with the record's adjustment of index s, the stroke's position in the
glyph's stroke order: its `StrokeEnds` are `GlyphAdjustment.ends(s, ...)` of the analyser's, so the technique plans the
record's kinds, and its samples (with technique `ends` the samples over the extended median) are
`GlyphAdjustment.apply(s, ...)` of the profiler's, before the press planner inverts their widths. Without a record the
plan is that of the builder without adjustments; a record without strokes or with neutral adjustments gives the same
arrays, and records with edits give the same arrays as the earlier lookup of the stroke by the identity of its
outline array (Measurements → Refinement rounds).

Diagnostics (`draw_metrics/glyph_diagnostics.py`). `GlyphDiagnostics(cell, brush, stations)` on the grid of the paper
raster; `measure(ink_mask, glyph, placement, plan)` → one `StrokeDiagnostics` per glyph stroke:
- Probe lines across each stroke's own median, at most 0.5 mm apart in arc length, normal to the chord over ±0.5 mm
  (the sign convention of the adjustment's normal). `StrokeWidthProbe` (0.05 mm steps, 10 mm reach) gives the nearest
  run of the stroke's own outline mask, of the whole glyph mask and of the ink on each line.
- A line counts when it crosses the own outline and the whole glyph's run is at most 0.3 mm longer than the own run
  (not at a crossing). The ink lies on the stroke when its run overlaps the own run; its width is then that run's
  length, otherwise 0.
- Per station (K stations at the arc fractions j / (K − 1) of the median, each line to the nearest one): target width
  (mean own run), width error (mean ink width − own run) and offset (mean centre of the ink run − centre of the own
  run along n, over the lines with ink on the stroke); NaN where no line counts. `abs_width_error_mm` is the mean
  |ink width − own run| over the stroke's counted lines.
- Missing ink: own-outline pixels without ink (a pixel of several strokes counts for each). Excess ink: ink pixels
  outside the glyph mask, each attributed to the stroke whose planned samples are nearest.
- Head and tail overlap: `stroke_end_overlap` IoU against the whole glyph in a disc of 0.04 em around the first and
  last point of the stroke's own median.

`overlay(ink_mask, glyph, placement, title)` → an RGB image of the em box (margin 0.06 em), each raster pixel
enlarged so that the box spans at least 720 px (3 × 3 at a 7 cm box): ink on the glyph dark grey, missing ink orange,
excess ink blue, each stroke's own outline green, its median a thin red line with a dot per station, its number
(1-based, writing order) in red at the head; a header with the title, the legend and the offset sign.

Automatic correction: `AutoCorrection(width_gain, offset_gain, hook_tips).adjust(previous, diagnostics, glyph,
placement)` → the record of the next round (author "auto"): per stroke and station with a measure, width scale
s ← s (1 − g_w e / W) (e the width error, W the target width) and offset o_adj ← o_adj − g_o o (o the measured
offset), clipped to the bounds and rounded to 4 decimals; stations without a measure, the extensions and the kinds are
kept. At the hook-tip stations of `hook_tips` (`HookTips`, below) the offset gain is g_o times
`HookTipSettings.offset_factor`; with `hook_tips` None every station has g_o, and records, notes and values are those
of the correction before hook tips existed. With hook tips the record's note also gives the hook-tip settings and the
strokes with a hook tip. `refine_glyphs.py` uses g_w = g_o = 0.5.

Hook tips (`draw_metrics/hook_tips.py`). Bends of a stroke's own median (placed): the median resampled every 0.1 mm;
the turn at a point at arc length s is the angle between the chords from the point at s − `bend_window` to it and from
it to the point at s + `bend_window` (none within `bend_window` of either end); a run of points turning by at least
`bend_angle` gives one bend, at its largest turn. The tail station (j = K − 1) of a stroke is a hook tip when a bend
lies between it and the station before it (arc fraction of the bend at least (K − 2) / (K − 1)): the stroke ends in a
hook shorter than one station interval, so the tail station's offset moves the hook across its bend. No other station
is a hook tip. `HookTips(settings, stations).stations(glyph, placement)` gives one (K,) bool array per stroke. With
45° over 2 mm and 5 stations the hook tips of 永我心天风大 at 7 and 15 cm are the tail stations of 永 2 (横折钩), 我 3
(竖钩), 我 5 (斜钩), 心 2 (卧钩) and 风 2 (横斜钩); their last bends lie 7.2–12.9 mm before the end at 7 cm (14–22 % of the
stroke), the last bends of the other strokes with a bend (永 3, 永 4, 我 6, 天 3, 大 2) 16.8–58.8 mm (61–92 %).

`scripts/refine_glyphs.py` runs rounds for characters × sources of one run directory `--out-dir`, one record per glyph
and round, `adjustments/<font>_<char>_r<round>.json`, each round judged by one ink: the ink under ideal tracking
(`PlanInkReplay` on `BrushInk`, no arm) or the ink of the arm. Round r plans with record r (em box `--size`, default
7 cm, centred on the canvas centre; brush `--brush`, default `configs/brush.json`; `--planner`, default direction;
technique `ends` with `TechniqueSettings.default()` except `--reverse-length`, `--return-length` and `--head-factor`,
defaults those of `TechniqueSettings.default()`; `ADOPTED_MOTION`; with `--contact-path`, dragged brush only, the
contact path with `ContactPathSettings.default()`, else none; with `--arm-lag on|off`, `--touch-dwell`,
`--landing-dwell`, `--bend-dwell`, `--bend-angle-deg`, `--bend-window`, `--bend-spacing` the arm-lag rows of section Arm
lag: by default the slow step through bends and the touch-down hold, none with `--arm-lag off`), takes the ink of
the plan (ink `replay`: the replay; ink `arm`: the paper mask of the plan's episode on the arm), and writes under
`rounds/r<r>/` (ink `arm`: `rounds/r<r>_arm/`) the overlay `<font>_<char>_overlay.png`, the diagnostics
`<font>_<char>_diagnostics.json` and a Markdown table `<font>_<char>_diagnostics.md` (glyph measures; the record's
note; per stroke the entry and exit kinds of `StrokeEndAnalyzer(StrokeEndSettings.default())` and of the record, head
and tail IoU, missing and excess pixels; per station target width, width error, offset and the record's scale and
offset; the fields and bounds of the next record), and one line per glyph in `measures.jsonl`: the ink (`replay` or
`arm`), IoU, precision, recall, mean |width error| (over the counted lines of all strokes), mean |offset| (station
offsets weighted by their inked lines), mean head and tail disc IoU over the strokes, missing and excess pixels, rows.
An agent writes one line per stroke into the record's note: the stroke's number and name, the kinds it chose and the
reason of its edits.
Modes:
- `auto --rounds N`: round 0 with a neutral record (the unrefined plan), then rounds 1 … N with the
  `AutoCorrection` of the previous record and its diagnostics. `--hook-tips on|off` (default `HOOK_TIPS`, on) and
  `--hook-tip-factor F` (default `HOOK_TIP_FACTOR`, 0) set its hook tips: with `on` bends from `HOOK_TIP_ANGLE_DEG`
  (45°) over `HOOK_TIP_WINDOW` (2 mm) and the offset factor F, so by default the offsets at hook tips are kept
  (Measurements → Hook tips in the automatic correction); with `off` no hook tips, the correction before them. The
  other modes refuse both options. `invocations.jsonl` records the hook-tip settings as `hook_tips` (null without).
- `prepare --round R`: round R with record R (round 0: a neutral record with author "agent" is written first), then
  the template of round R + 1 (record R with round R + 1, author "agent", empty note) for an agent session to edit.
- `next --round R`: round R + 1 with the edited record R + 1, then the template of round R + 2.
- `arm --round R --name NAME`: record R of every glyph judged by the arm. No template is written.
`--ink replay|arm` (modes `auto`, `prepare`, `next`; mode `arm` refuses it): the ink that judges every round of the
invocation; without it, `replay`, so the diagnostics and the next record come from the ideal replay as before the
option existed. Arm rounds (mode `arm` and `--ink arm`) run on the brush rig (`DrawingRig` and its `EpisodeRunner`, the
rig of `write_glyphs.py`: `MUJOCO_GL=egl`, cameras at 180 × 320 and 240 × 320, and 12,288 + 512 MiB of free GPU
memory at the start, else it stops) and need `--name NAME`: every arm round of the invocation is one episode, in the
order run (`auto`: per glyph rounds 0 … N), of one canonical file `data/generated/ur3/brush_refine/<NAME>.canonical.h5`
(never overwritten), carrying `arrays/press_depth_planned`, `arrays/yaw_planned`, `arrays/stroke_index` and the
attributes `char`, `font`, `placement`, `planner`, `motion`, `adjustment` (the record as saved) and `glyph_overlap`;
the episode metrics (tip error, IK, contacts, limits) go to `rounds/r<r>_arm/episodes.jsonl` and the `measures.jsonl`
line has ink `arm`. With `--ink arm` the records an invocation reads or writes are checked before the rig is built.
The rig stays built for the whole invocation, so an `auto --ink arm` run holds the GPU for all its rounds; each
episode starts from the reset of the environment at the IK solution of its first target.
An existing record is never overwritten; `invocations.jsonl` holds each invocation's arguments and the brush, planner
and motion records.

### Stroke programs

A stroke program is a glyph's plan written as keypoints that an agent edits directly: per stroke an ordered list of
positions with the press depth, the handle's twist and tilt, dwells and the speed. `ProgramCompiler` turns it into rows
that run where a `BrushPlan` runs (`PlanInkReplay`, `EpisodeRunner.run`), with a lean and an azimuth per row for a
tilted handle. The builder's plan exports to a program that compiles back to its rows bit for bit, and to a simplified
program of few keypoints per stroke; technique macros write 逆锋入笔 / 藏锋, 顿笔, 回锋 and 折笔 as keypoints, and tilt
macros write 侧锋入笔 / 切锋, 侧点 and 捺 铺毫 with leans whose press follows a depth rule (section Tilt techniques). A run's
process, what the arm and the bristles did at each keypoint, is measured from the ink model rebuilt row by row; several
variants of a glyph's program run side by side with per-stroke measures, and a program composes from a chosen variant
per stroke. Beside IoU, every run scores the shapes of the ink's stroke ends, 折 corners and hooks against the
brush-written BCSS statistics (stroke-shape score).

Files: `ur3_draw/brush_planning/` `stroke_program.py` (schema, JSON), `program_frame.py` (glyph frame against the
painter frame), `program_rows.py` (rows and poses), `program_contact.py` (contact strokes), `program_compiler.py`,
`program_export.py`, `technique_macros.py`, `tilt_macros.py`, `lean_depth.py`, `program_compose.py`; `draw_metrics/`
`program_overlay.py`, `ink_trace.py` (the ink model's state per row), `program_episode.py` (a stored program episode),
`program_process.py` (process measures), `process_table.py`, `hook_feet.py`, `variant_table.py`,
`glyph_stroke_shapes.py`, `stroke_shape_score.py`, `bcss_shape_reference.py`, `shape_score_table.py` (the stroke-shape
score); `scripts/program_glyphs.py`.

Frame and units. Positions are millimetres in the glyph frame: origin at the em box's top-left corner, x to the right
and y down in the top-down view (the view of `arrays/paper_mask`, `cam_high` and the overlays), x_mm = em x · size,
y_mm = em y · size. The em box is placed as `GlyphPlanner.placement` places it (centred on the canvas centre, side
`size_mm`): painter x = top-left x + y_mm / 1000, painter y = top-left y + x_mm / 1000.

| Keypoint field | Unit | Meaning |
|---|---|---|
| `x_mm`, `y_mm` | mm | position: the ink contact (contact positions) or the handle where its axis meets the paper plane (handle positions; the tip site for a vertical handle) |
| `depth_mm` | mm | press depth below the paper top; 0 touching, negative in the air above the paper |
| `twist_deg` | deg | handle twist about its own axis from `CanvasConfig.pen_yaw`, counter-clockwise in world xy, in [−90, 90]; compiled to `yaw` |
| `lean_deg` | deg | handle lean from vertical, in [0, 90); 0 is the vertical handle |
| `azimuth_deg` | deg | direction in the painter xy plane towards which the handle's top leans, from painter +x towards +y (in the view 0° points down, 90° right) |
| `dwell` | rows | rows held at the keypoint once it is reached |
| `step_mm` | mm | largest move per row on the segment into the keypoint, in xy distance and in depth change (2 mm per row is 4 cm/s); null: one row |

A stroke (`StrokeProgram`) has `stroke` (the glyph stroke it writes, 0-based in the glyph's stroke order; several
program strokes may write one glyph stroke), `positions` ("contact" or "handle"), `air` ("auto": the compiler adds the
travel, approach and lift-off; "explicit": the keypoints hold every row, air rows included) and its keypoints. A
contact stroke has auto air, depths ≥ 0 and a path of nonzero length; a dot pressed in place is a handle stroke. A
contact stroke takes two options, which JSON holds after `air` only when they differ from their defaults; at the
defaults the rows are those of before the options existed:

| Stroke option | Default | Meaning |
|---|---|---|
| `arc_margin_mm` | 0 | its corner arcs swing the handle at the lag of the arc's depth plus this margin (mm) from the planted contact, outside the lag circle |
| `air_twist_kept` | false | its touch-down takes the kept deflection turned counter-clockwise by its first keypoint's twist minus the twist of the row before it, the turn the air travel gives the lifted bunch (`set_yaw` while lifted); false: the kept deflection as the previous stroke left it | The
program (`GlyphProgram`) holds `font`, `char`, `size_mm`, `author` ("export" | "agent"), `note`, the air moves and
contact landing (`ProgramMotion`: `lift_height_mm`, `approach_height_mm`, `travel_step_mm`, `approach_step_mm`,
`rise_step_mm`, `touch_dwell`, `plunge_step_mm`, `arc_step_mm`, `arc_threshold_deg`) and the strokes in writing order.
JSON has one keypoint per line and every key is required; the 横折钩 of 永 in the simplified export, shortened:

```json
{"stroke": 1, "positions": "contact", "air": "auto", "keypoints": [
 {"x_mm": 20.409, "y_mm": 21.958, "depth_mm": 1, "twist_deg": 0, "lean_deg": 0, "azimuth_deg": 0, "dwell": 0, "step_mm": null},
 {"x_mm": 24.287, "y_mm": 21.879, "depth_mm": 2.426, "twist_deg": 0, "lean_deg": 0, "azimuth_deg": 0, "dwell": 0, "step_mm": 2},
 {"x_mm": 34.524, "y_mm": 52.859, "depth_mm": 4.454, "twist_deg": 0, "lean_deg": 0, "azimuth_deg": 0, "dwell": 0, "step_mm": 2},
 {"x_mm": 32.413, "y_mm": 59.767, "depth_mm": 5.997, "twist_deg": 0, "lean_deg": 0, "azimuth_deg": 0, "dwell": 0, "step_mm": 1},
 {"x_mm": 23.533, "y_mm": 55.869, "depth_mm": 1, "twist_deg": 0, "lean_deg": 0, "azimuth_deg": 0, "dwell": 4, "step_mm": 2}
]}
```

Exact numbers. Positions and depths are decimals: read from JSON as `Decimal` and converted in exact decimal
arithmetic (80 significant digits) with one rounding to float64 (`ProgramFrame`), from the shortest decimals (`repr`)
of the placement's corner and the paper top. The inverse writes the exact decimal difference to a painter float, so a
painter float written into a program compiles back to itself. Millimetres held as float64 cannot do this: the painter y
of the canvas centre is 4.4e-16 m, a float near 35 mm resolves 7e-18 m, and dividing by 1000 alone misses about 2 % of
the floats of every binade. The other values are floats.

Compiler: `ProgramCompiler(canvas, brush, model).compile(program)` → `ProgramPlan` (`model`: the brush's planning
footprint model). Each stroke becomes a list of handle targets: one per keypoint for handle positions, the rows of
`ContactStrokeLayout` (below) for contact positions. Rows per stroke:
1. air "auto": travel at the lift height to above the first target (the episode starts there), descent to the
   approach height, slow approach to the paper top (to the first target's height when it lies in the air), and
   `touch_dwell` rows held there; air "explicit": nothing (the first keypoint of a program starts the episode);
2. per target the rows into it: n = ⌈max(|xy move|, |depth change|) / step⌉ rows (one with step null), linear in
   position, depth and pose, the last exactly at the target; then `dwell` rows held at it;
3. air "auto": rise to the approach height at `rise_step_mm` per row, then to the lift height.
The air moves use the arithmetic of `BrushTargetBuilder`. Poses: twist and lean are linear between keypoints, the
azimuth turns the shorter way and an end with lean 0 takes the other end's azimuth; the travel rows move the pose to
the next stroke's first, the descent and lift-off rows hold it. Per row: depth max(0, paper top − z), the program
stroke's running number while pressed (−1 in the air), `yaw` = radians(twist), `lean`, `azimuth` (rad). Refused
(`ValueError`): a keypoint deeper than the brush's `max_depth`, contact positions without the dragged model.

Lean. The rows above place the handle axis where it meets the paper plane: for a contact stroke the dragged model's
lean anchor A, which the contact pursues (section Brush in the scene → Lean), for a handle stroke the keypoints'
positions. The IK places the tip site, d tan β from the anchor against the lean, so every pressed row with a lean
β > 0 moves its xy by −t d tan β, t = (cos φ, sin φ) of its azimuth and d its planned depth (clipped to `max_depth`);
rows in the air and vertical rows keep their xy, and a program without a lean compiles to the rows it gave before, bit
for bit. A contact stroke's keypoints therefore stay where the contact runs at any lean.

Contact strokes (`ContactStrokeLayout`, the dragged model; lag r(d) = lag_touch + k_lag min(d, max_depth)):
1. contact samples: the segment into a keypoint is split as in step 2 into samples on the straight line between the
   keypoints (depth and pose linear); a keypoint at the previous one's position adds rows held at that sample, its
   depth ramped in at most `step` per row (a press or a lift in place); `dwell` adds held rows;
2. the handle rows of section Contact path: touch-down at h = c_0 − r(d_t) u with the kept deflection u (the planning
   model's after `reset` for the first contact stroke, then the model's deflection after the previous contact
   stroke's last pressed row: −t of that row for a vertical handle, for a leaned one the direction from the ferrule's
   xy F = A + t (0.03 sin β − d tan β) through the contact, which the rise holds at the last contact sample; after a
   handle stroke the reverse of its last pressed move at any lean; with `air_twist_kept` turned by the twist change
   of the travel), the swing about c_0, the plunge at
   `plunge_step_mm`, per sample its
   `ContactPathPlanner` row, its held rows (handle at c_k + r(d′) t_k) and its corner-arc rows (a turn above
   `arc_threshold_deg`, rows `arc_step_mm` apart, at the lag plus the stroke's `arc_margin_mm`), the rise in place;
3. a corner arc swings at the depth and in the pose of the sample's last row: its own, or the last held row's when a
   press or a lift in place comes before the turn (顿笔 or 提 before 折, a twist or lean set there is kept through the
   turn); when the segment into the sample has a step below the arc
   spacing, the move into each arc row is split into rows of at most that step, as the builder splits the arc rows of
   a sample at its slow step.
Between keypoints the contact path is straight, so a turn concentrates at its keypoint: at or below the arc threshold
the handle turns its lead within a row and the contact is pulled off the path by an amount growing with the turn. A
slow stretch is written as keypoint steps (contact samples 1 mm apart), not as the builder's split of the handle moves
between 2 mm samples. Twist rotates the pressed contact (`set_yaw`); the contact-path compensation does not include
it.

Export (`ProgramExporter`):
- `dense`: every row of the builder's plan a keypoint in handle positions, one row each.
  `BrushTargetBuilder.painter_rows` gives the rows before their conversion to BURGER's frame, i.e. the exact floats. Air
  "explicit": every row; air "auto": per stroke the rows from its first pressed row up to the row from which the
  compiler's lift-off gives the plan's following rows; the travel, approach, touch-down hold and lift-off are the
  compiler's.
- `simplified`: few keypoints per stroke from the written paths (`BrushTargetBuilder.written_strokes`: the written
  samples, the depth of their rows, the rows held at each, the slow-step samples), in contact positions for a plan with
  a contact path, else in handle positions. Kept samples: the first and the last, every sample with held rows and the
  sample after a press, every reversal (consecutive moves more than 90° apart), the ends of the slow-step stretches,
  and between them the samples that Ramer–Douglas–Peucker keeps on (x_mm, y_mm, depth_mm) within the tolerance
  (`--tolerance-mm`, default 0.2 mm). Positions and depths are rounded to 1 µm; each segment takes the plan's step
  (2 mm, 1 mm where the plan takes the slow step); held rows become the sample's dwell and keypoints at its position (a
  press ramp with its dwell is one keypoint). The simplification is position and depth linear between kept samples.

Technique macros (`TechniqueMacros`, glyph frame; a body is a stroke's keypoints written forward, its path the
polyline through them):

| Macro | Keypoints | With `StrokeTechniquePlanner`'s values |
|---|---|---|
| `hidden_entry(body, reverse_mm, depth_mm, step_mm, press_mm, press_step_mm, press_dwell)`, 逆锋入笔 / 藏锋 | land on the path `reverse_mm` ahead of its start A at `depth_mm`, optionally press in place there (GUO25), move back along the path to A through the body keypoints passed; the body follows forward from A | `reverse_mm` the arc length of the touch-down sample q, `depth_mm` = `contact_depth`: the entry rows q, q − 1 … 1 |
| `press(at, depth_mm, step_mm, dwell)`, 顿笔 | a keypoint at `at`'s position that presses (or lifts) in place to `depth_mm`, `step_mm` per row, then holds `dwell` rows | d_h = min(`head_factor` × inverted depth, `max_depth`), `press_step`, `head_dwell_rows`: the press rows after sample p |
| `return_exit(body, return_mm, step_mm)`, 回锋 | back along the path from its end by `return_mm`, keypoint j of n at the path's depth there × (1 − j / n) | `return_mm` the arc length back to the last return sample: the return rows |
| `fold_arc(corner, into_xy, out_xy, radius_mm, step_mm)`, 折笔 in handle positions | the handle on the circle of `radius_mm` (the lag) about the planted contact from the incoming to the outgoing direction, ⌈radius · turn / step⌉ keypoints | the corner-arc rows of `ContactPathPlanner`; a turning keypoint of a contact stroke gets them from the compiler |

A tail hold (`tail_hold_rows`) is a keypoint's dwell. The technique planner takes the samples nearest to its lengths;
the macros take lengths and interpolate where a length falls between keypoints.

Overlay: `ProgramOverlay(cell, brush).image(program, plan, frame, glyph, ink_mask, title)` draws the program over the
glyph outline, and over the ink when given (coloured as `GlyphDiagnostics.overlay`): per stroke the compiled path
(contact samples, or the pressed handle rows) in black and a contact stroke's pressed handle rows in grey; keypoints as
discs growing with the depth, yellow (touching) to dark red (8 mm and deeper), air keypoints as blue rings; the keypoint
numbers per stroke (every tenth above 40 keypoints), several at one position joined by "/"; the stroke number in a red
box ("2:s3" when program stroke 2 writes glyph stroke 3); an arrowhead on each segment longer than 1.5 mm in the
direction of travel; a square and "xN" for N dwell rows; "t±deg" for a twist and an arrow towards the lean's azimuth.

Process diagnostics. `InkTracer(ink, frame, canvas, brush).trace(tips, yaw, lean, azimuth, rows)` resets the brush
scene's `BrushInk` and updates it once per row, as `scripts/brush_episode_video.py` rebuilds an episode's ink: for an
arm episode (`ProgramEpisode`) row t with `obs/pen_tip_world[t + 1]`, the tip after step t, and `arrays/yaw[t]`,
`arrays/lean[t]`, `arrays/lean_azimuth[t]` (vertical without lean arrays), rows 0 … T − 2 (the tip after the last step
is not stored); for the ideal replay the replay's tips and the planned pose. After each update it reads the footprint of
the update's last sub-step (`BrushInk.footprint`): the contact c (belly centre), the handle axis at the paper plane, the
deflection u, the belly radius ρ, the bristle reach R (belly centre to bristle tip) and the press level
p = (ρ / (k_width d) − 1) / (press_ratio − 1), d = min(depth, `max_depth`) (NaN for the kinematic model). The rebuilt
paper mask and press depths are compared with the run's and the result heads the process table. `ProcessMeter`
measures, at the row each keypoint compiles to (`CompiledStroke.keypoint_rows`), in glyph-frame mm, "left" being the
left of the writing direction in the top-down view (the sign of the diagnostics' offsets):

| Column | Meaning |
|---|---|
| kp, row, Δrows, dwell | keypoint number (1-based, as in the overlay), its row, the rows since the previous keypoint, its dwell |
| depth plan / exec / leave | planned and executed press depth at the row; the executed depth after the keypoint's dwell rows, where the next segment starts |
| tip lag / cross | executed minus planned tip along the planned motion m (lag > 0: behind) and across it (> 0: left); m is the chord from the latest earlier row of the stroke whose planned tip lies more than 1 µm away |
| contact lag / cross | executed contact minus the keypoint along and across the contact direction m_c (contact stroke: from the latest earlier keypoint at another position; handle stroke: m) |
| miss @ late | closest approach of the executed contact path (the polyline through the rows' contacts within ±10 rows) to the keypoint, and the fractional row, relative to the keypoint's, at which the path first comes within 0.05 mm of it; none for a keypoint planned at depth 0 |
| u° | deflection from trailing (−m_c), positive when the bristle tip points left; 0 trailing, ±180 leading |
| p / leave, ρ / R | press level at the row and after the dwell rows; belly radius and bristle reach |
| twist, lean, azimuth plan / exec | for a stroke with a planned twist or lean (an azimuth where its lean is at least 0.1°) |

Per stroke the table's heading gives its rows, its pressed rows, the mean tip error over its traced pressed rows and
the largest tip lag, |cross|, contact miss and |depth error| over its keypoints. `ProgramOverlay.image(…, process)`
adds the process layer: the executed contact path (magenta), at each keypoint the executed contact at its row (a ring
joined to the keypoint), the bristle tick from that contact along u to the bristle tip (brown) and the tip error as an
arrow from the keypoint (black); the keypoint discs are filled by the tip lag (white 0, red 4 mm behind, blue 2 mm
ahead), their radius still the depth.

Variants. A variant is one program of a glyph, labelled by its file stem `<font>_<char>_<label>`. The variants of one
invocation run one after another; on the arm each is one episode on one rig, and an episode's ink, tips and depths do
not depend on the episodes before it, only its camera images may, by 1 of 255 in a few pixels (sections Measurements →
Stroke programs and Process diagnostics and variant trials). `VariantTable` gives per glyph the glyph measures of every
variant and per glyph stroke and variant the head, tail and foot discs, missing and excess pixels, mean |width error|
and the process summary (pressed rows, largest tip lag, |cross|, contact miss and |depth error| over the keypoints of
the program strokes writing it). The foot disc (`HookFeet`) is defined for a stroke whose median's last bend from 45°
over 2 mm lies in the last quarter of its arc: the disc of 0.04 em around the outline vertex furthest along the limb's
direction into that bend, within 0.1 em of it (the foot of section Measurements → Agent rounds with stroke programs); on
永我心天风大 these are the five hook strokes with the same feet.

Composition. `ProgramComposer.compose(variants, choice, note)` takes variants of one font, character, em box and
`ProgramMotion`, each with auto air and its program strokes in non-decreasing glyph-stroke order, and a variant per
glyph stroke (every glyph stroke the variants write); the composed program (author "agent") writes the glyph strokes in
their order, each with the program strokes of its chosen variant. Air between strokes: for every auto stroke the
compiler adds the travel at lift height from the previous stroke's lift-off, the approach, the touch-down hold and the
lift-off, so strokes of different variants join without rows of their own; an explicit-air stroke holds air rows
written for its own predecessor and is refused. A contact stroke's touch-down and swing follow the deflection kept from
the composed program's previous stroke, so they can differ from those in its variant; its rows from its first keypoint
to its lift-off are its variant's (`compose` checks them).

`scripts/program_glyphs.py` (`--brush`, `--cache-dir`; outputs under `--out-dir`, each invocation's arguments in
`invocations.jsonl`):
- `export --chars --fonts` with the planner options of `refine_glyphs.py` (`--size`, `--planner`, `--reverse-length`,
  `--return-length`, `--head-factor`, `--contact-path`, the arm-lag options) and `--tolerance-mm`:
  `programs/<font>_<char>_dense.json` (air explicit) and `_simple.json`; the dense program is compiled from its file and
  compared with the builder's plan, `export.jsonl` records the rows, keypoints and comparison, and the export stops on a
  difference;
- `compile --programs`: `compiled/<stem>.npz` (painter rows, targets, depth, stroke index, yaw, lean, azimuth);
- `replay --programs`: the ink under ideal tracking (`PlanInkReplay`; a program with a lean on any row passes every
  row's planned lean and azimuth to `InkModel.update(tip, yaw, lean, azimuth)`, otherwise the vertical handle as
  before); `replay/<stem>_overlay.png`, `_ink.png` (the paper mask) and
  `_diagnostics.json` (glyph measures and `GlyphDiagnostics.measure_paths` per glyph stroke, excess ink attributed to
  the compiled paths), `_shape.md` and `_shape.json` (the stroke-shape score, below), one line in `measures.jsonl`;
- `arm --programs --name`: one episode per program on the brush rig, in
  `data/generated/ur3/brush_program/<NAME>.canonical.h5` (never overwritten; `arrays/press_depth_planned`,
  `arrays/yaw_planned`, `arrays/stroke_index`, attributes `char`, `font`, `placement`, `program` (its JSON text) and
  `glyph_overlap`); the outputs of `replay` for the arm's ink under `arm_<NAME>/` with `episodes.jsonl`, and the
  replay IoU of the same rows in `measures.jsonl`. It needs `MUJOCO_GL=egl` and 12,288 + 512 MiB of free GPU memory.
  The runner gets every row's twist, lean and azimuth (`EpisodeRunner.run(sequence, index, yaw, lean, azimuth)`): a
  program with a lean on any row runs as a leaned episode (the ink reads the simulated tool's lean, the episode
  records `arrays/lean_planned`, `lean_azimuth_planned`, `lean`, `lean_azimuth`), one without as before leans existed;
- `overlay --programs [--ink-mask]`: `overlay/<stem>.png`;
- `--process` (`replay`, `arm`): per program `<stem>_process.md` (the table), `_process.json` (every measure and the
  executed contact path per stroke) and `_process.png` (the overlay with the process layer) in the ink's directory; on
  the arm from the episode in memory;
- `--variants` (`replay`, `arm`; implies `--process`): `variants.md` and `variants.json` in the ink's directory; a
  program whose stem is not `<font>_<char>_<label>` is refused;
- `replay --name NAME`: the replay's outputs under `replay_<NAME>/` instead of `replay/` (`--variants` with `replay`
  needs it);
- `process --episodes FILE...`: the process outputs of every episode of canonical files written by `arm`, in
  `process_<file name>/<font>_<char>_ep_<k>_process.*`; the episode's program must compile to its commanded rows (row
  count, targets, planned depths and stroke indices bit for bit), rows whose stored planned yaw or lean differ from
  today's compile are counted in the notes and the stored ones are used, and the file's brush record must be
  `--brush`; beside them `<font>_<char>_ep_<k>_shape.{md,json}`, and the stdout line per episode carries the glyph IoU
  and shape score;
- `compose --programs --choice JSON --name NAME`: `programs/<font>_<char>_<NAME>.json` (never overwritten) from the
  variants and the choice file, `{"<glyph stroke from 1>": "<variant label>", …}`; one line per program stroke in
  `compose.jsonl`: its variant and whether its rows from its first keypoint to its lift-off equal its variant's.
Without `--process` and `--variants` the outputs are those of before these options (`invocations.jsonl` lines list the
new options).

Stroke-shape score (`replay`, `arm`, `process`; definition, reference and calibration in `docs/stroke_shapes.md` →
Shape score). Per program, every glyph stroke is measured on its own outline and on the ink (`GlyphStrokeShapes`: the
outline's median, body width and limb segmentation; the ink attributed with `own_stroke_ink`) and scored against
`BCSS_REFERENCE`; the outline lists each stroke's parts, a part the ink lacks scores 0, and the outline is also scored
on its own parts. The outline's shapes and score are measured once per glyph and placement in an invocation. Outputs,
added to those above:
- `<stem>_shape.md` (`ShapeScoreTable`): the glyph IoU, precision and recall, the glyph score and its part counts,
  and per scored feature of each stroke its value and score with the outline's in parentheses, the BCSS median
  [interquartile range] and the signed distance z; the unscored parts with their reasons (no category: heads of 撇,
  点, 提, 捺 and tails of 捺, 提; direction outside the category's range; a limb out of range);
- `<stem>_shape.json`: `iou`, `precision`, `recall`, `reference`, `missing_rule` and the `GlyphShapeScore` record
  (`score`, `parts`, `missing`, `unscored`, `strokes` with their parts and features), and `target`, the outline's own
  record;
- `measures.jsonl`, the stdout line of `replay` / `arm` and the `measures` of `_diagnostics.json`: `shape_score`,
  `shape_parts` and `shape_missing` after the earlier fields;
- `variants.md`: a last column "Shape" in the glyph table (the glyph score) and in the stroke table (the stroke score,
  "–" for a stroke without a counted part); `variants.json`: `shape_score` per variant and `shape` per stroke.
Every other output is byte-equal to master's (`8c7d178`): `replay --variants` of the 28 round-3 variant programs and
`process` of `var2_r3` gave 158 byte-equal files, 31 equal once the new fields are removed (28 `_diagnostics.json`,
`measures.jsonl`, `variants.json`, `variants.md`) and 68 new `_shape.*` files
(`runs/brush/shape_score/identity/`, `scripts/compare_identity.py`). The score adds about 20 ms per program to
`replay` (28 programs: 10.3 s against 9.7 s); `process` of six episodes takes 2.4 s with it.

### Tilt techniques

Tilt macros (`TiltMacros`, `ur3_draw/brush_planning/tilt_macros.py`) write tilted-brush techniques into contact
strokes as keypoints with leans; a depth rule (`LeanDepthRule`, `ur3_draw/brush_planning/lean_depth.py`) gives the
press of a leaned keypoint so that the leaned footprint's band keeps the vertical handle's width (ISSUE-065). Nothing
else calls them: programs, exports and episodes without them are unchanged (Measurements → Agent rounds with tilt
techniques). They are meant for the dragged model with the leaned footprint (`configs/brush_dragged_lean.json`, section
Leaned footprint).

Geometry. Glyph frame (mm, x right, y down). A body is a stroke's keypoints written forward with the depths planned for
the vertical handle; s is the arc length along its polyline, and the heading of a keypoint is the direction of the
segment into it from the latest earlier keypoint at another position (the first: towards the next). The lean direction
t of a program azimuth φ is the glyph vector (sin φ, cos φ). The handle's top leans towards t, so the bristle tip points
away from it: across the motion the belly's round edge lies on the side of t and the tip's edge on the other side;
along the motion the tip lengthens and the belly widens (section Leaned footprint). `TiltMacros.azimuth(m,
relative_deg)` turns a motion direction m clockwise in the view by `relative_deg`: 0 leans the top forward along the
motion, +90 to the right of the motion (the tip on its left), −90 to its left.

| Macro | Parameters | Keypoints |
|---|---|---|
| `lean_span(body, span, rule, compensated, centre)` | `LeanSpan(start, full, end, stop, lean, azimuth)` (arc lengths, mm) | lean 0 up to start, rising linearly to `lean` at full, held to end, falling to 0 at stop; keypoints inserted at the four arc lengths inside segments (a boundary within 0.1 mm of a keypoint moves onto it; position and depth linear, dwell 0, the step of the segment); the keypoints of the span take its lean and azimuth, then `compensate` |
| `side_entry(body, cut_xy, cut_mm, lean, azimuth, land_depth, head_depth, straighten_mm, step, rule, compensated, centre, press_mm)`, 侧锋入笔 / 切锋 → 中锋 | rounds: cut 1.5 mm at 45° (down-right), lean to the writer's lower right (azimuth 45°), land at 1 mm, step 0.5 mm | land leaned at L = A − `cut_mm` ĉ (A the body's first keypoint), cut along ĉ to A pressing to `head_depth` (A's depth when None), turn into the body at A (the compiler's corner arc above the arc threshold), straighten to vertical over `straighten_mm` of the body: the span (0, 0, `cut_mm`, `cut_mm` + `straighten_mm`). `press_mm` moves L, A and the straightening keypoints towards the lean side across the body's first heading, fully up to A and fading to 0 at the end of the straightening (a keypoint inserted there) |
| `side_dot(body, lean, azimuth, straighten_mm, rule, compensated, centre)`, 侧点 | rounds: 6–10°, ±45° from the dot's direction or along it | the dot leaned from its landing to its deepest keypoint (its 顿, at s_p), straightened over `straighten_mm` after it: the span (0, 0, s_p, s_p + `straighten_mm`); a straightening longer than the dot holds the lean through its 回锋 and the lean returns in the air |
| `spread_foot(body, ramp_mm, hold_mm, lean, azimuth, straighten_mm, rule, compensated, centre)`, 捺 铺毫 | rounds: 4–10° across the foot | the lean rises over `ramp_mm` before the foot (the deepest keypoint, at s_f), holds `hold_mm`, falls over `straighten_mm` through the 出锋 while the body lifts: the span (s_f − `ramp_mm`, s_f, s_f + `hold_mm`, s_f + `hold_mm` + `straighten_mm`) |
| `compensate(body, rule, centre, indices)` | — | the depth rule on the leaned keypoints `indices` (None: all); with `centre` each also moves by minus the band shift along its heading's left normal |

Positions and depths that the macros write are rounded to 1 µm, leans to 0.001°. A pressed keypoint of a span whose lean
leads the anchor against its heading by more than half the lag is refused (`check_leans`, `LeanDepthRule.anchor_lead`
= k_o tan β max(0, −t · m) / r(d)): the anchor runs ahead of the contact once that lead reaches the lag, and the tip
flips (ISSUE-061). Rows between keypoints and lifted keypoints are not checked.

Depth rule. In steady drag along m at depth d (Dragged-contact model; `max_depth` clips d) the contact trails the lean
anchor A by the lag r(d) = lag_touch + k_lag d, c = A − r m, the press level is 0, the ferrule lies over
F = A + t k_o tan β with k_o = L cos β − d (L the 30 mm tuft length), and the deflection is u = (c − F) / |c − F|. With the
leaned footprint, β_u = β (−u · t) scales the belly radius ρ = k_width d (1 + width_gain β_u) and the tip reach
R = k_tip d (1 + tip_gain β_u), and the belly is the oblique section (`SectionShape` of section β) centred at
c + ρ offset t; without it the belly is the disc k_width d and R = k_tip d. The band is the footprint's extent across m,
with n the unit normal of m:

W(d, β) = max(e + h, (c + R u) · n) − min(e − h, (c + R u) · n), e = (c + ρ offset t) · n,
h = ρ √((along (t · n))² + (across (t⊥ · n))²).

At β = 0 it is the dragged swept width 2 k_width d. The rule takes the depth d′ with W(d′, β) = 2 k_width d by bisection
on [0, `max_depth`] (W grows with d); a lean that narrows the band even at `max_depth` gives `max_depth`; at β = 0 the
depth is unchanged. The band's centre lies (left − right) / 2 from the contact (`band_shift_mm`, positive to the left of
m): towards the tip side for a lean across, towards the belly side for a lean to 45°. The rule holds for steady drag; at
a touch-down, a press in place or a corner it gives the steady depth too.

Checks (`runs/brush/tilt_rounds/check/`):
- Against the model itself (`check_lean_depth.py`: `DraggedFootprintModel` dragged 160 mm along a heading at 0.25 mm per
  update, the extent of its last footprint polygon across the heading), depths 2–8 mm, leans 0–20°, lean directions
  along, ±45° and ±90°, both brush configurations: the closed form differs by at most 15.3 µm (the model's sampled polygon
  lies up to 9.6 µm inside the ellipse at lean 0), and the model's width at the rule's depth is 0.998–1.000 of
  2 k_width d. The band edges and the tip's side, in the cases compared (d 5 mm, 10°, across both ways and to 45°),
  agree with the model's to 1 µm.
- Width ratios W(d, β) / d with the leaned footprint: along 10 / 20°, d 8 mm: 1.111 / 1.277; across: 1.101 / 1.668; at
  d 4 mm across 1.382 / 1.916 (the probe strokes of section Leaned footprint: 1.11 / 1.27, 1.10 / 1.66, 1.36 / 1.89).
- Rule depths, leaned footprint, for planned depths 4 / 8 mm: along 10°: 3.60 / 7.20 mm; to 45° at 10 / 15 / 20°:
  3.58 / 3.22 / 2.77 and 7.20 / 6.65 / 6.06 mm; across at 10 / 15 / 20°: 2.71 / 2.28 / 2.01 and 6.78 / 5.01 / 4.20 mm.
  Without the leaned footprint only the tip's sweep widens the band: across at 15 / 20° and 8 mm, 6.97 / 6.42 mm.
- Glyph replay at a constant lean (`replay_lean_rule.py`: the measurement of section Leaned footprint, LXGW WenKai
  永我心天风大 at 7 cm, every pressed tip moved so that the anchor lies on the plan, lean towards azimuth 45°; the rule
  applied per row with the row's heading). Mean IoU (vertical 0.913) and inked pixels against the vertical handle's:

| β (°) | Leaned footprint | Leaned footprint, depth rule | Option off | Option off, depth rule |
|---|---|---|---|---|
| 5 | 0.914 (1.056) | 0.904 (1.005) | 0.911 (1.010) | 0.908 (0.999) |
| 10 | 0.868 (1.177) | 0.886 (1.003) | 0.902 (1.036) | 0.896 (0.993) |
| 15 | 0.796 (1.313) | 0.881 (1.010) | 0.893 (1.052) | 0.891 (0.996) |
| 20 | 0.716 (1.474) | 0.875 (1.018) | 0.887 (1.065) | 0.887 (1.000) |

  The rule keeps the ink area within 2 % of the vertical handle's at every lean and brings the leaned footprint's IoU
  from 0.868 / 0.796 / 0.716 to 0.886 / 0.881 / 0.875 at 10 / 15 / 20°. What remains against the vertical 0.913 is the
  shape of the leaned band (an edge pushed out by the tip, the other by the belly) and the transients after each
  touch-down and turn. At 5° the planner's depths gave 5.6 % more ink and the higher IoU, which the rule takes back.

Arm execution of lean changes (`lean_tracking.py`, every pressed row of the leaned arm episodes of the agent rounds
below; the tip's residual after the arm's common delay of 1.45 rows, section Agent rounds with process diagnostics and
variants):

| Planned lean change (° per row) | Rows, round 1 / rounds 2–3 | Executed − planned lean, median, round 1 / rounds 2–3 (°) | Tip residual, median / 90th percentile (mm), round 1; rounds 2–3 | Across the motion, median / 90th percentile (mm), round 1; rounds 2–3 |
|---|---|---|---|---|
| 0, vertical rows | 4,993 / 8,165 | 0.00 / 0.00 | 0.26 / 0.58; 0.26 / 0.58 | 0.13 / 0.40; 0.12 / 0.40 |
| up to 1, leaned rows | 674 / 2,164 | 0.00 / 0.00 | 0.26 / 0.72; 0.26 / 0.65 | 0.17 / 0.48; 0.15 / 0.43 |
| 1–2 | 120 / 139 | +1.31 / +1.19 | 0.34 / 0.85; 0.33 / 0.54 | 0.22 / 0.64; 0.22 / 0.48 |
| 2–3.5 | 125 / 93 | +1.92 / +1.84 | 0.58 / 1.09; 0.47 / 0.98 | 0.37 / 0.88; 0.27 / 0.72 |
| above 3.5 | 13 / 0 | +3.04 | 0.72 / 1.19 | 0.66 / 0.75 |

The arm follows a lean that changes by up to 1° per row as it follows the vertical handle; faster changes lag by about
2° and double the tip's residual, most of it across the motion. A lean is therefore set in the air before the touch-down
(the travel rows turn the pose to the stroke's first keypoint) and changed on the paper by at most about 1° per row,
0.5° per mm at 2 mm per row.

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
    def depths(self, samples: StrokeSamples, model: FootprintModel) -> np.ndarray: ...
    def profile(self, samples: StrokeSamples, model: FootprintModel) -> PressProfile: ...

# ur3_draw/brush_planning/stroke_ends.py
StrokeEndSettings(tangent_arc, profile_spacing, body_span, head_reach, tail_reach, hidden_ratio, tapered_ratio)
StrokeEnds(median, head_extension, tail_extension, head_status, tail_status, head_tangent, tail_tangent, entry, exit,
           head_half_width, body_half_width, tail_half_width)  # em
EntryKind: EXPOSED, HIDDEN; ExitKind: TAPERED, RETURNING; ExtensionStatus: EXTENDED, ON_OUTLINE, OUTSIDE, FOLDS_BACK
class StrokeEndAnalyzer:
    def __init__(self, settings: StrokeEndSettings) -> None: ...
    def analyze(self, stroke: GlyphStroke) -> StrokeEnds: ...

# ur3_draw/brush_planning/stroke_technique.py
TechniqueSettings(contact_depth, press_step, reverse_length, head_factor, head_dwell_rows, return_length,
                  tail_hold_rows)  # TechniqueSettings.default()
TechniqueRows(xy: np.ndarray, depth: np.ndarray)  # (K, 2) painter m, (K,) m
TechniquePath(entry_kind, exit_kind, entry, press, hold, returning)  # sample indices
StrokeTechnique(path, samples, profile, entry, body, sample_rows, exit)
class StrokeTechniquePlanner:
    def __init__(self, settings: TechniqueSettings) -> None: ...
    def plan(self, samples: StrokeSamples, ends: StrokeEnds, em: float, planner: PressPlanner,
             model: FootprintModel) -> StrokeTechnique: ...
    def path(self, samples: StrokeSamples, ends: StrokeEnds, em: float) -> TechniquePath: ...
    def entry_rows(self, samples: StrokeSamples, path: TechniquePath) -> TechniqueRows: ...
    def body_rows(self, samples: StrokeSamples, path: TechniquePath, inverted: PressProfile, depth: np.ndarray,
                  max_depth: float) -> tuple[TechniqueRows, np.ndarray]: ...
    def exit_rows(self, samples: StrokeSamples, path: TechniquePath, depth: np.ndarray) -> TechniqueRows: ...

# ur3_draw/brush_planning/contact_path.py
ContactPathSettings(arc_threshold_deg)  # ContactPathSettings.default(): 35 deg
ContactRows(handle_xy: np.ndarray, depth: np.ndarray, sample_of_row: np.ndarray, arc: np.ndarray)  # (M, 2), (M,) x 3
class ContactPathPlanner:
    def __init__(self, spacing: float, arc_threshold_deg: float) -> None: ...  # threshold in [0, 180)
    def handle_rows(self, contact_xy: np.ndarray, depth: np.ndarray, lag: np.ndarray) -> ContactRows: ...
    def arc_directions(self, start: np.ndarray, turn: float, radius: float) -> np.ndarray: ...  # (n, 2) unit
    @staticmethod
    def signed_angle(a: np.ndarray, b: np.ndarray) -> float: ...  # rad, (-pi, pi], a reversal is +pi

# ur3_draw/brush_planning/target_builder.py
MotionSettings(spacing, travel_step, lift_height, approach_height, approach_step, plunge_step, rise_step,
               dwell_steps, depth_lead_steps)
ArmLagSettings(touch_dwell, landing_dwell, bend_dwell, bend_angle, bend_window,
               bend_spacing)  # rows, rows, rows, rad, m, m | None
DEFAULT_BEND_ANGLE_DEG = 45.0; DEFAULT_BEND_WINDOW = 0.002  # m; the scripts' defaults of the bend options
PlannedStroke(glyph, stroke, samples, profile, rows)
BrushPlan(targets_burger, depth, stroke_index, strokes, yaw)  # yaw (T,) rad offset from CanvasConfig.pen_yaw
WrittenStroke(glyph, stroke, xy, depth, held, slow, body)  # written path: (K, 2) m, (K,) m, K x (H,) m, (K,) bool, (N,)
class BrushTargetBuilder:
    def __init__(self, profiler: StrokeProfiler, planner: PressPlanner, model: FootprintModel,
                 canvas: CanvasConfig, motion: MotionSettings, technique: StrokeTechniquePlanner | None = None,
                 ends: StrokeEndAnalyzer | None = None,
                 contact_path: ContactPathPlanner | None = None,  # planner.config.dragged set
                 arm_lag: ArmLagSettings | None = None) -> None: ...  # None: no arm-lag rows
    def build(self, glyphs: list[tuple[Glyph, GlyphPlacement]],
              adjustments: list[GlyphAdjustment | None] | None = None) -> BrushPlan: ...  # one record per glyph
    def painter_rows(self, glyphs: list[tuple[Glyph, GlyphPlacement]],
                     adjustments: list[GlyphAdjustment | None] | None = None
                     ) -> tuple[np.ndarray, tuple[PlannedStroke, ...]]: ...  # (T, 3) UR3 painter rows of `build`
    def written_strokes(self, glyphs: list[tuple[Glyph, GlyphPlacement]],
                        adjustments: list[GlyphAdjustment | None] | None = None) -> tuple[WrittenStroke, ...]: ...
    def bend_samples(self, xy: np.ndarray) -> np.ndarray: ...  # (B,) int bend samples of a written path (K, 2)

# ur3_draw/brush_planning/glyph_planner.py
class GlyphPlanner:
    def __init__(self, cell: Workcell, motion: MotionSettings, planner_mode: str,
                 technique: TechniqueSettings | None = None,
                 contact_path: ContactPathSettings | None = None,
                 arm_lag: ArmLagSettings | None = None) -> None: ...
    planner_record: dict[str, str | int]  # the `planner` episode attribute
    motion_record: dict[str, object]  # the `motion` episode attribute
    def placement(self, size: float) -> GlyphPlacement: ...
    def plan(self, glyph: Glyph, placement: GlyphPlacement,
             adjustment: GlyphAdjustment | None = None) -> BrushPlan: ...  # builder.build([...], [adjustment])

# ur3_draw/brush_planning/stroke_adjustment.py
@dataclass(frozen=True)
class StrokeAdjustment:
    stroke: int                          # index in the glyph's stroke order
    normal_offset_mm: tuple[float, ...]  # per station, + to the left of the writing direction, |v| <= 3
    width_scale: tuple[float, ...]       # per station, multiplies the half-width, in [0.5, 1.5]
    head_extend_mm: float                # in [-3, 3]
    tail_extend_mm: float                # in [-3, 3]
    entry: EntryKind | None              # None keeps the analyser's kind
    exit: ExitKind | None
    @staticmethod
    def neutral(stroke: int, stations: int) -> "StrokeAdjustment": ...
    def apply(self, samples: StrokeSamples, spacing: float) -> StrokeSamples: ...
@dataclass(frozen=True)
class GlyphAdjustment:
    font: str; char: str; round: int; author: str  # "agent" | "auto"
    strokes: tuple[StrokeAdjustment, ...]; note: str
    @staticmethod
    def neutral(font: str, char: str, round_: int, author: str, stroke_count: int,
                stations: int) -> "GlyphAdjustment": ...
    @staticmethod
    def load(path: Path) -> "GlyphAdjustment": ...
    def save(self, path: Path) -> None: ...
    def stroke(self, index: int) -> StrokeAdjustment | None: ...
    def apply(self, stroke: int, samples: StrokeSamples, spacing: float) -> StrokeSamples: ...
    def ends(self, stroke: int, stroke_ends: StrokeEnds) -> StrokeEnds: ...
    def check_glyph(self, font: str, char: str, stroke_count: int) -> None: ...

# ur3_draw/brush_planning/stroke_program.py
ProgramKeypoint(x_mm, y_mm, depth_mm, twist_deg, lean_deg, azimuth_deg, dwell,
                step_mm)  # Decimal x 3 (glyph frame mm), float x 3 (deg), int (rows), float | None (mm)
    @staticmethod
    def of(x_mm, y_mm, depth_mm, twist_deg=0.0, lean_deg=0.0, azimuth_deg=0.0, dwell=0,
           step_mm=None) -> "ProgramKeypoint": ...  # from floats
    def moved(self, x_mm, y_mm) -> "ProgramKeypoint": ...
    def with_values(self, depth_mm, dwell: int, step_mm: float | None) -> "ProgramKeypoint": ...
StrokeProgram(stroke, positions, air, keypoints, arc_margin_mm=0.0,
              air_twist_kept=False)  # positions "contact" | "handle", air "auto" | "explicit"; options of contact strokes
ProgramMotion(lift_height_mm, approach_height_mm, travel_step_mm, approach_step_mm, rise_step_mm, touch_dwell,
              plunge_step_mm, arc_step_mm, arc_threshold_deg)
@dataclass(frozen=True)
class GlyphProgram:
    font: str; char: str; size_mm: Decimal; author: str; note: str  # author "export" | "agent"
    motion: ProgramMotion; strokes: tuple[StrokeProgram, ...]
    @staticmethod
    def load(path: Path) -> "GlyphProgram": ...  # loads(text) for the text
    def save(self, path: Path) -> None: ...  # dumps() for the text
    def check_glyph(self, font: str, char: str, stroke_count: int) -> None: ...
    def with_strokes(self, strokes: tuple[StrokeProgram, ...], author: str, note: str) -> "GlyphProgram": ...

# ur3_draw/brush_planning/program_frame.py
class ProgramFrame:
    def __init__(self, placement: GlyphPlacement, paper_top_z: float) -> None: ...
    def painter_xy(self, x_mm: Decimal, y_mm: Decimal) -> np.ndarray: ...  # (2,) m, exact decimal transform
    def painter_z(self, depth_mm: Decimal) -> float: ...
    def glyph_xy(self, painter_xy: np.ndarray) -> tuple[Decimal, Decimal]: ...  # painter_xy(glyph_xy(p)) == p
    def depth_mm(self, z: float) -> Decimal: ...  # painter_z(depth_mm(z)) == z
    @staticmethod
    def metres(mm: float | Decimal) -> float: ...  # millimetres(m) -> Decimal is the exact inverse

# ur3_draw/brush_planning/program_compiler.py
CompiledStroke(program_stroke, stroke, positions, first_row, last_row, keypoint_rows, path_xy)
ProgramPlan(painter, targets_burger, depth, stroke_index, yaw, lean, azimuth,
            strokes)  # (T, 3) m x 2, (T,) m, int, rad x 3; a row plan of `PlanInkReplay`
class ProgramCompiler:
    def __init__(self, canvas: CanvasConfig, brush: BrushConfig, model: FootprintModel) -> None: ...
    def placement(self, program: GlyphProgram) -> GlyphPlacement: ...
    def frame(self, program: GlyphProgram) -> ProgramFrame: ...
    def compile(self, program: GlyphProgram) -> ProgramPlan: ...

# ur3_draw/brush_planning/program_export.py
class ProgramExporter:
    def __init__(self, canvas: CanvasConfig) -> None: ...
    @staticmethod
    def motion(motion: MotionSettings, arm_lag: ArmLagSettings | None,
               contact_path: ContactPathSettings | None) -> ProgramMotion: ...
    def dense(self, font: str, char: str, placement: GlyphPlacement, painter: np.ndarray, stroke_index: np.ndarray,
              glyph_strokes: list[int], motion: ProgramMotion, air: str) -> GlyphProgram: ...
    def simplified(self, font: str, char: str, placement: GlyphPlacement, written: tuple[WrittenStroke, ...],
                   motion: ProgramMotion, positions: str, spacing: float, slow_spacing: float | None,
                   plunge_step: float, tolerance_mm: float) -> GlyphProgram: ...

# ur3_draw/brush_planning/technique_macros.py
class TechniqueMacros:  # static methods, glyph-frame mm
    def hidden_entry(body, reverse_mm: float, depth_mm, step_mm: float | None, press_mm=None, press_step_mm=None,
                     press_dwell: int = 0) -> list[ProgramKeypoint]: ...
    def press(at: ProgramKeypoint, depth_mm, step_mm: float, dwell: int) -> ProgramKeypoint: ...
    def return_exit(body, return_mm: float, step_mm: float | None) -> list[ProgramKeypoint]: ...
    def fold_arc(corner: ProgramKeypoint, into_xy: np.ndarray, out_xy: np.ndarray, radius_mm: float,
                 step_mm: float) -> list[ProgramKeypoint]: ...
    def arc_lengths(body) -> np.ndarray: ...  # (K,) mm along the body's path

# ur3_draw/brush_planning/lean_depth.py
SteadyFootprint(width_mm, left_mm, right_mm, tilt_rad, deviation_deg)  # across the heading, glyph mm; edges from the
                                                                     # contact; deviation of u from -m, + tip left
class LeanDepthRule:  # the dragged model's steady drag under a lean (section Tilt techniques)
    def __init__(self, brush: BrushConfig) -> None: ...  # needs `brush.dragged`
    @staticmethod
    def lean_dir(azimuth_deg: float) -> np.ndarray: ...  # (2,) glyph-frame unit vector
    def steady(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> SteadyFootprint: ...
    def depth_mm(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float: ...
    def anchor_lead(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float: ...
    def band_shift_mm(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float: ...

# ur3_draw/brush_planning/tilt_macros.py
LeanSpan(start_mm, full_mm, end_mm, stop_mm, lean_deg, azimuth_deg)  # .lean_at(s) -> deg, .boundaries()
class TiltMacros:  # static methods, glyph-frame mm; `rule` a LeanDepthRule of the brush
    def azimuth(direction_xy: np.ndarray, relative_deg: float) -> float: ...
    def arc_lengths(body) -> np.ndarray: ...
    def headings(body) -> np.ndarray: ...  # (K, 2) unit
    def deepest(body) -> int: ...
    def check_leans(body, indices, rule) -> None: ...  # ValueError: anchor lead above MAX_LEAD (0.5)
    def compensate(body, rule, centre: bool, indices=None) -> list[ProgramKeypoint]: ...
    def lean_span(body, span: LeanSpan, rule, compensated: bool, centre: bool) -> list[ProgramKeypoint]: ...
    def side_entry(body, cut_xy, cut_mm, lean_deg, azimuth_deg, land_depth_mm, head_depth_mm, straighten_mm, step_mm,
                   rule, compensated, centre, press_mm=0.0) -> list[ProgramKeypoint]: ...
    def side_dot(body, lean_deg, azimuth_deg, straighten_mm, rule, compensated, centre) -> list[ProgramKeypoint]: ...
    def spread_foot(body, ramp_mm, hold_mm, lean_deg, azimuth_deg, straighten_mm, rule, compensated,
                    centre) -> list[ProgramKeypoint]: ...

# ur3_draw/brush_planning/program_compose.py
ProgramVariant(label: str, program: GlyphProgram)
ComposedProgram(program: GlyphProgram, sources: tuple[tuple[str, int], ...])  # per program stroke (label, index)
class ProgramComposer:
    @staticmethod
    def compose(variants: tuple[ProgramVariant, ...], choice: dict[int, str], note: str) -> ComposedProgram: ...
        # choice: glyph stroke (0-based) -> variant label

# ur3_draw/brush_planning/plan_replay.py
class PlanInkReplay:
    def __init__(self, canvas: CanvasConfig, frame: PainterFrame) -> None: ...
    def tips_world(self, plan: BrushPlan) -> np.ndarray: ...  # (T, 3)
    def yaws(self, plan: BrushPlan) -> np.ndarray: ...  # (T,) rad, pen_yaw + plan.yaw
    def replay(self, plan: BrushPlan, ink: InkModel, lean: np.ndarray | None = None,
               lean_azimuth: np.ndarray | None = None) -> InkRecord: ...  # (T,) rad each, both or neither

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

# draw_metrics/glyph_diagnostics.py
@dataclass(frozen=True)
class StrokeDiagnostics:
    stroke: int
    target_width_mm: np.ndarray; width_error_mm: np.ndarray; offset_mm: np.ndarray  # (K,) per station, NaN: none
    lines: np.ndarray; inked_lines: np.ndarray  # (K,) int
    abs_width_error_mm: float; missing_px: int; excess_px: int; head_overlap: float; tail_overlap: float
    def to_record(self) -> dict[str, object]: ...
class GlyphDiagnostics:
    def __init__(self, cell: Workcell, brush: BrushConfig, stations: int) -> None: ...
    def masks(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, list[np.ndarray]]: ...
    def measure(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement,
                plan: BrushPlan) -> tuple[StrokeDiagnostics, ...]: ...  # measure_paths of the plan's samples
    def measure_paths(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement,
                      paths: tuple[StrokePath, ...]) -> tuple[StrokeDiagnostics, ...]: ...
    def overlay(self, ink_mask: np.ndarray, glyph: Glyph, placement: GlyphPlacement, title: str) -> np.ndarray: ...
StrokePath(stroke, xy)  # glyph stroke index, (N, 2) painter m: the planned points that excess ink is attributed to
class AutoCorrection:
    def __init__(self, width_gain: float, offset_gain: float,
                 hook_tips: HookTips | None) -> None: ...  # gains in (0, 1]; None: no hook tips
    def adjust(self, previous: GlyphAdjustment, diagnostics: tuple[StrokeDiagnostics, ...], glyph: Glyph,
               placement: GlyphPlacement) -> GlyphAdjustment: ...

# draw_metrics/program_overlay.py
class ProgramOverlay:
    def __init__(self, cell: Workcell, brush: BrushConfig) -> None: ...
    def image(self, program: GlyphProgram, plan: ProgramPlan, frame: ProgramFrame, glyph: Glyph,
              ink_mask: np.ndarray | None, title: str,
              process: ProgramProcess | None = None) -> np.ndarray: ...  # (H, W, 3) uint8; with the process layer

# draw_metrics/ink_trace.py
InkTrace(rows, traced, tip_xyz, depth, contact_xy, anchor_xy, bristle_dir, radius, reach, press_level, twist, lean,
         azimuth, paper_mask)  # (T, ...) painter m / rad per row, NaN lifted or not traced; the rebuilt raster
class InkTracer:
    def __init__(self, ink: BrushInk, frame: PainterFrame, canvas: CanvasConfig, brush: BrushConfig) -> None: ...
    def trace(self, tips_world: np.ndarray, yaw: np.ndarray, lean: np.ndarray | None, azimuth: np.ndarray | None,
              rows: int) -> InkTrace: ...  # (N, 3) world m, (N,) rad; N <= rows

# draw_metrics/program_episode.py
@dataclass(frozen=True)
class ProgramEpisode:  # commanded rows (targets_world, depth_planned, yaw_planned, lean_planned, azimuth_planned,
                       # stroke_index) and executed ones (tip_world, yaw, lean, azimuth, press_depth, paper_mask)
    program: GlyphProgram; program_text: str
    @staticmethod
    def of(obs: dict[str, np.ndarray], arrays: dict[str, np.ndarray], program_text: str) -> "ProgramEpisode": ...
    @staticmethod
    def load(path: Path, group: str) -> "ProgramEpisode": ...
    @staticmethod
    def program_of(path: Path, group: str) -> GlyphProgram: ...
    @staticmethod
    def brush_record(path: Path) -> dict[str, object]: ...
    @staticmethod
    def groups(path: Path) -> list[str]: ...
    def rows(self) -> int: ...
    def ink_inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]: ...

# draw_metrics/program_process.py
PlannedRows(tip_xyz, depth, twist, lean, azimuth)  # .of_replay(plan, replay, frame), .of_episode(episode, frame,
                                                   # pen_yaw)
KeypointProcess(keypoint, row, rows_from_previous, dwell, position_mm, depth_planned_mm, depth_mm, depth_leave_mm,
                tip_lag_mm, tip_cross_mm, contact_mm, contact_lag_mm, contact_cross_mm, contact_miss_mm,
                contact_late_rows, bristle_deg, press_level, press_leave, radius_mm, reach_mm, tip_error_mm,
                bristle_dir, twist_planned_deg, twist_deg, lean_planned_deg, lean_deg, azimuth_planned_deg,
                azimuth_deg)  # glyph-frame mm, deg; .to_record()
StrokeProcess(program_stroke, stroke, positions, first_row, last_row, pressed_rows, tip_error_mean_mm,
              tip_lag_max_mm, tip_cross_max_mm, contact_miss_max_mm, depth_error_max_mm, posed, keypoints,
              contact_path_mm)
ProgramProcess(rows, traced, strokes)
class ProcessMeter:
    def __init__(self, placement: GlyphPlacement) -> None: ...
    def glyph_mm(self, painter_xy: np.ndarray) -> np.ndarray: ...  # (N, 2) painter m -> glyph-frame mm
    def measure(self, program: GlyphProgram, plan: ProgramPlan, planned: PlannedRows,
                trace: InkTrace) -> ProgramProcess: ...

# draw_metrics/process_table.py
class ProcessTable:
    @staticmethod
    def markdown(title: str, notes: list[str], process: ProgramProcess) -> str: ...

# draw_metrics/hook_feet.py
HookFootSettings(bend_angle, bend_window, tail_fraction, reach_em)  # rad, m, in (0, 1], em; .default()
class HookFeet:
    def __init__(self, settings: HookFootSettings) -> None: ...
    def feet(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray | None, ...]: ...  # painter m
    @staticmethod
    def overlaps(ink_mask: np.ndarray, glyph_mask: np.ndarray, feet: tuple[np.ndarray | None, ...],
                 raster: PaperRaster, origin_xy: np.ndarray, radius_px: float) -> np.ndarray: ...  # (S,) NaN: none

# draw_metrics/variant_table.py
VariantStroke(stroke, head, tail, foot, missing_px, excess_px, abs_width_error_mm, pressed_rows, tip_lag_max_mm,
              tip_cross_max_mm, contact_miss_max_mm, depth_error_max_mm, shape)  # shape: stroke score, NaN: none
VariantMeasures(label, program, font, char, iou, precision, recall, replay_iou, rows, missing_px, excess_px,
                shape_score, strokes)
class VariantTable:
    @staticmethod
    def strokes(diagnostics: tuple[StrokeDiagnostics, ...], feet: np.ndarray, process: ProgramProcess,
                shape: GlyphShapeScore) -> tuple[VariantStroke, ...]: ...
    @staticmethod
    def markdown(title: str, glyphs: list[list[VariantMeasures]]) -> str: ...

# draw_metrics/glyph_stroke_shapes.py, stroke_shape_score.py, bcss_shape_reference.py, shape_score_table.py:
# docs/stroke_shapes.md -> Shape score -> Interface

# draw_metrics/hook_tips.py
HookTipSettings(bend_angle, bend_window, offset_factor)  # rad, m, in [0, 1]
class HookTips:
    def __init__(self, settings: HookTipSettings, stations: int) -> None: ...
    settings: HookTipSettings
    def stations(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, ...]: ...  # (K,) bool per stroke
    def bends(self, median: np.ndarray) -> list[float]: ...  # arc lengths (m) of the bends of a placed median
```

State ownership: `BrushPlan` owns the planned depth and yaw offset per row and is written only by
`BrushTargetBuilder.build`. An adjustment record (`<run>/adjustments/<font>_<char>_r<round>.json`) is written once, by
an agent session or by `refine_glyphs.py` (`AutoCorrection`, neutral round-0 records and templates), and read by
`GlyphPlanner.plan`; `GlyphPlanner` applies a record and never chooses its values.
With the direction term, `PressPlanner` resets the footprint model it is given before and after the simulation.
The planning footprint model is `GlyphPlanner`'s own instance (`build_footprint_model(cell.brush, INK_SUBSTEP_DT)`),
separate from the one `BrushInk` stamps with.
`StrokeEnds` and `StrokeTechnique` are computed per stroke and not stored; the technique and its settings of an
episode are its `motion` attribute. With a contact path the deflection kept between strokes is predicted inside one
`build` (from the planning model after `reset`, then from the plan's own rows) and not stored; the contact path
settings of an episode are `motion.contact_path`.
A stroke program (`<run>/programs/<font>_<char>_<name>.json`) is written by `ProgramExporter` or by an agent and read by
`ProgramCompiler`, which never changes it; `ProgramPlan` owns the rows of a program, with the per-row lean and azimuth,
and is written only by `ProgramCompiler.compile`. A program episode's `program` attribute is the program's JSON text.
A composed program is written once by `program_glyphs.py compose` (`ProgramComposer`) and never overwritten. `InkTrace`
and `ProgramProcess` are computed per run from the run's tips and not stored beyond the process outputs; `InkTracer`
resets the `BrushInk` it is given (the invocation's replay ink, never the rig's).

### Measurements

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090 (other users' jobs held 5.0–5.6 GB of the device). Six
episode processes or eight replay processes ran at once (load average up to 7 on 32 threads). Raw output:
`runs/brush/planning/` (`pen_regression/`, `replay/`, `robot/`, `arc_issue009_head.json`, `images/`,
`brush_fitted.json`). Episodes: `data/generated/ur3/phase4_planning/grid_<brush>_<planner>_<size cm>_<font>.canonical.h5`.

Character set (25): 永 你 好 世 界 plus 一 二 人 口 山 中 心 水 木 月 天 风 东 书 学 我 爱 道 德 赢 (1–17 strokes).
Sources: `makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc`; `zhi_mang_xing` as a stress case
(心 fails registration there). Brush parameters: `configs/brush.json` ("default") and the Phase 3 fit to flex_qs
("fitted": k_radius 0.202, k_tail 0.431, turn_length 7.93 mm, the rest as default;
`runs/brush/planning/brush_fitted.json`).

#### Pen regression after the rig move

`generate_ur3.py svg --limit 3` (alarm_clock, apple, backpack; 4,808 steps) with the script before the move and with
`DrawingRig.build`, in the same checkout path: all 39 datasets and all 55 attributes are equal byte for byte
(`runs/brush/planning/pen_regression/pen_regression.json`). Against the Phase 1 baseline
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
after the first 15 mm of travel (`runs/brush/planning/arc_issue009_head.json`):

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
(`runs/brush/planning/robot/lag_*`):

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

`runs/brush/planning/images/` (永 你 好 世 界 per source, crops of the paper mask around the em box; glyph pixels
the ink misses are tinted):
- `sim_6cm/<source>.png`, `sim_15cm/<source>.png`: glyph raster, simulated ink (direction, default brush), and the
  `cam_high` and wrist frames of the last row;
- `direction_vs_naive_6cm/`, `direction_vs_naive_15cm/`: glyph, direction, naive;
- `default_vs_fitted_6cm/`: glyph, default brush, fitted brush (direction).

#### Stroke-end technique

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090 (no other GPU jobs; up to 15 replay or 10 episode
processes at once), default brush, direction planner. Raw output: `runs/brush/technique_eval/phase2/` (`bitwise/`,
`stroke_plots/`, `grid15/`, `arm6/`, `images_15cm/`); arm episodes of `none` and the default:
`data/generated/ur3/technique_phase2/arm6_{none,h4_ret0_contact10}_<source>.canonical.h5`. The end discs here were
computed by `runs/brush/technique_eval/phase2/scripts/end_eval.py`, which applies `report_planning.py`'s `EndMeasurer` and
`EndReport` to plans rebuilt with the recorded technique. On those two arm runs `report_planning.py ends` gives the
same values (5,840 numeric fields of the `none` and default rows, both end-point sets, arm and ideal ink; largest
difference 0; `runs/brush/technique_eval/phase5/check/phase2_arm6.json`). The whole-glyph IoU of the rebuilt plans equals the
stored `replay_overlap` and `glyph_overlap` in every episode.

Bitwise check: `--technique none` against the planner of commit `1a87bc9` (before the technique), 永你好世界 × the
four main sources × 6 and 15 cm × naive and direction planner: 80 plans, 45,927 rows; all 5,360 arrays
(`targets_burger`, `depth`, `stroke_index`, and per stroke the samples, the six `PressProfile` fields and the sample
rows) are bitwise equal (`bitwise/baseline_master_1a87bc9.npz`).

Per-stroke rows (`stroke_plots/strokes_all.png`, Make Me a Hanzi, 15 cm; painter x, y and depth against row for
`none`, the default, and reverse 1 b, head factor 1.2, return 1 b): 永 stroke 1 (`EXPOSED` / `TAPERED`), 永 stroke 0
(`EXPOSED` / `RETURNING`), 永 stroke 3 (`HIDDEN` / `TAPERED`), 中 stroke 0 (`HIDDEN` / `RETURNING`). `none` plunges at
the original median start, dwells and rises from the original median end. The technique touches down at the extended
head at the contact depth and runs to the extended tail, where the depth falls to the contact depth; `HIDDEN` adds
the dwell at the press sample, `RETURNING` the hold at the end cap, `TAPERED` the hold at the tip. The variant adds 2
reverse rows from inside the stroke back to the head end, a 3–4-row press ramp to 1.2 d_p and 1–2 return rows.

Ideal tracking (`grid15/`): 50 GB2312 level-1 characters (seed 0, `chars50_seed0.txt`) × the four main sources at
15 cm, `--replay-only`, 198 episodes per setting (订 and 识 fail registration in Noto Serif SC). End discs of 0.04 em
around the extended median ends; 1,897 heads (552 `HIDDEN`) and 1,897 tails (540 `TAPERED`) per setting. Settings
are reverse (b) / head factor / head dwell rows / return (b), with contact 0.5 mm and 2 tail hold rows unless stated:

| Setting | Whole glyph IoU / P / R | Head disc | Tail disc | `HIDDEN` heads P / R | `TAPERED` tails P / R | `RETURNING` tails P / R | Tail disc, original ends | Steps / char |
|---|---|---|---|---|---|---|---|---|
| `none` | 0.854 / 0.967 / 0.879 | 0.766 / 0.873 / 0.862 | 0.757 / 0.955 / 0.767 | 0.836 / 0.909 | 0.907 / 0.633 | 0.974 / 0.820 | 0.819 / 0.985 / 0.828 | 955 |
| 0 / 0.8 / 2 / 1 | 0.862 / 0.967 / 0.889 | 0.792 / 0.878 / 0.895 | 0.816 / 0.977 / 0.831 | 0.832 / 0.924 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 885 |
| 0 / 1.0 / 2 / 1 | 0.862 / 0.967 / 0.889 | 0.793 / 0.878 / 0.895 | 0.816 / 0.977 / 0.831 | 0.832 / 0.925 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 877 |
| 0 / 1.2 / 2 / 1 | 0.861 / 0.964 / 0.890 | 0.781 / 0.860 / 0.904 | 0.816 / 0.977 / 0.831 | 0.774 / 0.953 | 0.956 / 0.755 | 0.985 / 0.862 | 0.849 / 0.981 / 0.862 | 885 |
| 0.5 / 0.8 / 2 / 1 | 0.862 / 0.967 / 0.888 | 0.790 / 0.878 / 0.892 | 0.816 / 0.977 / 0.831 | 0.832 / 0.913 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 887 |
| 0.5 / 1.0 / 2 / 1 | 0.862 / 0.967 / 0.888 | 0.790 / 0.878 / 0.892 | 0.816 / 0.977 / 0.831 | 0.832 / 0.914 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 879 |
| 0.5 / 1.2 / 2 / 1 | 0.861 / 0.964 / 0.889 | 0.781 / 0.862 / 0.901 | 0.816 / 0.977 / 0.831 | 0.780 / 0.944 | 0.956 / 0.755 | 0.985 / 0.862 | 0.849 / 0.981 / 0.862 | 887 |
| 1 / 0.8 / 2 / 1 | 0.861 / 0.967 / 0.887 | 0.788 / 0.878 / 0.888 | 0.816 / 0.977 / 0.831 | 0.833 / 0.900 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 889 |
| 1 / 1.0 / 2 / 1 | 0.861 / 0.967 / 0.887 | 0.788 / 0.878 / 0.888 | 0.816 / 0.977 / 0.831 | 0.833 / 0.900 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 881 |
| 1 / 1.2 / 2 / 1 | 0.860 / 0.964 / 0.889 | 0.781 / 0.865 / 0.897 | 0.816 / 0.977 / 0.831 | 0.788 / 0.932 | 0.956 / 0.755 | 0.985 / 0.862 | 0.849 / 0.981 / 0.862 | 889 |
| 0 / 1.0 / 2 / 0 | 0.862 / 0.967 / 0.889 | 0.793 / 0.878 / 0.895 | 0.816 / 0.977 / 0.831 | 0.832 / 0.925 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 872 |
| 0 / 1.0 / 2 / 2 | 0.862 / 0.967 / 0.889 | 0.793 / 0.878 / 0.895 | 0.817 / 0.977 / 0.831 | 0.832 / 0.925 | 0.956 / 0.755 | 0.986 / 0.862 | 0.849 / 0.981 / 0.862 | 888 |
| 0 / 1.0 / 0 / 1 | 0.862 / 0.967 / 0.889 | 0.793 / 0.878 / 0.895 | 0.816 / 0.977 / 0.831 | 0.832 / 0.925 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 871 |
| 0 / 1.0 / 2 / 1, hold 0 | 0.862 / 0.967 / 0.889 | 0.793 / 0.878 / 0.895 | 0.816 / 0.977 / 0.831 | 0.832 / 0.925 | 0.956 / 0.755 | 0.986 / 0.861 | 0.849 / 0.981 / 0.862 | 857 |
| 0 / 1.0 / 2 / 1, contact 1.0 mm | 0.862 / 0.966 / 0.889 | 0.790 / 0.872 / 0.897 | 0.815 / 0.963 / 0.840 | 0.829 / 0.927 | 0.928 / 0.777 | 0.976 / 0.865 | 0.848 / 0.971 / 0.868 | 889 |
| default | 0.862 / 0.966 / 0.889 | 0.790 / 0.872 / 0.897 | 0.815 / 0.963 / 0.840 | 0.829 / 0.927 | 0.928 / 0.777 | 0.976 / 0.865 | 0.848 / 0.971 / 0.868 | 910 |

- Dwell, hold and return rows do not change the ideal-tracking ink (identical rows above apart from steps): held
  rows stamp the footprint of their sample again, and the return stays inside the swept stroke.
- A head factor below 1 changes `HIDDEN`-head recall by at most 0.001: the body row at p already stamps the footprint
  at d_p, which contains the footprints of the shallower press rows.
- Within 0.01 em of the extended tail the ink is 1.55 mm narrower than the outline with 55 % of the stations inked
  (`none`), against 0.64 mm and 100 % (default). With the original end points: −0.98 mm, 99 % (`none`) and −0.84 mm,
  100 % (default).
- Per-sample width error (`report_planning.py table`, samples not at a crossing): `none` −0.41 / 0.79 / 2.35 mm
  (mean / mean abs / p95 abs), default −0.36 / 0.83 / 2.55 mm.
- Two other template forms were measured at contact 0.5 mm and not kept: a `HIDDEN` body that starts at the press
  sample after a stationary press there, and a `RETURNING` body that ends at the hold sample. A stationary footprint
  inverted for the width across the stroke has a disc of radius 0.5 d, which is smaller than the knob or the cap
  whenever the bristle tip is not along the stroke, so it does not reach the end. IoU / P / R, original end points:

| Ends | Form | `makemeahanzi` | `ma_shan_zheng` | `lxgw_wenkai` | `noto_serif_sc` |
|---|---|---|---|---|---|
| `HIDDEN` heads | `none` | 0.823 / 0.875 / 0.934 | 0.774 / 0.828 / 0.928 | 0.816 / 0.890 / 0.910 | 0.796 / 0.873 / 0.904 |
| `HIDDEN` heads | body from the press sample | 0.793 / 0.878 / 0.892 | 0.727 / 0.865 / 0.821 | 0.784 / 0.894 / 0.862 | 0.767 / 0.887 / 0.847 |
| `HIDDEN` heads | body from the extended head | 0.826 / 0.877 / 0.937 | 0.779 / 0.825 / 0.938 | 0.831 / 0.888 / 0.930 | 0.806 / 0.871 / 0.918 |
| `RETURNING` tails | `none` | 0.898 / 0.995 / 0.902 | 0.889 / 0.993 / 0.895 | 0.873 / 0.995 / 0.877 | 0.802 / 0.993 / 0.808 |
| `RETURNING` tails | body to the hold sample | 0.877 / 0.996 / 0.880 | 0.853 / 0.993 / 0.859 | 0.872 / 0.995 / 0.876 | 0.826 / 0.992 / 0.832 |
| `RETURNING` tails | body to the extended tail | 0.902 / 0.992 / 0.908 | 0.896 / 0.990 / 0.903 | 0.895 / 0.993 / 0.901 | 0.841 / 0.990 / 0.849 |

Per source, `none` against the default (extended end points):

| Source | Run | 15 cm ideal: whole glyph | Head disc | Tail disc | 6 cm arm: whole glyph | Head disc | Tail disc |
|---|---|---|---|---|---|---|---|
| `makemeahanzi` | `none` | 0.874 / 0.969 / 0.899 | 0.821 / 0.902 / 0.904 | 0.849 / 0.984 / 0.859 | 0.661 / 0.923 / 0.699 | 0.649 / 0.922 / 0.698 | 0.389 / 0.969 / 0.397 |
| `makemeahanzi` | default | 0.875 / 0.967 / 0.902 | 0.824 / 0.897 / 0.913 | 0.855 / 0.959 / 0.885 | 0.695 / 0.913 / 0.744 | 0.646 / 0.925 / 0.696 | 0.736 / 0.869 / 0.829 |
| `ma_shan_zheng` | `none` | 0.848 / 0.959 / 0.880 | 0.749 / 0.824 / 0.898 | 0.793 / 0.965 / 0.804 | 0.709 / 0.942 / 0.741 | 0.650 / 0.896 / 0.709 | 0.428 / 0.938 / 0.435 |
| `ma_shan_zheng` | default | 0.851 / 0.956 / 0.886 | 0.754 / 0.813 / 0.916 | 0.827 / 0.964 / 0.851 | 0.742 / 0.938 / 0.780 | 0.663 / 0.887 / 0.734 | 0.754 / 0.923 / 0.811 |
| `lxgw_wenkai` | `none` | 0.873 / 0.974 / 0.894 | 0.802 / 0.902 / 0.874 | 0.738 / 0.951 / 0.745 | 0.734 / 0.948 / 0.764 | 0.690 / 0.922 / 0.728 | 0.369 / 0.895 / 0.373 |
| `lxgw_wenkai` | default | 0.885 / 0.973 / 0.907 | 0.828 / 0.898 / 0.913 | 0.829 / 0.972 / 0.849 | 0.760 / 0.945 / 0.796 | 0.685 / 0.939 / 0.726 | 0.763 / 0.940 / 0.806 |
| `noto_serif_sc` | `none` | 0.818 / 0.967 / 0.841 | 0.692 / 0.863 / 0.768 | 0.647 / 0.919 / 0.657 | 0.665 / 0.936 / 0.696 | 0.552 / 0.878 / 0.593 | 0.314 / 0.858 / 0.321 |
| `noto_serif_sc` | default | 0.836 / 0.966 / 0.861 | 0.755 / 0.881 / 0.847 | 0.748 / 0.956 / 0.773 | 0.701 / 0.929 / 0.741 | 0.566 / 0.914 / 0.618 | 0.674 / 0.895 / 0.740 |

On the arm (`arm6/`): 20 characters (the first 20 of `chars50_seed0.txt`) × the four main sources at 6 cm, 79
episodes per setting (订 fails in Noto Serif SC), arm ink `arrays/paper_mask`, end discs of 0.04 em (2.4 mm) around
the extended median ends; 836 heads (245 `HIDDEN`) and 836 tails (238 `TAPERED`). Reverse 0, head factor 1.0, head
dwell 2 unless stated:

| Contact (mm) | Tail hold rows | Return (b) | Other | Whole glyph IoU / P / R | Head disc | Tail disc | `EXPOSED` heads P / R | `HIDDEN` heads P / R | `TAPERED` tails P / R | `RETURNING` tails P / R | Tail disc, original ends | Tail width error 0–0.01 em (mm, inked share) | Steps / char |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `none` | — | — | — | 0.692 / 0.937 / 0.725 | 0.636 / 0.905 / 0.682 | 0.375 / 0.915 / 0.382 | 0.918 / 0.655 | 0.873 / 0.749 | 0.813 / 0.277 | 0.956 / 0.424 | 0.450 / 0.976 / 0.456 | −1.15 (0.00) | 693 |
| 0.5 | 0 | 0 |  | 0.683 / 0.938 / 0.715 | 0.539 / 0.935 / 0.574 | 0.444 / 0.969 / 0.453 | 0.963 / 0.496 | 0.867 / 0.761 | 0.947 / 0.435 | 0.978 / 0.460 | 0.503 / 0.968 / 0.514 | −1.15 (0.00) | 647 |
| 0.5 | 0 | 1 |  | 0.676 / 0.937 / 0.708 | 0.536 / 0.933 / 0.571 | 0.356 / 0.968 / 0.364 | 0.961 / 0.493 | 0.867 / 0.760 | 0.946 / 0.434 | 0.977 / 0.337 | 0.437 / 0.968 / 0.447 | −1.15 (0.00) | 646 |
| 0.5 | 2 | 0 |  | 0.703 / 0.938 / 0.736 | 0.545 / 0.934 / 0.580 | 0.605 / 0.961 / 0.622 | 0.962 / 0.505 | 0.867 / 0.763 | 0.913 / 0.620 | 0.980 / 0.622 | 0.651 / 0.961 / 0.669 | −1.07 (0.27) | 668 |
| 0.5 | 2 | 1 |  | 0.700 / 0.938 / 0.734 | 0.544 / 0.934 / 0.579 | 0.575 / 0.961 / 0.591 | 0.962 / 0.504 | 0.867 / 0.762 | 0.913 / 0.619 | 0.980 / 0.580 | 0.628 / 0.961 / 0.646 | −1.11 (0.13) | 667 |
| 0.5 | 2 | 2 |  | 0.700 / 0.938 / 0.734 | 0.544 / 0.934 / 0.579 | 0.573 / 0.961 / 0.589 | 0.962 / 0.504 | 0.867 / 0.762 | 0.913 / 0.619 | 0.980 / 0.577 | 0.627 / 0.961 / 0.644 | −1.12 (0.10) | 671 |
| 0.5 | 4 | 0 |  | 0.710 / 0.938 / 0.744 | 0.547 / 0.934 / 0.583 | 0.683 / 0.957 / 0.705 | 0.962 / 0.508 | 0.867 / 0.764 | 0.900 / 0.684 | 0.980 / 0.713 | 0.714 / 0.958 / 0.736 | −0.72 (0.71) | 689 |
| 0.5 | 4 | 1 |  | 0.709 / 0.938 / 0.743 | 0.546 / 0.934 / 0.582 | 0.670 / 0.957 / 0.690 | 0.962 / 0.507 | 0.867 / 0.764 | 0.900 / 0.684 | 0.980 / 0.693 | 0.704 / 0.958 / 0.725 | −0.84 (0.51) | 688 |
| 0.5 | 6 | 0 |  | 0.712 / 0.938 / 0.747 | 0.548 / 0.934 / 0.584 | 0.707 / 0.948 / 0.733 | 0.961 / 0.509 | 0.867 / 0.765 | 0.875 / 0.695 | 0.977 / 0.748 | 0.732 / 0.952 / 0.757 | −0.57 (0.82) | 710 |
| 0.5 | 2 | 1 | reverse 0.5 b | 0.700 / 0.938 / 0.734 | 0.543 / 0.935 / 0.578 | 0.575 / 0.961 / 0.591 | 0.962 / 0.504 | 0.870 / 0.758 | 0.913 / 0.619 | 0.980 / 0.580 | 0.628 / 0.961 / 0.646 | −1.11 (0.13) | 667 |
| 0.5 | 2 | 1 | head dwell 0 | 0.689 / 0.941 / 0.720 | 0.497 / 0.953 / 0.515 | 0.572 / 0.961 / 0.588 | 0.963 / 0.492 | 0.930 / 0.569 | 0.913 / 0.615 | 0.981 / 0.577 | 0.626 / 0.961 / 0.643 | −1.11 (0.13) | 661 |
| 0.75 | 4 | 0 |  | 0.722 / 0.935 / 0.760 | 0.627 / 0.921 / 0.677 | 0.717 / 0.934 / 0.756 | 0.950 / 0.623 | 0.851 / 0.809 | 0.835 / 0.768 | 0.974 / 0.751 | 0.740 / 0.940 / 0.775 | −0.46 (0.86) | 710 |
| 1.0 | 2 | 0 |  | 0.721 / 0.933 / 0.759 | 0.639 / 0.917 / 0.692 | 0.692 / 0.933 / 0.735 | 0.945 / 0.641 | 0.849 / 0.815 | 0.829 / 0.797 | 0.974 / 0.710 | 0.717 / 0.935 / 0.757 | −0.60 (0.77) | 689 |
| 1.0 | 4 | 1 |  | 0.723 / 0.931 / 0.764 | 0.639 / 0.916 / 0.693 | 0.710 / 0.909 / 0.772 | 0.944 / 0.642 | 0.849 / 0.815 | 0.761 / 0.833 | 0.968 / 0.748 | 0.735 / 0.918 / 0.790 | −0.50 (0.61) | 702 |
| 1.0 | 4 | 0 | default | 0.725 / 0.931 / 0.765 | 0.640 / 0.916 / 0.694 | 0.732 / 0.907 / 0.797 | 0.944 / 0.643 | 0.849 / 0.816 | 0.762 / 0.834 | 0.964 / 0.782 | 0.751 / 0.916 / 0.808 | −0.20 (0.94) | 710 |
| 1.5 | 4 | 0 |  | 0.733 / 0.916 / 0.785 | 0.707 / 0.877 / 0.794 | 0.726 / 0.837 / 0.861 | 0.899 / 0.763 | 0.824 / 0.870 | 0.624 / 0.916 | 0.922 / 0.838 | 0.749 / 0.859 / 0.863 | +0.31 (1.00) | 732 |

- Tail hold rows raise tail-disc recall on the arm (0.453, 0.622, 0.705, 0.733 for 0, 2, 4, 6 rows at 0.5 mm); a
  return move lowers it (by 0.015–0.089 at 0.5 mm, 0.025 at 1.0 mm).
- At 0.5 mm contact, `EXPOSED` heads are under-inked on the arm (recall 0.49–0.51 against 0.655 for `none`); the
  contact depth raises it to 0.62, 0.64, 0.76 at 0.75, 1.0, 1.5 mm, and lowers `TAPERED` tail precision to 0.835,
  0.762, 0.624.
- Without the `HIDDEN` dwell, `HIDDEN`-head recall on the arm is 0.569 against 0.762.
- At 6 cm the median body half-width is 1.3–2.0 mm per source (3.2–5.0 mm at 15 cm, `runs/brush/technique_ends/report.txt`),
  so a 0.5 b reverse length (0.6–1.0 mm) rounds to the head sample (samples 2 mm apart) for most strokes.
- The default against `none` on the arm (`report_planning.py table --ink ink`, pooled): per-sample width error −0.09 /
  0.80 / 3.00 mm against −0.21 / 0.86 / 3.10 mm; depth error mean / p95 0.49 / 1.54 mm against 0.51 / 1.28 mm; tip
  error 2.90 / 5.55 mm against 2.91 / 5.55 mm; IK non-converged and limit counts 0.
- Ideal-tracking ink of the same 6 cm episodes (default against `none`, extended end points): whole glyph 0.833 /
  0.946 / 0.875 against 0.828 / 0.959 / 0.858; head disc 0.743 / 0.811 / 0.902 against 0.736 / 0.866 / 0.833; tail
  disc 0.767 / 0.865 / 0.873 against 0.716 / 0.954 / 0.725.

Images (`images_15cm/`, ideal tracking at 15 cm, `none` left and default right; ink on the glyph black, glyph not
inked pink, ink outside the glyph blue): `永_15cm.png`, `我_15cm.png`, `心_15cm.png` per source, and crops around
single stroke ends in `zoom/` (the 竖钩 hook of 永, the 斜钩 hook of 我, the 卧钩 hook of 心, the `HIDDEN` 撇 head of
永, the right end of 我's 横 and the head of 中's first 竖).
- Tails and hooks: the default reaches the tail end of the outline, where `none` leaves the stretch beyond the
  original median end un-inked except for the last footprint. The tail extensions of these strokes are 18.2 mm
  (LXGW WenKai) and 19.3 mm (Noto Serif SC) for 我's 横, 9.2 mm for 心's 卧钩 in LXGW WenKai, 5.7 mm and 2.8 mm for
  永's 竖钩 in LXGW WenKai and Noto Serif SC, and 0.5–1.7 mm in Make Me a Hanzi. A pink band along one side of each
  hook and a blue band along the other remain in both: the ink is offset across the stroke.
- Heads: the default starts at the head end of the outline (Noto Serif SC: the head of 永's 撇 and the left end of
  its 横). The blue wedge at the upper left of heads, from the bristle tip at the tip-set direction at the
  touch-down, remains and is larger at some Ma Shan Zheng heads (中's first stroke).
- Song serifs that lie on one side of the stroke (the triangle at the right end of Noto Serif SC 横, the wedge to the
  right of the head of 永's 撇) stay un-inked in both: the median does not pass through them.

#### Stroke-end technique against the current planner

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090 (no other GPU jobs; 18 episode and 16 replay processes
started at once), default brush, direction planner: `--technique none` against `--technique ends` with
`TechniqueSettings.default()`. Raw output: `runs/brush/technique_eval/phase5/` (`ideal/`, `arm/` obs dirs, `ideal_ends.json`,
`arm_ends.json`, `arm_table_{none,ends}.json`, `tables.md`, `sheets/`, `check/`); videos and final papers:
`runs/brush/technique_eval/videos/`.

- Ideal tracking: the 300 GB2312 level-1 characters of run `phase5_batch` (seed 0, `chars300_seed0.txt`) × the four main
  sources × 7 and 15 cm, `--replay-only`. 1,191 episodes per technique and box: registration fails for 沁袒莹 (LXGW
  WenKai), 门 (Ma Shan Zheng) and 策订识嗜袒 (Noto Serif SC).
- Arm: 60 of these characters (positions `sorted(random.Random(0).sample(range(300), 60))`, `chars60_arm.txt`) × the
  four sources × 7 and 15 cm, `arrays/paper_mask`. 238 episodes per technique and box (沁 and 订 fail).
- Metrics: `report_planning.py ends`. End discs of radius 0.04 em (2.8 mm at 7 cm, 6.0 mm at 15 cm) against the
  whole-glyph raster; cells are IoU / precision / recall, the mean per end. End classes come from
  `StrokeEndAnalyzer(StrokeEndSettings.default())` for both techniques. ORIGINAL end points are the first and last
  points of the glyph's median, EXTENDED those of the median extended to the outline. Whole-glyph overlap and steps do
  not depend on the end points.
- The rebuilt plans reproduce the stored whole-glyph overlap and row count of every episode (maximum differences 0 in
  all 80 groups of both files).

Whole glyph and steps per character (IoU / precision / recall, mean per episode):

| Source | Box | Technique | Ideal tracking, 300 characters: IoU / P / R | Steps / char | Arm, 60 characters: IoU / P / R | Steps / char | Ideal tracking of the 60 arm characters: IoU / P / R | Episodes ideal / arm |
|---|---|---|---|---|---|---|---|---|
| `makemeahanzi` | 7 cm | `none` | 0.854 / 0.963 / 0.882 | 626 | 0.707 / 0.937 / 0.742 | 648 | 0.855 / 0.964 / 0.883 | 300 / 60 |
| `makemeahanzi` | 7 cm | `ends` | 0.851 / 0.950 / 0.890 | 648 | 0.733 / 0.931 / 0.774 | 672 | 0.852 / 0.951 / 0.891 | 300 / 60 |
| `makemeahanzi` | 15 cm | `none` | 0.875 / 0.969 / 0.900 | 866 | 0.819 / 0.968 / 0.842 | 895 | 0.877 / 0.970 / 0.901 | 300 / 60 |
| `makemeahanzi` | 15 cm | `ends` | 0.876 / 0.967 / 0.903 | 849 | 0.829 / 0.969 / 0.852 | 880 | 0.878 / 0.968 / 0.903 | 300 / 60 |
| `ma_shan_zheng` | 7 cm | `none` | 0.841 / 0.955 / 0.876 | 647 | 0.742 / 0.950 / 0.772 | 670 | 0.841 / 0.955 / 0.876 | 299 / 60 |
| `ma_shan_zheng` | 7 cm | `ends` | 0.843 / 0.948 / 0.884 | 650 | 0.771 / 0.948 / 0.805 | 672 | 0.844 / 0.948 / 0.885 | 299 / 60 |
| `ma_shan_zheng` | 15 cm | `none` | 0.846 / 0.959 / 0.878 | 910 | 0.811 / 0.965 / 0.835 | 940 | 0.847 / 0.959 / 0.879 | 299 / 60 |
| `ma_shan_zheng` | 15 cm | `ends` | 0.849 / 0.957 / 0.883 | 856 | 0.825 / 0.964 / 0.851 | 885 | 0.852 / 0.957 / 0.885 | 299 / 60 |
| `lxgw_wenkai` | 7 cm | `none` | 0.858 / 0.970 / 0.881 | 691 | 0.770 / 0.956 / 0.798 | 722 | 0.861 / 0.970 / 0.885 | 297 / 59 |
| `lxgw_wenkai` | 7 cm | `ends` | 0.869 / 0.963 / 0.899 | 684 | 0.793 / 0.955 / 0.824 | 715 | 0.872 / 0.964 / 0.901 | 297 / 59 |
| `lxgw_wenkai` | 15 cm | `none` | 0.872 / 0.973 / 0.893 | 1005 | 0.842 / 0.974 / 0.861 | 1049 | 0.876 / 0.974 / 0.897 | 297 / 59 |
| `lxgw_wenkai` | 15 cm | `ends` | 0.885 / 0.972 / 0.908 | 932 | 0.858 / 0.974 / 0.878 | 973 | 0.888 / 0.972 / 0.911 | 297 / 59 |
| `noto_serif_sc` | 7 cm | `none` | 0.803 / 0.962 / 0.829 | 686 | 0.709 / 0.948 / 0.737 | 720 | 0.806 / 0.963 / 0.831 | 295 / 59 |
| `noto_serif_sc` | 7 cm | `ends` | 0.820 / 0.953 / 0.855 | 699 | 0.741 / 0.944 / 0.774 | 733 | 0.824 / 0.955 / 0.857 | 295 / 59 |
| `noto_serif_sc` | 15 cm | `none` | 0.819 / 0.966 / 0.843 | 995 | 0.785 / 0.968 / 0.806 | 1045 | 0.823 / 0.967 / 0.847 | 295 / 59 |
| `noto_serif_sc` | 15 cm | `ends` | 0.837 / 0.964 / 0.864 | 963 | 0.809 / 0.968 / 0.831 | 1009 | 0.841 / 0.965 / 0.867 | 295 / 59 |
| `main four` | 7 cm | `none` | 0.839 / 0.962 / 0.867 | 663 | 0.732 / 0.948 / 0.762 | 690 | 0.841 / 0.963 / 0.869 | 1191 / 238 |
| `main four` | 7 cm | `ends` | 0.846 / 0.954 / 0.882 | 670 | 0.759 / 0.944 / 0.794 | 698 | 0.848 / 0.954 / 0.884 | 1191 / 238 |
| `main four` | 15 cm | `none` | 0.853 / 0.967 / 0.879 | 944 | 0.814 / 0.969 / 0.836 | 982 | 0.856 / 0.968 / 0.881 | 1191 / 238 |
| `main four` | 15 cm | `ends` | 0.862 / 0.965 / 0.890 | 900 | 0.830 / 0.969 / 0.853 | 936 | 0.865 / 0.966 / 0.892 | 1191 / 238 |

End discs, the four main sources pooled (S3: 8 sectors, mean per end; stroke = mean of the per-stroke head and tail
mean):

| Tracking, characters | Box | End points | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails | S3 head / tail / stroke |
|---|---|---|---|---|---|---|---|---|---|---|
| ideal, 300 | 7 cm | ORIGINAL | `none` | 0.785 / 0.898 / 0.868 | 0.785 / 0.985 / 0.794 | 0.787 / 0.912 / 0.856 | 0.781 / 0.866 / 0.895 | 0.659 / 0.967 / 0.675 | 0.838 / 0.992 / 0.843 | 0.959 / 0.958 / 0.959 |
| ideal, 300 | 7 cm | ORIGINAL | `ends` | 0.791 / 0.867 / 0.902 | 0.811 / 0.919 / 0.872 | 0.798 / 0.879 / 0.897 | 0.774 / 0.840 / 0.912 | 0.723 / 0.840 / 0.840 | 0.848 / 0.952 / 0.885 | 0.962 / 0.966 / 0.964 |
| ideal, 300 | 7 cm | EXTENDED | `none` | 0.734 / 0.862 / 0.832 | 0.711 / 0.947 / 0.720 | 0.731 / 0.874 / 0.811 | 0.743 / 0.834 / 0.881 | 0.558 / 0.890 / 0.570 | 0.774 / 0.970 / 0.782 | 0.931 / 0.914 / 0.922 |
| ideal, 300 | 7 cm | EXTENDED | `ends` | 0.751 / 0.830 / 0.891 | 0.774 / 0.891 / 0.854 | 0.757 / 0.842 / 0.883 | 0.738 / 0.801 / 0.909 | 0.684 / 0.798 / 0.831 | 0.810 / 0.929 / 0.864 | 0.952 / 0.967 / 0.959 |
| ideal, 300 | 15 cm | ORIGINAL | `none` | 0.809 / 0.909 / 0.886 | 0.807 / 0.983 / 0.817 | 0.811 / 0.920 / 0.876 | 0.806 / 0.882 / 0.910 | 0.681 / 0.960 / 0.700 | 0.859 / 0.993 / 0.865 | 0.964 / 0.962 / 0.963 |
| ideal, 300 | 15 cm | ORIGINAL | `ends` | 0.825 / 0.904 / 0.907 | 0.842 / 0.970 / 0.862 | 0.831 / 0.915 / 0.901 | 0.812 / 0.878 / 0.920 | 0.755 / 0.936 / 0.795 | 0.878 / 0.984 / 0.890 | 0.966 / 0.967 / 0.966 |
| ideal, 300 | 15 cm | EXTENDED | `none` | 0.757 / 0.872 / 0.850 | 0.735 / 0.947 / 0.745 | 0.753 / 0.882 / 0.830 | 0.767 / 0.850 / 0.894 | 0.582 / 0.888 / 0.597 | 0.797 / 0.971 / 0.805 | 0.937 / 0.919 / 0.928 |
| ideal, 300 | 15 cm | EXTENDED | `ends` | 0.786 / 0.875 / 0.890 | 0.805 / 0.961 / 0.830 | 0.791 / 0.889 / 0.881 | 0.773 / 0.843 / 0.910 | 0.717 / 0.927 / 0.759 | 0.841 / 0.976 / 0.859 | 0.955 / 0.969 / 0.962 |
| arm, 60 | 7 cm | ORIGINAL | `none` | 0.698 / 0.927 / 0.742 | 0.496 / 0.979 / 0.503 | 0.689 / 0.940 / 0.723 | 0.720 / 0.894 / 0.787 | 0.385 / 0.953 / 0.396 | 0.541 / 0.989 / 0.545 | 0.945 / 0.887 / 0.916 |
| arm, 60 | 7 cm | ORIGINAL | `ends` | 0.688 / 0.927 / 0.735 | 0.760 / 0.934 / 0.804 | 0.663 / 0.946 / 0.693 | 0.746 / 0.883 / 0.833 | 0.669 / 0.812 / 0.795 | 0.796 / 0.982 / 0.808 | 0.944 / 0.958 / 0.951 |
| arm, 60 | 7 cm | EXTENDED | `none` | 0.656 / 0.901 / 0.709 | 0.411 / 0.910 / 0.418 | 0.637 / 0.912 / 0.677 | 0.701 / 0.874 / 0.783 | 0.278 / 0.806 / 0.285 | 0.464 / 0.951 / 0.471 | 0.916 / 0.819 / 0.867 |
| arm, 60 | 7 cm | EXTENDED | `ends` | 0.664 / 0.916 / 0.720 | 0.742 / 0.923 / 0.795 | 0.636 / 0.938 / 0.671 | 0.729 / 0.864 / 0.833 | 0.649 / 0.794 / 0.791 | 0.779 / 0.974 / 0.796 | 0.925 / 0.957 / 0.941 |
| arm, 60 | 15 cm | ORIGINAL | `none` | 0.781 / 0.930 / 0.833 | 0.682 / 0.985 / 0.689 | 0.774 / 0.940 / 0.817 | 0.795 / 0.905 / 0.870 | 0.568 / 0.964 / 0.581 | 0.728 / 0.994 / 0.732 | 0.964 / 0.937 / 0.950 |
| arm, 60 | 15 cm | ORIGINAL | `ends` | 0.784 / 0.933 / 0.835 | 0.803 / 0.977 / 0.817 | 0.775 / 0.946 / 0.813 | 0.806 / 0.903 / 0.887 | 0.724 / 0.941 / 0.759 | 0.834 / 0.992 / 0.840 | 0.964 / 0.963 / 0.963 |
| arm, 60 | 15 cm | EXTENDED | `none` | 0.735 / 0.900 / 0.799 | 0.597 / 0.940 / 0.604 | 0.722 / 0.909 / 0.773 | 0.767 / 0.879 / 0.861 | 0.451 / 0.871 / 0.460 | 0.655 / 0.968 / 0.661 | 0.937 / 0.871 / 0.904 |
| arm, 60 | 15 cm | EXTENDED | `ends` | 0.753 / 0.917 / 0.816 | 0.771 / 0.974 / 0.787 | 0.743 / 0.934 / 0.789 | 0.777 / 0.878 / 0.878 | 0.685 / 0.939 / 0.718 | 0.806 / 0.988 / 0.814 | 0.948 / 0.962 / 0.955 |

Ends per technique and box: 300 characters: 11,260 heads (7,884 EXPOSED, 3,376 HIDDEN) and 11,260 tails (3,287
TAPERED, 7,973 RETURNING); 60 characters on the arm: 2,345 heads (1,641 / 704) and 2,345 tails (668 / 1,677).

End discs per source, ideal tracking, 300 characters (tail width error: ink minus own-outline width within 0.01 em of
the tail end, mean, with the share of inked stations):

| Source | Box | End points | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails | S3 stroke | Tail width error 0–0.01 em (mm, inked share) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `makemeahanzi` | 7 cm | ORIGINAL | `none` | 0.812 / 0.909 / 0.889 | 0.824 / 0.985 / 0.834 | 0.825 / 0.944 / 0.867 | 0.798 / 0.865 / 0.916 | 0.736 / 0.967 / 0.755 | 0.872 / 0.995 / 0.876 | 0.981 | -0.36 (1.00) |
| `makemeahanzi` | 7 cm | ORIGINAL | `ends` | 0.801 / 0.870 / 0.911 | 0.801 / 0.884 / 0.892 | 0.817 / 0.895 / 0.903 | 0.780 / 0.839 / 0.921 | 0.703 / 0.794 / 0.857 | 0.855 / 0.933 / 0.910 | 0.984 | -0.01 (1.00) |
| `makemeahanzi` | 7 cm | EXTENDED | `none` | 0.790 / 0.889 / 0.882 | 0.815 / 0.984 / 0.825 | 0.810 / 0.934 / 0.859 | 0.765 / 0.834 / 0.909 | 0.726 / 0.972 / 0.742 | 0.863 / 0.991 / 0.870 | 0.971 | -0.29 (0.72) |
| `makemeahanzi` | 7 cm | EXTENDED | `ends` | 0.776 / 0.842 / 0.910 | 0.790 / 0.862 / 0.901 | 0.800 / 0.875 / 0.902 | 0.746 / 0.801 / 0.920 | 0.689 / 0.770 / 0.866 | 0.845 / 0.911 / 0.921 | 0.971 | +0.40 (1.00) |
| `makemeahanzi` | 15 cm | ORIGINAL | `none` | 0.846 / 0.926 / 0.910 | 0.848 / 0.983 / 0.859 | 0.859 / 0.955 / 0.895 | 0.829 / 0.890 / 0.928 | 0.755 / 0.959 / 0.779 | 0.898 / 0.995 / 0.902 | 0.985 | -0.56 (1.00) |
| `makemeahanzi` | 15 cm | ORIGINAL | `ends` | 0.849 / 0.921 / 0.918 | 0.854 / 0.964 / 0.880 | 0.864 / 0.949 / 0.906 | 0.831 / 0.888 / 0.932 | 0.773 / 0.929 / 0.820 | 0.898 / 0.982 / 0.912 | 0.987 | -0.45 (1.00) |
| `makemeahanzi` | 15 cm | EXTENDED | `none` | 0.823 / 0.906 / 0.902 | 0.842 / 0.982 / 0.853 | 0.845 / 0.945 / 0.888 | 0.795 / 0.859 / 0.920 | 0.746 / 0.963 / 0.767 | 0.893 / 0.992 / 0.900 | 0.973 | -0.54 (0.69) |
| `makemeahanzi` | 15 cm | EXTENDED | `ends` | 0.826 / 0.901 / 0.911 | 0.849 / 0.957 / 0.880 | 0.850 / 0.937 / 0.901 | 0.796 / 0.856 / 0.923 | 0.770 / 0.925 / 0.820 | 0.892 / 0.975 / 0.913 | 0.977 | +0.06 (1.00) |
| `ma_shan_zheng` | 7 cm | ORIGINAL | `none` | 0.764 / 0.850 / 0.889 | 0.812 / 0.984 / 0.822 | 0.765 / 0.851 / 0.887 | 0.762 / 0.846 / 0.894 | 0.653 / 0.971 / 0.669 | 0.860 / 0.988 / 0.868 | 0.911 | -0.61 (0.97) |
| `ma_shan_zheng` | 7 cm | ORIGINAL | `ends` | 0.764 / 0.826 / 0.913 | 0.823 / 0.926 / 0.880 | 0.766 / 0.827 / 0.913 | 0.759 / 0.823 / 0.912 | 0.719 / 0.840 / 0.843 | 0.855 / 0.952 / 0.891 | 0.916 | -0.28 (1.00) |
| `ma_shan_zheng` | 7 cm | EXTENDED | `none` | 0.729 / 0.823 / 0.873 | 0.755 / 0.961 / 0.767 | 0.731 / 0.825 / 0.871 | 0.724 / 0.818 / 0.879 | 0.543 / 0.906 / 0.555 | 0.819 / 0.978 / 0.831 | 0.920 | -0.77 (0.65) |
| `ma_shan_zheng` | 7 cm | EXTENDED | `ends` | 0.731 / 0.793 / 0.908 | 0.787 / 0.903 / 0.860 | 0.734 / 0.794 / 0.908 | 0.722 / 0.788 / 0.906 | 0.670 / 0.792 / 0.830 | 0.823 / 0.937 / 0.870 | 0.939 | +0.11 (1.00) |
| `ma_shan_zheng` | 15 cm | ORIGINAL | `none` | 0.782 / 0.855 / 0.907 | 0.835 / 0.983 / 0.845 | 0.784 / 0.856 / 0.906 | 0.778 / 0.851 / 0.910 | 0.678 / 0.965 / 0.698 | 0.882 / 0.989 / 0.890 | 0.915 | -1.14 (0.99) |
| `ma_shan_zheng` | 15 cm | ORIGINAL | `ends` | 0.790 / 0.851 / 0.920 | 0.854 / 0.971 / 0.875 | 0.793 / 0.852 / 0.921 | 0.782 / 0.846 / 0.919 | 0.749 / 0.938 / 0.790 | 0.886 / 0.981 / 0.901 | 0.917 | -0.97 (1.00) |
| `ma_shan_zheng` | 15 cm | EXTENDED | `none` | 0.746 / 0.827 / 0.891 | 0.779 / 0.962 / 0.792 | 0.748 / 0.829 / 0.890 | 0.739 / 0.822 / 0.895 | 0.570 / 0.904 / 0.587 | 0.843 / 0.979 / 0.855 | 0.926 | -1.44 (0.64) |
| `ma_shan_zheng` | 15 cm | EXTENDED | `ends` | 0.752 / 0.817 / 0.910 | 0.819 / 0.962 / 0.845 | 0.757 / 0.821 / 0.911 | 0.738 / 0.808 / 0.908 | 0.701 / 0.922 / 0.748 | 0.855 / 0.974 / 0.875 | 0.941 | -0.68 (1.00) |
| `lxgw_wenkai` | 7 cm | ORIGINAL | `none` | 0.829 / 0.924 / 0.891 | 0.784 / 0.986 / 0.792 | 0.844 / 0.940 / 0.893 | 0.779 / 0.874 / 0.883 | 0.629 / 0.963 / 0.646 | 0.841 / 0.994 / 0.845 | 0.978 | -0.53 (0.98) |
| `lxgw_wenkai` | 7 cm | ORIGINAL | `ends` | 0.831 / 0.899 / 0.917 | 0.835 / 0.942 / 0.879 | 0.847 / 0.915 / 0.919 | 0.780 / 0.847 / 0.911 | 0.755 / 0.884 / 0.839 | 0.864 / 0.963 / 0.893 | 0.983 | -0.27 (1.00) |
| `lxgw_wenkai` | 7 cm | EXTENDED | `none` | 0.771 / 0.891 / 0.848 | 0.679 / 0.937 / 0.686 | 0.783 / 0.907 / 0.845 | 0.733 / 0.838 / 0.860 | 0.473 / 0.860 / 0.482 | 0.754 / 0.965 / 0.760 | 0.921 | -1.03 (0.44) |
| `lxgw_wenkai` | 7 cm | EXTENDED | `ends` | 0.787 / 0.858 / 0.906 | 0.795 / 0.913 / 0.859 | 0.801 / 0.874 / 0.905 | 0.740 / 0.804 / 0.909 | 0.713 / 0.837 / 0.829 | 0.824 / 0.941 / 0.869 | 0.970 | +0.05 (1.00) |
| `lxgw_wenkai` | 15 cm | ORIGINAL | `none` | 0.850 / 0.935 / 0.905 | 0.805 / 0.985 / 0.814 | 0.863 / 0.946 / 0.907 | 0.808 / 0.895 / 0.898 | 0.650 / 0.958 / 0.670 | 0.862 / 0.995 / 0.866 | 0.982 | -0.90 (0.99) |
| `lxgw_wenkai` | 15 cm | ORIGINAL | `ends` | 0.863 / 0.930 / 0.923 | 0.856 / 0.976 / 0.873 | 0.877 / 0.943 / 0.925 | 0.819 / 0.889 / 0.916 | 0.765 / 0.942 / 0.803 | 0.889 / 0.988 / 0.898 | 0.985 | -0.76 (1.00) |
| `lxgw_wenkai` | 15 cm | EXTENDED | `none` | 0.792 / 0.901 / 0.863 | 0.702 / 0.940 / 0.708 | 0.802 / 0.914 / 0.860 | 0.761 / 0.860 / 0.875 | 0.496 / 0.864 / 0.507 | 0.777 / 0.968 / 0.782 | 0.928 | -2.05 (0.42) |
| `lxgw_wenkai` | 15 cm | EXTENDED | `ends` | 0.821 / 0.898 / 0.906 | 0.815 / 0.970 / 0.835 | 0.834 / 0.912 / 0.906 | 0.776 / 0.850 / 0.905 | 0.723 / 0.941 / 0.759 | 0.848 / 0.981 / 0.863 | 0.972 | -0.85 (1.00) |
| `noto_serif_sc` | 7 cm | ORIGINAL | `none` | 0.735 / 0.911 / 0.801 | 0.720 / 0.984 / 0.727 | 0.724 / 0.921 / 0.780 | 0.772 / 0.882 / 0.867 | 0.600 / 0.966 / 0.612 | 0.775 / 0.992 / 0.780 | 0.964 | -0.74 (0.97) |
| `noto_serif_sc` | 7 cm | ORIGINAL | `ends` | 0.766 / 0.874 / 0.865 | 0.786 / 0.925 / 0.838 | 0.764 / 0.881 / 0.855 | 0.772 / 0.853 / 0.894 | 0.721 / 0.854 / 0.820 | 0.816 / 0.958 / 0.846 | 0.974 | -0.45 (1.00) |
| `noto_serif_sc` | 7 cm | EXTENDED | `none` | 0.646 / 0.845 / 0.722 | 0.592 / 0.903 / 0.600 | 0.618 / 0.844 / 0.680 | 0.732 / 0.847 / 0.849 | 0.452 / 0.812 / 0.461 | 0.657 / 0.945 / 0.665 | 0.877 | -1.26 (0.40) |
| `noto_serif_sc` | 7 cm | EXTENDED | `ends` | 0.710 / 0.827 / 0.839 | 0.722 / 0.887 / 0.796 | 0.701 / 0.832 / 0.821 | 0.739 / 0.813 / 0.893 | 0.664 / 0.802 / 0.793 | 0.748 / 0.926 / 0.797 | 0.958 | -0.17 (1.00) |
| `noto_serif_sc` | 15 cm | ORIGINAL | `none` | 0.759 / 0.920 / 0.820 | 0.740 / 0.982 / 0.748 | 0.748 / 0.930 / 0.799 | 0.793 / 0.890 / 0.886 | 0.624 / 0.959 / 0.639 | 0.793 / 0.992 / 0.798 | 0.971 | -1.38 (0.99) |
| `noto_serif_sc` | 15 cm | ORIGINAL | `ends` | 0.798 / 0.913 / 0.867 | 0.803 / 0.969 / 0.821 | 0.795 / 0.923 / 0.854 | 0.804 / 0.883 / 0.904 | 0.729 / 0.936 / 0.763 | 0.837 / 0.985 / 0.848 | 0.976 | -1.22 (1.00) |
| `noto_serif_sc` | 15 cm | EXTENDED | `none` | 0.668 / 0.855 / 0.740 | 0.613 / 0.904 / 0.622 | 0.641 / 0.855 / 0.699 | 0.750 / 0.855 / 0.865 | 0.478 / 0.812 / 0.490 | 0.676 / 0.946 / 0.684 | 0.884 | -2.54 (0.39) |
| `noto_serif_sc` | 15 cm | EXTENDED | `ends` | 0.744 / 0.884 / 0.831 | 0.736 / 0.957 / 0.759 | 0.736 / 0.896 / 0.811 | 0.765 / 0.848 / 0.893 | 0.663 / 0.922 / 0.699 | 0.770 / 0.973 / 0.787 | 0.958 | -1.34 (1.00) |

End discs per source, arm, 60 characters:

| Source | Box | End points | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails | S3 stroke | Tail width error 0–0.01 em (mm, inked share) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `makemeahanzi` | 7 cm | ORIGINAL | `none` | 0.692 / 0.935 / 0.734 | 0.486 / 0.971 / 0.494 | 0.660 / 0.969 / 0.676 | 0.730 / 0.893 / 0.804 | 0.422 / 0.939 / 0.438 | 0.519 / 0.987 / 0.523 | 0.938 | -1.46 (0.33) |
| `makemeahanzi` | 7 cm | ORIGINAL | `ends` | 0.681 / 0.939 / 0.721 | 0.744 / 0.902 / 0.809 | 0.625 / 0.977 / 0.634 | 0.748 / 0.893 / 0.826 | 0.632 / 0.756 / 0.795 | 0.801 / 0.976 / 0.816 | 0.969 | -0.10 (1.00) |
| `makemeahanzi` | 7 cm | EXTENDED | `none` | 0.684 / 0.924 / 0.734 | 0.446 / 0.973 / 0.454 | 0.651 / 0.964 / 0.668 | 0.724 / 0.875 / 0.813 | 0.375 / 0.955 / 0.387 | 0.482 / 0.982 / 0.488 | 0.931 | -0.90 (0.00) |
| `makemeahanzi` | 7 cm | EXTENDED | `ends` | 0.671 / 0.931 / 0.718 | 0.754 / 0.896 / 0.826 | 0.616 / 0.976 / 0.625 | 0.737 / 0.875 / 0.830 | 0.633 / 0.750 / 0.807 | 0.816 / 0.971 / 0.836 | 0.954 | -0.01 (0.90) |
| `makemeahanzi` | 15 cm | ORIGINAL | `none` | 0.801 / 0.943 / 0.846 | 0.706 / 0.984 / 0.714 | 0.788 / 0.967 / 0.811 | 0.816 / 0.913 / 0.888 | 0.629 / 0.961 / 0.647 | 0.745 / 0.995 / 0.748 | 0.973 | -1.62 (0.82) |
| `makemeahanzi` | 15 cm | ORIGINAL | `ends` | 0.796 / 0.953 / 0.833 | 0.803 / 0.974 / 0.820 | 0.775 / 0.979 / 0.788 | 0.822 / 0.921 / 0.888 | 0.733 / 0.934 / 0.774 | 0.839 / 0.994 / 0.843 | 0.982 | -0.59 (1.00) |
| `makemeahanzi` | 15 cm | EXTENDED | `none` | 0.785 / 0.927 / 0.842 | 0.680 / 0.985 / 0.687 | 0.778 / 0.960 / 0.804 | 0.795 / 0.887 / 0.888 | 0.600 / 0.970 / 0.613 | 0.721 / 0.993 / 0.725 | 0.952 | -1.84 (0.01) |
| `makemeahanzi` | 15 cm | EXTENDED | `ends` | 0.778 / 0.940 / 0.825 | 0.806 / 0.973 / 0.824 | 0.764 / 0.975 / 0.780 | 0.795 / 0.897 / 0.880 | 0.730 / 0.935 / 0.771 | 0.845 / 0.992 / 0.851 | 0.969 | -0.28 (0.99) |
| `ma_shan_zheng` | 7 cm | ORIGINAL | `none` | 0.704 / 0.903 / 0.762 | 0.539 / 0.981 / 0.547 | 0.702 / 0.907 / 0.758 | 0.708 / 0.889 / 0.777 | 0.389 / 0.960 / 0.399 | 0.583 / 0.987 / 0.590 | 0.864 | -1.95 (0.39) |
| `ma_shan_zheng` | 7 cm | ORIGINAL | `ends` | 0.706 / 0.898 / 0.772 | 0.786 / 0.942 / 0.829 | 0.697 / 0.912 / 0.749 | 0.733 / 0.858 / 0.841 | 0.668 / 0.808 / 0.810 | 0.821 / 0.981 / 0.835 | 0.907 | -0.48 (1.00) |
| `ma_shan_zheng` | 7 cm | EXTENDED | `none` | 0.672 / 0.885 / 0.742 | 0.463 / 0.925 / 0.472 | 0.668 / 0.890 / 0.734 | 0.684 / 0.872 / 0.765 | 0.234 / 0.754 / 0.240 | 0.530 / 0.975 / 0.539 | 0.859 | -1.54 (0.01) |
| `ma_shan_zheng` | 7 cm | EXTENDED | `ends` | 0.688 / 0.882 / 0.765 | 0.758 / 0.927 / 0.811 | 0.682 / 0.898 / 0.743 | 0.708 / 0.836 / 0.832 | 0.618 / 0.763 / 0.794 | 0.798 / 0.975 / 0.816 | 0.925 | -0.32 (0.97) |
| `ma_shan_zheng` | 15 cm | ORIGINAL | `none` | 0.768 / 0.890 / 0.850 | 0.717 / 0.986 / 0.725 | 0.767 / 0.894 / 0.845 | 0.768 / 0.879 / 0.863 | 0.567 / 0.969 / 0.580 | 0.760 / 0.991 / 0.767 | 0.903 | -2.70 (0.79) |
| `ma_shan_zheng` | 15 cm | ORIGINAL | `ends` | 0.774 / 0.890 / 0.858 | 0.830 / 0.976 / 0.846 | 0.773 / 0.897 / 0.848 | 0.776 / 0.866 / 0.888 | 0.729 / 0.936 / 0.769 | 0.860 / 0.988 / 0.869 | 0.918 | -1.31 (1.00) |
| `ma_shan_zheng` | 15 cm | EXTENDED | `none` | 0.737 / 0.867 / 0.833 | 0.642 / 0.946 / 0.651 | 0.735 / 0.870 / 0.826 | 0.742 / 0.858 / 0.852 | 0.399 / 0.824 / 0.408 | 0.713 / 0.982 / 0.722 | 0.899 | -2.74 (0.31) |
| `ma_shan_zheng` | 15 cm | EXTENDED | `ends` | 0.749 / 0.868 / 0.849 | 0.794 / 0.970 / 0.814 | 0.750 / 0.878 / 0.839 | 0.745 / 0.840 / 0.878 | 0.668 / 0.919 / 0.714 | 0.831 / 0.985 / 0.843 | 0.942 | -1.13 (0.96) |
| `lxgw_wenkai` | 7 cm | ORIGINAL | `none` | 0.759 / 0.943 / 0.797 | 0.508 / 0.985 / 0.513 | 0.771 / 0.959 / 0.798 | 0.722 / 0.888 / 0.792 | 0.352 / 0.959 / 0.362 | 0.563 / 0.994 / 0.566 | 0.936 | -1.64 (0.57) |
| `lxgw_wenkai` | 7 cm | ORIGINAL | `ends` | 0.727 / 0.947 / 0.763 | 0.792 / 0.958 / 0.818 | 0.718 / 0.968 / 0.737 | 0.756 / 0.880 / 0.847 | 0.701 / 0.870 / 0.781 | 0.824 / 0.989 / 0.831 | 0.970 | -0.44 (1.00) |
| `lxgw_wenkai` | 7 cm | EXTENDED | `none` | 0.712 / 0.920 / 0.758 | 0.403 / 0.886 / 0.407 | 0.720 / 0.939 / 0.753 | 0.686 / 0.858 / 0.773 | 0.222 / 0.737 / 0.227 | 0.467 / 0.938 / 0.471 | 0.857 | -1.37 (0.00) |
| `lxgw_wenkai` | 7 cm | EXTENDED | `ends` | 0.711 / 0.938 / 0.755 | 0.776 / 0.952 / 0.807 | 0.704 / 0.963 / 0.727 | 0.736 / 0.858 / 0.846 | 0.702 / 0.862 / 0.793 | 0.802 / 0.984 / 0.812 | 0.949 | -0.32 (0.97) |
| `lxgw_wenkai` | 15 cm | ORIGINAL | `none` | 0.830 / 0.951 / 0.866 | 0.681 / 0.987 / 0.687 | 0.839 / 0.964 / 0.866 | 0.798 / 0.909 / 0.868 | 0.529 / 0.962 / 0.543 | 0.735 / 0.996 / 0.738 | 0.971 | -2.07 (0.87) |
| `lxgw_wenkai` | 15 cm | ORIGINAL | `ends` | 0.824 / 0.956 / 0.858 | 0.816 / 0.982 / 0.827 | 0.826 / 0.970 / 0.847 | 0.816 / 0.907 / 0.893 | 0.723 / 0.950 / 0.753 | 0.849 / 0.994 / 0.853 | 0.982 | -1.09 (1.00) |
| `lxgw_wenkai` | 15 cm | EXTENDED | `none` | 0.779 / 0.926 / 0.828 | 0.573 / 0.924 / 0.577 | 0.787 / 0.942 / 0.822 | 0.755 / 0.873 / 0.848 | 0.378 / 0.840 / 0.384 | 0.641 / 0.954 / 0.646 | 0.903 | -2.82 (0.11) |
| `lxgw_wenkai` | 15 cm | EXTENDED | `ends` | 0.795 / 0.939 / 0.841 | 0.783 / 0.983 / 0.794 | 0.800 / 0.959 / 0.828 | 0.780 / 0.877 / 0.883 | 0.685 / 0.961 / 0.705 | 0.818 / 0.991 / 0.825 | 0.966 | -1.19 (0.96) |
| `noto_serif_sc` | 7 cm | ORIGINAL | `none` | 0.637 / 0.926 / 0.677 | 0.452 / 0.981 / 0.457 | 0.611 / 0.933 / 0.646 | 0.710 / 0.907 / 0.765 | 0.369 / 0.960 / 0.375 | 0.490 / 0.990 / 0.494 | 0.925 | -1.78 (0.51) |
| `noto_serif_sc` | 7 cm | ORIGINAL | `ends` | 0.638 / 0.926 / 0.684 | 0.718 / 0.934 / 0.760 | 0.600 / 0.937 / 0.634 | 0.746 / 0.892 / 0.826 | 0.682 / 0.828 / 0.795 | 0.734 / 0.983 / 0.745 | 0.959 | -0.72 (1.00) |
| `noto_serif_sc` | 7 cm | EXTENDED | `none` | 0.557 / 0.874 / 0.603 | 0.331 / 0.855 / 0.338 | 0.509 / 0.870 / 0.548 | 0.691 / 0.886 / 0.758 | 0.251 / 0.740 / 0.256 | 0.368 / 0.907 / 0.375 | 0.822 | -1.56 (0.00) |
| `noto_serif_sc` | 7 cm | EXTENDED | `ends` | 0.586 / 0.913 / 0.641 | 0.682 / 0.915 / 0.734 | 0.535 / 0.926 / 0.574 | 0.732 / 0.874 / 0.829 | 0.647 / 0.807 / 0.770 | 0.699 / 0.965 / 0.717 | 0.937 | -0.52 (0.97) |
| `noto_serif_sc` | 15 cm | ORIGINAL | `none` | 0.724 / 0.935 / 0.769 | 0.626 / 0.985 / 0.631 | 0.703 / 0.943 / 0.741 | 0.782 / 0.912 / 0.849 | 0.533 / 0.967 / 0.543 | 0.668 / 0.994 / 0.672 | 0.956 | -2.52 (0.82) |
| `noto_serif_sc` | 15 cm | ORIGINAL | `ends` | 0.744 / 0.936 / 0.790 | 0.762 / 0.977 / 0.774 | 0.724 / 0.947 / 0.759 | 0.800 / 0.905 / 0.878 | 0.712 / 0.943 / 0.741 | 0.785 / 0.993 / 0.790 | 0.971 | -1.66 (1.00) |
| `noto_serif_sc` | 15 cm | EXTENDED | `none` | 0.640 / 0.880 / 0.693 | 0.493 / 0.905 / 0.499 | 0.600 / 0.875 / 0.643 | 0.753 / 0.891 / 0.836 | 0.389 / 0.825 / 0.395 | 0.540 / 0.941 / 0.547 | 0.863 | -3.22 (0.08) |
| `noto_serif_sc` | 15 cm | EXTENDED | `ends` | 0.690 / 0.922 / 0.748 | 0.700 / 0.970 / 0.715 | 0.661 / 0.936 / 0.704 | 0.774 / 0.883 / 0.872 | 0.648 / 0.940 / 0.673 | 0.724 / 0.984 / 0.734 | 0.945 | -1.71 (0.95) |

Width error, ink minus own-outline width (mm), against the distance from the end along the median (ORIGINAL or
EXTENDED median as the end points), the four main sources pooled; cells mean (share of inked stations), stations at
a crossing or outside their own outline excluded:

| Tracking, characters | Box | End points | Technique | End | 0.00–0.01 em | 0.01–0.02 em | 0.02–0.03 em | 0.03–0.04 em | 0.04–0.06 em | 0.06–0.08 em | 0.08–0.12 em |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ideal, 300 | 7 cm | ORIGINAL | `none` | head | +0.06 (0.99) | -0.11 (1.00) | -0.15 (1.00) | -0.25 (1.00) | -0.23 (1.00) | -0.12 (1.00) | -0.11 (1.00) |
| ideal, 300 | 7 cm | ORIGINAL | `ends` | head | +0.22 (1.00) | -0.05 (1.00) | -0.17 (1.00) | -0.23 (1.00) | -0.20 (1.00) | -0.12 (1.00) | -0.10 (1.00) |
| ideal, 300 | 7 cm | ORIGINAL | `none` | tail | -0.56 (0.98) | -0.49 (1.00) | -0.40 (1.00) | -0.38 (1.00) | -0.30 (1.00) | -0.19 (1.00) | -0.10 (1.00) |
| ideal, 300 | 7 cm | ORIGINAL | `ends` | tail | -0.26 (1.00) | -0.37 (1.00) | -0.38 (1.00) | -0.35 (1.00) | -0.29 (1.00) | -0.18 (1.00) | -0.08 (1.00) |
| ideal, 300 | 7 cm | EXTENDED | `none` | head | +0.11 (0.78) | -0.21 (0.90) | -0.24 (0.95) | -0.28 (0.97) | -0.34 (0.98) | -0.19 (0.99) | -0.15 (1.00) |
| ideal, 300 | 7 cm | EXTENDED | `ends` | head | +0.73 (1.00) | +0.09 (1.00) | -0.09 (1.00) | -0.24 (1.00) | -0.26 (1.00) | -0.17 (1.00) | -0.13 (1.00) |
| ideal, 300 | 7 cm | EXTENDED | `none` | tail | -0.83 (0.55) | -0.96 (0.80) | -0.79 (0.89) | -0.63 (0.93) | -0.50 (0.96) | -0.33 (0.98) | -0.16 (0.99) |
| ideal, 300 | 7 cm | EXTENDED | `ends` | tail | +0.10 (1.00) | -0.36 (1.00) | -0.43 (1.00) | -0.47 (1.00) | -0.38 (1.00) | -0.29 (1.00) | -0.13 (1.00) |
| ideal, 300 | 15 cm | ORIGINAL | `none` | head | +0.09 (1.00) | -0.29 (1.00) | -0.43 (1.00) | -0.52 (1.00) | -0.51 (1.00) | -0.37 (1.00) | -0.33 (1.00) |
| ideal, 300 | 15 cm | ORIGINAL | `ends` | head | +0.14 (1.00) | -0.26 (1.00) | -0.39 (1.00) | -0.49 (1.00) | -0.49 (1.00) | -0.35 (1.00) | -0.32 (1.00) |
| ideal, 300 | 15 cm | ORIGINAL | `none` | tail | -0.99 (0.99) | -0.87 (1.00) | -0.77 (1.00) | -0.72 (1.00) | -0.62 (1.00) | -0.48 (1.00) | -0.37 (1.00) |
| ideal, 300 | 15 cm | ORIGINAL | `ends` | tail | -0.85 (1.00) | -0.84 (1.00) | -0.77 (1.00) | -0.71 (1.00) | -0.62 (1.00) | -0.48 (1.00) | -0.36 (1.00) |
| ideal, 300 | 15 cm | EXTENDED | `none` | head | +0.25 (0.79) | -0.53 (0.91) | -0.61 (0.95) | -0.67 (0.97) | -0.71 (0.98) | -0.48 (0.99) | -0.38 (1.00) |
| ideal, 300 | 15 cm | EXTENDED | `ends` | head | +0.94 (1.00) | -0.15 (1.00) | -0.35 (1.00) | -0.48 (1.00) | -0.60 (1.00) | -0.41 (1.00) | -0.36 (1.00) |
| ideal, 300 | 15 cm | EXTENDED | `none` | tail | -1.63 (0.54) | -1.86 (0.81) | -1.50 (0.89) | -1.22 (0.93) | -0.98 (0.96) | -0.74 (0.98) | -0.47 (0.99) |
| ideal, 300 | 15 cm | EXTENDED | `ends` | tail | -0.69 (1.00) | -1.16 (1.00) | -1.00 (1.00) | -0.87 (1.00) | -0.76 (1.00) | -0.63 (1.00) | -0.42 (1.00) |
| arm, 60 | 7 cm | ORIGINAL | `none` | head | -0.38 (0.90) | -0.42 (0.99) | -0.54 (0.99) | -0.69 (1.00) | -0.69 (1.00) | -0.46 (1.00) | -0.17 (1.00) |
| arm, 60 | 7 cm | ORIGINAL | `ends` | head | -0.45 (0.91) | -0.51 (0.99) | -0.61 (0.99) | -0.75 (1.00) | -0.73 (1.00) | -0.47 (1.00) | -0.18 (1.00) |
| arm, 60 | 7 cm | ORIGINAL | `none` | tail | -1.70 (0.45) | -1.51 (0.83) | -1.26 (0.95) | -1.04 (0.98) | -0.75 (0.99) | -0.41 (0.99) | -0.19 (0.98) |
| arm, 60 | 7 cm | ORIGINAL | `ends` | tail | -0.44 (1.00) | -0.52 (1.00) | -0.54 (1.00) | -0.58 (1.00) | -0.55 (0.99) | -0.38 (0.99) | -0.19 (0.98) |
| arm, 60 | 7 cm | EXTENDED | `none` | head | -0.47 (0.55) | -0.62 (0.87) | -0.59 (0.94) | -0.67 (0.97) | -0.81 (0.98) | -0.61 (0.99) | -0.29 (0.99) |
| arm, 60 | 7 cm | EXTENDED | `ends` | head | -0.42 (0.55) | -0.57 (0.96) | -0.57 (0.99) | -0.68 (0.99) | -0.84 (1.00) | -0.65 (1.00) | -0.32 (1.00) |
| arm, 60 | 7 cm | EXTENDED | `none` | tail | -1.33 (0.00) | -2.18 (0.22) | -1.94 (0.68) | -1.65 (0.83) | -1.21 (0.93) | -0.73 (0.97) | -0.35 (0.98) |
| arm, 60 | 7 cm | EXTENDED | `ends` | tail | -0.29 (0.95) | -0.50 (1.00) | -0.52 (1.00) | -0.57 (1.00) | -0.65 (1.00) | -0.56 (0.99) | -0.30 (0.99) |
| arm, 60 | 15 cm | ORIGINAL | `none` | head | -0.37 (0.98) | -0.67 (1.00) | -0.85 (1.00) | -1.03 (1.00) | -1.05 (1.00) | -0.72 (1.00) | -0.40 (1.00) |
| arm, 60 | 15 cm | ORIGINAL | `ends` | head | -0.52 (0.99) | -0.77 (1.00) | -0.90 (1.00) | -1.04 (1.00) | -1.03 (1.00) | -0.71 (1.00) | -0.41 (1.00) |
| arm, 60 | 15 cm | ORIGINAL | `none` | tail | -2.22 (0.82) | -1.74 (1.00) | -1.41 (1.00) | -1.15 (1.00) | -0.92 (1.00) | -0.58 (1.00) | -0.38 (1.00) |
| arm, 60 | 15 cm | ORIGINAL | `ends` | tail | -1.16 (1.00) | -1.18 (1.00) | -1.13 (1.00) | -1.04 (1.00) | -0.88 (1.00) | -0.58 (1.00) | -0.37 (1.00) |
| arm, 60 | 15 cm | EXTENDED | `none` | head | -0.28 (0.74) | -0.95 (0.90) | -0.99 (0.95) | -1.11 (0.97) | -1.27 (0.99) | -0.92 (0.99) | -0.55 (0.99) |
| arm, 60 | 15 cm | EXTENDED | `ends` | head | -0.11 (0.86) | -0.78 (1.00) | -0.90 (1.00) | -1.04 (1.00) | -1.22 (1.00) | -0.88 (1.00) | -0.53 (1.00) |
| arm, 60 | 15 cm | EXTENDED | `none` | tail | -2.65 (0.12) | -3.16 (0.69) | -2.56 (0.83) | -2.06 (0.90) | -1.47 (0.95) | -0.99 (0.98) | -0.56 (0.99) |
| arm, 60 | 15 cm | EXTENDED | `ends` | tail | -1.07 (0.96) | -1.44 (1.00) | -1.31 (1.00) | -1.32 (1.00) | -1.13 (1.00) | -0.84 (1.00) | -0.49 (1.00) |

On the arm (`report_planning.py table --ink ink`, the four sources pooled, `arm_table_{none,ends}.json`):

| Box | Technique | Per-sample width error mean / mean abs / p95 abs (mm) | Tip-set band mean / mean abs (mm) | Depth error mean / p95 (mm) | Tip error mean / p95 (mm) | IK non-converged | Limit counts | Steps / char |
|---|---|---|---|---|---|---|---|---|
| 7 cm | `none` | −0.21 / 0.84 / 2.85 | +2.65 / 3.25 | 0.53 / 1.36 | 2.93 / 5.55 | 0 | 0 | 690 |
| 7 cm | `ends` | −0.16 / 0.76 / 2.35 | +1.51 / 2.04 | 0.52 / 1.68 | 2.95 / 5.55 | 0 | 0 | 698 |
| 15 cm | `none` | −0.57 / 1.03 / 3.30 | +0.91 / 2.85 | 0.63 / 1.85 | 3.02 / 5.75 | 0 | 0 | 982 |
| 15 cm | `ends` | −0.52 / 1.02 / 3.10 | +0.73 / 2.41 | 0.70 / 2.48 | 3.23 / 5.79 | 0 | 0 | 936 |

The per-sample width error is taken at each technique's own samples (the extended median for `ends`).

- Whole glyph: `ends` raises arm IoU in every source and box, by 0.023–0.032 at 7 cm and 0.010–0.024 at 15 cm (pooled
  0.732 → 0.759 and 0.814 → 0.830; pooled recall 0.762 → 0.794 and 0.836 → 0.853, pooled precision 0.948 → 0.944 and
  0.969 → 0.969). Under ideal tracking pooled IoU rises 0.839 → 0.846 (7 cm) and 0.853 → 0.862 (15 cm); Make Me a Hanzi
  at 7 cm is the one cell where it falls (0.854 → 0.851, precision 0.963 → 0.950).
- Tails: arm tail-disc recall rises from 0.418 to 0.795 (7 cm) and 0.604 to 0.787 (15 cm) at the EXTENDED end points,
  0.503 → 0.804 and 0.689 → 0.817 at the ORIGINAL ones. Within 0.01 em of the extended tail the arm ink is 1.33 mm (7
  cm, no station inked) and 2.65 mm (15 cm, 12 % inked) narrower than the outline with `none`, 0.29 mm (95 %) and 1.07
  mm (96 %) with `ends`.
- TAPERED tails at 7 cm: precision falls from 0.967 to 0.840 under ideal tracking and from 0.953 to 0.812 on the arm
  (ORIGINAL end points); within 0.01 em of the extended tail the ideal-tracking ink of all tails is 0.10 mm wider than
  the outline (`none`: 0.83 mm narrower, 55 % of the stations inked). At 15 cm precision moves 0.960 → 0.936 (ideal) and
  0.964 → 0.941 (arm) at the ORIGINAL end points and rises at the EXTENDED ones (0.888 → 0.927, 0.871 → 0.939).
- Heads: on the arm, EXPOSED-head recall at 7 cm is 0.723 → 0.693 (ORIGINAL) and 0.677 → 0.671 (EXTENDED); at 15 cm it
  is 0.817 → 0.813 at the ORIGINAL end points and rises at the EXTENDED ones (0.773 → 0.789). HIDDEN-head recall rises
  in every pooled cell (arm 0.787 → 0.833 and 0.870 → 0.887 at the ORIGINAL end points). Under ideal tracking head-disc
  precision at 7 cm falls from 0.898 to 0.867 (ORIGINAL) and 0.862 to 0.830 (EXTENDED); at 15 cm it moves by at most
  0.005 and Ma Shan Zheng stays lowest (0.851–0.855 ORIGINAL).
- S3 (stroke) rises with `ends` in every pooled cell, most at the EXTENDED end points (arm 0.867 → 0.941 at 7 cm, 0.904
  → 0.955 at 15 cm).
- Steps per character: `ends` takes 4.7 % fewer at 15 cm (944 → 900 under ideal tracking, 982 → 936 on the arm) and 1 %
  more at 7 cm (663 → 670, 690 → 698).
- On the arm the depth error p95 rises with `ends` (1.36 → 1.68 mm at 7 cm, 1.85 → 2.48 mm at 15 cm) and the tip error
  mean at 15 cm by 0.21 mm; IK, contacts and limit counts stay 0.

Images and videos (glyph-overlap colours: ink on the glyph black, glyph not inked pink, ink outside the glyph blue):
- `runs/brush/technique_eval/phase5/sheets/<box>cm_<source>.png`: 12 characters (every fifth of the 60, `chars12_sheet.txt`; 订
  is missing in Noto Serif SC), each as ideal `none` | ideal `ends` | arm `none` | arm `ends` with IoU / precision /
  recall. With `ends` the stroke tips reach the outline ends that `none` leaves pink: the top 横 of 南 in LXGW WenKai and
  Noto Serif SC, whose original median stops 22–24 mm (LXGW WenKai) and 35–36 mm (Noto Serif SC) short of each end at 15
  cm, and the left 点 of 拉's 立 (13–17 mm at each end). Pink stays in both at the Song serif triangles at 横 ends, at the
  lower-left corner of 口 in 哎 and 咽 (Noto Serif SC), and as a band along one side of the arm strokes. Under ideal
  tracking at 7 cm, Make Me a Hanzi strokes carry a blue rim at their tips with `ends` (撇 and 捺 tips, 横 ends).
- `runs/brush/technique_eval/videos/{永,心,我}_lxgw_wenkai_15cm_{none,ends}.mp4` (arm, LXGW WenKai, 15 cm; 10.9–21.3 s, 0.27–0.56
  MB): `scripts/brush_episode_video.py` on
  `data/generated/ur3/technique_phase5/video_{none,ends}_15_lxgw_wenkai.canonical.h5`, episodes `ep_0` 永, `ep_1` 心,
  `ep_2` 我. The rebuilt ink differs from `arrays/paper_mask` in 0 pixels and the rebuilt press depth from
  `arrays/press_depth` by 0 in all six; the stored depth after the last step is 0.
- `runs/brush/technique_eval/videos/{永,心,我}_lxgw_wenkai_15cm_arm.png`: the final arm papers, `none` left and `ends` right. Arm
  IoU 0.817 → 0.836 (永), 0.842 → 0.859 (心), 0.828 → 0.861 (我). With `ends` the ink reaches the right end of 我's long 横
  (a pink blob with `none`), the tip of 心's 卧钩 and the tips of 永's 点, 撇 and 竖钩 hook. The blue wedges at the upper left
  of heads and the pink band along the lower side of strokes remain in both.

#### Existing planner with the dragged-contact model

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090 (no other GPU jobs; another user's short CPU jobs; 24 arm
and 8 replay processes started at once). The existing planner and techniques run with `configs/brush.json`
(kinematic) and `configs/brush_dragged.json` (dragged; the parameters up to commit `cbde9db`,
`git show cbde9db:configs/brush_dragged.json`), `--technique none` and `ends`
(`TechniqueSettings.default()`).
Raw output: `runs/brush/model_eval/phase3/` (`bitwise/`, `check/`, `ideal/`, `arm/`, `yw/` obs dirs, `ends/`,
`contact/`, `table/` JSON, `tables.md` with every source and both planners, `bristle_check.txt`, `images/`, `videos/`,
`scripts/`).

The kinematic configuration is unchanged by the model selection:
- Plans: 永你好世界 × the four main sources × 6 and 15 cm × naive and direction × `none` and `ends`, 160 plans (45,927
  rows `none`, 45,058 `ends`): all 10,728 arrays (`targets_burger`, `depth`, `stroke_index`; per stroke the samples,
  the six `PressProfile` fields and the sample rows; the planner and motion records) are bitwise equal to commit
  `b967e85` (`bitwise/baseline_master_b967e85.npz`, `compare_kinematic.txt`).
- Arm: 永 in LXGW WenKai at 15 cm, direction, `none` and `ends`: all 18 episode datasets (`arrays/paper_mask`
  included) and all 23 episode attributes are bitwise equal to `b967e85` and to episode `ep_0` of
  `data/generated/ur3/technique_phase5/video_{none,ends}_15_lxgw_wenkai.canonical.h5`, written before the dragged model.
  The `generation` attribute and the `summary.json` brush record equal those files' byte for byte (`b967e85` wrote
  `"dragged": null`; `compare_arm.txt`).
- `report_planning.py ends` reproduces `runs/brush/technique_eval/phase5/ideal_ends.json` (4,764 episodes, 40 rows, 10,000
  numeric fields) and `video_ends.json` (6 episodes, 8 rows, 2,000 fields): largest difference 0; the rebuilt plans
  give the stored overlaps and row counts in every group (`check/`).
- Plan and replay time, 20 LXGW WenKai characters at 15 cm, `ends`, one process: 55 / 188 ms per character before and
  after.

Dragged baseline runs:
- Ideal tracking: the 50 characters of `runs/brush/technique_eval/phase2/chars50_seed0.txt` × the four main sources ×
  15 cm, `--replay-only`, naive and direction planner; 198 episodes per cell (订 and 识 fail registration in Noto
  Serif SC).
- Arm: its first 20 characters (`chars20_arm.txt`) × the four sources × 7 cm, direction planner; 79 episodes per cell
  (订 fails). The kinematic runs of the same sets are the reference.
- 永 and 我 × the four sources × 7 and 15 cm on the arm, and under ideal tracking at 15 cm, for the images and the video.

Whole glyph (IoU / precision / recall, mean per episode):

| Source | Technique | Ideal 15 cm, naive: kinematic / dragged IoU | Ideal 15 cm, direction: kinematic | dragged | Arm 7 cm: kinematic | dragged | Ideal 7 cm (arm set): kinematic / dragged IoU |
|---|---|---|---|---|---|---|---|
| `makemeahanzi` | `none` | 0.887 / 0.643 | 0.874 / 0.969 / 0.899 | 0.650 / 0.789 / 0.787 | 0.697 / 0.935 / 0.731 | 0.529 / 0.815 / 0.600 | 0.848 / 0.581 |
| `makemeahanzi` | `ends` | 0.886 / 0.691 | 0.875 / 0.967 / 0.902 | 0.698 / 0.856 / 0.790 | 0.723 / 0.929 / 0.765 | 0.560 / 0.830 / 0.631 | 0.847 / 0.612 |
| `ma_shan_zheng` | `none` | 0.858 / 0.628 | 0.848 / 0.959 / 0.880 | 0.644 / 0.782 / 0.784 | 0.736 / 0.948 / 0.766 | 0.579 / 0.837 / 0.652 | 0.838 / 0.601 |
| `ma_shan_zheng` | `ends` | 0.860 / 0.664 | 0.851 / 0.956 / 0.886 | 0.677 / 0.814 / 0.801 | 0.762 / 0.946 / 0.796 | 0.603 / 0.850 / 0.674 | 0.840 / 0.628 |
| `lxgw_wenkai` | `none` | 0.878 / 0.710 | 0.873 / 0.974 / 0.894 | 0.720 / 0.847 / 0.827 | 0.758 / 0.954 / 0.786 | 0.630 / 0.870 / 0.694 | 0.854 / 0.665 |
| `lxgw_wenkai` | `ends` | 0.888 / 0.763 | 0.885 / 0.973 / 0.907 | 0.771 / 0.894 / 0.848 | 0.780 / 0.953 / 0.812 | 0.664 / 0.897 / 0.718 | 0.863 / 0.705 |
| `noto_serif_sc` | `none` | 0.828 / 0.674 | 0.818 / 0.967 / 0.841 | 0.685 / 0.855 / 0.774 | 0.692 / 0.943 / 0.722 | 0.578 / 0.870 / 0.632 | 0.795 / 0.612 |
| `noto_serif_sc` | `ends` | 0.845 / 0.718 | 0.836 / 0.966 / 0.861 | 0.727 / 0.888 / 0.800 | 0.725 / 0.940 / 0.760 | 0.620 / 0.884 / 0.674 | 0.813 / 0.655 |
| main four | `none` | 0.863 / 0.664 | 0.854 / 0.967 / 0.879 | 0.675 / 0.818 / 0.793 | 0.721 / 0.945 / 0.752 | 0.579 / 0.848 / 0.645 | 0.834 / 0.615 |
| main four | `ends` | 0.870 / 0.709 | 0.862 / 0.966 / 0.889 | 0.718 / 0.863 / 0.810 | 0.748 / 0.942 / 0.783 | 0.612 / 0.865 / 0.674 | 0.841 / 0.650 |

Steps per character (main four): ideal 15 cm 955 (kinematic) and 961 (dragged) with `none` and the direction planner,
969 with naive, 910 with `ends` for both models and planners; arm 7 cm 732–733 (`none`) and 742 (`ends`).

End discs, the four main sources pooled (radius 0.04 em; mean per end of IoU / precision / recall; ends per technique:
ideal 1,897 heads (1,345 EXPOSED, 552 HIDDEN) and 1,897 tails (540 TAPERED, 1,357 RETURNING), arm 836 heads (591 /
245) and 836 tails (238 / 598); naive and the ideal tracking of the arm set in `tables.md`):

| Tracking | End points | Model | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails | S3 stroke |
|---|---|---|---|---|---|---|---|---|---|---|
| ideal, 15 cm, direction | ORIGINAL | kinematic | `none` | 0.812 / 0.906 / 0.891 | 0.819 / 0.985 / 0.828 | 0.815 / 0.922 / 0.879 | 0.806 / 0.868 / 0.922 | 0.701 / 0.962 / 0.720 | 0.866 / 0.994 / 0.871 | 0.963 |
| ideal, 15 cm, direction | ORIGINAL | kinematic | `ends` | 0.826 / 0.901 / 0.911 | 0.848 / 0.971 / 0.868 | 0.832 / 0.916 / 0.902 | 0.812 / 0.864 / 0.933 | 0.764 / 0.937 / 0.804 | 0.881 / 0.985 / 0.893 | 0.966 |
| ideal, 15 cm, direction | ORIGINAL | dragged | `none` | 0.585 / 0.603 / 0.960 | 0.414 / 0.964 / 0.430 | 0.600 / 0.623 / 0.950 | 0.548 / 0.554 / 0.984 | 0.409 / 0.971 / 0.421 | 0.416 / 0.962 / 0.433 | 0.745 |
| ideal, 15 cm, direction | ORIGINAL | dragged | `ends` | 0.623 / 0.660 / 0.933 | 0.548 / 0.972 / 0.563 | 0.648 / 0.690 / 0.926 | 0.564 / 0.586 / 0.951 | 0.553 / 0.978 / 0.564 | 0.546 / 0.969 / 0.562 | 0.890 |
| ideal, 15 cm, direction | EXTENDED | kinematic | `none` | 0.766 / 0.873 / 0.862 | 0.757 / 0.955 / 0.767 | 0.766 / 0.888 / 0.842 | 0.768 / 0.836 / 0.909 | 0.618 / 0.907 / 0.633 | 0.813 / 0.974 / 0.820 | 0.936 |
| ideal, 15 cm, direction | EXTENDED | kinematic | `ends` | 0.790 / 0.872 / 0.897 | 0.815 / 0.963 / 0.840 | 0.797 / 0.890 / 0.885 | 0.776 / 0.829 / 0.927 | 0.734 / 0.928 / 0.777 | 0.847 / 0.976 / 0.865 | 0.962 |
| ideal, 15 cm, direction | EXTENDED | dragged | `none` | 0.510 / 0.538 / 0.940 | 0.348 / 0.838 / 0.371 | 0.530 / 0.567 / 0.922 | 0.462 / 0.469 / 0.985 | 0.323 / 0.822 / 0.339 | 0.358 / 0.844 / 0.383 | 0.748 |
| ideal, 15 cm, direction | EXTENDED | dragged | `ends` | 0.544 / 0.574 / 0.939 | 0.471 / 0.955 / 0.492 | 0.569 / 0.607 / 0.923 | 0.485 / 0.493 / 0.976 | 0.482 / 0.964 / 0.497 | 0.467 / 0.951 / 0.489 | 0.858 |
| arm, 7 cm, direction | ORIGINAL | kinematic | `none` | 0.693 / 0.924 / 0.738 | 0.502 / 0.979 / 0.509 | 0.688 / 0.941 / 0.722 | 0.704 / 0.883 / 0.779 | 0.405 / 0.956 / 0.417 | 0.540 / 0.988 / 0.545 | 0.920 |
| arm, 7 cm, direction | ORIGINAL | kinematic | `ends` | 0.680 / 0.924 / 0.729 | 0.763 / 0.935 / 0.806 | 0.659 / 0.948 / 0.688 | 0.731 / 0.868 / 0.828 | 0.686 / 0.821 / 0.807 | 0.793 / 0.981 / 0.806 | 0.954 |
| arm, 7 cm, direction | ORIGINAL | dragged | `none` | 0.543 / 0.649 / 0.756 | 0.170 / 0.941 / 0.176 | 0.553 / 0.662 / 0.755 | 0.520 / 0.616 / 0.758 | 0.112 / 0.893 / 0.116 | 0.192 / 0.960 / 0.199 | 0.841 |
| arm, 7 cm, direction | ORIGINAL | dragged | `ends` | 0.544 / 0.672 / 0.736 | 0.350 / 0.962 / 0.358 | 0.556 / 0.698 / 0.726 | 0.516 / 0.610 / 0.760 | 0.390 / 0.948 / 0.400 | 0.334 / 0.967 / 0.341 | 0.887 |
| arm, 7 cm, direction | EXTENDED | kinematic | `none` | 0.663 / 0.902 / 0.715 | 0.424 / 0.927 / 0.431 | 0.650 / 0.917 / 0.689 | 0.693 / 0.868 / 0.780 | 0.320 / 0.836 / 0.327 | 0.466 / 0.964 / 0.473 | 0.879 |
| arm, 7 cm, direction | EXTENDED | kinematic | `ends` | 0.665 / 0.915 / 0.721 | 0.747 / 0.927 / 0.796 | 0.643 / 0.942 / 0.676 | 0.719 / 0.851 / 0.830 | 0.679 / 0.806 / 0.814 | 0.774 / 0.975 / 0.789 | 0.943 |
| arm, 7 cm, direction | EXTENDED | dragged | `none` | 0.500 / 0.605 / 0.750 | 0.178 / 0.540 / 0.188 | 0.506 / 0.621 / 0.735 | 0.487 / 0.567 / 0.787 | 0.116 / 0.333 / 0.122 | 0.203 / 0.622 / 0.214 | 0.688 |
| arm, 7 cm, direction | EXTENDED | dragged | `ends` | 0.509 / 0.627 / 0.734 | 0.287 / 0.945 / 0.298 | 0.519 / 0.656 / 0.711 | 0.486 / 0.556 / 0.791 | 0.311 / 0.946 / 0.323 | 0.278 / 0.945 / 0.289 | 0.869 |

Contact on the row of each body sample, distance to the planned median (mm, mean / p95; `report_planning.py
contact`, the four main sources pooled; per source in `tables.md`):

| Tracking | Planner | Model | Technique | Samples (lifted) | All samples | Corners: vertices, mean / p95 at them | Corner windows: samples, mean / p95 | Largest | Contact to its own sample |
|---|---|---|---|---|---|---|---|---|---|
| ideal, 15 cm | naive | dragged | `none` | 61,904 (0) | 0.63 / 1.89 | 717, 0.74 / 1.78 | 4,191, 1.53 / 3.43 | 5.95 | 5.78 / 8.73 |
| ideal, 15 cm | naive | dragged | `ends` | 66,972 (0) | 0.59 / 1.82 | 758, 0.70 / 1.75 | 4,444, 1.50 / 3.42 | 6.02 | 5.66 / 8.63 |
| ideal, 15 cm | direction | dragged | `none` | 61,904 (0) | 0.59 / 1.80 | 717, 0.76 / 1.77 | 4,191, 1.48 / 2.90 | 5.35 | 5.67 / 8.52 |
| ideal, 15 cm | direction | dragged | `ends` | 66,972 (0) | 0.55 / 1.80 | 758, 0.72 / 1.75 | 4,444, 1.45 / 2.88 | 5.41 | 5.56 / 8.44 |
| ideal, 15 cm | either | kinematic | either | as dragged | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 | 0.00 / 0.00 |
| ideal, 7 cm (arm set) | direction | dragged | `none` | 12,836 (0) | 0.53 / 1.74 | 233, 0.31 / 0.91 | 1,303, 0.79 / 1.70 | 2.63 | 3.28 / 4.59 |
| ideal, 7 cm (arm set) | direction | dragged | `ends` | 13,872 (0) | 0.50 / 1.80 | 263, 0.35 / 0.99 | 1,479, 0.79 / 1.73 | 2.68 | 3.25 / 4.55 |
| arm, 7 cm | direction | kinematic | `none` | 12,836 (380) | 0.18 / 0.61 | 233, 0.38 / 0.77 | 1,303, 0.58 / 1.22 | 1.50 | 2.46 / 3.00 |
| arm, 7 cm | direction | kinematic | `ends` | 13,872 (835) | 0.17 / 0.59 | 263, 0.38 / 0.78 | 1,479, 0.55 / 1.19 | 1.46 | 2.50 / 3.00 |
| arm, 7 cm | direction | dragged | `none` | 12,836 (377) | 0.68 / 1.71 | 233, 0.36 / 1.19 | 1,303, 1.03 / 2.32 | 3.01 | 5.57 / 7.24 |
| arm, 7 cm | direction | dragged | `ends` | 13,872 (835) | 0.63 / 1.82 | 263, 0.42 / 1.36 | 1,479, 1.04 / 2.29 | 3.14 | 5.60 / 7.22 |

By position along the stroke (dragged, direction, ideal tracking at 15 cm, the first 60 episodes:
`contact/by_position.txt`), mean / p95 / max (mm): first 2 mm of arc 1.57 / 1.79 / 1.80 (`none`) and 1.52 / 1.80 / 1.80
(`ends`); 2–6 mm 1.17 / 1.79 / 1.80 and 0.96 / 1.80 / 1.80; from 12 mm to 6 mm before the tail 0.44 / 1.93 / 4.45 and
0.46 / 1.95 / 4.43; the last 6 mm 0.36 / 1.18 / 3.73 and 0.28 / 0.91 / 2.62.

On the arm (`report_planning.py table --ink ink`, the four sources pooled, `table/arm_*.json`):

| Model | Technique | Per-sample width error mean / mean abs / p95 abs (mm) | Lateral offset (mm) | Missed share | Depth error mean / p95 (mm) | Tip error mean / p95 (mm) | IK non-converged | Limit counts | Steps / char |
|---|---|---|---|---|---|---|---|---|---|
| kinematic | `none` | −0.18 / 0.91 / 3.25 | 1.00 | 0.011 | 0.53 / 1.37 | 2.93 / 5.55 | 0 | 0 | 732 |
| kinematic | `ends` | −0.14 / 0.80 / 2.75 | 0.79 | 0.004 | 0.53 / 1.67 | 2.94 / 5.55 | 0 | 0 | 742 |
| dragged | `none` | −0.11 / 1.52 / 5.50 | 1.86 | 0.025 | 0.55 / 1.39 | 2.92 / 5.55 | 0 | 0 | 733 |
| dragged | `ends` | −0.20 / 1.42 / 5.00 | 1.42 | 0.014 | 0.54 / 1.69 | 2.94 / 5.55 | 0 | 0 | 742 |

Under ideal tracking at 15 cm (direction) the per-sample width error is −0.41 / 0.79 / 2.35 mm (kinematic `none`) and
+0.56 / 2.69 / 10.60 mm (dragged `none`), −0.36 / 0.83 / 2.55 and +0.20 / 2.30 / 8.75 mm with `ends`
(`table/ideal_*.json`).

- Whole glyph: the dragged model lowers pooled IoU under ideal tracking at 15 cm by 0.18 (`none`, 0.854 → 0.675) and
  0.14 (`ends`, 0.862 → 0.718) with the direction planner, by 0.20 and 0.16 with naive; on the arm at 7 cm by 0.14
  (0.721 → 0.579, 0.748 → 0.612). Precision falls more than recall (0.967 → 0.818, recall 0.879 → 0.793). `ends`
  raises the dragged IoU by 0.04–0.05 under ideal tracking and 0.03 on the arm, as for the kinematic model. From ideal
  tracking to the arm at 7 cm the dragged IoU falls by 0.036–0.038, the kinematic by 0.093–0.113.
- Heads: the dragged head discs have precision 0.60–0.66 and recall 0.93–0.96 (kinematic 0.90 / 0.89–0.91) at the
  ORIGINAL end points under ideal tracking. The first plunge row (0.5 mm) touches down with the contact at
  r(0.5 mm) = 1.8 mm along the reset deflection (view angle 150°: up and left in the top-down view). The plunge in
  place and the 2 dwell rows of `none` keep the handle within the lag, so the contact holds there and the press level
  grows by 0.083 per held row (a plunge to 5 mm reaches press level 0.76 and the dwell 0.93, with the contact
  1.80 mm from the handle throughout), so the head gets a disc of up to twice the dragged radius beside the head,
  outside the glyph. `ends` touches down at 1.0 mm contact depth after 2 plunge rows and
  leaves smaller, teardrop-shaped blobs. The contact stays at that touch-down point for the first samples: 1.52–1.57 mm
  mean distance to the median over the first 2 mm of arc, at most 1.80 mm, which sets the pooled p95 of 1.80 mm.
- Tails: tail-disc recall falls to 0.43 (`none`) and 0.56 (`ends`) against 0.83 and 0.87 (ideal, ORIGINAL), 0.18
  and 0.36 against 0.51 and 0.81 on the arm. The contact trails the handle by the lag (contact to its own sample
  5.6–5.7 mm mean at 15 cm, 3.3 mm at 7 cm, against r = 1.5 + 0.6 d mm), so the ink stops about one lag before the
  last sample. On the arm the tip also lags its target, and the contact is 5.6 mm from its own sample at 7 cm.
- `ends` at TAPERED tails holds 4 rows at the tail end; the held contact grows a round blob there (the 撇 tails in the
  video and the 永 / 我 images), where the kinematic model stamps the same footprint.
- Corners: the contact cuts the inside of a corner; in the 10 mm after a vertex its distance to the median is
  1.45–1.53 mm mean and 2.9–3.4 mm p95 at 15 cm (0.79 / 1.7 mm at 7 cm), the largest 5.4–6.0 mm. Along the middle
  of the strokes the mean is 0.44–0.46 mm.
- Direction planner: the simulated deflection at `max_depth` differs from the deflection `BrushInk` produces on the
  same rows by 9.7° mean, 34.7° p95 and up to 179.7° (`none`; 9.4°, 33.5°, 180.0° `ends`), against 0.00° for the
  kinematic model (`bristle_check.txt`: 20 characters × the four sources at 15 cm, 26,084 and 28,263 samples). With
  the replayed deflection the swept width per depth is 0.991–0.992 of the planned one on average and 0.84–0.85 at
  the 5th percentile. The direction planner gives the dragged model 0.009–0.011 more IoU than naive.
- Arm tracking does not depend on the model: tip error 2.92–2.94 mm mean, 5.55 mm p95; depth error 0.53–0.55 mm mean;
  IK, contacts and limit counts 0 in every cell. The ink rebuilt from the stored tips equals `arrays/paper_mask` in
  every arm episode of both models (`report_planning.py contact`).
- Runtime with 24 arm and 8 replay processes at once: an arm process of 20 characters at 7 cm took 193–215 s, a
  replay process of 200 episodes at 15 cm 199–226 s. `report_planning.py ends`: 0.36–0.40 s per ideal episode and
  0.56–0.59 s per arm episode (4 or 8 workers); `contact`: 26–29 s for 396 ideal episodes with 4 workers. Each
  process held 432 MiB of GPU memory.
- Storage: the 16 arm files took 9.7 GB (0.57–0.63 GB each, 41.7 KB per row); the 永 / 我 files 1.5 GB. They were
  removed after measuring except `data/generated/ur3/brush_phase3/yw_dragged_ends_15.canonical.h5` (226 MB, the
  video episodes).

Images and video (glyph-overlap colours as above; handle path green, contact path red):
- `images/{ideal_15cm,arm_7cm,arm_15cm}/<source>.png`: 永 and 我, glyph | kinematic `none` | kinematic `ends` |
  dragged `none` | dragged `ends` with IoU / precision / recall. With the dragged model every stroke head carries a
  blue disc up and to the left of the head (largest in Ma Shan Zheng, whose strokes are pressed deepest), the stroke
  tails and hook tips stay pink for about one lag, the outer corners of 横折 and 横折钩 are pink while the red contact
  path cuts inside, and the 撇 tails held by `ends` end in round blobs. At 7 cm the blobs are smaller and the dragged
  strokes narrower than the kinematic ones.
- `videos/永_lxgw_wenkai_15cm_ends_dragged.mp4` (arm, 15.6 s, 0.40 MB) from episode `ep_4` of
  `yw_dragged_ends_15.canonical.h5`: the red outline is the dragged teardrop trailing the blue handle dot, its tip
  pointing back along the stroke. The rebuilt ink differs from `arrays/paper_mask` in 0 of 997,920 pixels and the
  rebuilt press depth from `arrays/press_depth` by 0. `videos/永_lxgw_wenkai_15cm_ends_kinematic.mp4` renders
  episode `ep_0` of `data/generated/ur3/technique_phase5/video_ends_15_lxgw_wenkai.canonical.h5` (kinematic) with the
  same script (0 differing pixels, the dot at the belly centre).

#### Contact path for the dragged model

Measured on 2026-11-20, MuJoCo 3.17.0; ideal tracking on the CPU (30 replay processes at once, load average up to
43 on 32 threads), the arm with EGL on the RTX 5090 (24 processes; no other GPU job ran during them). Configurations:
`configs/brush.json` (kinematic), `configs/brush_dragged.json` with the parameters up to commit `cbde9db`
(`git show cbde9db:configs/brush_dragged.json`) without the contact path (the existing planner,
"no path") and with it ("path", `ContactPathSettings.default()` unless a threshold is given), `--technique none` and
`ends` (`TechniqueSettings.default()`), naive planner unless stated. Characters: the 50 of
`runs/brush/technique_eval/phase2/chars50_seed0.txt` × the four main sources (198 episodes per cell; 订 and 识 fail
registration in Noto Serif SC) at 15 and 7 cm under ideal tracking; its first 20 (`chars20_arm.txt`, 79 episodes per
cell) on the arm at 7 cm. Raw output: `runs/brush/model_eval/phase4/` (`bitwise/`, `ideal/`, `arm/`, `ends/`,
`contact/`, `shapes/`, `table/`, `check/`, `overlays/`, `images/`, `tables_15.md`, `tables_7.md`, `tables_arm.md`
with every source, `bristle_check.txt`, `tangent_probe.txt`, `scripts/`).

Unchanged without a contact path:
- Plans of 永你好世界 × the four sources × 6 and 15 cm × naive and direction × `none` and `ends`: all 10,728 arrays of
  the 160 kinematic plans and all 10,728 of the 160 dragged plans without a contact path (46,098 / 45,066 rows) are
  bitwise equal to commit `16704ce` (`bitwise/baseline{,_dragged}_master_16704ce.npz`, `scripts/plan_arrays.py`); the
  motion records are included, so a plan without a contact path records no `contact_path`.
- The re-run of the "no path" cells and their kinematic references reproduces the measurements of section Existing
  planner with the dragged-contact model: `report_planning.py ends` 20 rows × 250 fields per model and planner,
  largest difference 0; `contact` largest difference 9e-16 mm.
- `report_stroke_shapes.py glyphs` on inputs of `docs/stroke_shapes.md` (LXGW WenKai, 15 cm, 25 targets and both
  techniques' 600 ink masks of `runs/brush/technique_eval/phase5/ideal/`): the 12,753 records equal those of
  `runs/brush/model_eval/phase2/records.csv.gz` in every column, plus the new `boundary`; `synthetic` prints
  `runs/brush/model_eval/phase2/synthetic.log` byte for byte (`check/`).

Whole glyph, ideal tracking (IoU / precision / recall; steps per character):

| Box | Source | Technique | Kinematic | Dragged, no path | Dragged, path | Steps (same order) |
|---|---|---|---|---|---|---|
| 15 cm | `makemeahanzi` | `none` | 0.887 / 0.938 / 0.942 | 0.643 / 0.776 / 0.789 | 0.874 / 0.912 / 0.954 | 879 / 879 / 911 |
| 15 cm | `makemeahanzi` | `ends` | 0.886 / 0.936 / 0.943 | 0.691 / 0.843 / 0.793 | 0.875 / 0.911 / 0.956 | 857 / 857 / 890 |
| 15 cm | `ma_shan_zheng` | `none` | 0.858 / 0.926 / 0.921 | 0.628 / 0.755 / 0.789 | 0.837 / 0.888 / 0.936 | 934 / 934 / 983 |
| 15 cm | `ma_shan_zheng` | `ends` | 0.860 / 0.925 / 0.925 | 0.664 / 0.792 / 0.804 | 0.855 / 0.901 / 0.944 | 858 / 858 / 905 |
| 15 cm | `lxgw_wenkai` | `none` | 0.878 / 0.940 / 0.930 | 0.710 / 0.829 / 0.831 | 0.870 / 0.924 / 0.936 | 1029 / 1029 / 1061 |
| 15 cm | `lxgw_wenkai` | `ends` | 0.888 / 0.939 / 0.942 | 0.763 / 0.881 / 0.851 | 0.906 / 0.957 / 0.944 | 940 / 940 / 972 |
| 15 cm | `noto_serif_sc` | `none` | 0.828 / 0.933 / 0.881 | 0.674 / 0.831 / 0.779 | 0.841 / 0.936 / 0.892 | 1036 / 1036 / 1080 |
| 15 cm | `noto_serif_sc` | `ends` | 0.845 / 0.932 / 0.900 | 0.718 / 0.870 / 0.804 | 0.863 / 0.947 / 0.907 | 990 / 990 / 1032 |
| 15 cm | main four | `none` | 0.863 / 0.934 / 0.919 | 0.664 / 0.798 / 0.797 | 0.856 / 0.915 / 0.930 | 969 / 969 / 1008 |
| 15 cm | main four | `ends` | 0.870 / 0.933 / 0.928 | 0.709 / 0.846 / 0.813 | 0.875 / 0.929 / 0.938 | 910 / 910 / 949 |
| 15 cm, direction | main four | `none` | 0.854 / 0.967 / 0.879 | 0.675 / 0.818 / 0.793 | 0.856 / 0.933 / 0.913 | 955 / 961 / 999 |
| 15 cm, direction | main four | `ends` | 0.862 / 0.966 / 0.889 | 0.718 / 0.863 / 0.810 | 0.870 / 0.939 / 0.922 | 910 / 910 / 948 |
| 7 cm | main four | `none` | 0.847 / 0.920 / 0.914 | 0.612 / 0.785 / 0.734 | 0.858 / 0.925 / 0.923 | 678 / 678 / 709 |
| 7 cm | main four | `ends` | 0.851 / 0.913 / 0.926 | 0.647 / 0.812 / 0.760 | 0.871 / 0.930 / 0.933 | 679 / 679 / 711 |
| 7 cm, direction | main four | `none` | 0.838 / 0.963 / 0.866 | 0.618 / 0.815 / 0.718 | 0.833 / 0.943 / 0.878 | 671 / 673 / 704 |
| 7 cm, direction | main four | `ends` | 0.845 / 0.954 / 0.880 | 0.654 / 0.839 / 0.746 | 0.842 / 0.939 / 0.891 | 679 / 679 / 710 |

End discs, ideal tracking, four sources pooled (radius 0.04 em; mean per end of IoU / precision / recall):

| Box | End points | Configuration | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails |
|---|---|---|---|---|---|---|---|---|---|
| 15 cm | ORIGINAL | kinematic | `none` | 0.821 / 0.891 / 0.916 | 0.851 / 0.959 / 0.882 | 0.827 / 0.910 / 0.903 | 0.807 / 0.845 / 0.947 | 0.757 / 0.888 / 0.838 | 0.889 / 0.988 / 0.899 |
| 15 cm | ORIGINAL | kinematic | `ends` | 0.830 / 0.887 / 0.928 | 0.872 / 0.947 / 0.917 | 0.838 / 0.906 / 0.919 | 0.808 / 0.842 / 0.952 | 0.797 / 0.866 / 0.909 | 0.901 / 0.979 / 0.920 |
| 15 cm | ORIGINAL | no path | `none` | 0.582 / 0.596 / 0.967 | 0.417 / 0.959 / 0.435 | 0.597 / 0.616 / 0.957 | 0.544 / 0.547 / 0.992 | 0.411 / 0.965 / 0.425 | 0.419 / 0.957 / 0.439 |
| 15 cm | ORIGINAL | no path | `ends` | 0.622 / 0.654 / 0.942 | 0.550 / 0.968 / 0.567 | 0.646 / 0.685 / 0.932 | 0.563 / 0.578 / 0.965 | 0.555 / 0.976 / 0.567 | 0.548 / 0.966 / 0.567 |
| 15 cm | ORIGINAL | path | `none` | 0.763 / 0.791 / 0.963 | 0.861 / 0.978 / 0.880 | 0.778 / 0.813 / 0.953 | 0.727 / 0.735 / 0.987 | 0.806 / 0.980 / 0.821 | 0.883 / 0.977 / 0.904 |
| 15 cm | ORIGINAL | path | `ends` | 0.814 / 0.867 / 0.939 | 0.863 / 0.915 / 0.941 | 0.834 / 0.903 / 0.922 | 0.766 / 0.781 / 0.981 | 0.851 / 0.951 / 0.890 | 0.867 / 0.901 / 0.962 |
| 15 cm | EXTENDED | kinematic | `ends` | 0.793 / 0.856 / 0.917 | 0.840 / 0.941 / 0.887 | 0.802 / 0.877 / 0.905 | 0.770 / 0.805 / 0.947 | 0.775 / 0.870 / 0.878 | 0.865 / 0.969 / 0.890 |
| 15 cm | EXTENDED | no path | `ends` | 0.539 / 0.566 / 0.945 | 0.473 / 0.951 / 0.496 | 0.565 / 0.600 / 0.929 | 0.475 / 0.481 / 0.985 | 0.483 / 0.959 / 0.500 | 0.469 / 0.947 / 0.494 |
| 15 cm | EXTENDED | path | `ends` | 0.776 / 0.835 / 0.929 | 0.821 / 0.890 / 0.921 | 0.797 / 0.874 / 0.908 | 0.724 / 0.740 / 0.979 | 0.804 / 0.932 / 0.855 | 0.828 / 0.873 / 0.947 |
| 7 cm | ORIGINAL | kinematic | `ends` | 0.790 / 0.844 / 0.926 | 0.832 / 0.901 / 0.918 | 0.802 / 0.863 / 0.919 | 0.761 / 0.797 / 0.944 | 0.746 / 0.792 / 0.929 | 0.866 / 0.944 / 0.913 |
| 7 cm | ORIGINAL | no path | `ends` | 0.568 / 0.624 / 0.870 | 0.439 / 0.955 / 0.455 | 0.581 / 0.646 / 0.859 | 0.536 / 0.572 / 0.897 | 0.482 / 0.949 / 0.501 | 0.422 / 0.958 / 0.437 |
| 7 cm | ORIGINAL | path | `none` | 0.785 / 0.827 / 0.947 | 0.838 / 0.979 / 0.856 | 0.794 / 0.847 / 0.934 | 0.761 / 0.776 / 0.978 | 0.782 / 0.982 / 0.795 | 0.861 / 0.978 / 0.880 |
| 7 cm | ORIGINAL | path | `ends` | 0.798 / 0.854 / 0.930 | 0.830 / 0.871 / 0.949 | 0.810 / 0.881 / 0.913 | 0.768 / 0.789 / 0.972 | 0.788 / 0.855 / 0.910 | 0.848 / 0.877 / 0.964 |

Contact on the row of each body sample, distance to the median (mm, mean / p95; four sources pooled; `report_planning.py
contact`, positions from `scripts/contact_detail.py`). The kinematic contact is the handle axis (0 everywhere):

| Tracking, box | Configuration | Technique | All samples | Vertices (n) | 10 mm after a vertex | First 1 mm | Last 1 mm | Contact to own sample | Max |
|---|---|---|---|---|---|---|---|---|---|
| ideal, 15 cm | no path | `none` | 0.63 / 1.89 | 0.74 / 1.78 (717) | 1.53 / 3.43 | 1.61 / 1.80 | 0.36 / 1.17 | 5.78 / 8.73 | 5.95 |
| ideal, 15 cm | no path | `ends` | 0.59 / 1.82 | 0.70 / 1.75 (758) | 1.50 / 3.42 | 1.64 / 1.80 | 0.13 / 0.42 | 5.66 / 8.63 | 6.02 |
| ideal, 15 cm | path | `none` | 0.03 / 0.15 | 0.08 / 0.33 (717) | 0.06 / 0.25 | 0.00 / 0.02 | 0.01 / 0.03 | 0.03 / 0.15 | 0.48 |
| ideal, 15 cm | path | `ends` | 0.03 / 0.14 | 0.08 / 0.34 (758) | 0.06 / 0.26 | 0.00 / 0.01 | 0.00 / 0.02 | 0.03 / 0.15 | 0.55 |
| ideal, 15 cm, direction | path | `none` / `ends` | 0.03 / 0.15; 0.03 / 0.14 | 0.07 / 0.32; 0.08 / 0.34 | 0.06 / 0.24; 0.06 / 0.24 | 0.00 / 0.02; 0.00 / 0.01 | 0.01 / 0.03; 0.00 / 0.02 | 0.03 / 0.15; 0.03 / 0.14 | 0.42; 0.45 |
| ideal, 7 cm | no path | `ends` | 0.53 / 1.80 | 0.34 / 1.03 (646) | 0.91 / 2.04 | 1.65 / 1.80 | 0.21 / 0.65 | 3.40 / 4.79 | 3.44 |
| ideal, 7 cm | path | `none` | 0.04 / 0.17 | 0.03 / 0.24 (578) | 0.04 / 0.20 | 0.01 / 0.02 | 0.01 / 0.03 | 0.04 / 0.17 | 0.35 |
| ideal, 7 cm | path | `ends` | 0.03 / 0.16 | 0.04 / 0.25 (646) | 0.04 / 0.20 | 0.00 / 0.02 | 0.01 / 0.03 | 0.04 / 0.17 | 0.35 |
| arm, 7 cm | kinematic | `none` / `ends` | 0.18 / 0.61; 0.17 / 0.59 | 0.38 / 0.78; 0.38 / 0.78 | 0.58 / 1.22; 0.56 / 1.20 | — | — | 2.46 / 3.00; 2.50 / 3.00 | 1.47; 1.48 |
| arm, 7 cm | no path | `none` / `ends` | 0.70 / 1.73; 0.66 / 1.89 | 0.38 / 1.38; 0.46 / 1.43 | 1.02 / 2.46; 1.05 / 2.47 | — | — | 5.67 / 7.32; 5.69 / 7.30 | 3.61; 3.32 |
| arm, 7 cm | path | `none` / `ends` | 0.31 / 1.04; 0.29 / 1.05 | 0.44 / 0.98; 0.47 / 0.95 | 0.56 / 1.18; 0.54 / 1.18 | — | — | 2.51 / 3.01; 2.49 / 3.00 | 2.29; 1.87 |

Lifted body samples on the arm (no footprint on the row): 257 of 12,836 (`none`) and 442 of 13,872 (`ends`) with the
path, 363 and 835 for both models without it. The ink rebuilt from the stored tips equals `arrays/paper_mask` in every
arm episode (0 differing pixels).

Arc threshold sweep, ideal tracking, 15 cm, four sources pooled (rows, arc samples and arc rows per character; 折
corner and hook columns: ink − own target per stroke, median [IQR] (mean |difference|), section 折 corners below):

| Technique | Threshold | Whole glyph | Contact all / vertices / 10 mm after (mean / p95, mm) | Rows | Arc samples | Arc rows | 折 mitre inset | 横折 shoulder before | Hook bend ratio |
|---|---|---|---|---|---|---|---|---|---|
| `none` | no path | 0.664 / 0.798 / 0.797 | 0.63 / 1.89; 0.74 / 1.78; 1.53 / 3.43 | 969 | — | — | +0.64 [+0.25, +1.25] (0.95) | −0.01 [−0.64, +0.08] (0.35) | −0.15 [−0.44, −0.08] (0.36) |
| `none` | 20° | 0.854 / 0.909 / 0.935 | 0.02 / 0.11; 0.01 / 0.04; 0.03 / 0.12 | 1027 | 15.0 | 42.4 | +0.20 [−0.07, +0.87] (1.10) | +0.17 [+0.03, +0.37] (0.31) | +0.27 [+0.12, +0.41] (0.35) |
| `none` | 35° | 0.856 / 0.915 / 0.930 | 0.03 / 0.15; 0.08 / 0.33; 0.06 / 0.25 | 1008 | 5.3 | 23.8 | +0.29 [−0.01, +0.86] (1.14) | +0.13 [−0.01, +0.27] (0.28) | +0.23 [+0.01, +0.43] (0.32) |
| `none` | 50° | 0.857 / 0.920 / 0.926 | 0.04 / 0.17; 0.21 / 0.47; 0.12 / 0.40 | 1000 | 2.6 | 16.0 | +0.36 [+0.06, +0.92] (1.04) | +0.13 [−0.03, +0.26] (0.28) | +0.06 [−0.03, +0.40] (0.27) |
| `none` | 70° | 0.858 / 0.926 / 0.922 | 0.04 / 0.19; 0.33 / 0.60; 0.17 / 0.50 | 995 | 1.4 | 11.0 | +0.39 [+0.07, +0.89] (0.97) | +0.13 [−0.01, +0.26] (0.28) | +0.02 [−0.03, +0.10] (0.19) |
| `ends` | no path | 0.709 / 0.846 / 0.813 | 0.59 / 1.82; 0.70 / 1.75; 1.50 / 3.42 | 910 | — | — | +0.59 [+0.32, +1.17] (1.01) | −0.01 [−0.68, +0.05] (0.33) | −0.16 [−0.39, −0.08] (0.34) |
| `ends` | 20° | 0.873 / 0.922 / 0.943 | 0.02 / 0.10; 0.01 / 0.03; 0.03 / 0.12 | 968 | 15.0 | 42.0 | +0.19 [−0.01, +0.86] (0.91) | +0.18 [+0.02, +0.33] (0.29) | +0.25 [+0.13, +0.45] (0.38) |
| `ends` | 35° | 0.875 / 0.929 / 0.938 | 0.03 / 0.14; 0.08 / 0.34; 0.06 / 0.26 | 949 | 5.2 | 23.3 | +0.30 [+0.05, +0.92] (0.95) | +0.13 [−0.00, +0.26] (0.28) | +0.22 [+0.02, +0.45] (0.36) |
| `ends` | 50° | 0.877 / 0.935 / 0.934 | 0.03 / 0.16; 0.21 / 0.46; 0.12 / 0.39 | 941 | 2.6 | 15.7 | +0.37 [+0.11, +0.97] (0.92) | +0.12 [−0.02, +0.24] (0.27) | +0.07 [−0.02, +0.43] (0.30) |
| `ends` | 70° | 0.878 / 0.940 / 0.930 | 0.04 / 0.18; 0.33 / 0.59; 0.16 / 0.48 | 936 | 1.4 | 10.8 | +0.39 [+0.15, +0.99] (0.81) | +0.12 [−0.03, +0.23] (0.26) | +0.02 [−0.02, +0.11] (0.22) |

Head and tail discs do not change with the threshold (ORIGINAL head 0.759–0.765 / 0.809–0.817 IoU, tail 0.861–0.863
for `none` / `ends`).

折 corners (`report_stroke_shapes.py glyphs` with the `LimbSegmenter` segmentation of each typed stroke, corners
in range; each ink corner joined to the corner of its own target at the same limb boundary, ink − target; median
[IQR] (mean |difference|); `scripts/shape_diff.py`, `shapes/diff_*.md` with every source):

| Box | Configuration | Technique | Corners | Shoulder before | Shoulder after | Mitre inset | 横折: n, mitre inset |
|---|---|---|---|---|---|---|---|
| 15 cm | kinematic | `none` | 249 | −0.03 [−0.41, +0.01] (0.27) | −0.13 [−0.30, −0.03] (0.25) | +0.28 [+0.13, +0.60] (0.59) | 181, +0.23 [+0.13, +0.46] |
| 15 cm | kinematic | `ends` | 249 | −0.03 [−0.40, +0.00] (0.28) | −0.15 [−0.30, −0.03] (0.25) | +0.28 [+0.11, +0.62] (0.55) | 181, +0.23 [+0.11, +0.48] |
| 15 cm | no path | `none` | 244 | −0.06 [−0.50, +0.06] (0.35) | −0.21 [−0.48, −0.06] (0.29) | +0.64 [+0.25, +1.25] (0.95) | 178, +0.60 [+0.29, +0.99] |
| 15 cm | no path | `ends` | 244 | −0.06 [−0.50, +0.04] (0.34) | −0.21 [−0.47, −0.06] (0.30) | +0.59 [+0.32, +1.17] (1.01) | 178, +0.53 [+0.34, +0.98] |
| 15 cm | path | `none` | 249 | +0.12 [−0.05, +0.26] (0.30) | −0.07 [−0.25, +0.06] (0.24) | +0.29 [−0.01, +0.86] (1.14) | 181, +0.20 [−0.04, +0.57] |
| 15 cm | path | `ends` | 249 | +0.12 [−0.09, +0.24] (0.29) | −0.05 [−0.24, +0.04] (0.23) | +0.30 [+0.05, +0.92] (0.95) | 181, +0.27 [+0.02, +0.62] |
| 15 cm, direction | path | `ends` | 249 | +0.07 [−0.17, +0.20] (0.27) | −0.02 [−0.20, +0.12] (0.26) | +0.18 [−0.08, +0.55] (1.00) | 181, +0.16 [−0.07, +0.40] |
| 7 cm | kinematic | `ends` | 249 | −0.06 [−0.43, +0.00] (0.28) | −0.15 [−0.30, −0.02] (0.26) | +0.27 [+0.11, +0.57] (0.53) | 181, +0.24 [+0.13, +0.48] |
| 7 cm | no path | `ends` | 212 | −0.06 [−0.58, +0.02] (0.35) | −0.20 [−0.49, −0.04] (0.32) | +0.43 [+0.10, +0.83] (0.68) | 173, +0.47 [+0.20, +0.85] |
| 7 cm | path | `none` | 249 | +0.16 [−0.01, +0.35] (0.32) | −0.09 [−0.28, −0.00] (0.22) | +0.25 [−0.03, +0.96] (1.02) | 181, +0.18 [−0.07, +0.65] |
| 7 cm | path | `ends` | 249 | +0.16 [−0.05, +0.30] (0.30) | −0.07 [−0.31, +0.01] (0.21) | +0.30 [+0.03, +0.82] (2.02) | 181, +0.23 [+0.02, +0.59] |

Per source at 15 cm with `ends` (mitre inset, ink − target median: kinematic / no path / path): Make Me a Hanzi
+0.29 / +0.61 / +0.72, Ma Shan Zheng +0.12 / +0.34 / −0.04, LXGW WenKai +0.21 / +0.47 / +0.21, Noto Serif SC
+0.51 / +1.14 / +0.56. The mean |difference| of the mitre inset is dominated by a few corners whose outer edge lines
are nearly parallel, which puts the mitre point far out (ISSUE-034); the medians are robust to them. Raw 横折 values
at 15 cm (median [IQR], `ends`): target shoulder before 0.08 [0.04, 0.62], mitre inset 0.34 [0.00, 0.92]; kinematic
0.08 [0.04, 0.16], 0.57 [0.38, 1.11]; no path 0.10 [0.06, 0.15], 0.95 [0.71, 1.26]; path 0.32 [0.19, 0.59], 0.60
[0.35, 1.17] (0.38 / 0.52 at 20°); BCSS 0.08 [0.03, 0.50], 0.58 [0.24, 0.82]. Hooks (bend ratio, ink − target,
`ends`, 15 cm): kinematic +0.12 [−0.02, +0.29], no path −0.16 [−0.39, −0.08], path +0.22 [+0.02, +0.45] (ink median
1.51 against the target's 1.33 and BCSS 1.13 [1.04, 1.20]).

Arm, 20 characters × 4 sources, 7 cm, naive planner (whole glyph IoU / precision / recall; end discs at the ORIGINAL
end points, four sources pooled; `tables_arm.md` per source and the EXTENDED points):

| Configuration | Technique | Whole glyph (arm) | Ideal tracking IoU, same plans | Head disc | Tail disc | Width error mean / mean abs / p95 abs (mm) | Lateral offset (mm) | Depth error mean / p95 (mm) | Tip error mean / p95 (mm) | IK, limits | Steps / char |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kinematic | `none` | 0.735 / 0.902 / 0.799 | 0.841 | 0.707 / 0.891 / 0.779 | 0.544 / 0.962 / 0.560 | +0.39 / 1.08 / 4.00 | 1.07 | 0.56 / 1.45 | 2.91 / 5.55 | 0, 0 | 739 |
| kinematic | `ends` | 0.758 / 0.900 / 0.827 | 0.846 | 0.689 / 0.896 / 0.760 | 0.780 / 0.920 / 0.841 | +0.40 / 0.99 / 3.40 | 0.88 | 0.56 / 1.73 | 2.95 / 5.55 | 0, 0 | 742 |
| no path | `none` | 0.577 / 0.814 / 0.662 | 0.609 | 0.554 / 0.633 / 0.801 | 0.177 / 0.933 / 0.187 | +0.31 / 1.66 / 6.55 | 1.94 | 0.56 / 1.45 | 2.91 / 5.55 | 0, 0 | 739 |
| no path | `ends` | 0.608 / 0.837 / 0.688 | 0.644 | 0.550 / 0.661 / 0.767 | 0.352 / 0.948 / 0.363 | +0.14 / 1.51 / 5.80 | 1.52 | 0.56 / 1.73 | 2.95 / 5.55 | 0, 0 | 742 |
| path | `none` | 0.758 / 0.922 / 0.810 | 0.857 | 0.633 / 0.807 / 0.734 | 0.567 / 0.980 / 0.577 | +0.18 / 1.00 / 3.70 | 0.87 | 0.50 / 1.33 | 2.85 / 5.55 | 0, 0 | 773 |
| path | `ends` | 0.790 / 0.937 / 0.834 | 0.870 | 0.635 / 0.836 / 0.724 | 0.792 / 0.949 / 0.828 | +0.02 / 0.77 / 2.75 | 0.61 | 0.50 / 1.50 | 2.89 / 5.55 | 0, 0 | 777 |

- Whole glyph: the contact path raises the dragged IoU under ideal tracking from 0.664 to 0.856 (`none`) and from
  0.709 to 0.875 (`ends`) at 15 cm, and from 0.612 / 0.647 to 0.858 / 0.871 at 7 cm, against 0.863 / 0.870 and
  0.847 / 0.851 for the kinematic model; on the arm from 0.577 / 0.608 to 0.758 / 0.790, against 0.735 / 0.758
  kinematic. It costs 31–39 rows per character (4–5 %): the touch-down swings, the arcs and the retreating rises.
- Contact: on the body rows the contact lies 0.03–0.04 mm from the median on average (p95 0.14–0.17 mm, at most
  0.55 mm) at both boxes, 0.08 mm at corner vertices at 15 cm, 0.00–0.01 mm over the first and last 1 mm of each
  stroke and 0.03–0.04 mm from its own sample, against 0.53–0.63 mm (1.6 mm over the first 1 mm, 3.4–5.8 mm from its
  own sample) without the path. On the arm the contact stays 0.29–0.31 mm from the median and 2.5 mm from its own
  sample, as far as the kinematic handle axis is from its own (2.5 mm; tip error 2.9 mm mean).
- Ends: the tails reach the end (ORIGINAL tail disc 0.861–0.863 against 0.417–0.550 without the path and 0.851–0.872
  kinematic). Heads gain (head disc 0.763 / 0.814 against 0.582 / 0.622) but keep a lower precision than the
  kinematic heads (0.791 / 0.867 against 0.891 / 0.887): the touch-down, plunge and dwell hold the contact on the head
  end while the press level grows (`none`: a plunge to the original median end's depth and 2 dwell rows), a blob
  centred on the head end. The `ends` hold rows at RETURNING tails grow the belly (RETURNING tail precision 0.901
  against 0.979 kinematic). On the arm the path heads have precision 0.807–0.836 and recall 0.724–0.734 against
  0.891–0.896 and 0.760–0.779 kinematic.
- 折 corners: per stroke the path ink's mitre inset is within +0.29 / +0.30 W (median) of its target, as the
  kinematic ink (+0.28), against +0.59 / +0.64 without the path; at 7 cm +0.25 / +0.30 against +0.43 / +0.48. The
  path adds a shoulder before the corner (+0.12 W at 15 cm, +0.16 W at 7 cm; raw 0.32 W against 0.08 for the target
  and BCSS): while the handle swings, the bristle tip sweeps round the planted contact on the outer side behind the
  corner. The Noto Serif SC corners keep the largest differences in every configuration (their target's Song
  triangle).
- Hooks: the arc at a hook's bend holds the contact loose for ⌈r θ / spacing⌉ rows at the depth of the bend (7 rows
  for 150° at d = 7 mm); the bend swells (bend ratio +0.22 W against the target, 1.51 against 1.33). At 50–70°
  fewer turns exceed the threshold at one sample (1.4–2.6 arc samples per character against 5.3) and the swelling
  drops to +0.02–0.07.
- Depth inversion: with the path the naive and direction planners give the same IoU at 15 cm (0.856 `none`, 0.875 /
  0.870 `ends`); at 7 cm naive is higher (0.858 / 0.871 against 0.833 / 0.842). The direction planner's narrower ink
  (per-sample width error +0.03 / +0.01 mm mean against +0.53 / +0.36 mm naive at 15 cm, `table/ideal_*.json`) trades
  recall for precision; its simulated deflection is not the one on the path (section Contact path).
- Arm tracking does not degrade: tip error 2.85–2.89 mm mean (2.91–2.95 without the path), depth error 0.50 mm mean,
  IK, contacts and limits 0 in every cell.

Images (glyph-overlap colours as above; handle path green, contact path red):
- `images/ideal_15cm_arc{20,35,70}/<source>.png`, ideal tracking at 15 cm, 口永我司九: kinematic, no path, path,
  for `none` and `ends`. With the path the red contact runs on the median through the corners, the tails are inked to
  the end and the 横折 outer corners of 口, 司 and 九 are filled; the remaining blue spills are the head blobs of
  `none` (smaller with `ends`), round blobs at the hooks of 永 (竖钩) and 我 (斜钩, and the 提 in Make Me a Hanzi), and
  small bumps above the 横 before 折 corners.
- `overlays/ends_15/<source>_15cm_{corners,hooks,ends}.png` (`report_stroke_shapes.py overlays`, `ends`, target,
  kinematic, no path, path at 20, 35 and 70°): LXGW WenKai 横折 insets 0.47–0.60 with the path at 35° (target 0.27–0.36,
  kinematic 0.42–0.55, no path 0.60–0.80), a pointed bump of 0.21–0.33 W above the 横 just before the corner (0.30–0.42
  at 20°); in Noto Serif SC the bump coincides with the Song corner triangle (shoulder 1.25–1.50 against the target's
  1.14–1.47). Make Me a Hanzi hooks: the inscribed bend discs of the 竖钩 and 横折钩 of 永, 我 and 司 read 2.0–2.5 W
  with the path at 20–35° (target 1.42–1.69), 1.53–1.69 at 70° except 我 竖钩 (2.49, a turn above 70° at one
  sample); the shallower 斜钩 and 横斜钩 bends of 我 and 九 read 1.2–1.5 at every threshold.
- `images/zoom/noto_kou_br.png` (Noto Serif SC 口 at 15 cm, `none`): where the median's direction wiggles, the handle
  zigzags by about the lag times the turn while the contact stays smooth.
- `images/arm_7cm/<source>.png`, the arm at 7 cm, 九喘咳降窖: the path ink follows the glyph like the kinematic ink;
  the green handle traces show the touch-down swings and the retreating rises as short whiskers at stroke ends; small
  blobs remain at heads and at some 折 corners (Make Me a Hanzi 咳 口, 降 阝).

Runtime and storage: a replay process of 50 characters at 15 cm took 15–31 s with 30 processes at once (plan 10.6 ms
per character with the path against 5.7 ms without, `none`; 23.8 against 18.7 ms, `ends`); an arm process of 20
characters at 7 cm 145–159 s with 24 at once, 432 MiB of GPU memory each. `report_planning.py ends` 0.57–0.68 s per arm
episode (8–12 workers), 0.7–1.1 s per ideal episode with 5 workers per invocation and 8 invocations at once; `contact`
261 s for 2,376 ideal episodes (5 workers). `report_stroke_shapes.py glyphs` 266–384 s per planner with 5 workers.
The 24 arm files took 14.83 GB (41.6 KB per row) and were removed after measuring; their measures are in `ends/arm_*`,
`contact/arm.json`, `table/arm_*` and `arm/`.

#### Revised and calibrated dragged model

Measured on 2026-11-20, MuJoCo 3.17.0; ideal tracking on the CPU (30 replay processes at once, then 14–16 measure
processes), the arm with EGL on the RTX 5090 (8 processes; no other GPU job ran). Every dragged configuration runs with
the contact path (`ContactPathSettings.default()`), the naive planner and `--technique none` and `ends`
(`TechniqueSettings.default()`); the kinematic reference runs without the contact path. Characters: the 50 of
`runs/brush/technique_eval/phase2/chars50_seed0.txt` × the four main sources (198 episodes per cell) at 15 and 7 cm under
ideal tracking; its first 20 (`chars20_arm.txt`, 79 episodes per cell) on the arm at 7 cm. Shapes are per stroke, the
ink minus the stroke's own target (`report_stroke_shapes.py glyphs`, the segmentation of each typed stroke); the shape
score is the mean over ten items (widest near the end for 横 / 竖 heads and tails, 撇 tails and 点 tails; the 撇 tail
taper; the 横折 shoulder before the corner and mitre inset; the hook bend ratio) of |median(ink − target)| in W. Raw
output: `runs/brush/model_eval/phase5/` (`configs/` with `grid/<name>.json`, `bitwise/`, `probe/`, `ideal/`,
`grid/{ends,contact,shapes}/`, `grid/tables_all.md` with every configuration, box and technique, each shape item and
the raw medians against BCSS, `grid/summary.md`, `tables_compare_{15,7}.md` per source, `arm/`, `arm_measures/`,
`tables_arm.md`, `images/`, `scripts/`).

Unchanged by the revision:
- `configs/brush.json`: all 10,728 arrays of the 160 plans of 永你好世界 × the four sources × 6 and 15 cm × naive and
  direction × `none` and `ends` are bitwise equal to commit `cbde9db` (`bitwise/compare_kinematic.txt`).
- The Phase 4 parameters (`runs/brush/model_eval/phase5/configs/dragged_phase4.json`, the optional parameters
  absent): all 21,456 arrays of the 320 dragged plans with and without the contact path are bitwise equal to
  `cbde9db`; their replays of the 50 characters × 4 sources × 2 boxes × 2 techniques with the contact path equal the
  Phase 4 episodes in every record field (792 episodes, `bitwise/p4_vs_phase4_episodes.txt`).
- `configs/brush_dragged.json`: the naive plans with and without the contact path are bitwise equal to those of the
  Phase 4 parameters (the naive inversion uses k_width, the contact path the lag, neither changed); the 2,382 arrays
  that differ all belong to direction-planner plans, whose simulated swept width uses k_tip.
- The arm ink rebuilt from the stored tips with the recorded brush (all thirteen `dragged` keys) equals
  `arrays/paper_mask` in every arm episode.

Grid (`runs/brush/model_eval/phase5/scripts/grid.py`): `p4` (the Phase 4 parameters); each new mechanism alone on
`p4` (`tg` tip_growth 1, `tc` tip_compression 1, `rl` release 1.75 mm + 1.58 d, `sg` swing_growth 0); `rev`, all four;
one parameter at a time around `rev` (`pr` press_ratio 1.5 / 2.5, `pt` press_time 0.3 / 0.9 / 1.2 s, `lt` lag_touch
1.0 / 2.0 mm, `kl` k_lag 0.3 / 0.9, `kt` k_tip 0.7 / 0.8 / 0.9 / 1.3, `tg05` tip_growth 0.5, `tc05` tip_compression 0.5,
`kr0` a fixed 5 mm release, `sg05` swing_growth 0.5); combinations of k_tip 0.8 / 0.9 with press_time 0.9 / 1.2 s or
press_ratio 1.5; `cal`, the chosen values (`configs/brush_dragged.json`). Four sources pooled, ideal tracking; head
and tail discs at the ORIGINAL end points:

| Config | 15 cm IoU `none` / `ends` | head / tail disc IoU (`ends`) | shape score `none` / `ends` | 7 cm IoU `none` / `ends` | head / tail disc IoU (`ends`) | shape score `none` / `ends` |
|---|---|---|---|---|---|---|
| `kin` | 0.863 / 0.870 | 0.830 / 0.872 | 0.092 / 0.079 | 0.847 / 0.851 | 0.790 / 0.832 | 0.091 / 0.074 |
| `p4` | 0.856 / 0.875 | 0.814 / 0.863 | 0.091 / 0.094 | 0.858 / 0.871 | 0.798 / 0.830 | 0.085 / 0.110 |
| `tg` | 0.814 / 0.842 | 0.805 / 0.858 | 0.104 / 0.104 | 0.830 / 0.851 | 0.786 / 0.828 | 0.108 / 0.130 |
| `tc` | 0.856 / 0.875 | 0.814 / 0.863 | 0.092 / 0.094 | 0.859 / 0.872 | 0.799 / 0.831 | 0.084 / 0.110 |
| `rl` | 0.841 / 0.872 | 0.813 / 0.862 | 0.130 / 0.095 | 0.853 / 0.871 | 0.798 / 0.831 | 0.088 / 0.110 |
| `sg` | 0.861 / 0.879 | 0.817 / 0.864 | 0.069 / 0.082 | 0.862 / 0.872 | 0.802 / 0.831 | 0.074 / 0.107 |
| `rev` | 0.832 / 0.877 | 0.810 / 0.863 | 0.096 / 0.082 | 0.849 / 0.870 | 0.795 / 0.831 | 0.074 / 0.108 |
| `rev_pr15` | 0.861 / 0.883 | 0.817 / 0.891 | 0.069 / 0.076 | 0.865 / 0.875 | 0.802 / 0.856 | 0.070 / 0.101 |
| `rev_pr25` | 0.798 / 0.867 | 0.802 / 0.826 | 0.119 / 0.096 | 0.829 / 0.860 | 0.786 / 0.790 | 0.080 / 0.130 |
| `rev_pt03` | 0.811 / 0.851 | 0.789 / 0.790 | 0.154 / 0.127 | 0.820 / 0.845 | 0.772 / 0.747 | 0.127 / 0.168 |
| `rev_pt09` | 0.846 / 0.881 | 0.816 / 0.884 | 0.069 / 0.075 | 0.862 / 0.874 | 0.800 / 0.851 | 0.069 / 0.103 |
| `rev_pt12` | 0.857 / 0.883 | 0.818 / 0.891 | 0.062 / 0.076 | 0.866 / 0.876 | 0.802 / 0.856 | 0.071 / 0.101 |
| `rev_lt10` | 0.832 / 0.877 | 0.811 / 0.863 | 0.094 / 0.081 | 0.849 / 0.871 | 0.796 / 0.832 | 0.074 / 0.109 |
| `rev_lt20` | 0.832 / 0.877 | 0.810 / 0.863 | 0.096 / 0.081 | 0.848 / 0.869 | 0.794 / 0.831 | 0.074 / 0.107 |
| `rev_kl03` | 0.834 / 0.878 | 0.811 / 0.864 | 0.093 / 0.081 | 0.851 / 0.872 | 0.798 / 0.832 | 0.075 / 0.104 |
| `rev_kl09` | 0.831 / 0.876 | 0.810 / 0.863 | 0.097 / 0.081 | 0.848 / 0.869 | 0.793 / 0.831 | 0.072 / 0.108 |
| `rev_kt07` | 0.870 / 0.906 | 0.883 / 0.868 | 0.070 / 0.058 | 0.877 / 0.894 | 0.846 / 0.834 | 0.046 / 0.074 |
| `rev_kt08` | 0.863 / 0.902 | 0.870 / 0.867 | 0.067 / 0.058 | 0.873 / 0.891 | 0.837 / 0.833 | 0.045 / 0.074 |
| `rev_kt09` | 0.853 / 0.894 | 0.851 / 0.865 | 0.073 / 0.061 | 0.865 / 0.885 | 0.823 / 0.833 | 0.056 / 0.087 |
| `rev_kt13` | 0.793 / 0.841 | 0.758 / 0.859 | 0.126 / 0.110 | 0.817 / 0.840 | 0.751 / 0.828 | 0.104 / 0.139 |
| `rev_tg05` | 0.844 / 0.878 | 0.814 / 0.864 | 0.096 / 0.081 | 0.855 / 0.872 | 0.799 / 0.831 | 0.072 / 0.105 |
| `rev_tc05` | 0.832 / 0.876 | 0.810 / 0.863 | 0.096 / 0.082 | 0.848 / 0.870 | 0.795 / 0.831 | 0.075 / 0.108 |
| `rev_kr0` | 0.848 / 0.877 | 0.812 / 0.863 | 0.071 / 0.083 | 0.852 / 0.870 | 0.795 / 0.831 | 0.075 / 0.108 |
| `rev_sg05` | 0.813 / 0.859 | 0.807 / 0.861 | 0.113 / 0.090 | 0.839 / 0.863 | 0.791 / 0.830 | 0.088 / 0.115 |
| `rev_kt08_pt09` | 0.874 / 0.906 | 0.876 / 0.888 | 0.041 / 0.051 | 0.883 / 0.894 | 0.841 / 0.853 | 0.039 / 0.069 |
| `rev_kt08_pt12` | 0.883 / 0.907 | 0.878 / 0.895 | 0.038 / 0.050 | 0.887 / 0.895 | 0.842 / 0.858 | 0.039 / 0.070 |
| `rev_kt09_pt12` | 0.875 / 0.900 | 0.859 / 0.893 | 0.039 / 0.053 | 0.881 / 0.890 | 0.830 / 0.858 | 0.050 / 0.080 |
| `rev_kt08_pr15` | 0.889 / 0.907 | 0.877 / 0.895 | 0.043 / 0.050 | 0.886 / 0.895 | 0.842 / 0.858 | 0.040 / 0.070 |
| `rev_kt09_pr15` | 0.880 / 0.900 | 0.858 / 0.893 | 0.046 / 0.053 | 0.880 / 0.889 | 0.830 / 0.857 | 0.050 / 0.080 |
| `cal` | 0.865 / 0.899 | 0.857 / 0.886 | 0.046 / 0.055 | 0.877 / 0.889 | 0.828 / 0.852 | 0.050 / 0.079 |

Chosen (`configs/brush_dragged.json`; parameters with their evidence in Footprint model → Parameters): tip_growth 1,
tip_compression 1, release 1.75 mm + 1.58 d and swing_growth 0 at their evidence values; k_tip 0.9, the lower end
of the CCD-BSM length / width range (the grid prefers 0.7–0.8, outside it); press_time 0.9 s, which reproduces the
short-hold video blobs (0.9 and 1.2 s differ by at most 0.011 IoU and 0.007 in shape score); lag_touch, k_lag,
press_ratio, k_width, init_angle_deg and twist_gain unchanged (the lag does not separate configurations under ideal
tracking; press_ratio 1.5 would cap blobs below the long-stop video blobs).

Comparison with the Phase 4 rows, ideal tracking (whole glyph IoU / precision / recall; `tables_compare_{15,7}.md`
per source):

| Box | Technique | Kinematic | Dragged + path, Phase 4 parameters | Dragged + path, calibrated | Steps / char |
|---|---|---|---|---|---|
| 15 cm | `none` | 0.863 / 0.934 / 0.919 | 0.856 / 0.915 / 0.930 | 0.865 / 0.935 / 0.921 | 969 / 1008 / 1008 |
| 15 cm | `ends` | 0.870 / 0.933 / 0.928 | 0.875 / 0.929 / 0.938 | 0.899 / 0.968 / 0.926 | 910 / 949 / 949 |
| 7 cm | `none` | 0.847 / 0.920 / 0.914 | 0.858 / 0.925 / 0.923 | 0.877 / 0.960 / 0.911 | 678 / 709 / 709 |
| 7 cm | `ends` | 0.851 / 0.913 / 0.926 | 0.871 / 0.930 / 0.933 | 0.889 / 0.961 / 0.922 | 679 / 711 / 711 |

Per source at 15 cm (IoU, kinematic / Phase 4 / calibrated): `none` Make Me a Hanzi 0.887 / 0.874 / 0.905, Ma Shan
Zheng 0.858 / 0.837 / 0.844, LXGW WenKai 0.878 / 0.870 / 0.863, Noto Serif SC 0.828 / 0.841 / 0.849; `ends` 0.886 /
0.875 / 0.910, 0.860 / 0.855 / 0.888, 0.888 / 0.906 / 0.920, 0.845 / 0.863 / 0.877.

End discs, ideal tracking, ORIGINAL end points, four sources pooled (IoU / precision / recall):

| Box | Configuration | Technique | Head disc | Tail disc | EXPOSED heads | HIDDEN heads | TAPERED tails | RETURNING tails |
|---|---|---|---|---|---|---|---|---|
| 15 cm | kinematic | `none` | 0.821 / 0.891 / 0.916 | 0.851 / 0.959 / 0.882 | 0.827 / 0.910 / 0.903 | 0.807 / 0.845 / 0.947 | 0.757 / 0.888 / 0.838 | 0.889 / 0.988 / 0.899 |
| 15 cm | kinematic | `ends` | 0.830 / 0.887 / 0.928 | 0.872 / 0.947 / 0.917 | 0.838 / 0.906 / 0.919 | 0.808 / 0.842 / 0.952 | 0.797 / 0.866 / 0.909 | 0.901 / 0.979 / 0.920 |
| 15 cm | Phase 4 | `none` | 0.763 / 0.791 / 0.963 | 0.861 / 0.978 / 0.880 | 0.778 / 0.813 / 0.953 | 0.727 / 0.735 / 0.987 | 0.806 / 0.980 / 0.821 | 0.883 / 0.977 / 0.904 |
| 15 cm | Phase 4 | `ends` | 0.814 / 0.867 / 0.939 | 0.863 / 0.915 / 0.941 | 0.834 / 0.903 / 0.922 | 0.766 / 0.781 / 0.981 | 0.851 / 0.951 / 0.890 | 0.867 / 0.901 / 0.962 |
| 15 cm | calibrated | `none` | 0.809 / 0.849 / 0.952 | 0.861 / 0.982 / 0.876 | 0.817 / 0.867 / 0.941 | 0.791 / 0.806 / 0.980 | 0.809 / 0.987 / 0.819 | 0.881 / 0.980 / 0.899 |
| 15 cm | calibrated | `ends` | 0.857 / 0.921 / 0.929 | 0.886 / 0.949 / 0.932 | 0.864 / 0.946 / 0.912 | 0.837 / 0.861 / 0.972 | 0.858 / 0.962 / 0.887 | 0.898 / 0.943 / 0.950 |
| 7 cm | kinematic | `ends` | 0.790 / 0.844 / 0.926 | 0.832 / 0.901 / 0.918 | 0.802 / 0.863 / 0.919 | 0.761 / 0.797 / 0.944 | 0.746 / 0.792 / 0.929 | 0.866 / 0.944 / 0.913 |
| 7 cm | Phase 4 | `none` | 0.785 / 0.827 / 0.947 | 0.838 / 0.979 / 0.856 | 0.794 / 0.847 / 0.934 | 0.761 / 0.776 / 0.978 | 0.782 / 0.982 / 0.795 | 0.861 / 0.978 / 0.880 |
| 7 cm | Phase 4 | `ends` | 0.798 / 0.854 / 0.930 | 0.830 / 0.871 / 0.949 | 0.810 / 0.881 / 0.913 | 0.768 / 0.789 / 0.972 | 0.788 / 0.855 / 0.910 | 0.848 / 0.877 / 0.964 |
| 7 cm | calibrated | `none` | 0.825 / 0.896 / 0.920 | 0.841 / 0.986 / 0.853 | 0.825 / 0.911 / 0.905 | 0.825 / 0.860 / 0.957 | 0.785 / 0.988 / 0.793 | 0.864 / 0.986 / 0.876 |
| 7 cm | calibrated | `ends` | 0.828 / 0.896 / 0.919 | 0.852 / 0.905 / 0.936 | 0.832 / 0.914 / 0.902 | 0.819 / 0.851 / 0.960 | 0.801 / 0.873 / 0.907 | 0.873 / 0.918 / 0.948 |

The contact's distance to the median is the same for both dragged parameter sets (0.03 / 0.14–0.15 mm mean / p95 at
15 cm, 0.03–0.04 / 0.16–0.17 mm at 7 cm): the contact path depends on the lag only.

折 corners and hooks per stroke, ink − own target, median [IQR] (mean |difference|); raw medians target / ink:

| Box | Configuration | Technique | Shoulder before | Mitre inset | 横折 mitre inset (181) | Hook bend ratio (137) | Raw 横折 shoulder, hook bend |
|---|---|---|---|---|---|---|---|
| 15 cm | kinematic | `ends` | −0.03 [−0.40, +0.00] (0.28) | +0.28 [+0.11, +0.62] (0.55) | +0.23 [+0.11, +0.48] (0.32) | +0.12 [−0.02, +0.29] (0.22) | 0.08 / 0.08, 1.33 / 1.46 |
| 15 cm | Phase 4 | `ends` | +0.12 [−0.09, +0.24] (0.29) | +0.30 [+0.05, +0.92] (0.95) | +0.27 [+0.02, +0.62] (0.70) | +0.22 [+0.02, +0.45] (0.36) | 0.08 / 0.32, 1.33 / 1.51 |
| 15 cm | calibrated | `none` | +0.05 [−0.12, +0.20] (0.26) | +0.20 [−0.03, +0.48] (0.55) | +0.17 [−0.04, +0.39] (0.37) | −0.01 [−0.08, +0.08] (0.13) | 0.08 / 0.25, 1.33 / 1.32 |
| 15 cm | calibrated | `ends` | +0.04 [−0.14, +0.17] (0.24) | +0.26 [+0.06, +0.50] (0.44) | +0.24 [+0.06, +0.38] (0.37) | −0.00 [−0.08, +0.10] (0.13) | 0.08 / 0.23, 1.33 / 1.32 |
| 7 cm | Phase 4 | `ends` | +0.16 [−0.05, +0.30] (0.30) | +0.30 [+0.03, +0.82] (2.02) | +0.23 [+0.02, +0.59] (0.55) | +0.21 [+0.07, +0.33] (0.27) | 0.09 / 0.38, 1.33 / 1.52 |
| 7 cm | calibrated | `ends` | +0.10 [−0.06, +0.22] (0.25) | +0.27 [+0.06, +0.54] (0.61) | +0.24 [+0.05, +0.49] (0.38) | +0.03 [−0.04, +0.11] (0.12) | 0.09 / 0.29, 1.33 / 1.37 |

BCSS: 横折 shoulder 0.08, mitre inset 0.58, hook bend 1.13 (`report_stroke_shapes.py` on the BCSS images). The
calibrated `none` mitre inset at 7 cm has a mean |difference| of 5.89 W from corners whose outer edges are nearly
parallel (ISSUE-034); its median is +0.24.

Arm, 20 characters × 4 sources, 7 cm, naive planner (`tables_arm.md`; the kinematic and Phase 4 rows are the
Phase 4 measurements of the same plans: the calibrated model plans the same rows, so the arm ran the same
trajectories, with the same steps, tip errors and contact positions):

| Configuration | Technique | Whole glyph (arm) | Ideal tracking IoU | Head disc | Tail disc | Width error mean / mean abs / p95 abs (mm) | Lateral offset (mm) | Depth error mean / p95 (mm) | Tip error mean / p95 (mm) | IK, limits | Steps / char |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kinematic | `none` | 0.735 / 0.902 / 0.799 | 0.841 | 0.707 / 0.891 / 0.779 | 0.544 / 0.962 / 0.560 | +0.39 / 1.08 / 4.00 | 1.07 | 0.56 / 1.45 | 2.91 / 5.55 | 0, 0 | 739 |
| kinematic | `ends` | 0.758 / 0.900 / 0.827 | 0.846 | 0.689 / 0.896 / 0.760 | 0.780 / 0.920 / 0.841 | +0.40 / 0.99 / 3.40 | 0.88 | 0.56 / 1.73 | 2.95 / 5.55 | 0, 0 | 742 |
| Phase 4 + path | `none` | 0.758 / 0.922 / 0.810 | 0.857 | 0.633 / 0.807 / 0.734 | 0.567 / 0.980 / 0.577 | +0.18 / 1.00 / 3.70 | 0.87 | 0.50 / 1.33 | 2.85 / 5.55 | 0, 0 | 773 |
| Phase 4 + path | `ends` | 0.790 / 0.937 / 0.834 | 0.870 | 0.635 / 0.836 / 0.724 | 0.792 / 0.949 / 0.828 | +0.02 / 0.77 / 2.75 | 0.61 | 0.50 / 1.50 | 2.89 / 5.55 | 0, 0 | 777 |
| calibrated + path | `none` | 0.762 / 0.945 / 0.796 | 0.875 | 0.618 / 0.841 / 0.686 | 0.565 / 0.984 / 0.573 | −0.04 / 0.86 / 2.91 | 0.87 | 0.50 / 1.33 | 2.85 / 5.55 | 0, 0 | 773 |
| calibrated + path | `ends` | 0.794 / 0.954 / 0.826 | 0.886 | 0.640 / 0.868 / 0.703 | 0.792 / 0.951 / 0.826 | −0.07 / 0.71 / 2.30 | 0.67 | 0.50 / 1.50 | 2.89 / 5.55 | 0, 0 | 777 |

- Whole glyph: the calibrated model raises the dragged IoU under ideal tracking by 0.009 / 0.024 (`none` / `ends`) at
  15 cm and 0.019 / 0.018 at 7 cm, mostly through precision (0.915 → 0.935 and 0.929 → 0.968 at 15 cm), and by
  0.004 on the arm. It is above the kinematic model in every pooled cell, by 0.002 (`none`, 15 cm) to 0.038
  (`ends`, 7 cm).
- Heads: the head-disc IoU rises from 0.763 / 0.814 to 0.809 / 0.857 at 15 cm (HIDDEN heads 0.727 / 0.766 → 0.791 /
  0.837), still below the kinematic 0.821 / 0.830 with `none`. The plain entry plunges and dwells at the head end; the
  pressed teardrop's tip grows back past the head (pointed spurs behind 口's heads in LXGW WenKai, `none`). On the arm
  the calibrated `none` heads lose recall (0.734 → 0.686) for precision (0.807 → 0.841).
- Tails: RETURNING tails rise from 0.867 to 0.898 IoU with `ends` at 15 cm (the 4 tail-hold rows, 0.2 s, grow the
  end blob to 1.23 W instead of 1.34 W in the probe); TAPERED tails are unchanged.
- Corners and hooks: the hook bend matches its target (−0.00 against +0.22 W; raw 1.32 against 1.33, BCSS 1.13); the
  横折 shoulder falls from 0.32 to 0.23 W raw (target and BCSS 0.08), and the mitre inset's mean |difference| from
  0.95 to 0.44 W at 15 cm.

Images (glyph-overlap colours: ink on the glyph black, glyph not inked pink, ink outside the glyph blue; handle path
green, contact path red):
- `images/ideal_15cm/<source>.png`, 口永我司九, kinematic | Phase 4 | calibrated for `none` and `ends`: the round
  blobs of the Phase 4 model at hook bends (永, 我 竖钩 and 斜钩, 司 横折钩) and at the 司 corner are gone or reduced to
  small bumps; a smaller pointed bump remains above the 横 before 横折 corners; with `none` the heads of the first
  strokes carry pointed teardrops pointing back along the stroke (口 in LXGW WenKai: 0.897 against 0.923).
- `images/arm_7cm/<source>.png`, the arm at 7 cm, 九喘咳降窖, calibrated `none` and `ends`: the ink follows the glyph;
  blue spills remain on the outer side of 横折 corners (the 口 of 喘 and 咳) and at the 九 hook bend, pink edges along
  strokes the arm narrows.

Runtime and storage: replay processes of 50 characters took 10–36 s (30 or 12 at once); the 336 replays of round 1 took
238 s wall and the 128 of round 2 259 s. The measures of round 1 (21 configurations × 2 boxes: `ends` with 2 workers,
`contact` with 1, `report_stroke_shapes.py glyphs` with 2) took 1,289 s wall with 16 processes at once, those of round 2
(8 configurations) 530 s with 14; per configuration and box `glyphs` took 85–308 s, `ends` 59–253 s and `contact`
60–301 s. The replay outputs take 307 MB. An arm process of 20 characters at 7 cm took 66 s with 8 at once (432 MiB of GPU
memory each). The 8 arm files took 5.09 GB (122,452 rows, 41.6 KB per row) and were removed after measuring; their
measures are in `arm_measures/` and `arm/`.

#### Handle twist from the plan to the ink

Measured on 2026-11-20 (`runs/brush/model_eval/phase6/`, scripts in its `scripts/`) with the twist wiring:
`BrushPlan.yaw`, the per-row IK orientation `PenIK.pen_down_quat(pen_yaw + yaw)`, the tool's simulated yaw passed to
`BrushInk` and `FootprintModel.set_yaw`, and the arrays `yaw_planned` and `yaw`. The baselines are the code of commit
`081d39e`.

Plans without twist (`bitwise/`): `plan_arrays.py compare` on 永你好世界 × 4 sources × 6 / 15 cm × naive / direction ×
`none` / `ends` gives 10,728 of 10,728 arrays of 160 kinematic plans and 21,456 of 21,456 arrays of 320 dragged plans
(with and without `--contact-path`) bitwise equal; every `BrushPlan.yaw` (480) is 0. Episodes (`small/`, 永你 ×
`makemeahanzi`, LXGW WenKai × 7 cm, 081d39e against the wiring):

| Configuration | Datasets equal | Datasets that differ |
|---|---|---|
| kinematic, naive, `ends` | all 18 of every episode and every attribute | none (new `arrays/yaw`, `arrays/yaw_planned`) |
| dragged, naive, `none` + path / `ends` + path; direction, `ends` | joints, actions, tips, targets, `press_depth` | the ink: `paper_mask` 0–3 px per episode, `bristle_dir`, `footprint_radius`, camera images; `glyph_overlap` in 7 of 12 episodes |

The ink rebuilt from the new episodes' stored tips with the yaw held at `pen_yaw` equals the 081d39e `paper_mask` in
all 16 episodes (0 px). `scripts/generate_ur3.py svg --limit 3`: the pen episodes are equal in every dataset (the
`source` attribute holds the checkout's SVG path), the kinematic brush episodes in every dataset plus `arrays/yaw`.
`scripts/check_brush.py all`: footprint CSVs, `texture.json` and every frame equal; `episodes.json` differs in its 124
timing fields only. Files written before the yaw was stored load and rebuild with the yaw at `pen_yaw`:
`report_planning.py contact` on `brush_phase3/yw_dragged_ends_15` (dragged, Phase 3 parameters), the two
`technique_phase5` video files (kinematic) and the 081d39e episodes rebuilds every arm mask with 0 differing px, and
`brush_episode_video.py` on a 081d39e dragged episode reports 0 px.

Zero twist on the arm (`zero/`): `chars20_arm.txt` × 4 sources (79 episodes per configuration, one registration
failure per configuration), naive planner. Executed tool yaw minus `pen_yaw` per row (pressed rows: press depth > 0):

| Configuration | Rows (pressed) | All rows: mean / mean \|·\| / p95 \|·\| / max \|·\| (°) | Pressed: mean \|·\| / p95 / max (°) |
|---|---|---|---|
| dragged `none` + path, 7 cm | 61,101 (21,154) | 0.0003 / 0.0026 / 0.0102 / 0.0225 | 0.0040 / 0.0103 / 0.0169 |
| dragged `ends` + path, 7 cm | 61,351 (21,339) | 0.0003 / 0.0027 / 0.0105 / 0.0225 | 0.0044 / 0.0105 / 0.0165 |
| dragged `ends` + path, 15 cm | 81,304 (36,415) | 0.0005 / 0.0042 / 0.0146 / 0.0251 | 0.0055 / 0.0117 / 0.0238 |
| kinematic `ends`, 7 cm | 58,583 (19,385) | 0.0003 / 0.0027 / 0.0104 / 0.0226 | 0.0044 / 0.0103 / 0.0140 |

The episode's ink (actual yaw) against the ink rebuilt from the same stored tips with the yaw held at `pen_yaw` (the
ink before the wiring):

| Configuration | Differing px per episode, mean / max | Share of the inked px | Mask IoU, min | Whole-glyph IoU, actual / constant yaw (max \|difference\|) | Rebuilt with the stored yaw: differing px |
|---|---|---|---|---|---|
| dragged `none` + path, 7 cm | 1.00 / 4 | 0.0068 % | 0.99971 | 0.76159 / 0.76158 (0.00018) | 0 |
| dragged `ends` + path, 7 cm | 1.11 / 4 | 0.0074 % | 0.99969 | 0.79424 / 0.79424 (0.00015) | 0 |
| dragged `ends` + path, 15 cm | 5.16 / 14 | 0.0071 % | 0.99983 | 0.86263 / 0.86262 (0.00009) | 0 |
| kinematic `ends`, 7 cm | 0 / 0 | 0 | 1 | 0.75787 / 0.75787 (0) | 0 |

The executed yaw stays within the IK's rotation tolerance (1e−3 rad = 0.057°); the dragged contact turns with it about
the handle (twist_gain 1), which moves single boundary pixels. Tip error, IK and limits are those of the plans (tip
error 2.85–3.20 / 5.55–5.76 / 6.09–7.25 mm mean / p95 / max, no IK failure, no limit count).

Reachability of yaw offsets (`reach/`, `reach_yaw.py`): brush scene, grid every 5 mm over the 15 cm em box centred on
the canvas centre (961 points; the 7 cm box: 225), IK from the seeds at the deepest press (paper top − 14 mm), then
warm-started at the paper top and the lift height (45 mm), all on the elbow-up branch:

| Box | Yaw offset from `pen_yaw` | IK on the branch at all three heights | Elbow margin, min / mean (°) | Wrist-axis margin, min / mean (mm) | Elbow or wrist-axis limit counts, contacts | wrist_3 range (°) |
|---|---|---|---|---|---|---|
| 7 cm | 0 | 225 / 225 | 66.9 / 75.5 | 116.7 / 149.4 | 0, 0 | −33.0 … −13.7 |
| 7 cm | −90 / −60 / −30 / +30 / +60 / +90 | 225 / 225 each | 66.9 / 75.5 each | 116.7 / 149.4–149.5 | 0, 0 | 57.0 … 76.3 (−90) to −123.0 … −103.7 (+90) |
| 15 cm | 0 | 961 / 961 | 53.3 / 74.0 | 83.0 / 152.6 | 0, 0 | −47.7 … −5.9 |
| 15 cm | −90 / −60 / −30 / +30 / +60 / +90 | 961 / 961 each | 53.3 / 74.0 each | 82.9–83.0 / 152.6 | 0, 0 | 42.3 … 84.1 (−90) to −137.7 … −95.9 (+90) |

A yaw offset turns wrist_3 by minus the offset (89.98–90.02° for ±90°) and leaves the other joints: the elbow and
wrist-axis margins of every point change by at most 0.035° and 0.08 mm against the zero offset (the brush axis is the
wrist_3 axis, `docs/ur3_kinematics.md`). The wrist camera turns with wrist_3.

Synthetic twist plans (`twist/`, `twist_plans.py`): dragged brush, naive planner, contact path, technique `none`;
永口心我 × `makemeahanzi`, LXGW WenKai at 7 and 15 cm; the plan's `yaw` set on the pressed rows of every stroke
(sign + on even strokes, − on odd): `stepA` ±A on the middle third of the stroke's rows (one step up and one down,
each within one row), `rampA` a triangle 0 → ±A → 0 over the stroke, `zero` none. Yaw error e = executed − planned
over the twisted strokes' rows; the step response in rows after the planned step; the ramp lag is the shift L (0–10
rows) that minimises mean |yaw_t − planned_(t−L)|:

| Box | Schedule | Twisted rows | \|e\| mean / p95 (episode max) / max (°) | Step: error after the first row / step | Rows to 10 % of the step, median / max | Rows to 1°, median / max | Ramp: lag (median / max), \|e\| at lag 0 → at the lag (°) | Commanded joint-speed violations (max rad/s) |
|---|---|---|---|---|---|---|---|---|
| 7 cm | `step30` | 1,217 | 3.75 / 24.26 / 24.64 | 0.81 (76 steps) | 5 / 5 | 7 / 14 | — | 76 (10.64) |
| 7 cm | `step90` | 1,217 | 16.54 / 83.28 / 84.64 | 0.93 | 6 / 12 | 10 / 20 | — | 76 (31.58) |
| 7 cm | `ramp45` | 1,217 | 3.70 / 7.64 / 8.16 | — | — | — | 1 / 1, 4.10 → 1.47 (38 strokes, up to 5.3°/row) | 0 (2.00) |
| 7 cm | `ramp90` | 1,217 | 7.59 / 15.86 / 16.96 | — | — | — | 1 / 2, 8.43 → 3.12 (up to 10.6°/row) | 342 (3.84) |
| 15 cm | `step30` | 2,348 | 1.98 / 14.82 / 24.65 | 0.81 | 5 / 5 | 7 / 7 | — | 76 (10.68) |
| 15 cm | `step90` | 2,348 | 8.70 / 69.55 / 84.65 | 0.94 | 6 / 6 | 10 / 10 | — | 76 (31.62) |
| 15 cm | `ramp45` | 2,348 | 2.08 / 4.18 / 4.49 | — | — | — | 1 / 2, 2.33 → 0.82 (up to 2.9°/row) | 0 (1.21) |
| 15 cm | `ramp90` | 2,348 | 4.18 / 8.51 / 9.16 | — | — | — | 1 / 2, 4.71 → 1.67 (up to 5.8°/row) | 0 (2.14) |

- The wrist_3 servo follows a commanded step over 5–6 rows (0.25–0.3 s) to within 10 % of the step, with at most
  0.02° of overshoot, and a ramp 1–2 rows behind (median 1). The joint-speed limit (2.5 rad/s) is exceeded by the
  commanded joints of every one-row step and by the `ramp90` rows above 7.2°/row (short strokes at 7 cm).
- The tip does not move with the twist: tip error 2.84 / 5.55 / 5.95 mm (7 cm) and 2.96 / 5.78 / 6.01 mm (15 cm)
  mean / p95 / max in every schedule, as with `zero`; no IK failure, no elbow, wrist-axis or tip-speed count.
- The ink rebuilt from the stored tips and `arrays/yaw` equals `arrays/paper_mask` in all 80 episodes (0 px), and in
  `brush_episode_video.py` on a `step90` episode.

Ink of the twisted plans (whole-glyph IoU; differing px and mask IoU against the `zero` schedule's ink of the same
glyph, mean / min over the 8 episodes):

| Box | Schedule | Glyph IoU, replay / arm | Replay vs `zero` replay: px / mask IoU | Arm vs `zero` arm: px / mask IoU | Arm vs replay mask IoU |
|---|---|---|---|---|---|
| 7 cm | `zero` | 0.906 / 0.802 | 0 / 1 | 0 / 1 | 0.831 |
| 7 cm | `step30` | 0.777 / 0.737 | 2,336 / 0.769 | 1,887 / 0.796 | 0.794 |
| 7 cm | `step90` | 0.547 / 0.554 | 7,024 / 0.499 | 5,552 / 0.521 | 0.665 |
| 7 cm | `ramp45` | 0.804 / 0.738 | 2,183 / 0.792 | 1,840 / 0.789 | 0.822 |
| 7 cm | `ramp90` | 0.697 / 0.663 | 3,967 / 0.667 | 3,404 / 0.668 | 0.807 |
| 15 cm | `zero` | 0.901 / 0.872 | 0 / 1 | 0 / 1 | 0.923 |
| 15 cm | `step30` | 0.810 / 0.808 | 7,871 / 0.832 | 6,707 / 0.848 | 0.884 |
| 15 cm | `step90` | 0.625 / 0.641 | 24,452 / 0.600 | 21,069 / 0.614 | 0.812 |
| 15 cm | `ramp45` | 0.842 / 0.823 | 6,924 / 0.860 | 6,232 / 0.862 | 0.919 |
| 15 cm | `ramp90` | 0.765 / 0.760 | 12,980 / 0.758 | 11,627 / 0.760 | 0.913 |

Images (`twist/images/<char>_<source>_<box>.png`: rows `step30`, `step90`, `ramp45`, `ramp90`, columns replay and arm;
ink of both grey, the twisted plan only red, the `zero` plan only blue; `step90_frames_yong_lxgw_15.png`: wrist camera
and `cam_high` before and 1, 3 and 8 rows after a 90° step):
- Steps under ideal tracking swing the planted contact about the handle by the whole step within one row: a fan of ink
  on the side the contact turns to, its edge serrated by the 8 sub-step footprints, then the pursuit pulls the contact
  back to trailing. On the arm the servo spreads the step over 5–6 rows; the fans are smooth and smaller (fewer
  differing px than under ideal tracking).
- Ramps move the band sideways while the yaw changes: a fringe of new ink on one side of the stroke and missing ink on
  the other.
- The wrist camera image turns with the tool (the paper rotates in the view); `cam_high` shows the gripper turned.

Runtime and storage: `plan_arrays.py` save 3.9 / 6.7 s and compare 4.0 / 6.9 s (kinematic / dragged); the 16 zero-twist
arm processes of 20 characters ran at once in 100.6–125.5 s each (126 s wall, 432 MiB of GPU memory each);
`yaw_effect.py` 12 s for 316 episodes with 16 workers; `reach_yaw.py` 1.8 s wall (7 processes, 961 points × 3
heights each); the 10 twist processes 22.8 s wall; `report_planning.py contact` 11.6 s for the 316 zero-twist
episodes with 16 workers. Canonical files: 11.0 GB for the 262,339 zero-twist rows (42.0 KB per row), 1.61 GB for the
36,765 twist rows (43.8 KB per row), 0.62 GB for the 16 small-set episodes and 0.78 GB for the `generate_ur3.py`
pen and brush files; all were removed after measuring, their measures are in `zero/`, `twist/`, `small/`, `regress/`
and `bitwise/`.

#### Small text: a poem at a 25 mm box

Measured on 2026-11-20, MuJoCo 3.17.0, EGL on the RTX 5090, code at `aef5f8e`. Tools (gitignored scratch):
`runs/brush/model_eval/poem/write_poem.py` builds one `BrushPlan` for every character
(`GlyphPlanner(...).builder.build` with a list of (glyph, placement)) with the dragged brush, the naive planner,
technique `ends` and the contact path, and runs it as one episode; `poem_video.py` renders it. Text:
床前明月光疑是地上霜举头望明月低头思故乡 in LXGW WenKai, 4 columns of 5 written right to left, em box 25 mm,
column pitch 34 mm, row pitch 29 mm, the block centred on the canvas centre. Lift height 15 mm: 45 mm adds 2,448
travel rows and leaves the replay ink unchanged.

Ideal tracking at the adopted motion (`write_glyphs.py --replay-only`, the 16 distinct characters), mean glyph IoU:
0.799 at 20 mm, 0.846 at 25 mm, 0.871 at 30 mm, 0.895 at 40 mm.

Arm, whole text as one episode; whole-text IoU of `arrays/paper_mask` against the glyph raster (ideal-tracking
replay of the same plan in parentheses):

| Sample spacing (speed) | Depth lead 0 | Depth lead 1 | Depth lead 2 | Rows |
|---|---|---|---|---|
| 2 mm (4 cm/s) | 0.596 (0.845) | 0.640 | — | 7,073 |
| 1 mm (2 cm/s) | 0.754 (0.875) | 0.790 | 0.797 | 8,274 |
| 0.5 mm (1 cm/s) | — | 0.841 (0.886) | 0.834 | 10,667 |

- At 2 mm spacing and no lead, the planned depth on pressed rows has mean 1.06 mm (median 1.00, p95 1.66); executed
  minus planned depth has mean −0.18 mm (p5 −0.83, p95 +0.32); the pen-down tip error has mean 1.38 mm. Strokes come
  out thin, and dots and short strokes break.
- At 0.5 mm spacing and lead 1: pen-down tip error mean 0.89 mm (max 6.5 mm); per-character IoU 0.794 (疑) to
  0.889 (上), mean 0.844; 153 strokes; no IK non-convergence, contacts or limit violations.
- Runtime: 20–24 s per arm process with 7 at once; the canonical file takes 43.7 KB per row (466 MB). The video's
  ink rebuilt from the stored tip path and yaw matches `arrays/paper_mask` (0 differing px).

#### Refinement rounds under ideal tracking

Measured on 2026-11-23 with the code described above. Raw output: `runs/brush/refine/` (`identity/`,
`auto_makemeahanzi_7cm/`, `agent_makemeahanzi_7cm/`). Setup of every run: `configs/brush.json` (kinematic), direction
planner, technique `ends` with `TechniqueSettings.default()`, `ADOPTED_MOTION`, no contact path, em box 7 cm centred
on the canvas centre, 5 stations; ideal tracking (`PlanInkReplay`, no arm); source `makemeahanzi`.

Plans without a record are unchanged: `runs/brush/model_eval/phase5/scripts/plan_arrays.py save` with the code of the
main checkout at `e6e0068` (brush planning before adjustments existed) wrote the baselines, and
`runs/brush/refine/identity/scripts/plan_arrays_records.py` (the same arrays, planned with `--record none`, `empty` or
`neutral`) compared the current code (the builder passes each stroke's index to the adjustment) bitwise against them,
永你好世界 × 4 sources × 6 / 15 cm × naive / direction × technique `none` / `ends`
(`runs/brush/refine/phase7/identity/compare_*.txt`):

| Brush | Plans | Arrays | Bitwise equal (no record / empty record / neutral record) |
|---|---|---|---|
| `configs/brush.json` | 160 | 10,728 | 10,728 / 10,728 / 10,728 |
| `configs/brush_dragged.json`, with and without the contact path | 320 | 21,456 | 21,456 / 21,456 / 21,456 |

Plans with edits are unchanged by the explicit stroke index: `runs/brush/refine/phase7/identity/scripts/
adjusted_plans.py` planned 永我心天风大 (7 cm, direction, `ends`, kinematic brush and dragged brush with the contact path)
with the automatic records of rounds 1–3 below and with records that flip every entry or every exit kind, with the
code that looked the stroke up by the identity of its outline array (main checkout at `3b09366`) and with the current
code: 1,260 arrays of 60 plans, all bitwise equal.

`refine_glyphs.py auto --rounds 3` on 永我心天风大 (round 0 is the unrefined plan; its IoU equals the
`write_glyphs.py --replay-only` replay overlap of the same characters). Per character, IoU / precision / recall /
mean |width error| (mm):

| Char | Round 0 | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| 永 | 0.836 / 0.946 / 0.878 / 0.359 | 0.882 / 0.964 / 0.912 / 0.280 | 0.899 / 0.964 / 0.930 / 0.221 | 0.906 / 0.963 / 0.939 / 0.216 |
| 我 | 0.845 / 0.953 / 0.882 / 0.372 | 0.887 / 0.964 / 0.917 / 0.274 | 0.905 / 0.962 / 0.938 / 0.258 | 0.910 / 0.961 / 0.944 / 0.252 |
| 心 | 0.852 / 0.954 / 0.888 / 0.319 | 0.889 / 0.962 / 0.921 / 0.222 | 0.904 / 0.962 / 0.938 / 0.209 | 0.909 / 0.958 / 0.947 / 0.196 |
| 天 | 0.896 / 0.970 / 0.922 / 0.253 | 0.930 / 0.977 / 0.951 / 0.196 | 0.947 / 0.980 / 0.966 / 0.141 | 0.960 / 0.980 / 0.979 / 0.111 |
| 风 | 0.871 / 0.963 / 0.901 / 0.274 | 0.913 / 0.973 / 0.937 / 0.212 | 0.928 / 0.974 / 0.951 / 0.177 | 0.934 / 0.974 / 0.958 / 0.160 |
| 大 | 0.904 / 0.969 / 0.931 / 0.208 | 0.938 / 0.979 / 0.957 / 0.165 | 0.952 / 0.983 / 0.968 / 0.116 | 0.961 / 0.983 / 0.977 / 0.127 |

Mean over the six characters (pixel counts and rows summed):

| Round | IoU | Precision | Recall | Mean \|width error\| mm | Mean \|offset\| mm | Missing px | Excess px | Rows |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.867 | 0.959 | 0.900 | 0.297 | 0.230 | 6,223 | 2,363 | 2,046 |
| 1 | 0.906 | 0.970 | 0.933 | 0.225 | 0.115 | 4,203 | 1,780 | 2,047 |
| 2 | 0.922 | 0.971 | 0.948 | 0.187 | 0.067 | 3,207 | 1,761 | 2,047 |
| 3 | 0.930 | 0.970 | 0.957 | 0.177 | 0.045 | 2,659 | 1,829 | 2,048 |

- The correction raises recall more than precision: the unrefined ink is narrower than the target and offset from
  its centre on curved and slanted strokes (永 strokes 2–4, round 0 station offsets up to −0.85 mm).
- Width scales of the records range 0.71–1.19 in round 1 and 0.60–1.50 in round 3 (one station at the 1.5 bound);
  offsets −0.68 to +0.89 mm in round 3.
- Left after round 3: missing ink where the median does not reach the target's outer contour, e.g. the outer corner
  of 心's 卧钩 (stroke 2) and the foot of 永's 横折钩 (stroke 2); width and offset per station do not move ink there.
- Entry and exit kinds do not change the ink in this setup (next section).
- Runtime: 7.5 s for the 24 rounds (one process, 4 threads); `prepare` of the six characters 3.2 s. 1.2 MB per run of
  six characters × 4 rounds.

#### Entry and exit kinds in the ink

Measured on 2026-11-23. Raw output: `runs/brush/refine/phase7/technique_visibility/` (`rows.json`, `out.txt`), script
`runs/brush/refine/phase7/scripts/technique_visibility.py`. 永我心天风大, `makemeahanzi`, em box 7 cm, direction
planner, technique `ends`, `ADOPTED_MOTION`, ideal tracking. Records: none; every stroke's entry kind flipped against
`StrokeEndAnalyzer` (exposed ↔ hidden); every exit kind flipped (tapered ↔ returning). Settings `default`:
`TechniqueSettings.default()`; `moves`: the default with `reverse_length` 1 b, `return_length` 1 b and `head_factor`
1.2. Means over the six characters; rows and pixels summed; changed px: ink pixels that differ from the ink of the same
brush and settings without a record.

| Brush | Settings | Record | IoU | Precision | Recall | Head disc IoU | Tail disc IoU | Rows | Changed px (share of the ink) |
|---|---|---|---|---|---|---|---|---|---|
| kinematic | default | none | 0.8674 | 0.9592 | 0.9003 | 0.805 | 0.766 | 2,046 | – |
| kinematic | default | entries flipped | 0.8674 | 0.9592 | 0.9003 | 0.805 | 0.766 | 2,052 | 0 |
| kinematic | default | exits flipped | 0.8674 | 0.9592 | 0.9003 | 0.805 | 0.766 | 2,046 | 0 |
| kinematic | moves | none | 0.8647 | 0.9567 | 0.8996 | 0.790 | 0.766 | 2,055 | – |
| kinematic | moves | entries flipped | 0.8641 | 0.9552 | 0.9003 | 0.775 | 0.766 | 2,069 | 951 (1.6 %) |
| kinematic | moves | exits flipped | 0.8647 | 0.9567 | 0.8996 | 0.790 | 0.766 | 2,054 | 0 |
| dragged | default | none | 0.6761 | 0.8507 | 0.7647 | 0.509 | 0.377 | 2,046 | – |
| dragged | default | entries flipped | 0.6767 | 0.8524 | 0.7642 | 0.507 | 0.377 | 2,052 | 614 (1.1 %) |
| dragged | default | exits flipped | 0.6736 | 0.8502 | 0.7619 | 0.509 | 0.376 | 2,046 | 249 (0.5 %) |
| dragged | moves | none | 0.6740 | 0.8437 | 0.7684 | 0.508 | 0.377 | 2,058 | – |
| dragged | moves | entries flipped | 0.6676 | 0.8427 | 0.7599 | 0.472 | 0.371 | 2,069 | 3,765 (6.8 %) |
| dragged | moves | exits flipped | 0.6716 | 0.8433 | 0.7656 | 0.508 | 0.376 | 2,057 | 251 (0.5 %) |
| dragged + contact path | default | none | 0.8910 | 0.9659 | 0.9193 | 0.841 | 0.792 | 2,142 | – |
| dragged + contact path | default | entries flipped | 0.8911 | 0.9659 | 0.9194 | 0.843 | 0.792 | 2,148 | 80 (0.1 %) |
| dragged + contact path | default | exits flipped | 0.8921 | 0.9683 | 0.9183 | 0.841 | 0.803 | 2,142 | 259 (0.4 %) |
| dragged + contact path | moves | none | 0.8851 | 0.9588 | 0.9195 | 0.797 | 0.780 | 2,238 | – |
| dragged + contact path | moves | entries flipped | 0.8869 | 0.9599 | 0.9203 | 0.814 | 0.780 | 2,273 | 1,082 (1.8 %) |
| dragged + contact path | moves | exits flipped | 0.8845 | 0.9591 | 0.9185 | 0.798 | 0.746 | 2,271 | 527 (0.9 %) |

- Kinematic brush: with the default settings the kinds only add or remove held rows and the ink is identical; with
  `moves` the entry kinds change the ink (the reverse move and the deeper head press), the exit kinds do not (the
  return move at falling depth stays inside the ink of the body).
- Dragged brush: held rows grow the press level (`press_time` 0.9 s), so the dwell and hold rows of the default
  settings already change the ink. Without the contact path its IoU is 0.676 (the contact trails the handle).
- Dragged brush with the contact path and `moves`: both kinds change the ink, entries by 94–360 px and exits by
  54–131 px per character, at an IoU of 0.885. This is the setting of the agent rounds below.

#### Agent rounds in regular Kai

Measured on 2026-11-23. Raw output: `runs/brush/refine/phase7/` (`agent_dragged_path_moves_7cm/` with the records of
rounds 0–3 and the unused round-4 templates, `auto_dragged_path_moves_7cm/`, `agent_specs/round{1,2,3}.json` (the
decisions of each round, written into the records by `scripts/write_agent_record.py` there), `tables.md`,
`arm_*.log`);
arm episodes `data/generated/ur3/brush_refine/{agent_dragged_path_moves_7cm_r0,agent_dragged_path_moves_7cm_r3,
auto_dragged_path_moves_7cm_r3}.canonical.h5` (96–97 MB each). Setup: `configs/brush_dragged.json`, contact path
(`ContactPathSettings.default()`), technique `ends` with `reverse_length` 1 b, `return_length` 1 b, `head_factor` 1.2
and the other fields of `TechniqueSettings.default()`, direction planner, `ADOPTED_MOTION`, em box 7 cm centred on the
canvas centre, 5 stations; source `makemeahanzi` (Arphic Kai, 正楷); 永我心天风大, 27 strokes.

The agent is an agent session of this workspace. Each round it read every character's overlay and Markdown table and
wrote the next record: per stroke the entry and exit kinds, the station widths and offsets, the head and tail
extensions, and one note line. Kinds follow regular Kai: hidden heads (藏锋) for 横 and 竖 and for the pressed heads
(顿笔) of 撇 and 提; exposed heads (露锋) for 点, 捺 and 卧钩; returning tails (回锋) for 横 and 点; tapered tails
(出锋) for 撇, 提, 捺 and hooks (钩). Widths and offsets come from the station table read against the overlay (a corner
or crossing where the probe and the image disagree follows the image); cuts of the head or tail answer excess ink
beyond an end. Round 1 corrected the round-0 table with gains of about 0.8; round 3 started from a gain-0.7
correction of the round-2 table and reverted edits that round 2 had made worse. Between rounds 1 and 2 the agent
replayed 26 single-stroke variants of 永 strokes 2–4 (cuts, widths, offsets, kinds) to see how the `HIDDEN` head
press responds; no other plan was replayed outside the rounds. Examples of note lines (round 3):

- 永 4: "短撇 (啄): pressed head (顿笔, hidden), tapered tail (出锋); head press still wide (+1.38 mm), body narrow
  (-0.61): narrow the head, widen station 3; keep the 1.5 mm cut (a 2 mm cut gave a large press blob)"
- 天 1: "横: hidden entry (藏锋, analyser exposed), returning exit (回锋); head IoU back to 0.79 with the cut: narrow
  the head a little more"
- 我 5: "斜钩: hidden head (藏锋), tapered hook (出锋); the wider, right-moved hook lowered the tail IoU (0.70 -> 0.52):
  back to the round-1 hook, keep the narrower corner"
- 风 2: "横斜钩: hidden 横 head (藏锋), tapered hook (出锋); the round-2 offsets moved the vertical right of its outline
  (excess 706 px): back to near zero, widen the vertical where both edges were missing; the foot stays short of its
  outline"

Ideal replay, per character, IoU / precision / recall / mean |width error| (mm) / head / tail disc IoU (round 0 is the
unrefined plan, the same for both; rows per character: round 0 and auto 398 / 587–588 / 287–288 / 342 / 365–366 / 258,
agent round 3 407 / 581 / 287 / 351 / 371 / 268):

| Char | Round 0 | Auto round 3 | Agent round 1 | Agent round 2 | Agent round 3 |
|---|---|---|---|---|---|
| 永 | 0.844 / 0.943 / 0.889 / 0.482 / 0.806 / 0.773 | 0.861 / 0.920 / 0.931 / 0.447 / 0.808 / 0.800 | 0.840 / 0.896 / 0.931 / 0.560 / 0.743 / 0.798 | 0.842 / 0.931 / 0.898 / 0.468 / 0.832 / 0.801 | 0.869 / 0.932 / 0.928 / 0.409 / 0.854 / 0.807 |
| 我 | 0.846 / 0.926 / 0.907 / 0.426 / 0.762 / 0.749 | 0.864 / 0.923 / 0.932 / 0.379 / 0.773 / 0.761 | 0.855 / 0.928 / 0.915 / 0.388 / 0.766 / 0.790 | 0.855 / 0.924 / 0.919 / 0.390 / 0.764 / 0.754 | 0.862 / 0.931 / 0.921 / 0.380 / 0.792 / 0.766 |
| 心 | 0.876 / 0.964 / 0.906 / 0.334 / 0.786 / 0.788 | 0.912 / 0.956 / 0.952 / 0.205 / 0.837 / 0.821 | 0.890 / 0.928 / 0.955 / 0.326 / 0.815 / 0.815 | 0.900 / 0.941 / 0.954 / 0.300 / 0.832 / 0.830 | 0.914 / 0.955 / 0.954 / 0.225 / 0.839 / 0.851 |
| 天 | 0.925 / 0.980 / 0.942 / 0.233 / 0.851 / 0.795 | 0.954 / 0.976 / 0.977 / 0.144 / 0.872 / 0.819 | 0.939 / 0.972 / 0.965 / 0.213 / 0.838 / 0.804 | 0.937 / 0.973 / 0.962 / 0.224 / 0.851 / 0.805 | 0.946 / 0.974 / 0.971 / 0.179 / 0.863 / 0.832 |
| 风 | 0.878 / 0.957 / 0.914 / 0.349 / 0.766 / 0.773 | 0.891 / 0.941 / 0.944 / 0.284 / 0.803 / 0.825 | 0.885 / 0.943 / 0.935 / 0.311 / 0.785 / 0.793 | 0.866 / 0.925 / 0.932 / 0.349 / 0.804 / 0.795 | 0.888 / 0.938 / 0.943 / 0.320 / 0.815 / 0.825 |
| 大 | 0.941 / 0.982 / 0.958 / 0.149 / 0.809 / 0.803 | 0.955 / 0.977 / 0.977 / 0.102 / 0.811 / 0.837 | 0.942 / 0.977 / 0.964 / 0.141 / 0.787 / 0.811 | 0.946 / 0.975 / 0.969 / 0.131 / 0.819 / 0.811 | 0.953 / 0.976 / 0.977 / 0.120 / 0.826 / 0.844 |

Ideal replay, mean over the six characters (pixels and rows summed; per-character values of the automatic rounds 1
and 2 in `runs/brush/refine/phase7/tables.md`):

| Plan | IoU | Precision | Recall | Mean \|width error\| mm | Head disc IoU | Tail disc IoU | Missing px | Excess px | Rows |
|---|---|---|---|---|---|---|---|---|---|
| round 0 (unrefined) | 0.885 | 0.959 | 0.919 | 0.329 | 0.797 | 0.780 | 5,040 | 2,584 | 2,238 |
| auto round 1 | 0.899 | 0.955 | 0.939 | 0.284 | 0.809 | 0.796 | 3,885 | 2,889 | 2,238 |
| auto round 2 | 0.904 | 0.952 | 0.947 | 0.265 | 0.813 | 0.804 | 3,366 | 3,112 | 2,239 |
| auto round 3 | 0.906 | 0.949 | 0.952 | 0.260 | 0.817 | 0.810 | 3,091 | 3,329 | 2,240 |
| agent round 1 | 0.892 | 0.941 | 0.944 | 0.323 | 0.789 | 0.802 | 3,609 | 3,747 | 2,270 |
| agent round 2 | 0.891 | 0.945 | 0.939 | 0.310 | 0.817 | 0.799 | 3,953 | 3,495 | 2,266 |
| agent round 3 | 0.905 | 0.951 | 0.949 | 0.272 | 0.832 | 0.821 | 3,314 | 3,137 | 2,265 |

Entry and exit kinds of the agent against `StrokeEndAnalyzer(StrokeEndSettings.default())`: 5 of the 27 entries
differ, the same in all three rounds, all exposed → hidden on 横 heads the analyser reads as plain (head / body ≤
1.15): 永 2 (横折钩) and 3 (横撇), 天 1, 风 2 (横斜钩), 大 1. No exit differs: the analyser's exits already follow the
convention on these characters. The agent's round-3 records replanned with the analyser's kinds (geometry kept) give
IoU 0.905, precision 0.952, recall 0.948, head / tail disc IoU 0.829 / 0.821 and 2,226 rows (agent round 3: 0.905,
0.951, 0.949, 0.832 / 0.821, 2,265 rows).

Arm (`refine_glyphs.py arm`; the replay of the same plans for reference):

| Plan | IoU | Precision | Recall | Mean \|width error\| mm | Head disc IoU | Tail disc IoU | Missing px | Excess px | Rows |
|---|---|---|---|---|---|---|---|---|---|
| round 0 (unrefined), arm | 0.812 | 0.957 | 0.843 | 0.488 | 0.647 | 0.803 | 9,648 | 2,371 | 2,238 |
| round 0 (unrefined), replay | 0.885 | 0.959 | 0.919 | 0.329 | 0.797 | 0.780 | 5,040 | 2,584 | 2,238 |
| auto round 3, arm | 0.839 | 0.952 | 0.875 | 0.421 | 0.687 | 0.820 | 7,711 | 2,779 | 2,240 |
| auto round 3, replay | 0.906 | 0.949 | 0.952 | 0.260 | 0.817 | 0.810 | 3,091 | 3,329 | 2,240 |
| agent round 3, arm | 0.835 | 0.950 | 0.873 | 0.425 | 0.715 | 0.807 | 7,900 | 2,855 | 2,265 |
| agent round 3, replay | 0.905 | 0.951 | 0.949 | 0.272 | 0.832 | 0.821 | 3,314 | 3,137 | 2,265 |

Arm, per character, IoU / precision / recall / mean |width error| (mm) / head / tail disc IoU:

| Char | Round 0 | Auto round 3 | Agent round 3 |
|---|---|---|---|
| 永 | 0.767 / 0.951 / 0.799 / 0.682 / 0.639 / 0.750 | 0.795 / 0.937 / 0.839 / 0.631 / 0.640 / 0.779 | 0.795 / 0.937 / 0.840 / 0.613 / 0.690 / 0.784 |
| 我 | 0.805 / 0.945 / 0.845 / 0.503 / 0.734 / 0.811 | 0.816 / 0.939 / 0.861 / 0.452 / 0.746 / 0.757 | 0.805 / 0.942 / 0.847 / 0.481 / 0.763 / 0.742 |
| 心 | 0.761 / 0.954 / 0.790 / 0.612 / 0.570 / 0.841 | 0.807 / 0.957 / 0.837 / 0.492 / 0.693 / 0.870 | 0.797 / 0.951 / 0.831 / 0.522 / 0.629 / 0.837 |
| 天 | 0.859 / 0.968 / 0.884 / 0.373 / 0.731 / 0.828 | 0.891 / 0.967 / 0.919 / 0.289 / 0.754 / 0.848 | 0.890 / 0.964 / 0.920 / 0.247 / 0.800 / 0.826 |
| 风 | 0.812 / 0.955 / 0.845 / 0.439 / 0.563 / 0.784 | 0.834 / 0.944 / 0.877 / 0.386 / 0.596 / 0.803 | 0.830 / 0.943 / 0.874 / 0.431 / 0.630 / 0.827 |
| 大 | 0.869 / 0.969 / 0.894 / 0.317 / 0.642 / 0.802 | 0.891 / 0.969 / 0.917 / 0.279 / 0.693 / 0.864 | 0.893 / 0.965 / 0.923 / 0.258 / 0.779 / 0.825 |

- Under ideal replay the agent's third round reaches the automatic correction's IoU (0.905 against 0.906) with higher
  head and tail disc IoU (0.832 / 0.821 against 0.817 / 0.810), higher precision and a larger width error. Its first
  two rounds stayed below the automatic ones: round 1 moved 永's 短撇 head along the wrong side of the normal (excess
  of that stroke 186 → 492 px), round 2 moved 风's vertical right of its outline (excess of that stroke 456 → 706 px).
  The characters where the two differ most are 永 (agent +0.008 IoU, +0.046 head disc IoU) and 天 (agent −0.008).
- The hidden 横 heads first lowered the head disc IoU of three of the five strokes (round 1: 天 1 0.82 → 0.72, 大 1
  0.80 → 0.73, 永 3 0.83 → 0.68; 风 2 rose 0.80 → 0.89): the reverse move and the press add ink the font's plain head
  does not have. A 0.5 mm head cut and a narrower head station brought the five to 0.79–0.89 in round 3 (unrefined
  0.80–0.83). With the round-3 geometry the kinds hardly change the glyph measures (IoU equal, head disc IoU +0.003)
  and add 39 rows.
- The `HIDDEN` head press under the dragged model depends steeply on the press depth: 永's 短撇 (stroke 4, round-0
  geometry) has 186 px excess, 107 / 96 / 112 px with head cuts of 1 / 1.5 / 1.75 mm, 561 px with a 2 mm cut and 42 px
  with 2.5 mm. At 2 mm the press sample falls on a wider part of the stroke and the press depth (head factor × the
  inverted depth there) rises from 4.9 to 6.5 mm; the belly grows during the two dwell rows.
- Neither correction fixes the outer corners and feet of hooks (永 横折钩, 我 竖钩 and 斜钩, 风 横斜钩, 心 卧钩):
  excess ink on the outer side behind the corner, where the corner arc sweeps the bristle tip, and missing ink in the
  foot beyond the median. Station widths and offsets act on the whole neighbourhood of the corner.
- On the arm every plan loses about 0.07 IoU against its replay, mostly recall (0.843 against 0.919 for round 0):
  strokes are narrower and shifted to the inside of curves. The refinement under replay carries over: +0.027 IoU
  (auto) and +0.023 (agent) on the arm against +0.021 and +0.020 under replay; the agent's head disc IoU stays the
  highest (0.715 against 0.687 and 0.647). Tip error 2.8 mm mean (1.9 mm pressed), at most 6.1 mm; no unconverged IK,
  contact or limit violation in the 18 episodes.
- Runtime: a replay round of the six characters takes a few seconds; an arm run of the six characters 13 s
  (2,238–2,265 steps, 1.7 GB resident memory).

#### Arm lag at landings and bends

Measured on 2026-11-24 with the options of section Arm lag. Scripts (gitignored) and raw output:
`runs/realism/round1/brush/` (`scripts/settings.sh` holds the options of each setting; `scripts/run_settings.sh`,
`plan_identity.py`, `measure_settings.py`, `tables.py`, `tracking.py`, `figure_hooks.py`, `bend_survey.py`;
`identity/`, `measures_round0.json`, `tables_round0.md`, `tracking_round0.md`, `hooks_today_S1w6_S1all.png`, and one
directory per setting with the round-0 records, `rounds/r0/` and `rounds/r0_arm/` and `measures.jsonl`); arm episodes
`data/generated/ur3/brush_refine/realism_lag_<setting>_r0.canonical.h5` (92–129 MB each). Setup: the setting of the
agent rounds (`configs/brush_dragged.json`, contact path, `ends` with reverse 1 b, return 1 b and head factor 1.2,
direction planner, `ADOPTED_MOTION`, em box 7 cm centred on the canvas centre), 永我心天风大 in `makemeahanzi`, round 0:
`refine_glyphs.py prepare --round 0` (the neutral record, whose plan equals the plan without a record; ideal replay)
and `arm --round 0`, one arm process at a time (6–8 s each, 1.7–1.9 GB resident memory). No episode has an
unconverged IK step, a contact or a speed violation.

The rows without arm-lag settings are today's:
- Plans: `plan_identity.py` saved the plan arrays (targets, depth, stroke index, yaw, and per stroke the samples, the
  rows and the profile) of 永我心天风大你好世界 × `makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc` × 7 / 15 cm
  × naive / direction × technique `none` / `ends` (default) / `ends` (agent-round settings) with the code of the main
  checkout at `0684d40` (its brush planning is that of `06f740a`), for the kinematic brush, the dragged brush and the
  dragged brush with the contact path: 480 plans and 27,852 arrays each. The new code without `arm_lag` gives every
  array bitwise equal, the planner and motion records included; with holds 0 and no slow step every array but the
  motion record (which then holds `arm_lag`) is equal (`identity/compare_*.txt`).
- Episodes: the arm run of today's rows with the code of `0684d40` and with the new code: the 20 datasets of each of
  the six episodes and every episode and file attribute are bitwise equal. Both also equal the round-0 episodes of the
  agent rounds (`agent_dragged_path_moves_7cm_r0`, written on 2026-11-23) except the file attribute `backend_config`,
  which has gained `command_delay` since (`identity/episodes_*.txt`).
- In every measured setting the plan rebuilt from an episode's `motion` and `planner` attributes equals the targets
  stored in the episode bitwise.

Measures: IoU, precision, recall, head and tail disc IoU and mean |width error| are means over the six characters, as
in Agent rounds (`refine_glyphs.py`); the replay is the ideal replay of the same plan. Bend recall: the sharp bends of
the glyph's medians. Each stroke's own median is resampled every 0.1 mm; the turn at a point is the angle between the
chords from the point 2 mm of arc before it to it and from it to the point 2 mm after it (none within 2 mm of a median
end); a run of points turning by at least 45° gives one bend, at its largest turn. The six characters have 13 bends:
永 strokes 2 (the hook of 横折钩), 3 (the corner of 横撇) and 4; 我 3 (the hook of 竖钩), 5 (the hook of 斜钩) and 6; 心 2
(卧钩); 天 3; 风 2 (corner and hook of 横斜钩); 大 2. Bend recall is the share of the glyph's pixels within 2 mm of a bend
that are inked, pixels pooled over the 13 bends. Ink within those discs lies on the glyph in every setting, on the arm
and in the replay (bend precision 1.000). The settings use bends from 45° and a window of 2 mm unless stated.

| Setting | Rows | Arm IoU | Arm precision | Arm recall | Replay IoU | Arm − replay IoU | Bend recall arm / replay | Head / tail disc IoU arm | Mean \|width error\| arm mm |
|---|---|---|---|---|---|---|---|---|---|
| today | 2,238 | 0.812 | 0.957 | 0.843 | 0.885 | −0.073 | 0.784 / 0.986 | 0.647 / 0.803 | 0.488 |
| landing hold 3 | 2,319 | 0.812 | 0.953 | 0.846 | 0.885 | −0.072 | 0.785 / 0.986 | 0.659 / 0.804 | 0.482 |
| landing hold 6 | 2,400 | 0.812 | 0.951 | 0.847 | 0.883 | −0.071 | 0.785 / 0.986 | 0.657 / 0.804 | 0.481 |
| bend hold 3 | 2,328 | 0.822 | 0.957 | 0.854 | 0.879 | −0.057 | 0.907 / 0.994 | 0.653 / 0.792 | 0.479 |
| bend hold 6 | 2,418 | 0.825 | 0.957 | 0.857 | 0.867 | −0.042 | 0.922 / 0.995 | 0.651 / 0.785 | 0.474 |
| landing 3 + bend 3 | 2,409 | 0.822 | 0.953 | 0.857 | 0.879 | −0.056 | 0.908 / 0.994 | 0.667 / 0.793 | 0.477 |
| landing 6 + bend 6 | 2,580 | 0.825 | 0.950 | 0.861 | 0.866 | −0.041 | 0.922 / 0.995 | 0.662 / 0.786 | 0.463 |
| slow bends 1 mm | 2,480 | 0.827 | 0.957 | 0.858 | 0.884 | −0.058 | 0.931 / 0.987 | 0.671 / 0.807 | 0.467 |
| slow bends 0.5 mm | 2,878 | 0.829 | 0.954 | 0.863 | 0.884 | −0.055 | 0.942 / 0.988 | 0.678 / 0.801 | 0.456 |
| slow bends 1 mm, bends from 30° | 2,529 | 0.832 | 0.958 | 0.864 | 0.885 | −0.052 | 0.957 / 0.988 | 0.675 / 0.806 | 0.451 |
| slow bends 1 mm, window 4 mm | 2,563 | 0.836 | 0.958 | 0.867 | 0.885 | −0.049 | 0.965 / 0.988 | 0.674 / 0.814 | 0.424 |
| slow bends 1 mm, window 4 mm, bends from 30° | 2,594 | 0.837 | 0.958 | 0.868 | 0.885 | −0.048 | 0.969 / 0.988 | 0.676 / 0.814 | 0.425 |
| slow bends 1 mm, window 6 mm | 2,622 | 0.841 | 0.959 | 0.872 | 0.885 | −0.044 | 0.970 / 0.988 | 0.674 / 0.825 | 0.412 |
| landing 3 + slow 1 mm | 2,561 | 0.827 | 0.954 | 0.861 | 0.884 | −0.057 | 0.929 / 0.987 | 0.685 / 0.807 | 0.458 |
| bend 3 + slow 1 mm | 2,570 | 0.829 | 0.956 | 0.861 | 0.878 | −0.049 | 0.938 / 0.995 | 0.673 / 0.794 | 0.462 |
| landing 6 + bend 6 + slow 1 mm | 2,822 | 0.829 | 0.950 | 0.867 | 0.864 | −0.035 | 0.940 / 0.995 | 0.683 / 0.788 | 0.450 |
| 1 mm per row on the whole written path | 3,207 | 0.872 | 0.968 | 0.898 | 0.886 | −0.014 | 0.970 / 0.988 | 0.702 / 0.837 | 0.348 |

The last row is the slow step with bends from 0.01° and a window of 1 m: it slows every move of all 27 strokes (606
of 606 written samples), the same plan at half the speed (2 cm/s).

Per character, arm IoU (replay IoU):

| Setting | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| today | 0.767 (0.844) | 0.805 (0.846) | 0.761 (0.876) | 0.859 (0.925) | 0.812 (0.878) | 0.869 (0.941) |
| landing hold 6 | 0.770 (0.842) | 0.804 (0.846) | 0.760 (0.872) | 0.859 (0.924) | 0.810 (0.877) | 0.869 (0.940) |
| bend hold 6 | 0.799 (0.808) | 0.826 (0.807) | 0.760 (0.873) | 0.865 (0.923) | 0.831 (0.853) | 0.869 (0.939) |
| landing 6 + bend 6 | 0.802 (0.806) | 0.825 (0.807) | 0.759 (0.869) | 0.865 (0.922) | 0.829 (0.853) | 0.869 (0.938) |
| slow bends 1 mm | 0.791 (0.842) | 0.828 (0.845) | 0.766 (0.876) | 0.868 (0.924) | 0.834 (0.878) | 0.874 (0.941) |
| slow bends 1 mm, window 6 mm | 0.804 (0.843) | 0.842 (0.845) | 0.805 (0.877) | 0.872 (0.925) | 0.840 (0.878) | 0.882 (0.942) |
| landing 6 + bend 6 + slow 1 mm | 0.803 (0.803) | 0.832 (0.803) | 0.761 (0.868) | 0.868 (0.921) | 0.837 (0.851) | 0.873 (0.938) |
| 1 mm per row on the whole written path | 0.831 (0.843) | 0.853 (0.846) | 0.850 (0.879) | 0.912 (0.926) | 0.865 (0.879) | 0.923 (0.943) |

Tracking on the rows planned pressed (executed press depth after step t against row t's planned depth; tip xy after
step t against row t's target; held rows track well, so holds lower the means by adding rows):

| Setting | Rows planned pressed | Depth executed − planned mean / p5 mm | \|depth error\| mean mm | Tip xy error mean / p95 mm | Rows planned pressed, not pressed |
|---|---|---|---|---|---|
| today | 971 | −0.097 / −1.000 | 0.445 | 1.98 / 3.23 | 81 |
| landing hold 6 | 1,133 | −0.083 / −0.893 | 0.382 | 1.70 / 3.20 | 81 |
| bend hold 6 | 1,151 | −0.079 / −1.000 | 0.381 | 1.74 / 3.22 | 81 |
| slow bends 1 mm | 1,213 | −0.073 / −0.801 | 0.367 | 1.65 / 3.19 | 81 |
| slow bends 1 mm, window 6 mm | 1,355 | −0.065 / −0.728 | 0.341 | 1.49 / 3.14 | 81 |
| slow bends 0.5 mm | 1,611 | −0.053 / −0.673 | 0.280 | 1.27 / 3.14 | 81 |
| 1 mm per row on the whole written path | 1,940 | −0.044 / −0.564 | 0.245 | 1.04 / 1.43 | 81 |

- A landing hold leaves the arm's ink as it is (IoU 0.812, head disc IoU +0.010 to +0.012). The brush descends
  vertically above its first contact row, so the arm has stopped in xy before it lands. The 81 planned-pressed rows
  the arm does not press are the first three rows of every stroke (planned 0.5–1.0 mm deep: the touch-down, the swing
  at the touch depth and the start of the plunge), before the first contact row, in every setting.
- A bend hold fills the bends on the arm (bend recall 0.784 → 0.907 / 0.922 with 3 / 6 rows; IoU +0.010 / +0.013),
  but its held rows grow the dragged belly: under ideal tracking the bends get excess ink (replay IoU 0.885 → 0.879 /
  0.867; 永 and 我 0.844 / 0.846 → 0.808 / 0.807 with 6 rows), and the arm's tail disc IoU falls (0.803 → 0.792 /
  0.785; the reversals of the return moves are among the held bends).
- The slow step keeps the replay (IoU 0.884–0.886 in every slow setting without holds) and raises the arm's IoU the
  more of the path it slows: windows of 2 / 4 / 6 mm give 0.827 / 0.836 / 0.841, bends from 30° instead of 45° 0.832.
  0.5 mm per row instead of 1 mm adds 0.002 for 398 more rows. Holds on top of it add little on the arm and cost replay
  IoU as without it.
- 1 mm per row on the whole written path brings the arm to 0.872 (recall 0.898), 0.014 below its replay; the mostly
  straight 天 and 大 gain as much (+0.053, +0.054) as the curved 心 (+0.089) and 永 (+0.064). The tip lags its row by
  about one row in time, so at half the speed it is half as far behind (1.04 mm against 1.98 mm) and the depth error
  halves (0.245 against 0.445 mm): the ink loss is spread over ends, depth ramps and curves, not only over landings
  and bends. Per 100 added rows the arm's IoU rises by 0.006–0.008 with the slow
  step (window 2 mm 0.0062, 4 mm 0.0074, 6 mm 0.0075, whole path 0.0062) and by 0.007 with a 6-row bend hold.
- Crops of the bends of 永 and 我 (`hooks_today_S1w6_S1all.png`, rows: today, slow bends 1 mm with a 6 mm window, the
  whole path at 1 mm per row, each on the arm, and today's replay): today's arm ink cuts the inside of the hooks of 永 2
  and 我 3 and stops short in the hook of 我 5; with the slow step it reaches the corners as in the replay. The outer
  foot of the hooks (永 2, 我 3) is missing in every row, the replay included (ISSUE-053).

#### Rounds judged by the arm

Measured on 2026-11-24 with `refine_glyphs.py --ink arm` (section Adjustments, diagnostics and refinement rounds).
Scripts (gitignored) and raw output: `runs/realism/round1/brush_rounds/` (`scripts/settings.sh` holds the rows,
`run_locked.sh`, `agent_round.py`, `write_agent_record.py`, `show_round.py`, `measure_rounds.py`, `tables_rounds.py`,
`compare_default.py`, `compare_order.py`; run directories `auto_arm/`, `agent_arm/`, `auto_replay/`, `identity/`; the
agent's decisions `agent_decisions/round{1,2,3}.json` and the values they give `agent_specs/round{1,2,3}.json`;
`measures_rounds.json`, `tables_rounds.md`, `logs/`); arm episodes `data/generated/ur3/brush_refine/`
`p8_auto_arm.canonical.h5` (426 MB, 24 episodes: per character rounds 0–3), `p8_agent_arm_r{0,1,2,3}.canonical.h5`,
`p8_auto_replay_r3.canonical.h5` (107–111 MB each). Rows: the setting of the agent rounds (`configs/brush_dragged.json`,
contact path, `ends` with reverse 1 b, return 1 b and head factor 1.2, direction planner, `ADOPTED_MOTION`, em box 7 cm
centred on the canvas centre, 5 stations) with the slow step through bends of section Arm lag (`--bend-spacing 0.001
--bend-window 0.006`: 1 mm per row within 6 mm of arc of a bend from 45°); 永我心天风大 in `makemeahanzi`. Runs, three
rounds each after round 0:
- automatic correction judged by the arm: `auto --ink arm --rounds 3` (gains 0.5, one process, 23 s for 24 arm
  episodes, 1.6 GB resident memory);
- agent judged by the arm: `prepare --ink arm --round 0`, then per round the agent's record and `next --ink arm`
  (7 s per round);
- automatic correction judged by replay with the same rows: `auto --rounds 3`, then `arm --round 3`.
Every arm invocation ran alone inside the shared GPU lock (`runs/gpu.lock`) after 12,900 MiB were free.

Default unchanged: with `--ink` in the code, `auto --rounds 3` and the agent rounds of section Agent rounds in
regular Kai (`prepare --round 0`, then `runs/brush/refine/phase7/scripts/write_agent_record.py` with
`agent_specs/round{1,2,3}.json` there and `next`), both without `--ink` and with the rows of that section, give every
field of the 24 replay lines of each run's `measures.jsonl` equal to those of `runs/brush/refine/phase7/`
(384 of 384 each) and every record, diagnostics JSON and Markdown table and overlay image byte-equal (96 and 102 files;
`identity/compare_{auto,agent}_default.txt`). `arm --round 3` on the reproduced automatic records gives the 20 datasets
of each of the six episodes bitwise equal to `auto_dragged_path_moves_7cm_r3.canonical.h5` (file attribute
`backend_config` differs by `command_delay`, as in section Arm lag at landings and bends) and its `measures.jsonl` line
fields equal (96 of 96). Round 0 under `--ink arm` equals the arm round 0 of the slow-bend setting of that section
field for field except the author (90 of 90 per run). Arm episodes do not depend on what ran before them on the rig:
the round-0 episodes of `p8_auto_arm` (each after another character's rounds) equal those of the one-round files in 119
of 120 datasets; the other, the wrist image of 天, differs in one pixel by 1 of 255
(`identity/order_independence.txt`). In every episode the plan rebuilt from the episode's attributes (its record
included) equals the stored targets bitwise.

The agent is an agent session of this workspace with the convention of section Agent rounds in regular Kai: hidden
heads (藏锋) for 横 and 竖 and the pressed heads (顿笔) of 撇 and 提, exposed heads (露锋) for 点, 捺 and 卧钩, returning
tails (回锋) for 横 and 点, tapered tails (出锋) for 撇, 提, 捺 and hooks. Before each round it read the arm overlay and
the table of every character (`agent_arm/rounds/r<r>_arm/`) and decided per stroke: the kinds, the gains with which
the station width and offset errors of the arm are corrected (0.8 in round 1, mostly 0.7 in rounds 2 and 3; 0.8–1.0
where a station had responded weakly, 0.3 at a station on a crossing, 0 where it kept a value), explicit station values
where the image and the table disagree, and head and tail cuts; one note line per stroke gives the reason.
`agent_round.py` turns the decisions into station values (the arithmetic of the gains on the previous record, then the
explicit values, clipped to the bounds and rounded to 0.01) and `write_agent_record.py` writes them into the record.
No plan was run outside the recorded rounds. The kinds differ from `StrokeEndAnalyzer(StrokeEndSettings.default())` on
the same 5 of 27 entries as in the replay-judged agent rounds (the 横 heads of 永 2 and 3, 天 1, 风 2 and 大 1, exposed →
hidden), and on no exit. Examples of note lines:

- 天 2, round 1: "横: hidden entry, returning exit (藏锋, 回锋); station 3 lies on the crossing with the heads of 3 and
  4 (+1.16 mm, -0.62 there is their ink, the image shows this stroke on its outline): damped to gain 0.3; tail narrow:
  widen"
- 永 4, round 2: "短撇 (啄): pressed head (顿笔, hidden), tapered tail (出锋); the press blob beyond the head end grew
  with the 0.5 mm cut and the -0.6 mm head move towards it (head station +2.07 wide, head IoU 0.56): cut 1.0 mm, head
  scale 0.6, head offset back to -0.3; body from the table" (head disc IoU 0.56 → 0.80, excess 186 → 43 px)
- 风 4, round 2: "长点: exposed entry (露锋), returning exit (回锋); the head offset responds weakly (+0.61 -> +0.43
  for -0.49; head IoU 0.47, excess above the head): head offset to -1.0, widen the head" (head disc IoU 0.27, 0.47,
  0.66, 0.71 over rounds 0–3)
- 我 5, round 3: "斜钩: hidden head (藏锋), tapered hook (出锋); moving the hook tip right (-0.2, -0.45) lowered the
  tail IoU (0.84 -> 0.59 -> 0.41) although the station table asked for it: hook tip offset back to 0; the corner
  station back to its round-1 values (0.94, +0.03; the round-2 move did not lower the excess below the corner)"
  (tail disc IoU 0.85)

Means over the six characters (pixels and rows summed; bend recall as in section Arm lag at landings and bends, the
pixels within 2 mm of the 13 bends of 45° pooled; replay: the ideal replay of the same plan; the previous rows are the
plans of section Agent rounds in regular Kai, without the slow step; round 0 of the slow-bend rows is the same plan
for all three runs):

| Plan | Rows | Arm IoU | Arm precision | Arm recall | Mean \|width error\| arm mm | Head / tail disc IoU arm | Bend recall arm | Missing / excess px arm | Replay IoU | Arm − replay IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| previous rows, round 0 | 2,238 | 0.812 | 0.957 | 0.843 | 0.488 | 0.647 / 0.803 | 0.784 | 9,648 / 2,371 | 0.885 | −0.073 |
| previous rows, auto round 3, judged by replay | 2,240 | 0.839 | 0.952 | 0.875 | 0.421 | 0.687 / 0.820 | 0.841 | 7,711 / 2,779 | 0.906 | −0.067 |
| previous rows, agent round 3, judged by replay | 2,265 | 0.835 | 0.950 | 0.873 | 0.425 | 0.715 / 0.807 | 0.815 | 7,900 / 2,855 | 0.905 | −0.070 |
| slow bends, round 0 | 2,622 | 0.841 | 0.959 | 0.872 | 0.412 | 0.674 / 0.825 | 0.970 | 7,810 / 2,339 | 0.885 | −0.044 |
| slow bends, auto judged by the arm, round 1 | 2,620 | 0.880 | 0.965 | 0.909 | 0.325 | 0.746 / 0.862 | 0.986 | 5,595 / 2,158 | 0.891 | −0.011 |
| slow bends, auto judged by the arm, round 2 | 2,617 | 0.899 | 0.964 | 0.930 | 0.283 | 0.782 / 0.871 | 0.992 | 4,383 / 2,300 | 0.883 | +0.016 |
| slow bends, auto judged by the arm, round 3 | 2,626 | 0.907 | 0.961 | 0.940 | 0.263 | 0.803 / 0.872 | 0.995 | 3,756 / 2,452 | 0.875 | +0.031 |
| slow bends, agent judged by the arm, round 1 | 2,719 | 0.896 | 0.958 | 0.932 | 0.293 | 0.766 / 0.864 | 0.992 | 4,242 / 2,638 | 0.876 | +0.020 |
| slow bends, agent judged by the arm, round 2 | 2,720 | 0.905 | 0.960 | 0.940 | 0.262 | 0.816 / 0.855 | 0.997 | 3,803 / 2,529 | 0.871 | +0.034 |
| slow bends, agent judged by the arm, round 3 | 2,711 | 0.912 | 0.960 | 0.948 | 0.246 | 0.825 / 0.893 | 0.991 | 3,360 / 2,554 | 0.870 | +0.042 |
| slow bends, auto judged by replay, round 3 | 2,619 | 0.866 | 0.953 | 0.904 | 0.343 | 0.711 / 0.841 | 0.991 | 5,908 / 2,857 | 0.905 | −0.039 |

The automatic rounds judged by replay with the slow-bend rows reach replay IoU 0.885 / 0.899 / 0.903 / 0.905 in rounds
0–3 (head / tail disc IoU 0.818 / 0.807 in round 3), as with the previous rows (0.885 / 0.899 / 0.904 / 0.906).

Per character, arm IoU (replay IoU of the same plan):

| Plan | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| previous rows, round 0 | 0.767 (0.844) | 0.805 (0.846) | 0.761 (0.876) | 0.859 (0.925) | 0.812 (0.878) | 0.869 (0.941) |
| previous rows, auto round 3, judged by replay | 0.795 (0.861) | 0.816 (0.864) | 0.807 (0.912) | 0.891 (0.954) | 0.834 (0.891) | 0.891 (0.955) |
| previous rows, agent round 3, judged by replay | 0.795 (0.869) | 0.805 (0.862) | 0.797 (0.914) | 0.890 (0.946) | 0.830 (0.888) | 0.893 (0.953) |
| slow bends, round 0 | 0.804 (0.843) | 0.842 (0.845) | 0.805 (0.877) | 0.872 (0.925) | 0.840 (0.878) | 0.882 (0.942) |
| slow bends, auto judged by the arm, round 1 | 0.843 (0.846) | 0.868 (0.860) | 0.866 (0.888) | 0.913 (0.928) | 0.872 (0.887) | 0.919 (0.940) |
| slow bends, auto judged by the arm, round 2 | 0.857 (0.837) | 0.875 (0.863) | 0.899 (0.868) | 0.937 (0.921) | 0.888 (0.881) | 0.935 (0.928) |
| slow bends, auto judged by the arm, round 3 | 0.862 (0.827) | 0.882 (0.864) | 0.912 (0.856) | 0.946 (0.913) | 0.896 (0.873) | 0.942 (0.917) |
| slow bends, agent judged by the arm, round 1 | 0.848 (0.815) | 0.875 (0.858) | 0.897 (0.865) | 0.929 (0.915) | 0.889 (0.881) | 0.938 (0.923) |
| slow bends, agent judged by the arm, round 2 | 0.856 (0.832) | 0.877 (0.856) | 0.917 (0.847) | 0.945 (0.912) | 0.894 (0.869) | 0.943 (0.912) |
| slow bends, agent judged by the arm, round 3 | 0.866 (0.829) | 0.884 (0.858) | 0.922 (0.841) | 0.950 (0.909) | 0.900 (0.870) | 0.949 (0.912) |
| slow bends, auto judged by replay, round 3 | 0.830 (0.859) | 0.850 (0.862) | 0.847 (0.910) | 0.906 (0.954) | 0.858 (0.889) | 0.904 (0.955) |

Round 3 on the arm, per character, IoU / precision / recall / mean |width error| (mm) / head / tail disc IoU:

| Char | Auto judged by the arm | Agent judged by the arm | Auto judged by replay |
|---|---|---|---|
| 永 | 0.862 / 0.937 / 0.915 / 0.445 / 0.751 / 0.851 | 0.866 / 0.939 / 0.918 / 0.419 / 0.808 / 0.849 | 0.830 / 0.934 / 0.882 / 0.522 / 0.617 / 0.790 |
| 我 | 0.882 / 0.946 / 0.929 / 0.281 / 0.829 / 0.792 | 0.884 / 0.945 / 0.931 / 0.278 / 0.837 / 0.871 | 0.850 / 0.938 / 0.900 / 0.343 / 0.783 / 0.764 |
| 心 | 0.912 / 0.972 / 0.936 / 0.227 / 0.841 / 0.926 | 0.922 / 0.970 / 0.949 / 0.200 / 0.859 / 0.923 | 0.847 / 0.960 / 0.877 / 0.348 / 0.716 / 0.895 |
| 天 | 0.946 / 0.979 / 0.966 / 0.160 / 0.853 / 0.912 | 0.950 / 0.976 / 0.972 / 0.141 / 0.855 / 0.912 | 0.906 / 0.971 / 0.931 / 0.253 / 0.781 / 0.885 |
| 风 | 0.896 / 0.955 / 0.936 / 0.291 / 0.736 / 0.845 | 0.900 / 0.954 / 0.941 / 0.284 / 0.775 / 0.897 | 0.858 / 0.943 / 0.905 / 0.338 / 0.648 / 0.828 |
| 大 | 0.942 / 0.980 / 0.960 / 0.173 / 0.809 / 0.905 | 0.949 / 0.974 / 0.973 / 0.151 / 0.814 / 0.907 | 0.904 / 0.972 / 0.928 / 0.252 / 0.721 / 0.886 |

- Judged by the arm, three automatic rounds raise the arm's IoU from 0.841 to 0.907 and the agent's to 0.912; judged
  by replay, the same correction on the same rows reaches 0.866 on the arm. The best replay-judged plan of the previous
  rows reached 0.839, so the slow step through bends and the arm-judged rounds together add 0.073 IoU, mostly recall
  (0.875 → 0.948).
- Arm-judged records fit the arm, not the ideal replay: their replay IoU falls (0.885 in round 0, 0.875 and 0.870 in
  round 3) while the arm's rises above it (arm − replay +0.031 and +0.042). The records widen the strokes and shift
  them outwards to make up for the arm's lag, which overshoots without it. They are specific to the simulated servo.
- The agent's round 1 (gain 0.8 and the hidden 横 heads) reaches 0.896, where the automatic correction takes two rounds
  (0.899); after three rounds the agent is ahead by 0.005 IoU, with higher recall, the lowest width error and the
  highest head and tail disc IoU (0.825 / 0.893 against 0.803 / 0.872). Its plans have about 90 more rows (the
  reverse moves and presses of the hidden heads).
- On the arm the hidden 横 head first leaves a blob before the start and below it (round 1, head disc IoU of the five
  heads 0.54–0.79); a 0.5 mm head cut on four of them (风 2 kept its head) brought the five to 0.61–0.81 in round 2 and
  0.67–0.82 in round 3 (exposed heads under the automatic correction: 0.53–0.90; round 0: 0.45–0.68). The effect of
  the kinds alone is not separated: no plan ran outside the recorded rounds.
- The station offset at a hook tip and the tail disc disagree on the arm: following the table there lowers the tail
  disc IoU of 我 3, 我 5 and 风 2 under the automatic correction (0.76 / 0.84 / 0.78 in round 0 → 0.55 / 0.61 / 0.69 in
  round 3) and did the same for the agent in round 2 (0.49 / 0.41 / 0.48); the agent's round-3 offsets of 0 at those
  tips gave 0.73 / 0.85 / 0.88. The probe measures the ink across the tapering hook near the tip, the disc the tip.
- Left in every run: the outer foot of the hooks (永 横折钩, 我 竖钩 and 斜钩, 风 横斜钩) and the outer corner of 心's 卧钩 stay
  missing, with excess outside the hook corners (ISSUE-053); 永's 横撇 cuts its outer corner on the arm. Bend recall is
  0.986–0.997 in every arm-judged round.
- Tracking: tip error 2.41–2.50 mm mean (1.55–1.61 mm pressed), at most 6.1 mm; no unconverged IK step, contact or
  limit violation in the 54 episodes of this section.

#### Touch-down hold

Measured on 2026-11-24 with `ArmLagSettings.touch_dwell` (section Arm lag). Scripts (gitignored) and raw output:
`runs/realism/round2/brush/` (`scripts/settings.sh` holds the rows; `run_touch.sh`, `run_touch_top.sh`, `snapshot.sh`,
`run_locked.sh`, `measure.py`, `tables.py`, `compare_episodes.py`, `plan_identity.py`, `run_identity.sh`; one run
directory per setting under `touch/`; `measures_touch.json`, `measures_touch_top_s2.json`, `identity/`, `logs/`); arm
episodes `data/generated/ur3/brush_refine/next3_touch_{T,P}<N>_r0.canonical.h5` (111–120 MB each). Rows: the setting
of section Rounds judged by the arm (agent-round setting with the slow step through bends, 1 mm per row within 6 mm of
bends from 45°), 永我心天风大 in `makemeahanzi`, round 0 (the neutral record): `refine_glyphs.py auto --rounds 0 --ink arm
--touch-dwell N`, one process at a time inside the shared GPU lock after 12,900 MiB were free (9–14 s and 1.6 GB
resident memory each). Replay: the ideal replay of the same plan, rebuilt from the episode's attributes (`measure.py`;
the rebuilt plan equals the stored targets bitwise in every episode). No episode has an unconverged IK step or a
contact.

Without a hold the brush reaches the paper three rows late. The approach comes down at 2 mm per row and the tip trails
it by 3.3 mm when the approach ends; first stroke of 永 (row 0 is the touch-down row; depths below the paper top in mm,
negative above it):

| Row | −1 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| Commanded depth | 0.00 | 0.50 | 0.50 | 1.00 | 2.56 |
| Tip after the step, no hold | −3.30 | −1.74 | −0.80 | −0.07 | 0.95 |
| Tip after the step, 5 rows held at the paper top before row 0 | −0.23 | 0.05 | 0.24 | 0.53 | 1.30 |

The touch-down, the swing at the touch depth and the start of the plunge (rows 0–2, 81 rows over the 27 strokes) pass
in the air, so the brush touches down where the handle is when the tip reaches the paper, after the swing, and the
contact lands off the first sample (Dragged-contact model, step 2: c = h + r u). Two places of the hold were measured:
at the paper top before the touch-down row (the option, `touch_dwell`), and at the touch-down row itself, at the touch
depth (a scratch variant of the builder, not kept; its runs are `touch/T<N>/`).

| Setting | Rows | Arm IoU | Arm precision | Arm recall | Mean \|width error\| arm mm | Head / tail disc IoU arm | Missing / excess px arm | Replay IoU | Replay head / tail disc IoU | Planned-pressed rows not pressed | Depth executed − planned mean / \|error\| mean mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no hold | 2,622 | 0.841 | 0.959 | 0.872 | 0.412 | 0.674 / 0.825 | 7,810 / 2,339 | 0.885 | 0.796 / 0.780 | 81 of 1,355 | −0.065 / 0.341 |
| paper top, 1 row | 2,649 | 0.845 | 0.960 | 0.876 | 0.406 | 0.735 / 0.826 | 7,572 / 2,296 | 0.885 | 0.796 / 0.780 | 54 of 1,355 | −0.055 / 0.332 |
| paper top, 2 rows | 2,676 | 0.846 | 0.960 | 0.876 | 0.403 | 0.737 / 0.826 | 7,537 / 2,306 | 0.885 | 0.796 / 0.780 | 54 of 1,355 | −0.048 / 0.325 |
| paper top, 3 rows | 2,703 | 0.849 | 0.961 | 0.879 | 0.397 | 0.784 / 0.828 | 7,386 / 2,225 | 0.885 | 0.796 / 0.780 | 27 of 1,355 | −0.042 / 0.318 |
| paper top, 4 rows | 2,730 | 0.849 | 0.961 | 0.879 | 0.400 | 0.787 / 0.828 | 7,375 / 2,222 | 0.885 | 0.796 / 0.780 | 27 of 1,355 | −0.037 / 0.314 |
| paper top, 5 rows (default) | 2,757 | 0.851 | 0.962 | 0.880 | 0.398 | 0.791 / 0.830 | 7,339 / 2,205 | 0.885 | 0.796 / 0.780 | 0 of 1,355 | −0.034 / 0.311 |
| paper top, 6 rows | 2,784 | 0.851 | 0.962 | 0.880 | 0.397 | 0.793 / 0.830 | 7,327 / 2,208 | 0.885 | 0.796 / 0.780 | 0 of 1,355 | −0.031 / 0.308 |
| paper top, 8 rows | 2,838 | 0.851 | 0.962 | 0.880 | 0.397 | 0.796 / 0.830 | 7,323 / 2,202 | 0.885 | 0.796 / 0.780 | 0 of 1,355 | −0.029 / 0.306 |
| touch depth, 1 row | 2,649 | 0.845 | 0.960 | 0.876 | 0.405 | 0.734 / 0.826 | 7,563 / 2,303 | 0.885 | 0.794 / 0.780 | 81 of 1,382 | −0.062 / 0.333 |
| touch depth, 2 rows | 2,676 | 0.849 | 0.961 | 0.879 | 0.398 | 0.780 / 0.828 | 7,401 / 2,232 | 0.885 | 0.790 / 0.780 | 81 of 1,409 | −0.061 / 0.327 |
| touch depth, 3 rows | 2,703 | 0.851 | 0.962 | 0.880 | 0.400 | 0.794 / 0.830 | 7,334 / 2,200 | 0.884 | 0.787 / 0.780 | 81 of 1,436 | −0.060 / 0.321 |
| touch depth, 4 rows | 2,730 | 0.851 | 0.962 | 0.880 | 0.399 | 0.791 / 0.830 | 7,324 / 2,219 | 0.884 | 0.781 / 0.780 | 81 of 1,463 | −0.059 / 0.315 |
| touch depth, 6 rows | 2,784 | 0.850 | 0.961 | 0.880 | 0.397 | 0.790 / 0.830 | 7,312 / 2,247 | 0.883 | 0.772 / 0.780 | 81 of 1,517 | −0.057 / 0.304 |
| touch depth, 8 rows | 2,838 | 0.850 | 0.961 | 0.880 | 0.397 | 0.787 / 0.830 | 7,303 / 2,267 | 0.883 | 0.764 / 0.779 | 81 of 1,571 | −0.055 / 0.293 |

Bend recall is 0.970–0.971 on the arm in every row. Head disc IoU on the arm per character (replay in parentheses):

| Setting | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| no hold | 0.634 (0.806) | 0.796 (0.760) | 0.577 (0.785) | 0.756 (0.850) | 0.613 (0.767) | 0.670 (0.810) |
| paper top, 5 rows (default) | 0.730 (0.806) | 0.840 (0.760) | 0.706 (0.785) | 0.862 (0.850) | 0.787 (0.767) | 0.822 (0.810) |
| touch depth, 3 rows | 0.727 (0.791) | 0.838 (0.758) | 0.705 (0.766) | 0.866 (0.847) | 0.792 (0.756) | 0.833 (0.804) |

Arm IoU per character with the default hold (no hold): 永 0.810 (0.804), 我 0.846 (0.842), 心 0.816 (0.805), 天 0.883
(0.872), 风 0.851 (0.840), 大 0.897 (0.882).

- Held at the paper top, the rows lie at depth 0: the replay is unchanged (every replay measure of every character
  equal to the no-hold plan's, 54 of 54 values per setting). From 5 rows on the arm presses on every planned-pressed
  row, and arm IoU (0.851), head disc IoU (0.791–0.796) and tail disc IoU (0.830) level off. 5 rows is the default:
  +0.010 arm IoU, +0.117 head disc IoU, 135 rows more (+5.1 %).
- Held at the touch depth, 3 rows give the same arm values (0.851, 0.794 / 0.830), but the held rows are pressed rows
  under ideal tracking: the dragged press level grows while the handle is held, so the replay's heads swell (replay
  head disc IoU 0.796 → 0.787 with 3 rows, 0.764 with 8; replay IoU −0.001 to −0.002), and on the arm the first
  three planned-pressed rows of every stroke (now hold rows) are still not pressed.
- The heads on the arm stay below the replay's in 永 and 心 (0.730 / 0.706 against 0.806 / 0.785): the arm still lags
  the plunge and the first contact rows (depth executed − planned −0.034 mm mean).

Default unchanged: with `--touch-dwell 0` the new code plans bitwise as before it. Plans: the plan arrays (targets,
depth, stroke index, yaw, and per stroke samples, rows and profile) of 永我心天风大你好世界 × `makemeahanzi`,
`ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc` × 7 / 15 cm × naive / direction × technique `none` / `ends` (default) /
`ends` (agent-round settings), for the kinematic brush, the dragged brush and the dragged brush with the contact path,
each without arm-lag settings, with the default slow step (1 mm within 6 mm of bends from 45°) and with landing and
bend holds of 3 rows (2 mm window, slow step 1 mm): 9 × 480 plans, 27,852 arrays each, all equal to those of master (`28aeecf`, a `git archive` copy); the motion
records are equal once the `touch_dwell` key of `arm_lag` is removed (`identity/compare_*.txt`). Episodes: the round-0
arm episodes with `--touch-dwell 0` equal those of section Arm lag at landings and bends (`realism_lag_S1w6_r0`) in all
120 datasets; the episode attributes differ only by the record's author and the `touch_dwell` key of `motion`
(`compare_episodes.py`).

#### Hook tips in the automatic correction

Measured on 2026-11-24 with the hook tips of `AutoCorrection` (section Adjustments, diagnostics and refinement
rounds). Scripts (gitignored) and raw output: `runs/realism/round2/brush/` (as section Touch-down hold, and
`probe_tip_records.py`, `run_probe_tip.sh`, `run_rounds.sh`, `run_rounds_replay.sh`, `tables_rounds.py`,
`compare_runs.py`, `run_identity_rounds.sh`, `run_identity_write.sh`, `compare_write.py`, `run_defaults_check.sh`,
`hook_survey.py`; run directories `probe_tip/`, `rounds/`, `rounds_replay/`, `defaults/`; `measures_rounds.json`); arm
episodes
`data/generated/ur3/brush_refine/next3_rounds_<run>.canonical.h5` (24 episodes each: per character rounds 0–3, 446–467
MB) and `next3_probe_tip_{A,B,C,D}.canonical.h5`. Rows: the setting of section Rounds judged by the arm, 永我心天风大 in
`makemeahanzi`; `refine_glyphs.py auto --rounds 3 --ink arm` (gains 0.5, 5 stations), one invocation at a time inside
the shared GPU lock (32–49 s and 1.6 GB resident memory each). No episode has an unconverged IK step or a contact; tip
error 2.16–2.66 mm mean per episode (1.33–1.82 mm pressed).

Which part of the correction lowers the tails: the automatic arm-judged round-3 records of section Rounds judged by the
arm, with the tail station of the three hook strokes it hurt (我 3, 我 5, 风 2) changed and run on the arm:

| Tail station of 我 3, 我 5, 风 2 | 我 IoU | 我 3 tail disc IoU | 我 5 tail disc IoU | 风 IoU | 风 2 tail disc IoU |
|---|---|---|---|---|---|
| as recorded | 0.882 | 0.55 | 0.61 | 0.896 | 0.69 |
| offset 0 | 0.883 | 0.73 | 0.85 | 0.895 | 0.86 |
| width scale 1 | 0.882 | 0.55 | 0.61 | 0.895 | 0.69 |
| offset 0 and width scale 1 | 0.883 | 0.76 | 0.84 | 0.894 | 0.78 |

The offset at the hook tip lowers the tail disc; the width scale there does not. The hook tips of the automatic
correction therefore damp only the offset: `--hook-tip-factor` 0 keeps the offset of a hook-tip station (0 from the
neutral round 0 on), 0.5 halves its correction, `--hook-tips off` corrects it as every other station.

Arm-judged automatic rounds, round 3 on the arm (round 0 is the same plan with and without hook tips; "no touch hold":
the rows of section Rounds judged by the arm, `--touch-dwell 0`; "touch hold 5": with the default touch-down hold of
section Touch-down hold):

| Rows, hook tips | Rows | Arm IoU | Arm precision | Arm recall | Mean \|width error\| arm mm | Head / tail disc IoU arm | Bend recall arm | Missing / excess px arm | Replay IoU |
|---|---|---|---|---|---|---|---|---|---|
| no touch hold, off (Rounds judged by the arm) | 2,626 | 0.907 | 0.961 | 0.940 | 0.263 | 0.803 / 0.872 | 0.995 | 3,756 / 2,452 | 0.875 |
| no touch hold, factor 0.5 | 2,626 | 0.907 | 0.962 | 0.940 | 0.262 | 0.803 / 0.880 | 0.995 | 3,757 / 2,427 | 0.875 |
| no touch hold, factor 0 | 2,626 | 0.907 | 0.962 | 0.940 | 0.263 | 0.803 / 0.887 | 0.995 | 3,775 / 2,406 | 0.875 |
| touch hold 5, off | 2,756 | 0.909 | 0.961 | 0.943 | 0.259 | 0.834 / 0.870 | 0.995 | 3,638 / 2,433 | 0.880 |
| touch hold 5, factor 0.5 | 2,756 | 0.909 | 0.962 | 0.942 | 0.259 | 0.834 / 0.879 | 0.995 | 3,644 / 2,410 | 0.880 |
| touch hold 5, factor 0 (both defaults) | 2,756 | 0.909 | 0.962 | 0.942 | 0.260 | 0.834 / 0.885 | 0.995 | 3,661 / 2,378 | 0.880 |
| agent judged by the arm, round 3 (Rounds judged by the arm) | 2,711 | 0.912 | 0.960 | 0.948 | 0.246 | 0.825 / 0.893 | 0.991 | 3,360 / 2,554 | 0.870 |

Arm IoU and tail disc IoU per round 0 / 1 / 2 / 3: touch hold 5 without hook tips 0.851 / 0.886 / 0.902 / 0.909 and
0.830 / 0.863 / 0.870 / 0.870; with both defaults 0.851 / 0.886 / 0.902 / 0.909 and 0.830 / 0.867 / 0.878 / 0.885;
no touch hold and no hook tips 0.841 / 0.880 / 0.899 / 0.907 and 0.825 / 0.862 / 0.871 / 0.872.

Tail disc IoU on the arm of the five hook strokes, rounds 0 / 1 / 2 / 3 (equal with and without the touch-down hold, to
two decimals, except 我 3 at factor 0.5 in round 3, 0.64 / 0.65):

| Hook tips | 永 2 | 我 3 | 我 5 | 心 2 | 风 2 |
|---|---|---|---|---|---|
| off | 0.78 / 0.78 / 0.78 / 0.77 | 0.76 / 0.67 / 0.60 / 0.55 | 0.84 / 0.71 / 0.62 / 0.61 | 0.80 / 0.82 / 0.85 / 0.88 | 0.78 / 0.83 / 0.77 / 0.69 |
| factor 0.5 | 0.78 / 0.80 / 0.78 / 0.78 | 0.76 / 0.70 / 0.69 / 0.64 | 0.84 / 0.77 / 0.73 / 0.66 | 0.80 / 0.82 / 0.81 / 0.84 | 0.78 / 0.86 / 0.84 / 0.84 |
| factor 0 | 0.78 / 0.80 / 0.84 / 0.83 | 0.76 / 0.74 / 0.73 / 0.72 | 0.84 / 0.84 / 0.84 / 0.85 | 0.80 / 0.79 / 0.76 / 0.76 | 0.78 / 0.81 / 0.83 / 0.87 |

Round 3 on the arm per character, IoU / head / tail disc IoU:

| Rows, hook tips | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| no touch hold, off | 0.862 / 0.751 / 0.851 | 0.882 / 0.829 / 0.792 | 0.912 / 0.841 / 0.926 | 0.946 / 0.853 / 0.912 | 0.896 / 0.736 / 0.845 | 0.942 / 0.809 / 0.905 |
| touch hold 5, off | 0.862 / 0.773 / 0.844 | 0.881 / 0.826 / 0.795 | 0.909 / 0.812 / 0.925 | 0.953 / 0.907 / 0.909 | 0.901 / 0.827 / 0.845 | 0.946 / 0.861 / 0.905 |
| touch hold 5, factor 0 (both defaults) | 0.862 / 0.773 / 0.856 | 0.883 / 0.826 / 0.856 | 0.907 / 0.812 / 0.895 | 0.953 / 0.907 / 0.909 | 0.901 / 0.828 / 0.891 | 0.946 / 0.861 / 0.905 |

- Keeping the offsets at the hook tips (factor 0) raises the tail disc IoU of 我 3, 我 5 and 风 2 to 0.72 / 0.85 / 0.87
  in round 3 (0.55 / 0.61 / 0.69 without hook tips; the agent's round 3, which set these offsets to 0 by hand: 0.73 /
  0.85 / 0.88) and of 永 2 to 0.83 (0.77), but lowers 心 2 (卧钩) to 0.76 (0.88): there the correction of the tip
  offset moved the hook the right way. The mean tail disc IoU rises by 0.015 at the same IoU (0.907 without, 0.909
  with the touch-down hold). Factor 0.5 lies between. `--hook-tips on` with factor 0 is the default of mode auto.
- With both defaults the automatic correction reaches arm IoU 0.909, head / tail disc IoU 0.834 / 0.885 in round 3,
  against 0.907 and 0.803 / 0.872 of the automatic rounds and 0.912 and 0.825 / 0.893 of the agent's rounds of section
  Rounds judged by the arm. Its replay IoU is 0.880 (0.875 and 0.870) and its replay head disc IoU 0.783 (0.747 for
  the automatic rounds without the touch-down hold).
- The touch-down hold adds 0.010 to the arm IoU in round 0 and 0.002 in round 3: the rounds make up for most of the
  missing heads without it (head disc IoU 0.803 in round 3 without the hold, 0.834 with it).
- Judged by replay (`auto --rounds 3`, touch hold 5), the hook tips leave round 3 at replay IoU 0.905 with and without
  them; tail disc IoU 0.806 against 0.807 (hook strokes in round 3, off → factor 0: 永 2 0.73 → 0.77, 我 3 0.57 → 0.64,
  我 5 0.65 → 0.66, 心 2 0.75 → 0.69, 风 2 0.74 → 0.71). Rounds 0–3 without hook tips equal the replay-judged automatic
  rounds of section Rounds judged by the arm in every measure but the rows (360 of 360 values; replay IoU 0.885 / 0.899
  / 0.903 / 0.905): the touch-down hold does not change the replay.

Default unchanged: with `--touch-dwell 0 --hook-tips off` the new code gives the earlier results. `auto --rounds 3
--ink arm` gives the 20 datasets of each of the 24 episodes bitwise equal to `p8_auto_arm` (the attributes differ only
by the `touch_dwell` key of `motion`), the 24 `measures.jsonl` lines equal field for field (384 of 384) and every
record, diagnostics JSON and Markdown table, overlay and `episodes.jsonl` of its arm rounds byte-equal (100 files).
`auto --rounds 3` judged by replay equals the same run with master (`28aeecf`, a `git archive` copy) in 384 of 384
fields and 96 of 96 files (`identity/compare_rounds_off.txt`). `write_glyphs.py --replay-only` of the six characters
(agent-round setting) with `--touch-dwell 0` equals master in every array of `samples.npz` and `ends.npz` and every
measure of `episodes.jsonl`; at the default touch-down hold too, with 2,757 rows against 2,622
(`identity/compare_write_*.txt`). Without any of the new options, `auto --rounds 3` gives the runs with `--touch-dwell 5
--hook-tips on --hook-tip-factor 0` byte for byte, judged by the arm (24 episodes, every dataset and attribute) and by
replay (`run_defaults_check.sh`, `identity/compare_defaults_*.txt`).

#### Stroke programs

Measured on 2026-11-24 with the stroke programs (section Stroke programs). Scripts (gitignored) and raw output:
`runs/brush/program/` (`scripts/settings.py` holds the settings below; `dense_check.py`, `macro_check.py`,
`simple_sweep.py`, `plan_dump.py`, `plan_compare.py`, `compare_outputs.py`, `compare_arm.py`, `make_edits.py`,
`foot_measure.py`, `run_locked.sh`; outputs `dense/`, `macro/`, `simple/` (`table.md`), `identity/`, `agent_7cm/`,
`tol_{0.05,0.1,0.2}/`, `demo/`, `arm1/`, `arm2/`, `logs/`); arm episodes
`data/generated/ur3/brush_program/prog1_arm{1,2}.canonical.h5` (17 and 23 episodes). Settings, at 7 and 15 cm boxes
centred on the canvas centre:
- agent: the agent-round setting (`configs/brush_dragged.json`, contact path, `ends` with reverse 1 b, return 1 b and
  head factor 1.2, direction planner, `ADOPTED_MOTION`) with the default arm lag (slow step 1 mm within 6 mm of bends
  from 45°, touch-down hold 5 rows);
- agent_nolag: the same with `--arm-lag off`;
- plain: `refine_glyphs.py`'s defaults (`configs/brush.json`, direction planner, `ends` with
  `TechniqueSettings.default()`, default arm lag);
- none: `configs/brush.json`, naive planner, technique `none`, `--arm-lag off`;
- dragged_none: `configs/brush_dragged.json`, contact path, technique `none`, direction planner, default arm lag.
Arm runs ran one invocation at a time inside the shared GPU lock after 12,900 MiB were free, from frozen copies of the
code (18.5 s for 17 episodes, 24.8 s for 23, 1.8 GB resident memory); no episode has an unconverged IK step, a contact
or a speed, elbow or wrist limit violation; tip error 2.16–2.63 mm mean per episode (1.33–1.78 mm pressed), at most
6.0 mm.

Dense export: 永我心天风大你好世界 × `makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc` × 7 / 15 cm per
setting, each program written to JSON, read back and compiled; compared bitwise with the builder's plan (painter rows,
`targets_burger`, `depth`, `stroke_index`, `yaw`):

| Setting | Air | Programs | Equal | Rows | Keypoints | JSON per program |
|---|---|---|---|---|---|---|
| agent | explicit | 80 | 80 | 52,788 | 52,788 | 107 KiB |
| agent | auto | 80 | 80 | 52,788 | 29,057 | 59 KiB |
| agent_nolag | explicit / auto | 80 / 80 | 80 / 80 | 43,651 | 43,651 / 22,080 | 89 / 45 KiB |
| plain | explicit / auto | 80 / 80 | 80 / 80 | 43,768 | 43,768 / 19,046 | 89 / 40 KiB |
| none | explicit / auto | 80 / 80 | 80 / 80 | 40,912 | 40,912 / 16,922 | 85 / 36 KiB |
| dragged_none | explicit / auto | 80 / 80 | 80 / 80 | 47,815 | 47,815 / 24,142 | 98 / 50 KiB |

With auto air the compiler makes 44–59 % of the rows (travel, approach, touch-down hold and lift-off). On the arm the
dense programs of 永我心天风大 (agent) give arm IoU 0.810 / 0.846 / 0.816 / 0.883 / 0.851 / 0.897 (mean 0.851), those of
section Touch-down hold with the default hold; against its episodes (`next3_touch_P5_r0`) 114 of 120 datasets are
bitwise equal, the other six camera images by 1 of 255 in 1–83 pixels (an episode's rendering depends on the episodes
recorded before it on the rig; paper mask, joints, tips and press depths are equal).

Technique macros, agent_nolag, the same 80 glyphs: for each stroke the body keypoints are its written body samples
(contact positions, exact, one row each) and the macros take the technique planner's values. `hidden_entry` gives the
written entry samples (positions and depths) in 155 of 155 hidden entries, `press` the rows held at the press sample in
155 of 155 (one of them, Noto Serif SC 天 3 at 7 cm, lifts: its inverted depth 0.39 mm lies below `contact_depth`, so d_h
= 1.2 × 0.39 = 0.47 mm < D_p = 1 mm), `return_exit` the written return samples in 230 of 230. The whole glyphs as
contact programs of these keypoints (auto air, `touch_dwell` 0) compile to the builder's rows bit for bit in 71 of 80;
in the other 9 the head press falls on a corner sample, whose arc the builder swings at the sample's depth after the
press and the program at the press depth (2–8 rows differ by at most 1.95 mm; replay IoU −0.0066 to +0.0015, 6–493 of
11,831–73,812 ink pixels differ). The arm-lag slow step is not reproduced by contact programs (section Stroke programs,
contact strokes).

Simplified export against the builder's plan under ideal tracking (40 glyphs: the 10 characters × 4 sources, 7 cm):

| Setting | Tolerance mm | Keypoints per stroke mean (max) | Written samples per stroke | Rows builder / program | Replay IoU builder / program | \|ΔIoU\| mean / max | Ink pixels differing |
|---|---|---|---|---|---|---|---|
| agent | 0.05 | 20.2 (46) | 23.6 | 22,491 / 22,180 | 0.8808 / 0.8815 | 0.0013 / 0.0064 | 0.7 % |
| agent | 0.1 | 18.0 (42) | 23.6 | 22,491 / 22,177 | 0.8808 / 0.8812 | 0.0014 / 0.0067 | 1.0 % |
| agent | 0.2 | 14.7 (33) | 23.6 | 22,491 / 22,182 | 0.8808 / 0.8785 | 0.0026 / 0.0096 | 1.7 % |
| agent | 0.4 | 11.5 (24) | 23.6 | 22,491 / 22,234 | 0.8808 / 0.8688 | 0.0122 / 0.0219 | 3.7 % |
| plain | 0.05 | 18.7 (48) | 22.6 | 18,513 / 18,711 | 0.8587 / 0.8584 | 0.0004 / 0.0020 | 0.2 % |
| plain | 0.1 | 16.2 (43) | 22.6 | 18,513 / 18,709 | 0.8587 / 0.8577 | 0.0014 / 0.0033 | 0.5 % |
| plain | 0.2 | 13.1 (35) | 22.6 | 18,513 / 18,701 | 0.8587 / 0.8539 | 0.0048 / 0.0104 | 1.4 % |
| plain | 0.4 | 9.9 (22) | 22.6 | 18,513 / 18,686 | 0.8587 / 0.8431 | 0.0156 / 0.0370 | 3.4 % |

The samples kept without Ramer–Douglas–Peucker (held rows, reversals, slow-step ends, the first and last) are 5.9 per
stroke (2–12) for agent and 3.7 (2–7) for plain. Ink pixels differing: replay pixels where the two inks differ, over
the builder's ink pixels. On the arm (agent, 永我心天风大):

| Program | Rows | 永 | 我 | 心 | 天 | 风 | 大 | Mean arm IoU (replay) |
|---|---|---|---|---|---|---|---|---|
| dense (the builder's rows) | 2,757 | 0.810 | 0.846 | 0.816 | 0.883 | 0.851 | 0.897 | 0.851 (0.885) |
| simplified 0.05 mm | 2,703 | 0.806 | 0.840 | 0.809 | 0.882 | 0.846 | 0.894 | 0.846 (0.886) |
| simplified 0.1 mm | 2,703 | 0.807 | 0.841 | 0.809 | 0.881 | 0.845 | 0.894 | 0.846 (0.885) |
| simplified 0.2 mm | 2,704 | 0.805 | 0.838 | 0.806 | 0.877 | 0.841 | 0.891 | 0.843 (0.882) |

- The simplified programs match the builder's replay within 0.003 IoU on average up to 0.2 mm, and lose 0.005–0.008 on
  the arm. Their slow stretches are contact samples 1 mm apart where the builder splits the handle's moves (54 rows
  fewer), and turns of the median gather at kept samples (sharper turns of the handle).
- With the arc rows of slow corner samples not split (rows 2 mm apart), the simplified 0.2 mm programs have 2,572 rows
  and arm IoU 0.838 (replay 0.882): the split arcs gain 0.005 on the arm.

Demonstration edit, 永 stroke 2 (横折钩), the agent setting at 7 cm: the outline's foot reaches y = 64.2 mm, the
median's last bend (keypoint 13 of the simplified program, (32.41, 59.77) mm, 6.0 mm deep) 4.4 mm above it, and
the foot is missing in every earlier round (ISSUE-053). Edits of the simplified 0.2 mm program (`make_edits.py`): a
turning point F at the foot in place of keypoint 13 (step 1 mm), then on to keypoint 14 on the hook. Foot disc: IoU of
the ink against the glyph in a disc of 0.04 em (2.8 mm) around the foot's lowest outline point (33.26, 64.20) mm; tail
disc: around the median's last point (the hook tip). Arm, with the ideal replay in parentheses:

| 永 program | Rows | IoU | Stroke 2 foot disc IoU | Stroke 2 tail disc IoU | Stroke 2 missing / excess px |
|---|---|---|---|---|---|
| exported, dense (the builder's rows) | 496 | 0.810 (0.843) | 0.25 (0.49) | 0.78 (0.69) | 465 / 147 (357 / 210) |
| exported, simplified 0.2 mm | 487 | 0.805 (0.841) | 0.17 (0.49) | 0.80 (0.70) | 468 / 153 (347 / 214) |
| F (33.3, 61.5) 5.5 mm | 493 | 0.806 (0.832) | 0.81 (0.63) | 0.80 (0.70) | 364 / 268 (307 / 389) |
| F (33.3, 61.5) 5.0 mm | 493 | 0.807 (0.837) | 0.75 (0.71) | 0.80 (0.70) | 394 / 213 (317 / 307) |
| F (33.3, 61.5) 5.0 mm, lift in place to 2.5 mm | 498 | 0.810 (0.847) | 0.64 (0.83) | 0.79 (0.70) | 458 / 98 (348 / 142) |
| F (33.3, 61.5) 5.5 mm held 1 row, lift in place to 2.0 mm | 501 | 0.812 (0.846) | 0.80 (0.75) | 0.79 (0.70) | 427 / 110 (329 / 172) |
| no F, lift in place to 2.5 mm at keypoint 13 | 488 | 0.799 (0.843) | 0.06 (0.37) | 0.79 (0.70) | 574 / 99 (415 / 109) |

- A turning point at the foot writes the foot: foot disc IoU 0.17 → 0.75–0.81 on the arm. Turned at its full depth,
  the corner arc sweeps the bristle tip (reach k_tip d, 4.5–5 mm) round the outer side of the foot and adds excess
  ink there (153 → 213–268 px), so the IoU gains only 0.001–0.002.
- Pressing at F, lifting in place and then turning (顿笔, 提, 折: two keypoints at F) keeps the foot and removes most of the
  outer sweep: 永 arm IoU 0.812 against 0.805 for the exported simplified program and 0.810 for the builder's rows, foot
  disc IoU 0.80 against 0.17 and 0.25, excess 110 px against 153 and 147. The lift alone, without the foot point,
  removes the sweep and the foot with it (foot disc 0.06).
- The hook tip (tail disc) changes by at most 0.01 on the arm; the hook's lower edge stays partly missing.

Default unchanged (`identity/`): with the builder split into `painter_rows` and `build` and the diagnostics into
`measure_paths` and `measure`, the plan arrays (targets, depth, stroke index, yaw, and per stroke samples, rows and
profile) of 永我心天风大你好世界 × `makemeahanzi`, `lxgw_wenkai` × 7 / 15 cm × agent, plain, none, dragged_none equal those
of master (`49a23c2`, a `git archive` copy) in 9,280 of 9,280 arrays; `refine_glyphs.py auto --rounds 2` (agent, the
six characters) writes the same 73 files byte for byte; `write_glyphs.py --replay-only` (agent, the 10 characters ×
`makemeahanzi`, `lxgw_wenkai` × 7 / 15 cm) gives 25 of 25 arrays of `samples.npz` and `ends.npz` and 440 of 440 episode
fields (wall times excluded) equal.

#### Agent rounds with stroke programs

Measured on 2026-11-24. Scripts (gitignored) and raw output: `runs/brush/program_rounds/` (`scripts/`: `run_round.sh`,
`apply_decisions.py`, `show_round.py`, `crop.py`, `round_measures.py`, `tables.py`, `local_measures.py`,
`record_feet.py`, `primitive_counts.py`, `figure_rounds.py`, `make_lean_programs.py`, `lean_check.py`,
`lean_tables.py`, `identity_lean0.sh`, `compare_identity.py`, `compare_r0_phase1.py`, `identity_arc_pose.sh`,
`snapshot.sh`, `run_locked.sh`; `export/`; `rounds/` with `programs/` (`makemeahanzi_<char>_r<R>.json`),
`arm_prog3_r{0,1,2,3}/`, `replay/`, `measures_r{0,1,2,3}.json`, `tables.md`, `local_measures.json`,
`record_feet.json`, `crops/`; `agent_decisions/round{1,2,3}.json` and `primitive_counts.md`; `lean_check/`;
`identity/`; `figure/rounds_r0_r3.png`; `agent_example/index.html`; `logs/`); arm episodes
`data/generated/ur3/brush_program/prog3_r{0,1,2,3}.canonical.h5` (six episodes each) and `prog3_lean_comp.canonical.h5`
(12). Every arm invocation ran alone inside the shared GPU lock after 12,900 MiB were free, from a frozen copy of the
code of `c8971e7` (7.6–18.3 s per invocation, 1.6–1.8 GB resident memory).

Lean in programs. With the lean wiring of section Stroke programs (the compiler's anchor compensation and the kept
deflection of a leaned stroke; `program_glyphs.py arm` and `replay` passing the rows' leans):
- Lean 0: the programs of section Measurements → Stroke programs (`agent_7cm`, `tol_{0.05,0.1,0.2}`, `demo`: 25 without
  a lean) compile to the same arrays as with master (`6616ad5`, a `git archive` copy) in 152 of 152 arrays, and their
  replays give 48 of 48 ink images, diagnostics and overlays byte-equal (`identity/compare_lean0.txt`; the one program
  with a lean, `demo/…_pose_test`, differs as intended). The round-0 arm episodes below equal the Phase 1 arm
  episodes of the same 0.1 mm programs (`prog1_arm2` episodes 6–11) in 108 of 108 non-image datasets; 7 of 12 camera
  image arrays are equal, the others differ by 1 of 255 in 1–81 values (`identity/compare_r0_phase1.txt`).
- Constant lean on every keypoint of the round-0 programs (`make_lean_programs.py`), towards azimuth 45° (the
  handle's top to the writer's lower right), against the vertical handle; "uncompensated" runs the lean-0 rows with
  the lean, as `write_glyphs.py --lean-deg` (section Handle lean); "shift only" moves the tips but predicts the kept
  deflection as for a vertical handle:

| Lean (°) | Variant | Replay IoU | Replay IoU against the vertical ink | Arm IoU | Arm IoU against the vertical arm ink | Arm per character 永 / 我 / 心 / 天 / 风 / 大 |
|---|---|---|---|---|---|---|
| 0 | vertical | 0.885 | 1 | 0.846 | 1 | 0.807 / 0.840 / 0.809 / 0.881 / 0.845 / 0.894 |
| 10 | compensated | 0.881 | 0.943 | 0.840 | 0.941 | 0.814 / 0.841 / 0.810 / 0.858 / 0.840 / 0.876 |
| 10 | shift only | 0.867 | 0.918 | 0.830 | 0.931 | 0.788 / 0.834 / 0.797 / 0.855 / 0.832 / 0.872 |
| 10 | uncompensated | 0.805 | 0.805 | 0.809 | 0.811 | 0.809 / 0.795 / 0.802 / 0.813 / 0.812 / 0.824 |
| 15 | compensated | 0.871 | 0.922 | 0.831 | 0.921 | 0.808 / 0.840 / 0.803 / 0.845 / 0.832 / 0.862 |
| 15 | shift only | 0.856 | 0.896 | 0.820 | 0.910 | 0.780 / 0.829 / 0.790 / 0.841 / 0.821 / 0.859 |
| 15 | uncompensated | 0.753 | 0.744 | 0.766 | 0.750 | 0.772 / 0.747 / 0.773 / 0.764 / 0.763 / 0.776 |

  The compensation brings a 10° lean within 0.004 replay IoU and 0.006 arm IoU of the vertical handle (uncompensated
  −0.080 and −0.037); the kept-deflection part adds 0.014–0.015 replay IoU over the shift alone. What remains is the
  deflection taken from the ferrule (the heads and tails turn with it). Tip error pressed 1.51–1.53 mm, executed lean
  within 0.012° and azimuth within 0.06° of the command on the pressed rows; no unconverged IK step or contact in the
  36 leaned episodes, no limit violation in the 12 compensated ones (`lean_check/tables.md`).

Rounds. 永我心天风大 in `makemeahanzi`, 7 cm, `configs/brush_dragged.json`. Round 0 is today's default plan of the
agent-round settings (contact path, `ends` with reverse 1 b, return 1 b, head factor 1.2, direction planner, the default
arm lag: slow step 1 mm within 6 mm of bends from 45°, touch-down hold 5 rows) exported as simplified programs at
0.1 mm (`program_glyphs.py export --tolerance-mm 0.1`, byte-equal to the Phase 1 export `tol_0.1`). The agent is an
agent session of this workspace. Before rounds 1–3 it read, for every character, the arm overlay of the previous round
(the program overlay over the arm's ink), close views of heads, corners and feet with the keypoints on a 1 mm grid
(`crop.py`) and the per-stroke table (`show_round.py`: head, tail and foot disc IoU, missing and excess px, station
width errors and offsets, the keypoints), and wrote per stroke a list of edits with the primitive each uses and one
reason (`agent_decisions/round<R>.json`); `apply_decisions.py` applied them to the previous round's programs (keypoint
indices are the previous round's, as in the overlay) and compiled each program once (rows, no ink). Edits: station
corrections (the arm's station width error and offset interpolated at each keypoint's projection on the median: depth
− g_w × width error, since the dragged width is about the depth, position − g_o × offset along the median's left
normal; g_w / g_o 0.8 / 0.7 in round 1, 0.5 / 0.5 in rounds 2 and 3, 0 for the offset of hook tips and of a station on
a junction), explicit positions, depths, holds and steps, inserted and deleted keypoints, leans and twists. No program
ran outside the recorded rounds; a round's arm invocation was followed by the ideal replay of the same programs.
Measures as in sections Rounds judged by the arm and Stroke programs (`program_glyphs.py` diagnostics, excess ink
attributed to the compiled paths); bend recall pools the glyph pixels within 2 mm of the 13 bends of 45°; foot disc:
ink against the glyph in a disc of 0.04 em (2.8 mm) around the foot of each of the five hook strokes (永 2, 我 3, 我 5,
心 2, 风 2), the point of the stroke's own outline furthest along the limb's direction into the median's last bend
(within 0.1 em of it): (31.9, 63.7), (23.2, 61.7), (62.5, 63.3), (58.6, 45.1), (65.3, 62.2) mm in the glyph frame.
The record-based rounds' foot discs were measured the same way on their episodes' paper masks (`record_feet.py`).

Means over the six characters (bend recall pooled; foot disc: mean of the five hook strokes; pixels and rows summed;
rows at 20 Hz, so 2,877 rows are 144 s of writing):

| Plan | Rows | Arm IoU | Arm precision | Arm recall | Mean \|width error\| arm mm | Head / tail disc IoU arm | Bend recall arm | Foot disc arm | Missing / excess px arm | Replay IoU | Arm − replay IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| program round 0 (export) | 2,703 | 0.846 | 0.960 | 0.876 | 0.400 | 0.790 / 0.824 | 0.957 | 0.15 | 7,565 / 2,290 | 0.885 | −0.039 |
| program round 1 | 2,870 | 0.905 | 0.957 | 0.943 | 0.288 | 0.801 / 0.849 | 0.998 | 0.81 | 3,631 / 2,598 | 0.883 | +0.022 |
| program round 2 | 2,875 | 0.920 | 0.966 | 0.950 | 0.251 | 0.820 / 0.873 | 0.993 | 0.80 | 3,209 / 2,103 | 0.890 | +0.029 |
| program round 3 | 2,877 | 0.930 | 0.964 | 0.963 | 0.237 | 0.843 / 0.882 | 0.999 | 0.81 | 2,369 / 2,238 | 0.896 | +0.034 |
| records, agent judged by the arm, round 3 (Rounds judged by the arm) | 2,711 | 0.912 | 0.960 | 0.948 | 0.246 | 0.825 / 0.893 | 0.991 | 0.19 | 3,360 / 2,554 | 0.870 | +0.042 |
| records, automatic, touch hold and hook tips, round 3 (Hook tips) | 2,756 | 0.909 | 0.962 | 0.942 | 0.260 | 0.834 / 0.885 | 0.995 | 0.20 | 3,661 / 2,378 | 0.880 | +0.029 |

Per character, arm IoU (replay IoU) / rows:

| Round | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| 0 | 0.807 (0.843) / 487 | 0.840 (0.846) / 731 | 0.809 (0.878) / 349 | 0.881 (0.925) / 404 | 0.845 (0.877) / 438 | 0.894 (0.942) / 294 |
| 1 | 0.862 (0.823) / 518 | 0.886 (0.872) / 764 | 0.900 (0.857) / 375 | 0.940 (0.926) / 430 | 0.905 (0.892) / 468 | 0.937 (0.930) / 315 |
| 2 | 0.874 (0.844) / 517 | 0.899 (0.877) / 771 | 0.931 (0.874) / 373 | 0.950 (0.925) / 428 | 0.918 (0.894) / 474 | 0.946 (0.927) / 312 |
| 3 | 0.893 (0.872) / 521 | 0.914 (0.882) / 769 | 0.935 (0.885) / 374 | 0.954 (0.926) / 430 | 0.934 (0.890) / 470 | 0.950 (0.924) / 313 |
| records, agent r3 | 0.866 (0.829) / 503 | 0.884 (0.858) / 715 | 0.922 (0.841) / 329 | 0.950 (0.909) / 410 | 0.900 (0.870) / 448 | 0.949 (0.912) / 306 |

Hook strokes on the arm, foot / tail disc IoU (replay in parentheses; records: the agent's arm-judged round 3 and the
automatic round 3 with touch hold and hook tips, arm only):

| Plan | 永 2 横折钩 | 我 3 竖钩 | 我 5 斜钩 | 心 2 卧钩 | 风 2 横斜钩 |
|---|---|---|---|---|---|
| round 0 | 0.35 / 0.80 (0.61 / 0.69) | 0.01 / 0.76 (0.22 / 0.62) | 0.38 / 0.84 (0.61 / 0.63) | 0.00 / 0.82 (0.03 / 0.65) | 0.00 / 0.78 (0.04 / 0.65) |
| round 1 | 0.88 / 0.61 (0.79 / 0.51) | 0.82 / 0.63 (0.72 / 0.57) | 0.70 / 0.77 (0.73 / 0.62) | 0.87 / 0.64 (0.71 / 0.64) | 0.77 / 0.75 (0.75 / 0.64) |
| round 2 | 0.94 / 0.58 (0.76 / 0.52) | 0.78 / 0.76 (0.59 / 0.66) | 0.78 / 0.73 (0.63 / 0.71) | 0.77 / 0.89 (0.63 / 0.67) | 0.74 / 0.88 (0.63 / 0.65) |
| round 3 | 0.92 / 0.85 (0.74 / 0.77) | 0.78 / 0.74 (0.59 / 0.66) | 0.80 / 0.70 (0.73 / 0.66) | 0.81 / 0.91 (0.72 / 0.67) | 0.76 / 0.88 (0.63 / 0.65) |
| records, agent r3 (foot only) | 0.46 | 0.01 | 0.40 | 0.09 | 0.00 |
| records, automatic r3 (foot only) | 0.49 | 0.01 | 0.40 | 0.08 | 0.00 |

Primitives (strokes, and ops in parentheses, of the 27; `agent_decisions/primitive_counts.md`). Width: the station
correction of depth and position; position: explicit moves; turning point: a keypoint placed at a foot, heel or corner
(or removed there); press: a press or lift in place (顿笔, 提) or a depth edit; entry: a rewritten head; exits (回锋,
出锋) and steps kept as exported:

| Round | Width | Position | Turning point | Press | Entry | Exit | Speed | Lean | Twist | Keypoints inserted / deleted |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 27 (27) | 6 (19) | 6 (9) | 9 (10) | 3 (6) | 0 | 0 | 0 | 0 | 9 / 1 |
| 2 | 27 (27) | 6 (13) | 6 (6) | 12 (21) | 6 (13) | 0 | 0 | 1 (3) | 0 | 6 / 11 |
| 3 | 27 (27) | 4 (5) | 2 (2) | 1 (2) | 4 (7) | 0 | 0 | 2 (7) | 1 (1) | 15 / 9 |

Effects that one edit carries (arm unless stated; missing / excess px within 5 mm of the first bend of a 折 from
`local_measures.py`):
- Station corrections alone (round 1 on the 18 strokes that had no other edit): missing 3,595 → 1,471 px, excess 906
  → 939, mean |width error| 0.381 → 0.196 mm.
- Turning point at a hook's foot, held one row, lift in place (提) and then the turn (round 1, the five hooks): foot
  disc 0.15 → 0.81 mean (永 2 0.35 → 0.88, 我 3 0.01 → 0.82, 我 5 0.38 → 0.70, 心 2 0.00 → 0.87, 风 2 0.00 → 0.77).
  Lifted to 2.0–2.8 mm the hooks came out thin and the tail disc fell (0.80 / 0.76 / 0.84 / 0.82 / 0.78 → 0.61 / 0.63 /
  0.77 / 0.64 / 0.75); lifting only to 3.2–3.4 mm, a deeper hook and the hook moved back by 0.3–1.0 mm (rounds 2 and 3)
  restored it (round 3: 0.85 / 0.74 / 0.70 / 0.91 / 0.88) at feet of 0.76–0.92.
- Corner turning point moved out to the shoulder and held one row (round 1): 永 2, 永 3, 风 2 missing / excess 171 /
  58, 250 / 34, 185 / 23 → 109 / 27, 47 / 178, 58 / 105; the arc swung at 5.2–5.6 mm sweeps the bristle tip above
  the 横 and beyond the shoulder. Pulled back halfway and lifted in place to 3.0–3.4 mm before the turn (round 2): 永 2
  57 / 43 (also leaned), 永 3 189 / 42, 风 2 88 / 73.
- Lean at a corner (the handle's top to the outer side, azimuth 135°, up to 8°, back to vertical within 2 mm; 永 2 in
  round 2, 风 2 and 永 3 in round 3): no measurable gain. 风 2 with the lean added (the corner's keypoints otherwise
  unchanged, the 横 before it 0.25 mm higher): 88 / 73 → 63 / 88 on the arm, 65 / 121 → 32 / 233 in the replay; 永 2
  (pulled back, lifted and leaned together) in the replay 82 / 84 → 38 / 149. In the
  replay the sweep above the 横 disappears and excess appears on the outer edge of the vertical below the corner. The
  executed lean lags the ramps by up to 3.0°.
- Hidden 横 head (逆锋入笔, 天 1 and 大 1, exposed in round 0): landing 1.5 mm in and pressing 1.0–1.3 mm in (round 1) puts a
  blob 1.5–2 mm beyond the head: head disc 0.81 / 0.77 → 0.61 / 0.64, excess 13 / 22 → 92 / 94 px. The reversal at the
  end of the back-move swings the bristle tip out by its reach; ending the back-move 1.2–1.5 mm inside the head at
  0.6 mm depth and pressing 2.3–2.4 mm in to 2.4–2.6 mm (round 2) gives 0.89 / 0.89, excess 24 / 34.
- Pressed 撇 heads: 我 1 with the back-move shortened from beyond the head's tip to 0.4 mm inside it and at 0.6 mm
  (round 2): head disc 0.80 → 0.93. A 切锋 entry instead (land at the head top, move down-right into the belly
  pressing, lift, turn; round 2 on 永 4, 我 6, 风 3): 0.77 / 0.74 / 0.79 → 0.61 / 0.52 / 0.62 (the belly no longer
  filled); back to 逆锋 + press with the shallow, shorter back-move (round 3): 0.67 / 0.78 / 0.85.
- Twist (心 2, round 3: −10° from the lift after the heel to the end of the stroke): within 5 mm of the heel missing /
  excess 23 / 69 → 43 / 47 (replay 8 / 150 → 30 / 90), stroke 116 / 184 → 138 / 134 px, tail disc 0.89 → 0.91, foot
  0.77 → 0.81. The rows of this run returned the twist to 0 for the 12 corner-arc rows after the lift (the arc rows took
  the sample's pose, since changed: section Stroke programs, contact strokes, step 3), so the wrist turned 10° in one
  row twice (3.5 rad/s commanded: the only limit violations of the 24 round episodes); with the arc rows
  in the lift's pose the program compiles with twist steps of at most 1.7° per row, every other program of the rounds
  compiles unchanged (`identity/compare_arc_pose.txt`).

Examples of the agent's reasons (`agent_decisions/round<R>.json`):
- 永 2, round 2: "折: the held, outward turning point overshot (ink above and right of the corner, excess 148 -> 236):
  back to (35.0, 21.9) at 5 mm, no hold, then 提 in place to 3.4 mm before turning down (the arc swings shallower) …;
  钩: the foot is written (foot disc 0.88) but the hook is thin after the lift to 2 mm and its lower edge missing (tail
  disc 0.80 -> 0.61): lift only to 3.2 mm, hook 0.5 mm deeper and 0.3 lower"
- 天 1, round 2: "the 藏锋 head left a blob 2 mm beyond the head (head disc 0.81 -> 0.61): the reversal at the
  back-move end swings the bristle tip out by its reach; keep 藏锋 but land 2.9 mm in, end the back-move 1.5 mm inside
  the head at 0.6 mm depth, press 2.4 mm held one row 2.4 mm in"
- 心 2, round 1: "the heel right of the median's bend is missing (foot disc 0.00, the outline reaches x 59): turning
  point at the heel (56.3, 45.6) held one row, lift to 2.5 mm, then up into the hook"
- 永 4, round 3: "the 切锋 entry of r2 lost the head (head disc 0.77 -> 0.61, missing on both sides of the belly): back
  to r1's 逆锋 + press in place (head 0.77), with the back-move ending 0.9 mm inside the head top and at 0.6 mm depth"

- Three program rounds take the arm's IoU from 0.846 to 0.930, against 0.912 and 0.909 for three rounds of adjustment
  records judged by the arm (from 0.841 and 0.851). Most of the gain is in round 1 (+0.059): the station corrections
  (recall 0.876 → 0.943) and the hook feet (foot disc 0.15 → 0.81; the records leave them at 0.19–0.20). Rounds 2 and 3
  add +0.015 and +0.010 from the corners, the hook bases and the heads (head disc 0.801 → 0.843).
- Unlike the records, the programs also raise the replay IoU (0.885 → 0.896; the arm-judged records lower it to
  0.870–0.880): the feet and heads are written into the glyph, not only widened for the arm's lag.
- Writing time rises 6 % (2,703 → 2,877 rows; the records 2,711 and 2,756): deeper strokes take more rows to press,
  and the added holds and lifts in place. Steps were not changed.
- Left: the bases of 我 5's and 风 2's hooks (tail disc 0.70 and the foot 0.76–0.80), 永 3's 横撇 corner, which moves
  between missing and excess as the turning point moves (29 / 182 px in round 3), and 永 4's head (0.67).
- Tracking: tip error 2.14–2.57 mm mean per episode (1.32–1.73 mm pressed), at most 6.03 mm; no unconverged IK step or
  contact in the 24 round episodes; the leaned episodes (永 rounds 2–3, 风 round 3) reach 7.99° of the planned 8°.
- Figure: `runs/brush/program_rounds/figure/rounds_r0_r3.png` (per character the round-0 and round-3 arm overlays);
  a worked example of 永 2 through the rounds: `runs/brush/program_rounds/agent_example/index.html`.

#### Process diagnostics and variant trials

Measured on 2026-11-24 with the process diagnostics, variants and composition of section Stroke programs. Scripts
(gitignored) and raw output: `runs/brush/program_tools/` (`scripts/`: `identity_cpu.sh`, `compare_arm.py`,
`make_variants.py`, `compare_composed.py`, `remaining_rows.py`, `crop_process.py`, `run_locked.sh`; outputs
`identity/` (`cpu/`, `arm_master/`, `arm_new/`, `compare_arm.txt`), `r3/` (`process_prog3_r3/`, `remaining_rows.txt`,
`crops/`), `variants/` (`programs/`, `choice_mix.json`, `compose.jsonl`, `arm_var1_yong/`, `arm_var1_yong_mix/`,
`process_var1_yong/`, `compare_composed.txt`), `logs/`); arm episodes `data/generated/ur3/brush_program/`
`var1_id_master.canonical.h5`, `var1_id_new.canonical.h5` (six each), `var1_yong.canonical.h5` (three) and
`var1_yong_mix.canonical.h5` (two). Every arm invocation ran alone inside the shared GPU lock after 12,900 MiB were
free, from a frozen `git archive` copy (master `c181f19`, `baed5f7`, `f432977`): 4.4–8.1 s per invocation, 1.70–1.85 GB
resident memory. `process` takes 2.1 s for the six round-3 episodes; `replay --variants` 2.2 s for three programs.

Rebuild. The ink rebuilt from the round-3 episodes (`prog3_r3`) equals the stored paper mask in all six (0 of 997,920
pixels differ) and the stored press depth on every rebuilt row (difference 0); the replay's trace equals the replay's
mask. The six programs compile to their episodes' targets, depths and stroke indices bit for bit; 心's stored planned
yaw differs from today's compile on 12 rows (the arc-pose change, section Agent rounds with stroke programs), and the
process uses the stored one.

Default unchanged. Without the new options, `export` (永风), `compile`, `replay` and `overlay` (with and without an ink
mask) of the 12 round-0 and round-3 programs and 12 constant-lean programs write 132 of 132 files byte-equal to master
(`identity/cpu/`, logs with the output directory normalised); the six round-3 programs on the arm give 242 of 242
datasets and attributes (camera images included) and 19 of 19 output files and `measures.jsonl` equal to master's
(`identity/compare_arm.txt`). The round-3 永 episode of the `--variants` run equals that of the default run in 43 of 43
datasets and attributes.

Process of round 3 on the arm (`r3/process_prog3_r3/`), per character over the keypoints (median / largest; depth error
executed − planned over pressed keypoints; tip error over pressed rows):

| Character | Strokes | Keypoints | Pressed rows | Tip error mean mm | Tip lag mm | \|Cross\| mm | Contact miss mm | Depth error mm | Largest p |
|---|---|---|---|---|---|---|---|---|---|
| 永 | 5 | 77 | 263 | 1.36 | 1.63 / 3.44 | 0.18 / 0.81 | 0.11 / 0.65 | −1.21 / +1.48 | 0.39 |
| 我 | 7 | 111 | 409 | 1.27 | 1.45 / 3.23 | 0.15 / 0.96 | 0.13 / 0.59 | −1.47 / +1.10 | 0.20 |
| 心 | 4 | 52 | 173 | 1.33 | 1.89 / 3.48 | 0.24 / 0.98 | 0.17 / 0.45 | −1.46 / +1.17 | 0.11 |
| 天 | 4 | 64 | 217 | 1.50 | 1.95 / 3.29 | 0.12 / 0.68 | 0.11 / 0.64 | −0.95 / +1.31 | 0.27 |
| 风 | 4 | 76 | 258 | 1.54 | 1.93 / 3.36 | 0.18 / 0.71 | 0.12 / 0.59 | −1.00 / +1.09 | 0.15 |
| 大 | 3 | 48 | 156 | 1.74 | 2.49 / 3.62 | 0.19 / 1.03 | 0.16 / 0.67 | −1.08 / +1.54 | 0.29 |

Excerpt, 永 stroke 2 (横折钩) around its hook (`makemeahanzi_永_ep_0_process.md`; pose columns left out):

| kp | row | Δrows | dwell | depth plan / exec / leave | tip lag / cross | contact lag / cross | miss @ late | u° | p / leave | ρ / R |
|---|---|---|---|---|---|---|---|---|---|---|
| 18 | 157 | 2 | 0 | 5.65 / 5.33 / 5.33 | 1.59 / 0.67 | 1.51 / -0.25 | 0.01 @ +1.7 | -8 | 0.00 / 0.00 | 2.67 / 4.80 |
| 19 | 161 | 4 | 1 | 5.78 / 5.70 / 5.73 | 1.28 / -0.05 | 1.24 / -0.02 | 0.04 @ +5.0 | 0 | 0.00 / 0.00 | 2.85 / 5.13 |
| 20 | 167 | 6 | 0 | 3.28 / 3.98 / 3.98 | 0.38 / 0.01 | 0.04 / -0.02 | 0.04 @ -1.0 | 0 | 0.00 / 0.00 | 1.99 / 3.59 |
| 21 | 183 | 16 | 0 | 3.83 / 3.64 / 3.64 | 1.17 / 0.50 | 1.17 / 0.12 | 0.28 @ +1.4 | -3 | 0.00 / 0.00 | 1.82 / 3.27 |
| 22 | 185 | 2 | 0 | 3.18 / 3.44 / 3.44 | 1.20 / -0.30 | 1.36 / 0.20 | 0.06 @ +1.6 | 7 | 0.00 / 0.00 | 1.72 / 3.10 |

What the process shows (keypoint rows of the process tables; the rows between them in `r3/remaining_rows.txt`, whose
contact distance is signed against the compiled contact path):
- Tracking. On stretches at 2 mm per row the tip trails the plan by 2.9–3.1 mm (1.5 rows) and the contact by the same,
  across-track within 1 mm; the contact-path compensation keeps the contact on its path (median miss 0.11–0.17 mm) and
  the arm's lag delays it. The depth lags its ramps: the plunge after a touch-down is 0.8–1.2 mm short at the stroke's
  second keypoint, a lift in place ends 0.5–0.7 mm deep, and the tail keypoint at 1 mm is reached 0.3–1.5 mm deep
  (捺 and 撇 ends the most: 永 5 2.39 mm, 大 3 2.54 mm, 天 4 2.31 mm).
- Hook bases (永 2 kp 19–21, 我 5 kp 24–26, 风 2 kp 29–31). The contact reaches the foot (miss 0.02–0.09 mm) and stays on
  its path through the lift and the turn (12–14 arc rows; within 0.04 mm). The lift in place before the turn ends
  0.6–0.7 mm deep (3.98 / 4.02 / 4.10 against 3.28 / 3.39 / 3.42 mm planned) and settles about 5 rows into the turn,
  so the bristle tip (reach 3.6–4.1 mm when the turn starts) sweeps round the contact while u turns 110–130° from
  trailing the limb; the press level rises to 0.07–0.12 in the turn (it grows only while the contact is loose: the
  handle, 0.8–1.0 mm behind along the arc, stays within the lag). After the turn the arm overshoots across (tip cross
  ±0.5–0.8 mm) and the contact leaves the path by 0.2–0.35 mm at the first hook keypoints (风 2 kp 31–32: 0.30 and 0.34
  mm). 我 5's stations put its remaining error at the foot's width (−0.21 mm at the foot's station; executed depth at
  the foot 5.86 against 6.02 mm) and the hook tip's (+0.41 mm; the taper 0.3–0.45 mm deep). A dwell of 2 rows after
  永 2's lift (variant dwell2) brings the depth when the turn starts to 3.52 mm (from 3.98) and changes the stroke's
  missing / excess pixels by −2 / +6: the late lift does not limit the hook base.
- 永 3's 横撇 corner (kp 9–11). The corner is pressed 0.29 mm short (4.61 of 4.90 mm), the lift in place ends 0.53 mm
  deep (3.73 / 3.20) and settles within 5 of the 8 arc rows. During the arc the handle lags 0.5–1.05 mm along the arc
  and the press level grows from 0.04 to 0.32, then to 0.39 with the press to 4.3 mm right after the turn. At kp 11's
  row the contact is still at the corner (1.92 mm behind kp 11, which lies 1.93 mm from it), pressed with ρ 3.21 mm
  (1.38 times the belly at that depth), and the bristles trail the 撇 pointing up (u −28°) with a reach of 4.6 mm, 5.3
  mm on the next row: the tip reaches over the 横's upper edge at the corner, where the excess lies
  (`r3/crops/yong3_corner_yong4_head.png`). The corner's excess (321 px; width error +0.51 mm at the station whose probe
  lines hold the corner) is the belly grown in the arc and the press after it, with the tip it carries. At half the speed through the corner (variant slow3: steps 0.5 mm, the lift 0.25 mm per row) the tip lag at the
  corner falls from 1.34–2.51 to 0.76–0.93 mm and the lift ends 0.35 mm deep instead of 0.53, but the 20-row arc grows
  the press level to 0.50 and the excess to 348 px.
- 永 4's head (逆锋 with a press in place, kp 1–5). The 0.92 mm back-move at 0.6 mm is one row, which the arm does not
  finish (the contact stops 0.65 mm short of its end); the bristles swing round by about 180° in the 6 arc rows at its
  end (u −2° from trailing the back-move at kp 2, 3° from trailing the return at kp 3). The press in place reaches 2.84
  of 3.43 mm at kp 4 (3.23 after its 2 dwell rows) with the press level at 0.26–0.30, a belly 1.25–1.3 times the
  dragged one (ρ 1.85–2.08 mm), while the tip trails up-left at a reach of 2.0–3.7 mm into the excess above the head;
  the stroke leaves 0.65 mm shallow at kp 5 (3.95 / 4.60 mm). The contact stays within 0.27 mm of kp 3–4, while the
  head station is 1.6 mm too wide and 0.94 mm off to the left: the belly grown in the press in place and its trailing
  tip, not the contact position, widen the head.

Variant trial, 永 on the arm (`variants/arm_var1_yong/variants.md`): r3 is the round-3 program; slow3 and dwell2 are
built by `make_variants.py`. Glyph measures, and stroke 2 (横折钩) and 3 (横撇), the strokes that differ (strokes 1, 4
and 5 are equal in all three):

| Variant | IoU | Precision | Recall | Replay IoU | Rows | Missing / excess px |
|---|---|---|---|---|---|---|
| r3 | 0.893 | 0.936 | 0.950 | 0.872 | 521 | 532 / 684 |
| slow3 | 0.891 | 0.934 | 0.951 | 0.855 | 541 | 526 / 711 |
| dwell2 | 0.892 | 0.936 | 0.950 | 0.870 | 523 | 530 / 690 |

| Stroke | Variant | Head | Tail | Foot | Missing | Excess | \|W err\| mm | Pressed rows | Tip lag max mm | \|Cross\| max mm | Contact miss max mm | \|Depth err\| max mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | r3 | 0.77 | 0.85 | 0.92 | 222 | 114 | 0.26 | 96 | 3.06 | 0.72 | 0.48 | 1.03 |
| 2 | slow3 | 0.77 | 0.85 | 0.92 | 222 | 114 | 0.26 | 96 | 3.06 | 0.72 | 0.48 | 1.03 |
| 2 | dwell2 | 0.77 | 0.85 | 0.92 | 220 | 120 | 0.26 | 98 | 3.06 | 0.72 | 0.48 | 1.03 |
| 3 | r3 | 0.75 | 0.85 | – | 128 | 321 | 0.81 | 61 | 2.73 | 0.51 | 0.38 | 1.16 |
| 3 | slow3 | 0.75 | 0.85 | – | 122 | 348 | 0.77 | 81 | 2.73 | 0.49 | 0.38 | 1.16 |
| 3 | dwell2 | 0.75 | 0.85 | – | 128 | 321 | 0.81 | 61 | 2.73 | 0.51 | 0.38 | 1.16 |

By missing + excess per stroke neither variant improves its stroke, so that choice keeps r3 everywhere. Composition was
exercised with stroke 2 from dwell2 and stroke 3 from slow3 (`choice_mix.json`, program `makemeahanzi_永_mix`, 543
rows): every composed stroke's rows from its first keypoint equal its variant's, and so do the rows before it (`compose`
check). On the arm (`variants/arm_var1_yong_mix/`, run beside r3) the composed program gives IoU 0.891 (r3 0.893),
replay IoU 0.853, missing / excess 524 / 717 px, and every stroke's measures equal those of its variant in the trial
(stroke 2: 220 / 120 px as dwell2, stroke 3: 122 / 348 px as slow3); the executed tips and press depths of each composed
stroke equal those of the stroke in its variant's episode within 7.8e-16 m (`compare_composed.txt`): strokes of
different variants compose without interacting.

#### Agent rounds with process diagnostics and variants

Measured on 2026-11-24. Three agent rounds of stroke programs for 永我心天风大 (`makemeahanzi`, 7 cm,
`configs/brush_dragged.json`) from the programs of section Agent rounds with stroke programs, round 3, using the process
diagnostics, variant trials and composition of section Stroke programs. Scripts (gitignored) and raw output:
`runs/brush/program_rounds2/` (`scripts/`: `run_round.sh`, `run_variants.sh`, `compose_round.sh`, `run_locked.sh`,
`snapshot.sh`, `apply_variants.py`, `decide_r1.py`, `decide_r2.py`, `decide_r3.py`, `choice_r{1,2,3}.py`, `choose.py`,
`round_measures.py`, `profile.py`, `text_crop.py`, `crop.py`, `show_round.py`, `stroke_ends.py`, `swing_check.py`,
`axis_lag.py`, `interaction_noise.py`, `compile_dump.py`, `compare_dumps.py`, `compare_episodes.py`, `tables.py`,
`figure_rounds.py`; `rounds/` with `programs/` (`makemeahanzi_<char>_r<R>.json` the round results,
`makemeahanzi_<char>_r<R><label>.json` the variants), `arm_var2_r{0,1,2,3}/` and `replay_r{0,1,2,3}/` (the round
results with their process outputs), `arm_var2_r{1,2,3}v/` and `replay_r{1,2,3}v/` (the variant runs, `variants.md`),
`choice_r{1,2,3}/`, `measures_r{0,1,2,3}.json`, `profile_r{0,1,2}.json`, `axis_lag_r*.txt`, `tables.md`, `crops/`;
`agent_decisions/round{1,2,3}.json`; `figure/`; `logs/`); arm episodes `data/generated/ur3/brush_program/`
`var2_r{0,1,2,3}.canonical.h5` (six episodes each, 117 MB) and `var2_r{1,2,3}v.canonical.h5` (31, 41 and 28 episodes;
0.6, 0.8 and 0.6 GB). Every arm invocation ran alone inside the shared GPU lock after 12,900 MiB were free, from a
frozen copy of the code (round 0: `3775c91`; rounds 1-3: `ccfc731`): 8.9-9.1 s for six episodes, 36.9-53.6 s for a
variant run, 1.8-1.9 GB resident memory.

Stroke options. Two optional keys of contact strokes were added for these rounds (section Stroke programs):
`arc_margin_mm` (corner arcs outside the lag circle) and `air_twist_kept` (the touch-down follows the deflection turned
by a twist in the air). At their defaults the 126 programs under `runs/brush/program*/` compile to the same rows (2,284
of 2,284 arrays: painter rows, targets, depth, stroke index, yaw, lean, azimuth, keypoint rows and paths, and the
re-saved JSON text) as with `3775c91` (`compile_dump.py`, `compare_dumps.py`), and the round-0 programs run in the
round-1 variant run give the round-0 episodes in every non-image dataset (camera images in 1 of 2 arrays per episode
differ by 1 of 255).

Procedure. Round 0 is the previous round 3 run again with `--process`: its episodes equal `prog3_r3` in every non-image
dataset except 心, whose 12 arc rows after the lift now take the lift's pose (arm IoU 0.935 → 0.936). Before each round
the agent read, per character, the process overlay and table of the previous round's result, a station profile of its
arm ink with stations about 3 mm apart (`profile.py`: width error, offset and the two edge errors per station; up to
21 stations per stroke against the 5 of the diagnostics) and text views of the ink against the glyph at 0.25-0.5 mm per
character cell with the keypoints (`text_crop.py`). It wrote variants (`agent_decisions/round<R>.json`, applied by
`apply_variants.py`): "o" the base unchanged, "a" the base with station corrections (gains 0.5 / 0.5 from the 3 mm
profile; stations with |width error| > 0.8 mm or |offset| > 0.6 mm, the crossings, left out; no offset on hook tips)
and position, depth and turning-point fixes, and further variants that each add one lever to "a" on the strokes it
lists. All variants of a round ran in one `arm --variants` invocation. Per glyph stroke the agent then chose a variant
from the variant table (`choose.py` proposes: fewest missing + excess px; a lever variant only when it beats "a" by at
least 5 px, and any variant only when it beats "o" by at least 5 px; variants whose program of the stroke is that of
"a" or "o" count as it) and recorded the choice and its reason; `program_glyphs.py compose` built the round's program,
which ran on the arm with `--process` (the round's result) and in the ideal replay.

Means over the six characters (as in section Agent rounds with stroke programs; rows at 20 Hz):

| Round | Rows | Arm IoU | Arm precision | Arm recall | Mean \|width error\| arm mm | Head / tail disc IoU arm | Bend recall arm | Foot disc arm | Missing / excess px arm | Replay IoU | Arm − replay IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (previous round 3) | 2,877 | 0.930 | 0.964 | 0.963 | 0.238 | 0.843 / 0.881 | 0.999 | 0.82 | 2,362 / 2,239 | 0.897 | +0.033 |
| 1 | 2,913 | 0.938 | 0.965 | 0.971 | 0.203 | 0.857 / 0.884 | 0.999 | 0.80 | 1,844 / 2,199 | 0.895 | +0.044 |
| 2 | 2,869 | 0.947 | 0.969 | 0.976 | 0.165 | 0.865 / 0.914 | 1.000 | 0.80 | 1,561 / 1,942 | 0.901 | +0.046 |
| 3 | 2,887 | 0.951 | 0.973 | 0.977 | 0.160 | 0.865 / 0.922 | 1.000 | 0.82 | 1,487 / 1,705 | 0.903 | +0.047 |
| records, agent judged by the arm, round 3 | 2,711 | 0.912 | 0.960 | 0.948 | 0.246 | 0.825 / 0.893 | 0.991 | 0.19 | 3,360 / 2,554 | 0.870 | +0.042 |

Per character, arm IoU (replay IoU) / rows:

| Round | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| 0 | 0.893 (0.872) / 521 | 0.914 (0.882) / 769 | 0.936 (0.888) / 374 | 0.954 (0.926) / 430 | 0.934 (0.890) / 470 | 0.950 (0.924) / 313 |
| 1 | 0.907 (0.876) / 528 | 0.922 (0.873) / 771 | 0.942 (0.891) / 374 | 0.960 (0.927) / 432 | 0.942 (0.886) / 488 | 0.958 (0.914) / 320 |
| 2 | 0.922 (0.885) / 521 | 0.932 (0.881) / 757 | 0.950 (0.897) / 368 | 0.967 (0.928) / 427 | 0.945 (0.898) / 483 | 0.963 (0.915) / 313 |
| 3 | 0.931 (0.888) / 541 | 0.936 (0.888) / 753 | 0.951 (0.899) / 366 | 0.967 (0.929) / 429 | 0.955 (0.904) / 485 | 0.965 (0.912) / 313 |

Hook strokes on the arm, foot / tail disc IoU (replay in parentheses):

| Round | 永 2 | 我 3 | 我 5 | 心 2 | 风 2 |
|---|---|---|---|---|---|
| 0 | 0.92 / 0.85 (0.74 / 0.77) | 0.78 / 0.74 (0.59 / 0.66) | 0.80 / 0.70 (0.73 / 0.66) | 0.85 / 0.89 (0.72 / 0.67) | 0.76 / 0.88 (0.63 / 0.65) |
| 1 | 0.92 / 0.86 (0.70 / 0.79) | 0.78 / 0.74 (0.59 / 0.66) | 0.77 / 0.72 (0.54 / 0.66) | 0.82 / 0.88 (0.70 / 0.69) | 0.71 / 0.87 (0.49 / 0.66) |
| 2 | 0.91 / 0.92 (0.68 / 0.81) | 0.72 / 0.82 (0.50 / 0.78) | 0.83 / 0.69 (0.64 / 0.70) | 0.80 / 0.86 (0.73 / 0.68) | 0.73 / 0.87 (0.52 / 0.67) |
| 3 | 0.87 / 0.92 (0.70 / 0.79) | 0.74 / 0.87 (0.48 / 0.78) | 0.83 / 0.69 (0.64 / 0.72) | 0.80 / 0.86 (0.73 / 0.68) | 0.84 / 0.97 (0.66 / 0.71) |

Process on the arm per round (keypoints of the six characters pooled; the per-axis delay is the shift L in rows, 0.05
steps, that minimises the mean squared difference between the executed value after step t and the planned value at
t − L over the planned pressed rows, with the RMS left at that shift, `axis_lag.py`):

| Round | Tip error mean (pressed rows) mm | Tip lag median / max mm | \|Cross\| median mm | Contact miss median mm | Depth executed − planned at keypoints, median [min, max] mm | Largest press level | xy delay rows (RMS mm) | Depth delay rows (RMS mm) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.43 | 1.91 / 3.62 | 0.18 | 0.13 | −0.08 [−1.47, +1.54] | 0.39 | 1.45 (0.36) | 1.35 (0.160) |
| 1 | 1.41 | 1.89 / 3.67 | 0.17 | 0.13 | −0.08 [−1.49, +1.58] | 0.28 | 1.45 (0.36) | 1.35 (0.160) |
| 2 | 1.44 | 1.85 / 3.70 | 0.18 | 0.13 | −0.07 [−1.51, +1.59] | 0.27 | 1.45 (0.37) | 1.35 (0.163) |
| 3 | 1.44 | 1.86 / 3.72 | 0.17 | 0.14 | −0.08 [−1.51, +1.61] | 0.27 | 1.45 (0.37) | 1.34 (0.163) |

The arm follows the plan as a delay common to all axes: 1.45 rows in xy and 1.35 rows in depth in every episode,
leaving 0.34-0.40 mm (xy) and 0.14-0.20 mm (depth) RMS against 1.5-2.0 mm and 0.35-0.53 mm without the shift. The
depth that the process table reads short at a press's keypoint row and deep at a lift's is that delay, which delays the
position equally, so in position along the path the executed depth matches the plan to the 0.16 mm residual. No
unconverged IK step or contact in the 124 episodes; tip error 2.12-2.51 mm mean per episode (1.31-1.70 mm pressed), at
most 6.04 mm; joint speeds stay within the 2.5 rad/s limit except in the air-twist variants (1-15 rows over the limit
in 7 of 10 such episodes, at most 3.76 rad/s); the composed results reach 2.45 rad/s.

Levers, controlled comparisons from the variant runs (`tables.md`): each variant against its parent (o for a, a for the
others) on the strokes whose program it changed, Δ = variant − parent in missing + excess px per stroke; better / worse
counts strokes changing by at least 5 px; Δ rows summed over the characters it edits:

| Round | Variant | Lever | Strokes | Δpx median [min, max] | Better / worse | Δ head disc mean | Δ tail disc mean | Δ foot disc mean | Δ rows | Δ glyph IoU mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | stations (3 mm) and position fixes | 27 | −15 [−78, +132] | 18 / 3 | +0.002 | +0.004 | −0.039 | +40 | +0.0054 |
| 1 | b | 出锋: the end hold at 1 mm replaced by a lift to 0 while moving 0.3 mm past the tail | 17 | +13 [+2, +29] | 0 / 16 | −0.002 | −0.180 | 0.000 | −62 | −0.0036 |
| 1 | c | 逆锋 back-move in 3 rows (from 1-2; two keypoints inserted on it) | 14 | +2 [−9, +26] | 3 / 5 | −0.010 | 0.000 | 0.000 | +14 | −0.0008 |
| 1 | d | arc margin 0.3 mm | 27 | +1 [−58, +9] | 5 / 4 | +0.003 | −0.006 | +0.007 | +20 | +0.0004 |
| 1 | e | depth lead 1.4 rows (永, 天) | 9 | +91 [+49, +226] | 0 / 9 | −0.092 | −0.030 | +0.005 | +9 | −0.0456 |
| 2 | a | stations and position fixes | 23 | −10 [−68, +3] | 15 / 0 | +0.006 | +0.004 | −0.007 | 0 | +0.0058 |
| 2 | b | end hold 4 → 2 rows | 27 | −3 [−7, +2] | 9 / 0 | 0.000 | +0.031 | 0.000 | −54 | +0.0013 |
| 2 | c | head press hold → 0 rows | 11 | −1 [−4, +5] | 0 / 1 | +0.003 | 0.000 | 0.000 | −22 | 0.0000 |
| 2 | d | speed: 3 mm per row (from 2) on segments longer than 4 mm | 21 | +11 [−1, +82] | 0 / 17 | 0.000 | −0.011 | 0.000 | −60 | −0.0064 |
| 2 | e | lean: 8° sideways on side-tip bodies (8 strokes); corner leans removed (3) | 11 | +134 [−6, +216] | 1 / 9 | +0.001 | −0.046 | 0.000 | 0 | −0.0221 |
| 2 | f | air twist (空中调锋), first form | 20 | 0 [−9, +63] | 3 / 3 | −0.010 | 0.000 | +0.001 | −3 | −0.0018 |
| 2 | g | arc margin 0.6 mm (永 3, 风 3, 大 1), 0.3 mm (永 2, 风 2) | 5 | −4 [−49, +23] | 2 / 2 | −0.008 | −0.017 | +0.008 | +6 | +0.0011 |
| 3 | a | stations, position fixes, end hold 4 → 2 where still 4 | 25 | −5 [−87, +15] | 14 / 4 | −0.001 | +0.003 | +0.015 | +18 | +0.0031 |
| 3 | b | end hold 2 → 0 rows | 25 | +5 [−8, +15] | 2 / 13 | +0.001 | −0.071 | 0.000 | −50 | −0.0019 |
| 3 | c | air twist, swing direction kept | 27 | 0 [−5, +12] | 1 / 4 | +0.001 | +0.001 | −0.004 | −4 | −0.0006 |
| 3 | d | arc margin 1.0 mm (永 3), 0.6 mm (风 2), 0.3 mm (我 3, 我 5, 心 2, 永 4) | 6 | +4 [−15, +23] | 2 / 2 | −0.003 | +0.002 | +0.009 | +6 | −0.0004 |

What each lever does on the arm:
- Depth lead. Leading every keypoint's depth by the arm's 1.4-row delay makes depth changes arrive 1.4 rows (about
  2.8 mm at 2 mm per row) before the position they were planned for: heads press early and deep, lifts come early
  (head disc −0.09, 永 0.902 → 0.857, 天 0.960 → 0.914). The ramp lag of the process tables is not a depth-only lag
  (above), so it needs no feedforward.
- Speed. 3 mm per row on long segments saves 2.1 % of the rows and leaves the ideal replay unchanged (IoU within
  0.001), but the arm's residual beyond the delay grows from 0.34-0.40 to 0.39-0.43 mm RMS and the arm IoU falls by
  0.003-0.009 per character.
- Holds (press grows with time). The end hold at 1 mm of every tail and the 顿 hold before a 回锋: 4 → 2 rows is better or
  equal on 24 of 27 strokes (−7 to +2 px, tail disc +0.031) and saves 54 rows; 2 → 0 is worse on 13 of 25 (tail disc
  −0.071), so about 2 rows (0.1 s) fits the tails of these glyphs. The press-in-place hold at a 逆锋 head (1-2 rows → 0)
  changes nothing measurable.
- Exits. 出锋, lifting while moving with no end hold, loses every tail (tail disc −0.18 on 17 strokes): the Make Me a
  Hanzi tails of 撇, 捺, 提 and 钩 end blunter than the taper a lift while moving leaves.
- 逆锋 back-moves of 3 rows. Better on the 藏锋 heads of 横 (大 1 −7 px, head 0.88 → 0.92; 天 1 −5, 0.88 → 0.91), worse on
  the pressed heads of 撇 (大 2 +26, 风 1 +17, 风 3 +9), which already had excess ink at their back (up-left) before.
- Corner arcs outside the lag circle. At 永 3's 横撇 corner the arc margin cuts the corner blob: 0.3 mm −58 px (excess
  348 → 277; the press level after the turn 0.39 → 0.28), 0.6 mm a further −49 px in round 2, 1.0 mm +23 px in round
  3: about 0.6 mm is best there. 风 2's corner and foot −15 px at 0.6 mm (foot disc 0.78 → 0.84). On the other 25 strokes
  of round 1, none with a grown press level at a corner, it changes them by −16 to +9 px (median +1).
- Lean on side-tip strokes. 8° sideways on the bodies of 撇 and 捺 adds 108-216 px of excess on the tip side
  (the tip deviates by atan2(k_o tan β, r) ≈ 49° at 4 mm and reaches R sin 49° = 2.7 mm against the belly's 2 mm),
  where these bodies were already within ±0.1 mm on both edges; the corner leans of the previous phase are worth keeping
  on 永 2 (removing them +36 px) and neutral on 永 3 and 风 2 (−3, −6).
- Air twist (空中调锋). In the dragged model the deflection kept across a lift turns in the air only with the handle's
  twist (`set_yaw` while lifted); the air approach direction does not set it. The touch-down swing at 0.5 mm (2-3 rows,
  up to 172° on the strokes measured) can be shortened by a twist made during the travel, within ±90° of twist and
  about 7° per travel row; the arm follows the twist to 0.06°. In round 2 the twists were chosen against the swing left
  after the previous stroke's twist, which reversed two swings (心 3: −158° → +153°, head 0.83 → 0.65, +63 px; 永 3 head
  0.79 → 0.65); where the swing only shrank, heads gained (我 7 +141° → +64°: head 0.82 → 0.89, −8 px; 心 4 −145° → −117°:
  0.81 → 0.85, −5 px). In round 3, with every swing shrunk in its own direction (18 strokes), the strokes change by
  −5 to +12 px (median 0): the bristle direction at a 0.5 mm touch-down has no consistent effect on the ink.
- Station corrections and position fixes stay the main gain (median −15, −10, −5 px per stroke in rounds 1-3). The
  3 mm profile locates offsets that the 5 stations average out (我 3's 竖 0.5 mm left at y 52-56 while its upper part
  is centred).

Interaction between strokes. A stroke whose program is identical in two variants differs between them by 0-10 px (90th
percentile 1-2 px; head and tail disc by at most 0.043): its touch-down follows the deflection the previous stroke left,
and its missing pixels depend on the ink of strokes that cross or join it (`interaction_noise.py`); hence the 5 px
threshold. The composed strokes equal their variant's measures in 23, 25 and 20 of 27 (at most 7 px apart), and each
composed glyph's IoU is at least that of its best variant (+0.0005 to +0.0018 on average).

Examples of the agent's reasons (`agent_decisions/round<R>.json`):
- 永 3, round 2, chosen g: "the 横 before the corner raised and shallower, the 撇 start 0.35 mm left (a: 368 -> 300 px)
  and the arc margin 0.6 mm (g: 251 px, excess 205 -> 145): the corner blob shrinks further"
- 永 4, round 3, chosen a: "提 to 3.4 mm at the 顿 point before the turn and the head 0.3 lower: excess 125 -> 52 px, the
  tip no longer sweeps above the head, 180 -> 158 px; the head disc falls 0.78 -> 0.62 (the head now underfilled on its
  right, 55 -> 106 missing)"
- 心 2, round 2, chosen b over the air twist f (166 against 174 px): "心 3's twist went the wrong way (its swing flipped
  from -158 to +153 deg, head 0.83 -> 0.65), and 心 3 must follow 心 2's twist"
- 我 3, round 1, reverted to o: the 竖 was moved 0.35 mm left from an overlay crop whose colours had been misread; the
  text view and the 3 mm profile showed it 0.5 mm left already, and round 2 moved it right (254 → 216 px).

Results:
- Three rounds take the arm IoU from 0.930 to 0.951 (record-based agent: 0.912), with every character gaining (永 +0.038,
  我 +0.022, 心 +0.015, 天 +0.013, 风 +0.021, 大 +0.015); missing / excess 2,362 / 2,239 → 1,487 / 1,705 px; tail disc
  0.881 → 0.922; the replay IoU rises too (0.897 → 0.903). Writing time is unchanged (2,877 → 2,887 rows).
- Levers with a measured gain: station corrections and position fixes, end holds of 2 rows, arc margins at corners whose
  press level grows (0.6 mm), 3-row back-moves on 横 heads. 永 4's 提 before the turn at its 顿 point, written together
  with the head 0.3 mm lower, removes the tip's sweep above the head (excess 125 → 52 px, the stroke 180 → 158 px) and
  leaves the head underfilled (head disc 0.78 → 0.62). Levers measured and left out: depth lead, 3 mm per row, 出锋, no
  end hold, sideways lean on side-tip bodies, air twist.
- Left: 风 2 373 px (the excess above the corner and around the foot), 我 5 251 (hook tail disc 0.69), 永 2 233, 永 3 214
  (the shoulder above the corner), 我 3 196 (foot disc 0.74), 心 2 174 (the heel); 永 4's head disc 0.62.
- Figures: `runs/brush/program_rounds2/figure/<char>_r0_r3.png` (per character the previous round 3 and this round 3,
  arm overlays with the keypoints) and `figure/rounds_r0_r3.png` (all six).

#### Agent rounds with tilt techniques

Measured on 2026-11-24. Three agent rounds of stroke programs for 永我心天风大 (`makemeahanzi`, 7 cm) with the tilt
macros and the depth rule of section Tilt techniques, on the leaned-footprint brush `configs/brush_dragged_lean.json`,
from the best programs of section Agent rounds with process diagnostics and variants (round 3, arm IoU 0.951). Scripts
(gitignored) and raw output: `runs/brush/tilt_rounds/` (`scripts/`: `snapshot.sh`, `run_locked.sh`, `run_round.sh`,
`run_variants.sh`, `compose_round.sh`, `apply_variants.py` (the previous phase's ops plus the tilt ops `side_entry`,
`side_dot`, `spread_foot`, `lean_comp` and `restore`), `decide_r{1,2,3}.py`, `choose.py`, `choice_r{1,2,3}.py`,
`round_measures.py`, `profile.py`, `text_crop.py`, `crop.py`, `lean_rates.py`, `lean_tracking.py`, `tables.py`,
`technique_table.py`, `figure_rounds.py`, `figure_crops.py`, `compare_r0.py`, `compile_dump.py`, `compare_dumps.py`,
`check_lean_depth.py`, `replay_lean_rule.py`; `rounds/` with `programs/` (`makemeahanzi_<char>_r<R>.json` the round
results, `_r<R><label>.json` the variants), `arm_tilt_r{0,1,2,3}/`, `replay_r{0,1,2,3}/`, `arm_tilt_r{1,2,3}v/`,
`replay_r{1,2,3}v/` (with `variants.md`, the `_shape.*` and `_process.*` files), `choice_r{1,2,3}/`,
`measures_r{0,1,2,3}.json`, `profile_r{0,1,2,3}.json`, `tables.md`, `technique_table.md`, `technique_rows.json`,
`crops/`; `agent_decisions/round{1,2,3}.json`; `check/`; `identity/`; `figure/`; `logs/`); arm episodes
`data/generated/ur3/brush_program/` `tilt_r{0,1,2,3}.canonical.h5` (six episodes each, 117 MB), `tilt_r{1,2,3}v`
(27, 24 and 23 episodes; 537, 483 and 444 MB) and `tilt_identity_var2r3` (six). Every arm invocation ran alone inside
the shared GPU lock after 12,900 MiB were free, from a frozen copy of the code (`snapshot.sh`): 9.4–9.5 s for six
episodes, 31.6–37.6 s for a variant run, 1.84–1.97 GB resident memory.

Defaults unchanged (`identity/`): with the code of this phase, the 244 programs under `runs/brush/program*/` and
`runs/brush/shape_score/` compile to the same arrays as with master `98a4ca9` (4,416 of 4,416: rows, targets, depth,
stroke index, yaw, lean, azimuth, keypoint rows, paths and the re-saved JSON); `export` of 永风 (dense and simplified at
0.1 mm) and `replay --process` of the six previous best programs write 54 files byte-equal to master's and
`invocations.jsonl` equal up to the output directory; on the arm the six previous best programs with
`configs/brush_dragged.json` (`tilt_identity_var2r3`) give every dataset of `var2_r3`, camera images included, and the
same ink images.

Round 0 is the previous best run with the leaned-footprint brush (`check/compare_r0_var2_r3.txt`): 我心天大, which have
no lean, equal `var2_r3` in every dataset, camera images included; 永 and 风 differ only in `arrays/footprint_radius`
and `arrays/paper_mask` (53 and 47 px), on the rows of the previous phase's corner leans (4–8°): arm IoU 永 0.9307 →
0.9313, 风 0.9548 → 0.9569 (mean 0.9509 → 0.9513), 永's shape score 0.449 → 0.437.

Procedure. Before each round the agent read, per character, the process overlay and table of the previous round's arm
ink, the variant tables with the Shape column and the shape tables' feature rows (`<stem>_shape.md`), text views
(`text_crop.py`) and, from round 2 on, the arm's lean tracking (`lean_tracking.py`). It wrote variants
(`agent_decisions/round<R>.json`): "o" the previous round's result unchanged, and further variants that each add one
tilt technique to "o" on the strokes it lists (横 / 竖 heads, 撇 heads, 点, 捺 feet, and the previous phase's corner
leans); `apply_variants.py` writes them, and every lean the macros write passes the anchor-lead check. All variants of
a round ran in one `arm --variants` invocation and in the ideal replay. Per glyph stroke the agent chose by the rule of
`choose.py` and recorded the choice, its reason and the round's observations; `program_glyphs.py compose` built the
round's program, which ran on the arm with `--process` and in the replay.

Choice rule. For a stroke and a variant, cost = missing + excess px − 200 × the score of the part the lever acts on
(侧锋入笔: the stroke's head; 侧点: its tail, the down-right end; 铺毫: none, 捺 parts have no BCSS category; other
levers: none), the part score counted only when the part is scored in variant and parent; the variant replaces its
parent when its cost is lower by at least 5 px (the stroke-to-stroke interaction noise of the previous phase). A part
score 0.1 higher is worth 20 px, about 0.0015 of a glyph's IoU. A conflict is a variant whose pixels and part score
move by at least 5 px and 0.05 in opposite directions; the rule then follows the cost, which in every conflict of these
rounds was the pixels.

Means over the six characters (shape score: the mean of the six glyph scores; 横 head part: the mean score of the
seven scored 横 heads; 竖 head: 我 3; down-right part: the five scored 点 tails):

| Round | Rows | Arm IoU | Precision | Recall | Mean \|width error\| mm | Head / tail disc | Foot disc | Missing / excess px | Replay IoU | Shape score | 横 head part | 横 head overhang above / below, median | 竖 head overhang left | down-right part |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2,887 | 0.9513 | 0.973 | 0.977 | 0.163 | 0.865 / 0.922 | 0.82 | 1,465 / 1,695 | 0.9038 | 0.507 | 0.55 | −0.08 / 0.03 | 1.13 | 0.67 |
| 1 | 2,872 | 0.9514 | 0.973 | 0.977 | 0.164 | 0.865 / 0.922 | 0.82 | 1,466 / 1,691 | 0.9041 | 0.509 | 0.55 | −0.08 / 0.03 | 1.18 | 0.67 |
| 2 | 2,867 | 0.9516 | 0.973 | 0.977 | 0.166 | 0.865 / 0.922 | 0.82 | 1,449 / 1,692 | 0.9040 | 0.508 | 0.55 | −0.08 / 0.03 | 1.13 | 0.67 |
| 3 | 2,867 | 0.9516 | 0.973 | 0.977 | 0.166 | 0.865 / 0.922 | 0.82 | 1,449 / 1,692 | 0.9040 | 0.508 | 0.55 | −0.08 / 0.03 | 1.13 | 0.67 |

Per character, arm IoU (replay IoU) / shape score / rows:

| Round | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| 0 | 0.9313 (0.888) / 0.437 / 541 | 0.9359 (0.888) / 0.509 / 753 | 0.9510 (0.899) / 0.579 / 366 | 0.9673 (0.929) / 0.555 / 429 | 0.9569 (0.907) / 0.337 / 485 | 0.9655 (0.912) / 0.625 / 313 |
| 1 | 0.9313 (0.888) / 0.437 / 541 | 0.9356 (0.888) / 0.519 / 746 | 0.9510 (0.899) / 0.579 / 366 | 0.9680 (0.930) / 0.556 / 421 | 0.9569 (0.907) / 0.337 / 485 | 0.9655 (0.912) / 0.625 / 313 |
| 2 | 0.9313 (0.888) / 0.437 / 541 | 0.9368 (0.887) / 0.514 / 741 | 0.9510 (0.899) / 0.579 / 366 | 0.9680 (0.930) / 0.556 / 421 | 0.9569 (0.907) / 0.337 / 485 | 0.9655 (0.912) / 0.625 / 313 |
| 3 | 0.9313 (0.888) / 0.437 / 541 | 0.9368 (0.887) / 0.514 / 741 | 0.9510 (0.899) / 0.579 / 366 | 0.9680 (0.930) / 0.556 / 421 | 0.9569 (0.907) / 0.337 / 485 | 0.9655 (0.912) / 0.625 / 313 |

Round 3 kept no variant, so its programs are round 2's; its episodes equal round 2's in every dataset, camera images
included (`check/compare_r3_r2.txt`; the `program` attribute differs in its note). Strokes kept with a tilt technique, round 0 → round 3 on the arm (missing / excess px,
head disc): 我 3 竖钩 (侧锋入笔 8° over 16 mm) 90 / 106 → 85 / 97, 0.92 → 0.94, head part score 0.37 → 0.47 (taper
0.38 → 0.58, BCSS 0.70; overhang left 1.13 unchanged, BCSS 0.76); 我 6 撇 (侧锋入笔 6° over 12 mm) 82 / 44 → 77 / 44,
0.79 → 0.83; 我 7 点 (侧点 6°, tip on the right, the lean held through the 回锋) 21 / 18 → 15 / 24, tail part score
0.83 → 0.84; 天 3 撇 (侧锋入笔 10° over 2.5 mm) 46 / 47 → 42 / 43.

Tracking: tip error 2.13–2.54 mm mean per episode (1.32–1.71 mm pressed), at most 7.08 mm, in the 98 episodes of the
rounds; no unconverged IK step or contact; joint speed above the 2.5 rad/s limit in two round-1 variants (心 r1f 4
rows, 我 r1b 1 row, at most 2.67 rad/s), both with 10° leans straightened within 3–4 mm; median tip lag 1.86–1.89 mm, |cross|
0.17–0.18 mm and contact miss 0.14 mm at the keypoints of the round results.

Techniques, controlled against "o" on the strokes each variant changed (`technique_table.md`; Δpx: missing + excess,
variant − parent; features: the medians of the part's feature values before and after, W; BCSS medians: 横 head above
−0.04, below 0.38, taper 0.67; 竖 head left 0.76; down-right widest 1.52, below 1.32, taper 0.26):

| Technique | Round, variant, setting | Strokes | Δpx arm, median [min, max] | Δpx replay, median [min, max] | Δ head / tail disc | Δ part score | Features | Kept |
|---|---|---|---|---|---|---|---|---|
| 侧锋入笔, 横 heads (天 1, 天 2, 我 2, 大 1, 永 2, 永 3) | 1 b: 10°, straightened over 4 mm (5 °/row) | 6 | +114 [+98, +183] | +23 [+1, +70] | −0.17 / 0.00 | −0.02 | above −0.08 → −0.02, below 0.01 → 0.23, taper 0.88 → 0.41 | – |
| | 2 b: 8° over 16 mm (5–6° over 10–12 on 永) | 6 | +57 [+37, +92] | +18 [+5, +77] | −0.16 / 0.00 | −0.08 | above −0.08 → 0.24, below 0.02 → 0.07, taper 0.88 → 0.51 | – |
| | 3 b: as 2 b, press offset 0.5 mm | 6 | +145 [+108, +161] | +111 [+91, +164] | −0.25 / 0.00 | −0.04 | above −0.08 → 0.10, below 0.01 → 0.04, taper 0.88 → 0.53 | – |
| | 3 h: as 2 b, press offset 1.0 mm | 6 | +250 [+202, +289] | +233 [+208, +287] | −0.41 / 0.00 | −0.07 | above −0.08 → 0.12, below 0.01 → 0.10, taper 0.88 → 0.50 | – |
| 侧锋入笔, 竖 head (我 3) | 1 b: 10° over 4 mm | 1 | −2 | −3 | 0.00 / 0.00 | +0.07 | left 1.13 → 1.11, taper 0.38 → 0.54 | 我 3 |
| | 2 b: 8° over 16 mm | 1 | −14 | +2 | +0.01 / 0.00 | +0.07 | left 1.18 → 1.02, widest 1.38 → 1.33, taper 0.54 → 0.59 | 我 3 |
| | 3 b / h: press offset 0.3 / 0.6 mm to the right | 1 | +42 / +91 | +48 / +112 | −0.05, −0.08 / 0.00 | −0.03 / +0.05 | left 1.13 → 1.49 / 0.75 | – |
| 侧锋入笔, 撇 heads (天 3, 大 2, 风 1, 风 3, 我 6, 永 4) | 1 b: 10° over 2.5 mm (永 4: 1.7 mm) | 6 | +20 [−8, +63] | −11 [−17, −4] | −0.06 / 0.00 | – | – | 天 3 |
| | 2 b: 6° over 12 mm (永 4: 4° over 6 mm) | 6 | +4 [−5, +23] | −19 [−26, +6] | +0.01 / 0.00 | – | – | 我 6 |
| | 3 e: 4° over 8 mm (永 4: 3° over 6 mm) | 4 | +6 [+4, +9] | −18 [−27, −5] | −0.01 / 0.00 | – | – | – |
| 侧点 (永 1, 我 7, 心 1, 心 3, 心 4, 风 4) | 1 c: 10°, tip on the dot's left | 6 | +41 [+26, +83] | +20 [−1, +48] | −0.09 / −0.01 | −0.06 | widest 1.52 → 1.40, below 1.27 → 1.37 | – |
| | 1 f: 10°, tip on the right | 6 | +29 [+9, +52] | +41 [+34, +58] | −0.05 / 0.00 | +0.01 | widest 1.52 → 1.53, below 1.27 → 1.35 | – |
| | 2 c: 6°, tip on the right, straightened on the lift | 6 | +9 [0, +36] | +16 [+5, +25] | −0.02 / 0.00 | 0.00 | widest 1.52 → 1.59 | – |
| | 2 f: 6°, tip on the right, held through the 回锋 | 6 | +16 [−2, +35] | +20 [+16, +45] | −0.03 / −0.01 | +0.01 | widest 1.52 → 1.59 | 我 7 |
| | 3 c: 6° along the dot, held | 5 | +4 [+1, +71] | +3 [−1, +65] | −0.06 / −0.01 | −0.02 | widest 1.49 → 1.58, below 1.36 → 1.47 | – |
| 捺 铺毫 (永 5, 天 4, 大 3) | 1 d / g: 10°, ramp 6, hold 2, straighten 8 mm, tip on the lower / upper edge | 3 / 3 | +202 [+174, +275] / +184 [+171, +290] | +46 / +67 | 0.00 / −0.20, −0.11 | – | – | – |
| | 2 d: 6°, ramp 12, straighten 12 mm, tip on the lower edge | 3 | +51 [+37, +65] | +12 [0, +17] | 0.00 / +0.01 | – | – | – |
| | 3 d: 4°, ramp 8, straighten 8 mm | 3 | +11 [+9, +16] | −16 [−29, −16] | 0.00 / 0.00 | – | – | – |
| Corner leans of the previous phase (永 2, 永 3, 风 2) | 1 e: depth rule on them | 3 | +10 [+5, +14] | +1 [−29, +6] | 0.00 / 0.00 | – | – | – |
| | 2 e: removed | 3 | +26 [+25, +37] | +14 [+1, +31] | 0.00 / 0.00 | – | – | – |

What the techniques do on the arm:
- Lean rate. In round 1 the leans changed by 3–5° per row (a 10° lean straightened over 4 mm at 2 mm per row); the arm
  lagged the lean by up to 4.6° and the tip ran 0.9–1.4 mm across the motion (大 1, 天 4), and every technique lost far
  more on the arm than in the replay (横 heads +114 against +23 px, 铺毫 +202 against +46). With at most 1° per row
  (rounds 2–3) the arm losses fell to +57, +51 and +11 px for the same kinds of edit (section Tilt techniques, arm
  execution of lean changes).
- 侧锋入笔 on 横 heads. The touch-down turns the tip away from the lean (Leaned footprint), so with the top to the lower
  right the tip's spur points up-left and the band over the straightening runs up to 0.5 mm high: the head's top edge
  sticks out (overhang above 0.24 W in round 2 against BCSS −0.04) while the press below appears only with the fast
  form (0.23 W, BCSS 0.38) and the head end turns blunt (taper 0.88 → 0.41–0.53 W). Moving the landing 0.5 mm towards
  the lean (the press offset) puts 天 1's spur on the top line, and its head becomes the closest to BCSS of the phase
  (overhang above 0.00, below 0.08, taper 0.59; head score 0.53 → 0.79) at +150 px, because the Make Me a Hanzi heads
  have no press below (0.02–0.14 W). Over the six heads the press offset brings the median overhang above from 0.24 to
  0.10 W. No 横 head variant paid for itself under the rule.
- 侧锋入笔 on the 竖 head (我 3, kept): the slow form lowers the overhang to the left 1.18 → 1.02 W (BCSS 0.76) and
  lengthens the taper with fewer pixels; moved 0.6 mm to the right it reaches 0.75 W at +91 px.
- 侧锋入笔 on 撇 heads gains in the replay at every setting (−11 to −19 px median) and on the arm only on 天 3 and 我 6;
  at 3–4° the arm loss is +4..+9 px.
- 侧点. A dot is pressed and lifted within 8–17 mm, so a lean on it either changes fast at its 顿 and lift or holds
  through its 回锋. The tip on the dot's right is the better side (round 1: +29 against +41 px); at 6°, or along the
  dot, the median cost falls to +4..+16 px, and 我 7 gains (−1 px, tail score +0.02). The down-right tails widen
  (widest 1.52 → 1.59 W, BCSS 1.52).
- 捺 铺毫 spreads the foot beyond the outline (round 1, tip on the lower edge: excess along the 捺's upper edge and
  missing on its lower edge, where the arm's tip ran 0.65–0.8 mm across the motion during the lean ramp); at 4° the
  replay gains 16 px and the arm loses 11. The 捺 tail has no BCSS
  category, so nothing measures the spread foot's shape.
- The depth rule applied to the previous phase's corner leans (4–8°, at 2–4° per row) costs 5–14 px: a corner is no
  steady drag, and the shallower corner thins; removing the leans costs 25–37 px, so they stay.

Examples of the agent's reasons (`agent_decisions/round<R>.json`):
- 天 1, round 3, kept o: "press offset 0.5 mm: head score 0.53 -> 0.79 (overhang above -0.00, below 0.08, taper 0.59)
  for +150 px (cost +97: conflict, pixels followed); 1.0 mm +223 px"
- 我 3, round 2, chose b: "slow 侧锋 竖 head (8 deg over 16 mm, from round 0's form): -14 px against round 1's fast form,
  head score 0.44 -> 0.51 (overhang left 1.18 -> 1.02, BCSS 0.76; widest 1.38 -> 1.33)"
- 我 7, round 2, chose f: "侧点 6 deg, lean held through the 回锋: -1 px and tail score 0.82 -> 0.84 (cost -5); excess
  19 -> 24, missing 21 -> 15"
- 永 3, round 1, kept o: "侧锋 head +108 px for a head score 0.55 -> 0.69 (cost +81: conflict, pixels followed: the
  score gain comes from the overhang above 0.28, a blunt head with a spur, not the BCSS press below)"
- Round 2 observation: "slow lean ramps (<= 1 deg per row) cut the arm losses of every technique: 横 heads +37..+92 px
  (round 1: +98..+183), 铺毫 +37..+65 (+171..+290), 侧点 -2..+36 (+9..+83)"

Results:
- Three rounds keep the arm IoU at 0.951 (0.9513 → 0.9516) and the shape score at 0.51 (0.507 → 0.508): four strokes
  take a tilt technique (我 3, 我 6, 我 7, 天 3), and the rule turned every other variant down for its pixels.
- Against a Make Me a Hanzi outline, a tilt technique pays only where the outline's shape is the technique's: the 竖
  head and two 撇 heads. The brush-written 横 head (spur on the top line, press below) is what the press offset writes,
  and the outline has none of it; the score rewards it (天 1 head 0.53 → 0.79), IoU does not (ISSUE-064).
- The arm sets the scale of a lean's cost: under ideal tracking the 撇 heads and the 4° 铺毫 gain (−11 to −19 px), on the
  arm they lose; lean changes faster than 1° per row lag and double the tip's residual.
- Figures: `runs/brush/tilt_rounds/figure/<char>_r0_r3.png` and `figure/rounds_r0_r3.png` (round 0 and round 3 arm
  overlays with the keypoints), `figure/technique_crops.png` (close views of 天 1, 我 3, 天 3, 永 1, 我 7 and 天 4
  written with and without each technique, with their missing + excess px).

## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`). The commands run with the scripts' current
defaults; a run measured before a default changed is reproduced with the option that restores the earlier behaviour:
`--arm-lag off` (rows before the slow step through bends), `--touch-dwell 0` (before the touch-down hold) and, in mode
`auto` of `refine_glyphs.py`, `--hook-tips off` (before the hook tips).

```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --limit 3 --run phase1_after --name pen3 \
    --obs-dir runs/brush/runtime/after_obs
.venv/bin/python scripts/check_brush.py pen-regression --before data/generated/ur3/phase1_baseline/pen3.canonical.h5 \
    --after data/generated/ur3/phase1_after/pen3.canonical.h5
MUJOCO_GL=egl .venv/bin/python scripts/check_brush.py all
MUJOCO_GL=egl .venv/bin/python scripts/generate_ur3.py svg --limit 3 --tool brush --run phase1_brush_svg \
    --name brush3 --obs-dir runs/brush/runtime/brush_svg_obs --hold-check --frames alarm_clock
```

The baseline file was written by the same first command, with run `phase1_baseline`, from the commit before the
brush tool. `check_brush.py all` takes about 1 min and holds at most 432 MiB of GPU memory per process.

Brush planning (`CH=永你好世界一二人口山中心水木月天风东书学我爱道德赢`; one invocation per source and cell, six at
once in the measurements):

```bash
.venv/bin/python scripts/write_glyphs.py --chars "$CH" \
    --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc,zhi_mang_xing --sizes 0.06,0.07,0.08,0.15 \
    --planner direction --technique none --replay-only --obs-dir runs/brush/planning/replay/default_dir_w0
MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars "$CH" --fonts lxgw_wenkai --sizes 0.06 \
    --planner direction --technique none --run phase4_planning --name grid_default_direction_6_lxgw_wenkai \
    --obs-dir runs/brush/planning/robot/grid_default_direction_6_lxgw_wenkai
MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars "$CH" --fonts makemeahanzi --sizes 0.07 \
    --planner direction --technique none --plunge-step 0.002 --rise-step 0.002 --dwell-steps 0 --depth-lead 1 \
    --run phase4_planning --name lag_p002_r002_d0_l1 --obs-dir runs/brush/planning/robot/lag_p002_r002_d0_l1
.venv/bin/python scripts/report_planning.py table --by size --ink ink --pool default_direction_6 \
    --dirs runs/brush/planning/robot/grid_default_direction_6_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}
.venv/bin/python scripts/report_planning.py arc --out runs/brush/planning/arc_issue009_head.json
.venv/bin/python scripts/report_planning.py images --chars 永你好世界 --out-dir runs/brush/planning/images/sim_6cm \
    --canonical data/generated/ur3/phase4_planning/grid_default_direction_6_lxgw_wenkai.canonical.h5
```

The fitted brush is `--brush runs/brush/planning/brush_fitted.json`. The replay grid used the cells naive and
direction for both brushes. The canonical files of the motion factorial (`lag_*`) were removed after measuring; their
measures are in `runs/brush/planning/robot/lag_*/`.

Stroke-end technique (`P=runs/brush/technique_eval/phase2`; `C50=$(cat $P/chars50_seed0.txt)`, `C20` its first 20
characters; `F=makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc`). The grid ran one process per setting, 15 at
once (about 64 s); the arm check one process per setting and source, 10 at once (about 1 min per process):

```bash
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_master_1a87bc9.npz
.venv/bin/python $P/scripts/stroke_plots.py $P/stroke_plots
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$C50" --fonts $F --sizes 0.15 \
    --planner direction --technique ends --reverse-length 0.5 --head-factor 1.2 \
    --cache-dir data/generated/ur3/phase5_glyph_cache --replay-only --obs-dir $P/grid15/r05_f12
MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$C20" --fonts lxgw_wenkai \
    --sizes 0.06 --planner direction --technique ends --cache-dir data/generated/ur3/phase5_glyph_cache \
    --run technique_phase2 --name arm6_h4_ret0_contact10_lxgw_wenkai --obs-dir $P/arm6/h4_ret0_contact10_lxgw_wenkai
OMP_NUM_THREADS=1 .venv/bin/python $P/scripts/end_eval.py --workers 16 --out $P/grid15/end_metrics.json \
    --runs none=$P/grid15/none default=$P/grid15/default
.venv/bin/python $P/scripts/grid_table.py $P/grid15/end_metrics.json --settings $P/grid15/settings.txt
.venv/bin/python $P/scripts/ink_images.py --chars 永我心 --size 0.15 --runs none=none ends=ends \
    --out-dir $P/images_15cm
```

The settings of every grid and arm run are in `$P/grid15/settings.txt` and `$P/arm6/settings.txt` (name and
`write_glyphs.py` options). The pre-change baseline was written by `plan_arrays.py save` at commit `1a87bc9`. The
arm canonical files of settings other than `none` and the default were removed after measuring; their measures are
in `$P/arm6/end_metrics.json` and `$P/arm6/<setting>_<source>/`.

Stroke-end technique against the current planner (`P=runs/brush/technique_eval/phase5`,
`C=data/generated/ur3/phase5_glyph_cache`). `bash $P/scripts/run_all.sh` starts every episode run, one process per
technique, box and source (16 arm, 16 replay and 2 video processes, about 6.5 min wall; an arm process of 60
characters took 291–397 s, a replay process of 300 characters 68–146 s):

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$(cat $P/chars300_seed0.txt)" \
    --fonts noto_serif_sc --sizes 0.07 --planner direction --technique ends --cache-dir $C --replay-only \
    --obs-dir $P/ideal/ends_7_noto_serif_sc
MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$(cat $P/chars60_arm.txt)" \
    --fonts noto_serif_sc --sizes 0.15 --planner direction --technique none --cache-dir $C --run technique_phase5 \
    --name arm_none_15_noto_serif_sc --obs-dir $P/arm/none_15_noto_serif_sc
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 20 --cache-dir $C \
    --out $P/ideal_ends.json --dirs $P/ideal/{none,ends}_{7,15}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 16 --cache-dir $C --out $P/arm_ends.json \
    --canonical-files data/generated/ur3/technique_phase5/arm_{none,ends}_{7,15}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}.canonical.h5
.venv/bin/python $P/scripts/tables.py $P/ideal_ends.json $P/arm_ends.json > $P/tables.md
.venv/bin/python scripts/report_planning.py table --by size --ink ink --pool arm_ends --out $P/arm_table_ends.json \
    --dirs $P/arm/ends_{7,15}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}
MUJOCO_GL=egl .venv/bin/python scripts/brush_episode_video.py \
    data/generated/ur3/technique_phase5/video_ends_15_lxgw_wenkai.canonical.h5 ep_0 \
    "LXGW WenKai「永」 字框 15 cm  技法 ends" runs/brush/technique_eval/videos/永_lxgw_wenkai_15cm_ends.mp4
PYTHONPATH=$PWD .venv/bin/python $P/scripts/ink_sheets.py pairs \
    data/generated/ur3/technique_phase5/video_{none,ends}_15_lxgw_wenkai.canonical.h5 runs/brush/technique_eval/videos
PYTHONPATH=$PWD .venv/bin/python $P/scripts/ink_sheets.py sheet data/generated/ur3/technique_phase5/arm_{none,ends}_7_lxgw_wenkai.canonical.h5 \
    $P/sheets/7cm_lxgw_wenkai.png --chars "$(cat $P/chars12_sheet.txt)"
```

Reproduction checks of `report_planning.py ends` (`$P/check/`): on the inputs of `runs/brush/technique_metrics/`
`phase4_robot.json`, `phase4_replay_w0.json` (3,840 numeric fields each) and `phase5_batch.json` (1,920), and on the
Phase 2 `none` and default arm files (5,840 fields of `runs/brush/technique_eval/phase2/arm6/end_metrics.json`), every
field of the earlier rows is equal (largest difference 0):

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 8 --out $P/check/phase4_robot.json \
    --canonical-files data/generated/ur3/phase4_planning/grid_default_direction_{6,15}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc,zhi_mang_xing}.canonical.h5
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 8 --out $P/check/phase4_replay_w0.json \
    --dirs runs/brush/planning/replay/default_dir_w0
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 16 --cache-dir $C \
    --out $P/check/phase5_batch.json --canonical-files data/generated/ur3/phase5_batch/*/chunk_*.canonical.h5
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 8 --cache-dir $C \
    --out $P/check/phase2_arm6.json --canonical-files \
    data/generated/ur3/technique_phase2/arm6_{none,h4_ret0_contact10}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}.canonical.h5
.venv/bin/python $P/scripts/compare_rows.py phase3 runs/brush/technique_metrics/phase4_robot.json $P/check/phase4_robot.json
.venv/bin/python $P/scripts/compare_rows.py phase2 runs/brush/technique_eval/phase2/arm6/end_metrics.json \
    $P/check/phase2_arm6.json none=none h4_ret0_contact10=ends
```

The 16 arm canonical files (33.3 GB, 41.7–43.1 KB per row) were removed after measuring; their measures are in
`$P/arm_ends.json`, `$P/arm_table_{none,ends}.json` and `$P/arm/`. The video files
`data/generated/ur3/technique_phase5/video_{none,ends}_15_lxgw_wenkai.canonical.h5` (158 MB) are kept.

The Phase 3 and Phase 4 commands below ran with `configs/brush_dragged.json` as of commit `cbde9db`; its parameters
are `git show cbde9db:configs/brush_dragged.json` (copied to
`runs/brush/model_eval/phase5/configs/dragged_phase4.json`).

Existing planner with the dragged-contact model (`P=runs/brush/model_eval/phase3`,
`C=data/generated/ur3/phase5_glyph_cache`). The pre-change baselines were written at commit `b967e85` by
`$P/scripts/plan_arrays.py save` and the two `base_*` arm runs below. `bash $P/scripts/run_all.sh` starts every
episode run (16 arm processes of 20 characters, 8 of 永我, 8 replay processes of 200 episodes; about 4 min wall) and
`bash $P/scripts/measure_all.sh` runs `ends` and `contact` per model and planner (about 1.5 min):

```bash
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_master_b967e85.npz
MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars 永 --fonts lxgw_wenkai --sizes 0.15 \
    --planner direction --technique ends --cache-dir $C --run brush_phase3 --name after_ends_15_lxgw_wenkai \
    --obs-dir $P/bitwise/after_ends_15_lxgw_wenkai
.venv/bin/python $P/scripts/compare_canonical.py data/generated/ur3/brush_phase3/after_ends_15_lxgw_wenkai.canonical.h5 \
    ep_0 data/generated/ur3/technique_phase5/video_ends_15_lxgw_wenkai.canonical.h5 ep_0
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 24 --cache-dir $C \
    --out $P/check/ideal_ends.json \
    --dirs runs/brush/technique_eval/phase5/ideal/{none,ends}_{7,15}_{makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc}
.venv/bin/python $P/scripts/compare_ends.py runs/brush/technique_eval/phase5/ideal_ends.json $P/check/ideal_ends.json
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$(cat runs/brush/technique_eval/phase2/chars50_seed0.txt)" \
    --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc --sizes 0.15 --planner direction --technique ends \
    --brush configs/brush_dragged.json --cache-dir $C --replay-only --obs-dir $P/ideal/dragged_ends_direction_15
MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$(cat runs/brush/technique_eval/phase2/chars20_arm.txt)" \
    --fonts lxgw_wenkai --sizes 0.07 --planner direction --technique none --brush configs/brush_dragged.json \
    --cache-dir $C --run brush_phase3 --name arm7_dragged_none_lxgw_wenkai --obs-dir $P/arm/dragged_none_7_lxgw_wenkai
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py contact --workers 4 --cache-dir $C \
    --out $P/contact/ideal_dragged_direction.json --dirs $P/ideal/dragged_{none,ends}_direction_15
.venv/bin/python $P/scripts/tables.py $P > $P/tables.md
PYTHONPATH=$PWD .venv/bin/python $P/scripts/bristle_check.py runs/brush/technique_eval/phase2/chars50_seed0.txt 20
PYTHONPATH=$PWD .venv/bin/python $P/scripts/yw_images.py ideal 15 $P/images/ideal_15cm
MUJOCO_GL=egl .venv/bin/python scripts/brush_episode_video.py \
    data/generated/ur3/brush_phase3/yw_dragged_ends_15.canonical.h5 ep_4 \
    "LXGW WenKai「永」 字框 15 cm  技法 ends  拖曳接触模型" $P/videos/永_lxgw_wenkai_15cm_ends_dragged.mp4
```

Contact path (`P=runs/brush/model_eval/phase4`, `C=data/generated/ur3/phase5_glyph_cache`). The pre-change plan
baselines were written at commit `16704ce` by `$P/scripts/plan_arrays.py save` (with `--brush
configs/brush_dragged.json` for the dragged one). `run_ideal.sh` runs one replay process per configuration, box and
source (cells `name:kin|drag:technique:planner:arc|-`), `measure_ideal.sh` the measures of one box, `run_arm.sh` and
`measure_arm.sh` the arm check:

```bash
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_master_16704ce.npz
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_dragged_master_16704ce.npz --brush configs/brush_dragged.json
OMP_NUM_THREADS=1 .venv/bin/python scripts/write_glyphs.py --chars "$(cat runs/brush/technique_eval/phase2/chars50_seed0.txt)" \
    --fonts lxgw_wenkai --sizes 0.15 --planner naive --technique ends --brush configs/brush_dragged.json \
    --contact-path --cache-dir $C --replay-only --obs-dir $P/ideal/path35_ends_naive_15_lxgw_wenkai
bash $P/scripts/run_ideal.sh "15" path20_none_naive:drag:none:naive:20 drag_ends_naive:drag:ends:naive:-
W=5 bash $P/scripts/measure_ideal.sh 15
.venv/bin/python $P/scripts/shape_diff.py $P/shapes/diff_naive_15.json $P/shapes/ideal_naive_15/records.csv.gz
PYTHONPATH=$PWD .venv/bin/python $P/scripts/contact_detail.py $P/contact/detail_naive_15.json $P/ideal/*_naive_15_*/
.venv/bin/python $P/scripts/tables.py $P 15 35 > $P/tables_15.md
bash $P/scripts/run_arm.sh && bash $P/scripts/measure_arm.sh && .venv/bin/python $P/scripts/arm_tables.py $P
PYTHONPATH=$PWD .venv/bin/python $P/scripts/bristle_check.py runs/brush/technique_eval/phase2/chars50_seed0.txt 20
.venv/bin/python $P/scripts/tangent_probe.py
PYTHONPATH=$PWD .venv/bin/python $P/scripts/corner_images.py ideal 15 $P/images/ideal_15cm_arc35 --arc 35
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py overlays --chars 口永我司九 \
    --fonts lxgw_wenkai --size 0.15 --dirs $P/ideal/{kin,drag,path20,path35,path70}_ends_naive_15_lxgw_wenkai \
    --cache-dir $C --out-dir $P/overlays/ends_15
```

Revised and calibrated dragged model (`P=runs/brush/model_eval/phase5`). The pre-change baselines were written by
`$P/scripts/plan_arrays.py save` with `CODE_ROOT` set to a worktree of commit `cbde9db` (the code is imported from
`CODE_ROOT`, data from the main checkout). `grid.py` holds the configurations (`VARIANTS`, written to
`$P/configs/grid/` by `configs`), runs one replay process per configuration, technique, box and source, and one
`ends`, `contact` and `report_stroke_shapes.py glyphs` process per configuration and box:

```bash
CODE_ROOT=<worktree of cbde9db> .venv/bin/python $P/scripts/plan_arrays.py save \
    $P/bitwise/baseline_dragged_cbde9db.npz --brush $P/configs/dragged_phase4.json --contact-path
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_kinematic_cbde9db.npz
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_dragged_cbde9db.npz \
    --brush $P/configs/dragged_phase4.json --contact-path
OMP_NUM_THREADS=1 .venv/bin/python scripts/probe_footprint.py --brush configs/brush.json \
    $P/configs/{dragged_phase4,m_tip_growth,m_compression,m_release,m_swing,revised}.json configs/brush_dragged.json \
    --out $P/probe --sweep
N="kin p4 tg tc rl sg rev rev_pr15 rev_pr25 rev_pt03 rev_pt09 rev_pt12 rev_lt10 rev_lt20 rev_kl03 rev_kl09 rev_kt07 \
rev_kt08 rev_kt09 rev_kt13 rev_tg05 rev_tc05 rev_kr0 rev_sg05 rev_kt08_pt09 rev_kt08_pt12 rev_kt09_pt12 rev_kt08_pr15 \
rev_kt09_pr15 cal"
.venv/bin/python $P/scripts/grid.py configs
.venv/bin/python $P/scripts/grid.py run $N --jobs 30
.venv/bin/python $P/scripts/grid.py measure $N --jobs 16
.venv/bin/python $P/scripts/compare_episodes.py $P/ideal/p4_ends_15_lxgw_wenkai \
    runs/brush/model_eval/phase4/ideal/path35_ends_naive_15_lxgw_wenkai
.venv/bin/python $P/scripts/grid_table.py $P/grid/table_all.json $N > $P/grid/tables_all.md
.venv/bin/python $P/scripts/grid_summary.py $P/grid/table_all.json > $P/grid/summary.md
.venv/bin/python $P/scripts/compare_tables.py 15 kin p4 cal > $P/tables_compare_15.md
bash $P/scripts/run_arm.sh cal && bash $P/scripts/measure_arm.sh cal
.venv/bin/python $P/scripts/arm_tables.py > $P/tables_arm.md
PYTHONPATH=$PWD .venv/bin/python $P/scripts/glyph_images.py ideal 15 $P/images/ideal_15cm \
    --configs kin=configs/brush.json p4=$P/configs/dragged_phase4.json cal=configs/brush_dragged.json
PYTHONPATH=$PWD .venv/bin/python $P/scripts/glyph_images.py arm 7 $P/images/arm_7cm --chars 九喘咳降窖 \
    --files "cal none=data/generated/ur3/brush_phase5/arm7_cal_none_lxgw_wenkai.canonical.h5" \
    "cal ends=data/generated/ur3/brush_phase5/arm7_cal_ends_lxgw_wenkai.canonical.h5"
```

`run_arm.sh` writes `data/generated/ur3/brush_phase5/arm7_<name>_<technique>_<source>.canonical.h5`; those files were
removed after measuring.

Handle twist (`P=runs/brush/model_eval/phase6`). The plan baselines were written by `$P/scripts/plan_arrays.py save`
with `CODE_ROOT` set to a copy of commit `081d39e` (`git archive 081d39e`, with `data` linked to the main checkout's),
which also ran `bash $P/scripts/run_small.sh base <copy>`:

```bash
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_kinematic_081d39e.npz
.venv/bin/python $P/scripts/plan_arrays.py compare $P/bitwise/baseline_dragged_081d39e.npz \
    --brush configs/brush_dragged.json --contact-path
bash $P/scripts/run_small.sh new
.venv/bin/python $P/scripts/compare_canonical.py data/generated/ur3/phase6_twist/small_{base,new}_kin_ends.canonical.h5
bash $P/scripts/run_zero.sh
OMP_NUM_THREADS=1 .venv/bin/python $P/scripts/yaw_effect.py --out $P/zero/yaw_effect.json --workers 16 \
    data/generated/ur3/phase6_twist/zero_*.canonical.h5
OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py contact --workers 8 \
    --cache-dir data/generated/ur3/phase5_glyph_cache --out $P/old_files/contact_old.json --canonical-files \
    data/generated/ur3/brush_phase3/yw_dragged_ends_15.canonical.h5 data/generated/ur3/technique_phase5/*.canonical.h5
OMP_NUM_THREADS=1 .venv/bin/python $P/scripts/reach_yaw.py $P/reach
bash $P/scripts/run_twist.sh
OMP_NUM_THREADS=1 .venv/bin/python $P/scripts/yaw_effect.py --out $P/twist/yaw_effect.json --workers 10 \
    data/generated/ur3/phase6_twist/twist_*.canonical.h5
.venv/bin/python $P/scripts/twist_tables.py $P/twist > $P/twist/tables.md
MUJOCO_GL=egl .venv/bin/python scripts/brush_episode_video.py data/generated/ur3/phase6_twist/twist_step90_15.canonical.h5 \
    ep_4 "永 step90 twist" $P/video_check/step90_15_ep4.mp4
```

`run_small.sh`, `run_zero.sh` and `run_twist.sh` write `data/generated/ur3/phase6_twist/`; those files were removed
after measuring.

Refinement rounds (`P=runs/brush/refine`; the baselines from the main checkout's code at `e6e0068`):

```bash
CODE_ROOT=$PWD .venv/bin/python runs/brush/model_eval/phase5/scripts/plan_arrays.py save \
    $P/identity/baseline_kinematic_main.npz
CODE_ROOT=$PWD .venv/bin/python runs/brush/model_eval/phase5/scripts/plan_arrays.py save \
    $P/identity/baseline_dragged_main.npz --brush configs/brush_dragged.json --contact-path
CODE_ROOT=<worktree> .venv/bin/python $P/identity/scripts/plan_arrays_records.py \
    $P/identity/baseline_kinematic_main.npz --record neutral
CODE_ROOT=<worktree> .venv/bin/python $P/identity/scripts/plan_arrays_records.py \
    $P/identity/baseline_dragged_main.npz --record neutral --brush configs/brush_dragged.json --contact-path
.venv/bin/python scripts/refine_glyphs.py auto --chars 永我心天风大 --fonts makemeahanzi --rounds 3 \
    --out-dir $P/auto_makemeahanzi_7cm
.venv/bin/python scripts/refine_glyphs.py prepare --chars 永我心天风大 --fonts makemeahanzi --round 0 \
    --out-dir $P/agent_makemeahanzi_7cm
```

The compare runs were made for `--record none`, `empty` and `neutral` each (`$P/identity/compare_*.txt`).

Stroke index, kinds in the ink, agent rounds and the arm (`Q=runs/brush/refine/phase7`; worktree code through
`PYTHONPATH`; the identity scripts read the code from `CODE_ROOT`; `S` the setting of the rounds):

```bash
S="--brush configs/brush_dragged.json --contact-path --reverse-length 1 --return-length 1 --head-factor 1.2"
CODE_ROOT=<worktree> .venv/bin/python $P/identity/scripts/plan_arrays_records.py \
    $P/identity/baseline_kinematic_main.npz --record neutral > $Q/identity/compare_kinematic_neutral.txt
CODE_ROOT=<worktree> .venv/bin/python $P/identity/scripts/plan_arrays_records.py \
    $P/identity/baseline_dragged_main.npz --record neutral --brush configs/brush_dragged.json --contact-path \
    > $Q/identity/compare_dragged_neutral.txt
CODE_ROOT=$PWD .venv/bin/python $Q/identity/scripts/adjusted_plans.py save $Q/identity/adjusted_main.npz
CODE_ROOT=<worktree> .venv/bin/python $Q/identity/scripts/adjusted_plans.py save $Q/identity/adjusted_worktree.npz
.venv/bin/python $Q/identity/scripts/adjusted_plans.py compare $Q/identity/adjusted_{main,worktree}.npz
.venv/bin/python $Q/scripts/technique_visibility.py $Q/technique_visibility/rows.json
.venv/bin/python scripts/refine_glyphs.py auto --chars 永我心天风大 --fonts makemeahanzi --rounds 3 $S \
    --out-dir $Q/auto_dragged_path_moves_7cm
.venv/bin/python scripts/refine_glyphs.py prepare --chars 永我心天风大 --fonts makemeahanzi --round 0 $S \
    --out-dir $Q/agent_dragged_path_moves_7cm
.venv/bin/python $Q/scripts/write_agent_record.py $Q/agent_specs/round1.json $Q/agent_dragged_path_moves_7cm
.venv/bin/python scripts/refine_glyphs.py next --chars 永我心天风大 --fonts makemeahanzi --round 0 $S \
    --out-dir $Q/agent_dragged_path_moves_7cm
bash $Q/scripts/run_arm.sh $PWD
.venv/bin/python $Q/scripts/compare_rounds.py > $Q/tables.md
```

Rounds 2 and 3 repeat the record and `next` steps with `round2.json` / `--round 1` and `round3.json` / `--round 2`.
The compare runs were made for `--record none`, `empty` and `neutral` and both brushes (`$Q/identity/compare_*.txt`).
`run_arm.sh` runs `refine_glyphs.py arm` for agent round 3, agent round 0 and auto round 3, one process at a time,
each after the GPU shows 12,800 MiB free.

Arm lag at landings and bends (`B=runs/realism/round1/brush`; worktree code through `PYTHONPATH` and the worktree's scripts;
`run_settings.sh` runs `refine_glyphs.py prepare --round 0` and then `arm --round 0` per setting, each arm run inside
the shared GPU lock `runs/gpu.lock` after 12,900 MiB are free; `$B/scripts/settings.sh` holds the options of
every setting and the agent-round setting `S`):

```bash
for c in "kin configs/brush.json" "drag configs/brush_dragged.json" "path configs/brush_dragged.json --contact-path"; do
  set -- $c
  CODE_ROOT=<main checkout at 0684d40> .venv/bin/python $B/scripts/plan_identity.py save \
      $B/identity/baseline_master_$1.npz --brush $2 $3
  for lag in absent zero; do
    CODE_ROOT=<worktree> .venv/bin/python $B/scripts/plan_identity.py compare $B/identity/baseline_master_$1.npz \
        --brush $2 $3 --arm-lag $lag > $B/identity/compare_$1_$lag.txt
  done
done
bash $B/scripts/run_settings.sh <main checkout at 0684d40> master_today
bash $B/scripts/run_settings.sh <worktree> today L3 L6 B3 B6 L3B3 L6B6 S1 L6B6S1 S05 S1w4 S1a30 B3S1 L3S1 S1w6 \
    S1w4a30 S1all
G=data/generated/ur3/brush_refine
.venv/bin/python runs/brush/model_eval/phase6/scripts/compare_canonical.py $G/realism_lag_master_today_r0.canonical.h5 \
    $G/realism_lag_today_r0.canonical.h5 > $B/identity/episodes_master_vs_today.txt
N="master_today today L3 L6 B3 B6 L3B3 L6B6 S1 S05 S1w4 S1w6 S1a30 S1w4a30 B3S1 L3S1 L6B6S1 S1all"
PYTHONPATH=<worktree> .venv/bin/python $B/scripts/measure_settings.py $B/measures_round0.json $N
.venv/bin/python $B/scripts/tables.py $B/measures_round0.json $N > $B/tables_round0.md
.venv/bin/python $B/scripts/tracking.py today L6 B6 S1 S1w6 S05 S1all > $B/tracking_round0.md
PYTHONPATH=<worktree> .venv/bin/python $B/scripts/figure_hooks.py $B/hooks_today_S1w6_S1all.png today S1w6 S1all
```

A setting's arm run is, for example (slow bends 1 mm with a 6 mm window):

```bash
S="--brush configs/brush_dragged.json --contact-path --reverse-length 1 --return-length 1 --head-factor 1.2"
.venv/bin/python scripts/refine_glyphs.py prepare --chars 永我心天风大 --fonts makemeahanzi --round 0 $S \
    --bend-spacing 0.001 --bend-window 0.006 --out-dir runs/realism/round1/brush/S1w6
MUJOCO_GL=egl .venv/bin/python scripts/refine_glyphs.py arm --chars 永我心天风大 --fonts makemeahanzi --round 0 $S \
    --bend-spacing 0.001 --bend-window 0.006 --name realism_lag_S1w6_r0 --out-dir runs/realism/round1/brush/S1w6
```

Rounds judged by the arm (`P=runs/realism/round1/brush_rounds`, `G=data/generated/ur3/brush_refine`; worktree code through
`PYTHONPATH`; `$P/scripts/settings.sh` sets the rows `S` and `LAG`, `CHARS` and `FONT`; `run_locked.sh <code root>
<log> <refine_glyphs.py arguments>` runs one arm invocation from the code root inside the shared GPU lock
`runs/gpu.lock` after 12,900 MiB are free):

```bash
source $P/scripts/settings.sh
.venv/bin/python scripts/refine_glyphs.py auto --chars $CHARS --fonts $FONT --rounds 3 $S \
    --out-dir $P/identity/auto_default
.venv/bin/python scripts/refine_glyphs.py prepare --chars $CHARS --fonts $FONT --round 0 $S \
    --out-dir $P/identity/agent_default
.venv/bin/python runs/brush/refine/phase7/scripts/write_agent_record.py \
    runs/brush/refine/phase7/agent_specs/round1.json $P/identity/agent_default
.venv/bin/python scripts/refine_glyphs.py next --chars $CHARS --fonts $FONT --round 0 $S \
    --out-dir $P/identity/agent_default
.venv/bin/python $P/scripts/compare_default.py $P/identity/auto_default \
    runs/brush/refine/phase7/auto_dragged_path_moves_7cm > $P/identity/compare_auto_default.txt
.venv/bin/python $P/scripts/compare_default.py $P/identity/agent_default \
    runs/brush/refine/phase7/agent_dragged_path_moves_7cm > $P/identity/compare_agent_default.txt
bash $P/scripts/run_locked.sh $PWD $P/logs/identity_arm_auto_default_r3.log arm --chars $CHARS --fonts $FONT \
    --round 3 $S --name p8_identity_auto_default_r3 --out-dir $P/identity/auto_default
.venv/bin/python runs/brush/model_eval/phase6/scripts/compare_canonical.py \
    $G/auto_dragged_path_moves_7cm_r3.canonical.h5 $G/p8_identity_auto_default_r3.canonical.h5
bash $P/scripts/run_locked.sh $PWD $P/logs/auto_arm.log auto --ink arm --chars $CHARS --fonts $FONT --rounds 3 \
    $S $LAG --name p8_auto_arm --out-dir $P/auto_arm
.venv/bin/python scripts/refine_glyphs.py auto --chars $CHARS --fonts $FONT --rounds 3 $S $LAG --out-dir $P/auto_replay
bash $P/scripts/run_locked.sh $PWD $P/logs/auto_replay_arm_r3.log arm --chars $CHARS --fonts $FONT --round 3 \
    $S $LAG --name p8_auto_replay_r3 --out-dir $P/auto_replay
bash $P/scripts/run_locked.sh $PWD $P/logs/agent_arm_r0.log prepare --ink arm --chars $CHARS --fonts $FONT \
    --round 0 $S $LAG --name p8_agent_arm_r0 --out-dir $P/agent_arm
.venv/bin/python $P/scripts/show_round.py $P/agent_arm 0
.venv/bin/python $P/scripts/agent_round.py $P/agent_decisions/round1.json $P/agent_arm $P/agent_specs/round1.json
.venv/bin/python $P/scripts/write_agent_record.py $P/agent_specs/round1.json $P/agent_arm
bash $P/scripts/run_locked.sh $PWD $P/logs/agent_arm_r1.log next --ink arm --chars $CHARS --fonts $FONT \
    --round 0 $S $LAG --name p8_agent_arm_r1 --out-dir $P/agent_arm
.venv/bin/python $P/scripts/measure_rounds.py $P/measures_rounds.json \
    prev_r0=$G/agent_dragged_path_moves_7cm_r0.canonical.h5 \
    prev_auto_r3=$G/auto_dragged_path_moves_7cm_r3.canonical.h5 \
    prev_agent_r3=$G/agent_dragged_path_moves_7cm_r3.canonical.h5 slow_r0=$G/realism_lag_S1w6_r0.canonical.h5 \
    auto_arm=$G/p8_auto_arm.canonical.h5 agent_arm_r0=$G/p8_agent_arm_r0.canonical.h5 \
    agent_arm_r1=$G/p8_agent_arm_r1.canonical.h5 agent_arm_r2=$G/p8_agent_arm_r2.canonical.h5 \
    agent_arm_r3=$G/p8_agent_arm_r3.canonical.h5 auto_replay_r3=$G/p8_auto_replay_r3.canonical.h5
.venv/bin/python $P/scripts/tables_rounds.py $P/measures_rounds.json > $P/tables_rounds.md
.venv/bin/python $P/scripts/compare_order.py > $P/identity/order_independence.txt
```

The identity agent rounds 2 and 3 repeat the record and `next` steps with `round2.json` / `--round 1` and
`round3.json` / `--round 2`; the agent rounds judged by the arm repeat `show_round.py` (the previous round), reading the
overlays, the decisions file, `agent_round.py`, `write_agent_record.py` and `next --ink arm` with `--round 1` /
`p8_agent_arm_r2` and `--round 2` / `p8_agent_arm_r3`.

Touch-down hold and hook tips (`B=runs/realism/round2/brush`, `G=data/generated/ur3/brush_refine`; `$B/scripts/settings.sh`
sets `S`, `CHARS`, `FONT`; `snapshot.sh TAG` copies the worktree's code to a frozen directory and the run scripts take
it as `CODE`; `run_locked.sh <code root> <log> <refine_glyphs.py arguments>` runs one arm invocation inside the shared
GPU lock after 12,900 MiB are free; the master baseline is a `git archive 28aeecf` copy with `data` and `third_party`
linked):

```bash
source $B/scripts/settings.sh
CODE=$(bash $B/scripts/snapshot.sh s4)
bash $B/scripts/run_locked.sh $CODE $B/logs/touch_P5.log auto --rounds 0 --ink arm --chars $CHARS --fonts $FONT $S \
    --touch-dwell 5 --name next3_touch_P5_r0 --out-dir $B/touch/P5      # run_touch_top.sh N ...: one per hold
bash $B/scripts/run_locked.sh $CODE $B/logs/rounds_t5_h0.log auto --rounds 3 --ink arm --chars $CHARS --fonts $FONT \
    $S --touch-dwell 5 --hook-tips on --hook-tip-factor 0 --name next3_rounds_t5_h0 --out-dir $B/rounds/t5_h0
CODE=$CODE bash $B/scripts/run_rounds.sh t5_off "--touch-dwell 5 --hook-tips off" \
    t0_off "--touch-dwell 0 --hook-tips off" t0_h0 "--touch-dwell 0 --hook-tips on --hook-tip-factor 0"
CODE=$CODE bash $B/scripts/run_rounds_replay.sh
PYTHONPATH=$CODE .venv/bin/python $B/scripts/measure.py $B/measures_touch_top_s2.json \
    T0=$G/next3_touch_T0_r0.canonical.h5 P5=$G/next3_touch_P5_r0.canonical.h5
.venv/bin/python $B/scripts/tables.py $B/measures_touch_top_s2.json T0="no hold" P5="paper top, 5 rows"
PYTHONPATH=$CODE .venv/bin/python $B/scripts/measure.py $B/measures_rounds.json \
    t0_off=$G/next3_rounds_t0_off.canonical.h5 t5_h0=$G/next3_rounds_t5_h0.canonical.h5 \
    p8_agent_r3=$G/p8_agent_arm_r3.canonical.h5
.venv/bin/python $B/scripts/tables_rounds.py $B/measures_rounds.json t0_off="no touch hold, off" t5_h0="defaults"
# hook-tip probe: records from the Phase 8 automatic round 3, run with the code of 28aeecf
python3 $B/scripts/probe_tip_records.py
CODE=<28aeecf copy> bash $B/scripts/run_probe_tip.sh
# off values against master
CODE=$CODE bash $B/scripts/run_identity.sh
CODE=$CODE bash $B/scripts/run_identity_rounds.sh
CODE=$CODE bash $B/scripts/run_identity_write.sh
.venv/bin/python $B/scripts/compare_write.py $B/identity/write_new_t0 $B/identity/write_master
.venv/bin/python $B/scripts/compare_episodes.py $G/next3_rounds_t0_off.canonical.h5 $G/p8_auto_arm.canonical.h5
.venv/bin/python $B/scripts/compare_runs.py $B/rounds/t0_off runs/realism/round1/brush_rounds/auto_arm arm
.venv/bin/python $B/scripts/compare_episodes.py $G/next3_touch_T0_r0.canonical.h5 $G/realism_lag_S1w6_r0.canonical.h5
```

The touch-depth variant of the hold (rows `touch/T<N>/`, `next3_touch_T<N>_r0`) is
`$B/scripts/touch_depth_variant.patch` applied to `ur3_draw/brush_planning/target_builder.py` of a snapshot, run with
`run_touch.sh N ...`.

Handle lean (Measurements → Handle lean; `MASTER` a `git archive 49a23c2` copy and `CODE` a frozen copy of the code
under test, each with `data` and `third_party` linked to the main checkout; the arm scripts take the GPU lock of
`PROJECT.md`):

```bash
T=runs/brush/tilt
G=data/generated/ur3
bash $T/scripts/lean0_cpu.sh master $MASTER; bash $T/scripts/lean0_cpu.sh w $CODE      # then cmp the outputs
bash $T/scripts/lean0_arm.sh master $MASTER; bash $T/scripts/lean0_arm.sh w $CODE
(cd $MASTER && MUJOCO_GL=egl PYTHONPATH=. $OLDPWD/.venv/bin/python scripts/check_brush.py episodes \
    --out $OLDPWD/$T/lean0/check_brush_master)      # and from $CODE into check_brush_w, under the GPU lock
.venv/bin/python $T/scripts/compare_canonical.py $G/tilt_lean0/yong_dragged_master.canonical.h5 \
    $G/tilt_lean0/yong_dragged_w.canonical.h5
.venv/bin/python $T/scripts/compare_canonical.py $G/tilt_lean0/yongwo_kin_master.canonical.h5 \
    $G/tilt_lean0/yongwo_kin_w.canonical.h5
PYTHONPATH=$CODE .venv/bin/python $T/scripts/probe_lean.py --mode ink --out $T/probe/ink   # code root: PYTHONPATH
cp $T/scripts/probe_lean.py $CODE/probe_lean_frozen.py && bash $T/scripts/probe_arm.sh $CODE $PWD/$T/probe/arm
for b in 0 10 20; do bash $T/scripts/cli_arm.sh $CODE $b 45; done
PYTHONPATH=$CODE .venv/bin/python $T/scripts/replay_lean.py $T/probe/replay_lean.md
PYTHONPATH=$CODE .venv/bin/python scripts/brush_episode_video.py $G/tilt_cli/lean20_az45.canonical.h5 ep_0 \
    "yong lean 20" $T/cli/yong_lean20.mp4
```

Stroke programs (`P=runs/brush/program`, `C=data/generated/ur3/phase5_glyph_cache`, `R` the repository root;
`$P/scripts/settings.py` defines the settings and reads the code at `CODE_ROOT`; `run_locked.sh <code copy> <log>
<program_glyphs.py arguments>` runs one arm invocation from a frozen copy of the code inside the shared GPU lock after
12,900 MiB are free; the master baseline is a `git archive 49a23c2` copy with `data` and `third_party` linked; the
check scripts run once per setting and source as below):

```bash
S="--brush configs/brush_dragged.json --contact-path --reverse-length 1 --return-length 1 --head-factor 1.2"
for t in 0.05 0.1 0.2; do
  .venv/bin/python scripts/program_glyphs.py export --chars 永我心天风大 --fonts makemeahanzi $S --tolerance-mm $t \
      --cache-dir $C --out-dir $P/tol_$t
  .venv/bin/python scripts/program_glyphs.py replay --brush configs/brush_dragged.json --cache-dir $C \
      --programs $P/tol_$t/programs/*.json --out-dir $P/tol_$t
done
cd $P/scripts
CODE_ROOT=$R $R/.venv/bin/python dense_check.py ../dense/agent_makemeahanzi.jsonl agent 永我心天风大你好世界 \
    makemeahanzi 0.07,0.15
CODE_ROOT=$R $R/.venv/bin/python macro_check.py ../macro/makemeahanzi.json 永我心天风大你好世界 makemeahanzi 0.07,0.15
CODE_ROOT=$R $R/.venv/bin/python simple_sweep.py ../simple/agent_makemeahanzi.jsonl agent 永我心天风大你好世界 \
    makemeahanzi 0.07 0.05,0.1,0.2,0.4
CODE_ROOT=$R $R/.venv/bin/python make_edits.py ../tol_0.2/programs/makemeahanzi_永_simple.json ../demo/programs
M=<master copy>
CODE_ROOT=$M PYTHONPATH=$M $R/.venv/bin/python plan_dump.py ../identity/plans_master/agent_makemeahanzi.npz agent \
    永我心天风大你好世界 makemeahanzi 0.07,0.15          # and with CODE_ROOT=$R into plans_worktree
$R/.venv/bin/python plan_compare.py ../identity/plans_master ../identity/plans_worktree
$R/.venv/bin/python compare_outputs.py ../identity      # after refine_glyphs.py auto --rounds 2 $S and
                                                        # write_glyphs.py --replay-only from both code roots
cd $R
bash $P/scripts/run_locked.sh <code copy> $P/logs/arm1.log arm --name prog1_arm1 --brush configs/brush_dragged.json \
    --cache-dir $C --out-dir $P/arm1 --programs $P/tol_0.2/programs/*_dense.json
bash $P/scripts/run_locked.sh <code copy> $P/logs/arm2.log arm --name prog1_arm2 --brush configs/brush_dragged.json \
    --cache-dir $C --out-dir $P/arm2 --programs $P/tol_{0.05,0.1,0.2}/programs/*_simple.json \
    $P/demo/programs/makemeahanzi_永_{foot_a,foot_e,foot_f,foot_g,lift_13}.json
.venv/bin/python $P/scripts/compare_arm.py data/generated/ur3/brush_program/prog1_arm1.canonical.h5 \
    data/generated/ur3/brush_refine/next3_touch_P5_r0.canonical.h5 0,1,2,3,4,5
(cd $P/scripts && CODE_ROOT=$R $R/.venv/bin/python foot_measure.py ../arm2 arm_prog1_arm2 makemeahanzi_永_simple \
    makemeahanzi_永_foot_g)
```

`prog1_arm1` also holds the simplified 0.2 mm programs and the 永 edits compiled with the arc rows of slow corner
samples not split (the variant measured under Stroke programs), `prog1_arm2` those with the split.

Agent rounds with stroke programs (`P=runs/brush/program_rounds`, `C` and `R` as above; scripts in `$P/scripts/`, run
with `PYTHONPATH=$R`; `CODE` is a frozen copy of the code the rounds ran with, a `git archive c8971e7` copy with `data`
and `third_party` linked; `run_round.sh` and `run_lean_check.sh` run each arm invocation inside the GPU lock):

```bash
S="--brush configs/brush_dragged.json --contact-path --reverse-length 1 --return-length 1 --head-factor 1.2"
.venv/bin/python scripts/program_glyphs.py export --chars 永我心天风大 --fonts makemeahanzi $S --tolerance-mm 0.1 \
    --cache-dir $C --out-dir $P/export
mkdir -p $P/rounds/programs
for c in 永 我 心 天 风 大; do cp $P/export/programs/makemeahanzi_${c}_simple.json $P/rounds/programs/makemeahanzi_${c}_r0.json; done
# lean wiring: lean-0 identity against master, constant-lean programs, replay and arm checks
bash $P/scripts/identity_lean0.sh $R <git archive 6616ad5 copy>
.venv/bin/python $P/scripts/compare_identity.py $P/identity/wired $P/identity/master
for b in 10 15; do PYTHONPATH=$R .venv/bin/python $P/scripts/make_lean_programs.py $P/lean_check/programs $b 45 \
    $P/export/programs/*_simple.json; done
PYTHONPATH=$R .venv/bin/python $P/scripts/lean_check.py replay
CODE=<copy> bash $P/scripts/run_round.sh 0          # round 0 on the arm, its replay and measures_r0.json
CODE=<copy> bash $P/scripts/run_lean_check.sh
.venv/bin/python $P/scripts/compare_r0_phase1.py; .venv/bin/python $P/scripts/lean_tables.py
# rounds 1-3: the agent's decisions agent_decisions/round<R>.json (read show_round.py, crop.py and the overlays of
# round R - 1 first), applied to round R - 1's programs, then the round on the arm
for r in 1 2 3; do
  (cd $P && PYTHONPATH=$R $R/.venv/bin/python scripts/apply_decisions.py $r)
  CODE=<copy> bash $P/scripts/run_round.sh $r
done
.venv/bin/python $P/scripts/tables.py; .venv/bin/python $P/scripts/primitive_counts.py
(cd $P/scripts && PYTHONPATH=$R:. $R/.venv/bin/python local_measures.py && PYTHONPATH=$R:. $R/.venv/bin/python record_feet.py)
.venv/bin/python $P/scripts/figure_rounds.py
bash $P/scripts/identity_arc_pose.sh $R     # the arc-pose change against the code of the rounds
```

Process diagnostics and variant trials (`Q=runs/brush/program_tools`, `C` and `R` as above; `CODE` a frozen
`git archive` copy of the code with `data` and `third_party` linked, `MASTER` one of `c181f19`; `run_locked.sh` runs an
arm invocation inside the GPU lock):

```bash
bash $Q/scripts/identity_cpu.sh $R $MASTER $Q/identity/cpu
S="--brush configs/brush_dragged.json --cache-dir $C"; P3=runs/brush/program_rounds/rounds/programs
PROGS=$(for c in 永 我 心 天 风 大; do echo $P3/makemeahanzi_${c}_r3.json; done)
bash $Q/scripts/run_locked.sh $MASTER $Q/logs/arm_id_master.log scripts/program_glyphs.py arm $S --name var1_id_master \
    --out-dir $Q/identity/arm_master --programs $PROGS
bash $Q/scripts/run_locked.sh $CODE $Q/logs/arm_id_new.log scripts/program_glyphs.py arm $S --name var1_id_new \
    --out-dir $Q/identity/arm_new --programs $PROGS
.venv/bin/python $Q/scripts/compare_arm.py data/generated/ur3/brush_program/var1_id_{master,new}.canonical.h5 \
    $Q/identity/arm_master/arm_var1_id_master $Q/identity/arm_new/arm_var1_id_new
.venv/bin/python scripts/program_glyphs.py process $S --out-dir $Q/r3 \
    --episodes data/generated/ur3/brush_program/prog3_r3.canonical.h5
(cd $Q/scripts && PYTHONPATH=$R $R/.venv/bin/python remaining_rows.py > ../r3/remaining_rows.txt)
(cd $Q/scripts && PYTHONPATH=$R $R/.venv/bin/python make_variants.py)
V=$Q/variants/programs; VARS="$V/makemeahanzi_永_r3.json $V/makemeahanzi_永_slow3.json $V/makemeahanzi_永_dwell2.json"
bash $Q/scripts/run_locked.sh $CODE $Q/logs/arm_var1_yong.log scripts/program_glyphs.py arm $S --name var1_yong \
    --variants --out-dir $Q/variants --programs $VARS
.venv/bin/python scripts/program_glyphs.py process $S --out-dir $Q/variants \
    --episodes data/generated/ur3/brush_program/var1_yong.canonical.h5
.venv/bin/python scripts/program_glyphs.py compose $S --out-dir $Q/variants --name mix \
    --choice $Q/variants/choice_mix.json --programs $VARS
bash $Q/scripts/run_locked.sh $CODE $Q/logs/arm_var1_yong_mix.log scripts/program_glyphs.py arm $S \
    --name var1_yong_mix --variants --out-dir $Q/variants --programs $V/makemeahanzi_永_r3.json $V/makemeahanzi_永_mix.json
(cd $Q/scripts && PYTHONPATH=$R $R/.venv/bin/python compare_composed.py > ../variants/compare_composed.txt)
```

Agent rounds with process diagnostics and variants (`V=runs/brush/program_rounds2`, `C` and `R` as above; scripts in
`$V/scripts/`, run with `PYTHONPATH=$R` from `$V`; `CODE` a frozen copy of the code made by `snapshot.sh`, `3775c91` for
round 0 and `ccfc731` for rounds 1-3; `run_round.sh`, `run_variants.sh` run each arm invocation inside the GPU lock):

```bash
mkdir -p $V/rounds/programs
for c in 永 我 心 天 风 大; do cp runs/brush/program_rounds/rounds/programs/makemeahanzi_${c}_r3.json \
    $V/rounds/programs/makemeahanzi_${c}_r0.json; done
# stroke options: every existing program compiles as before (two code copies)
PYTHONPATH=<copy of 3775c91> .venv/bin/python $V/scripts/compile_dump.py <dir A> runs/brush/program runs/brush/program_rounds \
    runs/brush/program_tools $V/rounds/programs
PYTHONPATH=$R .venv/bin/python $V/scripts/compile_dump.py <dir B> <the same directories>
.venv/bin/python $V/scripts/compare_dumps.py <dir A> <dir B>
cd $V
CODE=<copy> bash scripts/run_round.sh 0              # arm --process, replay, measures_r0.json, axis_lag_r0.txt
for r in 1 2 3; do
  PYTHONPATH=$R $R/.venv/bin/python scripts/profile.py arm_var2_r$((r - 1)) r$((r - 1)) rounds/profile_r$((r - 1)).json
  # the agent reads the process overlays and tables, profile_r<R-1>.json and text_crop.py views, then:
  PYTHONPATH=$R $R/.venv/bin/python scripts/decide_r$r.py && PYTHONPATH=$R $R/.venv/bin/python scripts/apply_variants.py $r
  [ $r = 2 ] && PYTHONPATH=$R $R/.venv/bin/python scripts/decide_r2.py f && PYTHONPATH=$R $R/.venv/bin/python scripts/apply_variants.py 2
  [ $r = 3 ] && PYTHONPATH=$R $R/.venv/bin/python scripts/decide_r3.py c && PYTHONPATH=$R $R/.venv/bin/python scripts/apply_variants.py 3
  CODE=<copy> bash scripts/run_variants.sh $r $PWD/rounds/programs/makemeahanzi_*_r$r?.json
  $R/.venv/bin/python scripts/choose.py $r             # the agent's choice: choice_r$r.py
  $R/.venv/bin/python scripts/choice_r$r.py && CODE=<copy> bash scripts/compose_round.sh $r
  CODE=<copy> bash scripts/run_round.sh $r
done
$R/.venv/bin/python scripts/interaction_noise.py 2; $R/.venv/bin/python scripts/tables.py
$R/.venv/bin/python scripts/figure_rounds.py
$R/.venv/bin/python scripts/compare_episodes.py $R/data/generated/ur3/brush_program/var2_r0.canonical.h5 \
    $R/data/generated/ur3/brush_program/var2_r1v.canonical.h5 "round 1 variant o"
```

Leaned footprint (`F=runs/brush/lean_footprint`; `MASTER` a `git archive 8c7d178` copy and `CODE` a frozen copy of
the code, both with `data` and `third_party` linked; `arm_check.sh` runs inside the GPU lock):

```bash
.venv/bin/python scripts/probe_footprint.py --brush configs/brush.json configs/brush_dragged.json \
    configs/brush_dragged_lean.json $F/configs/lean_no_width.json $F/configs/lean_tip_only.json \
    $F/configs/lean_section_only.json --out $F/probe --lean
bash $F/scripts/identity_cpu.sh $PWD $MASTER
.venv/bin/python $F/scripts/replay_lean_cfg.py configs/brush_dragged.json $F/replay/off.md       # PYTHONPATH=$PWD
.venv/bin/python $F/scripts/replay_lean_cfg.py configs/brush_dragged_lean.json $F/replay/on.md
.venv/bin/python $F/scripts/replay_lean_cfg.py $PWD/$F/configs/lean_no_width.json $F/replay/no_width.md
bash $F/scripts/arm_check.sh $MASTER master_off configs/brush_dragged.json 10
bash $F/scripts/arm_check.sh $CODE off configs/brush_dragged.json 10
bash $F/scripts/arm_check.sh $CODE on configs/brush_dragged_lean.json 10
bash $F/scripts/arm_check.sh $CODE on configs/brush_dragged_lean.json 0
bash $F/scripts/arm_check.sh $MASTER master_off configs/brush_dragged.json 0
G=data/generated/ur3/lean_footprint
T=runs/brush/tilt/scripts
.venv/bin/python $T/compare_canonical.py $G/master_off_lean10.canonical.h5 $G/off_lean10.canonical.h5
.venv/bin/python $T/compare_canonical.py $G/master_off_lean0.canonical.h5 $G/on_lean0.canonical.h5
.venv/bin/python scripts/brush_episode_video.py $G/on_lean10.canonical.h5 ep_0 "永 lean 10" $F/arm/on_lean10.mp4
```

Tilt techniques and the agent rounds with them (`T=$R/runs/brush/tilt_rounds`, `C` and `R` as above; scripts in
`$T/scripts/`, run with `PYTHONPATH=$R` from `$T` unless stated; `CODE` a frozen copy of the code made by `snapshot.sh`,
`MASTER` a `git archive 98a4ca9` copy, both with `data` and `third_party` linked; `run_round.sh`, `run_variants.sh` and
`run_locked.sh` run each arm invocation inside the GPU lock):

```bash
cd $T
# the depth rule against the model, and under a constant lean in the replay (code root as PYTHONPATH)
PYTHONPATH=$R $R/.venv/bin/python scripts/check_lean_depth.py
(cd $R && for b in brush_dragged_lean brush_dragged; do PYTHONPATH=$R .venv/bin/python $T/scripts/replay_lean_rule.py \
    configs/$b.json $T/check/replay_lean_rule_$b.md; done)
# defaults unchanged: compile, export and replay against master, the previous best on the arm
D="../program ../program_rounds ../program_tools ../program_rounds2 ../shape_score"
PYTHONPATH=$MASTER $R/.venv/bin/python scripts/compile_dump.py identity/dump_master $D
PYTHONPATH=$R $R/.venv/bin/python scripts/compile_dump.py identity/dump_branch $D
$R/.venv/bin/python scripts/compare_dumps.py identity/dump_master identity/dump_branch
P=$R/runs/brush/program_rounds2/rounds/programs; PROGS=$(echo $P/makemeahanzi_{永,我,心,天,风,大}_r3.json)
for x in master:$MASTER branch:$R; do (cd ${x#*:} && PYTHONPATH=${x#*:} $R/.venv/bin/python scripts/program_glyphs.py \
    export --chars 永风 --fonts makemeahanzi --size 0.07 --planner direction --contact-path --tolerance-mm 0.1 \
    --brush configs/brush_dragged.json --out-dir $T/identity/${x%%:*} --cache-dir $R/$C && \
    PYTHONPATH=${x#*:} $R/.venv/bin/python scripts/program_glyphs.py replay --process --brush configs/brush_dragged_lean.json \
    --out-dir $T/identity/${x%%:*} --cache-dir $R/$C --programs $PROGS); done
diff -rq identity/master identity/branch
bash scripts/run_locked.sh $CODE $T/logs/arm_identity.log scripts/program_glyphs.py arm --brush configs/brush_dragged.json \
    --name tilt_identity_var2r3 --out-dir $T/identity/arm --cache-dir $R/$C --programs $PROGS
$R/.venv/bin/python scripts/compare_r0.py $R/data/generated/ur3/brush_program/tilt_identity_var2r3.canonical.h5 \
    $R/data/generated/ur3/brush_program/var2_r3.canonical.h5
# round 0: the previous best with the leaned-footprint brush
mkdir -p rounds/programs; for c in 永 我 心 天 风 大; do cp $P/makemeahanzi_${c}_r3.json rounds/programs/makemeahanzi_${c}_r0.json; done
CODE=<copy> bash scripts/run_round.sh 0                # arm --process, replay, measures_r0.json, profile_r0.json
$R/.venv/bin/python scripts/compare_r0.py $R/data/generated/ur3/brush_program/tilt_r0.canonical.h5 \
    $R/data/generated/ur3/brush_program/var2_r3.canonical.h5
for r in 1 2 3; do
  # the agent reads the round's process overlays and tables, variants.md, the _shape.md rows, text_crop.py views and
  # (from round 2) lean_tracking.py, then:
  $R/.venv/bin/python scripts/decide_r$r.py && PYTHONPATH=$R $R/.venv/bin/python scripts/apply_variants.py $r
  PYTHONPATH=$R $R/.venv/bin/python scripts/lean_rates.py rounds/programs/*_r$r?.json
  CODE=<copy> bash scripts/run_variants.sh $r $PWD/rounds/programs/makemeahanzi_*_r$r?.json
  $R/.venv/bin/python scripts/choose.py $r               # the agent's choice: choice_r$r.py
  $R/.venv/bin/python scripts/choice_r$r.py && CODE=<copy> bash scripts/compose_round.sh $r
  CODE=<copy> bash scripts/run_round.sh $r
done
$R/.venv/bin/python scripts/lean_tracking.py $R/data/generated/ur3/brush_program/tilt_r1v.canonical.h5
$R/.venv/bin/python scripts/lean_tracking.py $R/data/generated/ur3/brush_program/tilt_r{2,3}v.canonical.h5
$R/.venv/bin/python scripts/compare_r0.py $R/data/generated/ur3/brush_program/tilt_r{3,2}.canonical.h5
$R/.venv/bin/python scripts/tables.py && $R/.venv/bin/python scripts/technique_table.py
$R/.venv/bin/python scripts/figure_rounds.py
# crops (crop.py ROUND CHAR X0 Y0 X1 Y1 --sub DIR --label LABEL --px-per-mm 24) for figure_crops.py's rows, then:
$R/.venv/bin/python scripts/figure_crops.py
```
