# Brush Pipeline

Brush writing on a sheet that the workcell locates by camera. The paper lies off its nominal pose on the table and
moves a little in the plane after every stroke. The characters follow a writing direction in the paper's frame, and
every few characters the brush visits an ink station.

Files:
- `ur3_draw/runtime/paper_sheet.py` (`PaperSheet`, `SheetPose`);
- `ur3_draw/runtime/paper_locator.py` (`PaperLocator`);
- `ur3_draw/brush_pipeline/`:
  - `paper_shift.py`;
  - `sheet_layout.py`;
  - `glyph_frame.py`;
  - `ink_visit.py`;
  - `height_calibration.py`;
  - `sheet_writer.py`, `sheet_session.py`;
  - `sheet_student.py`;
- `ur3_draw/config/ink_station_config.py`, `configs/ink_station.json`;
- `ur3_draw/scene/ink_station_spec.py`;
- `scripts/check_paper_sheet.py`, `scripts/brush_sheet_run.py`, `scripts/brush_height_calibration.py`,
  `scripts/brush_sheet_student.py`.

## Paper placement

The pipeline's paper lies 6 cm further along painter +y than that of `configs/canvas.json`: `configs/canvas_sheet.json`,
paper centre at painter (0.295, 0.06) m, towards the middle of `cam_high`'s image. `Workcell(..., canvas)` takes the
canvas config; every other script keeps `configs/canvas.json`.

Reach over the paper, moved along painter y:
- Points: 30 points within 1 cm of the edges and inside, brush vertical, 4 mm deep and 12 cm up.
- Script: `runs/brush_pipeline/hover_explore/paper_shift_reach.py`.
- Margin: the worst elbow margin to the start of the rig's elbow band (`RigLimits`).

| Shift | 0 | 4 cm | 6 cm | 8 cm | 10 cm |
|---|---|---|---|---|---|
| Worst elbow margin | 20.4° | 13.9° | 9.1° | 2.5° | −8.5° |

At every shift the same 5 of the 60 solves do not converge: the corner points 12 cm up.

## Paper sheet

`PaperSheet` owns the paper's in-plane pose: the shift of its centre from the nominal place and its turn about world
z.
- The paper geom follows the pose, and its texture with it.
- The brush ink's raster stays in the paper's frame. `BrushInk` stamps each footprint where it lies on the paper
  (`to_nominal`), so the ink moves with the paper.
- The compiler marks the paper geom as sharing its body's rotation (`geom_sameframe` 3), and `mj_kinematics` then
  ignores `geom_quat`. The sheet clears the mark, so turns reach the geom.

`DrawingRig` builds the sheet with the brush ink (`BrushInk.sheet`, nominal at first). With the sheet at its nominal
pose the ink is unchanged: `scripts/brush_learning_check_stepper.py --orientation --programs 6` gives 0 differing
pixels.

Check (`scripts/check_paper_sheet.py --out runs/paper_sheet/check_v1`):
1. A 40 mm line is written; the paper is moved by (15, −10) mm and 8°; a second line is written at the same world
   place.
2. `cam_high` renders at 1920 × 1080, the arm at the survey pose.
3. The raster's inked pixels are projected into the image and the rendered grey is read there (paper grey 0.585):

| Render | Grey at the ink, mapped by the sheet's pose | Mapped by the nominal pose |
|---|---|---|
| After line 1, paper nominal | 0.129 | 0.129 |
| After the move | 0.132 | 0.585 |
| After line 2 on the moved paper | 0.133 | 0.364 |

## Paper localization

`PaperLocator` takes one `cam_high` image:
1. `PaperView.corners` finds the corners (`docs/paper_view.md` → Method).
2. Each corner's ray meets the paper-top plane.
3. A least-squares 2-D rotation and shift (Procrustes, no scale) takes the nominal corners onto the four points.

The fixed camera's pose in the state stands for a calibrated extrinsic.

On the check's renders:
- nominal paper: (0.28, 0.03) mm and 0.001°;
- paper moved by (15, −10) mm and 8°: (15.29, −9.94) mm and 8.000°.

The corner residual is 0.25–0.28 mm RMS. The 0.28 mm along x is the near corners' bias of `PaperView.corners`: the
paper's side face facing the camera belongs to the paper's component (`docs/paper_view.md` → Measurements → Corners).

## Layout and glyph frame

`SheetLayout` places character k's 100 mm canvas in the paper's frame (u, v), u along world +y and v along +x at the
nominal pose, so glyphs stand upright as `cam_high` sees them:
- `vertical_rl`: columns from the right edge leftwards, each written top to bottom;
- `horizontal_lr`: rows from the top edge, each written left to right.

`GlyphFrame` maps a glyph's 6-axis canvas rows to tool-tip targets:
- Position: through the character's cell and the estimated paper pose.
- Orientation: the yaw is the pen yaw plus the twist plus the paper's estimated turn. The lean vector is turned by
  the same angle.

The glyph turns with the paper.

## Ink station

`configs/ink_station.json`:
- a dish of 25 mm radius at painter (0.295, −0.085) m, 15 mm beside the −y edge of the paper of
  `configs/canvas_sheet.json`;
- its rim 20 mm above the paper top.

The brush scene adds it as visual geoms (`InkStationSpecBuilder`, `Workcell(..., ink_station)`).

A visit (`visit_targets`, tool vertical):
1. up to 20 mm above the rim, across, and down 4 mm below the rim;
2. 6 rows held;
3. up to 1 mm above the rim and 15 mm across (the wipe);
4. up again.

Then `BrushInk.reset_bristles()` sets the footprint model back to straight bristles without contact, and the ink on
the paper is kept. The ink load is not modelled: the brush writes the same after a visit as before it.

## Hover localization

The paper is located before every stroke from a hover point above the stroke's start. The arm does not leave for a
far survey pose.

`WristPaperLocator` (`ur3_draw/runtime/wrist_paper_locator.py`) reads the wrist image:
1. Paper pixels: the largest bright component (Otsu threshold) outside the self mask, its holes filled. The written
   ink inside the paper is not an edge of the paper.
2. Edge pixels: the component's boundary at least 6 px from the self mask and the image border.
3. Each edge pixel's ray meets the paper-top plane (the camera pose from the joints and the hand-eye transform).
4. The rectangle's pose is fitted by robust least squares of the points' distances to its outline, from the last
   estimate.

The fit determines the pose only when the points lie on two non-parallel sides.

From 12 cm above 20 points over the paper (painter x 0.17–0.41 m, y −0.07 to +0.08 m; paper at (6, −4) mm and 3°;
`runs/brush_pipeline/hover_explore/locators.json`):
- `cam_high`:
  - fails at the two points nearest the camera, where the arm hides the paper's near corners;
  - gives a 4.04 mm corner residual at one point;
  - elsewhere errs by (+0.29, +0.04) mm and below 0.01°.
- The wrist camera:
  - sees two sides at 16 of the 20 points, where it errs by at most 0.30 mm and 0.10°;
  - at one of the points where it sees one side, it is 34 mm off.
- At every point one of the two gives a pose within 0.3 mm.
- 5 cm above the paper, `cam_high` fails where the brush merges with the outline's far edge.

`SheetWriter.survey(at_xy, guess)` tries hover points in order:
1. 12 cm above the next stroke's start;
2. 18 cm above it;
3. 12 cm above the paper's side towards the arm's base (painter x 0.17 m).

At each point it takes:
- `cam_high`'s pose when its corner residual is below 1 mm;
- otherwise the wrist camera's pose, when it sees two sides and lies within 3 mm and 1° of the last estimate (the
  paper moves about 0.5 mm per stroke).

## Paper height

The table's height is fixed; the paper's thickness is not, so the paper top may lie above or below the height the
controller assumes (`Workcell.paper_top`). The scene's paper is `Workcell.paper_offset` thicker than assumed; positive
offsets put the paper top higher.

Calibration (`height_calibration.py`):
- Lines: 8 lines at commanded depths −0.5 to 3.0 mm below the assumed paper top, 0.5 mm apart. Each is 26 mm long
  at 1 mm per row, lowered over 6 rows from 3 mm above the paper and lifted over 4. The lines lie 10 mm apart on a
  free strip of the paper: the first of the strips along the bottom, left, top and right edges that keeps 4 mm from
  the em boxes and 5 mm from the edges.
- A line pressed d below the true paper top is 2 `k_width` d wide once its press has settled, and the paper pushes
  the brush up with the contact stiffness × d (`BrushContact`). In the simulation both readings are linear in d by
  construction, and both are 0 at the paper top.
- Reading window: 11–23 mm along the line, past the press growth at its start and the release that follows (9.7 mm
  at 5 mm deep).
- Camera reading:
  - Pose: the tip 10 mm above the paper, placed so that the window's centre is imaged at pixel (640, 520). That is
    the image's middle column below the self mask, which covers it down to row 391: the camera's axis meets the
    paper next to the tip.
  - Grey: the cells of the window, ±3.5 mm across, read with `WristView` in the grey space of the session's wrist
    calibration (`SheetSession.wrist_calibration`; linear intensity for Isaac Sim's images).
  - Coverage: from the local paper grey (the median over bands 4–5 mm beside the line) and the ink-to-paper grey
    ratio of that calibration.
  - Width: the ink area over the window's length.
- Force reading: the sensor is tared in the air above the line's start; the reading is the mean tared normal force
  over the window's rows.
- Fit: a line through the readings of at least 0.4 mm or 0.05 N; the offset is minus its intercept.

`scripts/brush_height_calibration.py --out runs/brush_pipeline/height_calibration/grid`:
- Setup: paper at (6, −4) mm and 3° from its nominal pose; the strip beside the em boxes of the 20-character, 40 mm
  layout (bottom edge).
- Arm time: 686 rows (34.3 s).

| Paper offset (mm) | −0.3 | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Camera estimate error (mm) | +0.19 | −0.05 | −0.04 | −0.02 | +0.00 | −0.02 |
| Lines used by the camera fit | 5 | 6 | 7 | 8 | 8 | 8 |
| Force estimate error (mm) | +0.05 | +0.05 | +0.03 | +0.06 | +0.06 | +0.06 |

`ladder.png` plots the readings and the fits.
- Camera: the widths step by about 0.4 and 0.6 mm in turn between lines 0.5 mm apart, the raster's 0.25 mm pixels.
  The fit with the fewest lines errs most.
- Force: biased by +0.03 to +0.06 mm.

Paper localization depends on the paper top:
- `PaperLocator` meets `cam_high`'s corner rays with the assumed plane, and the corner residual grows with the
  offset: 0.06, 0.28, 0.67, 1.05, 1.44 and 1.83 mm at the offsets above. From 1 mm, `cam_high` fails the 1 mm bound.
- A run's first survey therefore trusts `cam_high` below `COARSE_RESIDUAL` (4 mm): there is no estimate yet for the
  wrist reading to be compared with.
- After the calibration the locators move to the estimated paper top (`SheetSession.set_paper_top`):

| Paper offset (mm) | −0.3 | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Corner residual (mm) | 0.07 | 0.29 | 0.54 | 0.78 | 1.01 | 1.27 |
| Pose error x, y (mm) | 0.34, 0.09 | 0.21, 0.01 | 0.49, 0.04 | 0.75, 0.07 | −0.21, 0.01 | −0.21, 0.01 |
| Source | `cam_high` | `cam_high` | `cam_high` | `cam_high` | wrist | wrist |

`Workcell.paper_offset` thickens the paper itself, and `cam_high`'s corners include the side face towards the camera
(Paper localization above). The x error of `cam_high` grows with that face: 0.21 mm at the nominal 0.5 mm, 0.75 mm at
1.5 mm.

Writing (`scripts/brush_sheet_run.py --chars 床前明 --char-mm 40 --per-line 5`, `runs/brush_pipeline/height_calibration/
write_*`):
- Reference: offset 0, no calibration.
- Comparison: the ink of each run against the reference's over the characters' region of the paper raster. The
  calibration lines lie outside that region.
- Shift: phase correlation of the two rasters.

| Run | Paper top error (mm) | Ink area / reference | IoU | Shift (mm) | IoU after the shift |
|---|---|---|---|---|---|
| offset 1 mm, not calibrated | −1.00 | 1.455 | 0.656 | 0.55, 0.75 | 0.665 |
| offset 1 mm, camera | −0.02 | 1.011 | 0.797 | 0.50, 0.00 | 0.970 |
| offset 1 mm, force | +0.09 | 0.962 | 0.729 | 0.65, 0.03 | 0.907 |
| offset 0, camera | −0.05 | 1.028 | 0.946 | 0.05, 0.00 | 0.946 |

- Effect: a 1 mm thicker paper widens the strokes by 45 %; with the camera's calibration the ink area is within 1 %.
- The IoU left after the camera's calibration is the shift: the `cam_high` pose error of the 1.5 mm thick paper.
- The uncalibrated run located the paper by the wrist camera in 23 of its 24 strokes.

## Character size and stroke weight

`scripts/brush_sheet_run.py`:
- `--char-mm`: the em box of a character, 70 mm by default.
  - The canvas is `--char-mm` / 0.7, with the em box 15 / 70 of it inside, as the brush-learning canvas places its
    70 mm em boxes.
  - Without `--rows` the rows are the planner's at that size (`PlannedGlyphBuilder`, scheme A). The planner sets
    each sample's depth from the font outline's local width.
  - The saved rows of scheme D are for 70 mm em boxes only.
- `--weight`: scales every pressed row's depth, and the stroke width follows the depth (the footprint widens with
  the depth in both brush models).
- The layout's pitch along a line and between lines default to 1.3 and 1.25 × `--char-mm`.
- `SheetLayout.fits` checks the em boxes against the paper.

`runs/brush_pipeline/weights.png`: 床前明 at 40 mm, weights 1.0, 0.7 and 1.3 (`runs/brush_pipeline/weight_*`).

## Writer and run

`SheetWriter` drives the right arm on the scene's servos, one IK target per row, warm-started:
- `survey`: the hover localization above.
- `transit`: straight up to 20 mm above the paper (or the current height), across, and down; at most 8 mm across and
  5 mm up or down per row.
- `visit_ink`: the station visit above.

`scripts/brush_sheet_run.py` writes characters from saved 6-axis rows (`<rows>/ma_shan_zheng_<char>.npy`), split by
their own depths (`stroke_segments`):
- A segment is a run of pressed rows whose gaps never rise 1 mm above the paper.
- It starts with its descent (the rows before it at most 3 mm above the paper) and ends with its lift.
- The planned moves in the air between segments are left out: the arm goes from the hover point straight down to the
  next segment.
- Optimised rows press up to 3 rows of a character outside the planned stroke index, so the depths decide rather
  than the index.

Per stroke:
1. survey, above the stroke's start as the last estimate places it;
2. map the stroke's rows by a `GlyphFrame` of the character's cell and the new estimate;
3. transit to the first row and run the rows;
4. move the paper by a `PaperShift` (Gaussian, `--shift-xy` mm per axis and `--shift-deg` per stroke).

Every `--ink-every` characters an ink visit precedes the next one.

`--paper-offset` (mm) makes the scene's paper thicker than assumed. `--calibrate camera` or `force` runs the
calibration (Paper height) before the first character, from a survey above the paper's centre, and maps the rows'
depths from the estimate.

Runs of 2026-12-01:
- Paper and layout, both runs:
  - the paper of `configs/canvas_sheet.json` starts at (6, −4) mm and 3° from its nominal pose;
  - shifts of σ 0.5 mm and 0.3° per stroke;
  - vertical right-to-left columns;
  - an ink visit every 3 characters.
- `run_70mm`: `--chars 床前明月光疑 --rows runs/brush_learning/six_axis/rl/smooth/poem_own_width/rows`, scheme D's
  own-width rows (`docs/brush_learning.md` → Own-width targets), 70 mm, 3 per column.
- `poem_40mm`: `--chars 床前明月光疑是地上霜举头望明月低头思故乡 --char-mm 40 --per-line 5`, the planner's rows,
  40 mm, 5 per column, 52 mm apart along a column and 50 mm between columns.

| Measure | `run_70mm` | `poem_40mm` |
|---|---|---|
| Characters, segments | 6, 48 | 20, 153 |
| Rows (arm time at 20 Hz) | 4,928 (246 s) | 14,451 (723 s) |
| Rows of the segments | 1,717 (34.8 %) | 4,426 (30.6 %) |
| Ink visits | 1 | 6 |
| Pose source (`cam_high` / wrist) | 40 / 8 | 129 / 24 |
| Hover points tried | the first every time | the first every time |
| Pose estimate error, mean (x, y mm; deg) | 0.284, 0.065; 0.010 | 0.274, 0.054; 0.009 |
| Pose estimate error, max | 0.48, 0.91; 0.13 | 0.37, 0.46; 0.10 |
| IK solves that did not converge | 0 | 0 |
| Wall time | 34 s | 96 s |

The rest of the rows are the hovers, the transits and the ink visits.

Outputs per run (`runs/brush_pipeline/<run>/`):
- `sheet_final.png`: the last `cam_high` image;
- `paper_raster.png`: the ink in the paper's frame;
- `run.mp4`: `cam_high` beside the wrist camera, every 3rd row at 30 fps, with a caption naming the phase and the
  ink visits so far;
- `log.jsonl`: per segment the true and estimated poses, the source, both readings and the hover points tried.

## Sensed student on the sheet

`SheetStudent` (`sheet_student.py`) writes one glyph closed loop with the sensed student (`docs/brush_learning.md` →
Sensed observation). Every input comes from the workcell's sensors and the controller's own estimates:
- pose: the tool-tip site and its orientation from the joints, mapped to the canvas by `GlyphFrame.row`, the inverse
  of `GlyphFrame.tip` and `orientation`, with the estimated paper pose and the calibrated paper top;
- state: the world z of the tared wrist force reading, zeros for the bristle internals, and the pose's depth and lean;
- patches: the wrist render (1280 × 720, the paper texture uploaded before each render) read by `WristView` with the
  session's ink calibration (`SheetSession.wrist_calibration`: `configs/wrist_view.json` for MuJoCo's images,
  `configs/wrist_view_isaac.json` for Isaac Sim's, `docs/wrist_view.md` → Reading) on the context and fovea cells,
  mapped to world by `GlyphFrame.world_xy`;
- action: added to the pose, as with the anchor "actual" of `ArmBrushStepper`.
The simulated brush, the ink raster and the true paper pose are read only for scoring. The scene's brush is the one the
student was trained on.

`scripts/brush_sheet_student.py --char 孩 --out runs/brush_pipeline/sensed_glyph/孩` (2026-12-02):
- Setup:
  - the paper at (6, −4) mm and 3° from its nominal pose and 1 mm thicker than assumed; it does not move during the
    run;
  - 孩 (held out from the student's training) in the first cell of a vertical layout, 70 mm em box.
- Steps:
  1. survey above the paper's centre;
  2. the height calibration read by the wrist camera;
  3. survey above the glyph's first pressed row;
  4. the student, 736 rows (36.8 s at 20 Hz).
- Whole run: 1,566 rows and 21 s of wall time, with no unconverged IK solve.

| Measure | Value |
|---|---|
| Paper pose error (x, y mm; deg), `cam_high` | +0.75, +0.07; 0.001 |
| Paper top error (mm) | −0.02 |
| IoU against the target (precision / recall) | 0.704 (0.897 / 0.767) |
| IoU after the best shift of the ink, 3 px (0.75 mm) along the rows | 0.771 |
| Ink area / target area | 0.855 |
| The same student on 孩 in the GPU rollout (nominal paper, ideal tracking) | 0.872 |

- The 0.75 mm offset is `cam_high`'s x error on 1.5 mm thick paper (ISSUE-077): the raster's rows run along world x.
- After the shift the strokes are thinner than the target: the ink covers 0.855 of the target's area.

Outputs: `run.mp4` (`cam_high` | wrist camera | the glyph's cell: target grey, ink inside black, ink outside red),
`glyph.png`, `sheet_final.png`, `summary.json`.

## Camera calibration

The controller's camera poses are its own estimates, apart from the scene's cameras (`SheetSession`):
- `cam_high_pose`, the world pose of `cam_high`;
- `hand_eye`, the wrist camera in the flange frame;
- `geometry`, the wrist camera in the tool-tip frame with its self mask.

They come from the model and `configs/wrist_geometry.npz` before `camera_offsets` (`CameraOffset`: a translation and
a rotation in the camera's frame) move the scene's cameras. `PaperLocator(camera_pose)` and `WristView(hand_eye)`
use the estimates. `set_cameras` replaces them.

`SheetCameraCalibration(session, depth).run()` (`sheet_camera_calibration.py`) runs before anything is written:
1. Hand-eye shots: eight poses over points (±40, ±30) mm from the paper's centre, at 0.12 and 0.18 m above the
   assumed paper top. The yaw changes by −60°, −20°, +20° and +60° and the handle leans 20° towards four azimuths.
   At each pose the wrist camera's colour image, its measured depth (`DepthRenderer`, `configs/wrist_depth.json`)
   and the flange pose are recorded.
2. `HandEyeCalibrator.fit` (`hand_eye_calibration.py`):
   - per shot, the table plane is fitted by RANSAC within 20 mm of the plane the estimates predict, which drops the
     floor and the objects on the table;
   - the robot mask is the pixels more than 10 mm in front of the plane in every shot;
   - the paper's edge pixels are taken from the bright component on the plane; their rays meet the plane;
   - robust least squares over the hand-eye change, the paper pose and top, and the depth scale, all bounded. Each
     edge point's distance to the paper's outline and height above the top, and each plane normal's tilt, are the
     residuals.
3. `cam_high`: an image with the tip 12 cm above the paper's centre; `PaperView.corners`; PnP of the corners from the
   fitted paper pose (`CamHighCalibrator`, weak priors). After the height calibration the PnP runs again with the
   corners on the calibrated paper top (`refit_cam_high`).

The rotations about several axes are needed. With the yaw within ±20° and a 10° lean, the hand-eye position and the
paper's shift traded off: the fit placed the paper 22 mm off with an edge RMS of 0.47 mm.

Check (`scripts/brush_camera_calibration.py --out runs/brush_pipeline/camera_calibration/v1`, 2026-12-03):
- Offsets: `cam_high` (5, −3, 4) mm and (0.3, −0.2, 0.25)°; the wrist camera (1, −0.5, 0.5) mm and (0.4, 0.2,
  −0.2)°.
- Paper: at (6, −4) mm and 3°, 1 mm thicker than assumed.

| Measure | Before | After |
|---|---|---|
| Hand-eye error (mm, deg) | 1.22, 0.49 | 0.61, 0.06 |
| `cam_high` pose error (mm, deg) | 7.07, 0.44 | 3.64, 0.20 |
| Paper pose located by `cam_high` from the same image (x, y mm; deg) | +0.63, −7.61; −0.21 | +0.22, +0.09; −0.04 |

- The hand-eye fit:
  - the paper pose to (+0.23, +0.10) mm and −0.04°;
  - the paper top 0.97 mm low, because the plane mixes the table and the paper;
  - the depth scale 1.0127 against the injected 1.014.
- The pose of `cam_high` keeps 3.6 mm of error, but its map of the paper plane into the image is right: the paper
  is located within 0.24 mm.
- The depth self mask has 211,415 px against the scene's 212,399; 1,329 of the scene's are missing from it.

The glyph run with the same offsets (`brush_sheet_student.py --char 孩 ...`, `runs/brush_pipeline/
camera_calibration/{uncalibrated,calibrated}/`):

| Run | Paper pose error (x, y mm; deg) | Paper top error (mm) | IoU (precision / recall) |
|---|---|---|---|
| Cameras exact (section above) | +0.75, +0.07; 0.001 | −0.02 | 0.704 (0.897 / 0.767) |
| Offsets, no calibration | +1.75, −7.20; −0.21 | −0.05 | 0.192 (0.343 / 0.303) |
| Offsets, `--calibrate-cameras` | +0.22, +0.09; −0.04 | +0.15 | 0.742 (0.946 / 0.775) |

- The calibrated run beats the run with exact cameras. `cam_high`'s PnP matches its detected corners to the corners
  the wrist camera measured, so the 0.75 mm bias of the thick paper's side face (ISSUE-077) goes into the fitted pose.
- The whole calibrated run takes 1,800 rows and 54 s of wall time.

Re-rendering: `--record-scene` (`SceneReplayRecorder`) records every visible geom's pose, the paper raster and the
footprint per video frame. `experiments/engine_compare/isaac_scene_render.py` renders the same frames in Isaac Sim
(`docs/engine_comparison.md` → Isaac Sim re-render of a sheet run).

## Saved rows on the sheet

`SheetRowsFollower` (`sheet_rows_follower.py`) writes one glyph from saved rows (T, 6, canvas mm), open loop, in the
`GlyphFrame` of the estimated paper pose and the calibrated paper top. The rows are resampled linearly to `stretch`
steps per saved row, so the arm writes the same path `stretch` times slower. Nothing is read from the simulated brush,
the ink raster or the true paper pose; the joints give the poses it returns.

`scripts/brush_sheet_student.py --char 孩 --rows <scheme D rows> --stretch k --calibrate-cameras` with the camera
offsets of section Camera calibration (`runs/brush_pipeline/rows_glyph/`, 2026-12-03). Rows: scheme D's 孩
(`runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/`, 702 rows, 0.976 whole glyph under
ideal tracking in the GPU stepper). The scene's brush is the one the rows were optimised on.

| Run | Glyph arm time (s) | IoU (precision / recall) |
|---|---|---|
| Offsets, no calibration, stretch 3 | 106.9 | 0.239 (0.371 / 0.401) |
| `--calibrate-cameras`, stretch 1 | 36.8 | 0.786 (0.925 / 0.840) |
| `--calibrate-cameras`, stretch 2 | 71.9 | 0.873 (0.957 / 0.909) |
| `--calibrate-cameras`, stretch 3 | 106.9 | 0.876 (0.931 / 0.936) |
| The sensed student, `--calibrate-cameras` (section Camera calibration) | 36.8 | 0.742 (0.946 / 0.775) |

- At the saved speed the servos lag the rows and the strokes come out narrow (recall 0.840).
- Iterative learning control from dry runs 10 mm above the paper (the next command corrected by the last run's
  tracking error, shifted 0–2 steps forward, 3 dry runs, stretch 1) gave 0.446–0.501. The dry runs' RMS xy tracking
  error was 1.94 mm before the first correction and 0.56–2.03 mm after.
- Calibrated runs: paper pose error +0.22, +0.09 mm, −0.04°; paper top error +0.15 mm.

## Stroke-model glyphs on the sheet

Each design's strokes go through `smp3c` (`docs/stroke_net.md`) one stroke at a time: knots → rows → `GlyphWriter`
(air moves between strokes) → canvas rows (T, 6 mm), 70 mm em. The rows are placed by a rigid transform only (no
scaling) into the glyph's cell and followed by `SheetRowsFollower` as in section Saved rows on the sheet, after the
camera calibration, the coarse paper survey and the height calibration (on a strip free of every em box), with a
survey above each glyph's first pressed row. Scene: the camera offsets of section Camera calibration, the paper at
(6, −4) mm and 3°, 1 mm thicker than assumed; stretch 2; 20 Hz control.

Twin: the same canvas rows replayed under ideal tracking by the exact stepper (`scripts/stroke_net_eval.py`).

| Run (2026-12-04) | Glyph, design | Twin IoU | Sheet IoU (precision / recall) | Glyph arm time (s) |
|---|---|---|---|---|
| `runs/brush_sheet/yong_demo/` | 永, Make Me a Hanzi on LXGW WenKai | — | 0.899 (0.971 / 0.924) | 30.6 |
| `runs/brush_sheet/yong3/` | 永, Make Me a Hanzi on LXGW WenKai | 0.967 | 0.894 (0.960 / 0.928) | 30.6 |
| | 永, registered onto Ma Shan Zheng | 0.951 | 0.896 (0.961 / 0.930) | 28.7 |
| | 永, registered onto Zhi Mang Xing | 0.774 | 0.683 (0.824 / 0.799) | 31.1 |
| `runs/brush_sheet/yong_agent/` | 永, Make Me a Hanzi on LXGW WenKai | 0.967 | 0.894 (0.960 / 0.928) | 30.6 |
| | 永, agent-written, Ma Shan Zheng reference | 0.923 | 0.834 (0.939 / 0.883) | 28.5 |
| | 永, agent-written, Zhi Mang Xing reference | 0.908 | 0.807 (0.941 / 0.850) | 28.7 |

- Twin to sheet: −0.055 to −0.101 per glyph; recall falls more than precision (servo lag at stretch 2).
- The registered Zhi Mang Xing 永 is already 0.774 in the twin (strokes alone 0.902 / 0.858 / 0.858 / 0.670 / 0.585):
  the registration splits the cursive glyph across Make Me a Hanzi's five strokes (stroke 3's median runs along a
  hairline while its region is a separate block; stroke 4 is the zig-zag 捺 begun in stroke 3's block). The
  agent-written designs are in `docs/mask_writer.md` → Agent-written designs.
- Three-glyph runs: paper top error +0.06 mm; 81 IK solves unconverged, all in the survey phase; 2,924–2,978 rows
  (146–149 s of arm time); 21–22 s of simulation wall time.
- Each run records the scene every row (`run/scene/`) for the Isaac re-render (`docs/isaac_rendering.md`).
