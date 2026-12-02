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
  - `sheet_writer.py`;
- `ur3_draw/config/ink_station_config.py`, `configs/ink_station.json`;
- `ur3_draw/scene/ink_station_spec.py`;
- `scripts/check_paper_sheet.py`, `scripts/brush_sheet_run.py`.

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
