"""Run-through of brush writing on a sheet the workcell locates: several characters along a direction on a paper that
is placed off its nominal pose and moves a little after every stroke, with ink visits.

Usage: MUJOCO_GL=egl brush_sheet_run.py --chars 床前明月光疑 [--rows DIR] [--char-mm 40 --weight 1.0] --out DIR

- Scene: the brush (`configs/brush_dragged_lean.json`) with the ink station (`--station`), the paper where
  `--canvas` puts it (`configs/canvas_sheet.json`: 6 cm further along painter +y than `configs/canvas.json`,
  towards the middle of `cam_high`'s image).
- Paper: at `--initial` (dx mm, dy mm, dtheta deg) from its nominal pose; after every stroke it moves by a
  `PaperShift` (`--shift-xy` mm, `--shift-deg` deg, `--seed`). The ink stays on the paper (`PaperSheet`).
- Layout: `SheetLayout` (`--direction`, 100 mm canvases, `--pitch` and `--line-pitch` mm, `--per-line`).
- Rows: each character's saved 6-axis rows (`<rows>/ma_shan_zheng_<char>.npy`, canvas mm), split into strokes by
  the planned glyph's stroke index (`PlannedGlyphBuilder`): a stroke's segment is its planned descent (rows at most
  `APPROACH_MM` above the paper before its first row), its rows, and its lift to `LIFT_MM` above the paper
  (`stroke_segments`, by the rows' own depths); the planned moves in the air between strokes are left out.
- Per stroke: `SheetWriter.survey` above the stroke's start as the last estimate places it (`HOVER_HEIGHT`; `cam_high`
  at 1920 x 1080 with `PaperLocator`, the wrist camera at 1280 x 720 with `WristPaperLocator`), the stroke's rows mapped
  by a `GlyphFrame` of the character's cell and the new estimate, a transit to its first row, the rows, then the paper
  shift.
- Every `--ink-every` characters (before the next one) a visit to the ink station (`SheetWriter.visit_ink`).
- Paper height: the scene's paper is `--paper-offset` mm thicker than the controller assumes. With `--calibrate`
  camera or force, before the first character the paper is located from above its centre (`cam_high` trusted below
  `COARSE_RESIDUAL`), calibration lines are drawn on a free strip beside the em boxes (`HeightCalibration.place`,
  `HeightCalibrator`), the locators move to the estimated paper top (`SheetSession.set_paper_top`) and the rows map
  their depths from it (`GlyphFrame`). Without it the controller keeps the assumed paper top. A run's first survey
  (no estimate yet to compare a wrist reading with) trusts `cam_high` below `COARSE_RESIDUAL`.

Writes to `--out`:
- `log.jsonl`: one line per stroke: character, stroke, true and estimated pose, the source used, the cam_high
  residual, the wrist camera's error and whether it saw two sides, rows;
- `summary.json` (with `--calibrate`: the calibration's readings, both estimates and the paper top used);
- `sheet_final.png`: the last survey image;
- `paper_raster.png`: the ink raster in the paper's frame;
- `run.mp4`: `cam_high` (640 x 360) beside the wrist camera, every `--frame-every` rows at 30 fps, encoded by the
  ffmpeg binary of the BURGER LeRobot export; a caption names the phase (writing a stroke of character k, the survey
  pose that locates the paper, the ink station) and the count of ink visits.
"""

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.height_calibration import CalibrationSpec, HeightCalibration, HeightCalibrator
from ur3_draw.brush_pipeline.paper_shift import PaperShift, PaperShiftSettings
from ur3_draw.brush_pipeline.sheet_layout import DIRECTIONS, VERTICAL_RL, LayoutSpec, SheetLayout
from ur3_draw.brush_pipeline.sheet_session import SheetSession
from ur3_draw.brush_pipeline.sheet_writer import COARSE_RESIDUAL, INK, SURVEY, WRITE
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import WristCalibration
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
WRIST_CALIBRATION: str = "configs/wrist_view.json"
CALIBRATE: tuple[str, str, str] = ("none", "camera", "force")
SAVED_EM_MM: float = 70.0  # the em box of the saved rows
CANVAS_PER_EM: float = 100.0 / 70.0
OFFSET_PER_EM: float = 15.0 / 70.0
LIFT_MM: float = 1.0
APPROACH_MM: float = 3.0
FFMPEG: Path = REPO / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                       "binaries/ffmpeg-linux-x86_64-v9.0.2")


def stroke_segments(rows: np.ndarray, stroke_index: np.ndarray) -> list[tuple[int, int, int]]:
    """(stroke, first row, end row) per pressed segment of the rows: maximal runs of pressed rows (depth > 0) whose
    gaps never rise `LIFT_MM` above the paper, each from its descent (the rows before it at most `APPROACH_MM` above
    the paper) to its lift (the first row after it at least `LIFT_MM` above, included). The stroke is the most common
    planned stroke index of its pressed rows. The rows' own depths decide, so rows that press outside the planned
    stroke index (an optimised row may press a row early) are written; the planned moves in the air between
    segments are left out."""
    pressed = np.nonzero(rows[:, 2] > 0.0)[0]
    runs: list[list[int]] = []
    for i in pressed:
        if runs and not np.any(rows[runs[-1][-1]:i, 2] <= -LIFT_MM):
            runs[-1].append(int(i))
        else:
            runs.append([int(i)])
    out = []
    previous_end = 0
    for run in runs:
        start, end = run[0], run[-1] + 1
        while start > previous_end and -APPROACH_MM <= rows[start - 1, 2] <= 0.0:
            start -= 1
        while end < len(rows) and rows[end, 2] > -LIFT_MM:
            end += 1
        end = min(end + 1, len(rows))
        labels = stroke_index[run]
        labels = labels[labels >= 0]
        stroke = int(np.bincount(labels).argmax()) if len(labels) else -1
        out.append((stroke, start, end))
        previous_end = end
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chars", required=True)
    parser.add_argument("--rows", type=Path, help="saved 6-axis rows (70 mm em); the planner's rows when not given")
    parser.add_argument("--char-mm", type=float, default=SAVED_EM_MM, help="em box of a character, mm")
    parser.add_argument("--weight", type=float, default=1.0, help="scale of the pressed rows' depth")
    parser.add_argument("--canvas", default=CANVAS)
    parser.add_argument("--station", default=STATION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direction", choices=DIRECTIONS, default=VERTICAL_RL)
    parser.add_argument("--pitch", type=float, help="mm between characters along a line; 1.3 x --char-mm")
    parser.add_argument("--line-pitch", type=float, help="mm between lines; 1.25 x --char-mm")
    parser.add_argument("--per-line", type=int, default=3)
    parser.add_argument("--margin", type=float, nargs=2, default=(2.0, 2.0), help="mm (u, v)")
    parser.add_argument("--initial", type=float, nargs=3, default=(6.0, -4.0, 3.0), help="mm, mm, deg")
    parser.add_argument("--shift-xy", type=float, default=0.5, help="mm per axis per stroke")
    parser.add_argument("--shift-deg", type=float, default=0.3, help="deg per stroke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ink-every", type=int, default=3)
    parser.add_argument("--frame-every", type=int, default=3)
    parser.add_argument("--paper-offset", type=float, default=0.0, help="mm: the scene's paper thicker than assumed")
    parser.add_argument("--calibrate", choices=CALIBRATE, default="none")
    args = parser.parse_args()
    if args.rows is not None and args.char_mm != SAVED_EM_MM:
        raise SystemExit(f"saved rows are for {SAVED_EM_MM} mm em boxes: --char-mm {args.char_mm}")
    pitch = args.pitch if args.pitch is not None else 1.3 * args.char_mm
    line_pitch = args.line_pitch if args.line_pitch is not None else 1.25 * args.char_mm
    canvas_mm = CANVAS_PER_EM * args.char_mm
    args.out.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()
    t0 = time.perf_counter()

    frame_count = [0]
    caption = {"char": "", "stroke": 0, "visits": 0}
    labels = {WRITE: "write: char {char} stroke {stroke}", SURVEY: "hover 12 cm: locate the paper (cam_high)",
              INK: "ink station: dip and groom"}

    def on_frame(row: int) -> None:
        cam = rig.renderer.render(data, CAM_HIGH)
        wrist = rig.renderer.render(data, WRIST_CAMERA)
        image = Image.fromarray(np.concatenate([cam, wrist], axis=1))
        draw = ImageDraw.Draw(image)
        text = labels[writer.phase].format(**caption) + f"   | ink visits so far: {caption['visits']}"
        draw.rectangle([0, 0, 640, 22], fill=(0, 0, 0))
        draw.text((6, 5), text, fill=(255, 255, 255))
        image.save(frames_dir / f"{frame_count[0]:06d}.png")
        frame_count[0] += 1

    initial = SheetPose(args.initial[0] / 1000.0, args.initial[1] / 1000.0, math.radians(args.initial[2]))
    session = SheetSession(REPO, BRUSH, args.station, args.canvas, args.paper_offset / 1000.0, initial,
                           args.frame_every, on_frame)
    brush, station, cell, rig, writer = session.brush, session.station, session.cell, session.rig, session.writer
    data, size_xy, sheet = session.data, session.size_xy, session.sheet
    shift = PaperShift(PaperShiftSettings(args.shift_xy / 1000.0, math.radians(args.shift_deg)), args.seed)
    layout = SheetLayout(LayoutSpec(args.direction, canvas_mm, args.char_mm, OFFSET_PER_EM * args.char_mm, pitch,
                                    line_pitch, args.per_line, tuple(args.margin)),
                         (size_xy[1] * 1000.0, size_xy[0] * 1000.0))
    chars = list(args.chars)
    if not layout.fits(len(chars)):
        raise SystemExit(f"{len(chars)} characters do not fit the paper with this layout")

    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), canvas_mm, args.char_mm,
                                  OFFSET_PER_EM * args.char_mm)
    sources = GlyphSourceSet(REPO / "data/glyph_sources", ["ma_shan_zheng"], None)
    max_depth_mm = brush.max_depth * 1000.0
    log = open(args.out / "log.jsonl", "w")
    started = False
    located = False
    errors = []
    last_estimate = SheetPose(0.0, 0.0, 0.0)
    calibration_record: dict[str, object] = {}
    if args.calibrate != "none":
        writer.start(np.array([cell.paper_centre[0], cell.paper_centre[1], cell.paper_top + 0.12]), writer.vertical)
        started = True
        coarse = writer.survey(cell.paper_centre, last_estimate, COARSE_RESIDUAL)
        last_estimate, located = coarse.pose, True
        corners = np.array([layout.cell(k) for k in range(len(chars))]) + OFFSET_PER_EM * args.char_mm
        calibration = HeightCalibration.place(np.concatenate([corners, corners + args.char_mm], 1),
                                              session.paper_size_uv, CalibrationSpec())
        if calibration is None:
            raise SystemExit("no free strip beside the em boxes for the calibration lines")
        wrist = WristCalibration(**json.loads((REPO / WRIST_CALIBRATION).read_text()))
        origin = GlyphFrame(np.zeros(2), coarse.pose, cell.paper_centre, size_xy, cell.paper_top,
                            cell.canvas.pen_yaw, brush.max_depth * 1000.0)
        writer.phase = SURVEY
        estimate = HeightCalibrator(calibration, writer, origin, session.wrist_view, session.geometry,
                                    wrist.ink_grey / wrist.paper_grey).run()
        fit = estimate.camera if args.calibrate == "camera" else estimate.force
        session.set_paper_top(cell.paper_top + fit.offset_mm / 1000.0)
        calibration_record = {"levels_mm": estimate.levels_mm, "widths_mm": estimate.widths_mm,
                              "forces_n": estimate.forces, "camera_offset_mm": estimate.camera.offset_mm,
                              "force_offset_mm": estimate.force.offset_mm, "used": args.calibrate,
                              "rows": estimate.rows, "strip_start_uv_mm": calibration.start.tolist()}
    paper_top = session.paper_top
    for k, char in enumerate(chars):
        if k > 0 and k % args.ink_every == 0:
            writer.visit_ink(station)
            caption["visits"] += 1
        glyph = builder.build(sources.glyph("ma_shan_zheng", char))
        rows = glyph.rows.copy() if args.rows is None else np.load(args.rows / f"ma_shan_zheng_{char}.npy")
        if len(glyph.stroke_index) != len(rows):
            raise SystemExit(f"{char}: {len(rows)} rows, plan of {len(glyph.stroke_index)}")
        rows[:, 2] = np.where(rows[:, 2] > 0.0, rows[:, 2] * args.weight, rows[:, 2])
        for stroke, a, b in stroke_segments(rows, glyph.stroke_index):
            if not started:
                first = GlyphFrame(layout.cell(k), last_estimate, cell.paper_centre, size_xy, paper_top,
                                   cell.canvas.pen_yaw, max_depth_mm).tip(rows[a])
                writer.start(np.array([first[0], first[1], cell.paper_top + 0.12]), writer.vertical)
                started = True
            previous = GlyphFrame(layout.cell(k), last_estimate, cell.paper_centre, size_xy, paper_top,
                                  cell.canvas.pen_yaw, max_depth_mm)
            if located:
                result = writer.survey(previous.tip(rows[a])[:2], last_estimate)
            else:
                result = writer.survey(previous.tip(rows[a])[:2], last_estimate, COARSE_RESIDUAL)
                located = True
            estimate, residual = result.pose, result.cam_high_residual
            last_estimate = estimate
            truth = sheet.pose
            frame = GlyphFrame(layout.cell(k), estimate, cell.paper_centre, size_xy, paper_top,
                               cell.canvas.pen_yaw, max_depth_mm)
            targets = np.array([frame.tip(r) for r in rows[a:b]])
            orientations = [frame.orientation(r) for r in rows[a:b]]
            writer.phase = WRITE
            caption["char"], caption["stroke"] = str(k + 1), stroke + 1
            writer.transit(targets[0], orientations[0])
            writer.run(targets, orientations)
            err = [(estimate.x - truth.x) * 1e3, (estimate.y - truth.y) * 1e3,
                   math.degrees(estimate.theta - truth.theta)]
            errors.append(err)
            log.write(json.dumps({"char": char, "index": k, "stroke": stroke, "rows": int(b - a),
                                  "true_mm_deg": [truth.x * 1e3, truth.y * 1e3, math.degrees(truth.theta)],
                                  "estimate_mm_deg": [estimate.x * 1e3, estimate.y * 1e3,
                                                      math.degrees(estimate.theta)],
                                  "error_mm_deg": err, "source": result.source,
                                  "cam_high_residual_mm": residual * 1e3,
                                  "wrist_error_mm_deg": [(result.wrist.x - truth.x) * 1e3,
                                                         (result.wrist.y - truth.y) * 1e3,
                                                         math.degrees(result.wrist.theta - truth.theta)],
                                  "wrist_two_sides": result.wrist_two_sides, "survey_points_tried": result.tried})
                      + "\n")
            log.flush()
            sheet.move(*shift.sample())
        print(char, "done", writer.rows, "rows", f"{time.perf_counter() - t0:.0f} s", flush=True)
    log.close()
    writer.transit(np.array([cell.paper_centre[0] - 0.1, cell.paper_centre[1], cell.paper_top + 0.2]),
                   writer.vertical)
    final = writer.survey(np.array([cell.paper_centre[0] - 0.1, cell.paper_centre[1]]), last_estimate).image
    Image.fromarray(final).save(args.out / "sheet_final.png")
    mask = rig.ink.raster.mask()
    Image.fromarray(255 - mask).save(args.out / "paper_raster.png")
    e = np.array(errors)
    sources = [json.loads(line)["source"] for line in open(args.out / "log.jsonl")]
    summary = {"chars": "".join(chars), "rows": writer.rows, "strokes": len(errors), "ik_unconverged":
               writer.unconverged, "final_pose_mm_deg": [sheet.pose.x * 1e3, sheet.pose.y * 1e3,
                                                         math.degrees(sheet.pose.theta)],
               "estimate_error_mean_abs_mm_deg": np.abs(e).mean(0).tolist(),
               "estimate_error_max_abs_mm_deg": np.abs(e).max(0).tolist(), "args": {k: str(v) for k, v in
                                                                                   vars(args).items()},
               "ik_unconverged_by_phase": writer.unconverged_by_phase, "wall_s": time.perf_counter() - t0,
               "video_frames": frame_count[0], "ink_visits": caption["visits"],
               "sources": {s: sources.count(s) for s in set(sources)}, "paper_offset_mm": args.paper_offset,
               "paper_top_error_mm": (paper_top - cell.physical_paper_top) * 1e3, "calibration": calibration_record}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-framerate", "30", "-i", str(frames_dir / "%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out / "run.mp4")],
                   check=True)
    shutil.rmtree(frames_dir)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
