"""Paper-height calibration on the arm at several paper offsets (`HeightCalibrator`,
`ur3_draw/brush_pipeline/height_calibration.py`).

Usage: MUJOCO_GL=egl brush_height_calibration.py --out DIR [--offsets -0.3 0 0.5 1 2]

Per offset (mm; the scene's paper that much thicker than the controller assumes, `Workcell.paper_offset`) a fresh
`SheetSession` (`configs/canvas_sheet.json`, the paper at `--initial` from its nominal pose):
1. the strip: `HeightCalibration.place` beside the em boxes of the layout of `--chars-count` characters (`--char-mm`,
   `--per-line`, vertical right to left, the defaults of `brush_sheet_run.py`);
2. the paper located from a hover above the paper's centre (`SheetWriter.survey`, `cam_high` trusted below a corner
   residual of `COARSE_RESIDUAL`, `sheet_writer.py`: the paper top is not known yet);
3. the calibration (`HeightCalibrator.run`);
4. the locators moved to the camera's estimate of the paper top (`SheetSession.set_paper_top`) and the paper located
   again (the default corner residual bound).
Writes `<out>/summary.json` (per offset: the widths and forces per line, both fits, their offset estimates and errors,
the pose errors and corner residuals of both surveys, the rows taken), `<out>/ladder.png` (widths and forces against
the commanded depth with the fits) and the inspection image of every line of the first offset
(`<out>/inspect_<offset>_<k>.png`).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.height_calibration import CalibrationSpec, HeightCalibration, HeightCalibrator
from ur3_draw.brush_pipeline.sheet_layout import VERTICAL_RL, LayoutSpec, SheetLayout
from ur3_draw.brush_pipeline.sheet_session import SheetSession
from ur3_draw.brush_pipeline.sheet_writer import COARSE_RESIDUAL
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import WristCalibration
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
WRIST_CALIBRATION: str = "configs/wrist_view.json"
CANVAS_PER_EM: float = 100.0 / 70.0
OFFSET_PER_EM: float = 15.0 / 70.0
COLOURS: tuple[tuple[int, int, int], ...] = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
                                             (148, 103, 189), (140, 86, 75))


def ladder_figure(results: list[dict], path: Path) -> None:
    """Two panels (width, force) against the commanded depth: points per line, the fitted lines down to 0."""
    w, h, pad = 520, 360, 50
    image = Image.new("RGB", (2 * w, h), "white")
    draw = ImageDraw.Draw(image)
    levels = np.array(results[0]["levels_mm"])
    x0, x1 = min(levels.min(), -max(r["offset_mm"] for r in results)) - 0.3, levels.max() + 0.2
    for panel, (key, fit_key, unit) in enumerate((("widths_mm", "camera", "mm"), ("forces_n", "force", "N"))):
        top = max(max(r[key]) for r in results) * 1.1
        ox = panel * w

        def px(x: float, y: float) -> tuple[float, float]:
            return (ox + pad + (x - x0) / (x1 - x0) * (w - 2 * pad), h - pad - y / top * (h - 2 * pad))

        draw.line([px(x0, 0.0), px(x1, 0.0)], fill=(160, 160, 160))
        draw.line([px(x0, 0.0), px(x0, top)], fill=(160, 160, 160))
        for tick in np.arange(np.ceil(x0), x1 + 1e-9, 1.0):
            draw.text(px(tick, 0.0), f"{tick:+.0f}", fill=(80, 80, 80))
        draw.text((ox + pad, 8), f"{'line width read by the wrist camera' if panel == 0 else 'mean normal force'} "
                  f"({unit}), max {top / 1.1:.2f}", fill=(0, 0, 0))
        draw.text((ox + pad, h - 18), "commanded depth below the assumed paper top (mm)", fill=(0, 0, 0))
        for n, r in enumerate(results):
            colour = COLOURS[n % len(COLOURS)]
            for x, y in zip(r["levels_mm"], r[key]):
                cx, cy = px(x, y)
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=colour)
            fit = r[fit_key]
            if math.isfinite(fit["offset_mm"]):
                a = -fit["offset_mm"]
                draw.line([px(a, 0.0), px(x1, fit["slope"] * (x1 - a))], fill=colour, width=1)
            draw.text((ox + w - 170, 30 + 14 * n), f"offset {r['offset_mm']:+.1f} mm", fill=colour)
    image.save(path)


def em_boxes(char_mm: float, per_line: int, count: int, paper_size_uv: tuple[float, float]) -> np.ndarray:
    canvas = CANVAS_PER_EM * char_mm
    layout = SheetLayout(LayoutSpec(VERTICAL_RL, canvas, char_mm, OFFSET_PER_EM * char_mm, 1.3 * char_mm,
                                    1.25 * char_mm, per_line, (2.0, 2.0)), paper_size_uv)
    corners = np.array([layout.cell(k) for k in range(count)]) + OFFSET_PER_EM * char_mm
    return np.concatenate([corners, corners + char_mm], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offsets", type=float, nargs="+", default=[-0.3, 0.0, 0.5, 1.0, 2.0], help="mm")
    parser.add_argument("--initial", type=float, nargs=3, default=(6.0, -4.0, 3.0), help="mm, mm, deg")
    parser.add_argument("--char-mm", type=float, default=40.0)
    parser.add_argument("--per-line", type=int, default=5)
    parser.add_argument("--chars-count", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wrist = WristCalibration(**json.loads((REPO / WRIST_CALIBRATION).read_text()))
    spec = CalibrationSpec()
    results = []
    for n, offset in enumerate(args.offsets):
        t0 = time.perf_counter()
        initial = SheetPose(args.initial[0] / 1000.0, args.initial[1] / 1000.0, math.radians(args.initial[2]))
        session = SheetSession(REPO, BRUSH, STATION, CANVAS, offset / 1000.0, initial, 1000000, lambda row: None)
        cell, writer = session.cell, session.writer
        boxes = em_boxes(args.char_mm, args.per_line, args.chars_count, session.paper_size_uv)
        calibration = HeightCalibration.place(boxes, session.paper_size_uv, spec)
        if calibration is None:
            raise SystemExit("no free strip for the calibration lines")
        max_depth_mm = session.brush.max_depth * 1000.0
        nominal = GlyphFrame(np.zeros(2), SheetPose(0.0, 0.0, 0.0), cell.paper_centre, session.size_xy,
                             cell.paper_top, cell.canvas.pen_yaw, max_depth_mm)
        middle_uv = calibration.origin(0) + 0.5 * (calibration.origin(calibration.count - 1) - calibration.origin(0))
        middle = nominal.world_xy(middle_uv)
        writer.start(np.array([middle[0], middle[1], cell.paper_top + 0.12]), writer.vertical)
        survey = writer.survey(cell.paper_centre, SheetPose(0.0, 0.0, 0.0), COARSE_RESIDUAL)
        frame = GlyphFrame(np.zeros(2), survey.pose, cell.paper_centre, session.size_xy, cell.paper_top,
                           cell.canvas.pen_yaw, max_depth_mm)
        calibrator = HeightCalibrator(calibration, writer, frame, session.wrist_view, session.geometry,
                                      wrist.ink_grey / wrist.paper_grey)
        estimate = calibrator.run()
        truth = session.sheet.pose
        session.set_paper_top(cell.paper_top + estimate.camera.offset_mm / 1000.0)
        refined = writer.survey(cell.paper_centre, survey.pose)

        def pose_error(pose: SheetPose) -> list[float]:
            return [(pose.x - truth.x) * 1e3, (pose.y - truth.y) * 1e3, math.degrees(pose.theta - truth.theta)]
        if n == 0:
            for k, image in enumerate(calibrator.images):
                Image.fromarray(image).save(args.out / f"inspect_{offset:+.1f}_{k}.png")
        row = {"offset_mm": offset, "strip_start_uv_mm": calibration.start.tolist(),
               "strip_along": calibration.along.tolist(), "survey_source": survey.source,
               "levels_mm": estimate.levels_mm, "widths_mm": estimate.widths_mm, "forces_n": estimate.forces,
               "seen": estimate.seen,
               "camera": {"offset_mm": estimate.camera.offset_mm, "slope": estimate.camera.slope,
                          "used": estimate.camera.used, "error_mm": estimate.camera.offset_mm - offset},
               "force": {"offset_mm": estimate.force.offset_mm, "slope": estimate.force.slope,
                         "used": estimate.force.used, "error_mm": estimate.force.offset_mm - offset},
               "coarse_pose_error_mm_deg": pose_error(survey.pose),
               "coarse_residual_mm": survey.cam_high_residual * 1e3,
               "refined_pose_error_mm_deg": pose_error(refined.pose),
               "refined_residual_mm": refined.cam_high_residual * 1e3, "refined_source": refined.source,
               "rows": estimate.rows, "arm_s": estimate.rows / 20.0, "ik_unconverged": writer.unconverged,
               "wall_s": time.perf_counter() - t0}
        results.append(row)
        print(json.dumps({k: row[k] for k in ("offset_mm", "camera", "force", "arm_s")}), flush=True)
    (args.out / "summary.json").write_text(json.dumps({"spec": spec.__dict__, "runs": results}, indent=1) + "\n")

    ladder_figure(results, args.out / "ladder.png")

if __name__ == "__main__":
    main()
