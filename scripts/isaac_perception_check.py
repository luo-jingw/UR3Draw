"""Each perception step of the calibrated sheet run measured against the scene's truth, on MuJoCo or Isaac Sim images.

Usage: MUJOCO_GL=egl .venv/bin/python scripts/isaac_perception_check.py --out DIR [--renderer isaac] [--char 武]

Scene and run as `scripts/brush_sheet_student.py --rows <rows> --stretch 3 --calibrate-cameras` with its camera
offsets (`cam_high` 5, −3, 4 mm and 0.3°, −0.2°, 0.25°; wrist 1, −0.5, 0.5 mm and 0.4°, 0.2°, −0.2°), the paper at
(6, −4) mm and 3° from its nominal pose and 1 mm thicker than assumed. Steps and what is measured:
1. camera calibration (`SheetCameraCalibration`): the `cam_high` paper corners found by `PaperView.corners` against
   the paper's top corners projected through the true `cam_high` pose (px); the hand-eye and `cam_high` pose errors;
   the hand-eye fit's paper pose, paper top, depth scale, edge RMS and points; the PnP RMS;
2. the first survey (above the paper's centre): the `cam_high` and wrist estimates of the paper pose against the
   true pose, and the source used;
3. the height ladder (`HeightCalibrator`, the session's `wrist_calibration`): the paper top error, the line widths
   read and the true ones (the raster in each line's reading window), the lines used; then `cam_high` fitted again on
   that paper top: its pose error;
4. the survey before writing: as step 2;
5. the glyph: the saved rows `--rows` followed `--stretch` times slower (`SheetRowsFollower`); every `--ink-every` rows
   the wrist image is read into a `PaperInkMap` (`WristView` with the calibrated hand-eye and paper top); at the end
   the map against the true ink of the glyph's cell (IoU, the share of the ink it holds, the share of its ink that is
   not ink) and the glyph's IoU against its target;
6. photometry, on the same wrist images: every `PHOTO_STEP`-th cell of each read window, read through the true camera
   pose and the true paper pose and top; of the cells whose paper point the camera really sees (`mj_multiRay`, first
   hit on the paper within `SURFACE_TOL`), the median grey of those without ink (paper) and with ink (ink) in the
   true raster, in the grey of the encoded values and of the linear intensity: the `WristCalibration` these images
   give (`--write-calibration FILE` writes it in the grey space of the session's calibration).
`--video-every N` also renders the sheet run's video frames (`video_renderer`: `cam_high` and the wrist camera) every
N rows throughout, as `brush_sheet_student.py` does; they are not used. `--video-with survey` renders them at the
survey sizes instead (`survey_renderer`).
Writes `<out>/summary.json`, `<out>/corners.png` (the `cam_high` image around the paper: true corners green, found
red), `<out>/ladder_<k>.png` (the wrist image of line k at its inspection pose), `<out>/ink_map.png` (true ink | map |
target).
"""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.brush_pipeline.cam_high_calibration import CamHighCalibrator
from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.height_calibration import CalibrationSpec, HeightCalibration, HeightCalibrator
from ur3_draw.brush_pipeline.sheet_camera_calibration import SheetCameraCalibration
from ur3_draw.brush_pipeline.sheet_layout import VERTICAL_RL, LayoutSpec, SheetLayout
from ur3_draw.brush_pipeline.sheet_rows_follower import SheetRowsFollower
from ur3_draw.brush_pipeline.sheet_session import RENDERERS, WRIST_SIZE, MUJOCO_RENDERER, SheetSession
from ur3_draw.brush_pipeline.sheet_writer import COARSE_RESIDUAL, SURVEY, WRITE, SurveyResult
from ur3_draw.runtime.camera_offset import CameraOffset, camera_world_pose
from ur3_draw.runtime.depth_renderer import DepthRenderer
from ur3_draw.runtime.depth_sensor_model import DepthSensorModel
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_ink_map import PaperInkMap
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.sheet_spec import PAPER_GEOM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
DEPTH: str = "configs/wrist_depth.json"
POOL: str = "runs/brush_learning/six_axis/rl/pool_v1.npz"
ROWS: str = "runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/ma_shan_zheng_{}.npy"
CAM_HIGH_OFFSET: tuple[float, ...] = (5.0, -3.0, 4.0, 0.3, -0.2, 0.25)
WRIST_OFFSET: tuple[float, ...] = (1.0, -0.5, 0.5, 0.4, 0.2, -0.2)
INITIAL: tuple[float, float, float] = (6.0, -4.0, 3.0)  # mm, mm, deg
PAPER_OFFSET_MM: float = 1.0
CANVAS_MM, EM_MM, EM_OFFSET_MM = 100.0, 70.0, 15.0
WINDOW_MM: float = 48.0  # the ink map's read window
PHOTO_STEP: int = 4  # every fourth cell of the window along each axis
SURFACE_TOL: float = 0.0005  # m


def offset_of(values: tuple[float, ...]) -> CameraOffset:
    return CameraOffset(translation=tuple(v / 1000.0 for v in values[:3]),
                        rotation=tuple(math.radians(v) for v in values[3:]))


def pose_error(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> list[float]:
    cos = (np.trace(a[0].T @ b[0]) - 1.0) / 2.0
    return [float(np.linalg.norm(a[1] - b[1]) * 1000.0), float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))]


def sheet_error(est: SheetPose | None, truth: SheetPose) -> list[float] | None:
    if est is None:
        return None
    return [(est.x - truth.x) * 1e3, (est.y - truth.y) * 1e3, math.degrees(est.theta - truth.theta)]


def survey_record(s: SurveyResult, truth: SheetPose) -> dict[str, object]:
    return {"source": s.source, "cam_high_error_mm_deg": sheet_error(s.cam_high, truth),
            "cam_high_residual_mm": s.cam_high_residual * 1e3, "wrist_error_mm_deg": sheet_error(s.wrist, truth),
            "wrist_rms_mm": s.wrist_rms * 1e3, "wrist_two_sides": s.wrist_two_sides, "tried": s.tried}


def visible(model: mujoco.MjModel, data: mujoco.MjData, points: np.ndarray, paper: int) -> np.ndarray:
    """(N, 3) world points -> (N,) bool: the ray from the wrist camera first hits the paper at the point."""
    camera = model.camera(WRIST_CAMERA).id
    origin = data.cam_xpos[camera].copy()
    vec = points - origin
    dist = np.linalg.norm(vec, axis=1)
    rays = vec / dist[:, None]
    hit = np.full(len(points), -1, dtype=np.int32)
    distance = np.zeros(len(points))
    mujoco.mj_multiRay(model, data, origin, rays.reshape(-1).copy(), None, 1, int(model.cam_bodyid[camera]), hit,
                       distance, None, len(points), 5.0)
    return (hit == paper) & (np.abs(distance - dist) < SURFACE_TOL)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--renderer", choices=RENDERERS, default=MUJOCO_RENDERER)
    p.add_argument("--char", default="武")
    p.add_argument("--stretch", type=int, default=3)
    p.add_argument("--ink-every", type=int, default=3)
    p.add_argument("--video-every", type=int, default=0, help="render the video frames every N rows, as the sheet run")
    p.add_argument("--video-with", choices=["video", "survey"], default="video",
                   help="the renderer of those frames: the video sizes, or the survey sizes")
    p.add_argument("--write-calibration", type=Path, default=None)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    by = {g.name: g for s in SOURCES for g in TrainingPool.load(REPO / POOL)[s]}
    target = by[f"ma_shan_zheng:{args.char}"].target.astype(bool)
    rows = np.load(REPO / ROWS.format(args.char))
    side = target.shape[0]
    ink_state: dict[str, object] = {"map": None, "frame": None, "count": 0, "true_views": {}, "true_frame": None,
                                    "paper": {False: [], True: []}, "ink": {False: [], True: []}}

    def on_frame(row: int) -> None:
        if args.video_every and row % args.video_every == 0:
            frames = session.video_renderer if args.video_with == "video" else session.survey_renderer
            frames.upload_texture(session.rig.scene.paper_texture_id)
            frames.render(session.data, CAM_HIGH)
            frames.render(session.data, WRIST_CAMERA)
        ink_map, frame = ink_state["map"], ink_state["frame"]
        if ink_map is None or row % args.ink_every:
            return
        session.survey_renderer.upload_texture(session.rig.scene.paper_texture_id)
        image = session.survey_renderer.render(session.data, WRIST_CAMERA)
        handle = frame.row(session.writer.tip(), session.rig.env.tool_orientation())[:2]
        ink_map.update(image, session.data, handle)
        ink_state["count"] = int(ink_state["count"]) + 1
        n = int(round(WINDOW_MM * px_per_mm))
        r0, c0 = np.floor(handle[::-1] * px_per_mm).astype(np.int64) - n // 2
        rr = np.arange(r0, r0 + n, PHOTO_STEP)
        cc = np.arange(c0, c0 + n, PHOTO_STEP)
        rr, cc = rr[(rr >= 0) & (rr < side)], cc[(cc >= 0) & (cc < side)]
        c_grid, r_grid = np.meshgrid(cc, rr)
        cells = np.stack([(c_grid + 0.5) / px_per_mm, (r_grid + 0.5) / px_per_mm], -1).reshape(-1, 2)
        world = ink_state["true_views"][False].paper_points(ink_state["true_frame"].world_xy(cells))
        exact_cells = session.rig.ink.raster.mask()[v0 + r_grid.reshape(-1), u0 + c_grid.reshape(-1)] > 0
        for space, true_view in ink_state["true_views"].items():
            patch = true_view.read(image, session.data, world[:, :2])
            seen = visible(session.model, session.data, world, paper_geom) & patch.inside
            grey = 1.0 - patch.ink
            ink_state["paper"][space].append(grey[seen & ~exact_cells])
            ink_state["ink"][space].append(grey[seen & exact_cells])

    initial = SheetPose(INITIAL[0] / 1000.0, INITIAL[1] / 1000.0, math.radians(INITIAL[2]))
    offsets = {CAM_HIGH: offset_of(CAM_HIGH_OFFSET), WRIST_CAMERA: offset_of(WRIST_OFFSET)}
    session = SheetSession(REPO, BRUSH, STATION, CANVAS, PAPER_OFFSET_MM / 1000.0, initial, 1, on_frame, offsets,
                           args.renderer, args.out / "isaac_server.log")
    model, data, cell, writer, sheet = session.model, session.data, session.cell, session.writer, session.sheet
    paper_geom = model.geom(PAPER_GEOM).id
    true_hand_eye = WristView.hand_eye_of(model, DRAWING_ARM)
    true_cam_high = camera_world_pose(model, data, CAM_HIGH)
    truth = sheet.pose
    max_depth_mm = session.brush.max_depth * 1000.0
    px_per_mm = session.brush.paper_px_per_m / 1000.0
    layout = SheetLayout(LayoutSpec(VERTICAL_RL, CANVAS_MM, EM_MM, EM_OFFSET_MM, 1.3 * EM_MM, 1.25 * EM_MM, 3,
                                    (2.0, 2.0)), session.paper_size_uv)
    cell_uv = layout.cell(0)
    u0, v0 = int(round(cell_uv[0] * px_per_mm)), int(round(cell_uv[1] * px_per_mm))
    summary: dict[str, object] = {"renderer": args.renderer, "char": args.char, "stretch": args.stretch}

    # 1. camera calibration
    writer.start(np.array([cell.paper_centre[0], cell.paper_centre[1], cell.paper_top + 0.12]), writer.vertical)
    depth = DepthRenderer(session.depth_source(WRIST_CAMERA, WRIST_SIZE), DepthSensorModel.load(REPO / DEPTH), seed=0)
    calibration = SheetCameraCalibration(session, depth)
    result = calibration.run()
    pnp = CamHighCalibrator(session.view.size, float(model.cam_fovy[model.camera(CAM_HIGH).id]))
    centre = np.asarray(cell.paper_centre, dtype=float)
    c, s = math.cos(truth.theta), math.sin(truth.theta)
    true_xy = centre + np.array([truth.x, truth.y]) + (session.locator.nominal - centre) @ np.array([[c, -s], [s, c]]).T
    true_corners = np.concatenate([true_xy, np.full((4, 1), cell.physical_paper_top)], axis=1)
    true_px = pnp.project(true_cam_high, true_corners)
    corner_px = np.linalg.norm(result.corners_px - true_px, axis=1)
    fit = result.hand_eye
    summary["calibration"] = {
        "corner_error_px": corner_px.tolist(),
        "hand_eye_error_mm_deg": pose_error(fit.hand_eye, true_hand_eye),
        "cam_high_error_mm_deg": pose_error(result.cam_high.pose, true_cam_high),
        "fit_paper_error_mm_deg": sheet_error(fit.paper, SheetPose(truth.x, truth.y, truth.theta)),
        "fit_paper_top_error_mm": (fit.paper_top - cell.physical_paper_top) * 1e3,
        "fit_depth_scale": fit.depth_scale, "depth_scale_true": 1.0 + depth.sensor.scale_error,
        "fit_edge_rms_mm": fit.rms * 1e3, "fit_edge_points": fit.points, "pnp_rms_px": result.cam_high.rms_px}
    high = Image.fromarray(result.cam_high_image)
    draw = ImageDraw.Draw(high)
    for (x, y), colour in [(q, (40, 200, 60)) for q in true_px] + [(q, (220, 40, 40)) for q in result.corners_px]:
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=colour, width=3)
    xs, ys = true_px[:, 0], true_px[:, 1]
    high.crop((int(xs.min()) - 60, int(ys.min()) - 60, int(xs.max()) + 60, int(ys.max()) + 60)).save(
        args.out / "corners.png")

    # 2. first survey
    coarse = writer.survey(cell.paper_centre, SheetPose(0.0, 0.0, 0.0), COARSE_RESIDUAL)
    summary["first_survey"] = survey_record(coarse, truth)

    # 3. height ladder, cam_high refit
    em = cell_uv + EM_OFFSET_MM
    ladder = HeightCalibration.place(np.concatenate([em, em + EM_MM])[None], session.paper_size_uv, CalibrationSpec())
    wrist_cal = session.wrist_calibration
    origin = GlyphFrame(np.zeros(2), coarse.pose, cell.paper_centre, session.size_xy, cell.paper_top,
                        cell.canvas.pen_yaw, max_depth_mm)
    writer.phase = SURVEY
    calibrator = HeightCalibrator(ladder, writer, origin, session.wrist_view, session.geometry,
                                  wrist_cal.ink_grey / wrist_cal.paper_grey)
    estimate = calibrator.run()
    for k, image in enumerate(calibrator.images):
        Image.fromarray(image).save(args.out / f"ladder_{k}.png")
    raster = session.rig.ink.raster.mask() > 0
    true_widths = []
    for k in range(ladder.count):
        uv = ladder.ink_cells(k) * px_per_mm
        rows_px = np.clip(np.floor(uv[..., 1]).astype(np.int64), 0, raster.shape[0] - 1)
        cols_px = np.clip(np.floor(uv[..., 0]).astype(np.int64), 0, raster.shape[1] - 1)
        true_widths.append(ladder.width(raster[rows_px, cols_px].astype(float)))
    session.set_paper_top(cell.paper_top + estimate.camera.offset_mm / 1000.0)
    paper_top = session.paper_top
    refit = calibration.refit_cam_high(result, paper_top)
    summary["ladder"] = {"paper_top_error_mm": (paper_top - cell.physical_paper_top) * 1e3,
                         "levels_mm": estimate.levels_mm, "widths_mm": estimate.widths_mm,
                         "true_widths_mm": true_widths, "seen": estimate.seen,
                         "slope": estimate.camera.slope, "used": estimate.camera.used,
                         "cam_high_refit_error_mm_deg": pose_error(refit.pose, true_cam_high)}

    # 4. survey before writing
    pressed = int(np.argmax(rows[:, 2] > 0.0))
    guess = GlyphFrame(cell_uv, coarse.pose, cell.paper_centre, session.size_xy, paper_top, cell.canvas.pen_yaw,
                       max_depth_mm)
    survey = writer.survey(guess.tip(rows[pressed])[:2], coarse.pose)
    summary["write_survey"] = survey_record(survey, truth)

    # 5. glyph with the wrist ink map
    frame = GlyphFrame(cell_uv, survey.pose, cell.paper_centre, session.size_xy, paper_top, cell.canvas.pen_yaw,
                       max_depth_mm)
    view = WristView(model, DRAWING_ARM, WRIST_SIZE, paper_top, wrist_cal, session.geometry.self_mask,
                     session.hand_eye)
    ink_state["map"] = PaperInkMap(target.shape, px_per_mm, view, frame.world_xy)
    ink_state["frame"] = frame
    ink_state["true_frame"] = GlyphFrame(cell_uv, truth, cell.paper_centre, session.size_xy, cell.physical_paper_top,
                                         cell.canvas.pen_yaw, max_depth_mm)
    ink_state["true_views"] = {linear: WristView(model, DRAWING_ARM, WRIST_SIZE, cell.physical_paper_top,
                                                 WristCalibration(1.0, 0.0, linear), session.geometry.self_mask,
                                                 true_hand_eye) for linear in (False, True)}
    writer.phase = WRITE
    t_write = time.perf_counter()
    SheetRowsFollower(writer, args.stretch).write(frame, rows)
    write_s = time.perf_counter() - t_write
    mapped = ink_state["map"].map
    ink_state["map"] = None
    exact = session.rig.ink.raster.mask()[v0:v0 + side, u0:u0 + side] > 0
    summary["glyph"] = {"iou": iou(exact, target), "ink_map_iou": iou(mapped, exact),
                        "ink_map_held": float((mapped & exact).sum() / max(exact.sum(), 1)),
                        "ink_map_false": float((mapped & ~exact).sum() / max(mapped.sum(), 1)),
                        "ink_map_reads": ink_state["count"], "write_wall_s": write_s}
    summary["photometry"] = {}
    for linear in (False, True):
        paper_grey = np.concatenate(ink_state["paper"][linear])
        ink_grey = np.concatenate(ink_state["ink"][linear])
        summary["photometry"]["linear" if linear else "encoded"] = {
            "paper_grey": float(np.median(paper_grey)), "ink_grey": float(np.median(ink_grey)),
            "paper_cells": int(len(paper_grey)), "ink_cells": int(len(ink_grey)),
            "paper_grey_p10_p90": np.percentile(paper_grey, [10, 90]).tolist(),
            "ink_grey_p10_p90": np.percentile(ink_grey, [10, 90]).tolist()}
    if args.write_calibration is not None:
        linear = wrist_cal.linear_light
        chosen = summary["photometry"]["linear" if linear else "encoded"]
        written = {"paper_grey": chosen["paper_grey"], "ink_grey": chosen["ink_grey"], "linear_light": linear}
        args.write_calibration.write_text(json.dumps(written, indent=2) + "\n")
    picture = np.concatenate([exact, mapped, target], axis=1)
    Image.fromarray(((1 - picture) * 255).astype(np.uint8)).save(args.out / "ink_map.png")
    summary["wall_s"] = time.perf_counter() - t0
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    depth.close()
    session.close()


if __name__ == "__main__":
    main()
