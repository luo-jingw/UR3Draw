"""The camera calibration at the start of a sheet run (`SheetCameraCalibration`), against the scene's true cameras.

Usage: MUJOCO_GL=egl .venv/bin/python scripts/brush_camera_calibration.py --out DIR \
           [--cam-high-offset 5 -3 4 0.3 -0.2 0.25] [--wrist-offset 1 -0.5 0.5 0.4 0.2 -0.2] [--renderer isaac]

- Scene: `SheetSession` as `brush_sheet_student.py` builds it (paper at `--initial` from its nominal pose,
  `--paper-offset` mm thicker than assumed), with the cameras moved by the offsets (`CameraOffset`: translation mm and
  rotation deg about the camera's own x, y, z). The controller starts from the model's camera poses.
- Images: `--renderer` renders the colour and depth images with MuJoCo or with Isaac Sim (`SheetSession`; the
  server's output in `<out>/isaac_server.log`).
- Depth: the wrist camera's depth through `configs/wrist_depth.json` (`DepthSensorModel`).
- Measured against the truth (the scene's cameras, the paper sheet, the physical paper top):
  - the hand-eye and `cam_high` pose errors before and after (position mm, rotation deg);
  - the paper pose and paper top of the hand-eye fit, the depth scale;
  - the paper pose located by `cam_high` from the same image, through the controller's pose before and after;
  - the self mask from the depth against the scene's (`wrist_self_mask`).
Writes `<out>/calibration.json`, `<out>/shots.png` (each shot's colour image, the depth self mask in red),
`<out>/shot_depth.png` (one shot: colour | measured depth, near dark to far light, invalid grey | the depth self
mask) and
`<out>/cam_high_corners.png` (the `cam_high` image around the paper: the detected corners, and the corners projected
through the controller's pose before (red) and after (green) the fit).
"""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.brush_pipeline.cam_high_calibration import CamHighCalibrator
from ur3_draw.brush_pipeline.sheet_camera_calibration import SheetCameraCalibration
from ur3_draw.brush_pipeline.sheet_session import MUJOCO_RENDERER, RENDERERS, WRIST_SIZE, SheetSession
from ur3_draw.runtime.camera_offset import CameraOffset, camera_world_pose
from ur3_draw.runtime.depth_renderer import DepthRenderer
from ur3_draw.runtime.depth_sensor_model import DepthSensorModel
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_locator import PaperLocator
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_mask import wrist_self_mask
from ur3_draw.runtime.wrist_view import WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
DEPTH: str = "configs/wrist_depth.json"


def offset_of(values: list[float]) -> CameraOffset:
    t = tuple(v / 1000.0 for v in values[:3])
    r = tuple(math.radians(v) for v in values[3:])
    return CameraOffset(translation=t, rotation=r)


def pose_error(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    cos = (np.trace(a[0].T @ b[0]) - 1.0) / 2.0
    return {"position_mm": float(np.linalg.norm(a[1] - b[1]) * 1000.0),
            "rotation_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))}


def build(args: argparse.Namespace) -> tuple[SheetSession, DepthRenderer]:
    initial = SheetPose(args.initial[0] / 1000.0, args.initial[1] / 1000.0, math.radians(args.initial[2]))
    offsets = {CAM_HIGH: offset_of(args.cam_high_offset), WRIST_CAMERA: offset_of(args.wrist_offset)}
    session = SheetSession(REPO, BRUSH, STATION, CANVAS, args.paper_offset / 1000.0, initial, 1000000,
                           lambda row: None, offsets, args.renderer, args.out / "isaac_server.log")
    depth = DepthRenderer(session.depth_source(WRIST_CAMERA, WRIST_SIZE), DepthSensorModel.load(REPO / DEPTH), seed=0)
    return session, depth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--initial", type=float, nargs=3, default=(6.0, -4.0, 3.0))
    p.add_argument("--paper-offset", type=float, default=1.0)
    p.add_argument("--cam-high-offset", type=float, nargs=6, default=(5.0, -3.0, 4.0, 0.3, -0.2, 0.25))
    p.add_argument("--wrist-offset", type=float, nargs=6, default=(1.0, -0.5, 0.5, 0.4, 0.2, -0.2))
    p.add_argument("--renderer", choices=RENDERERS, default=MUJOCO_RENDERER)
    args = p.parse_args()
    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    session, depth = build(args)
    model, data, cell = session.model, session.data, session.cell
    true_hand_eye = WristView.hand_eye_of(model, DRAWING_ARM)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    true_cam_high = camera_world_pose(model, data, CAM_HIGH)
    before = {"hand_eye": pose_error(session.hand_eye, true_hand_eye),
              "cam_high": pose_error(session.cam_high_pose, true_cam_high)}
    believed_cam_high = session.cam_high_pose
    session.writer.start(np.array([cell.paper_centre[0], cell.paper_centre[1], cell.paper_top + 0.12]),
                         session.writer.vertical)
    result = SheetCameraCalibration(session, depth).run()
    truth = session.sheet.pose
    fit = result.hand_eye
    located = {}
    for name, pose in (("before", believed_cam_high), ("after", result.cam_high.pose)):
        loc = PaperLocator(model, session.view, fit.paper_top, cell.paper_centre, session.size_xy, pose)
        est, residual = loc.locate(result.cam_high_image, data)
        located[name] = {"error_mm": [(est.x - truth.x) * 1e3, (est.y - truth.y) * 1e3],
                         "error_deg": math.degrees(est.theta - truth.theta), "residual_mm": residual * 1e3}
    true_mask = wrist_self_mask(model, data, DRAWING_ARM, WRIST_SIZE, 2)
    summary = {
        "renderer": args.renderer,
        "offsets": {"cam_high": args.cam_high_offset, "wrist": args.wrist_offset},
        "before": before,
        "after": {"hand_eye": pose_error(fit.hand_eye, true_hand_eye),
                  "cam_high": pose_error(result.cam_high.pose, true_cam_high)},
        "hand_eye_fit": {"paper_error_mm": [(fit.paper.x - truth.x) * 1e3, (fit.paper.y - truth.y) * 1e3],
                         "paper_error_deg": math.degrees(fit.paper.theta - truth.theta),
                         "paper_top_error_mm": (fit.paper_top - cell.physical_paper_top) * 1e3,
                         "depth_scale": fit.depth_scale, "depth_scale_true": 1.0 + depth.sensor.scale_error,
                         "edge_rms_mm": fit.rms * 1e3, "edge_points": fit.points},
        "cam_high_fit_rms_px": result.cam_high.rms_px,
        "cam_high_located": located,
        "self_mask": {"depth_px": int(fit.self_mask.sum()), "scene_px": int(true_mask.sum()),
                      "scene_not_in_depth": int((true_mask & ~fit.self_mask).sum()),
                      "depth_not_in_scene": int((fit.self_mask & ~true_mask).sum())},
    }
    summary["wall_s"] = time.perf_counter() - t0
    (args.out / "calibration.json").write_text(json.dumps(summary, indent=1) + "\n")
    tiles = []
    for shot in result.shots:
        img = shot.image.copy()
        img[fit.self_mask] = (0.5 * img[fit.self_mask] + np.array([110, 0, 0])).astype(np.uint8)
        tiles.append(np.asarray(Image.fromarray(img).resize((480, 270))))
    rows = [np.concatenate(tiles[i:i + 4], axis=1) for i in range(0, len(tiles), 4)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.out / "shots.png")
    shot = result.shots[2]
    d = shot.depth
    lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
    t = np.clip((np.nan_to_num(d, nan=hi) - lo) / (hi - lo), 0.0, 1.0)
    stops = np.array([[20, 30, 80], [40, 110, 170], [120, 190, 150], [240, 220, 120], [250, 250, 235]], float)
    depth_rgb = np.stack([np.interp(t, np.linspace(0, 1, 5), stops[:, c]) for c in range(3)], -1).astype(np.uint8)
    depth_rgb[~np.isfinite(d)] = (70, 70, 70)
    masked = shot.image.copy()
    masked[fit.self_mask] = (0.45 * masked[fit.self_mask] + np.array([130, 20, 20])).astype(np.uint8)
    strip = np.concatenate([shot.image, depth_rgb, masked], axis=1)
    Image.fromarray(strip).resize((strip.shape[1] // 2, strip.shape[0] // 2)).save(args.out / "shot_depth.png")
    pnp = CamHighCalibrator(session.view.size, float(model.cam_fovy[model.camera(CAM_HIGH).id]))
    high = Image.fromarray(result.cam_high_image)
    draw = ImageDraw.Draw(high)
    for pose, colour in ((believed_cam_high, (220, 40, 40)), (result.cam_high.pose, (40, 200, 60))):
        for x, y in pnp.project(pose, result.corners_world):
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=colour, width=4)
    for x, y in result.corners_px:
        draw.line((x - 14, y, x + 14, y), fill=(30, 30, 230), width=2)
        draw.line((x, y - 14, x, y + 14), fill=(30, 30, 230), width=2)
    xs, ys = result.corners_px[:, 0], result.corners_px[:, 1]
    box = (int(xs.min()) - 80, int(ys.min()) - 80, int(xs.max()) + 80, int(ys.max()) + 80)
    high.crop(box).save(args.out / "cam_high_corners.png")
    print(json.dumps(summary, indent=1))
    depth.close()
    session.close()


if __name__ == "__main__":
    main()
