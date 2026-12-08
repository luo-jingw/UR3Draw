"""One glyph on the sheet without privileged inputs: the paper located by camera, its height calibrated by the wrist
camera, then the sensed student writing the glyph closed loop (`SheetStudent`).

Usage: MUJOCO_GL=egl .venv/bin/python scripts/brush_sheet_student.py --char 孩 --out DIR [--paper-offset 1.0]

- Scene: `SheetSession` with the brush `configs/brush_dragged_lean.json`, the paper of `configs/canvas_sheet.json` at
  `--initial` (dx mm, dy mm, dtheta deg) from its nominal pose and `--paper-offset` mm thicker than the controller
  assumes. The paper does not move during the run.
- Glyph: `ma_shan_zheng:<char>` of `--pool` (plan rows and target on the 100 mm canvas, 70 mm em box), in the first
  cell of a vertical right-to-left layout (`SheetLayout`); with `--rows` and `--target FILE` (a canvas mask, .npy) the
  target is that mask and `--char` only names the glyph.
- Cameras: `--cam-high-offset` / `--wrist-offset` move the scene's cameras (`CameraOffset`: mm and deg in the
  camera's frame) off the poses the controller starts from. With `--calibrate-cameras`, step 0 fits both
  (`SheetCameraCalibration`: the wrist camera's hand-eye from depth and colour shots, then `cam_high` by PnP), and
  `cam_high` is fitted again on the calibrated paper top after step 2.
- Steps:
  1. survey above the paper's centre (`cam_high` trusted below `COARSE_RESIDUAL`);
  2. the height calibration lines on a free strip beside the em box, read by the wrist camera (`HeightCalibrator`); the
     locators move to the estimated paper top;
  3. survey above the glyph's first pressed row;
  4. in the `GlyphFrame` of that estimate and paper top, either `SheetStudent.write` with the sensed student
     `--policy`, or with `--rows FILE` the saved rows (T, 6, canvas mm) followed open loop by `SheetRowsFollower`,
     `--stretch` times slower than saved;
  5. lift and a last `cam_high` image.
- Images: `--renderer` renders every camera image the pipeline reads and the video's camera panels with MuJoCo or
  with Isaac Sim (`SheetSession`; the server's output in `<out>/isaac_server.log`).
- Scored: the paper raster's cell (the glyph's canvas at its place on the paper) against the target.
Writes to `--out`: `summary.json` (IoU, paper pose and paper top errors, rows, wall time), `glyph.png` (target grey,
ink inside black, ink outside red), `sheet_final.png`, `run.mp4` (`cam_high` | wrist camera | the glyph's cell, every
`--frame-every` rows at 30 fps, with a caption naming the step). With `--record`, also the glyph's brush motion for
a replay in another engine (`GlyphReplayRecorder`: `replay.npz`, `mujoco_closeup/`).
"""

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from experiments.engine_compare.glyph_replay_record import GlyphReplayRecorder
from experiments.engine_compare.scene_replay_record import SceneReplayRecorder
from ur3_draw.brush_pipeline.sheet_camera_calibration import SheetCameraCalibration
from ur3_draw.runtime.camera_offset import CameraOffset, camera_world_pose
from ur3_draw.runtime.depth_renderer import DepthRenderer
from ur3_draw.runtime.depth_sensor_model import DepthSensorModel
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.observer_choice import SENSED, ObserverChoice
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.height_calibration import CalibrationSpec, HeightCalibration, HeightCalibrator
from ur3_draw.brush_pipeline.sheet_layout import VERTICAL_RL, LayoutSpec, SheetLayout
from ur3_draw.brush_pipeline.sheet_rows_follower import SheetRowsFollower
from ur3_draw.brush_pipeline.sheet_session import MUJOCO_RENDERER, RENDERERS, WRIST_SIZE, SheetSession
from ur3_draw.brush_pipeline.sheet_student import SheetStudent
from ur3_draw.brush_pipeline.sheet_writer import COARSE_RESIDUAL, SURVEY, WRITE
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
POOL: str = "runs/brush_learning/six_axis/rl/pool_v1.npz"
POLICY: str = "runs/brush_learning/six_axis/sensed/full_sensed/best_policy.pt"
DEPTH: str = "configs/wrist_depth.json"
CANVAS_MM: float = 100.0
EM_MM: float = 70.0
EM_OFFSET_MM: float = 15.0
PANEL: int = 360
FONT: str = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FFMPEG: Path = REPO / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                       "binaries/ffmpeg-linux-x86_64-v9.0.2")


def load_sensed(path: Path, dev: torch.device) -> FoveaActor:
    saved = torch.load(path, map_location=dev)
    choice = ObserverChoice.of_saved(saved)
    if choice.name != SENSED or not (choice.sensed.sense_state and choice.sensed.sense_camera):
        raise SystemExit(f"{path}: observation {choice.record()}, expected the sensed one")
    actor = FoveaActor(saved["vector_dim"], saved["width"], choice.channels).to(dev).eval()
    actor.load_state_dict(saved["policy"])
    return actor


def by_name_of(pool: Path) -> dict[str, PlannedGlyph]:
    loaded = TrainingPool.load(pool)
    return {g.name: g for s in SOURCES for g in loaded[s]}


def offset_of(values: list[float]) -> CameraOffset:
    return CameraOffset(translation=tuple(v / 1000.0 for v in values[:3]),
                        rotation=tuple(math.radians(v) for v in values[3:]))


def pose_error(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> list[float]:
    cos = (np.trace(a[0].T @ b[0]) - 1.0) / 2.0
    return [float(np.linalg.norm(a[1] - b[1]) * 1000.0), float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))]


def overlay(ink: np.ndarray, target: np.ndarray) -> np.ndarray:
    img = np.full(ink.shape + (3,), 255, np.uint8)
    img[target] = (200, 200, 200)
    img[ink & target] = (25, 25, 25)
    img[ink & ~target] = (215, 60, 45)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--char", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", type=Path, default=REPO / POLICY)
    p.add_argument("--pool", type=Path, default=REPO / POOL)
    p.add_argument("--initial", type=float, nargs=3, default=(6.0, -4.0, 3.0), help="mm, mm, deg")
    p.add_argument("--paper-offset", type=float, default=1.0, help="mm: the scene's paper thicker than assumed")
    p.add_argument("--frame-every", type=int, default=2)
    p.add_argument("--record", action="store_true", help="record the glyph's brush motion (GlyphReplayRecorder)")
    p.add_argument("--cam-high-offset", type=float, nargs=6, default=(0.0,) * 6, help="mm mm mm deg deg deg")
    p.add_argument("--wrist-offset", type=float, nargs=6, default=(0.0,) * 6, help="mm mm mm deg deg deg")
    p.add_argument("--calibrate-cameras", action="store_true")
    p.add_argument("--record-scene", action="store_true", help="record the whole run (SceneReplayRecorder)")
    p.add_argument("--renderer", choices=RENDERERS, default=MUJOCO_RENDERER)
    p.add_argument("--rows", type=Path, default=None, help="saved rows (T, 6, canvas mm) instead of the student")
    p.add_argument("--stretch", type=int, default=1, help="with --rows: steps per saved row")
    p.add_argument("--target", type=Path, default=None, help="with --rows: canvas target mask (.npy)")
    args = p.parse_args()
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()

    if args.target is not None and args.rows is None:
        p.error("--target needs --rows")
    if args.target is None:
        glyph = by_name_of(args.pool)[f"ma_shan_zheng:{args.char}"]
        target, plan_rows = glyph.target.astype(bool), glyph.rows
    else:
        target = np.load(args.target).astype(bool)
    if args.rows is not None:
        plan_rows = np.load(args.rows)
    side = target.shape[0]

    state = {"caption": "", "frames": 0}
    font = ImageFont.truetype(FONT, 18)
    cell_px: list[tuple[int, int]] = []

    def cell_ink() -> np.ndarray:
        u0, v0 = cell_px[0]
        return rig.ink.raster.mask()[v0:v0 + side, u0:u0 + side] > 0

    recorder: list[GlyphReplayRecorder] = []
    scene_recorder: list[SceneReplayRecorder] = []

    def on_frame(row: int) -> None:
        if recorder:
            recorder[0].row(row)
        if row % args.frame_every:
            return
        video = session.video_renderer
        video.upload_texture(rig.scene.paper_texture_id)
        cam = video.render(data, CAM_HIGH)
        wrist = video.render(data, WRIST_CAMERA)
        if scene_recorder:
            scene_recorder[0].frame(state["caption"], cam, wrist)
        ink = cell_ink() if cell_px else np.zeros_like(target)
        panel = np.asarray(Image.fromarray(overlay(ink, target)).resize((PANEL, PANEL), Image.NEAREST))
        body = np.concatenate([cam, wrist, panel], axis=1)
        image = Image.new("RGB", (body.shape[1], body.shape[0] + 30), (0, 0, 0))
        image.paste(Image.fromarray(body), (0, 30))
        ImageDraw.Draw(image).text((8, 4), state["caption"], fill=(255, 255, 255), font=font)
        image.save(frames_dir / f"{state['frames']:06d}.png")
        state["frames"] += 1

    initial = SheetPose(args.initial[0] / 1000.0, args.initial[1] / 1000.0, math.radians(args.initial[2]))
    offsets = {CAM_HIGH: offset_of(args.cam_high_offset), WRIST_CAMERA: offset_of(args.wrist_offset)}
    session = SheetSession(REPO, BRUSH, STATION, CANVAS, args.paper_offset / 1000.0, initial,
                           1 if args.record else args.frame_every, on_frame, offsets, args.renderer,
                           args.out / "isaac_server.log")
    true_hand_eye = WristView.hand_eye_of(session.model, DRAWING_ARM)
    true_cam_high = camera_world_pose(session.model, session.data, CAM_HIGH)
    camera_errors = {"before": {"hand_eye": pose_error(session.hand_eye, true_hand_eye),
                                "cam_high": pose_error(session.cam_high_pose, true_cam_high)}}
    brush, cell, rig, writer, data = session.brush, session.cell, session.rig, session.writer, session.data
    size_xy, sheet = session.size_xy, session.sheet
    max_depth_mm = brush.max_depth * 1000.0
    px_per_mm = brush.paper_px_per_m / 1000.0
    layout = SheetLayout(LayoutSpec(VERTICAL_RL, CANVAS_MM, EM_MM, EM_OFFSET_MM, 1.3 * EM_MM, 1.25 * EM_MM, 3,
                                    (2.0, 2.0)), session.paper_size_uv)
    cell_uv = layout.cell(0)
    cell_px.append((int(round(cell_uv[0] * px_per_mm)), int(round(cell_uv[1] * px_per_mm))))
    if args.record:
        recorder.append(GlyphReplayRecorder(session, cell_px[0], side, args.frame_every))
    if args.record_scene:
        scene_recorder.append(SceneReplayRecorder(session, args.frame_every))

    state["caption"] = f"1/4 定位纸张：cam_high 看纸角（纸偏 {args.initial[0]:g}, {args.initial[1]:g} mm, " \
                       f"{args.initial[2]:g}°，比假设厚 {args.paper_offset:g} mm）"
    writer.start(np.array([cell.paper_centre[0], cell.paper_centre[1], cell.paper_top + 0.12]), writer.vertical)
    camera_calibration, calibration_result = None, None
    if args.calibrate_cameras:
        state["caption"] = "0/4 相机标定：腕部相机换 8 个姿态拍彩色图和深度图 → 手眼；cam_high 看纸角 → 外参"
        depth = DepthRenderer(session.depth_source(WRIST_CAMERA, WRIST_SIZE), DepthSensorModel.load(REPO / DEPTH),
                              seed=0)
        camera_calibration = SheetCameraCalibration(session, depth)
        calibration_result = camera_calibration.run()
        state["caption"] = f"1/4 定位纸张：cam_high 看纸角（纸偏 {args.initial[0]:g}, {args.initial[1]:g} mm, " \
                           f"{args.initial[2]:g}°，比假设厚 {args.paper_offset:g} mm）"
    coarse = writer.survey(cell.paper_centre, SheetPose(0.0, 0.0, 0.0), COARSE_RESIDUAL)
    em = cell_uv + EM_OFFSET_MM
    calibration = HeightCalibration.place(np.concatenate([em, em + EM_MM])[None], session.paper_size_uv,
                                          CalibrationSpec())
    if calibration is None:
        raise SystemExit("no free strip beside the em box for the calibration lines")
    wrist_cal = session.wrist_calibration
    origin = GlyphFrame(np.zeros(2), coarse.pose, cell.paper_centre, size_xy, cell.paper_top, cell.canvas.pen_yaw,
                        max_depth_mm)
    state["caption"] = "2/4 纸高标定：按不同深度画 8 条线，腕部相机读线宽"
    writer.phase = SURVEY
    fit = HeightCalibrator(calibration, writer, origin, session.wrist_view, session.geometry,
                           wrist_cal.ink_grey / wrist_cal.paper_grey).run().camera
    session.set_paper_top(cell.paper_top + fit.offset_mm / 1000.0)
    paper_top = session.paper_top
    if camera_calibration is not None:
        camera_calibration.refit_cam_high(calibration_result, paper_top)
    camera_errors["after"] = {"hand_eye": pose_error(session.hand_eye, true_hand_eye),
                              "cam_high": pose_error(session.cam_high_pose, true_cam_high)}

    pressed = int(np.argmax(plan_rows[:, 2] > 0.0))
    state["caption"] = "3/4 写字前再定位一次（悬停 12 cm）"
    guess = GlyphFrame(cell_uv, coarse.pose, cell.paper_centre, size_xy, paper_top, cell.canvas.pen_yaw, max_depth_mm)
    survey = writer.survey(guess.tip(plan_rows[pressed])[:2], coarse.pose)
    estimate = survey.pose
    frame = GlyphFrame(cell_uv, estimate, cell.paper_centre, size_xy, paper_top, cell.canvas.pen_yaw, max_depth_mm)

    view = WristView(session.model, DRAWING_ARM, WRIST_SIZE, paper_top, wrist_cal, session.geometry.self_mask,
                     session.hand_eye)
    if args.rows is None:
        student = SheetStudent(writer, session.survey_renderer, view, load_sensed(args.policy, dev), px_per_mm,
                               max_depth_mm, dev)
        state["caption"] = f"4/4 写「{args.char}」：学生网络闭环，只看腕部相机 + 力传感器 + 关节位姿"
    else:
        follower = SheetRowsFollower(writer, args.stretch)
        state["caption"] = (f"4/4 写「{args.char}」：离线优化的轨迹放慢 {args.stretch} 倍开环执行，"
                            "纸的位姿和高度来自标定")
    writer.phase = WRITE
    rows_before = writer.rows
    t_write = time.perf_counter()
    if recorder:
        recorder[0].active = True
    if args.rows is None:
        student.write(frame, plan_rows, target)
    else:
        follower.write(frame, plan_rows)
    if recorder:
        recorder[0].active = False
        recorder[0].save(args.out, target)
    write_s = time.perf_counter() - t_write
    write_rows = writer.rows - rows_before

    state["caption"] = f"完成：「{args.char}」"
    writer.transit(np.array([cell.paper_centre[0] - 0.1, cell.paper_centre[1], cell.paper_top + 0.2]),
                   writer.vertical)
    final = writer.survey(np.array([cell.paper_centre[0] - 0.1, cell.paper_centre[1]]), estimate).image
    Image.fromarray(final).save(args.out / "sheet_final.png")
    ink = cell_ink()
    Image.fromarray(overlay(ink, target)).save(args.out / "glyph.png")
    for _ in range(45):
        on_frame(writer.rows - writer.rows % args.frame_every)

    truth = sheet.pose
    iou = float((ink & target).sum() / max((ink | target).sum(), 1))
    summary = {
        "char": args.char, "iou": iou, "precision": float((ink & target).sum() / max(ink.sum(), 1)),
        "recall": float((ink & target).sum() / max(target.sum(), 1)),
        "paper_true_mm_deg": [truth.x * 1e3, truth.y * 1e3, math.degrees(truth.theta)],
        "paper_estimate_mm_deg": [estimate.x * 1e3, estimate.y * 1e3, math.degrees(estimate.theta)],
        "paper_estimate_source": survey.source, "paper_offset_mm": args.paper_offset,
        "paper_top_error_mm": (paper_top - cell.physical_paper_top) * 1e3,
        "rows_total": writer.rows, "rows_glyph": write_rows, "glyph_arm_s": write_rows / 20.0,
        "glyph_wall_s": write_s, "ik_unconverged": writer.unconverged, "wall_s": time.perf_counter() - t0,
        "video_frames": state["frames"], "policy": None if args.rows is not None else str(args.policy),
        "rows": None if args.rows is None else str(args.rows), "stretch": args.stretch,
        "camera_offsets": {"cam_high": list(args.cam_high_offset), "wrist": list(args.wrist_offset)},
        "camera_errors_mm_deg": camera_errors, "cameras_calibrated": bool(args.calibrate_cameras),
        "renderer": args.renderer}
    if calibration_result is not None:
        summary["hand_eye_fit"] = {"paper_mm_deg": [calibration_result.hand_eye.paper.x * 1e3,
                                                    calibration_result.hand_eye.paper.y * 1e3,
                                                    math.degrees(calibration_result.hand_eye.paper.theta)],
                                   "paper_top_error_mm": (calibration_result.hand_eye.paper_top
                                                          - cell.physical_paper_top) * 1e3,
                                   "depth_scale": calibration_result.hand_eye.depth_scale,
                                   "edge_rms_mm": calibration_result.hand_eye.rms * 1e3}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    if scene_recorder:
        scene_recorder[0].save(args.out / "scene")
    subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-framerate", "30", "-i", str(frames_dir / "%06d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(args.out / "run.mp4")], check=True)
    shutil.rmtree(frames_dir)
    session.close()
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
