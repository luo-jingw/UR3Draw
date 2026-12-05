"""A replay input for `isaac_glyph_replay.py` from 6-axis canvas rows, without the arm: the rows' tip and handle frame
in the cell frame of `glyph_replay_record.py`, a tracking close-up camera, and the kinematic footprint's ink of the same
rows (`BrushStepper` of `--brush`).

Usage:
  .venv/bin/python experiments/engine_compare/canvas_rows_replay.py --out DIR --pattern
  .venv/bin/python experiments/engine_compare/canvas_rows_replay.py --out DIR --rows FILE.npy --glyph NAME

- Rows: `--pattern`, the brush identification's `CalibrationPattern.default()`; or `--rows`, a glyph's (T, 6) rows
  with its target from `--pool` (`--glyph`, e.g. `ma_shan_zheng:孩`).
- Cell frame (mm): x = canvas y - 50, y = canvas x - 50 (raster rows along x, columns along y, as the canvas mask),
  z = -depth. The handle frame (z up the handle) is `ToolOrientation(pen yaw + twist, lean, azimuth).quat()` with the
  world lean vector (lean y, lean x) times diag(1, -1, -1), as `GlyphFrame.orientation` places it at the nominal paper.
- Close-up: the free camera of `GlyphReplayRecorder` (distance, azimuth, elevation, look-at follow) every
  `--every` rows, the model's vertical field of view 45°.
- Ink: the footprint model's mask at every close-up (`inks_packed`) and at the end (`final_ink`); for `--pattern`,
  also the target.
Writes `<out>/replay.npz` with the fields of `GlyphReplayRecorder.save`.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.engine_compare.glyph_replay_record import (AZIMUTH_DEG, CLOSE_UP, FOLLOW, HANDLE_FROM_SITE,
                                                              LOOK_HEIGHT, FreeCamera)
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.calibration_pattern import CalibrationPattern
from ur3_draw.brush_learning.pose6 import TWIST, world_lean_vector
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.tool_orientation import ToolOrientation

REPO = Path(__file__).resolve().parents[2]
CANVAS_MM = 100.0
FOVY_DEG = 45.0
ROW_HZ = 20.0


def handle_frame(row: np.ndarray, pen_yaw: float) -> np.ndarray:
    lean = world_lean_vector(row)
    beta = math.hypot(float(lean[0]), float(lean[1]))
    phi = math.atan2(float(lean[1]), float(lean[0])) if beta > 0.0 else 0.0
    q = ToolOrientation(pen_yaw + float(row[TWIST]), beta, phi).quat()
    w, x, y, z = (float(v) for v in q)
    site = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return site @ HANDLE_FROM_SITE


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pattern", action="store_true")
    p.add_argument("--rows", type=Path, default=None)
    p.add_argument("--glyph", default=None)
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--every", type=int, default=2)
    args = p.parse_args()
    brush = BrushConfig.load(args.brush)
    pen_yaw = CanvasConfig.load(REPO / "configs/canvas.json").pen_yaw
    rows = CalibrationPattern.default().rows() if args.pattern else np.load(args.rows)

    stepper = BrushStepper(brush, CANVAS_MM)
    stepper.reset(rows[0])
    side = int(round(CANVAS_MM / 1000.0 * brush.paper_px_per_m))
    tips, frames, eyes, lookats, ups, inks, frame_rows = [], [], [], [], [], [], []
    look = None
    for t in range(len(rows)):
        if t > 0:
            stepper.step(rows[t] - stepper.pose())
        row = rows[t]
        tip = np.array([row[1] - CANVAS_MM / 2.0, row[0] - CANVAS_MM / 2.0, -row[2]])
        tips.append(tip)
        frames.append(handle_frame(row, pen_yaw))
        if t % args.every:
            continue
        target_look = np.array([tip[0], tip[1], LOOK_HEIGHT * 1000.0]) / 1000.0
        look = target_look if look is None else look + FOLLOW * (target_look - look)
        eye, up = FreeCamera.eye_up(look, AZIMUTH_DEG)
        frame_rows.append(t)
        eyes.append(eye * 1000.0)
        lookats.append(look * 1000.0)
        ups.append(up)
        inks.append(np.packbits(stepper.mask() > 0))
    final = stepper.mask() > 0
    if args.pattern:
        target = final
    else:
        by_name = {g.name: g for s in SOURCES for g in TrainingPool.load(args.pool)[s]}
        target = by_name[args.glyph].target.astype(bool)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "replay.npz", rows=np.arange(len(rows)), tips_mm=np.array(tips), handle_frames=np.array(frames),
        frame_rows=np.array(frame_rows), eyes_mm=np.array(eyes), lookats_mm=np.array(lookats), ups=np.array(ups),
        inks_packed=np.array(inks), side=side, px_per_mm=brush.paper_px_per_m / 1000.0, target=target,
        fovy_deg=FOVY_DEG, close_up=np.array(CLOSE_UP), row_hz=ROW_HZ, final_ink=final,
        tuft_length_mm=brush.tuft_length * 1000.0, tuft_diameter_mm=brush.tuft_diameter * 1000.0,
        handle_diameter_mm=brush.handle_diameter * 1000.0, canvas_rows=rows)
    iou = float((final & target).sum() / max((final | target).sum(), 1))
    print(f"{args.out}: {len(rows)} rows, {len(frame_rows)} close-ups, footprint IoU against the target {iou:.4f}")


if __name__ == "__main__":
    main()
