"""The camera's ink map from rendered wrist images (`PaperInkMap`) against the GPU map (`CameraInkMap.step_read`) and
the exact ink, on the arm.

Usage: MUJOCO_GL=egl check_ink_map.py --rows DIR --chars 月我光 --out DIR

The rows run on the arm's servos as in `scripts/check_gpu_wrist_view.py` (same brush, canvas, image size, self mask,
calibration `configs/wrist_view.json`). Per character both maps start blank; after every row the wrist camera is
rendered and the rendered map reads the window around the commanded handle; the GPU map reads the arm's exact canvas
ink at its simulated 6-axis pose (no noise, no hover readings). Measured per character:
- the rendered map against the exact ink at the end: IoU, the share of the ink it holds and the share of its ink
  that is not ink;
- the GPU map against the rendered map: IoU of their ink;
- per step, the share of the ink of the last `RECENT` rows that the rendered map holds (the new ink under and behind
  the brush), and of the older ink.
Writes `<out>/summary.json` and per character `<out>/<char>.png` (exact ink, rendered map, GPU map side by side).
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.camera_ink_map import CameraInkMap
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_env import WRIST_CAMERA
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.paper_ink_map import PaperInkMap
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.runtime.wrist_view import WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (720, 1280)
DILATION: int = 2
RECENT: int = 5


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    rig = DrawingRig.build(cell, 1, cell.backend_config((64, 64), SIZE), "brush")
    model, data = rig.scene.arm_scene.model, rig.env.data
    arm = ArmBrushStepper(rig, cell, CANVAS_MM, "commanded")
    camera = WRIST_CAMERA
    calibration = WristCalibration(**json.loads((REPOSITORY_ROOT / "configs/wrist_view.json").read_text()))
    chars = list(dict.fromkeys(args.chars))
    arm.reset(np.load(args.rows / f"ma_shan_zheng_{chars[0]}.npy")[0])
    geometry = WristGeometry.of_scene(model, data, DRAWING_ARM, SIZE, DILATION)
    view = WristView(model, DRAWING_ARM, SIZE, cell.paper_top, calibration, geometry.self_mask)
    summary: dict[str, object] = {}
    for char in chars:
        rows = np.load(args.rows / f"ma_shan_zheng_{char}.npy")
        arm.reset(rows[0])
        shape = arm.mask().shape
        rendered = PaperInkMap(shape, arm.px_per_mm, view, arm.world_xy)
        gpu = CameraInkMap(geometry, cell.canvas.pen_yaw, arm.px_per_mm, 0.0, device, "world", None, False)
        gpu.start(1, shape)
        history = deque([arm.mask() > 0], maxlen=RECENT + 1)
        recent, older = [], []
        for t in range(1, len(rows)):
            arm.goto(rows[t])
            image = rig.renderer.render(data, camera)
            rendered.update(image, data, arm.commanded()[:2])
            ink = torch.from_numpy((arm.mask() > 0).astype(np.float32)).to(device)[None]
            gpu.step_read(ink, torch.from_numpy(arm.pose()).to(device)[None])
            now = arm.mask() > 0
            history.append(now)
            new = now & ~history[0]
            old = now & ~new
            if new.any():
                recent.append(float((rendered.map & new).sum() / new.sum()))
            if old.any():
                older.append(float((rendered.map & old).sum() / old.sum()))
        exact = arm.mask() > 0
        g = gpu.map[0].cpu().numpy() > 0.5
        r = rendered.map
        summary[char] = {"steps": len(rows) - 1, "map_iou": iou(r, exact),
                         "ink_held": float((r & exact).sum() / max(exact.sum(), 1)),
                         "false_ink": float((r & ~exact).sum() / max(r.sum(), 1)),
                         "gpu_vs_rendered_iou": iou(g, r), "gpu_map_iou": iou(g, exact),
                         "recent_held_mean": float(np.mean(recent)), "older_held_mean": float(np.mean(older))}
        picture = np.concatenate([exact, r, g], axis=1)
        Image.fromarray(((1 - picture) * 255).astype(np.uint8)).save(args.out / f"{char}.png")
        print(char, json.dumps(summary[char]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
