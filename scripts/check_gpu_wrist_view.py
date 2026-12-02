"""The GPU wrist reading (`gpu_wrist_view.py`) against the rendered wrist view (`wrist_view.py`) on the same states.

Usage: MUJOCO_GL=egl check_gpu_wrist_view.py --rows DIR --chars 月我光 --out DIR [--every 2]

The rows run on the arm's servos as in `scripts/check_wrist_view.py` (same brush, canvas, image size, self mask,
calibration `configs/wrist_view.json`). At every `--every`-th row, on the context and fovea grids around the
commanded handle: the rendered reading (`WristView.read` of the `right/wrist_cam` render) and the GPU reading
(`GpuWristView.read` of the arm's canvas ink at its simulated 6-axis pose, no noise). Measured:
- camera pose: the GPU camera from the tip pose against `WristView.camera_pose` (position mm, rotation angle deg);
- valid: IoU of the two valid masks;
- ink: on the cells valid in both, mean |GPU - render| and mean GPU - render.
Then the GPU reading's time for a batch of `BATCH` random states (context and fovea, CUDA).
Writes `<out>/summary.json`.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX
from ur3_draw.brush_learning.gpu_wrist_view import GpuWristView
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.runtime.wrist_view import WRIST_CAMERA, WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (720, 1280)
DILATION: int = 2
FOVEA_PX_PER_MM: float = 4.0
PATCH_IMAGE_PX: dict[str, int] = {"ctx": 112, "fov": 48}
BATCH: int = 256


def grid(handle_mm: np.ndarray, n: int, px_per_mm: float) -> np.ndarray:
    """(n, n, 2) canvas mm of the window's cell centres, placed as `GpuPlanObserver.patches`."""
    origin = np.floor(handle_mm[::-1] * px_per_mm).astype(np.int64) - n // 2
    rows = (origin[0] + np.arange(n) + 0.5) / px_per_mm
    cols = (origin[1] + np.arange(n) + 0.5) / px_per_mm
    cc, rr = np.meshgrid(cols, rows)
    return np.stack([cc, rr], axis=-1)


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    rig = DrawingRig.build(cell, 1, cell.backend_config((64, 64), SIZE), "brush")
    model, data = rig.scene.arm_scene.model, rig.env.data
    arm = ArmBrushStepper(rig, cell, CANVAS_MM, "commanded")
    camera = f"{DRAWING_ARM}/{WRIST_CAMERA}"
    calibration = WristCalibration(**json.loads((REPOSITORY_ROOT / "configs/wrist_view.json").read_text()))
    chars = list(dict.fromkeys(args.chars))
    arm.reset(np.load(args.rows / f"ma_shan_zheng_{chars[0]}.npy")[0])
    geometry = WristGeometry.of_scene(model, data, DRAWING_ARM, SIZE, DILATION)
    view = WristView(model, DRAWING_ARM, SIZE, cell.paper_top, calibration, geometry.self_mask)
    gpu = {name: GpuWristView(geometry, cell.canvas.pen_yaw, arm.px_per_mm, PATCH_IMAGE_PX[name], 0.0, device)
           for name in PATCH_IMAGE_PX}
    windows = {"ctx": (PATCH_PX, PATCH_PX_PER_MM), "fov": (FOVEA_PX, FOVEA_PX_PER_MM)}
    origin_xy = arm.world_xy(np.zeros(2))
    rec: dict[str, list] = {k: [] for k in ("pos_mm", "rot_deg", "ctx_iou", "ctx_mae", "ctx_bias", "fov_iou",
                                            "fov_mae", "fov_bias", "pressed")}
    for char in chars:
        rows = np.load(args.rows / f"ma_shan_zheng_{char}.npy")
        arm.reset(rows[0])
        for t in range(1, len(rows)):
            arm.goto(rows[t])
            if t % args.every:
                continue
            image = rig.renderer.render(data, camera)
            ink = torch.from_numpy((arm.mask() > 0).astype(np.float32)).to(device)[None]
            pose = torch.from_numpy(arm.pose()).to(device)[None]
            r_wv, p_wv = view.camera_pose(data)
            r_g, p_g = gpu["ctx"].camera(pose)
            p_w = np.array([*(p_wv[:2] - origin_xy), p_wv[2] - cell.paper_top])
            rec["pos_mm"].append(float(np.linalg.norm(p_g[0].cpu().numpy() - p_w) * 1000.0))
            rec["rot_deg"].append(rotation_angle_deg(r_g[0].cpu().numpy(), r_wv))
            rec["pressed"].append(bool(rows[t, 2] > 0.0))
            handle = arm.commanded()[:2]
            for name, (n, res) in windows.items():
                cells = grid(handle, n, res)
                rendered = view.read(image, data, arm.world_xy(cells))
                g_ink, g_valid = gpu[name].read(ink, pose, torch.from_numpy(cells).to(device)[None])
                g_ink, g_valid = g_ink[0].cpu().numpy(), g_valid[0].cpu().numpy()
                both = g_valid & rendered.valid
                rec[f"{name}_iou"].append(float(both.sum() / max((g_valid | rendered.valid).sum(), 1)))
                diff = (g_ink - rendered.ink)[both]
                rec[f"{name}_mae"].append(float(np.abs(diff).mean()) if both.any() else np.nan)
                rec[f"{name}_bias"].append(float(diff.mean()) if both.any() else np.nan)
        print(char, "steps", len(rec["pressed"]), flush=True)
    arrays = {k: np.array(v) for k, v in rec.items()}
    pressed = arrays["pressed"]
    summary: dict = {"steps": int(len(pressed)), "pressed_steps": int(pressed.sum())}
    for key in ("pos_mm", "rot_deg", "ctx_iou", "ctx_mae", "ctx_bias", "fov_iou", "fov_mae", "fov_bias"):
        v = arrays[key][pressed]
        summary[key] = {"mean": float(np.nanmean(v)), "p95": float(np.nanpercentile(v, 95)),
                        "max": float(np.nanmax(v)), "min": float(np.nanmin(v))}
    gen = torch.Generator(device="cpu").manual_seed(0)
    ink = (torch.rand(BATCH, 400, 400, generator=gen) > 0.7).float().to(device)
    pose = torch.zeros(BATCH, 6, dtype=torch.float64)
    pose[:, 0:2] = 20.0 + 60.0 * torch.rand(BATCH, 2, generator=gen, dtype=torch.float64)
    pose[:, 2] = 8.0 * torch.rand(BATCH, generator=gen, dtype=torch.float64)
    pose[:, 3] = 0.4 * (torch.rand(BATCH, generator=gen, dtype=torch.float64) - 0.5)
    pose[:, 4:6] = 0.3 * (torch.rand(BATCH, 2, generator=gen, dtype=torch.float64) - 0.5)
    pose = pose.to(device)
    timing = {}
    for name, (n, res) in windows.items():
        cells = torch.from_numpy(np.stack([grid(p[:2], n, res) for p in pose.cpu().numpy()])).to(device)
        for _ in range(3):
            gpu[name].read(ink, pose, cells)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            gpu[name].read(ink, pose, cells)
        torch.cuda.synchronize()
        timing[name] = (time.perf_counter() - start) / 10 * 1000.0
    summary["gpu_ms_per_batch"] = {"batch": BATCH, **timing}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
