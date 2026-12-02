"""Wrist view (`ur3_draw/runtime/wrist_view.py`) during brush writing on the arm: visibility, registration, reading.

Usage: MUJOCO_GL=egl check_wrist_view.py --rows DIR --chars 我月光 --out DIR [--every 1]

Saved 6-axis glyph rows (canvas mm, `ma_shan_zheng_<char>.npy`) are written by the arm on the scene's servos
(`ArmBrushStepper`, commanded anchor, `configs/brush_dragged_lean.json`, 100 mm canvas). The wrist camera renders at
`SIZE` (the D405's 1280 x 720 colour mode). Per step, on two grids around the handle placed as the student's patches
(`gpu_plan_observation.py`): the context, `PATCH_PX` cells over 40 mm at 2 px/mm, and the fovea, `FOVEA_PX` cells over
16 mm at 4 px/mm:
- inside: the fraction of cells whose paper point projects inside the image; valid: inside and outside the self
  mask (`wrist_self_mask`, dilation `DILATION`, computed once with the brush lifted at the first row);
- visible: the fraction of cells whose paper point is the first hit of the ray from the camera (`mj_ray`, the camera
  body excluded): the paper is really seen there;
- ink: the camera's ink coverage against the exact ink (the canvas raster block-averaged onto the cells) on the
  visible cells (MAE) and on the valid cells that are not visible (the brush read as ink: mean camera ink there);
- new ink: of the canvas pixels inked in the last `RECENT` steps inside the context, the fraction on visible cells.
Calibration (`WristCalibration`, written to `<out>/wrist_view.json` and `configs/wrist_view.json` with --write-config):
the median grey of visible cells with exact ink 0 (paper) and of visible cells with exact ink 1 (ink) over the steps of
the first glyph.
`--hand-eye-error MM DEG` offsets the view's hand-eye estimate (not the scene's camera) by MM along the camera x axis
and DEG about it, as a calibration error; the calibration is then read through that estimate.
Writes `<out>/summary.json`, `<out>/<char>_steps.npz` and example frames (`<out>/frames/`).
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.color import rgb2gray

from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.wrist_mask import wrist_self_mask
from ur3_draw.runtime.wrist_view import WRIST_CAMERA, WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.sheet_spec import PAPER_GEOM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (720, 1280)  # wrist image height, width
DILATION: int = 2  # px
RECENT: int = 5  # steps of new ink
FOVEA_PX_PER_MM: float = 4.0
FRAME_EVERY: int = 100  # steps between saved example frames
SURFACE_TOL: float = 0.0005  # m: a ray hit this close to the paper point sees it


def grid(handle_mm: np.ndarray, n: int, px_per_mm: float) -> np.ndarray:
    """(n, n, 2) canvas mm of the cell centres of the window placed as `GpuPlanObserver.patches`."""
    origin = np.floor(handle_mm[::-1] * px_per_mm).astype(np.int64) - n // 2  # (row, col)
    rows = (origin[0] + np.arange(n) + 0.5) / px_per_mm
    cols = (origin[1] + np.arange(n) + 0.5) / px_per_mm
    cc, rr = np.meshgrid(cols, rows)
    return np.stack([cc, rr], axis=-1)  # canvas (x, y) mm


def exact_on(mask: np.ndarray, cells_mm: np.ndarray, px_per_mm: float, cell_mm: float) -> np.ndarray:
    """Canvas raster (4 px/mm) averaged over each cell of side `cell_mm` (0 outside the canvas)."""
    k = max(1, int(round(cell_mm * px_per_mm)))
    padded = np.pad(mask.astype(np.float64), k)
    integral = padded.cumsum(0).cumsum(1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    r0 = np.floor((cells_mm[..., 1] - cell_mm / 2) * px_per_mm).astype(np.int64) + k
    c0 = np.floor((cells_mm[..., 0] - cell_mm / 2) * px_per_mm).astype(np.int64) + k
    r0 = np.clip(r0, 0, padded.shape[0] - k)
    c0 = np.clip(c0, 0, padded.shape[1] - k)
    total = integral[r0 + k, c0 + k] - integral[r0, c0 + k] - integral[r0 + k, c0] + integral[r0, c0]
    return total / (k * k)


def visible(model: mujoco.MjModel, data: mujoco.MjData, points: np.ndarray, paper: int) -> np.ndarray:
    """(..., 3) world points -> (...) bool: the ray from the camera to the point first hits the paper there."""
    camera = model.camera(f"{DRAWING_ARM}/{WRIST_CAMERA}").id
    origin = data.cam_xpos[camera].copy()
    flat = points.reshape(-1, 3)
    vec = flat - origin
    dist = np.linalg.norm(vec, axis=1)
    rays = vec / dist[:, None]
    hit = np.full(len(flat), -1, dtype=np.int32)
    distance = np.zeros(len(flat))
    mujoco.mj_multiRay(model, data, origin, rays.reshape(-1).copy(), None, 1, int(model.cam_bodyid[camera]), hit,
                       distance, None, len(flat), 5.0)
    return ((hit == paper) & (np.abs(distance - dist) < SURFACE_TOL)).reshape(points.shape[:-1])


class Run:
    """The arm, the wrist view and the per-step measures of one glyph's rows."""

    def __init__(self, out: Path, every: int) -> None:
        brush = BrushConfig.load(REPOSITORY_ROOT / BRUSH)
        self.cell = Workcell(REPOSITORY_ROOT, brush)
        self.rig = DrawingRig.build(self.cell, 1, self.cell.backend_config((64, 64), SIZE), "brush")
        self.model, self.data = self.rig.scene.arm_scene.model, self.rig.env.data
        self.arm = ArmBrushStepper(self.rig, self.cell, CANVAS_MM, "commanded")
        self.paper = self.model.geom(PAPER_GEOM).id
        self.camera = f"{DRAWING_ARM}/{WRIST_CAMERA}"
        self.out = out
        self.every = every
        self.view: WristView | None = None

    def start(self, rows: np.ndarray) -> dict:
        """Reset at the first row; the first call also builds the self mask and the view."""
        self.arm.reset(rows[0])
        info: dict = {}
        if self.view is None:
            mask = wrist_self_mask(self.model, self.data, DRAWING_ARM, SIZE, DILATION)
            Image.fromarray((mask * 255).astype(np.uint8)).save(self.out / "self_mask.png")
            self.view = WristView(self.model, DRAWING_ARM, SIZE, self.cell.paper_top, WristCalibration(1.0, 0.0),
                                  mask)
            cam = self.model.camera(self.camera).id
            rot, pos = self.view.camera_pose(self.data)
            info = {"self_mask_fraction": float(mask.mean()),
                    "hand_eye_position_error_m": float(np.linalg.norm(pos - self.data.cam_xpos[cam])),
                    "hand_eye_rotation_error": float(np.abs(rot - self.data.cam_xmat[cam].reshape(3, 3)).max())}
        return info

    def glyph(self, char: str, rows: np.ndarray, frames: bool) -> dict[str, np.ndarray]:
        arm, view, data = self.arm, self.view, self.data
        keys = ("t", "pressed", "ctx_inside", "ctx_valid", "ctx_visible", "fov_inside", "fov_valid", "fov_visible",
                "mae_visible", "ink_on_hidden_valid", "new_cells", "new_visible", "grey_paper", "grey_ink")
        stats: dict[str, list] = {k: [] for k in keys}
        recent: list[np.ndarray] = [arm.mask() > 0]
        for t in range(1, len(rows)):
            arm.goto(rows[t])
            mask = arm.mask() > 0
            recent = (recent + [mask])[-(RECENT + 1):]
            if t % self.every:
                continue
            image = self.rig.renderer.render(data, self.camera)
            grey_image = rgb2gray(image)
            handle = arm.commanded()[:2]
            for name, n, res in (("fov", FOVEA_PX, FOVEA_PX_PER_MM), ("ctx", PATCH_PX, PATCH_PX_PER_MM)):
                cells = grid(handle, n, res)
                world = arm.world_xy(cells)
                patch = view.read(image, data, world)
                seen = visible(self.model, data, view.paper_points(world), self.paper)
                stats[f"{name}_inside"].append(float(patch.inside.mean()))
                stats[f"{name}_valid"].append(float(patch.valid.mean()))
                stats[f"{name}_visible"].append(float(seen.mean()))
            exact = exact_on(mask, cells, arm.px_per_mm, 1.0 / PATCH_PX_PER_MM)
            stats["t"].append(t)
            stats["pressed"].append(bool(rows[t, 2] > 0.0))
            stats["mae_visible"].append(float(np.abs(patch.ink - exact)[seen].mean()) if seen.any() else np.nan)
            hidden_valid = patch.valid & ~seen
            stats["ink_on_hidden_valid"].append(float(patch.ink[hidden_valid].mean()) if hidden_valid.any()
                                                else np.nan)
            new = exact_on(recent[-1] & ~recent[0], cells, arm.px_per_mm, 1.0 / PATCH_PX_PER_MM) > 0
            stats["new_cells"].append(int(new.sum()))
            stats["new_visible"].append(float(seen[new].mean()) if new.any() else np.nan)
            px, _ = view.project(data, view.paper_points(world))
            g = map_coordinates(grey_image, [px[..., 1].reshape(-1) - 0.5, px[..., 0].reshape(-1) - 0.5], order=1,
                                mode="nearest").reshape(px.shape[:-1])
            stats["grey_paper"].append(float(np.median(g[seen & (exact == 0.0)])) if (seen & (exact == 0.0)).any()
                                       else np.nan)
            stats["grey_ink"].append(float(np.median(g[seen & (exact == 1.0)])) if (seen & (exact == 1.0)).any()
                                     else np.nan)
            if frames and t % FRAME_EVERY == 0:
                sheet = np.concatenate([np.kron(a, np.ones((4, 4))) for a in
                                        (exact, patch.ink, seen.astype(float), patch.valid.astype(float))], axis=1)
                Image.fromarray(image).save(self.out / "frames" / f"{char}_{t:04d}_wrist.png")
                Image.fromarray((255 - 255 * sheet).astype(np.uint8)).save(
                    self.out / "frames" / f"{char}_{t:04d}_exact_camera_visible_valid.png")
        return {k: np.array(v) for k, v in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--hand-eye-error", type=float, nargs=2, default=(0.0, 0.0), metavar=("MM", "DEG"),
                        help="hand-eye estimate off by MM along the camera x axis and DEG about it")
    args = parser.parse_args()
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    run = Run(args.out, args.every)
    chars = list(dict.fromkeys(args.chars))
    summary: dict = {"size": list(SIZE), "chars": {}}
    first = np.load(args.rows / f"ma_shan_zheng_{chars[0]}.npy")
    summary.update(run.start(first))
    if any(args.hand_eye_error):
        mm, deg = args.hand_eye_error
        rotation, position = run.view.hand_eye
        a = np.radians(deg)
        about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
        run.view.hand_eye = (rotation @ about_x, position + rotation @ np.array([mm / 1000.0, 0.0, 0.0]))
        summary["hand_eye_error"] = {"mm": mm, "deg": deg}
    calib_pass = run.glyph(chars[0], first, frames=False)
    calibration = WristCalibration(paper_grey=float(np.nanmedian(calib_pass["grey_paper"])),
                                   ink_grey=float(np.nanmedian(calib_pass["grey_ink"])))
    run.view.calibration = calibration
    summary["calibration"] = {"paper_grey": calibration.paper_grey, "ink_grey": calibration.ink_grey,
                              "from": chars[0]}
    print("calibration", summary["calibration"], flush=True)
    for char in chars:
        rows = np.load(args.rows / f"ma_shan_zheng_{char}.npy")
        run.start(rows)
        arrays = run.glyph(char, rows, frames=True)
        np.savez_compressed(args.out / f"{char}_steps.npz", **arrays)
        pressed = arrays["pressed"]
        entry = {"steps": int(len(pressed)), "pressed_steps": int(pressed.sum())}
        for key in ("ctx_inside", "ctx_valid", "ctx_visible", "fov_inside", "fov_valid", "fov_visible",
                    "mae_visible", "ink_on_hidden_valid", "new_visible"):
            v = arrays[key][pressed]
            entry[key] = {"mean": float(np.nanmean(v)), "p10": float(np.nanpercentile(v, 10)),
                          "p90": float(np.nanpercentile(v, 90))}
        summary["chars"][char] = entry
        print(char, json.dumps(entry), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    if args.write_config:
        (REPOSITORY_ROOT / "configs/wrist_view.json").write_text(json.dumps(
            {"paper_grey": calibration.paper_grey, "ink_grey": calibration.ink_grey}, indent=2) + "\n")


if __name__ == "__main__":
    main()
