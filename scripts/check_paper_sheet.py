"""The brush ink stays on the paper when the paper moves (`PaperSheet`, `ur3_draw/runtime/paper_sheet.py`).

Usage: MUJOCO_GL=egl check_paper_sheet.py --out DIR

On the brush scene (`configs/brush_dragged_lean.json`), the right arm writes a 40 mm line along painter +x at the
canvas centre (4 mm deep), then moves to the survey pose (`SURVEY_XY`, `SURVEY_HEIGHT`, out of `cam_high`'s view of
the paper). `cam_high` renders the paper at 1920 x 1080. Then the paper moves by `MOVE` (dx, dy m, dtheta rad) and is
rendered again; the arm writes a second line at the same world place, and the paper is rendered a third time.

Per render, the inked raster pixels (the ink's own raster, in the paper's frame) are mapped to world by the sheet's
pose at the render, or by the nominal pose, and projected into the image (the camera's pinhole: vertical field of
view, principal point at the centre). Measured there: the mean rendered grey, against the paper's grey (the median
over the paper's outline away from the ink). Writes `<out>/summary.json` and the three renders.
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
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (1080, 1920)
SURVEY_XY: tuple[float, float] = (0.25, -0.19)  # m, painter frame (docs/paper_view.md -> Survey pose)
SURVEY_HEIGHT: float = 0.10  # m above the paper top
MOVE: tuple[float, float, float] = (0.015, -0.010, np.radians(8.0))


def project(model: mujoco.MjModel, data: mujoco.MjData, points: np.ndarray) -> np.ndarray:
    """(N, 3) world -> (N, 2) cam_high image (x, y) px."""
    cam = model.camera(CAM_HIGH).id
    rotation = data.cam_xmat[cam].reshape(3, 3)
    local = (points - data.cam_xpos[cam]) @ rotation
    focal = 0.5 * SIZE[0] / np.tan(np.radians(float(model.cam_fovy[cam])) / 2.0)
    depth = -local[:, 2]
    return np.stack([0.5 * SIZE[1] + focal * local[:, 0] / depth, 0.5 * SIZE[0] - focal * local[:, 1] / depth], -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    rig = DrawingRig.build(cell, 1, cell.backend_config((64, 64), (64, 64)), "brush")
    model, data = rig.scene.arm_scene.model, rig.env.data
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SIZE[1])
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), SIZE[0])
    renderer = CameraRenderer(model, {CAM_HIGH: SIZE})
    arm = ArmBrushStepper(rig, cell, CANVAS_MM, "commanded")
    sheet = rig.ink.sheet
    raster = rig.ink.raster
    texture = rig.scene.paper_texture_id
    paper_top = cell.paper_top
    centre = CANVAS_MM / 2.0

    def line() -> None:
        rows = [np.array([centre - 20.0, centre, -5.0, 0, 0, 0])]
        rows += [np.array([centre - 20.0, centre, d, 0, 0, 0]) for d in np.linspace(-4.0, 4.0, 9)]
        rows += [np.array([centre - 20.0 + s, centre, 4.0, 0, 0, 0]) for s in np.arange(1.0, 41.0, 1.0)]
        rows += [np.array([centre + 20.0, centre, d, 0, 0, 0]) for d in np.linspace(3.0, -5.0, 9)]
        for r in rows:
            arm.goto(r)

    def survey() -> None:
        tip = cell.frame.to_world(np.array([[*SURVEY_XY, cell.canvas.canvas_map.paper_top_z + SURVEY_HEIGHT]]))[0]
        result = rig.ik.solve_from_seeds(tip, rig.ik.pen_down_quat(cell.canvas.pen_yaw))
        for _ in range(40):
            rig.env.step(result.q)

    def measure(name: str) -> dict:
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        renderer.upload_texture(texture)
        image = renderer.render(data, CAM_HIGH)
        Image.fromarray(image).save(args.out / f"{name}.png")
        grey = rgb2gray(image)
        rows, cols = np.nonzero(raster.mask())
        px = raster.px_to_world(np.stack([rows + 0.5, cols + 0.5], -1))
        out = {"ink_px": int(len(rows))}
        for label, world in (("sheet_pose", sheet.to_world(px)), ("nominal_pose", px)):
            pts = np.concatenate([world, np.full((len(world), 1), paper_top)], 1)
            uv = project(model, data, pts)
            g = map_coordinates(grey, [uv[:, 1] - 0.5, uv[:, 0] - 0.5], order=1)
            out[f"grey_at_ink_{label}"] = float(g.mean())
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.asarray(cell.canvas.paper.size_xy) / 2.0 * 0.9
        inner = sheet.to_world(cell.paper_centre + corners)
        uv = project(model, data, np.concatenate([inner, np.full((4, 1), paper_top)], 1)).astype(int)
        lo, hi = uv.min(0), uv.max(0)
        patch = grey[lo[1]:hi[1], lo[0]:hi[0]]
        out["paper_grey"] = float(np.median(patch))
        out["pose"] = [sheet.pose.x, sheet.pose.y, float(np.degrees(sheet.pose.theta))]
        return out

    arm.reset(np.array([centre - 20.0, centre, -5.0, 0, 0, 0]))
    line()
    survey()
    summary = {"after_line_1": measure("1_line_nominal")}
    sheet.set_pose(SheetPose(*MOVE))
    summary["after_move"] = measure("2_moved")
    arm.goto(np.array([centre - 20.0, centre, -5.0, 0, 0, 0]))
    for _ in range(20):
        arm.goto(np.array([centre - 20.0, centre, -5.0, 0, 0, 0]))
    line()
    survey()
    summary["after_line_2"] = measure("3_line_on_moved")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
