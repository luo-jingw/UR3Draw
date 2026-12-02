"""Write `configs/wrist_geometry.npz` (`WristGeometry`) from the brush scene: the right arm at the first row of a glyph
(brush lifted, gripper holding it), the wrist camera at `SIZE` (1280 x 720), the self mask dilated by `DILATION`.

Usage: MUJOCO_GL=egl write_wrist_geometry.py --rows FILE.npy [--out configs/wrist_geometry.npz]
"""

import argparse
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (720, 1280)
DILATION: int = 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "configs/wrist_geometry.npz")
    args = parser.parse_args()
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    rig = DrawingRig.build(cell, 1, cell.backend_config((64, 64), SIZE), "brush")
    arm = ArmBrushStepper(rig, cell, CANVAS_MM, "commanded")
    arm.reset(np.load(args.rows)[0])
    geometry = WristGeometry.of_scene(rig.scene.arm_scene.model, rig.env.data, DRAWING_ARM, SIZE, DILATION)
    geometry.save(args.out)
    print(args.out, geometry.size, round(geometry.focal, 3), float(geometry.self_mask.mean()))


if __name__ == "__main__":
    main()
