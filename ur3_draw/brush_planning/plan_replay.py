"""The ink a `BrushPlan` gives under ideal tracking: the planned tool-tip path and yaw fed to an ink model without the
arm.

Tip of row t in world coordinates: the row's xy (`CanvasMap.to_ur3` of `targets_burger`, then `PainterFrame`) at the
paper top minus the row's planned depth (`BrushPlan.depth`), so a row in the air (depth 0) lies on the paper top and
does not press. The commanded z of a lag-aware plan is not used. Yaw of row t: `CanvasConfig.pen_yaw` +
`BrushPlan.yaw[t]` (rad about world z), the yaw the episode runner's IK targets. `replay` resets the ink model,
updates it with each row's tip and yaw in order and returns its record.
"""

import numpy as np

from ur3_draw.brush_planning.target_builder import BrushPlan
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.runtime.ink_model import InkModel, InkRecord


class PlanInkReplay:
    def __init__(self, canvas: CanvasConfig, frame: PainterFrame) -> None:
        self.canvas = canvas
        self.frame = frame

    def tips_world(self, plan: BrushPlan) -> np.ndarray:
        """(T, 3) world m."""
        painter = self.canvas.canvas_map.to_ur3(plan.targets_burger)
        painter[:, 2] = self.canvas.canvas_map.paper_top_z - plan.depth
        return self.frame.to_world(painter)

    def yaws(self, plan: BrushPlan) -> np.ndarray:
        """(T,) rad about world z: the planned tool yaw pen_yaw + `plan.yaw`."""
        return self.canvas.pen_yaw + plan.yaw

    def replay(self, plan: BrushPlan, ink: InkModel) -> InkRecord:
        ink.reset()
        for tip, yaw in zip(self.tips_world(plan), self.yaws(plan)):
            ink.update(tip, float(yaw))
        return ink.record()
