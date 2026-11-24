"""The ink a row plan gives under ideal tracking: the planned tool-tip path and yaw fed to an ink model without the
arm.

A row plan (`RowPlan`) is any plan with one row per control step in BURGER's painter frame: `targets_burger` (T, 3),
the planned press depth `depth` (T,) m (0 in the air) and the tool yaw offset `yaw` (T,) rad from
`CanvasConfig.pen_yaw`. `BrushPlan` (`target_builder.py`) and `SketchPlan` (`ur3_draw/sketch_planning/
sketch_target_builder.py`) are row plans.

Tip of row t in world coordinates: the row's xy (`CanvasMap.to_ur3` of `targets_burger`, then `PainterFrame`) at the
paper top minus the row's planned depth (`RowPlan.depth`), so a row in the air (depth 0) lies on the paper top and
does not press. The commanded z of a lag-aware plan is not used. Yaw of row t: `CanvasConfig.pen_yaw` +
`RowPlan.yaw[t]` (rad about world z), the yaw the episode runner's IK targets. `replay` resets the ink model,
updates it with each row's tip and yaw in order and returns its record.
"""

from typing import Protocol

import numpy as np

from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.runtime.ink_model import InkModel, InkRecord


class RowPlan(Protocol):
    @property
    def targets_burger(self) -> np.ndarray:
        """(T, 3) BURGER painter frame, the commanded tool-tip targets."""
        ...

    @property
    def depth(self) -> np.ndarray:
        """(T,) m, planned press depth, 0 in the air."""
        ...

    @property
    def yaw(self) -> np.ndarray:
        """(T,) rad, tool yaw offset from `CanvasConfig.pen_yaw`."""
        ...


class PlanInkReplay:
    def __init__(self, canvas: CanvasConfig, frame: PainterFrame) -> None:
        self.canvas = canvas
        self.frame = frame

    def tips_world(self, plan: RowPlan) -> np.ndarray:
        """(T, 3) world m: rows with a planned depth at paper top - depth; rows without one (in the air) at their
        commanded height, at least the paper top, so the tip reaches what the plan visits above the paper (the
        pencil's station visits)."""
        painter = self.canvas.canvas_map.to_ur3(plan.targets_burger)
        top = self.canvas.canvas_map.paper_top_z
        painter[:, 2] = np.where(plan.depth > 0.0, top - plan.depth, np.maximum(painter[:, 2], top))
        return self.frame.to_world(painter)

    def yaws(self, plan: RowPlan) -> np.ndarray:
        """(T,) rad about world z: the planned tool yaw pen_yaw + `plan.yaw`."""
        return self.canvas.pen_yaw + plan.yaw

    def replay(self, plan: RowPlan, ink: InkModel) -> InkRecord:
        ink.reset()
        for tip, yaw in zip(self.tips_world(plan), self.yaws(plan)):
            ink.update(tip, float(yaw))
        return ink.record()
