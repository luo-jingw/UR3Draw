"""One glyph's 6-axis canvas rows on the paper as the controller believes it lies: tool-tip targets in world.

`GlyphFrame(cell_uv_mm, estimate, paper_centre, paper_size_xy, paper_top, pen_yaw, max_depth_mm)`, for the
character's cell (`SheetLayout.cell`, paper frame mm) and the paper pose the controller estimated (`SheetPose`):
- position: canvas (x, y) mm -> paper (u, v) = cell + (x, y) -> nominal world (x0 + v, y0 + u) / 1000 ((x0, y0) the
  nominal paper's corner) -> world by the estimated pose (`PaperSheet.to_world`'s map with the estimate); z = the
  paper top - depth, the depth clipped as the steppers clip it (`clip_pose`);
- orientation: `ToolOrientation(pen_yaw + twist + theta, beta, phi)`, the world lean vector of the row
  (`world_lean_vector`) turned by the estimate's theta, beta its length and phi its angle;
- `canvas_xy(world_xy)` and `row(tip, orientation)`: the inverse maps, a world point to canvas mm and a world tool tip
  with its `ToolOrientation` to the 6-axis canvas row (depth = the paper top - tip z, unclipped), the pose a closed-loop
  controller reads from the joints.
The glyph turns with the paper: its strokes keep their place and direction on the paper when the estimate is right.
"""

import math

import numpy as np

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM
from ur3_draw.brush_learning.pose6 import (DEPTH, LEAN_X, LEAN_Y, POSE6_DIM, TWIST, canvas_lean_vector,
                                           clip_pose, world_lean_vector)
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.paper_sheet import SheetPose

MM: float = 1000.0


class GlyphFrame:
    def __init__(self, cell_uv_mm: np.ndarray, estimate: SheetPose, paper_centre: np.ndarray,
                 paper_size_xy: np.ndarray, paper_top: float, pen_yaw: float, max_depth_mm: float) -> None:
        self.cell = np.asarray(cell_uv_mm, dtype=float)
        self.estimate = estimate
        self.centre = np.asarray(paper_centre, dtype=float)
        self.corner = self.centre - np.asarray(paper_size_xy, dtype=float) / 2.0
        self.paper_top = paper_top
        self.pen_yaw = pen_yaw
        self.max_depth_mm = max_depth_mm
        c, s = math.cos(estimate.theta), math.sin(estimate.theta)
        self.rotation = np.array([[c, -s], [s, c]])

    def world_xy(self, xy_mm: np.ndarray) -> np.ndarray:
        """(..., 2) canvas mm -> (..., 2) world xy m."""
        xy = np.asarray(xy_mm, dtype=float)
        u, v = self.cell[0] + xy[..., 0], self.cell[1] + xy[..., 1]
        nominal = np.stack([self.corner[0] + v / MM, self.corner[1] + u / MM], -1)
        shift = np.array([self.estimate.x, self.estimate.y])
        return self.centre + shift + (nominal - self.centre) @ self.rotation.T

    def tip(self, row: np.ndarray) -> np.ndarray:
        r = clip_pose(np.asarray(row, dtype=float), MAX_HEIGHT_MM, self.max_depth_mm)
        xy = self.world_xy(r[:2])
        return np.array([xy[0], xy[1], self.paper_top - r[2] / MM])

    def orientation(self, row: np.ndarray) -> ToolOrientation:
        r = clip_pose(np.asarray(row, dtype=float), MAX_HEIGHT_MM, self.max_depth_mm)
        lean = self.rotation @ world_lean_vector(r)
        beta = math.hypot(float(lean[0]), float(lean[1]))
        phi = math.atan2(float(lean[1]), float(lean[0])) if beta > 0.0 else 0.0
        return ToolOrientation(self.pen_yaw + float(r[TWIST]) + self.estimate.theta, beta, phi)

    def canvas_xy(self, world_xy: np.ndarray) -> np.ndarray:
        """(..., 2) world xy m -> (..., 2) canvas mm, the inverse of `world_xy`."""
        p = np.asarray(world_xy, dtype=float)
        shift = np.array([self.estimate.x, self.estimate.y])
        nominal = self.centre + (p - self.centre - shift) @ self.rotation
        u = (nominal[..., 1] - self.corner[1]) * MM - self.cell[0]
        v = (nominal[..., 0] - self.corner[0]) * MM - self.cell[1]
        return np.stack([u, v], -1)

    def row(self, tip: np.ndarray, orientation: ToolOrientation) -> np.ndarray:
        """(6,) the canvas row of a world tool tip (3,) and its orientation, the inverse of `tip` and `orientation`."""
        out = np.zeros(POSE6_DIM)
        out[0:2] = self.canvas_xy(np.asarray(tip, dtype=float)[:2])
        out[DEPTH] = (self.paper_top - float(tip[2])) * MM
        out[TWIST] = math.remainder(orientation.yaw - self.pen_yaw - self.estimate.theta, 2.0 * math.pi)
        out[LEAN_X:LEAN_Y + 1] = canvas_lean_vector(orientation.lean, orientation.lean_azimuth - self.estimate.theta)
        return out
