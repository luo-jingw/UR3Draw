"""The paper's in-plane pose on the table, and the map between world points and points of the paper.

`PaperSheet(model, paper_geom_id, centre_xy)` owns the paper's pose `SheetPose(x, y, theta)`: the shift (m) of its
centre from its nominal place `centre_xy` (world xy, the canvas's paper centre) and its turn (rad) about world z, with
the table plane unchanged. The paper geom (`model.geom_pos`, `model.geom_quat`) follows the pose, and its texture
with it. Points of the paper are given where they lie when the paper is at its nominal place ("nominal" xy, world
metres): the frame of the ink rasters, which therefore stay on the paper.

- `to_world(q)` = c + t + R(theta) (q - c), c the nominal centre, t = (x, y);
- `to_nominal(p)` = c + R(-theta) (p - c - t);
- `set_pose(pose)` places the paper; `move(dx, dy, dtheta)` shifts it by (dx, dy) and turns it by dtheta about its
  current centre. Callers run `mj_kinematics` before rendering or ray casting.
The compiler marks the paper geom as sharing its body's rotation (`geom_sameframe`), in which case `mj_kinematics`
ignores `geom_quat`; the sheet clears that mark so that the turn reaches the geom.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class SheetPose:
    x: float  # m, the paper centre's shift along world x
    y: float  # m, along world y
    theta: float  # rad, the turn about world z


class PaperSheet:
    def __init__(self, model: mujoco.MjModel, paper_geom_id: int, centre_xy: np.ndarray) -> None:
        self._model = model
        self._geom = paper_geom_id
        self._centre = np.asarray(centre_xy, dtype=float).copy()
        self._pos0 = model.geom_pos[paper_geom_id].copy()
        model.geom_sameframe[paper_geom_id] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        self.pose = SheetPose(0.0, 0.0, 0.0)
        self.set_pose(self.pose)

    @staticmethod
    def _rotation(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s], [s, c]])

    def set_pose(self, pose: SheetPose) -> None:
        self.pose = pose
        self._model.geom_pos[self._geom] = [self._pos0[0] + pose.x, self._pos0[1] + pose.y, self._pos0[2]]
        self._model.geom_quat[self._geom] = [math.cos(pose.theta / 2.0), 0.0, 0.0, math.sin(pose.theta / 2.0)]

    def move(self, dx: float, dy: float, dtheta: float) -> None:
        p = self.pose
        self.set_pose(SheetPose(p.x + dx, p.y + dy, p.theta + dtheta))

    def to_world(self, xy_nominal: np.ndarray) -> np.ndarray:
        """(..., 2) points of the paper (nominal xy) -> (..., 2) world xy."""
        q = np.asarray(xy_nominal, dtype=float) - self._centre
        return self._centre + np.array([self.pose.x, self.pose.y]) + q @ self._rotation(self.pose.theta).T

    def to_nominal(self, xy_world: np.ndarray) -> np.ndarray:
        """(..., 2) world xy -> (..., 2) points of the paper (nominal xy)."""
        p = np.asarray(xy_world, dtype=float) - self._centre - np.array([self.pose.x, self.pose.y])
        return self._centre + p @ self._rotation(-self.pose.theta).T
