"""Reachability of the pen tip over a painter-frame grid, per pen yaw, for the drawing arm (right).

For each yaw and grid point (x, y):
1. draw height: `PenIK.solve_from_seeds` at (x, y, z_draw) with `PenIK.pen_down_quat(yaw)`;
2. lift height: `PenIK.solve` at (x, y, z_lift), warm-started from the draw solution, then `PenIK.on_branch`;
3. boundary margins (`LimitMonitor.margins`) of both solutions;
4. contacts of the right arm's collision geoms with the table top or the left arm's collision geoms, for both
   solutions, with the left arm at the given configuration and both grippers at the pen closure.

A point is ok when both heights converge on the branch, both margins are >= 0 at both heights (within the boundary)
and neither solution has such a contact. The margins are the minimum over both heights; they are NaN where a height
does not converge on the branch.

Grippers: `left_main_joint` at `ArmScene.gripper_pen_ctrl` and the other finger joints from the model's joint
equalities on it, the configuration the finger lookup gives at that closure.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor
from ur3_draw.scene.arm_index import ArmIndex
from ur3_draw.scene.scene_factory import ArmScene

TABLE_GEOM: str = "table_top"


@dataclass(frozen=True)
class ScanGrid:
    x: np.ndarray  # (n_x,) m, painter frame
    y: np.ndarray  # (n_y,) m
    z_draw: float  # m, paper top, painter frame
    z_lift: float  # m, paper top + 0.09 * s_max, s_max = 0.5
    yaws: np.ndarray  # (n_yaw,) rad


@dataclass(frozen=True)
class ReachabilityMap:
    grid: ScanGrid
    ok: np.ndarray  # (n_yaw, n_x, n_y) bool
    elbow_margin: np.ndarray  # (n_yaw, n_x, n_y) deg, minimum over both heights; NaN where IK fails
    wrist_margin: np.ndarray  # (n_yaw, n_x, n_y) m


class ReachabilityScan:
    """Owns a scratch MjData for the contact check."""

    def __init__(self, scene: ArmScene, ik: PenIK, monitor: LimitMonitor, frame: PainterFrame,
                 left_q: np.ndarray) -> None:
        self._model = scene.model
        self._right = scene.right
        self._ik = ik
        self._monitor = monitor
        self._frame = frame
        self._data = mujoco.MjData(scene.model)
        self._data.qpos[scene.left.qpos_adr] = left_q
        for arm in (scene.left, scene.right):
            self._close_gripper(arm, scene.gripper_pen_ctrl)
        self._right_geoms = frozenset(int(g) for g in scene.right.geom_ids)
        self._obstacles = frozenset([scene.model.geom(TABLE_GEOM).id, *(int(g) for g in scene.left.geom_ids)])

    def run(self, grid: ScanGrid) -> ReachabilityMap:
        shape = (len(grid.yaws), len(grid.x), len(grid.y))
        ok = np.zeros(shape, dtype=bool)
        elbow = np.full(shape, np.nan)
        wrist = np.full(shape, np.nan)
        for k, yaw in enumerate(grid.yaws):
            quat = PenIK.pen_down_quat(float(yaw))
            for i, x in enumerate(grid.x):
                for j, y in enumerate(grid.y):
                    draw = self._ik.solve_from_seeds(self._frame.to_world(np.array([x, y, grid.z_draw])), quat)
                    if not draw.converged:
                        continue
                    lift = self._ik.solve(self._frame.to_world(np.array([x, y, grid.z_lift])), quat, draw.q)
                    if not (lift.converged and self._ik.on_branch(lift.q)):
                        continue
                    m_draw, m_lift = self._monitor.margins(draw.q), self._monitor.margins(lift.q)
                    elbow[k, i, j] = min(m_draw.elbow_deg, m_lift.elbow_deg)
                    wrist[k, i, j] = min(m_draw.wrist_axis, m_lift.wrist_axis)
                    contacts = self.contacts(draw.q) + self.contacts(lift.q)
                    ok[k, i, j] = elbow[k, i, j] >= 0.0 and wrist[k, i, j] >= 0.0 and contacts == 0
        return ReachabilityMap(grid=grid, ok=ok, elbow_margin=elbow, wrist_margin=wrist)

    def contacts(self, q_right: np.ndarray) -> int:
        """Contacts of the right arm's collision geoms with the table top or the left arm at configuration q_right."""
        m, d = self._model, self._data
        d.qpos[self._right.qpos_adr] = q_right
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        count = 0
        for g1, g2 in d.contact.geom[:d.ncon]:
            g1, g2 = int(g1), int(g2)
            right_first = g1 in self._right_geoms and g2 in self._obstacles
            right_second = g2 in self._right_geoms and g1 in self._obstacles
            if right_first or right_second:
                count += 1
        return count

    def _close_gripper(self, arm: ArmIndex, ctrl: float) -> None:
        m, d = self._model, self._data
        driver = int(m.actuator_trnid[arm.gripper_actuator_id, 0])
        d.qpos[arm.gripper_qpos_adr] = ctrl
        for e in range(m.neq):
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and int(m.eq_obj2id[e]) == driver:
                coef = m.eq_data[e, :5]
                follower = int(m.jnt_qposadr[m.eq_obj1id[e]])
                d.qpos[follower] = float(np.polyval(coef[::-1], ctrl))
