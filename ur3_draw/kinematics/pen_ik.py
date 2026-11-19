"""Pen-tip inverse kinematics of the drawing arm (right) at a fixed orientation.

`solve` is damped least squares on the pen-tip site with the position and orientation error stacked, the method and
default settings of `ur3_cloth_sim/ur3_cloth/arm_ik.py`: per iteration dq = J^T (J J^T + damping I)^-1 e, the step
norm capped at `max_step`, limited joints clipped to their range. The orientation error is the rotation from the site
frame to the target, expressed in the world frame. `pos_err` and `rot_err` belong to the returned q.

The branch is the inner-shoulder, elbow-up branch of `ur3_cloth_sim/ur3_cloth/arm_branch.py`: elbow joint in
(0.05, 3.1) rad, and the upper arm on the inner side of the base, towards the left arm (+y); the side is read from
the world y of the upper arm's collision geom. The seeds are that file's `RIGHT_SEEDS`, written for base yaw 0 and
turned by the base yaw read from the model.

`solve_from_seeds` returns the first seed's solution that converges on the branch, with wrist_3 wrapped into
[-pi, pi): wrist_3 has no joint range and its servo's control range is +-6.2831 rad, and the wrapped angle is the
same pose. When no seed converges on the branch it returns the attempt with the smallest position error with
`converged` False.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.scene.scene_factory import ArmScene

RIGHT_SEEDS: tuple[np.ndarray, ...] = (  # ur3_cloth_sim/ur3_cloth/arm_branch.py, base yaw 0
    np.array([0.0, -1.9, 1.9, -1.57, -1.57, 0.0]),
    np.array([1.0, -1.4, 1.6, -1.8, -1.57, 0.0]),
    np.array([-1.0, -1.4, 1.6, -1.8, -1.57, 0.0]),
    np.array([0.0, -1.0, 1.2, -1.8, -1.57, 0.0]),
)
ELBOW_RANGE: tuple[float, float] = (0.05, 3.1)  # rad, right-arm elbow on the elbow-up branch
UPPER_ARM_BODY: str = "right/upper_arm_link"
ELBOW: int = 2  # joint index of the elbow in the arm's six joints
WRIST_3: int = 5


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray  # (6,) rad
    converged: bool
    pos_err: float  # m
    rot_err: float  # rad


class PenIK:
    """Owns a scratch MjData; only the right arm's six joints are written into it."""

    def __init__(self, scene: ArmScene, iterations: int, tol_pos: float, tol_rot: float, damping: float,
                 max_step: float) -> None:
        model = scene.model
        arm = scene.right
        if arm.pen_tip_site_id < 0:
            raise ValueError("the right arm has no pen-tip site")
        self._model = model
        self._data = mujoco.MjData(model)
        self._qpos_adr = arm.qpos_adr
        self._dof_adr = arm.dof_adr
        self._site = arm.pen_tip_site_id
        self._base = arm.base_body_id
        self._iterations = iterations
        self._tol_pos = tol_pos
        self._tol_rot = tol_rot
        self._damping = damping
        self._max_step = max_step
        joints = model.dof_jntid[arm.dof_adr]
        self._limited = model.jnt_limited[joints].astype(bool)
        self._lo = model.jnt_range[joints, 0]
        self._hi = model.jnt_range[joints, 1]
        upper_arm = model.body(UPPER_ARM_BODY).id
        self._upper_arm_geom = next(g for g in range(model.ngeom)
                                    if model.geom_bodyid[g] == upper_arm and model.geom_contype[g] != 0)
        mujoco.mj_kinematics(model, self._data)
        base_rotation = self._data.xmat[self._base].reshape(3, 3)
        base_yaw = float(np.arctan2(base_rotation[1, 0], base_rotation[0, 0]))
        turn = np.array([-base_yaw, 0.0, 0.0, 0.0, 0.0, 0.0])
        self._seeds = tuple(seed + turn for seed in RIGHT_SEEDS)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._site_quat = np.zeros(4)
        self._err_rot = np.zeros(3)

    @staticmethod
    def pen_down_quat(yaw: float) -> np.ndarray:
        """(4,) wxyz site orientation: site z -> world -z, site y -> (cos yaw, sin yaw, 0)."""
        down = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])  # site y -> world x, site z -> world -z
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, turn, down)
        return quat

    def seeds(self) -> tuple[np.ndarray, ...]:
        return self._seeds

    def solve(self, target_world: np.ndarray, quat: np.ndarray, q_init: np.ndarray) -> IKResult:
        m, d = self._model, self._data
        q = np.array(q_init, dtype=float)
        target = np.asarray(target_world, dtype=float)
        pos_err = rot_err = np.inf
        for iteration in range(self._iterations + 1):
            d.qpos[self._qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_pos = target - d.site_xpos[self._site]
            rotation = d.site_xmat[self._site]
            mujoco.mju_mat2Quat(self._site_quat, rotation)
            mujoco.mju_subQuat(self._err_rot, quat, self._site_quat)
            err_rot = rotation.reshape(3, 3) @ self._err_rot  # site frame -> world
            pos_err = float(np.linalg.norm(err_pos))
            rot_err = float(np.linalg.norm(err_rot))
            if pos_err < self._tol_pos and rot_err < self._tol_rot:
                return IKResult(q=q, converged=True, pos_err=pos_err, rot_err=rot_err)
            if iteration == self._iterations:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._site)
            jac = np.vstack([self._jacp[:, self._dof_adr], self._jacr[:, self._dof_adr]])
            err = np.concatenate([err_pos, err_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self._damping * np.eye(6), err)
            norm = float(np.linalg.norm(dq))
            if norm > self._max_step:
                dq *= self._max_step / norm
            q = q + dq
            q[self._limited] = np.clip(q[self._limited], self._lo[self._limited], self._hi[self._limited])
        return IKResult(q=q, converged=False, pos_err=pos_err, rot_err=rot_err)

    def solve_from_seeds(self, target_world: np.ndarray, quat: np.ndarray) -> IKResult:
        best: IKResult | None = None
        for seed in self._seeds:
            result = self.solve(target_world, quat, seed)
            if result.converged and self.on_branch(result.q):
                q = result.q.copy()
                q[WRIST_3] = float((q[WRIST_3] + np.pi) % (2 * np.pi) - np.pi)
                return IKResult(q=q, converged=True, pos_err=result.pos_err, rot_err=result.rot_err)
            if best is None or result.pos_err < best.pos_err:
                best = result
        assert best is not None
        return IKResult(q=best.q, converged=False, pos_err=best.pos_err, rot_err=best.rot_err)

    def on_branch(self, q: np.ndarray) -> bool:
        if not ELBOW_RANGE[0] < q[ELBOW] < ELBOW_RANGE[1]:
            return False
        d = self._data
        d.qpos[self._qpos_adr] = q
        mujoco.mj_kinematics(self._model, d)
        return bool(d.geom_xpos[self._upper_arm_geom][1] - d.xpos[self._base][1] > 0.0)
