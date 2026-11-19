"""Real-rig boundary and command-speed limits of the drawing arm (right), and their monitor.

Boundary (ur3-2arm commit 67819be, as used in `ur3_cloth_sim/pick_place_sim/arm_solver.py`):
- elbow bend, |elbow joint| wrapped into [-pi, pi), at least `elbow_min_deg`; the `elbow_band_deg` above it is the
  warning band;
- wrist centre, the `wrist_1_link` origin, at least `wrist_axis_min` from the base z axis (horizontal distance to the
  base origin; the base is turned about z only), with the warning band `wrist_axis_band` above it.
A configuration is within the boundary when both values reach minimum + band. A margin is the value minus
(minimum + band): elbow in degrees, wrist axis in metres; both are >= 0 within the boundary.

Speeds (real-rig command limits): joint speed is the largest |dq| / dt over the six joints between consecutive steps;
tip speed is |d tip| / dt.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.scene.scene_factory import ArmScene

ELBOW: int = 2  # joint index of the elbow in the arm's six joints


@dataclass(frozen=True)
class RigLimits:
    joint_speed: float = 2.5  # rad/s
    tip_speed: float = 0.5  # m/s
    elbow_min_deg: float = 15.0
    elbow_band_deg: float = 5.0
    wrist_axis_min: float = 0.05  # m, wrist_1_link origin from the base z axis
    wrist_axis_band: float = 0.02  # m


@dataclass(frozen=True)
class BoundaryMargins:
    elbow_deg: float  # elbow bend - (elbow_min_deg + elbow_band_deg)
    wrist_axis: float  # m, wrist-axis distance - (wrist_axis_min + wrist_axis_band)


@dataclass(frozen=True)
class LimitReport:
    steps: int
    max_joint_speed: float  # rad/s
    joint_speed_violations: int  # step transitions above the joint-speed limit
    max_tip_speed: float  # m/s
    tip_speed_violations: int  # step transitions above the tip-speed limit
    min_elbow_deg: float  # smallest elbow bend
    elbow_below_min: int  # steps with the bend below elbow_min_deg
    elbow_in_band: int  # steps with the bend in [elbow_min_deg, elbow_min_deg + elbow_band_deg)
    min_wrist_axis: float  # m
    wrist_axis_below_min: int
    wrist_axis_in_band: int


class LimitMonitor:
    """Owns a scratch MjData; only the right arm's six joints are written into it."""

    def __init__(self, scene: ArmScene, limits: RigLimits) -> None:
        self._model = scene.model
        self._data = mujoco.MjData(scene.model)
        self._qpos_adr = scene.right.qpos_adr
        self._base = scene.right.base_body_id
        self._wrist_1 = scene.right.wrist_1_body_id
        self._limits = limits

    def elbow_bend_deg(self, q: np.ndarray) -> float:
        return float(np.degrees(abs((q[ELBOW] + np.pi) % (2 * np.pi) - np.pi)))

    def wrist_axis(self, q: np.ndarray) -> float:
        d = self._data
        d.qpos[self._qpos_adr] = q
        mujoco.mj_kinematics(self._model, d)
        return float(np.linalg.norm(d.xpos[self._wrist_1][:2] - d.xpos[self._base][:2]))

    def margins(self, q: np.ndarray) -> BoundaryMargins:
        lim = self._limits
        return BoundaryMargins(elbow_deg=self.elbow_bend_deg(q) - (lim.elbow_min_deg + lim.elbow_band_deg),
                               wrist_axis=self.wrist_axis(q) - (lim.wrist_axis_min + lim.wrist_axis_band))

    def within_boundary(self, q: np.ndarray) -> bool:
        m = self.margins(q)
        return m.elbow_deg >= 0.0 and m.wrist_axis >= 0.0

    def measure(self, q: np.ndarray, tip_world: np.ndarray, dt: float) -> LimitReport:
        """q (T, 6) rad, tip_world (T, 3) m, dt s between steps."""
        q = np.asarray(q, dtype=float)
        tip = np.asarray(tip_world, dtype=float)
        if q.ndim != 2 or q.shape[1] != 6 or tip.shape != (q.shape[0], 3):
            raise ValueError(f"q {q.shape}, tip {tip.shape}: expected (T, 6) and (T, 3)")
        lim = self._limits
        joint_speed = np.abs(np.diff(q, axis=0)).max(axis=1) / dt if len(q) > 1 else np.zeros(0)
        tip_speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt if len(tip) > 1 else np.zeros(0)
        elbow = np.array([self.elbow_bend_deg(qt) for qt in q])
        wrist = np.array([self.wrist_axis(qt) for qt in q])
        return LimitReport(
            steps=len(q),
            max_joint_speed=float(joint_speed.max(initial=0.0)),
            joint_speed_violations=int(np.sum(joint_speed > lim.joint_speed)),
            max_tip_speed=float(tip_speed.max(initial=0.0)),
            tip_speed_violations=int(np.sum(tip_speed > lim.tip_speed)),
            min_elbow_deg=float(elbow.min(initial=np.inf)),
            elbow_below_min=int(np.sum(elbow < lim.elbow_min_deg)),
            elbow_in_band=int(np.sum((elbow >= lim.elbow_min_deg) & (elbow < lim.elbow_min_deg + lim.elbow_band_deg))),
            min_wrist_axis=float(wrist.min(initial=np.inf)),
            wrist_axis_below_min=int(np.sum(wrist < lim.wrist_axis_min)),
            wrist_axis_in_band=int(np.sum((wrist >= lim.wrist_axis_min)
                                          & (wrist < lim.wrist_axis_min + lim.wrist_axis_band))),
        )
