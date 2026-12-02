"""Wrist force/torque sensor of the drawing arm, between the flange (body `<arm>/tool0`) and the gripper
(`ForceSensorConfig`).

`WristForceSensor(model, arm, config, seed, period)` reads, after each control step (`period` s apart), the wrench
the tool side exerts on the robot side in the sensor frame (the `tool0` frame), N and N m, averaged over the step:
- payload: the subtree of `tool0` (D405, gripper, tool), mass M (`body_subtreemass`), centre of mass c, linear
  velocity v and angular momentum L about c (`mj_subtreeVel`). Its acceleration over the step is
  a = (v - v_prev) / period and dL = (L - L_prev) / period, both 0 on the first reading of an episode;
  F = M g - M a, torque about the sensor origin o: (c - o) x (M g - M a) - dL;
- contact: the paper's force F_c at p (`ToolContact`) passed on to the flange: + F_c and + (p - o) x F_c. The arm's
  motion does not feel this force (the ink models do not apply it), only the sensor reads it;
- the errors of `ForceSensorConfig`: the episode's offset, the drifting bias and white noise. Reading k of the
  episode started by `reset(episode)` draws from `np.random.default_rng([seed, episode, k])`, so an episode's noise
  does not depend on the episodes before it.

The payload term uses the motion over the control step, not MuJoCo's `force` / `torque` sensors: with the scene's
`implicitfast` integrator the acceleration `mj_forward` gives leaves out the implicit damping, and those sensors read a
force proportional to the arm's speed (about 0.31 N at 20 mm/s straight down) that the motion does not have.

`read(data, contact)` returns the reported wrench and keeps it with the true wrench (`truth()`, for measuring the
sensor only; a controller reads `reading()`). `tare()` takes the last reported wrench as the zero; `reading()` is the
last reported wrench minus that zero. `pose(data)` is the sensor frame (rotation to world, origin) in the state.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.config.force_sensor_config import ForceSensorConfig
from ur3_draw.runtime.tool_contact import ToolContact

FLANGE_BODY: str = "tool0"


@dataclass(frozen=True)
class Wrench:
    force: np.ndarray  # (3,) N, sensor frame
    torque: np.ndarray  # (3,) N m, about the sensor origin, sensor frame

    def vector(self) -> np.ndarray:
        """(6,) force then torque."""
        return np.concatenate([self.force, self.torque])

    @staticmethod
    def of(vector: np.ndarray) -> "Wrench":
        v = np.asarray(vector, dtype=float)
        return Wrench(force=v[:3].copy(), torque=v[3:6].copy())


class WristForceSensor:
    def __init__(self, model: mujoco.MjModel, arm: str, config: ForceSensorConfig, seed: int,
                 period: float) -> None:
        self._model = model
        self._body = model.body(f"{arm}/{FLANGE_BODY}").id
        self._mass = float(model.body_subtreemass[self._body])
        self._gravity = np.array(model.opt.gravity, dtype=float)
        self._period = period
        self._seed = seed
        c = config
        self._noise = np.array([c.noise_force_xy, c.noise_force_xy, c.noise_force_z] + [c.noise_torque] * 3)
        self._offset_scale = np.array([c.offset_force] * 3 + [c.offset_torque] * 3)
        self._drift = np.array([c.drift_force] * 3 + [c.drift_torque] * 3) * np.sqrt(period)
        self._episode = 0
        self._k = 0
        self._offset = np.zeros(6)
        self._bias = np.zeros(6)
        self._zero = np.zeros(6)
        self._last = np.zeros(6)
        self._truth = np.zeros(6)
        self._velocity: np.ndarray | None = None
        self._momentum: np.ndarray | None = None

    @property
    def mass(self) -> float:
        """kg, the payload of the arm model below the sensor."""
        return self._mass

    def reset(self, episode: int) -> None:
        """Start an episode: new offset, bias 0, tare cleared, no previous motion."""
        self._episode = episode
        self._k = 0
        rng = np.random.default_rng([self._seed, episode, 2 ** 31 - 1])
        self._offset = rng.standard_normal(6) * self._offset_scale
        self._bias = np.zeros(6)
        self._zero = np.zeros(6)
        self._velocity = None
        self._momentum = None

    def pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """(3, 3) sensor-to-world rotation, (3,) world origin."""
        return data.xmat[self._body].reshape(3, 3).copy(), data.xpos[self._body].copy()

    def read(self, data: mujoco.MjData, contact: ToolContact) -> Wrench:
        mujoco.mj_subtreeVel(self._model, data)
        b = self._body
        velocity = data.subtree_linvel[b].copy()
        momentum = data.subtree_angmom[b].copy()
        accel = np.zeros(3) if self._velocity is None else (velocity - self._velocity) / self._period
        d_momentum = np.zeros(3) if self._momentum is None else (momentum - self._momentum) / self._period
        self._velocity, self._momentum = velocity, momentum
        rotation, origin = self.pose(data)
        com = data.subtree_com[b]
        payload = self._mass * (self._gravity - accel)
        force = payload + contact.force
        torque = np.cross(com - origin, payload) - d_momentum + np.cross(contact.point - origin, contact.force)
        self._truth = np.concatenate([rotation.T @ force, rotation.T @ torque])
        rng = np.random.default_rng([self._seed, self._episode, self._k])
        self._k += 1
        self._bias = self._bias + rng.standard_normal(6) * self._drift
        self._last = self._truth + self._offset + self._bias + rng.standard_normal(6) * self._noise
        return Wrench.of(self._last)

    def tare(self) -> None:
        self._zero = self._last.copy()

    def reading(self) -> Wrench:
        """The last reported wrench minus the tare."""
        return Wrench.of(self._last - self._zero)

    def reported(self) -> Wrench:
        """The last reported wrench, without the tare."""
        return Wrench.of(self._last)

    def truth(self) -> Wrench:
        """The last true wrench (measurement of the sensor only)."""
        return Wrench.of(self._truth)
