"""Gravity of the wrist sensor's payload, identified from static readings, and the contact force left after it.

`PayloadModel(mass, com, zero)`: payload mass (kg), centre of mass in the sensor frame (m) and the sensor's zero
(6,) (offset plus bias at the time of the fit). The static wrench at sensor rotation R (sensor to world) is
f = R^T m g, t = com x f, g = (0, 0, -9.81) m/s^2, plus the zero.

`PayloadModel.fit(wrenches, rotations)`: least squares over N >= 3 static readings at different rotations: the force
rows give m and the force zero (f = R^T g m + z_f, linear in m and z_f), the torque rows then com and the torque zero
(t = com x f + z_t = -[f]x com + z_t, linear in com and z_t, f the fitted gravity force).

`contact_force(wrench, rotation)`: (3,) world N, the reported wrench minus the model's static wrench, rotated to world:
the contact force plus whatever the model leaves (inertia, drift since the fit, noise).
"""

from dataclasses import dataclass

import numpy as np

GRAVITY: np.ndarray = np.array([0.0, 0.0, -9.81])  # m/s^2, the scene's gravity


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@dataclass(frozen=True)
class PayloadModel:
    mass: float  # kg
    com: np.ndarray  # (3,) m, sensor frame
    zero: np.ndarray  # (6,) N, N m: the sensor's zero at the fit

    def static(self, rotation: np.ndarray) -> np.ndarray:
        """(6,) the static reading at sensor rotation (3, 3)."""
        f = rotation.T @ (self.mass * GRAVITY)
        return np.concatenate([f, np.cross(self.com, f)]) + self.zero

    def contact_force(self, wrench: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """(3,) world N: (6,) reported wrench minus the static reading, the force part rotated to world."""
        return rotation @ (np.asarray(wrench, dtype=float) - self.static(rotation))[:3]

    @staticmethod
    def fit(wrenches: np.ndarray, rotations: np.ndarray) -> "PayloadModel":
        """(N, 6) static reported wrenches, (N, 3, 3) sensor rotations, N >= 3."""
        w = np.asarray(wrenches, dtype=float)
        r = np.asarray(rotations, dtype=float)
        if len(w) < 3 or len(w) != len(r):
            raise ValueError(f"{len(w)} wrenches, {len(r)} rotations: expected N >= 3 of each")
        a_force = np.zeros((3 * len(w), 4))
        for i, rot in enumerate(r):
            a_force[3 * i:3 * i + 3, 0] = rot.T @ GRAVITY
            a_force[3 * i:3 * i + 3, 1:4] = np.eye(3)
        x_force = np.linalg.lstsq(a_force, w[:, :3].reshape(-1), rcond=None)[0]
        mass, zero_force = float(x_force[0]), x_force[1:4]
        a_torque = np.zeros((3 * len(w), 6))
        for i, rot in enumerate(r):
            f = rot.T @ (mass * GRAVITY)
            a_torque[3 * i:3 * i + 3, 0:3] = -_skew(f)
            a_torque[3 * i:3 * i + 3, 3:6] = np.eye(3)
        x_torque = np.linalg.lstsq(a_torque, w[:, 3:6].reshape(-1), rcond=None)[0]
        return PayloadModel(mass=mass, com=x_torque[0:3], zero=np.concatenate([zero_force, x_torque[3:6]]))
