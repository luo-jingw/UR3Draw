"""Wrist force/torque sensor of the drawing arm, read from `configs/force_sensor.json`.

The sensor sits between the flange (`tool0`) and the gripper; it reports the wrench the tool side exerts on the robot
side in its own frame (the `tool0` frame), N and N m. Per reading (one per 20 Hz control step) the reported wrench is
the true wrench plus:
- an offset per axis, drawn once per episode from N(0, `offset_force` / `offset_torque`): the zero a tare removes;
- a bias that drifts as a random walk, per reading N(0, `drift_force` / `drift_torque` x sqrt(dt)) per axis, dt the
  control period: the drift a tare made earlier does not remove;
- white noise per reading and axis, N(0, `noise_force_xy` / `noise_force_z` / `noise_torque`).
Every value is in the units of its axis (N or N m); `drift_*` are per sqrt(s).
"""

import json
from dataclasses import dataclass
from pathlib import Path

FORCE_SENSOR_KEYS: frozenset[str] = frozenset({"noise_force_xy", "noise_force_z", "noise_torque", "offset_force",
                                               "offset_torque", "drift_force", "drift_torque"})


@dataclass(frozen=True)
class ForceSensorConfig:
    noise_force_xy: float  # N, white noise per reading, Fx and Fy
    noise_force_z: float  # N, white noise per reading, Fz
    noise_torque: float  # N m, white noise per reading, each torque axis
    offset_force: float  # N, per-episode zero offset, each force axis
    offset_torque: float  # N m, per-episode zero offset, each torque axis
    drift_force: float  # N / sqrt(s), random-walk bias, each force axis
    drift_torque: float  # N m / sqrt(s), random-walk bias, each torque axis

    def __post_init__(self) -> None:
        values = (self.noise_force_xy, self.noise_force_z, self.noise_torque, self.offset_force, self.offset_torque,
                  self.drift_force, self.drift_torque)
        if any(v < 0.0 for v in values):
            raise ValueError(f"force sensor values {values}, expected >= 0")

    @staticmethod
    def ideal() -> "ForceSensorConfig":
        """No noise, offset or drift: the reading is the true wrench."""
        return ForceSensorConfig(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def load(path: Path) -> "ForceSensorConfig":
        raw = json.loads(path.read_text())
        if set(raw) != FORCE_SENSOR_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(FORCE_SENSOR_KEYS)}")
        return ForceSensorConfig(**{k: float(raw[k]) for k in FORCE_SENSOR_KEYS})
