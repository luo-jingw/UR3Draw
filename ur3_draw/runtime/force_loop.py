"""Pencil press depth closed on the wrist force sensor (`force_sensor.py`): the controller corrects its commanded depth
from the measured normal force instead of trusting the paper height and the pencil length it assumes.

`ForceLoop(settings, holder_stiffness, sensor, tip_site_id, paper_top)` keeps a depth offset o (m, positive presses
deeper), shared by all rows:
- before a row planned near the paper (planned force > 0, or the tip planned less than `tare_height` above the
  assumed paper top), the commanded tool-tip target is the planned one moved down by o (`commanded_z`); rows higher
  up (hops' apexes, transits, the stations beside the paper) keep their planned height;
- after the row's step, with the planned normal force F_p of the row (N, 0 in the air) and the planned height h of
  the tip above the assumed paper top (m):
  - F_p > 0: the measured force F_m is the world z of the sensor's tared reading, and
    o += `gain` x (F_p - F_m) / `holder_stiffness`, clipped to ±`max_offset`;
  - F_p = 0, h >= `tare_height` and the tool-tip site, placed by the joints' forward kinematics, at least
    `tare_height` above the assumed paper top `paper_top`: the pencil is clear of the paper and the sensor is tared
    there (its last reading becomes the zero), so payload, offset and drift do not enter the next stroke's force.
    The site's height, not the plan's, decides: the arm lags its rows, and right after a lift the plan is in the air
    while the pencil still presses. A pencil shorter than the controller assumes lies above the site, so the site's
    height errs on the safe side.
  The offset carries over from stroke to stroke: a paper higher or lower than assumed, or a pencil shorter after a
  sharpening, is learned once.
`reset()` clears the offset and the log and tares the sensor: the episode starts at its first row, where the plan
does not press. `log` keeps per row (F_p, F_m, o) for measurement.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.runtime.force_sensor import WristForceSensor


@dataclass(frozen=True)
class ForceLoopSettings:
    gain: float = 0.3  # fraction of the force error's depth equivalent applied per row
    max_offset: float = 0.003  # m
    tare_height: float = 0.003  # m above the assumed paper top

    def __post_init__(self) -> None:
        if not (0.0 < self.gain <= 1.0 and self.max_offset > 0.0 and self.tare_height > 0.0):
            raise ValueError(f"force loop settings {self}: gain (0, 1], max_offset and tare_height > 0")


class ForceLoop:
    def __init__(self, settings: ForceLoopSettings, holder_stiffness: float, sensor: WristForceSensor,
                 tip_site_id: int, paper_top: float) -> None:
        self.settings = settings
        self._stiffness = holder_stiffness
        self._sensor = sensor
        self._site = tip_site_id
        self._paper_top = paper_top
        self.offset = 0.0
        self.log: list[tuple[float, float, float]] = []

    def reset(self) -> None:
        self.offset = 0.0
        self.log = []
        self._sensor.tare()

    def commanded_z(self, planned_z: float, planned_force: float, planned_height: float) -> float:
        if planned_force > 0.0 or planned_height < self.settings.tare_height:
            return planned_z - self.offset
        return planned_z

    def measured(self, data: mujoco.MjData) -> float:
        """N: world z of the tared reading."""
        rotation, _ = self._sensor.pose(data)
        return float((rotation @ self._sensor.reading().force)[2])

    def after_step(self, data: mujoco.MjData, planned_force: float, planned_height: float) -> None:
        s = self.settings
        measured = self.measured(data)
        if planned_force > 0.0:
            step = s.gain * (planned_force - measured) / self._stiffness
            self.offset = float(np.clip(self.offset + step, -s.max_offset, s.max_offset))
        elif planned_height >= s.tare_height and data.site_xpos[self._site][2] - self._paper_top >= s.tare_height:
            self._sensor.tare()
        self.log.append((float(planned_force), measured, self.offset))
