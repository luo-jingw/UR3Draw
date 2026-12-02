"""The observation a plan-residual policy is trained and run with, by name, as saved with the policy.

- "privileged": `GpuPlanObserver` (the simulator's bristle state, exact ink), 2 patch channels;
- "sensed": `SensedPlanObserver` (force reading, wrist-camera patches with validity), 3 channels (2 when its
  `SensedSettings.sense_camera` is False), with its `SensedSettings` and the wrist geometry
  (`configs/wrist_geometry.npz`) and the canvas's pen yaw (`configs/canvas.json`).
`ObserverChoice.record()` is what a saved policy holds under "observation" and "sensed"; `of_saved(saved, root)`
rebuilds it (a policy saved without "observation" is privileged: it was trained before the sensed observation
existed).
"""

from dataclasses import dataclass
from pathlib import Path

from ur3_draw.brush_learning.gpu_plan_observation import GpuPlanObserver
from ur3_draw.brush_learning.plan_observer import ObserverFactory
from ur3_draw.brush_learning.sensed_observation import SensedSettings, sensed_factory
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.runtime.wrist_geometry import WristGeometry

PRIVILEGED: str = "privileged"
SENSED: str = "sensed"
OBSERVATIONS: tuple[str, str] = (PRIVILEGED, SENSED)
GEOMETRY: str = "configs/wrist_geometry.npz"
CANVAS: str = "configs/canvas.json"


@dataclass(frozen=True)
class ObserverChoice:
    name: str
    sensed: SensedSettings

    def __post_init__(self) -> None:
        if self.name not in OBSERVATIONS:
            raise ValueError(f"observation {self.name!r}, expected one of {OBSERVATIONS}")

    @property
    def channels(self) -> int:
        return GpuPlanObserver.channels if self.name == PRIVILEGED else self.sensed.channels

    def factory(self, root: Path) -> ObserverFactory:
        if self.name == PRIVILEGED:
            return GpuPlanObserver
        geometry = WristGeometry.load(root / GEOMETRY)
        return sensed_factory(self.sensed, geometry, CanvasConfig.load(root / CANVAS).pen_yaw)

    def record(self) -> dict[str, object]:
        return {"observation": self.name, "sensed": self.sensed.record(), "channels": self.channels}

    @staticmethod
    def of_saved(saved: dict) -> "ObserverChoice":
        name = saved.get("observation", PRIVILEGED)
        sensed = SensedSettings(**saved["sensed"]) if "sensed" in saved else SensedSettings()
        return ObserverChoice(name=name, sensed=sensed)
