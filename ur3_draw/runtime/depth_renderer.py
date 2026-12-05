"""Metric depth images of a named model camera through a depth sensor model.

`MujocoDepthSource(model, camera, size)` (`DepthSource`): `mujoco.Renderer` with depth rendering; `far` is the far
clipping distance (`zfar` x extent), where nothing was hit.

`DepthRenderer(source, sensor, seed)` (`source`: a `DepthSource`, MuJoCo's or Isaac Sim's):
- `true_depth(data)`: (H, W) m along the camera's optical axis, as rendered;
- `measure(data)`: the same through `sensor` (`DepthSensorModel`), NaN where invalid;
- `far`: the source's far distance (m);
- `close()`.
The depth image shares the colour image's pinhole (the D405 forms both from the same imager).
"""

import mujoco
import numpy as np

from ur3_draw.runtime.depth_sensor_model import DepthSensorModel
from ur3_draw.runtime.image_renderer import DepthSource


class MujocoDepthSource:
    def __init__(self, model: mujoco.MjModel, camera: str, size: tuple[int, int]) -> None:
        height, width = size
        self._renderer = mujoco.Renderer(model, height, width)
        self._renderer.enable_depth_rendering()
        self._camera = camera
        self.far = float(model.vis.map.zfar * model.stat.extent)

    def true_depth(self, data: mujoco.MjData) -> np.ndarray:
        self._renderer.update_scene(data, camera=self._camera)
        return np.asarray(self._renderer.render(), dtype=np.float64).copy()

    def close(self) -> None:
        self._renderer.close()


class DepthRenderer:
    def __init__(self, source: DepthSource, sensor: DepthSensorModel, seed: int) -> None:
        self.source = source
        self.sensor = sensor
        self.far = source.far
        self._rng = np.random.default_rng(seed)

    def true_depth(self, data: mujoco.MjData) -> np.ndarray:
        return self.source.true_depth(data)

    def measure(self, data: mujoco.MjData) -> np.ndarray:
        return self.sensor.apply(self.true_depth(data), self.far, self._rng)

    def close(self) -> None:
        self.source.close()
