"""Add the brush's ink station (`InkStationConfig`) to a MuJoCo spec: visual geoms in the world body, no collision.

- "ink_dish": a cylinder of the station's radius from the table top to the rim (`top_height` above the paper top);
- "ink_pool": a thin dark disc of 0.8 of the radius just below the rim, the ink.
`InkStationSpecBuilder(config, base_world, paper_top_world, table_top_world).apply(spec)`.
"""

import mujoco
import numpy as np

from ur3_draw.config.ink_station_config import InkStationConfig

DISH_RGBA: tuple[float, float, float, float] = (0.85, 0.85, 0.82, 1.0)
INK_RGBA: tuple[float, float, float, float] = (0.05, 0.05, 0.06, 1.0)
INK_RADIUS: float = 0.8  # of the dish radius
INK_BELOW: float = 0.002  # m below the rim
VISUAL_GROUP: int = 2


class InkStationSpecBuilder:
    def __init__(self, config: InkStationConfig, base_world: np.ndarray, paper_top_world: float,
                 table_top_world: float) -> None:
        self._config = config
        self._base = np.asarray(base_world, dtype=float).reshape(3)
        self._paper_top = paper_top_world
        self._table_top = table_top_world

    def apply(self, spec: mujoco.MjSpec) -> None:
        c = self._config
        x, y = self._base[0] + c.centre_xy[0], self._base[1] + c.centre_xy[1]
        rim = self._paper_top + c.top_height
        half = (rim - self._table_top) / 2.0
        body = spec.worldbody
        body.add_geom(name="ink_dish", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c.radius, half, 0.0],
                      pos=[x, y, self._table_top + half], rgba=list(DISH_RGBA), contype=0, conaffinity=0,
                      density=0.0, group=VISUAL_GROUP)
        body.add_geom(name="ink_pool", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[INK_RADIUS * c.radius, 0.0005, 0.0],
                      pos=[x, y, rim - INK_BELOW], rgba=list(INK_RGBA), contype=0, conaffinity=0, density=0.0,
                      group=VISUAL_GROUP)
