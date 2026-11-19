"""Add the paper and the ink-dot pool of the drawing scene to a MuJoCo spec.

- Paper: geom "paper", a white box of `PaperPlacement` lying on the table top, in the world body. Its top is at the
  canvas map's `paper_top_z` (UR3 painter frame). It has no collision (contype 0, conaffinity 0) and no mass, so the
  arm dynamics are those of the arm scene.
- Ink pool: `capacity` cylinder geoms "ink_<i>" in the static body "ink" at the world origin. Radius and half
  height are BURGER's dot radius (4 mm) and half its dot thickness (3 mm), scaled by the canvas map's scale. They have
  no collision and no mass, are fully transparent (alpha 0) and are parked at `HIDDEN_Z` under the paper centre,
  below the table. `InkPool` moves them by `model.geom_pos` and shows them by `model.geom_rgba`; a parked position
  away from the body origin keeps each geom's own position in use by MuJoCo's kinematics (geom_sameframe 0).

`base_world` is the drawing arm's base position, the origin of the UR3 painter frame.
"""

import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import BRUSH_RADIUS, DOT_THICKNESS

from ur3_draw.config.canvas_config import CanvasConfig

PAPER_RGBA: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
INK_RGB: tuple[float, float, float] = (0.8, 0.2, 0.2)  # BURGER LIBERO ink colour
INK_BODY: str = "ink"
HIDDEN_Z: float = -0.1  # m, world: parked dots, below the floor and the table
VISUAL_GROUP: int = 1


class SheetSpecBuilder:
    def __init__(self, canvas: CanvasConfig, base_world: np.ndarray, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"ink capacity {capacity}, expected at least 1")
        self._canvas = canvas
        self._base_world = np.asarray(base_world, dtype=float)
        self._capacity = capacity

    def apply(self, spec: mujoco.MjSpec) -> None:
        paper = self._canvas.paper
        scale = self._canvas.canvas_map.scale
        top_z = float(self._base_world[2]) + self._canvas.canvas_map.paper_top_z
        cx = float(self._base_world[0]) + paper.centre_xy[0]
        cy = float(self._base_world[1]) + paper.centre_xy[1]
        spec.worldbody.add_geom(name="paper", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[paper.size_xy[0] / 2, paper.size_xy[1] / 2, paper.thickness / 2],
                                pos=[cx, cy, top_z - paper.thickness / 2], rgba=list(PAPER_RGBA), contype=0,
                                conaffinity=0, density=0.0, group=VISUAL_GROUP)
        ink = spec.worldbody.add_body(name=INK_BODY, pos=[0.0, 0.0, 0.0])
        for i in range(self._capacity):
            ink.add_geom(name=f"ink_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                         size=[scale * BRUSH_RADIUS, scale * DOT_THICKNESS / 2, 0.0], pos=[cx, cy, HIDDEN_Z],
                         rgba=[*INK_RGB, 0.0], contype=0, conaffinity=0, density=0.0, group=VISUAL_GROUP)
