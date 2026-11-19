"""Ink of the drawing scene: BURGER's dot mechanism scaled by the canvas map's scale s.

After a control step, when the pen tip lies below the paper top + s * 15 mm (BURGER: dot thickness 3 mm + touch
tolerance 12 mm above the canvas top), one dot from the pool moves under the tip: geom `ink_<count>` to (tip x,
tip y, paper top + s * 1.5 mm) with alpha 1, and the count grows by one. Under perfect tracking a step inks on UR3
exactly when it inks in BURGER. At most one dot is placed per call; a full pool raises instead of dropping ink.

`InkPool` owns the ink count, the dot positions and the pool geoms' `model.geom_pos` and the alpha of their
`model.geom_rgba`. The caller updates the kinematics (`mj_kinematics`) before rendering a newly placed dot.
"""

import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import DOT_THICKNESS, TOUCH_TOLERANCE_Z

from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame

INK_ALPHA: float = 1.0


class InkPool:
    def __init__(self, model: mujoco.MjModel, geom_ids: np.ndarray, canvas: CanvasConfig,
                 frame: PainterFrame) -> None:
        self._model = model
        self._geom_ids = np.asarray(geom_ids, dtype=np.int64)
        self._parked = model.geom_pos[self._geom_ids].copy()
        scale = canvas.canvas_map.scale
        paper_top = float(frame.origin_world[2]) + canvas.canvas_map.paper_top_z
        self._threshold_z = paper_top + scale * (DOT_THICKNESS + TOUCH_TOLERANCE_Z)  # world
        self._dot_z = paper_top + scale * DOT_THICKNESS / 2  # world
        self._positions = np.zeros((len(self._geom_ids), 3))
        self._count = 0

    def reset(self) -> None:
        self._model.geom_pos[self._geom_ids] = self._parked
        self._model.geom_rgba[self._geom_ids, 3] = 0.0
        self._positions[:] = 0.0
        self._count = 0

    def update(self, tip_world: np.ndarray) -> bool:
        """Place one dot under `tip_world` (3,) when it is below the ink threshold; True when a dot was placed."""
        if tip_world[2] >= self._threshold_z:
            return False
        if self._count >= len(self._geom_ids):
            raise RuntimeError(f"ink pool of {len(self._geom_ids)} dots is full")
        position = np.array([tip_world[0], tip_world[1], self._dot_z])
        geom = self._geom_ids[self._count]
        self._model.geom_pos[geom] = position
        self._model.geom_rgba[geom, 3] = INK_ALPHA
        self._positions[self._count] = position
        self._count += 1
        return True

    def count(self) -> int:
        return self._count

    def positions_world(self) -> np.ndarray:
        """(N, 3) world positions of the placed dots, in placement order."""
        return self._positions[:self._count].copy()
