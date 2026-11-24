"""Pen ink of the drawing scene (`InkModel`): BURGER's dot mechanism scaled by the canvas map's scale s.

After a control step, when the pen tip lies below the paper top + s * 15 mm (BURGER: dot thickness 3 mm + touch
tolerance 12 mm above the canvas top), one dot from the pool moves under the tip: geom `ink_<count>` to (tip x,
tip y, paper top + s * 1.5 mm) with alpha 1, and the count grows by one. Under perfect tracking a step inks on UR3
exactly when it inks in BURGER. At most one dot is placed per call; a full pool raises instead of dropping ink.

`InkPool` owns the ink count, the dot positions and the pool geoms' `model.geom_pos` and the alpha of their
`model.geom_rgba`. A placed dot changes geom poses, so `update` then returns `InkChange.kinematics` true; the pen
changes no texture. Coverage is BURGER's: the share of target points with a dot within 2 * 4 mm * s (`InkMetrics`).
The pen's dots do not depend on the tip yaw or lean, which `update` ignores.
"""

import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import BRUSH_RADIUS, DOT_THICKNESS, TOUCH_TOLERANCE_Z

from draw_metrics.ink_metrics import InkMetrics
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.runtime.ink_model import InkChange, InkRecord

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
        self._coverage_radius = 2 * BRUSH_RADIUS * scale
        self._positions = np.zeros((len(self._geom_ids), 3))
        self._count = 0

    def reset(self) -> InkChange:
        self._model.geom_pos[self._geom_ids] = self._parked
        self._model.geom_rgba[self._geom_ids, 3] = 0.0
        self._positions[:] = 0.0
        self._count = 0
        return InkChange(kinematics=True, texture_id=None)

    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange:
        """Places one dot under `tip_world` (3,) when it is below the ink threshold; the yaw and lean are not used."""
        if tip_world[2] >= self._threshold_z:
            return InkChange(kinematics=False, texture_id=None)
        if self._count >= len(self._geom_ids):
            raise RuntimeError(f"ink pool of {len(self._geom_ids)} dots is full")
        position = np.array([tip_world[0], tip_world[1], self._dot_z])
        geom = self._geom_ids[self._count]
        self._model.geom_pos[geom] = position
        self._model.geom_rgba[geom, 3] = INK_ALPHA
        self._positions[self._count] = position
        self._count += 1
        return InkChange(kinematics=True, texture_id=None)

    def count(self) -> int:
        """Dots placed so far."""
        return self._count

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        return InkMetrics.coverage(pressed_targets_xy, self._positions[:self._count, :2], self._coverage_radius)

    def record(self) -> InkRecord:
        return InkRecord(dots_xyz=self._positions[:self._count].copy(), press_depth=None, bristle_dir=None,
                         footprint_radius=None, paper_mask=None, yaw=None, paper_tone=None)
