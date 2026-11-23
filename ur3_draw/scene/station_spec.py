"""Add the pencil stations beside the paper to a MuJoCo spec: the tray with its lying pencils and the sharpening area.

`StationSpecBuilder(stations, base_world, table_top_z, pencil).apply(spec)` -> the names of the slot pencil geoms, in
slot order. Positions of `StationLayout` are in the UR3 painter frame; `base_world` is its origin (the drawing arm's
base) and `table_top_z` the table top in world z. Every geom is visual only (contype 0, conaffinity 0, density 0), in
the world body:
- "station_tray": a box under the slots and their lying pencils from the table top to `tray_top_z`, `TRAY_MARGIN`
  beyond the outer slots, the touch points and the pencils' far ends;
- "station_slot_<i>": a pencil (cylinder of the pencil's diameter and `LYING_LENGTH`) lying on the tray along +y,
  beside the slot's touch point by `LYING_OFFSET`, coloured with the slot's `rgba` (`PencilInk` hides an empty slot's);
- "station_sharpener": a cylinder of `sharpener_radius` from the table top to `sharpener_top_z`.
"""

import mujoco
import numpy as np

from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.station_config import StationLayout

TRAY_MARGIN: float = 0.015  # m
LYING_LENGTH: float = 0.06  # m
LYING_OFFSET: float = 0.012  # m along +y from the touch point to the lying pencil's axis
TRAY_RGBA: tuple[float, float, float, float] = (0.55, 0.42, 0.28, 1.0)
SHARPENER_RGBA: tuple[float, float, float, float] = (0.45, 0.47, 0.5, 1.0)
STATION_GROUP: int = 2  # visual group


class StationSpecBuilder:
    def __init__(self, stations: StationLayout, base_world: np.ndarray, table_top_z: float,
                 pencil: PencilConfig) -> None:
        self._stations = stations
        self._base = np.asarray(base_world, dtype=float).reshape(3)
        self._table_top = table_top_z
        self._pencil = pencil

    def apply(self, spec: mujoco.MjSpec) -> tuple[str, ...]:
        s = self._stations
        body = spec.worldbody
        slots = np.array([slot.centre_xy for slot in s.slots], dtype=float).reshape(-1, 2)
        tray_top = float(self._base[2]) + s.tray_top_z
        if len(slots):
            lo, hi = slots.min(axis=0), slots.max(axis=0)
            centre = self._base[:2] + (lo + hi) / 2.0
            depth = (hi[1] - lo[1]) + LYING_OFFSET + LYING_LENGTH + 2.0 * TRAY_MARGIN  # along y, touch points to ends
            half = [(hi[0] - lo[0]) / 2.0 + TRAY_MARGIN, depth / 2.0, (tray_top - self._table_top) / 2.0]
            y0 = self._base[1] + lo[1] - TRAY_MARGIN
            body.add_geom(name="station_tray", type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                          pos=[centre[0], y0 + depth / 2.0, (tray_top + self._table_top) / 2.0],
                          rgba=list(TRAY_RGBA), contype=0, conaffinity=0, group=STATION_GROUP, density=0.0)
        names = []
        radius = self._pencil.diameter / 2.0
        along_y = [np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0]  # cylinder axis (z) turned onto +y
        for i, slot in enumerate(s.slots):
            name = f"station_slot_{i}"
            x, y = self._base[:2] + np.asarray(slot.centre_xy, dtype=float)
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, LYING_LENGTH / 2.0, 0.0],
                          pos=[x, y + LYING_OFFSET + LYING_LENGTH / 2.0, tray_top + radius], quat=along_y,
                          rgba=list(slot.rgba), contype=0, conaffinity=0, group=STATION_GROUP, density=0.0)
            names.append(name)
        top = float(self._base[2]) + s.sharpener_top_z
        sx, sy = self._base[:2] + np.asarray(s.sharpener_xy, dtype=float)
        body.add_geom(name="station_sharpener", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[s.sharpener_radius, (top - self._table_top) / 2.0, 0.0],
                      pos=[sx, sy, (top + self._table_top) / 2.0], rgba=list(SHARPENER_RGBA), contype=0, conaffinity=0,
                      group=STATION_GROUP, density=0.0)
        return tuple(names)
