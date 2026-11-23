"""Pencil stations beside the paper, read from `configs/stations.json`: a tray whose slots hold pencils of given
grades, and a sharpening area. Positions are in the UR3 painter frame (m), like the paper.

- `TraySlot(centre_xy, grade, rgba)`: a slot and the grade of the pencil lying in it at the start (None: empty);
  `rgba` is that pencil's body colour.
- `StationLayout`: the slots; `slot_radius` (m, xy reach of a slot); `tray_top_z` (painter z the tip touches at a
  slot); the sharpening area's `sharpener_xy`, `sharpener_radius` and `sharpener_top_z`; `z_tolerance` (m): a tip
  within this height of a station's top counts as touching it; `dwell_rows`: consecutive rows of touching that make
  the station act (the ink sharpens the held pencil, or exchanges it with the slot's).
"""

import json
from dataclasses import dataclass
from pathlib import Path

STATION_KEYS: frozenset[str] = frozenset({"slots", "slot_radius", "tray_top_z", "sharpener_xy", "sharpener_radius",
                                          "sharpener_top_z", "z_tolerance", "dwell_rows"})
SLOT_KEYS: frozenset[str] = frozenset({"centre_xy", "grade", "rgba"})


@dataclass(frozen=True)
class TraySlot:
    centre_xy: tuple[float, float]  # painter m
    grade: str | None  # grade of the pencil lying here at the start; None: empty
    rgba: tuple[float, float, float, float]  # body colour of that pencil


@dataclass(frozen=True)
class StationLayout:
    slots: tuple[TraySlot, ...]
    slot_radius: float  # m
    tray_top_z: float  # painter m
    sharpener_xy: tuple[float, float]  # painter m
    sharpener_radius: float  # m
    sharpener_top_z: float  # painter m
    z_tolerance: float  # m
    dwell_rows: int

    def __post_init__(self) -> None:
        if self.slot_radius <= 0.0 or self.sharpener_radius <= 0.0 or self.z_tolerance <= 0.0:
            raise ValueError("slot_radius, sharpener_radius and z_tolerance must be positive")
        if self.dwell_rows < 1:
            raise ValueError("dwell_rows must be at least 1")

    @staticmethod
    def load(path: Path) -> "StationLayout":
        raw = json.loads(path.read_text())
        if set(raw) != STATION_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(STATION_KEYS)}")
        slots = []
        for slot in raw["slots"]:
            if set(slot) != SLOT_KEYS:
                raise ValueError(f"{path}: slot keys {sorted(slot)}, expected {sorted(SLOT_KEYS)}")
            x, y = (float(v) for v in slot["centre_xy"])
            r, g, b, a = (float(v) for v in slot["rgba"])
            slots.append(TraySlot(centre_xy=(x, y), grade=slot["grade"], rgba=(r, g, b, a)))
        sx, sy = (float(v) for v in raw["sharpener_xy"])
        return StationLayout(slots=tuple(slots), slot_radius=float(raw["slot_radius"]),
                             tray_top_z=float(raw["tray_top_z"]), sharpener_xy=(sx, sy),
                             sharpener_radius=float(raw["sharpener_radius"]),
                             sharpener_top_z=float(raw["sharpener_top_z"]), z_tolerance=float(raw["z_tolerance"]),
                             dwell_rows=int(raw["dwell_rows"]))
