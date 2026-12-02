"""The brush's ink station beside the paper, read from `configs/ink_station.json` (UR3 painter frame, m).

A dish of `radius` centred at `centre_xy` whose rim stands `top_height` above the paper top. A visit dips the brush
`dip_depth` below the rim at the centre and wipes it over `wipe_length` towards the rim (`ink_visit.py`).
"""

import json
from dataclasses import dataclass
from pathlib import Path

INK_STATION_KEYS: frozenset[str] = frozenset({"centre_xy", "radius", "top_height", "dip_depth", "wipe_length"})


@dataclass(frozen=True)
class InkStationConfig:
    centre_xy: tuple[float, float]  # m, painter frame
    radius: float  # m
    top_height: float  # m above the paper top
    dip_depth: float  # m below the rim
    wipe_length: float  # m from the centre towards the rim

    def __post_init__(self) -> None:
        if not (self.radius > 0.0 and self.top_height > 0.0 and 0.0 < self.dip_depth < self.top_height
                and 0.0 < self.wipe_length < self.radius):
            raise ValueError(f"ink station {self}")

    @staticmethod
    def load(path: Path) -> "InkStationConfig":
        raw = json.loads(path.read_text())
        if set(raw) != INK_STATION_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(INK_STATION_KEYS)}")
        return InkStationConfig(centre_xy=(float(raw["centre_xy"][0]), float(raw["centre_xy"][1])),
                                radius=float(raw["radius"]), top_height=float(raw["top_height"]),
                                dip_depth=float(raw["dip_depth"]), wipe_length=float(raw["wipe_length"]))
