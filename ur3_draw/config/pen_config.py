"""Pen geometry of the UR3 drawing scene, read from `configs/pen.json`.

The pen is held by the closed AG-105 with its axis on the gripper approach axis (pinch-site z). Its tip lies
`tip_offset` beyond the pinch site along that axis; the visible pen body extends `length` back from the tip.
"""

import json
from dataclasses import dataclass
from pathlib import Path

PEN_KEYS: frozenset[str] = frozenset({"tip_offset", "diameter", "length", "rgba"})


@dataclass(frozen=True)
class PenConfig:
    tip_offset: float  # m, pen tip beyond the pinch site along the pinch-site z axis
    diameter: float  # m
    length: float  # m, visible pen length measured back from the tip
    rgba: tuple[float, float, float, float]

    @staticmethod
    def load(path: Path) -> "PenConfig":
        raw = json.loads(path.read_text())
        if set(raw) != PEN_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(PEN_KEYS)}")
        r, g, b, a = (float(v) for v in raw["rgba"])
        return PenConfig(tip_offset=float(raw["tip_offset"]), diameter=float(raw["diameter"]),
                         length=float(raw["length"]), rgba=(r, g, b, a))
