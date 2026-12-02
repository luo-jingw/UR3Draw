"""Normal force of the brush on the paper, read from `configs/brush_contact.json`.

The paper pushes the brush up with F = `stiffness` x d (N), d = paper-top height - tip-site z (m) while d > 0, at the
belly centre of the dragged-contact model (the tip site's xy for the kinematic model). Lateral drag and the
loading/unloading hysteresis of real bristles are not modelled.
"""

import json
from dataclasses import dataclass
from pathlib import Path

BRUSH_CONTACT_KEYS: frozenset[str] = frozenset({"stiffness"})


@dataclass(frozen=True)
class BrushContactConfig:
    stiffness: float  # N/m, normal force per m of press depth

    def __post_init__(self) -> None:
        if self.stiffness <= 0.0:
            raise ValueError(f"stiffness {self.stiffness}, expected > 0")

    @staticmethod
    def load(path: Path) -> "BrushContactConfig":
        raw = json.loads(path.read_text())
        if set(raw) != BRUSH_CONTACT_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(BRUSH_CONTACT_KEYS)}")
        return BrushContactConfig(stiffness=float(raw["stiffness"]))
