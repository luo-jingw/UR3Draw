"""Pencil grades: graphite and tip parameter sets of one pencil grade each, read from `configs/pencil_grades.json`.

A grade holds the graphite fields of `PencilConfig` (`wear_coefficient`, `saturation_graphite`, `max_darkness`,
`graphite_rgb`) and the tip parameters of the grade's pencil:
- `sharp_tip_radius` (m): radius of the graphite contact disc of a freshly sharpened tip;
- `dull_rate` (m per graphite unit): growth of the tip radius per graphite unit the tip deposits, graphite units as
  in `GraphiteCanvas` (a deposit adds `wear_coefficient` * F * slide units);
- `max_tip_radius` (m): the radius the tip stops growing at;
- `sharpen_shortening` (m): length a sharpening takes off the pencil.

`apply(config)` returns `config` with the grade's graphite fields and `tip_radius` = `sharp_tip_radius`; every other
field (holder, geometry, raster) is kept. The reference grade "HB" equals `configs/pencil.json`, so `apply` with it
returns that config unchanged.

File format: one object per grade name, each with exactly the fields below except `name`; every field is
{"value": <number or [r, g, b]>, "source": <non-empty provenance string: a source URL or "assumption: ...">}.
`load_all` checks the keys and returns the grades by name. `PencilGrade` holds parameters only; the provenance lives in
the file.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from ur3_draw.config.pencil_config import PencilConfig

GRADE_FIELDS: frozenset[str] = frozenset({
    "wear_coefficient", "saturation_graphite", "max_darkness", "graphite_rgb", "sharp_tip_radius", "dull_rate",
    "max_tip_radius", "sharpen_shortening"})
ENTRY_KEYS: frozenset[str] = frozenset({"value", "source"})


@dataclass(frozen=True)
class PencilGrade:
    name: str
    wear_coefficient: float  # graphite units per N per m of sliding
    saturation_graphite: float  # graphite units per pixel of the darkness scale
    max_darkness: float  # (0, 1], darkness of saturated graphite
    graphite_rgb: tuple[float, float, float]  # [0, 1], texture colour at darkness 1
    sharp_tip_radius: float  # m, contact disc radius of a sharpened tip
    dull_rate: float  # m of tip radius per graphite unit deposited
    max_tip_radius: float  # m, largest tip radius
    sharpen_shortening: float  # m taken off the pencil length per sharpening

    def __post_init__(self) -> None:
        if self.wear_coefficient <= 0.0 or self.saturation_graphite <= 0.0:
            raise ValueError(f"grade {self.name}: wear_coefficient and saturation_graphite must be positive")
        if not 0.0 < self.max_darkness <= 1.0:
            raise ValueError(f"grade {self.name}: max_darkness {self.max_darkness}, expected (0, 1]")
        if not all(0.0 <= c <= 1.0 for c in self.graphite_rgb):
            raise ValueError(f"grade {self.name}: graphite_rgb {self.graphite_rgb}, expected components in [0, 1]")
        if not 0.0 < self.sharp_tip_radius <= self.max_tip_radius:
            raise ValueError(f"grade {self.name}: sharp_tip_radius {self.sharp_tip_radius}, expected "
                             f"(0, max_tip_radius {self.max_tip_radius}]")
        if self.dull_rate < 0.0 or self.sharpen_shortening < 0.0:
            raise ValueError(f"grade {self.name}: dull_rate and sharpen_shortening must be non-negative")

    def apply(self, config: PencilConfig) -> PencilConfig:
        """`config` with this grade's graphite fields and `tip_radius` = `sharp_tip_radius`."""
        return replace(config, tip_radius=self.sharp_tip_radius, wear_coefficient=self.wear_coefficient,
                       saturation_graphite=self.saturation_graphite, max_darkness=self.max_darkness,
                       graphite_rgb=self.graphite_rgb)

    @staticmethod
    def load_all(path: Path) -> dict[str, "PencilGrade"]:
        raw = json.loads(path.read_text())
        grades: dict[str, PencilGrade] = {}
        for name, fields in raw.items():
            if set(fields) != GRADE_FIELDS:
                raise ValueError(f"{path}: grade {name} keys {sorted(fields)}, expected {sorted(GRADE_FIELDS)}")
            values: dict[str, object] = {}
            for key, entry in fields.items():
                if set(entry) != ENTRY_KEYS:
                    raise ValueError(f"{path}: grade {name} field {key} keys {sorted(entry)}, expected "
                                     f"{sorted(ENTRY_KEYS)}")
                if not isinstance(entry["source"], str) or not entry["source"].strip():
                    raise ValueError(f"{path}: grade {name} field {key} has no source")
                values[key] = entry["value"]
            r, g, b = (float(v) for v in values["graphite_rgb"])
            grades[name] = PencilGrade(
                name=name, wear_coefficient=float(values["wear_coefficient"]),
                saturation_graphite=float(values["saturation_graphite"]), max_darkness=float(values["max_darkness"]),
                graphite_rgb=(r, g, b), sharp_tip_radius=float(values["sharp_tip_radius"]),
                dull_rate=float(values["dull_rate"]), max_tip_radius=float(values["max_tip_radius"]),
                sharpen_shortening=float(values["sharpen_shortening"]))
        return grades
