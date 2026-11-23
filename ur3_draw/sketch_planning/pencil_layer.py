"""Darkness of a layer of parallel pencil lines from its force and spacing, for one pencil grade.

A `LayerTable` holds a grade's calibration: the single-line cross integrals over force (one pass, m) and the blurred
darkness x spacing of one 8 N hatch layer (m), and the grade's darkness limit. `LayerTable.reference()` is the
calibration of today's pencil (`docs/ur3_pencil.md` → Probe: single lines and hatch calibration: `FORCE_INTEGRAL`,
`LINE_INTEGRAL_8N`, `SATURATION`); `LayerTable.load_all(path)` reads the per-grade tables `scripts/probe_pencil.py`
writes (`configs/pencil_layers.json`).

`PencilLayer(table)`:
- `line_integral(force)` -> m: the blurred darkness of one layer of lines at `force` (N) times its spacing: the table's
  single-line integrals scaled so that 8 N gives the 8 N hatch integral; linear between the table forces; forces
  outside the table raise `ValueError`.
- `force_for(integral)` -> N: the inverse, clipped to the table's forces.
- `darkness(force, spacing, paper)`: the darkness one layer adds on paper already at darkness `paper`,
  (line_integral / spacing)(1 - paper / `saturation`), the first-order effect of graphite saturating as
  `saturation` (1 - exp(-g)) (`GraphiteCanvas`); `saturation` is the table's darkness limit.
- `stacked(force, spacings)`: the darkness of layers at `force` laid one after another on fresh paper at the given
  spacings, each adding `darkness(force, spacing, darkness so far)`.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SATURATION: float = 0.85  # darkness limit of today's pencil (`max_darkness`)
LINE_INTEGRAL_8N: float = 0.1975e-3  # m, blurred darkness x spacing of one 8 N layer of today's pencil
FORCE_INTEGRAL: tuple[tuple[float, float], ...] = (
    (1.0, 0.032e-3), (2.0, 0.062e-3), (4.0, 0.117e-3), (6.0, 0.164e-3), (8.0, 0.205e-3), (10.0, 0.242e-3),
    (12.0, 0.274e-3), (14.0, 0.301e-3), (16.0, 0.326e-3))  # (N, m) single-line cross integral, one pass
REFERENCE: str = "reference"  # name of today's pencil calibration
TABLE_KEYS: frozenset[str] = frozenset({"grade", "max_darkness", "force_integral_m", "line_integral_8n_m",
                                        "line_integral_spacings_mm"})


@dataclass(frozen=True)
class LayerTable:
    grade: str
    saturation: float  # darkness limit
    force_integral: tuple[tuple[float, float], ...]  # (N, m), ascending forces, one pass
    line_integral_8n: float  # m

    @staticmethod
    def reference() -> "LayerTable":
        return LayerTable(grade=REFERENCE, saturation=SATURATION, force_integral=FORCE_INTEGRAL,
                          line_integral_8n=LINE_INTEGRAL_8N)

    @staticmethod
    def load_all(path: Path) -> dict[str, "LayerTable"]:
        raw = json.loads(path.read_text())
        tables = {}
        for name, entry in raw.items():
            if set(entry) != TABLE_KEYS:
                raise ValueError(f"{path}: table {name} keys {sorted(entry)}, expected {sorted(TABLE_KEYS)}")
            pairs = tuple((float(f), float(v)) for f, v in entry["force_integral_m"])
            if 8.0 not in dict(pairs):
                raise ValueError(f"{path}: table {name} has no 8 N single-line integral")
            tables[name] = LayerTable(grade=name, saturation=float(entry["max_darkness"]), force_integral=pairs,
                                      line_integral_8n=float(entry["line_integral_8n_m"]))
        return tables


class PencilLayer:
    def __init__(self, table: LayerTable) -> None:
        forces = np.array([f for f, _ in table.force_integral])
        if np.any(np.diff(forces) <= 0.0):
            raise ValueError(f"table {table.grade}: forces must ascend")
        self.table = table
        self.saturation = table.saturation
        self._forces = forces
        self._integrals = np.array([v for _, v in table.force_integral]) * (
            table.line_integral_8n / dict(table.force_integral)[8.0])

    def line_integral(self, force: float) -> float:
        if not self._forces[0] <= force <= self._forces[-1]:
            raise ValueError(f"force {force} N outside the calibrated {self._forces[0]:g}-{self._forces[-1]:g} N")
        return float(np.interp(force, self._forces, self._integrals))

    def force_for(self, integral: float) -> float:
        return float(np.interp(integral, self._integrals, self._forces))

    def darkness(self, force: float, spacing: float, paper: np.ndarray | float) -> np.ndarray | float:
        if spacing <= 0.0:
            raise ValueError(f"spacing {spacing} m must be positive")
        return self.line_integral(force) / spacing * np.clip(1.0 - np.asarray(paper) / self.saturation, 0.0, 1.0)

    def stacked(self, force: float, spacings: tuple[float, ...]) -> float:
        total = 0.0
        for spacing in spacings:
            total += float(self.darkness(force, spacing, total))
        return total
