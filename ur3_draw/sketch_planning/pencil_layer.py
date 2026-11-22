"""Darkness of a layer of parallel pencil lines from its force and spacing (the pencil calibration at 8 N and the
single-line cross integrals of `docs/ur3_pencil.md`).

- `PencilLayer.line_integral(force)` -> m: the blurred darkness of one layer of lines at `force` (N) times its
  spacing. The single-line cross integrals `FORCE_INTEGRAL` (1–16 N, `docs/ur3_pencil.md` → Probe: single lines) are
  scaled so that 8 N gives `LINE_INTEGRAL_8N`, the blurred darkness x spacing of the 8 N hatch fields (0.198 at 1 mm);
  linear between the table forces; forces outside the table raise `ValueError`.
- `PencilLayer.force_for(integral)` -> N: the inverse, clipped to the table's forces.
- `PencilLayer.darkness(force, spacing, paper)`: the darkness one layer adds on paper already at darkness `paper`,
  (line_integral / spacing)(1 - paper / `SATURATION`), the first-order effect of graphite saturating as
  `SATURATION` (1 - exp(-g)) (`GraphiteCanvas`).
- `PencilLayer.stacked(force, spacings)`: the darkness of layers at `force` laid one after another on fresh paper at
  the given spacings, each adding `darkness(force, spacing, darkness so far)`.
"""

import numpy as np

SATURATION: float = 0.85  # darkness limit of the graphite model (`max_darkness`)
LINE_INTEGRAL_8N: float = 0.1975e-3  # m, blurred darkness x spacing of one 8 N layer
FORCE_INTEGRAL: tuple[tuple[float, float], ...] = (
    (1.0, 0.032e-3), (2.0, 0.062e-3), (4.0, 0.117e-3), (6.0, 0.164e-3), (8.0, 0.205e-3), (10.0, 0.242e-3),
    (12.0, 0.274e-3), (14.0, 0.301e-3), (16.0, 0.326e-3))  # (N, m) single-line cross integral, one pass


class PencilLayer:
    @staticmethod
    def _table() -> tuple[np.ndarray, np.ndarray]:
        forces = np.array([f for f, _ in FORCE_INTEGRAL])
        integrals = np.array([v for _, v in FORCE_INTEGRAL]) * (LINE_INTEGRAL_8N / dict(FORCE_INTEGRAL)[8.0])
        return forces, integrals

    @staticmethod
    def line_integral(force: float) -> float:
        forces, integrals = PencilLayer._table()
        if not forces[0] <= force <= forces[-1]:
            raise ValueError(f"force {force} N outside the calibrated {forces[0]:g}-{forces[-1]:g} N")
        return float(np.interp(force, forces, integrals))

    @staticmethod
    def force_for(integral: float) -> float:
        forces, integrals = PencilLayer._table()
        return float(np.interp(integral, integrals, forces))

    @staticmethod
    def darkness(force: float, spacing: float, paper: np.ndarray | float) -> np.ndarray | float:
        if spacing <= 0.0:
            raise ValueError(f"spacing {spacing} m must be positive")
        return PencilLayer.line_integral(force) / spacing * np.clip(1.0 - np.asarray(paper) / SATURATION, 0.0, 1.0)

    @staticmethod
    def stacked(force: float, spacings: tuple[float, ...]) -> float:
        total = 0.0
        for spacing in spacings:
            total += float(PencilLayer.darkness(force, spacing, total))
        return total
