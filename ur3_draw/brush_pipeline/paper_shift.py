"""Random in-plane shifts of the paper between strokes: the paper slides and turns on the table after a stroke.

`PaperShift(settings, seed).sample()` -> (dx, dy, dtheta): Gaussian, `sigma_xy` (m) per axis and `sigma_theta`
(rad), from `np.random.default_rng(seed)` in order.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PaperShiftSettings:
    sigma_xy: float = 0.0005  # m per axis
    sigma_theta: float = math.radians(0.3)  # rad


class PaperShift:
    def __init__(self, settings: PaperShiftSettings, seed: int) -> None:
        self.settings = settings
        self._rng = np.random.default_rng(seed)

    def sample(self) -> tuple[float, float, float]:
        s = self.settings
        dx, dy = self._rng.standard_normal(2) * s.sigma_xy
        return float(dx), float(dy), float(self._rng.standard_normal() * s.sigma_theta)
