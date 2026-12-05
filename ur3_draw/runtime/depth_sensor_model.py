"""A depth camera's errors on a rendered depth image (metres along the optical axis).

`DepthSensorModel(scale_error, noise_fraction, min_range)` (`load(path)`: `configs/wrist_depth.json`):
- the depth reads `1 + scale_error` times the true depth (the factory Z accuracy, a scale over the whole image);
- each pixel carries Gaussian noise of standard deviation `noise_fraction` times its depth (spatial noise);
- pixels nearer than `min_range` are invalid (NaN), as are pixels without a surface (depth at the far plane).
`apply(depth, rng)` returns the measured depth.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAR_FRACTION: float = 0.99  # depth at this fraction of the far plane or beyond: no surface


@dataclass(frozen=True)
class DepthSensorModel:
    scale_error: float
    noise_fraction: float
    min_range: float  # m

    @staticmethod
    def load(path: Path) -> "DepthSensorModel":
        raw = json.loads(Path(path).read_text())
        return DepthSensorModel(scale_error=float(raw["scale_error"]), noise_fraction=float(raw["noise_fraction"]),
                                min_range=float(raw["min_range"]))

    def apply(self, depth: np.ndarray, far: float, rng: np.random.Generator) -> np.ndarray:
        d = np.asarray(depth, dtype=np.float64)
        out = d * (1.0 + self.scale_error) + rng.normal(0.0, 1.0, d.shape) * self.noise_fraction * d
        out[(d < self.min_range) | (d >= FAR_FRACTION * far)] = np.nan
        return out
