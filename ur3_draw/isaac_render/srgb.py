"""sRGB and the linear intensities the RTX renderer reads from colours and dynamic textures.

`Srgb.to_linear(c)` / `Srgb.from_linear(c)`: the sRGB transfer function and its inverse on floats in [0, 1];
`Srgb.linear_bytes(rgb)`: uint8 sRGB to uint8 linear through a 256-entry table; `Srgb.bytes_from_linear(c)`: floats
in [0, 1] linear to uint8 sRGB.
"""

import numpy as np

_STEPS = np.arange(256) / 255.0


class Srgb:
    LUT: np.ndarray = np.round(255.0 * np.where(_STEPS <= 0.04045, _STEPS / 12.92,
                                                ((_STEPS + 0.055) / 1.055) ** 2.4)).astype(np.uint8)

    @staticmethod
    def to_linear(c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=float)
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def from_linear(c: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
        return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)

    @staticmethod
    def linear_bytes(rgb: np.ndarray) -> np.ndarray:
        return Srgb.LUT[rgb]

    @staticmethod
    def bytes_from_linear(c: np.ndarray) -> np.ndarray:
        return np.round(255.0 * Srgb.from_linear(c)).astype(np.uint8)
