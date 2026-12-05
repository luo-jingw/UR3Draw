"""Sensor noise on the Isaac Sim images, per camera (`CameraLook` of `RenderConfig`).

`CameraEffects(config, seed)` and `apply(camera, rgb)`: the uint8 sRGB image to linear intensity x (a 256-entry
table), plus Gaussian noise of variance `read_noise`² + `shot_noise` · x per pixel and channel, back to uint8 sRGB (a
`LEVELS`-entry table over linear intensity). The standard normal draws are a contiguous slice of a pool of `POOL`
draws made once, starting at a random offset per image. A camera with both terms 0 is returned unchanged.
"""

import numpy as np

from ur3_draw.isaac_render.render_config import RenderConfig
from ur3_draw.isaac_render.srgb import Srgb

POOL: int = 1 << 24
LEVELS: int = 4096


class CameraEffects:
    def __init__(self, config: RenderConfig, seed: int) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.pool = self.rng.standard_normal(POOL, dtype=np.float32)
        self.to_linear = Srgb.to_linear(np.arange(256) / 255.0).astype(np.float32)
        self.to_bytes = Srgb.bytes_from_linear(np.linspace(0.0, 1.0, LEVELS))

    def apply(self, camera: str, rgb: np.ndarray) -> np.ndarray:
        look = self.config.camera(camera)
        if look.read_noise == 0.0 and look.shot_noise == 0.0:
            return rgb
        x = self.to_linear[rgb]
        n = x.size
        start = int(self.rng.integers(0, POOL - n)) if n < POOL else 0
        draws = self.pool[start:start + n].reshape(x.shape)
        y = x + np.sqrt(np.float32(look.read_noise ** 2) + np.float32(look.shot_noise) * x) * draws
        return self.to_bytes[np.clip(np.rint(y * (LEVELS - 1)), 0, LEVELS - 1).astype(np.int32)]
