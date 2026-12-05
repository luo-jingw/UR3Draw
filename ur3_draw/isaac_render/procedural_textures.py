"""Procedural textures of the Isaac Sim mirror, made with numpy and scipy on the server at start (seeded).

`ProceduralTextures(rng)`:
- `pattern(kind, rgb)`: an (H, W, 3) uint8 sRGB tile of `kind` tinted by `rgb`, repeating seamlessly in neither
  direction (tiles are large against what the cameras see of them):
  - "concrete": 1024 x 1024; multi-scale grey noise and small dark pits;
  - "laminate": 1024 x 1024; fine speckle and a faint low-frequency cloud;
  - "bamboo": 256 x 1024 (around x along the stalk); fibres running along the stalk, a darker band near one end.
- `paper(height, width, px_per_mm, look)`: the paper's display base (H, W, 3) float in linear intensity: `look.rgb`
  with a low-frequency mottle (σ 3 mm), per-pixel grain, and fibres (`look.fibres_per_cm2`, lengths in
  `look.fibre_length_mm`, random directions, half lighter, half darker by `look.fibre_contrast`).
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from ur3_draw.isaac_render.render_config import PaperLook
from ur3_draw.isaac_render.srgb import Srgb

MOTTLE_SIGMA_MM: float = 3.0


class ProceduralTextures:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def noise(self, shape: tuple[int, int], sigma: float | tuple[float, float]) -> np.ndarray:
        n = gaussian_filter(self.rng.standard_normal(shape), sigma)
        return n / (np.abs(n).max() + 1e-12)

    def pattern(self, kind: str, rgb: tuple[int, int, int]) -> np.ndarray:
        if kind == "concrete":
            shape = (1024, 1024)
            m = 1.0 + 0.10 * self.noise(shape, 60) + 0.06 * self.noise(shape, 12) + 0.05 * self.noise(shape, 1.2)
            pits = gaussian_filter((self.rng.random(shape) > 0.9985).astype(float), 1.0)
            m = (m - 2.5 * pits)[..., None].repeat(3, axis=2)
        elif kind == "laminate":
            shape = (1024, 1024)
            m = 1.0 + 0.05 * self.noise(shape, 80) + 0.035 * self.noise(shape, 0.8)
            m = m[..., None].repeat(3, axis=2)
        elif kind == "bamboo":
            shape = (1024, 256)  # rows along the stalk, columns around it
            fibres = self.noise(shape, (60.0, 0.9)) * 0.10 + self.noise(shape, (200.0, 6.0)) * 0.08
            along = np.linspace(0.0, 1.0, shape[0])[:, None]
            band = 1.0 - 0.18 * np.exp(-((along - 0.12) / 0.012) ** 2)
            m = ((1.0 + fibres) * band)[..., None] * np.array([1.0, 0.98, 0.93])
            spots = gaussian_filter((self.rng.random(shape) > 0.9993).astype(float), (6.0, 2.0)) * 6.0
            m = m * (1.0 - np.clip(spots, 0.0, 0.35))[..., None]
        else:
            raise ValueError(f"texture kind {kind!r}")
        out = np.clip(np.asarray(rgb, dtype=float)[None, None, :] * m, 0, 255)
        return out.astype(np.uint8)

    def paper(self, height: int, width: int, px_per_mm: float, look: PaperLook) -> np.ndarray:
        base = Srgb.to_linear(np.asarray(look.rgb, dtype=float) / 255.0)
        shape = (height, width)
        mottle = self.noise((max(8, height // 8), max(8, width // 8)), MOTTLE_SIGMA_MM * px_per_mm / 8.0)
        mottle = np.asarray(Image.fromarray(mottle.astype(np.float32)).resize((width, height), Image.BILINEAR))
        grain = gaussian_filter(self.rng.standard_normal(shape), 0.6)
        light = Image.new("L", (width, height), 0)
        dark = Image.new("L", (width, height), 0)
        n = int(look.fibres_per_cm2 * (height / px_per_mm / 10.0) * (width / px_per_mm / 10.0))
        x0, y0 = self.rng.random(n) * width, self.rng.random(n) * height
        length = self.rng.uniform(*look.fibre_length_mm, n) * px_per_mm
        angle = self.rng.random(n) * np.pi
        bend = self.rng.normal(0.0, 0.15, n)
        draws = (ImageDraw.Draw(light), ImageDraw.Draw(dark))
        for k in range(n):
            a0, a1 = angle[k], angle[k] + bend[k]
            xm, ym = x0[k] + 0.5 * length[k] * np.cos(a0), y0[k] + 0.5 * length[k] * np.sin(a0)
            x1, y1 = xm + 0.5 * length[k] * np.cos(a1), ym + 0.5 * length[k] * np.sin(a1)
            draws[k % 2].line([(x0[k], y0[k]), (xm, ym), (x1, y1)], fill=255, width=1)
        fibres = gaussian_filter((np.asarray(light, dtype=float) - np.asarray(dark, dtype=float)) / 255.0, 0.5)
        m = 1.0 + look.mottle * mottle + look.grain * grain + look.fibre_contrast * fibres
        return np.clip(base[None, None, :] * m[..., None], 0.0, 1.0)
