"""The brush tuft's hairs in the Isaac Sim mirror: `strands` linear curves that follow the tuft's sections
(`TuftFrames`).

`HairTuft(look, rng)`:
- each strand has a fixed place in the tuft's section (a point of the unit disc, area-uniform, scaled to 0.95 of the
  section's half width and half height), a length of 0.82-1 of the tuft's (shorter hairs end inside the tip), and a
  slow sideways wander of up to 8 % of the section;
- `POINTS` points per strand, spread over its length by section index;
- `widths` (`strand_width_mm`, tapering to 40 % at the strand's end) and `colours` (linear: `root_rgb` over the first
  `dry_share` of the tuft's length from the ferrule, blending into `wet_rgb` over the next 10 %) are fixed;
- `points(frames)`: (strands x `POINTS`, 3) m, world, kept half a strand width above the paper.
"""

import numpy as np

from ur3_draw.isaac_render.render_config import BrushLook
from ur3_draw.isaac_render.srgb import Srgb
from ur3_draw.isaac_render.tuft_shape import SECTIONS, TuftFrames

POINTS: int = 24
SPREAD: float = 0.95
WANDER: float = 0.08
BLEND: float = 0.10


class HairTuft:
    def __init__(self, look: BrushLook, rng: np.random.Generator) -> None:
        n = look.strands
        self.count = n
        r, a = np.sqrt(rng.random(n)), rng.random(n) * 2.0 * np.pi
        self.u, self.v = SPREAD * r * np.cos(a), SPREAD * r * np.sin(a)
        end = rng.uniform(0.82, 1.0, n)
        self.index = end[:, None] * np.linspace(0.0, 1.0, POINTS)[None, :] * (SECTIONS - 1)  # (n, P) section index
        phase = rng.random((n, 2)) * 2.0 * np.pi
        along = self.index / (SECTIONS - 1)
        self.wander_u = WANDER * np.sin(2.0 * np.pi * 1.3 * along + phase[:, :1])
        self.wander_v = WANDER * np.sin(2.0 * np.pi * 0.9 * along + phase[:, 1:])
        self.half_width_m = look.strand_width_mm / 2000.0
        taper = 1.0 - 0.6 * np.linspace(0.0, 1.0, POINTS)[None, :]
        self.widths = (look.strand_width_mm / 1000.0 * np.repeat(taper, n, axis=0)).ravel().astype(np.float32)
        wet = np.clip((along - look.dry_share) / BLEND, 0.0, 1.0)[..., None]
        root = Srgb.to_linear(np.asarray(look.root_rgb, dtype=float) / 255.0)
        inked = Srgb.to_linear(np.asarray(look.wet_rgb, dtype=float) / 255.0)
        self.colours = (root * (1.0 - wet) + inked * wet).reshape(-1, 3).astype(np.float32)

    @staticmethod
    def _at(values: np.ndarray, index: np.ndarray) -> np.ndarray:
        i0 = np.clip(np.floor(index).astype(int), 0, SECTIONS - 2)
        f = (index - i0)[..., None] if values.ndim == 2 else index - i0
        return values[i0] * (1.0 - f) + values[i0 + 1] * f

    def points(self, frames: TuftFrames) -> np.ndarray:
        idx = self.index
        centre = self._at(frames.centre, idx)
        across, up = self._at(frames.across, idx), self._at(frames.up, idx)
        hw, hh = self._at(frames.half_width, idx), self._at(frames.half_height, idx)
        pos = centre + ((self.u[:, None] + self.wander_u) * hw)[..., None] * across \
            + ((self.v[:, None] + self.wander_v) * hh)[..., None] * up
        pos[..., 2] = np.maximum(pos[..., 2], frames.paper_top + self.half_width_m)
        return pos.reshape(-1, 3)
