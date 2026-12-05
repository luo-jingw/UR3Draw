"""The paper's display texture in the Isaac Sim mirror: the fibre paper with the ink drawn on it. Display only: the ink
that is scored stays the MuJoCo raster; this module only reads the paper texture the client sends.

`InkAppearance(texture, px_per_mm, paper, ink, textures)`, `texture` the (H, W, 3) uint8 sRGB paper texture in the
`model.tex_data` layout (rows along the paper's -y, columns along its x), `px_per_mm` its pixels per mm:
- ink pixels: the texture's pixels darker than mid-grey (`DARK_LUMA`); each carries a density in [0, 1];
- `patch(row, col, rgb)`: a changed rectangle of the texture. Pixels that turn dark wait for `settle`; pixels that turn
  light lose their ink;
- `settle(footprint, time, paper_rotation)`: the waiting pixels take the density of the brush's present state:
  1 − speed fade − press fade, the speed fade growing from 0 at `speed_free_mm_s` to `speed_fade` at
  `speed_free_mm_s` + `speed_span_mm_s` (the footprint's centre speed since the last request with a later time; 0 at
  the first request of a pressed run), the press fade growing from 0 at a belly radius of `press_ref_mm` to
  `press_fade` at 0. The loss is spread over lanes running along the bristle direction (`streak_lane_mm` wide,
  `streak_strength` of the loss from the lanes' noise): dry-brush streaks. While the brush is lifted the last state
  is kept;
- the display texture (`scale` times the texture's size per axis): the paper base (`ProceduralTextures.paper`) and
  the ink colour mixed by the ink's opacity. The opacity is the density averaged over the ink within
  `density_blur_mm` (Gaussian, so the densities of successive requests blend), upsampled and blurred by
  `edge_sigma_px`, or where larger the halo: the ink blurred by `halo_sigma_px`, times `halo_strength` and a
  per-pixel fibre noise;
- `display`: (sH, sW, 4) uint8 linear intensities (the renderer reads the dynamic texture as linear); `dirty` is True
  after a change until `take_dirty`.
"""

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from ur3_draw.isaac_render.procedural_textures import ProceduralTextures
from ur3_draw.isaac_render.render_config import InkLook, PaperLook
from ur3_draw.isaac_render.srgb import Srgb

DARK_LUMA: float = 128.0
LANES: int = 4096


class InkAppearance:
    def __init__(self, texture: np.ndarray, px_per_mm: float, paper: PaperLook, ink: InkLook,
                 textures: ProceduralTextures) -> None:
        self.look = ink
        self.scale = paper.scale
        self.px_per_mm = px_per_mm
        h, w = texture.shape[:2]
        s = self.scale
        self.ink = self._dark(texture)
        self.density = self.ink.astype(np.float32)
        self.pending = np.zeros((h, w), dtype=bool)
        self.paper = textures.paper(h * s, w * s, px_per_mm * s, paper).astype(np.float32)
        self.fibre = np.clip(0.55 + 0.45 * textures.noise((h * s, w * s), 1.0), 0.0, 1.0).astype(np.float32)
        self.ink_rgb = Srgb.to_linear(np.asarray(ink.rgb, dtype=float) / 255.0).astype(np.float32)
        lanes = gaussian_filter(textures.rng.standard_normal(LANES), 1.0)
        self.lanes = ((lanes - lanes.min()) / (lanes.max() - lanes.min() + 1e-12)).astype(np.float32)
        self.display = np.empty((h * s, w * s, 4), dtype=np.uint8)
        self.display[..., 3] = 255
        self.blur_px = ink.density_blur_mm * px_per_mm
        self.reach = int(math.ceil(max(3.0 * max(ink.halo_sigma_px, ink.edge_sigma_px) / s,
                                       3.0 * self.blur_px))) + 2  # texture px
        self._last: tuple[np.ndarray, float] | None = None  # footprint centre (m), time
        self._state = (0.0, ink.press_ref_mm, np.array([1.0, 0.0]))  # speed mm/s, belly radius mm, direction (world)
        self._compose(0, h, 0, w)
        self.dirty = True

    @staticmethod
    def _dark(rgb: np.ndarray) -> np.ndarray:
        rgb = np.asarray(rgb, dtype=float)
        return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) < DARK_LUMA

    def patch(self, row: int, col: int, rgb: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        dark = self._dark(rgb)
        old = self.ink[row:row + h, col:col + w]
        self.pending[row:row + h, col:col + w] |= dark & ~old
        gone = ~dark & old
        self.ink[row:row + h, col:col + w] = dark & old
        if gone.any():
            self.density[row:row + h, col:col + w][gone] = 0.0
            rows, cols = np.nonzero(gone)
            self._compose(row + rows.min(), row + rows.max() + 1, col + cols.min(), col + cols.max() + 1)
            self.dirty = True

    def settle(self, footprint: np.ndarray, time: float, paper_rotation: np.ndarray) -> None:
        if np.isnan(footprint[0]):
            self._last = None
        else:
            centre = np.asarray(footprint[:2], dtype=float)
            speed, _, direction = self._state
            if self._last is None:
                speed = 0.0
            elif time > self._last[1]:
                speed = 1000.0 * float(np.linalg.norm(centre - self._last[0])) / (time - self._last[1])
            if self._last is None or time > self._last[1]:
                self._last = (centre, time)
            d = np.asarray(footprint[5:7], dtype=float)
            if np.linalg.norm(d) > 1e-9:
                direction = d / np.linalg.norm(d)
            self._state = (speed, 1000.0 * float(footprint[2]), direction)
        if not self.pending.any():
            return
        speed, radius_mm, direction = self._state
        k = self.look
        fade = k.speed_fade * float(np.clip((speed - k.speed_free_mm_s) / k.speed_span_mm_s, 0.0, 1.0)) \
            + k.press_fade * float(np.clip((k.press_ref_mm - radius_mm) / k.press_ref_mm, 0.0, 1.0))
        rows, cols = np.nonzero(self.pending)
        local = np.asarray(paper_rotation, dtype=float).reshape(3, 3)[:2, :2].T @ direction  # paper frame x, y
        n_col, n_row = local[1], local[0]  # across the stroke: (lx, -ly) turned a quarter in (col, row) axes
        lane = ((cols * n_col + rows * n_row) / (k.streak_lane_mm * self.px_per_mm)).astype(np.int64) % LANES
        value = 1.0 - fade * ((1.0 - k.streak_strength) + 2.0 * k.streak_strength * self.lanes[lane])
        self.density[rows, cols] = np.clip(value, 0.0, 1.0)
        self.ink[rows, cols] = True
        self.pending[:] = False
        self._compose(rows.min(), rows.max() + 1, cols.min(), cols.max() + 1)
        self.dirty = True

    def take_dirty(self) -> bool:
        dirty, self.dirty = self.dirty, False
        return dirty

    def _compose(self, r0: int, r1: int, c0: int, c1: int) -> None:
        """Recomputes the display over the texture rows r0:r1, columns c0:c1 grown by the blur's reach."""
        h, w = self.ink.shape
        g = self.reach
        i0, i1, j0, j1 = max(0, r0 - g), min(h, r1 + g), max(0, c0 - g), min(w, c1 + g)  # written
        a0, a1, b0, b1 = max(0, i0 - g), min(h, i1 + g), max(0, j0 - g), min(w, j1 + g)  # read
        s, k = self.scale, self.look
        ink = self.ink[a0:a1, b0:b1].astype(np.float32)
        mean = gaussian_filter(self.density[a0:a1, b0:b1] * ink, self.blur_px) \
            / np.maximum(gaussian_filter(ink, self.blur_px), 1e-6)
        dens = np.repeat(np.repeat(mean * ink, s, axis=0), s, axis=1)
        inked = np.repeat(np.repeat(ink, s, axis=0), s, axis=1)
        core = gaussian_filter(dens, k.edge_sigma_px)
        halo = gaussian_filter(inked, k.halo_sigma_px) * k.halo_strength
        y0, y1, x0, x1 = (i0 - a0) * s, (i1 - a0) * s, (j0 - b0) * s, (j1 - b0) * s
        fibre = self.fibre[i0 * s:i1 * s, j0 * s:j1 * s]
        alpha = np.maximum(core[y0:y1, x0:x1], halo[y0:y1, x0:x1] * fibre)[..., None]
        paper = self.paper[i0 * s:i1 * s, j0 * s:j1 * s]
        out = paper * (1.0 - alpha) + self.ink_rgb[None, None, :] * alpha
        self.display[i0 * s:i1 * s, j0 * s:j1 * s, :3] = np.round(255.0 * np.clip(out, 0.0, 1.0)).astype(np.uint8)
