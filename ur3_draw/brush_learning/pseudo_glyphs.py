"""Invented glyphs: a few random brush-like strokes in the em box, drawn as discs along cubic Bezier curves with a
width that varies along each stroke, on the canvas raster.

`PseudoGlyphs.mask(rng)`: 2 to `max_strokes` strokes; each a cubic Bezier with control points uniform in the em box
(margin 0.1), sampled every 0.2 mm, with a width (mm) interpolated linearly from a start width to an end width, both
uniform in `width_mm`; a pixel is inked when its centre lies within half the width of a sample point.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PseudoGlyphSettings:
    max_strokes: int = 5
    width_mm: tuple[float, float] = (2.0, 7.0)


class PseudoGlyphs:
    def __init__(self, settings: PseudoGlyphSettings, canvas_mm: float, px_per_mm: float, em_mm: float,
                 origin_mm: float) -> None:
        self.settings = settings
        self.side = int(round(canvas_mm * px_per_mm))
        self.px_per_mm = px_per_mm
        self.em_mm = em_mm
        self.origin_mm = origin_mm

    def mask(self, rng: np.random.Generator) -> np.ndarray:
        out = np.zeros((self.side, self.side), dtype=bool)
        centres = (np.arange(self.side) + 0.5) / self.px_per_mm
        for _ in range(int(rng.integers(2, self.settings.max_strokes + 1))):
            ctrl = self.origin_mm + self.em_mm * rng.uniform(0.1, 0.9, size=(4, 2))
            t = np.linspace(0.0, 1.0, 400)[:, None]
            pts = ((1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1] + 3 * (1 - t) * t ** 2 * ctrl[2]
                   + t ** 3 * ctrl[3])
            length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            n = max(int(length / 0.2), 2)
            s = np.linspace(0.0, 1.0, n)[:, None]
            pts = ((1 - s) ** 3 * ctrl[0] + 3 * (1 - s) ** 2 * s * ctrl[1] + 3 * (1 - s) * s ** 2 * ctrl[2]
                   + s ** 3 * ctrl[3])
            w0, w1 = rng.uniform(*self.settings.width_mm, size=2)
            radius = (w0 + (w1 - w0) * s[:, 0]) / 2.0
            for (x, y), r in zip(pts, radius):
                j0, j1 = int((x - r) * self.px_per_mm), int((x + r) * self.px_per_mm) + 1
                i0, i1 = int((y - r) * self.px_per_mm), int((y + r) * self.px_per_mm) + 1
                xs, ys = centres[j0:j1], centres[i0:i1]
                out[i0:i1, j0:j1] |= (xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2 <= r * r
        return out
