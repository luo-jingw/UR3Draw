"""How much of a target's detail inside its dark areas a drawing reproduces, and where late strokes land.

`DarkDetail(fine_sigma, coarse_sigma, mask_sigma, dark_level, erode).compare(drawn, target, px_per_m)` -> `DarkScores`,
drawn and target darkness on the same box raster (0 paper, 1 black):
1. Normalisation: each image clipped to its 0.5th-99.5th percentile range and scaled to [0, 1] (`ToneOverlap`).
2. Band: BP(x) = G(fine_sigma) * x - G(coarse_sigma) * x, the detail between the two scales (folds, creases,
   strands; hatch texture is below fine_sigma). Both images get the same band.
3. Dark mask: G(mask_sigma) * target >= dark_level (normalised), eroded by a disk of `erode` (m) so that it holds the
   interior of dark areas (folds and strands), not their outlines (which the contours draw).
4. Scores over the dark mask and over the whole box: Pearson r of BP(drawing) and BP(target), and the gain
   std BP(drawing) / std BP(target) (1: the drawing's detail has the target's contrast; 0: flat).

`DarkDetail.fill_share(strokes_px, target, px_per_m, threshold)` -> share of the given strokes (polylines in box px,
(x, y)) whose midpoint lies where |BP(target)| < `threshold`, i.e. strokes placed where the target has no detail at
the band's scales.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from draw_metrics.blurred_tone import BlurredTone
from draw_metrics.tone_overlap import ToneOverlap

NORMALISE: ToneOverlap = ToneOverlap(0.001, 0.5, 99.5, ())  # its percentile normalisation only


def disk(radius_px: float) -> np.ndarray:
    """(2r + 1, 2r + 1) bool disk of `radius_px` (r = floor of the radius)."""
    r = max(0, int(np.floor(radius_px)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= radius_px * radius_px


@dataclass(frozen=True)
class DarkScores:
    r_dark: float
    gain_dark: float
    r_all: float
    gain_all: float
    dark_share: float  # share of the box in the dark mask


class DarkDetail:
    def __init__(self, fine_sigma: float, coarse_sigma: float, mask_sigma: float, dark_level: float,
                 erode: float) -> None:
        self.erode = erode
        self.fine_sigma = fine_sigma
        self.coarse_sigma = coarse_sigma
        self.mask_sigma = mask_sigma
        self.dark_level = dark_level

    def band(self, darkness: np.ndarray, px_per_m: float) -> np.ndarray:
        x = NORMALISE.normalise(darkness)
        return BlurredTone.blur(x, self.fine_sigma, px_per_m) - BlurredTone.blur(x, self.coarse_sigma, px_per_m)

    def compare(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> DarkScores:
        bd, bt = self.band(drawn, px_per_m), self.band(target, px_per_m)
        dark = BlurredTone.blur(NORMALISE.normalise(target), self.mask_sigma, px_per_m) >= self.dark_level
        dark = ndimage.binary_erosion(dark, structure=disk(self.erode * px_per_m))
        r_dark, gain_dark = DarkDetail._r_gain(bd[dark], bt[dark])
        r_all, gain_all = DarkDetail._r_gain(bd.ravel(), bt.ravel())
        return DarkScores(r_dark=r_dark, gain_dark=gain_dark, r_all=r_all, gain_all=gain_all,
                          dark_share=float(dark.mean()))

    def fill_share(self, strokes_px: list[np.ndarray], target: np.ndarray, px_per_m: float,
                   threshold: float) -> float:
        if not strokes_px:
            return float("nan")
        bt = np.abs(self.band(target, px_per_m))
        rows, cols = target.shape
        flat = 0
        for line in strokes_px:
            mid = 0.5 * (line[0] + line[-1]) if len(line) == 2 else line[len(line) // 2]
            c, r = int(np.clip(mid[0], 0, cols - 1)), int(np.clip(mid[1], 0, rows - 1))
            flat += bt[r, c] < threshold
        return flat / len(strokes_px)

    @staticmethod
    def _r_gain(drawn: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        if drawn.size < 2 or target.std() == 0.0:
            return float("nan"), float("nan")
        r = float(np.corrcoef(drawn, target)[0, 1]) if drawn.std() > 0.0 else 0.0
        return r, float(drawn.std() / target.std())
