"""Overlap of a drawing's tone with a target's after each image is normalised on its own: the drawing blurred, the
target not.

`ToneOverlap(sigma_m, low_pct, high_pct, levels).compare(drawn, target, px_per_m)` -> `OverlapScores`:
1. Drawing A: its darkness blurred with sigma `sigma_m` (`BlurredTone.blur`); target B: its darkness as is.
2. Normalisation, each image on its own: n(x) = clip((x - P_low) / (P_high - P_low), 0, 1), P_low and P_high the
   `low_pct` and `high_pct` percentiles of that image; an image with P_high - P_low below `FLAT_RANGE` gives n = 0.
3. soft IoU = sum min(A_n, B_n) / sum max(A_n, B_n), the weighted Jaccard index of the two darkness maps. It equals the
   integral over thresholds t in [0, 1] of |A_n >= t and B_n >= t| divided by the integral of |A_n >= t or B_n >= t|,
   so it is the IoU of the dark regions taken over all tone levels at once.
4. level IoU at each t of `levels`: |A_n >= t and B_n >= t| / |A_n >= t or B_n >= t| (NaN when the union is empty).

`residual(drawn, target, px_per_m)` = B_n - A_n per pixel: positive where the target is darker than the drawing
(tone missing), negative where the drawing is darker than the target (tone where the target is light).
`share(residual, threshold)` = (share of pixels with residual >= threshold, share with residual <= -threshold).
Darkness: 0 paper, 1 black; drawn and target are (H, W) arrays on the same grid.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.blurred_tone import BlurredTone

FLAT_RANGE: float = 1e-6  # darkness range below which an image counts as flat


@dataclass(frozen=True)
class OverlapScores:
    sigma_m: float  # blur of the drawing, m
    soft_iou: float  # weighted Jaccard index of the normalised darkness maps
    level_iou: tuple[float, ...]  # IoU of the regions at or above each level of `ToneOverlap.levels`


class ToneOverlap:
    def __init__(self, sigma_m: float, low_pct: float, high_pct: float, levels: tuple[float, ...]) -> None:
        if sigma_m <= 0.0 or not 0.0 <= low_pct < high_pct <= 100.0:
            raise ValueError("sigma must be positive and 0 <= low_pct < high_pct <= 100")
        self.sigma_m = sigma_m
        self.low_pct = low_pct
        self.high_pct = high_pct
        self.levels = levels

    def normalise(self, darkness: np.ndarray) -> np.ndarray:
        low, high = np.percentile(darkness, [self.low_pct, self.high_pct])
        if high - low < FLAT_RANGE:
            return np.zeros_like(darkness, dtype=np.float64)
        return np.clip((darkness.astype(np.float64) - low) / (high - low), 0.0, 1.0)

    def normalised_pair(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> tuple[np.ndarray, np.ndarray]:
        """(A_n, B_n): the blurred drawing and the unblurred target, each normalised."""
        return self.normalise(BlurredTone.blur(drawn, self.sigma_m, px_per_m)), self.normalise(target)

    def residual(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> np.ndarray:
        a, b = self.normalised_pair(drawn, target, px_per_m)
        return b - a

    def compare(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> OverlapScores:
        a, b = self.normalised_pair(drawn, target, px_per_m)
        union = float(np.maximum(a, b).sum())
        soft = float(np.minimum(a, b).sum()) / union if union > 0.0 else float("nan")
        level = []
        for t in self.levels:
            ua = float(((a >= t) | (b >= t)).sum())
            level.append(float(((a >= t) & (b >= t)).sum()) / ua if ua > 0.0 else float("nan"))
        return OverlapScores(sigma_m=self.sigma_m, soft_iou=soft, level_iou=tuple(level))

    @staticmethod
    def share(residual: np.ndarray, threshold: float) -> tuple[float, float]:
        return float((residual >= threshold).mean()), float((residual <= -threshold).mean())
