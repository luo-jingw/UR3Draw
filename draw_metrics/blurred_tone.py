"""Comparison of a drawing's darkness with a target's after both are Gaussian-blurred.

`BlurredTone(sigmas_m).compare(drawn, target, px_per_m)` blurs the two darkness images with a Gaussian of standard
deviation sigma (metres on the paper; sigma_px = sigma_m · px_per_m) for each sigma of `sigmas_m`, and compares the
blurred images A (drawn) and B (target), over all N pixels of the array:
- mae = mean |A − B|, in darkness units;
- correlation = Σ (A − mean A)(B − mean B) / sqrt(Σ (A − mean A)² · Σ (B − mean B)²), Pearson's r; NaN when A or B
  is constant (max − min at most `CONSTANT_RANGE`, which absorbs the rounding of the blur of a constant image);
- ssim = `skimage.metrics.structural_similarity(A, B, data_range=1.0)` with its defaults: a 7 × 7 uniform window,
  sample covariance, K1 = 0.01, K2 = 0.03, the mean over the window positions that lie wholly inside the array.

Conventions:
- Darkness: 0 is bare paper, 1 black; `drawn` and `target` are (H, W) arrays of the same shape on the same grid with
  every value in [0, 1].
- Blur: normalised Gaussian convolution in float64. Each blurred pixel is the Gaussian-weighted mean darkness of the
  pixels inside the array: `scipy.ndimage.gaussian_filter` with zeros beyond the edge (mode "constant", truncated at
  4 sigma, kernel radius round(4 sigma_px) px) divided by the same filter applied to an array of ones. Nothing is
  assumed beyond the array edge, so content that reaches the edge is not darkened or lightened there.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage.metrics import structural_similarity

TRUNCATE_SIGMAS: float = 4.0    # Gaussian kernel radius in sigmas
CONSTANT_RANGE: float = 1e-9    # darkness range up to which a blurred image counts as constant


@dataclass(frozen=True)
class ScaleScores:
    sigma_m: float              # blur sigma on the paper, m
    sigma_px: float             # the same in pixels of the compared grid
    mae: float                  # mean absolute darkness difference of the blurred images
    correlation: float          # Pearson's r of the blurred images; NaN when either is constant
    ssim: float                 # structural similarity of the blurred images, data range 1


@dataclass(frozen=True)
class BlurredScores:
    scales: tuple[ScaleScores, ...]     # one per sigma, in the order of `BlurredTone.sigmas_m`


class BlurredTone:
    def __init__(self, sigmas_m: tuple[float, ...]) -> None:
        if len(sigmas_m) == 0:
            raise ValueError("BlurredTone needs at least one sigma")
        if any(not np.isfinite(s) or s <= 0.0 for s in sigmas_m):
            raise ValueError(f"every sigma must be finite and positive, got {sigmas_m}")
        self.sigmas_m: tuple[float, ...] = tuple(float(s) for s in sigmas_m)

    def compare(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> BlurredScores:
        """drawn, target (H, W) darkness in [0, 1] on the same grid; px_per_m pixels per metre of paper."""
        a = BlurredTone._darkness(drawn, "drawn")
        b = BlurredTone._darkness(target, "target")
        if a.shape != b.shape:
            raise ValueError(f"drawn {a.shape}, target {b.shape}")
        BlurredTone._check_scale(px_per_m)
        scales = []
        for sigma_m in self.sigmas_m:
            sigma_px = sigma_m * px_per_m
            blurred_a = BlurredTone._blur(a, sigma_px)
            blurred_b = BlurredTone._blur(b, sigma_px)
            scales.append(ScaleScores(
                sigma_m=sigma_m, sigma_px=sigma_px,
                mae=float(np.mean(np.abs(blurred_a - blurred_b))),
                correlation=BlurredTone._pearson(blurred_a, blurred_b),
                ssim=float(structural_similarity(blurred_a, blurred_b, data_range=1.0))))
        return BlurredScores(scales=tuple(scales))

    @staticmethod
    def blur(darkness: np.ndarray, sigma_m: float, px_per_m: float) -> np.ndarray:
        """(H, W) float64: `darkness` blurred as `compare` blurs it, at sigma_m metres."""
        BlurredTone._check_scale(px_per_m)
        if not np.isfinite(sigma_m) or sigma_m <= 0.0:
            raise ValueError(f"sigma must be finite and positive, got {sigma_m}")
        return BlurredTone._blur(BlurredTone._darkness(darkness, "darkness"), sigma_m * px_per_m)

    @staticmethod
    def blur_values(values: np.ndarray, sigma_m: float, px_per_m: float) -> np.ndarray:
        """(H, W) float64: any finite values (e.g. a camera's darkness reading, which noise takes below 0) blurred as
        `blur` blurs darkness, without the [0, 1] check."""
        BlurredTone._check_scale(px_per_m)
        if not np.isfinite(sigma_m) or sigma_m <= 0.0:
            raise ValueError(f"sigma must be finite and positive, got {sigma_m}")
        v = np.asarray(values, dtype=np.float64)
        if v.ndim != 2 or not np.all(np.isfinite(v)):
            raise ValueError(f"values must be a finite (H, W) array, got shape {v.shape}")
        return BlurredTone._blur(v, sigma_m * px_per_m)

    @staticmethod
    def _blur(darkness: np.ndarray, sigma_px: float) -> np.ndarray:
        summed = gaussian_filter(darkness, sigma_px, mode="constant", cval=0.0, truncate=TRUNCATE_SIGMAS)
        rows, cols = darkness.shape
        weight_rows = gaussian_filter1d(np.ones(rows), sigma_px, mode="constant", cval=0.0, truncate=TRUNCATE_SIGMAS)
        weight_cols = gaussian_filter1d(np.ones(cols), sigma_px, mode="constant", cval=0.0, truncate=TRUNCATE_SIGMAS)
        return summed / np.outer(weight_rows, weight_cols)  # the filter of an array of ones, separable

    @staticmethod
    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if np.ptp(a) <= CONSTANT_RANGE or np.ptp(b) <= CONSTANT_RANGE:
            return float("nan")
        da = a - a.mean()
        db = b - b.mean()
        return float(np.sum(da * db) / np.sqrt(np.sum(da * da) * np.sum(db * db)))

    @staticmethod
    def _darkness(image: np.ndarray, name: str) -> np.ndarray:
        d = np.asarray(image, dtype=np.float64)
        if d.ndim != 2:
            raise ValueError(f"{name} has shape {d.shape}, expected (H, W)")
        if not np.all((d >= 0.0) & (d <= 1.0)):
            raise ValueError(f"{name} has values outside [0, 1] (or not finite): range {np.nanmin(d)}, "
                             f"{np.nanmax(d)}")
        return d

    @staticmethod
    def _check_scale(px_per_m: float) -> None:
        if not np.isfinite(px_per_m) or px_per_m <= 0.0:
            raise ValueError(f"px_per_m must be finite and positive, got {px_per_m}")
