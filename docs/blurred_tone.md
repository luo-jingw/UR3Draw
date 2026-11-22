# Blurred Tone

`draw_metrics/blurred_tone.py` compares the darkness of a drawing with the darkness of a target at the scale of large
tonal relationships: both images are Gaussian-blurred at a few scales given in metres on the paper, and each pair of
blurred images is compared by mean absolute error, Pearson correlation and SSIM. `scripts/check_blurred_tone.py`
measures the comparison's response to controlled changes of synthetic grey images.

## Interface

```python
class BlurredTone:
    def __init__(self, sigmas_m: tuple[float, ...]) -> None: ...      # at least one sigma, each finite and > 0
    def compare(self, drawn: np.ndarray, target: np.ndarray, px_per_m: float) -> BlurredScores: ...
    @staticmethod
    def blur(darkness: np.ndarray, sigma_m: float, px_per_m: float) -> np.ndarray: ...   # (H, W) float64

@dataclass(frozen=True)
class BlurredScores:
    scales: tuple[ScaleScores, ...]     # one per sigma, in the order of sigmas_m

@dataclass(frozen=True)
class ScaleScores:
    sigma_m: float                      # blur sigma on the paper, m
    sigma_px: float                     # sigma_m * px_per_m
    mae: float
    correlation: float                  # NaN when either blurred image is constant
    ssim: float
```

Exported from `draw_metrics`. `BlurredTone` holds only its sigmas; it does not plan, render or resample. `blur`
returns the blurred image `compare` uses, for display.

## Definitions

Inputs:
- `drawn` and `target` are (H, W) darkness arrays of the same shape on the same grid: 0 is bare paper, 1 black.
  Every value must lie in [0, 1]; an array of another rank, a shape mismatch, a value outside [0, 1] or a
  non-finite value raises `ValueError`, as does a non-positive or non-finite `px_per_m` or sigma.
- `px_per_m` converts the sigmas to pixels: sigma_px = sigma_m · px_per_m.
- Every pixel of the arrays counts. Cropping to a region (for example the drawing box) is the caller's choice.

Blur: normalised Gaussian convolution in float64. Each blurred pixel is the Gaussian-weighted mean darkness of the
pixels inside the array: `scipy.ndimage.gaussian_filter` with zeros beyond the edge (mode "constant", truncated at
4 sigma, kernel radius round(4 sigma_px) px) divided by the same filter applied to an array of ones (computed as the
outer product of the two 1-D filters of ones). A constant image blurs to itself up to rounding (at most 7e-16 at
sigma 3–64 px). Nothing is assumed beyond the array edge.

Scores, per sigma, with A = blurred `drawn`, B = blurred `target`, over all pixels:

| Score | Definition |
|---|---|
| `mae` | mean \|A − B\|, darkness units |
| `correlation` | Pearson's r = Σ (A − Ā)(B − B̄) / √(Σ (A − Ā)² Σ (B − B̄)²); NaN when max − min of A or of B is at most `CONSTANT_RANGE` = 1e-9 |
| `ssim` | `skimage.metrics.structural_similarity(A, B, data_range=1.0)` with the scikit-image 0.26 defaults: 7 × 7 uniform window, sample covariance, K1 = 0.01, K2 = 0.03, the mean over the window positions wholly inside the array |

Boundary convention. Zero padding without normalisation (paper beyond the edge) pulls both images towards paper
near the edge wherever the content reaches it, and that shared edge profile dominates the correlation: two
independent uniform-noise images of 800 × 800 px give r = 0.92 at sigma 1 mm and 0.9888 / 0.9986 / 0.9999 at 2 / 4 /
8 mm (0.125 mm/px), against 0.015 / 0.006 / 0.053 / 0.20 with the normalised blur (Measurements → Noise control).

## Measurements

`scripts/check_blurred_tone.py` (one process, 33 s wall; output `runs/sketch/phase3/`: `table.md`, `scores.json`,
`panel_gradient.png`, `panel_discs.png`, `panel_still_life.png`).

### Setup

Grid: 0.125 mm/px (8,000 px/m) over a 100 mm square, 800 × 800 px, float64. Every image is the mean of 4 × 4 point
samples per pixel.

Base images:
- gradient: darkness 0.05 + 0.0075 x/mm along the columns (0.05–0.80), mean 0.425;
- discs: four discs on paper, radius 12 / 15 / 18 / 21 mm, darkness 0.2 / 0.4 / 0.6 / 0.8, mean 0.209;
- still_life: wall 0.12 above a table 0.25 (edge at y = 62 mm), a Lambert-shaded sphere (radius 17 mm), a
  cylinder-shaded upright ellipse (12 × 24 mm semi-axes), a shaded flat ellipse (9 × 7 mm), and three dark
  elliptical cast shadows (0.68–0.72); darkness 0.08–0.77, mean 0.253.

Variants, each scored as `drawn` against its base image as `target`:
- identity;
- shift: the scene evaluated at x − s, s = 0.5 / 1 / 2 / 4 mm (no content invented at the edge);
- scale: darkness × 0.6 / 0.8 / 1.2, clipped to [0, 1] (no pixel reaches the clip);
- hatch: each pixel's tone t replaced by straight parallel-line hatching of the same local mean darkness, line
  spacing 1 / 2 / 3 mm. Lines have darkness 0.6; one layer of lines at 45° to the x axis where t ≤ 0.36, two crossing
  layers (45° and 135°) above; a point under k lines has darkness 1 − 0.4^k. Each layer covers the fraction c of the
  spacing, chosen so that 1 − (1 − 0.6 c)^n = t: c = t / 0.6 for one layer, c = (1 − √(1 − t)) / 0.6 for two. The
  line width c · spacing is 0.6 mm at t = 0.36 and 1 mm spacing.

Hatching statistics (fractions of the pixels; the layer fractions are equal for the three spacings):

| Base | One layer | Two layers | Clipped (c > 1) | Widest line at 1 / 2 / 3 mm |
|---|---|---|---|---|
| gradient | 0.414 | 0.586 | 0 | 0.92 / 1.84 / 2.76 mm |
| discs | 0.048 | 0.311 | 0 | 0.92 / 1.84 / 2.76 mm |
| still_life | 0.828 | 0.172 | 0 | 0.87 / 1.73 / 2.60 mm |

### Scores at sigma 2, 4, 8 mm

"mean drawn − target" is the difference of the unblurred means.

| Base | Variant | mean drawn − target | MAE 2 | r 2 | SSIM 2 | MAE 4 | r 4 | SSIM 4 | MAE 8 | r 8 | SSIM 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gradient | identity | +0.0000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 |
| gradient | shift 0.5 mm | -0.0037 | 0.0038 | 1.0000 | 0.99984 | 0.0037 | 1.0000 | 0.99985 | 0.0037 | 1.0000 | 0.99988 |
| gradient | shift 1 mm | -0.0075 | 0.0075 | 1.0000 | 0.99933 | 0.0075 | 1.0000 | 0.99940 | 0.0075 | 1.0000 | 0.99952 |
| gradient | shift 2 mm | -0.0150 | 0.0150 | 1.0000 | 0.99711 | 0.0150 | 1.0000 | 0.99744 | 0.0150 | 1.0000 | 0.99800 |
| gradient | shift 4 mm | -0.0300 | 0.0300 | 1.0000 | 0.98674 | 0.0300 | 1.0000 | 0.98845 | 0.0300 | 1.0000 | 0.99120 |
| gradient | scale 0.6 | -0.1700 | 0.1700 | 1.0000 | 0.88201 | 0.1700 | 1.0000 | 0.88202 | 0.1700 | 1.0000 | 0.88204 |
| gradient | scale 0.8 | -0.0850 | 0.0850 | 1.0000 | 0.97550 | 0.0850 | 1.0000 | 0.97550 | 0.0850 | 1.0000 | 0.97551 |
| gradient | scale 1.2 | +0.0850 | 0.0850 | 1.0000 | 0.98347 | 0.0850 | 1.0000 | 0.98348 | 0.0850 | 1.0000 | 0.98349 |
| gradient | hatch 1 mm | -0.0000 | 0.0001 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 |
| gradient | hatch 2 mm | +0.0002 | 0.0003 | 1.0000 | 0.99999 | 0.0002 | 1.0000 | 1.00000 | 0.0002 | 1.0000 | 1.00000 |
| gradient | hatch 3 mm | -0.0001 | 0.0002 | 1.0000 | 0.99999 | 0.0001 | 1.0000 | 1.00000 | 0.0001 | 1.0000 | 1.00000 |
| discs | identity | +0.0000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 |
| discs | shift 0.5 mm | +0.0000 | 0.0072 | 0.9984 | 0.98920 | 0.0070 | 0.9990 | 0.99547 | 0.0057 | 0.9993 | 0.99881 |
| discs | shift 1 mm | +0.0000 | 0.0144 | 0.9935 | 0.96225 | 0.0140 | 0.9958 | 0.98250 | 0.0114 | 0.9971 | 0.99529 |
| discs | shift 2 mm | +0.0000 | 0.0288 | 0.9745 | 0.89459 | 0.0279 | 0.9834 | 0.93792 | 0.0226 | 0.9884 | 0.98171 |
| discs | shift 4 mm | +0.0000 | 0.0573 | 0.9047 | 0.78330 | 0.0550 | 0.9358 | 0.82344 | 0.0446 | 0.9559 | 0.93380 |
| discs | scale 0.6 | -0.0837 | 0.0838 | 1.0000 | 0.92515 | 0.0846 | 1.0000 | 0.90614 | 0.0877 | 1.0000 | 0.88527 |
| discs | scale 0.8 | -0.0418 | 0.0419 | 1.0000 | 0.98394 | 0.0423 | 1.0000 | 0.97996 | 0.0438 | 1.0000 | 0.97590 |
| discs | scale 1.2 | +0.0418 | 0.0419 | 1.0000 | 0.98870 | 0.0423 | 1.0000 | 0.98585 | 0.0438 | 1.0000 | 0.98340 |
| discs | hatch 1 mm | +0.0002 | 0.0004 | 1.0000 | 0.99997 | 0.0004 | 1.0000 | 0.99999 | 0.0003 | 1.0000 | 1.00000 |
| discs | hatch 2 mm | +0.0001 | 0.0007 | 1.0000 | 0.99970 | 0.0006 | 1.0000 | 0.99992 | 0.0005 | 1.0000 | 0.99999 |
| discs | hatch 3 mm | +0.0001 | 0.0012 | 0.9999 | 0.99908 | 0.0008 | 1.0000 | 0.99974 | 0.0007 | 1.0000 | 0.99993 |
| still_life | identity | +0.0000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 | 0.0000 | 1.0000 | 1.00000 |
| still_life | shift 0.5 mm | -0.0000 | 0.0046 | 0.9980 | 0.99870 | 0.0035 | 0.9990 | 0.99967 | 0.0022 | 0.9996 | 0.99992 |
| still_life | shift 1 mm | -0.0001 | 0.0092 | 0.9921 | 0.99497 | 0.0070 | 0.9961 | 0.99870 | 0.0045 | 0.9983 | 0.99968 |
| still_life | shift 2 mm | -0.0002 | 0.0181 | 0.9696 | 0.98209 | 0.0138 | 0.9848 | 0.99495 | 0.0089 | 0.9934 | 0.99872 |
| still_life | shift 4 mm | -0.0007 | 0.0351 | 0.8922 | 0.94846 | 0.0271 | 0.9419 | 0.98166 | 0.0175 | 0.9742 | 0.99504 |
| still_life | scale 0.6 | -0.1014 | 0.1014 | 1.0000 | 0.87648 | 0.1014 | 1.0000 | 0.87986 | 0.1021 | 1.0000 | 0.88189 |
| still_life | scale 0.8 | -0.0507 | 0.0507 | 1.0000 | 0.97405 | 0.0507 | 1.0000 | 0.97490 | 0.0510 | 1.0000 | 0.97546 |
| still_life | scale 1.2 | +0.0507 | 0.0507 | 1.0000 | 0.98221 | 0.0507 | 1.0000 | 0.98291 | 0.0510 | 1.0000 | 0.98343 |
| still_life | hatch 1 mm | -0.0002 | 0.0009 | 1.0000 | 0.99997 | 0.0007 | 1.0000 | 0.99999 | 0.0005 | 1.0000 | 1.00000 |
| still_life | hatch 2 mm | +0.0003 | 0.0013 | 0.9999 | 0.99993 | 0.0010 | 1.0000 | 0.99997 | 0.0008 | 1.0000 | 0.99999 |
| still_life | hatch 3 mm | +0.0001 | 0.0015 | 0.9998 | 0.99983 | 0.0008 | 1.0000 | 0.99998 | 0.0004 | 1.0000 | 1.00000 |

- Hatching of equal mean darkness at 1–3 mm spacing scores next to the identity at every sigma of the table: MAE
  0.0001–0.0015 at 2 mm and 0.0000–0.0008 at 8 mm, r ≥ 0.9998, SSIM ≥ 0.99908.
- MAE separates every shift and every scaling from every hatching of the same base image at each sigma. The
  smallest margin is the 0.5 mm shift of the still life at 8 mm: 0.0022 against at most 0.0008. Scaling gives
  0.042–0.170, at least 27 times the largest hatching MAE at the same sigma.
- The blur is linear, so a scaled image blurs to k × the blurred target and its MAE is |1 − k| × the mean of the
  blurred target: within 5 % of |1 − k| × the unblurred mean (discs × 0.8: 0.0419 at 2 mm, 0.0438 at 8 mm; unblurred
  0.0418).
- MAE of a shift is independent of sigma for the gradient (0.0075 per mm: the shifted gradient is the gradient
  offset by a constant) and falls with sigma for images with edges (4 mm shift from sigma 2 to 8 mm: discs
  0.0573 → 0.0446, still life 0.0351 → 0.0175).
- Correlation is 1.0000 for every scaling and for every shift of the gradient: Pearson's r does not change under
  darkness × k or darkness + constant. It separates shifts from hatching only where the image has edges (discs and
  still life: 0.89–0.998 at 2 mm, 0.956–0.9996 at 8 mm, against ≥ 0.9998 for hatching).
- SSIM of the scaled gradient is 0.88201 / 0.97550 / 0.98347 for k = 0.6 / 0.8 / 1.2 at 2 mm (within 0.00003 at 4
  and 8 mm), within 0.0004 of 2k / (1 + k²) = 0.88235 / 0.97561 / 0.98361, the SSIM luminance term of two local means
  in the ratio k. Within each
  base image every shift and every scaling scores below every hatching, by as little as 0.00007 (still life, 0.5 mm
  shift at 8 mm: 0.99992 against 0.99999).

### Dependence on sigma relative to the line spacing

Scores of the same cases at sigma 0.25–8 mm (`table.md` → Sweep).

MAE:

| Base | Variant | 0.25 mm | 0.5 mm | 1 mm | 2 mm | 4 mm | 8 mm |
|---|---|---|---|---|---|---|---|
| gradient | shift 0.5 mm | 0.0037 | 0.0037 | 0.0037 | 0.0038 | 0.0037 | 0.0037 |
| gradient | shift 2 mm | 0.0150 | 0.0150 | 0.0150 | 0.0150 | 0.0150 | 0.0150 |
| gradient | scale 0.8 | 0.0850 | 0.0850 | 0.0850 | 0.0850 | 0.0850 | 0.0850 |
| gradient | hatch 1 mm | 0.0512 | 0.0025 | 0.0011 | 0.0001 | 0.0000 | 0.0000 |
| gradient | hatch 2 mm | 0.1338 | 0.0520 | 0.0015 | 0.0003 | 0.0002 | 0.0002 |
| gradient | hatch 3 mm | 0.1655 | 0.1044 | 0.0203 | 0.0002 | 0.0001 | 0.0001 |
| discs | shift 0.5 mm | 0.0072 | 0.0072 | 0.0072 | 0.0072 | 0.0070 | 0.0057 |
| discs | shift 2 mm | 0.0288 | 0.0288 | 0.0288 | 0.0288 | 0.0279 | 0.0226 |
| discs | scale 0.8 | 0.0418 | 0.0418 | 0.0418 | 0.0419 | 0.0423 | 0.0438 |
| discs | hatch 1 mm | 0.0145 | 0.0014 | 0.0007 | 0.0004 | 0.0004 | 0.0003 |
| discs | hatch 2 mm | 0.0374 | 0.0151 | 0.0014 | 0.0007 | 0.0006 | 0.0005 |
| discs | hatch 3 mm | 0.0460 | 0.0293 | 0.0069 | 0.0012 | 0.0008 | 0.0007 |
| still_life | shift 0.5 mm | 0.0061 | 0.0058 | 0.0053 | 0.0046 | 0.0035 | 0.0022 |
| still_life | shift 2 mm | 0.0231 | 0.0224 | 0.0208 | 0.0181 | 0.0138 | 0.0089 |
| still_life | scale 0.8 | 0.0507 | 0.0507 | 0.0507 | 0.0507 | 0.0507 | 0.0510 |
| still_life | hatch 1 mm | 0.0511 | 0.0026 | 0.0013 | 0.0009 | 0.0007 | 0.0005 |
| still_life | hatch 2 mm | 0.1333 | 0.0524 | 0.0025 | 0.0013 | 0.0010 | 0.0008 |
| still_life | hatch 3 mm | 0.1649 | 0.1039 | 0.0214 | 0.0015 | 0.0008 | 0.0004 |

Correlation and SSIM of the hatching (gradient / discs / still life):

| Variant | Score | 0.25 mm | 0.5 mm | 1 mm | 2 mm |
|---|---|---|---|---|---|
| hatch 1 mm | r | 0.9599 / 0.9941 / 0.9483 | 0.9999 / 0.9999 / 0.9998 | 1.0000 / 1.0000 / 0.9999 | 1.0000 / 1.0000 / 1.0000 |
| hatch 2 mm | r | 0.7962 / 0.9623 / 0.7552 | 0.9587 / 0.9936 / 0.9443 | 0.9999 / 0.9999 / 0.9997 | 1.0000 / 1.0000 / 0.9999 |
| hatch 3 mm | r | 0.7307 / 0.9451 / 0.6816 | 0.8597 / 0.9763 / 0.8237 | 0.9933 / 0.9987 / 0.9889 | 1.0000 / 0.9999 / 0.9998 |
| hatch 1 mm | SSIM | 0.256 / 0.807 / 0.276 | 0.9956 / 0.9980 / 0.9958 | 0.9998 / 0.9998 / 0.9998 | 1.0000 / 1.0000 / 1.0000 |
| hatch 2 mm | SSIM | 0.111 / 0.748 / 0.104 | 0.387 / 0.841 / 0.417 | 0.9983 / 0.9981 / 0.9979 | 1.0000 / 0.9997 / 0.9999 |
| hatch 3 mm | SSIM | 0.138 / 0.750 / 0.101 | 0.252 / 0.803 / 0.245 | 0.862 / 0.962 / 0.878 | 1.0000 / 0.9991 / 0.9998 |

A Gaussian of standard deviation sigma scales a sinusoid of period s by exp(−2π² sigma² / s²): 0.29 at sigma / s =
0.25, 0.11 at 0.33, 0.0072 at 0.5, 1.6e-4 at 0.67.

- Below sigma / s = 0.5 the hatching MAE depends on sigma / spacing: at sigma / s = 0.25 it is 0.051–0.052 for the
  gradient and the still life and 0.015 for the discs, alike for 1 mm spacing at sigma 0.25 mm and 2 mm spacing at
  0.5 mm; for the gradient and the still life that is 2.2–3.5 times the MAE of a 2 mm shift at the same sigma, for
  the discs 0.5 times. At sigma / s = 0.33 (3 mm spacing at sigma 1 mm) the hatching MAE of the gradient and the
  still life (0.020, 0.021) equals that of a 2 mm shift of the still life (0.021), with SSIM 0.86–0.88.
- From sigma / s = 0.5 on, the hatching MAE is at most 0.0026, below the MAE of the 0.5 mm shift of the same base
  image at the same sigma (0.0022–0.0072). At sigma ≥ 2 mm every spacing of 1–3 mm is at sigma / s ≥ 0.67.
- At sigma ≥ 2 mm the hatching MAE (up to 0.0015) exceeds what the line pattern leaves after the blur (attenuated to
  at most 1.6e-4 of its amplitude, less than 1e-4 in darkness): the remaining difference is not the periodic line
  pattern. It is larger on the images with edges than on the gradient (0.0004–0.0015 against 0.0001–0.0003 at
  2 mm).

### Noise control

Two independent images of uniform darkness noise in [0, 1] (seeds 0 and 1, 800 × 800 px), under the normalised blur
of `BlurredTone` and under zero padding without normalisation:

| Sigma | MAE normalised / zero padding | r normalised / zero padding | SSIM normalised / zero padding |
|---|---|---|---|
| 0.25 mm | 0.0460 / 0.0458 | 0.0078 / 0.1500 | 0.37019 / 0.37523 |
| 0.5 mm | 0.0229 / 0.0227 | 0.0157 / 0.5898 | 0.84577 / 0.84955 |
| 1 mm | 0.0115 / 0.0113 | 0.0151 / 0.9184 | 0.98623 / 0.98694 |
| 2 mm | 0.0058 / 0.0056 | 0.0063 / 0.9888 | 0.99897 / 0.99905 |
| 4 mm | 0.0029 / 0.0027 | 0.0529 / 0.9986 | 0.99991 / 0.99992 |
| 8 mm | 0.0013 / 0.0011 | 0.2025 / 0.9999 | 0.99999 / 0.99999 |

- SSIM of two unrelated images with equal mean darkness is 0.9990–0.99999 at sigma 2–8 mm. With a 7 × 7 px window
  (0.875 mm) on images blurred by 16–64 px, SSIM follows the agreement of the local means (the scaled gradients
  above, 2k / (1 + k²)) and does not register the structure at the blur scale.
- The correlation of the two independent images under the normalised blur is 0.006–0.053 at 0.25–4 mm and 0.20 at
  8 mm (one pair of seeds).

### Run time

`BlurredTone((0.002, 0.004, 0.008)).compare` of the 1 mm hatching against the still life, 800 × 800 px, one
process on the 32-thread host (load average 0.35), 10 runs: median 0.462 s (0.460–0.466 s; median 0.464 s in a
second run). Parts (medians): `blur` of one image 0.032 / 0.061 / 0.118 s at 2 / 4 / 8 mm, so the six blurs take
0.42 s; one `structural_similarity` call 0.014 s. Rendering a supersampled base image takes 0.02–0.18 s.

## Normalised overlap and dark detail

`draw_metrics/tone_overlap.py` (`ToneOverlap`, `OverlapScores`) and `draw_metrics/dark_detail.py` (`DarkDetail`,
`DarkScores`) compare relative tone, where the pencil's darkest tone (about 0.7–0.85) and the target's black need not
match:

- `ToneOverlap(sigma_m, low_pct, high_pct, levels).compare(drawn, target, px_per_m)`: the drawing blurred at sigma
  (`BlurredTone.blur`), the target not blurred; each image clipped to its own `low_pct`–`high_pct` percentiles and
  scaled to [0, 1]; soft IoU = Σ min / Σ max of the two (the weighted Jaccard index, equal to the IoU of the dark
  regions integrated over all thresholds) and the binary IoU at each of `levels`. `residual` is target − drawing
  after the normalisation, `share(residual, t)` the shares of pixels with residual ≥ t (tone missing) and ≤ −t (tone
  where the target is light).
- `DarkDetail(fine_sigma, coarse_sigma, mask_sigma, dark_level, erode).compare(drawn, target, px_per_m)`: the band
  G(fine) − G(coarse) of both normalised images (folds, creases, strands; hatch texture is below the fine scale),
  Pearson r and the standard-deviation gain of the drawing's band against the target's inside the dark-area
  interior (target blurred at `mask_sigma` ≥ `dark_level`, eroded by a disk of `erode`) and over the whole image;
  `fill_share` is the share of given strokes whose midpoint lies where the target's band is below a threshold.

Recomputed from the 8-bit replay images of the loop experiments (`runs/sketch/archive/steps/out_pressure/work/`), the
soft IoU at 1 mm and the dark-interior r agree with the values computed on the float drawings to within 0.0006 and
0.002.
