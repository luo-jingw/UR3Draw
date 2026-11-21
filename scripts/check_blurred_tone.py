"""Response of `BlurredTone` to controlled changes of synthetic grey images. Every value is printed and written;
nothing is asserted.

Usage (repository root):
  PYTHONPATH=<repository> .venv/bin/python scripts/check_blurred_tone.py [--out runs/sketch/phase3]

Grid: `PX_PER_MM` = 8 px/mm (0.125 mm/px, the pencil raster resolution) over a `BOX_MM` = 100 mm square (the sketch
planner's drawing box): 800 × 800 px. Image coordinates in mm: x along the columns, y along the rows (down), pixel
(i, j) covering [j, j + 1) × [i, i + 1) / `PX_PER_MM`. Every image is darkness (0 paper, 1 black) and is the mean of
`SUPERSAMPLE` × `SUPERSAMPLE` point samples per pixel.

Base images (`SyntheticScenes`), drawn procedurally:
- gradient: darkness 0.05 + 0.75 x / 100 mm (0.05 at the left edge, 0.80 at the right);
- discs: four discs on paper, radius 12 / 15 / 18 / 21 mm, darkness 0.2 / 0.4 / 0.6 / 0.8;
- still_life: a light wall (0.12) above a table (0.25) from y = 62 mm; a Lambert-shaded sphere, a cylinder-shaded
  upright ellipse (vase) and a shaded flat ellipse (fruit), each with a dark elliptical cast shadow on the table
  (0.68–0.72); the light comes from the upper left. Darkness 0.08–0.77.

Variants of each base image, each compared as `drawn` with the base image as `target`:
- identity: the base image itself;
- shift: the scene drawn shifted by 0.5 / 1 / 2 / 4 mm along +x (evaluated at x − shift, so no content is invented
  at the edge);
- scale: darkness × 0.6 / 0.8 / 1.2, clipped to [0, 1];
- hatch: every pixel's tone t replaced by straight parallel-line hatching of the same local mean darkness
  (`ParallelHatching`), line spacing 1 / 2 / 3 mm.

Hatching (`ParallelHatching`): lines of darkness `LINE_DARKNESS` = 0.6 along `HATCH_ANGLES_DEG` (45° and 135° from
the x axis, crossing at 90°), centres every `spacing` mm across the line, the first line through the image origin.
Where t ≤ 0.6 · `ONE_LAYER_MAX_COVERAGE` = 0.36 one layer (45°) is drawn, above it two crossing layers. A point
covered by k lines has darkness 1 − (1 − 0.6)^k (transmittances multiply). Each layer covers the fraction c of the
spacing across the line (line width c · spacing), with c chosen so the mean darkness 1 − (1 − 0.6 c)^n of n
independent layers equals t: c = t / 0.6 (n = 1), c = (1 − √(1 − t)) / 0.6 (n = 2). A tone above 0.84 needs c > 1
and is clipped (none of the base images has one). The line width is c · spacing: 0.6 mm at t = 0.36 and spacing
1 mm. The tone t of a pixel is the base image's value at that pixel; the pattern is point-sampled as above.

Noise control (`NoiseControl`): two independent images of uniform darkness noise in [0, 1] (seeds `NOISE_SEEDS`),
compared by `BlurredTone`, and compared again after a Gaussian blur with zeros beyond the edge (`gaussian_filter`
mode "constant", not normalised), the boundary convention `BlurredTone` does not use.

Every case is scored at `SWEEP_SIGMAS_MM` (0.25–8 mm). The tables show `SIGMAS_MM` (2, 4, 8 mm) for every case and
the whole sweep for `SWEEP_VARIANTS` and the noise control. Run time: `BlurredTone(SIGMAS_MM).compare` on
800 × 800 px, `TIMING_REPEATS` runs, and its parts.

Outputs under --out: `scores.json` (every case at every sweep sigma, means, hatching statistics, noise control,
timing), `table.md` (the tables printed), `panel_<base>.png` (columns: base, hatch 1 / 2 / 3 mm, shift 2 mm,
scale 0.8; rows: the whole image reduced 4× by box averaging, a 25 mm crop at full resolution, the image blurred at
2 mm and at 8 mm, reduced 4×).
"""

import argparse
import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity

from draw_metrics.blurred_tone import BlurredScores, BlurredTone

PX_PER_MM: float = 8.0
PX_PER_M: float = PX_PER_MM * 1000.0
BOX_MM: float = 100.0
SIZE_PX: int = int(round(BOX_MM * PX_PER_MM))
SUPERSAMPLE: int = 4                                    # point samples per pixel side
SIGMAS_MM: tuple[float, ...] = (2.0, 4.0, 8.0)
SWEEP_SIGMAS_MM: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SHIFTS_MM: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
SCALES: tuple[float, ...] = (0.6, 0.8, 1.2)
HATCH_SPACINGS_MM: tuple[float, ...] = (1.0, 2.0, 3.0)
LINE_DARKNESS: float = 0.6
ONE_LAYER_MAX_COVERAGE: float = 0.6                     # one layer up to tone 0.6 * 0.6 = 0.36
HATCH_ANGLES_DEG: tuple[float, ...] = (45.0, 135.0)     # line directions from the x axis, first layer first
SWEEP_VARIANTS: tuple[str, ...] = ("hatch 1 mm", "hatch 2 mm", "hatch 3 mm", "shift 0.5 mm", "shift 2 mm",
                                   "scale 0.8")
PANEL_VARIANTS: tuple[str, ...] = ("identity", "hatch 1 mm", "hatch 2 mm", "hatch 3 mm", "shift 2 mm", "scale 0.8")
PANEL_REDUCE: int = 4
CROP_MM: float = 25.0
CROP_ORIGINS_MM: dict[str, tuple[float, float]] = {    # (x, y) of the crop's top-left corner
    "gradient": (60.0, 40.0),
    "discs": (30.0, 62.0),
    "still_life": (38.0, 50.0),
}
PANEL_SIGMAS_MM: tuple[float, ...] = (2.0, 8.0)
TIMING_REPEATS: int = 10
NOISE_SEEDS: tuple[int, int] = (0, 1)
LABEL_PX: int = 18
GAP_PX: int = 6


class SyntheticScenes:
    """Procedural darkness functions of image mm coordinates, rendered on the 800 × 800 px grid."""

    NAMES: tuple[str, ...] = ("gradient", "discs", "still_life")
    LIGHT: np.ndarray = np.array([-0.5, -0.6, 0.62]) / np.linalg.norm([-0.5, -0.6, 0.62])  # x, y (down), z (out)

    def render(self, name: str, shift_mm: float) -> np.ndarray:
        """(H, W) float64 darkness of scene `name` moved by shift_mm along +x."""
        scene = self._scene(name)
        offsets = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE
        centres = np.arange(SIZE_PX, dtype=np.float64)
        total = np.zeros((SIZE_PX, SIZE_PX))
        for oy in offsets:
            for ox in offsets:
                x = (centres[None, :] + ox) / PX_PER_MM - shift_mm
                y = (centres[:, None] + oy) / PX_PER_MM
                total += scene(np.broadcast_to(x, total.shape), np.broadcast_to(y, total.shape))
        return total / SUPERSAMPLE ** 2

    def _scene(self, name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        if name == "gradient":
            return SyntheticScenes.gradient
        if name == "discs":
            return SyntheticScenes.discs
        if name == "still_life":
            return SyntheticScenes.still_life
        raise ValueError(f"unknown scene {name}")

    @staticmethod
    def gradient(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.05 + 0.75 * x / BOX_MM + 0.0 * y

    @staticmethod
    def discs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        for cx, cy, radius, darkness in ((25.0, 25.0, 12.0, 0.2), (75.0, 25.0, 15.0, 0.4), (25.0, 75.0, 18.0, 0.6),
                                         (75.0, 75.0, 21.0, 0.8)):
            out[(x - cx) ** 2 + (y - cy) ** 2 < radius ** 2] = darkness
        return out

    @staticmethod
    def still_life(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.where(y < 62.0, 0.12, 0.25)
        for cx, cy, ax, ay, darkness in ((49.0, 71.0, 20.0, 5.0, 0.72), (85.0, 66.5, 15.0, 4.0, 0.70),
                                         (31.0, 85.5, 11.0, 3.0, 0.68)):          # cast shadows
            out = np.where(SyntheticScenes._inside(x, y, cx, cy, ax, ay), darkness, out)
        light = SyntheticScenes.LIGHT
        # sphere: centre (34, 52) mm, radius 17 mm, Lambert shading
        nx, ny = (x - 34.0) / 17.0, (y - 52.0) / 17.0
        r2 = nx * nx + ny * ny
        lambert = np.clip(nx * light[0] + ny * light[1] + np.sqrt(np.clip(1.0 - r2, 0.0, 1.0)) * light[2], 0.0, 1.0)
        out = np.where(r2 < 1.0, 0.08 + 0.62 * (1.0 - lambert), out)
        # vase: upright ellipse centre (72, 41) mm, semi-axes 12 × 24 mm, shaded as a vertical cylinder
        u = (x - 72.0) / 12.0
        cylinder = np.clip(u * light[0] + np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0)) * light[2], 0.0, 1.0)
        out = np.where(SyntheticScenes._inside(x, y, 72.0, 41.0, 12.0, 24.0), 0.15 + 0.62 * (1.0 - cylinder), out)
        # fruit: flat ellipse centre (22, 83) mm, semi-axes 9 × 7 mm, Lambert shading of the ellipsoid
        fx, fy = (x - 22.0) / 9.0, (y - 83.0) / 7.0
        f2 = fx * fx + fy * fy
        fruit = np.clip(fx * light[0] + fy * light[1] + np.sqrt(np.clip(1.0 - f2, 0.0, 1.0)) * light[2], 0.0, 1.0)
        return np.where(f2 < 1.0, 0.30 + 0.45 * (1.0 - fruit), out)

    @staticmethod
    def _inside(x: np.ndarray, y: np.ndarray, cx: float, cy: float, ax: float, ay: float) -> np.ndarray:
        return ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 < 1.0


@dataclass(frozen=True)
class HatchStats:
    spacing_mm: float
    one_layer_fraction: float       # pixels with one layer (0 < t <= 0.36)
    two_layer_fraction: float       # pixels with two crossing layers
    clipped_fraction: float         # pixels whose tone needs coverage above 1
    max_line_width_mm: float        # largest c * spacing over the pixels


class ParallelHatching:
    """Hatching of equal local mean darkness: see the module docstring."""

    def __init__(self, spacing_mm: float) -> None:
        self.spacing_mm = spacing_mm

    @staticmethod
    def layers(tone: np.ndarray) -> np.ndarray:
        """(H, W) int: 0 on paper, 1 for 0 < t <= 0.36, 2 above."""
        return np.where(tone <= 0.0, 0, np.where(tone <= LINE_DARKNESS * ONE_LAYER_MAX_COVERAGE, 1, 2))

    @staticmethod
    def coverage(tone: np.ndarray) -> np.ndarray:
        """(H, W) unclipped coverage c per layer: 1 - (1 - 0.6 c)^n = t."""
        n = ParallelHatching.layers(tone)
        two = (1.0 - np.sqrt(np.clip(1.0 - tone, 0.0, 1.0))) / LINE_DARKNESS
        return np.where(n == 2, two, tone / LINE_DARKNESS)

    def render(self, tone: np.ndarray) -> np.ndarray:
        """(H, W) float64 darkness of the hatching that replaces `tone`."""
        n = ParallelHatching.layers(tone)
        half = 0.5 * np.clip(ParallelHatching.coverage(tone), 0.0, 1.0)   # half-width / spacing
        offsets = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE
        centres = np.arange(tone.shape[0], dtype=np.float64)
        total = np.zeros(tone.shape)
        for oy in offsets:
            for ox in offsets:
                x = (centres[None, :] + ox) / PX_PER_MM
                y = (centres[:, None] + oy) / PX_PER_MM
                transmit = np.ones(tone.shape)
                for k, angle in enumerate(HATCH_ANGLES_DEG):
                    normal = np.deg2rad(angle + 90.0)
                    phase = np.mod((x * np.cos(normal) + y * np.sin(normal)) / self.spacing_mm, 1.0)
                    on = (np.minimum(phase, 1.0 - phase) < half) & (n > k)
                    transmit *= np.where(on, 1.0 - LINE_DARKNESS, 1.0)
                total += 1.0 - transmit
        return total / SUPERSAMPLE ** 2

    def stats(self, tone: np.ndarray) -> HatchStats:
        n = ParallelHatching.layers(tone)
        c = ParallelHatching.coverage(tone)
        return HatchStats(spacing_mm=self.spacing_mm, one_layer_fraction=float(np.mean(n == 1)),
                          two_layer_fraction=float(np.mean(n == 2)), clipped_fraction=float(np.mean(c > 1.0)),
                          max_line_width_mm=float(np.max(np.clip(c, 0.0, 1.0)) * self.spacing_mm))


@dataclass(frozen=True)
class NoiseRow:
    convention: str                 # "normalised" (BlurredTone) or "zero padding"
    sigma_mm: float
    mae: float
    correlation: float
    ssim: float


class NoiseControl:
    """Independent uniform-noise images under both boundary conventions: see the module docstring."""

    def __init__(self) -> None:
        self.a = np.random.default_rng(NOISE_SEEDS[0]).random((SIZE_PX, SIZE_PX))
        self.b = np.random.default_rng(NOISE_SEEDS[1]).random((SIZE_PX, SIZE_PX))

    def rows(self, metric: BlurredTone) -> list[NoiseRow]:
        out = [NoiseRow("normalised", s.sigma_m * 1000.0, s.mae, s.correlation, s.ssim)
               for s in metric.compare(self.a, self.b, PX_PER_M).scales]
        for sigma_mm in SWEEP_SIGMAS_MM:
            sigma_px = sigma_mm * PX_PER_MM
            blurred_a = gaussian_filter(self.a, sigma_px, mode="constant", cval=0.0, truncate=4.0)
            blurred_b = gaussian_filter(self.b, sigma_px, mode="constant", cval=0.0, truncate=4.0)
            out.append(NoiseRow("zero padding", sigma_mm, float(np.mean(np.abs(blurred_a - blurred_b))),
                                float(np.corrcoef(blurred_a.ravel(), blurred_b.ravel())[0, 1]),
                                float(structural_similarity(blurred_a, blurred_b, data_range=1.0))))
        return out


@dataclass(frozen=True)
class CaseRecord:
    base: str
    variant: str
    mean_target: float              # mean darkness of the base image
    mean_drawn: float               # mean darkness of the variant
    scores: BlurredScores           # at SWEEP_SIGMAS_MM


@dataclass(frozen=True)
class Timing:
    repeats: int
    compare_s: tuple[float, ...]            # BlurredTone(SIGMAS_MM).compare, per run
    blur_s: tuple[tuple[float, float], ...]  # (sigma mm, median s) of BlurredTone.blur of one image
    ssim_s: float                            # median s of one structural_similarity call on 800 x 800 px
    render_s: tuple[tuple[str, float], ...]  # (base, s) to render each base image


class PanelSheet:
    """Inspection panel of one base image: columns PANEL_VARIANTS, rows whole / crop / blurred."""

    def __init__(self, metric: BlurredTone) -> None:
        self.metric = metric
        self.font = ImageFont.load_default(size=13)

    def save(self, base: str, images: dict[str, np.ndarray], path: Path) -> None:
        tile = SIZE_PX // PANEL_REDUCE
        rows = ["whole", f"crop {CROP_MM:g} mm"] + [f"blur {s:g} mm" for s in PANEL_SIGMAS_MM]
        left = 90
        width = left + len(PANEL_VARIANTS) * (tile + GAP_PX)
        height = LABEL_PX + len(rows) * (tile + GAP_PX)
        sheet = Image.new("L", (width, height), 255)
        draw = ImageDraw.Draw(sheet)
        x0, y0 = CROP_ORIGINS_MM[base]
        crop_px = int(round(CROP_MM * PX_PER_MM))
        r0, c0 = int(round(y0 * PX_PER_MM)), int(round(x0 * PX_PER_MM))
        for col, variant in enumerate(PANEL_VARIANTS):
            image = images[variant]
            tiles = [PanelSheet._reduced(image),
                     PanelSheet._grey(image[r0:r0 + crop_px, c0:c0 + crop_px]).resize((tile, tile), Image.NEAREST)]
            tiles += [PanelSheet._reduced(self.metric.blur(image, s / 1000.0, PX_PER_M)) for s in PANEL_SIGMAS_MM]
            x = left + col * (tile + GAP_PX)
            draw.text((x + 2, 2), variant, fill=0, font=self.font)
            for row, picture in enumerate(tiles):
                y = LABEL_PX + row * (tile + GAP_PX)
                sheet.paste(picture, (x, y))
                draw.rectangle((x - 1, y - 1, x + tile, y + tile), outline=160)
        for row, label in enumerate(rows):
            draw.text((4, LABEL_PX + row * (tile + GAP_PX) + tile // 2 - 7), label, fill=0, font=self.font)
        sheet.save(path)

    @staticmethod
    def _grey(darkness: np.ndarray) -> Image.Image:
        return Image.fromarray(np.round(255.0 * (1.0 - np.clip(darkness, 0.0, 1.0))).astype(np.uint8))

    @staticmethod
    def _reduced(darkness: np.ndarray) -> Image.Image:
        h, w = darkness.shape
        mean = darkness.reshape(h // PANEL_REDUCE, PANEL_REDUCE, w // PANEL_REDUCE, PANEL_REDUCE).mean(axis=(1, 3))
        return PanelSheet._grey(mean)


def variants(scenes: SyntheticScenes, name: str, base: np.ndarray) -> dict[str, np.ndarray]:
    out = {"identity": base}
    for shift in SHIFTS_MM:
        out[f"shift {shift:g} mm"] = scenes.render(name, shift)
    for scale in SCALES:
        out[f"scale {scale:g}"] = np.clip(base * scale, 0.0, 1.0)
    for spacing in HATCH_SPACINGS_MM:
        out[f"hatch {spacing:g} mm"] = ParallelHatching(spacing).render(base)
    return out


def scale_at(scores: BlurredScores, sigma_mm: float) -> tuple[float, float, float]:
    for s in scores.scales:
        if abs(s.sigma_m * 1000.0 - sigma_mm) < 1e-9:
            return s.mae, s.correlation, s.ssim
    raise ValueError(f"no scores at sigma {sigma_mm} mm")


def main_table(records: list[CaseRecord]) -> str:
    head = "| Base | Variant | mean drawn − target |"
    rule = "|---|---|---|"
    for sigma in SIGMAS_MM:
        head += f" MAE {sigma:g} | r {sigma:g} | SSIM {sigma:g} |"
        rule += "---|---|---|"
    lines = [head, rule]
    for r in records:
        line = f"| {r.base} | {r.variant} | {r.mean_drawn - r.mean_target:+.4f} |"
        for sigma in SIGMAS_MM:
            mae, corr, ssim = scale_at(r.scores, sigma)
            line += f" {mae:.4f} | {corr:.4f} | {ssim:.5f} |"
        lines.append(line)
    return "\n".join(lines)


def sweep_table(records: list[CaseRecord], quantity: int, label: str, digits: int) -> str:
    head = "| Base | Variant | " + " | ".join(f"{label} {s:g} mm" for s in SWEEP_SIGMAS_MM) + " |"
    rule = "|---|---|" + "---|" * len(SWEEP_SIGMAS_MM)
    lines = [head, rule]
    for r in records:
        if r.variant not in SWEEP_VARIANTS:
            continue
        values = [scale_at(r.scores, s)[quantity] for s in SWEEP_SIGMAS_MM]
        lines.append(f"| {r.base} | {r.variant} | " + " | ".join(f"{v:.{digits}f}" for v in values) + " |")
    return "\n".join(lines)


def noise_table(rows: list[NoiseRow]) -> str:
    lines = ["| Convention | sigma | MAE | r | SSIM |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.convention} | {r.sigma_mm:g} mm | {r.mae:.4f} | {r.correlation:.4f} | {r.ssim:.5f} |")
    return "\n".join(lines)


def attenuation_table() -> str:
    """exp(-2 pi^2 sigma^2 / s^2): the factor by which the Gaussian blur scales a sinusoid of period s."""
    head = "| Spacing | " + " | ".join(f"{s:g} mm" for s in SWEEP_SIGMAS_MM) + " |"
    lines = [head, "|---|" + "---|" * len(SWEEP_SIGMAS_MM)]
    for spacing in HATCH_SPACINGS_MM:
        values = [np.exp(-2.0 * np.pi ** 2 * sigma ** 2 / spacing ** 2) for sigma in SWEEP_SIGMAS_MM]
        lines.append(f"| {spacing:g} mm | " + " | ".join(f"{v:.2e}" for v in values) + " |")
    return "\n".join(lines)


def measure_time(metric: BlurredTone, drawn: np.ndarray, target: np.ndarray,
                 render_s: tuple[tuple[str, float], ...]) -> Timing:
    compare_s = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        metric.compare(drawn, target, PX_PER_M)
        compare_s.append(time.perf_counter() - start)
    blur_s = []
    for sigma in SIGMAS_MM:
        runs = []
        for _ in range(TIMING_REPEATS):
            start = time.perf_counter()
            BlurredTone.blur(drawn, sigma / 1000.0, PX_PER_M)
            runs.append(time.perf_counter() - start)
        blur_s.append((sigma, float(np.median(runs))))
    blurred_a = BlurredTone.blur(drawn, SIGMAS_MM[0] / 1000.0, PX_PER_M)
    blurred_b = BlurredTone.blur(target, SIGMAS_MM[0] / 1000.0, PX_PER_M)
    ssim_runs = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        structural_similarity(blurred_a, blurred_b, data_range=1.0)
        ssim_runs.append(time.perf_counter() - start)
    return Timing(repeats=TIMING_REPEATS, compare_s=tuple(compare_s), blur_s=tuple(blur_s),
                  ssim_s=float(np.median(ssim_runs)), render_s=render_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("runs/sketch/phase3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scenes = SyntheticScenes()
    sweep = BlurredTone(tuple(s / 1000.0 for s in SWEEP_SIGMAS_MM))
    panels = PanelSheet(sweep)
    records: list[CaseRecord] = []
    hatch_stats: dict[str, list[HatchStats]] = {}
    render_s: dict[str, float] = {}
    bases: dict[str, np.ndarray] = {}
    for name in SyntheticScenes.NAMES:
        start = time.perf_counter()
        base = scenes.render(name, 0.0)
        render_s[name] = time.perf_counter() - start
        bases[name] = base
        print(f"{name}: shape {base.shape}, dtype {base.dtype}, darkness {base.min():.4f}..{base.max():.4f}, "
              f"mean {base.mean():.4f}, render {render_s[name]:.2f} s")
        images = variants(scenes, name, base)
        hatch_stats[name] = [ParallelHatching(s).stats(base) for s in HATCH_SPACINGS_MM]
        for variant, image in images.items():
            records.append(CaseRecord(base=name, variant=variant, mean_target=float(base.mean()),
                                      mean_drawn=float(image.mean()), scores=sweep.compare(image, base, PX_PER_M)))
        panels.save(name, images, args.out / f"panel_{name}.png")

    noise_rows = NoiseControl().rows(sweep)
    metric = BlurredTone(tuple(s / 1000.0 for s in SIGMAS_MM))
    hatched = ParallelHatching(HATCH_SPACINGS_MM[0]).render(bases["still_life"])
    timing = measure_time(metric, hatched, bases["still_life"], tuple(render_s.items()))

    stats_lines = ["| Base | Spacing | one layer | two layers | clipped | max line width |",
                   "|---|---|---|---|---|---|"]
    for name, stats in hatch_stats.items():
        for s in stats:
            stats_lines.append(f"| {name} | {s.spacing_mm:g} mm | {s.one_layer_fraction:.3f} | "
                               f"{s.two_layer_fraction:.3f} | {s.clipped_fraction:.3f} | "
                               f"{s.max_line_width_mm:.2f} mm |")
    compare_s = np.array(timing.compare_s)
    timing_lines = [
        f"compare at sigmas {', '.join(f'{s:g}' for s in SIGMAS_MM)} mm on {SIZE_PX} x {SIZE_PX} px, "
        f"{timing.repeats} runs: median {np.median(compare_s):.3f} s, min {compare_s.min():.3f} s, "
        f"max {compare_s.max():.3f} s",
        "blur of one image (median): " + ", ".join(f"{s:g} mm {t:.3f} s" for s, t in timing.blur_s),
        f"structural_similarity of one pair (median): {timing.ssim_s:.4f} s",
        "render of a base image: " + ", ".join(f"{k} {v:.2f} s" for k, v in timing.render_s),
    ]
    text = "\n\n".join([
        "## Scores (drawn = variant, target = base)", main_table(records),
        "## Hatching", "\n".join(stats_lines),
        "## Sweep: MAE", sweep_table(records, 0, "MAE", 4),
        "## Sweep: correlation", sweep_table(records, 1, "r", 4),
        "## Sweep: SSIM", sweep_table(records, 2, "SSIM", 5),
        "## Noise control", noise_table(noise_rows),
        "## Gaussian attenuation of a sinusoid of period = spacing", attenuation_table(),
        "## Run time", "\n".join(timing_lines),
    ])
    print(text)
    (args.out / "table.md").write_text(text + "\n")
    summary = {
        "grid": {"px_per_mm": PX_PER_MM, "size_px": SIZE_PX, "box_mm": BOX_MM, "supersample": SUPERSAMPLE},
        "sigmas_mm": list(SIGMAS_MM), "sweep_sigmas_mm": list(SWEEP_SIGMAS_MM),
        "hatching": {"line_darkness": LINE_DARKNESS, "one_layer_max_coverage": ONE_LAYER_MAX_COVERAGE,
                     "angles_deg": list(HATCH_ANGLES_DEG),
                     "stats": {k: [dataclasses.asdict(s) for s in v] for k, v in hatch_stats.items()}},
        "cases": [dataclasses.asdict(r) for r in records],
        "noise_control": [dataclasses.asdict(r) for r in noise_rows],
        "timing": dataclasses.asdict(timing),
    }
    (args.out / "scores.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
