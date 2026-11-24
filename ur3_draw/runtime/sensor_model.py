"""Sensor model of the top camera (`cam_high`, the D435i colour camera): turns an ideal render into the image the
real camera would deliver (`docs/paper_view.md` → Sensor model; references `docs/real_references.md` → Camera).

Image coordinates as `PaperView`: (x, y) px, origin at the image's top-left corner, pixel (row r, column c) centred at
(c + 0.5, r + 0.5). Intensities are in DN (0-255).

`SensorSettings` (`configs/sensor.json`, `SensorSettings.load`): the camera mode the model applies to (`height`,
`width`, vertical field of view `fovy_deg`) and one block per effect, each switched by its own `on`:
- `distortion` (`DistortionSettings`): radial lens distortion, Brown model with one coefficient `k1` in normalised
  coordinates (`LensModel`);
- `blur` (`BlurSettings`): Gaussian optical blur of standard deviation `sigma_px` per channel
  (`scipy.ndimage.gaussian_filter`, mode "nearest", truncated at 4 sigma);
- `shading` (`ShadingSettings`): a fixed multiplicative field, a planar gradient times a radial falloff,
  S(x, y) = (1 + `gradient_x` u + `gradient_y` v) (1 - `falloff` rho^2), with u = (x - W/2) / (W/2),
  v = (y - H/2) / (H/2) and rho the distance from the image centre over the half diagonal (1 at the corners);
  S = 1 at the image centre;
- `tone` (`ToneSettings`): a linear gain `paper_white_dn` / `render_white_dn` on every channel, which maps the
  render's blank paper (grey `render_white_dn`) to `paper_white_dn`;
- `noise` (`NoiseSettings`): Gaussian noise of standard deviation `sigma_dn`, independent per pixel and channel.

`SensorModel(settings, seed).apply(image)` -> (H, W, 3) uint8 from an (H, W, 3) uint8 render of the settings' size:
in DN as float64, the effects that are on in the order distortion, blur, shading, tone, noise, then quantisation to
uint8 (round to nearest, clipped to 0-255; always, as the output is uint8). The distortion resamples the render
bilinearly (`map_coordinates`, order 1, nearest beyond the image border) at the ideal position of each output pixel.
The noise of the k-th image (k = 0, 1, ... in the order of `apply` calls) is drawn from
`np.random.default_rng([seed, k])`, so a sequence of images is reproducible from the seed. With every effect off,
`apply` returns the render unchanged.

`LensModel(k1, fovy_deg, size)`: focal length f = H / 2 / tan(fovy / 2) px, square pixels, principal point at the
image centre (W/2, H/2). An ideal point at normalised coordinates p = ((x - W/2) / f, (y - H/2) / f) appears at
p (1 + k1 |p|^2) (`distort`); `undistort` inverts it by fixed-point iteration. k1 < 0 is barrel distortion.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

SENSOR_KEYS: frozenset[str] = frozenset({"height", "width", "fovy_deg", "distortion", "blur", "shading", "tone", "noise"})
BLUR_TRUNCATE: float = 4.0  # Gaussian kernel radius in sigmas
UNDISTORT_TOL: float = 1e-12  # normalised units, largest change of the last fixed-point iteration
UNDISTORT_ITERATIONS: int = 100


@dataclass(frozen=True)
class DistortionSettings:
    on: bool
    k1: float  # Brown radial coefficient in normalised coordinates; < 0 barrel


@dataclass(frozen=True)
class BlurSettings:
    on: bool
    sigma_px: float  # Gaussian standard deviation, px


@dataclass(frozen=True)
class ShadingSettings:
    on: bool
    gradient_x: float  # relative change from the image centre to the right edge
    gradient_y: float  # relative change from the image centre to the bottom edge
    falloff: float  # relative loss at the image corners


@dataclass(frozen=True)
class ToneSettings:
    on: bool
    render_white_dn: float  # grey of the render's blank paper, DN
    paper_white_dn: float  # DN the blank paper is mapped to


@dataclass(frozen=True)
class NoiseSettings:
    on: bool
    sigma_dn: float  # standard deviation per pixel and channel, DN


@dataclass(frozen=True)
class SensorSettings:
    height: int  # px of the camera mode the model applies to
    width: int
    fovy_deg: float  # vertical field of view of the camera
    distortion: DistortionSettings
    blur: BlurSettings
    shading: ShadingSettings
    tone: ToneSettings
    noise: NoiseSettings

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0 or not 0.0 < self.fovy_deg < 180.0:
            raise ValueError(f"size {self.width} x {self.height}, fovy {self.fovy_deg}: expected positive, (0, 180)")
        if self.blur.sigma_px <= 0.0 or self.noise.sigma_dn < 0.0:
            raise ValueError("blur sigma_px must be positive and noise sigma_dn non-negative")
        if self.tone.render_white_dn <= 0.0 or self.tone.paper_white_dn <= 0.0:
            raise ValueError("tone render_white_dn and paper_white_dn must be positive")
        if not 0.0 <= self.shading.falloff < 1.0 or abs(self.shading.gradient_x) + abs(self.shading.gradient_y) >= 1.0:
            raise ValueError("shading falloff must be in [0, 1) and |gradient_x| + |gradient_y| below 1")

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) px."""
        return (self.height, self.width)

    @staticmethod
    def load(path: Path) -> "SensorSettings":
        raw = json.loads(path.read_text())
        if set(raw) != SENSOR_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(SENSOR_KEYS)}")
        d, b, s, t, n = raw["distortion"], raw["blur"], raw["shading"], raw["tone"], raw["noise"]
        return SensorSettings(
            height=int(raw["height"]), width=int(raw["width"]), fovy_deg=float(raw["fovy_deg"]),
            distortion=DistortionSettings(on=bool(d["on"]), k1=float(d["k1"])),
            blur=BlurSettings(on=bool(b["on"]), sigma_px=float(b["sigma_px"])),
            shading=ShadingSettings(on=bool(s["on"]), gradient_x=float(s["gradient_x"]),
                                    gradient_y=float(s["gradient_y"]), falloff=float(s["falloff"])),
            tone=ToneSettings(on=bool(t["on"]), render_white_dn=float(t["render_white_dn"]),
                              paper_white_dn=float(t["paper_white_dn"])),
            noise=NoiseSettings(on=bool(n["on"]), sigma_dn=float(n["sigma_dn"])))


class LensModel:
    """Radial distortion of the camera (module docstring)."""

    def __init__(self, k1: float, fovy_deg: float, size: tuple[int, int]) -> None:
        self.k1 = float(k1)
        self.height, self.width = int(size[0]), int(size[1])
        self.focal = 0.5 * self.height / np.tan(0.5 * np.radians(fovy_deg))
        self.centre = np.array([0.5 * self.width, 0.5 * self.height])

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) ideal image (x, y) px -> (N, 2) where the lens shows them."""
        p = (np.asarray(xy, dtype=float) - self.centre) / self.focal
        return self.centre + self.focal * p * (1.0 + self.k1 * np.sum(p * p, axis=1, keepdims=True))

    def undistort(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) image (x, y) px as the lens shows them -> (N, 2) ideal positions."""
        q = (np.asarray(xy, dtype=float) - self.centre) / self.focal
        p = q.copy()
        for _ in range(UNDISTORT_ITERATIONS):
            nxt = q / (1.0 + self.k1 * np.sum(p * p, axis=1, keepdims=True))
            change = float(np.max(np.abs(nxt - p))) if len(p) else 0.0
            p = nxt
            if change <= UNDISTORT_TOL:
                return self.centre + self.focal * p
        raise ValueError(f"undistortion with k1 {self.k1} did not converge in {UNDISTORT_ITERATIONS} iterations")

    def source_coordinates(self) -> np.ndarray:
        """(2, H, W) (row, column) array coordinates of the ideal image read at each output pixel."""
        y, x = np.mgrid[0:self.height, 0:self.width] + 0.5
        ideal = self.undistort(np.column_stack([x.reshape(-1), y.reshape(-1)]))
        return np.stack([ideal[:, 1].reshape(self.height, self.width) - 0.5,
                         ideal[:, 0].reshape(self.height, self.width) - 0.5])


class SensorModel:
    """The sensor of one camera mode, its noise seed and image count (module docstring)."""

    def __init__(self, settings: SensorSettings, seed: int) -> None:
        self.settings = settings
        self.seed = int(seed)
        self.lens = LensModel(settings.distortion.k1, settings.fovy_deg, settings.size)
        self._images = 0
        self._source = self.lens.source_coordinates() if settings.distortion.on else None
        self._shading = SensorModel.shading_field(settings) if settings.shading.on else None

    @staticmethod
    def shading_field(settings: SensorSettings) -> np.ndarray:
        """(H, W) float64 multiplicative field S (module docstring)."""
        height, width = settings.size
        s = settings.shading
        y, x = np.mgrid[0:height, 0:width] + 0.5
        u = (x - 0.5 * width) / (0.5 * width)
        v = (y - 0.5 * height) / (0.5 * height)
        rho2 = ((x - 0.5 * width) ** 2 + (y - 0.5 * height) ** 2) / (0.25 * (width ** 2 + height ** 2))
        return (1.0 + s.gradient_x * u + s.gradient_y * v) * (1.0 - s.falloff * rho2)

    def images(self) -> int:
        """Images applied so far."""
        return self._images

    def apply(self, image: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 render -> (H, W, 3) uint8 sensor image (module docstring)."""
        settings = self.settings
        if image.shape != (*settings.size, 3) or image.dtype != np.uint8:
            raise ValueError(f"image {image.shape} {image.dtype}, expected {(*settings.size, 3)} uint8")
        index = self._images
        self._images += 1
        out = image.astype(np.float64)
        if self._source is not None:
            out = np.stack([map_coordinates(out[:, :, c], self._source, order=1, mode="nearest")
                            for c in range(3)], axis=-1)
        if settings.blur.on:
            sigma = settings.blur.sigma_px
            out = gaussian_filter(out, sigma=(sigma, sigma, 0.0), mode="nearest", truncate=BLUR_TRUNCATE)
        if self._shading is not None:
            out = out * self._shading[:, :, None]
        if settings.tone.on:
            out = out * (settings.tone.paper_white_dn / settings.tone.render_white_dn)
        if settings.noise.on:
            out = out + np.random.default_rng([self.seed, index]).normal(0.0, settings.noise.sigma_dn, out.shape)
        return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
