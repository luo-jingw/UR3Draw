"""Stroke optimiser: a sketch's hatch strokes moved along and across their lines and given their own pencil forces so
that the multi-scale blurred darkness error against the target is as small as the stroke budget allows.

`StrokeOptimizer(settings, pencil).optimize(strokes, target, placement)` -> `OptimizedStrokes`. The strokes keep
their number, order, kinds and layers. Contours stay as they are (drawn with the row builder's force,
`settings.builder_force`). Every hatch stroke is one straight segment (2 points) and stays one with its planned
direction: in the frame of its planned midpoint m, unit direction e (start to end) and normal n (e turned by +90
degrees), its start is m + c n + a0 e and its end m + c n + a1 e, and a0, a1, c and its force F are the free
parameters (a0 = -l/2, a1 = l/2, c = 0 and F the stroke's force or `builder_force` at the start), subject to F in
[`min_force`, `max_force`], both ends inside the drawing box and a1 - a0 >= `min_length`.

Objective J = L + R over the drawing box (the placement's square), on a working grid of `grid_px_per_m` (n =
round(size * grid_px_per_m) pixels per side, pitch h = size / n, pixel (i, j) centred at painter top-left +
((i + 0.5) h, (j + 0.5) h), rows along painter +x).

Loss L = sum_sigma w_sigma * mean((B_sigma D - B_sigma T)^2):
- B_sigma is the edge-normalised Gaussian blur of `BlurredTone` (standard deviation sigma m; zeros beyond the box,
  truncated at `TRUNCATE_SIGMAS`, divided by the same blur of ones), the mean is over the n * n pixels and w_sigma are
  `weights`.
- T is the target darkness at the working pixel centres: bilinear between the target's pixel centres, nearest beyond
  the outer ones (the target's longer side spans the box, as in `Hatching`).
- D = `max_darkness` * (1 - exp(-G / `saturation_graphite`)) at each working pixel centre, G the sum of the strokes'
  graphite there in units per pencil raster pixel (`GraphiteCanvas`, `paper_px_per_m`), additive over strokes.
- Soft line: `GraphiteCanvas` spreads each deposit wear * F * slide evenly over the disc of radius `tip_radius`; the
  optimiser replaces the disc by an isotropic Gaussian of the disc's per-axis standard deviation s = `tip_radius` / 2
  (`LINE_SIGMA_PER_TIP_RADIUS`) and sweeps it along the segment, so a segment of length l gives at x
      g(x) = wear * F / paper_px_per_m^2 * N(u; s) * (Phi(t / s) - Phi((t - l) / s)),
  t and u the coordinates of x along and across the segment from its start, N the zero-mean normal density, Phi the
  standard normal distribution function. g integrates to the deposit wear * F * l of the disc model and is smooth in
  the segment's ends and F. Graphite beyond `REACH_SIGMAS` * s from a segment is not rendered. Contour polylines are
  rendered segment by segment in the same way, once, at `builder_force`. The plunge and rise of a stroke (stationary
  deposits at its ends) are not modelled.

Spacing penalty R (hatch lines of one layer keep the minimum gap): each hatch stroke has the soft mask
m(x) = exp(-u^2 / (2 r^2)) * (Phi(t / r) - Phi((t - l) / r)), r = `min_gap` / (2 sqrt(`GAP_FALLOFF`)), and
    R = spacing_weight * h / (2 sqrt(pi) r) * sum_layers sum_x ((sum_{strokes of the layer} m)^2 - sum m^2),
the pairwise overlap of the masks of strokes of the same `layer`. Two parallel strokes of one layer overlapping
along O m add spacing_weight * O * exp(-d^2 / (4 r^2)) at distance d across: spacing_weight * O when they coincide,
exp(-`GAP_FALLOFF`) of it at d = `min_gap`. Masks are rendered within `REACH_SIGMAS` * r.

Gradient: dL/dD = sum_sigma w_sigma * (2 / n^2) * K_sigma((B_sigma D - B_sigma T) / K_sigma 1), K_sigma the
unnormalised blur (symmetric, so its own adjoint); dL/dG = dL/dD * (`max_darkness` / `saturation_graphite`) *
exp(-G / `saturation_graphite`); dR/dm = spacing_weight * h / (sqrt(pi) r) * (sum of the layer's masks - m). Each
stroke's gradient is the sum over the pixels of its bands of these fields times the analytic derivatives of its g and
m with respect to F, a0, a1 and c.

Steps: Adam (`ADAM_BETA1`, `ADAM_BETA2`, `ADAM_EPS`) on J divided by its value at the start, `iterations` steps;
a0, a1 and c with step size `position_step` (m) and F with `force_step` (N), both decayed by a cosine from 1 to
`final_step_fraction` over the iterations. After every step the parameters are projected: F clipped to the force
range; when the line at offset c crosses the box along less than `min_length`, c is moved towards the offset of the
box centre until it crosses along `min_length` (bisection, `OFFSET_BISECTIONS` halvings); a0 and a1 clipped to the
line's stretch inside the box; a stroke shorter than `min_length` extended about its midpoint to `min_length` within
that stretch.

`OptimizedStrokes` holds the strokes after the last step, L (per sigma and weighted) and R before every step and
after the last, the predicted darkness D of the result on the working grid and the wall time. `predict(strokes,
placement)` renders any strokes (forces None at `builder_force`) on the working grid.

`StrokeOptimizer` holds only its settings and the pencil; the strokes it returns are new objects.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.special import ndtr

from draw_metrics.blurred_tone import TRUNCATE_SIGMAS
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchStroke, SketchStrokes

ADAM_BETA1: float = 0.9  # decay of Adam's first-moment estimate
ADAM_BETA2: float = 0.999  # decay of Adam's second-moment estimate
ADAM_EPS: float = 1e-8  # Adam's denominator floor, on the objective divided by its start value
REACH_SIGMAS: float = 4.0  # soft lines and masks are rendered within this many of their sigmas of a segment
LINE_SIGMA_PER_TIP_RADIUS: float = 0.5  # soft-line sigma / tip radius: the contact disc's per-axis std
GAP_FALLOFF: float = 3.0  # same-layer pair overlap at the minimum gap is exp(-GAP_FALLOFF) of coincident strokes'
OFFSET_BISECTIONS: int = 30  # halvings of the across-offset correction of a line that leaves the box
PIXEL_CENTRE: float = 0.5  # px, offset of a pixel centre from its corner
SQRT_2PI: float = float(np.sqrt(2.0 * np.pi))
SQRT_PI: float = float(np.sqrt(np.pi))


@dataclass(frozen=True)
class OptimizerSettings:
    sigmas: tuple[float, ...]  # m, blur sigmas of the loss
    weights: tuple[float, ...]  # weight of each sigma's mean squared error
    iterations: int  # Adam steps
    position_step: float  # m, Adam step size of the along and across coordinates at the first step
    force_step: float  # N, Adam step size of the forces at the first step
    final_step_fraction: float  # step sizes at the last step as a fraction of the first (cosine decay)
    min_force: float  # N, smallest force of an optimised stroke
    max_force: float  # N, largest force of an optimised stroke
    min_length: float  # m, shortest optimised hatch stroke
    min_gap: float  # m, distance across below which strokes of one layer overlap in the spacing penalty
    spacing_weight: float  # objective per m of coincident same-layer strokes (0: no spacing penalty)
    builder_force: float  # N, force of strokes without their own (the row builder's force)
    grid_px_per_m: float  # resolution of the working grid

    @staticmethod
    def default() -> "OptimizerSettings":
        return OptimizerSettings(sigmas=(0.002, 0.004, 0.008), weights=(1.0, 1.0, 1.0), iterations=300,
                                 position_step=0.0005, force_step=0.3, final_step_fraction=0.05, min_force=2.0,
                                 max_force=16.0, min_length=0.003, min_gap=0.0012, spacing_weight=0.3,
                                 builder_force=8.0, grid_px_per_m=4000.0)


@dataclass(frozen=True)
class OptimizedStrokes:
    strokes: SketchStrokes  # the input strokes in the same order; hatch strokes moved, each with its own force
    loss: np.ndarray  # (iterations + 1,) weighted blurred loss L before each step and after the last
    scale_loss: np.ndarray  # (iterations + 1, len(sigmas)) mean squared blurred error per sigma
    penalty: np.ndarray  # (iterations + 1,) spacing penalty R before each step and after the last
    darkness: np.ndarray  # (n, n) float64 predicted darkness of `strokes` on the working grid
    grid_px_per_m: float  # resolution of `darkness` (n = round(box size * grid_px_per_m))
    seconds: float  # wall time of `optimize`


@dataclass(frozen=True)
class _Band:
    """Working-grid pixels near a set of segments, one entry per (segment, pixel)."""
    segment: np.ndarray  # (E,) int, segment of the entry
    pixel: np.ndarray  # (E,) int, flat pixel index i * n + j
    t: np.ndarray  # (E,) px, along the segment from its start
    u: np.ndarray  # (E,) px, across the segment (towards its normal positive)


@dataclass(frozen=True)
class _Profile:
    """A soft segment's profile at its band entries, per unit amplitude, and its derivatives."""
    value: np.ndarray  # (E,) across(u) * (Phi(t / s) - Phi((t - l) / s))
    d_t: np.ndarray  # (E,) d value / d t
    d_u: np.ndarray  # (E,) d value / d u
    d_l: np.ndarray  # (E,) d value / d l


@dataclass(frozen=True)
class _Frames:
    """Planned frame of each optimised hatch stroke, working-grid px."""
    origin: np.ndarray  # (K, 2) planned midpoint
    along: np.ndarray  # (K, 2) unit direction, start to end
    across: np.ndarray  # (K, 2) unit normal, `along` turned by +90 degrees


class StrokeOptimizer:
    def __init__(self, settings: OptimizerSettings, pencil: PencilConfig) -> None:
        if len(settings.sigmas) == 0 or len(settings.sigmas) != len(settings.weights):
            raise ValueError(f"sigmas {settings.sigmas} and weights {settings.weights} must be non-empty and match")
        if any(s <= 0.0 for s in settings.sigmas) or any(w < 0.0 for w in settings.weights):
            raise ValueError("sigmas must be positive and weights non-negative")
        if settings.iterations < 0 or settings.position_step < 0.0 or settings.force_step < 0.0:
            raise ValueError("iterations and step sizes must be non-negative")
        if not 0.0 < settings.final_step_fraction <= 1.0:
            raise ValueError(f"final_step_fraction {settings.final_step_fraction}, expected (0, 1]")
        if not 0.0 < settings.min_force <= settings.max_force:
            raise ValueError(f"force range [{settings.min_force}, {settings.max_force}] N")
        pencil.depth_for(settings.max_force)  # raises when the holder cannot give the force
        pencil.depth_for(settings.builder_force)
        if settings.min_length <= 0.0 or settings.min_gap <= 0.0 or settings.grid_px_per_m <= 0.0:
            raise ValueError("min_length, min_gap and grid_px_per_m must be positive")
        if settings.spacing_weight < 0.0:
            raise ValueError(f"spacing_weight {settings.spacing_weight} must be non-negative")
        self.settings = settings
        self.pencil = pencil

    def optimize(self, strokes: SketchStrokes, target: TargetImage, placement: GlyphPlacement) -> OptimizedStrokes:
        start_time = time.perf_counter()
        s = self.settings
        n, h = self._grid(placement)
        if s.min_length >= placement.size:
            raise ValueError(f"min_length {s.min_length} m does not fit the {placement.size} m box")
        hatch = [k for k, stroke in enumerate(strokes.strokes) if stroke.kind == HATCH]
        for k in hatch:
            points = strokes.strokes[k].points
            if len(points) != 2 or np.linalg.norm(points[1] - points[0]) <= 0.0:
                raise ValueError(f"hatch stroke {k} is not a segment of positive length: {points}")
        fixed = [stroke for stroke in strokes.strokes if stroke.kind != HATCH]
        background = self._graphite(*self._segments(fixed, placement, h), n, h)
        blurred_target, ones = self._blurred_target(target, n, h)
        start = np.array([self._to_px(strokes.strokes[k].points[0], placement, h) for k in hatch]).reshape(-1, 2)
        end = np.array([self._to_px(strokes.strokes[k].points[1], placement, h) for k in hatch]).reshape(-1, 2)
        along = (end - start) / np.linalg.norm(end - start, axis=1)[:, None]
        frames = _Frames(origin=0.5 * (start + end), along=along, across=np.stack([-along[:, 1], along[:, 0]], axis=1))
        half = 0.5 * np.linalg.norm(end - start, axis=1)
        force = np.array([s.builder_force if strokes.strokes[k].forces is None else strokes.strokes[k].forces[0]
                          for k in hatch], dtype=float)
        layer_of = np.unique([strokes.strokes[k].layer for k in hatch], return_inverse=True)[1].reshape(-1)
        theta = self._project(np.stack([-half, half, np.zeros(len(hatch)), force], axis=1), frames, n,
                              s.min_length / h)
        m1 = np.zeros_like(theta)
        m2 = np.zeros_like(theta)
        step = np.array([s.position_step / h, s.position_step / h, s.position_step / h, s.force_step])
        scale_losses: list[np.ndarray] = []
        penalties: list[float] = []
        start_objective = 0.0
        for it in range(s.iterations + 1):
            scale_loss, penalty, grad = self._objective_and_gradient(theta, frames, layer_of, background,
                                                                     blurred_target, ones, n, h)
            scale_losses.append(scale_loss)
            penalties.append(penalty)
            if it == 0:
                start_objective = max(float(np.dot(s.weights, scale_loss)) + penalty, np.finfo(float).tiny)
            if it == s.iterations:
                break
            g = grad / start_objective
            m1 = ADAM_BETA1 * m1 + (1.0 - ADAM_BETA1) * g
            m2 = ADAM_BETA2 * m2 + (1.0 - ADAM_BETA2) * g * g
            m1_hat = m1 / (1.0 - ADAM_BETA1 ** (it + 1))
            m2_hat = m2 / (1.0 - ADAM_BETA2 ** (it + 1))
            decay = s.final_step_fraction + (1.0 - s.final_step_fraction) * 0.5 * (
                1.0 + np.cos(np.pi * it / max(1, s.iterations - 1)))
            theta = self._project(theta - decay * step * m1_hat / (np.sqrt(m2_hat) + ADAM_EPS), frames, n,
                                  s.min_length / h)
        q0, q1 = self._ends(theta, frames)
        out: list[SketchStroke] = list(strokes.strokes)
        for row, k in enumerate(hatch):
            old = strokes.strokes[k]
            points = np.array([self._to_painter(q0[row], placement, h), self._to_painter(q1[row], placement, h)])
            out[k] = SketchStroke(kind=old.kind, layer=old.layer, points=points, forces=(float(theta[row, 3]),))
        result = SketchStrokes(strokes=tuple(out), max_strokes=strokes.max_strokes,
                               spacing_scale=strokes.spacing_scale, dropped_contours=strokes.dropped_contours)
        scale_loss_arr = np.array(scale_losses)
        return OptimizedStrokes(strokes=result, loss=scale_loss_arr @ np.asarray(s.weights, dtype=float),
                                scale_loss=scale_loss_arr, penalty=np.array(penalties),
                                darkness=self._darkness(background + self._graphite(q0, q1, theta[:, 3], n, h)),
                                grid_px_per_m=s.grid_px_per_m, seconds=time.perf_counter() - start_time)

    def predict(self, strokes: SketchStrokes, placement: GlyphPlacement) -> np.ndarray:
        """(n, n) float64 darkness of `strokes` on the working grid of `placement` (the optimiser's renderer)."""
        n, h = self._grid(placement)
        return self._darkness(self._graphite(*self._segments(list(strokes.strokes), placement, h), n, h))

    def _grid(self, placement: GlyphPlacement) -> tuple[int, float]:
        """Pixels per side and pitch (m) of the working grid over the box."""
        n = int(round(placement.size * self.settings.grid_px_per_m))
        if n < 1:
            raise ValueError(f"working grid of {n} px over a {placement.size} m box")
        return n, placement.size / n

    @staticmethod
    def _to_px(point: np.ndarray, placement: GlyphPlacement, h: float) -> np.ndarray:
        """Painter m -> continuous working-grid (row, column), pixel (i, j) centred at (i, j)."""
        return (np.asarray(point, dtype=float) - placement.top_left_xy) / h - PIXEL_CENTRE

    @staticmethod
    def _to_painter(q: np.ndarray, placement: GlyphPlacement, h: float) -> np.ndarray:
        return placement.top_left_xy + (np.asarray(q, dtype=float) + PIXEL_CENTRE) * h

    @staticmethod
    def _ends(theta: np.ndarray, frames: _Frames) -> tuple[np.ndarray, np.ndarray]:
        """Start and end (K, 2) px of the parameters theta (K, 4) = (a0, a1, c, F)."""
        base = frames.origin + theta[:, 2:3] * frames.across
        return base + theta[:, 0:1] * frames.along, base + theta[:, 1:2] * frames.along

    def _segments(self, strokes: list[SketchStroke], placement: GlyphPlacement,
                  h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every polyline segment of `strokes`: start and end (S, 2) px and force (S,) N."""
        starts, ends, forces = [], [], []
        for stroke in strokes:
            q = self._to_px(stroke.points, placement, h).reshape(-1, 2)
            starts.append(q[:-1])
            ends.append(q[1:])
            forces.append(np.full(len(q) - 1, self.settings.builder_force) if stroke.forces is None
                          else np.asarray(stroke.forces, dtype=float))
        if not starts:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        return np.concatenate(starts), np.concatenate(ends), np.concatenate(forces)

    def _blurred_target(self, target: TargetImage, n: int, h: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """B_sigma T per sigma and the blur of ones K_sigma 1 per sigma, on the working grid."""
        image = np.asarray(target.darkness, dtype=np.float64)
        side = float(max(image.shape))
        centres = (np.arange(n) + PIXEL_CENTRE) / n * side - PIXEL_CENTRE  # target px coordinate of each centre
        rr, cc = np.meshgrid(centres, centres, indexing="ij")
        darkness = map_coordinates(image, [rr, cc], order=1, mode="nearest")
        blurred, ones = [], []
        for sigma in self.settings.sigmas:
            sigma_px = sigma / h
            weight = gaussian_filter1d(np.ones(n), sigma_px, mode="constant", cval=0.0, truncate=TRUNCATE_SIGMAS)
            ones.append(np.outer(weight, weight))
            blurred.append(self._blur(darkness, sigma_px) / ones[-1])
        return blurred, ones

    @staticmethod
    def _blur(image: np.ndarray, sigma_px: float) -> np.ndarray:
        """Unnormalised Gaussian blur K_sigma (zeros beyond the grid), its own adjoint."""
        return gaussian_filter(image, sigma_px, mode="constant", cval=0.0, truncate=TRUNCATE_SIGMAS)

    def _darkness(self, graphite: np.ndarray) -> np.ndarray:
        p = self.pencil
        return p.max_darkness * -np.expm1(-graphite / p.saturation_graphite)

    def _line_sigma_px(self, h: float) -> float:
        return LINE_SIGMA_PER_TIP_RADIUS * self.pencil.tip_radius / h

    def _mask_sigma_px(self, h: float) -> float:
        return self.settings.min_gap / (2.0 * np.sqrt(GAP_FALLOFF)) / h

    def _amplitude(self, h: float) -> float:
        """Graphite units per raster pixel per N of a soft line with a unit-integral cross profile in px."""
        p = self.pencil
        return p.wear_coefficient / (p.paper_px_per_m ** 2 * h)

    @staticmethod
    def _band(q0: np.ndarray, q1: np.ndarray, n: int, reach: float) -> _Band:
        """Pixels within `reach` px of each segment q0-q1 (S, 2): per step along the segment's major axis, a window
        across it wide enough for every pixel within `reach` of the segment; entries farther than `reach` from the
        segment's line are dropped."""
        half = int(np.ceil(reach * np.sqrt(2.0) + PIXEL_CENTRE))
        d = q1 - q0
        major = (np.abs(d[:, 1]) > np.abs(d[:, 0])).astype(np.int64)  # 0: rows, 1: columns
        rows = np.arange(len(q0))
        a0, a1 = q0[rows, major], q1[rows, major]
        b0 = q0[rows, 1 - major]
        da, db = d[rows, major], d[rows, 1 - major]
        lo = np.maximum(np.floor(np.minimum(a0, a1) - reach), 0).astype(np.int64)
        hi = np.minimum(np.ceil(np.maximum(a0, a1) + reach), n - 1).astype(np.int64)
        count = np.maximum(hi - lo + 1, 0)
        seg = np.repeat(rows, count)
        first = np.cumsum(count) - count
        a = np.arange(int(count.sum()), dtype=np.int64) - np.repeat(first, count) + np.repeat(lo, count)
        slope = np.divide(db, da, out=np.zeros_like(db), where=da != 0.0)
        centre = np.rint(b0[seg] + (a - a0[seg]) * slope[seg]).astype(np.int64)
        b = (centre[:, None] + np.arange(-half, half + 1)[None, :]).ravel()
        seg = np.repeat(seg, 2 * half + 1)
        a = np.repeat(a, 2 * half + 1)
        inside = (b >= 0) & (b < n)
        seg, a, b = seg[inside], a[inside], b[inside]
        is_col = major[seg] == 1
        i = np.where(is_col, b, a)
        j = np.where(is_col, a, b)
        length = np.linalg.norm(d, axis=1)
        e = d / np.maximum(length, np.finfo(float).tiny)[:, None]
        vi = i - q0[seg, 0]
        vj = j - q0[seg, 1]
        t = vi * e[seg, 0] + vj * e[seg, 1]
        u = -vi * e[seg, 1] + vj * e[seg, 0]
        near = np.abs(u) <= reach
        return _Band(segment=seg[near], pixel=(i * n + j)[near], t=t[near], u=u[near])

    @staticmethod
    def _profile(band: _Band, length: np.ndarray, sigma: float, unit_integral: bool) -> _Profile:
        """Soft segment profile across(u) * (Phi(t / sigma) - Phi((t - l) / sigma)), across(u) = exp(-u^2 / (2
        sigma^2)), divided by sqrt(2 pi) sigma when `unit_integral`; `length` (S,) px per segment."""
        l_e = length[band.segment]
        across = np.exp(-0.5 * (band.u / sigma) ** 2)
        if unit_integral:
            across = across / (SQRT_2PI * sigma)
        along = ndtr(band.t / sigma) - ndtr((band.t - l_e) / sigma)
        phi_start = np.exp(-0.5 * (band.t / sigma) ** 2) / SQRT_2PI
        phi_end = np.exp(-0.5 * ((band.t - l_e) / sigma) ** 2) / SQRT_2PI
        value = across * along
        return _Profile(value=value, d_t=across * (phi_start - phi_end) / sigma, d_u=-band.u / (sigma * sigma) * value,
                        d_l=across * phi_end / sigma)

    @staticmethod
    def _end_gradient(band: _Band, profile: _Profile, weight: np.ndarray, k: int) -> np.ndarray:
        """(k, 3) gradient with respect to (a0, a1, c) of the sum over the entries of weight * profile value, for
        segments of fixed direction: a0 moves the start along the line (t of each pixel falls by it, l falls by it),
        a1 the end (l grows by it), c the line across (u falls by it)."""
        sum_t = np.bincount(band.segment, weights=weight * profile.d_t, minlength=k)
        sum_u = np.bincount(band.segment, weights=weight * profile.d_u, minlength=k)
        sum_l = np.bincount(band.segment, weights=weight * profile.d_l, minlength=k)
        return np.stack([-sum_t - sum_l, sum_l, -sum_u], axis=1)

    def _graphite(self, q0: np.ndarray, q1: np.ndarray, force: np.ndarray, n: int, h: float) -> np.ndarray:
        """(n, n) graphite of the segments from q0 to q1 (S, 2) px at forces (S,) N."""
        if len(q0) == 0:
            return np.zeros((n, n))
        sigma = self._line_sigma_px(h)
        band = self._band(q0, q1, n, REACH_SIGMAS * sigma)
        profile = self._profile(band, np.linalg.norm(q1 - q0, axis=1), sigma, True)
        g = self._amplitude(h) * force[band.segment] * profile.value
        return np.bincount(band.pixel, weights=g, minlength=n * n).reshape(n, n)

    def _objective_and_gradient(self, theta: np.ndarray, frames: _Frames, layer_of: np.ndarray,
                                background: np.ndarray, blurred_target: list[np.ndarray], ones: list[np.ndarray],
                                n: int, h: float) -> tuple[np.ndarray, float, np.ndarray]:
        """Mean squared blurred error per sigma (len(sigmas),), the spacing penalty R and the gradient (K, 4) of
        J = L + R with respect to theta (a0, a1, c in px, F in N)."""
        s = self.settings
        p = self.pencil
        q0, q1 = self._ends(theta, frames)
        length = theta[:, 1] - theta[:, 0]
        force = theta[:, 3]
        sigma = self._line_sigma_px(h)
        band = self._band(q0, q1, n, REACH_SIGMAS * sigma)
        profile = self._profile(band, length, sigma, True)
        amplitude = self._amplitude(h) * force[band.segment]
        graphite = background + np.bincount(band.pixel, weights=amplitude * profile.value,
                                            minlength=n * n).reshape(n, n)
        darkness = self._darkness(graphite)
        scale_loss = np.zeros(len(s.sigmas))
        d_darkness = np.zeros((n, n))
        for k, sigma_m in enumerate(s.sigmas):
            residual = self._blur(darkness, sigma_m / h) / ones[k] - blurred_target[k]
            scale_loss[k] = float(np.mean(residual * residual))
            d_darkness += s.weights[k] * 2.0 / (n * n) * self._blur(residual / ones[k], sigma_m / h)
        d_graphite = d_darkness * (p.max_darkness / p.saturation_graphite) * np.exp(-graphite / p.saturation_graphite)
        w = d_graphite.ravel()[band.pixel]
        grad = np.zeros_like(theta)
        grad[:, 0:3] = self._end_gradient(band, profile, w * amplitude, len(theta))
        grad[:, 3] = np.bincount(band.segment, weights=w * self._amplitude(h) * profile.value, minlength=len(theta))
        penalty = 0.0
        if s.spacing_weight > 0.0 and len(theta) > 0:
            r = self._mask_sigma_px(h)
            mask_band = self._band(q0, q1, n, REACH_SIGMAS * r)
            mask = self._profile(mask_band, length, r, False)
            key = layer_of[mask_band.segment] * (n * n) + mask_band.pixel
            size = int(layer_of.max() + 1) * n * n
            total = np.bincount(key, weights=mask.value, minlength=size)
            squares = np.bincount(key, weights=mask.value * mask.value, minlength=size)
            coefficient = s.spacing_weight * h / (2.0 * SQRT_PI * r)
            penalty = coefficient * float(np.sum(total * total - squares))
            d_mask = 2.0 * coefficient * (total[key] - mask.value)
            grad[:, 0:3] += self._end_gradient(mask_band, mask, d_mask, len(theta))
        return scale_loss, penalty, grad

    def _project(self, theta: np.ndarray, frames: _Frames, n: int, min_length: float) -> np.ndarray:
        """Parameters (K, 4) made feasible (module docstring, Steps); `min_length` in px."""
        out = theta.copy()
        out[:, 3] = np.clip(theta[:, 3], self.settings.min_force, self.settings.max_force)
        lo, hi = -PIXEL_CENTRE, n - PIXEL_CENTRE
        centre_offset = np.sum((np.full(2, 0.5 * (lo + hi)) - frames.origin) * frames.across, axis=1)

        def stretch(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Along-coordinate interval of the line at offset c inside the box."""
            base = frames.origin + c[:, None] * frames.across
            a_lo = np.full(len(c), -np.inf)
            a_hi = np.full(len(c), np.inf)
            for axis in range(2):
                e = frames.along[:, axis]
                with np.errstate(divide="ignore", invalid="ignore"):
                    x0 = (lo - base[:, axis]) / e
                    x1 = (hi - base[:, axis]) / e
                moving = e != 0.0
                a_lo = np.where(moving, np.maximum(a_lo, np.minimum(x0, x1)), a_lo)
                a_hi = np.where(moving, np.minimum(a_hi, np.maximum(x0, x1)), a_hi)
                fixed_out = ~moving & ((base[:, axis] < lo) | (base[:, axis] > hi))
                a_hi = np.where(fixed_out, -np.inf, a_hi)
            return a_lo, a_hi

        c = out[:, 2]
        a_lo, a_hi = stretch(c)
        short = a_hi - a_lo < min_length
        if np.any(short):
            inner, outer = centre_offset.copy(), c.copy()
            for _ in range(OFFSET_BISECTIONS):
                mid = 0.5 * (inner + outer)
                m_lo, m_hi = stretch(mid)
                fits = m_hi - m_lo >= min_length
                inner = np.where(fits, mid, inner)
                outer = np.where(fits, outer, mid)
            c = np.where(short, inner, c)
            a_lo, a_hi = stretch(c)
        a0 = np.clip(out[:, 0], a_lo, a_hi)
        a1 = np.clip(out[:, 1], a_lo, a_hi)
        too_short = a1 - a0 < min_length
        middle = np.clip(0.5 * (a0 + a1), a_lo + 0.5 * min_length, a_hi - 0.5 * min_length)
        out[:, 0] = np.where(too_short, middle - 0.5 * min_length, a0)
        out[:, 1] = np.where(too_short, middle + 0.5 * min_length, a1)
        out[:, 2] = c
        return out
