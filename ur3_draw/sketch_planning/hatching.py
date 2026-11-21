"""Hatching of a target's tone: layers of straight parallel lines, each clipped to the region at or above a tone level
of the blurred target darkness, with seeded jitter of the line positions, run angles and run ends.

`Hatching(sigma, thresholds, layers, min_length, max_gap, inset, min_gap, jitter).lines(target, placement,
spacing_scale)` -> one tuple of runs per layer, each run a (2, 2) array [start, end] in painter m:
1. Tone: the target darkness blurred with sigma `sigma` (m on the paper), `BlurredTone.blur` (normalised Gaussian,
   nothing assumed beyond the image edge).
2. Levels: level k (0-based) is the region where the blurred darkness is at or above `thresholds[k]`; the thresholds
   ascend, so the regions are nested. `levels` gives, per pixel, the number of thresholds at or below its blurred
   darkness (0: paper).
3. Layer lines: a `HatchLayer` is the lines at the view angle `angle_deg` (counter-clockwise from view right; view
   right is image +x = painter +y, view up is image -y = painter -x) through the points at
   ((k + `offset`) + `jitter.spacing` u_k / 2) w (integer k, w = `spacing` * `spacing_scale`, u_k uniform in
   [-1, 1]) from the box centre across the lines, clipped to the box. Each gap between consecutive lines is thus
   w (1 + e) with |e| <= `jitter.spacing`, and the mean gap over a layer stays w. Distinct offsets keep the layers'
   lines from all crossing at one point.
4. Runs: each line is sampled every `SAMPLE_STEP` (m) at the centres of equal cells; a sample is inside when the
   blurred darkness there (bilinear between pixel centres, nearest beyond the outer centres) is at or above the layer
   level's threshold. A run is a maximal stretch of inside cells, from the first cell's start to the last cell's end.
   Gaps between two runs no longer than `max_gap` are bridged (the runs join); runs shorter than `min_length` are
   then dropped; each kept run is shortened by `inset` at both ends (the pencil's tip radius: the mark of a line
   extends that far beyond its end points), and runs of `2 inset` or less vanish.
5. Run jitter, per run with three draws v_1, v_2, v_3 uniform in [-1, 1]:
   - ends: the start moves back by `jitter.length` v_1 and the end forward by `jitter.length` v_2 (positive values
     extend the run, negative ones shorten it), each end no farther than the midpoint of the gap to the neighbouring
     run on the same line, or the line's end. A run that this would make shorter than min(its length,
     `min_length`) keeps its ends;
   - angle: the run turns about its midpoint by a = `jitter.angle_deg` v_3, limited to |sin a| <= (w (1 -
     `jitter.spacing`) - `min_gap`) / L for a run of length L, so that each end moves across the line by at most
     half the gap reserve and two neighbouring runs stay at least `min_gap` apart; a run with a = 0 is not turned;
   - a turned run that reaches beyond the box is cut at the box edge.
   The draws come from one `numpy.random.Generator` per call, seeded with (`jitter.seed`, CRC-32 of the target
   name), in a fixed order: per layer in `layers` order, per line in ascending k the draw u_k, then per run of that
   line v_1, v_2, v_3. Zero amplitudes leave every value as without jitter, bit for bit.
Runs are listed line by line in ascending k, along each line in the line direction.

`lines` raises `ValueError` when a layer's narrowest jittered gap w (1 - `jitter.spacing`) is below `min_gap`.

Placement: the target's longer side spans the placement's box, one pixel = `placement.size` / max(H, W) m; image
point (x, y) px (pixel (r, c) centred at (c + 0.5, r + 0.5)) is the em point (x, y) / max(H, W) of
`GlyphPlacement.to_painter`.
"""

import zlib
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from draw_metrics.blurred_tone import BlurredTone
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

SAMPLE_STEP: float = 0.0001  # m, sample cell length along a hatch line
PIXEL_CENTRE: float = 0.5  # px, offset of a pixel centre from its corner
GAP_TOLERANCE: float = 1e-12  # m, rounding tolerance of the minimum-gap check


@dataclass(frozen=True)
class HatchLayer:
    level: int  # 0-based tone level; the layer covers the region at or above `thresholds[level]`
    angle_deg: float  # view angle of the lines, counter-clockwise from view right (painter +y)
    spacing: float  # m between neighbouring lines
    offset: float  # [0, 1), line offset from the box centre across the lines, as a fraction of the spacing


@dataclass(frozen=True)
class HatchJitter:
    seed: int  # seeds the generator together with the target name
    angle_deg: float  # largest turn of a run about its midpoint, deg
    spacing: float  # [0, 1), largest relative change of a gap between consecutive lines
    length: float  # m, largest move of a run end along its line


class Hatching:
    def __init__(self, sigma: float, thresholds: tuple[float, ...], layers: tuple[HatchLayer, ...],
                 min_length: float, max_gap: float, inset: float, min_gap: float, jitter: HatchJitter) -> None:
        """`sigma`, `min_length`, `max_gap`, `inset`, `min_gap`: m on the paper; `thresholds`: ascending darkness."""
        if sigma <= 0.0 or min_length < 0.0 or max_gap < 0.0 or inset < 0.0 or min_gap < 0.0:
            raise ValueError("sigma must be positive and min_length, max_gap, inset, min_gap non-negative")
        if len(thresholds) == 0 or any(b <= a for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError(f"thresholds {thresholds} must be non-empty and ascending")
        for layer in layers:
            if not 0 <= layer.level < len(thresholds) or layer.spacing <= 0.0 or not 0.0 <= layer.offset < 1.0:
                raise ValueError(f"layer {layer}: level outside the thresholds, spacing not positive or offset "
                                 f"outside [0, 1)")
        if jitter.angle_deg < 0.0 or jitter.length < 0.0 or not 0.0 <= jitter.spacing < 1.0:
            raise ValueError(f"jitter {jitter}: amplitudes must be non-negative and the spacing jitter below 1")
        self.sigma = sigma
        self.thresholds = thresholds
        self.layers = layers
        self.min_length = min_length
        self.max_gap = max_gap
        self.inset = inset
        self.min_gap = min_gap
        self.jitter = jitter

    def tone(self, target: TargetImage, placement: GlyphPlacement) -> np.ndarray:
        """(H, W) float64 blurred target darkness."""
        return BlurredTone.blur(target.darkness, self.sigma, max(target.shape) / placement.size)

    def levels(self, target: TargetImage, placement: GlyphPlacement) -> np.ndarray:
        """(H, W) int: number of thresholds at or below the blurred darkness."""
        tone = self.tone(target, placement)
        return np.searchsorted(np.asarray(self.thresholds), tone, side="right")

    def lines(self, target: TargetImage, placement: GlyphPlacement,
              spacing_scale: float) -> tuple[tuple[np.ndarray, ...], ...]:
        """Per layer (in `layers` order) its runs, each (2, 2) [start, end] painter m; every layer spacing is
        multiplied by `spacing_scale` (> 0)."""
        if spacing_scale <= 0.0:
            raise ValueError(f"spacing_scale {spacing_scale} must be positive")
        for layer in self.layers:
            if layer.spacing * spacing_scale * (1.0 - self.jitter.spacing) < self.min_gap - GAP_TOLERANCE:
                raise ValueError(f"layer {layer} at spacing scale {spacing_scale}: jittered gap below {self.min_gap} m")
        tone = self.tone(target, placement)
        side = float(max(target.shape))
        m_per_px = placement.size / side
        height, width = target.shape
        rng = np.random.default_rng([self.jitter.seed, zlib.crc32(target.name.encode("utf-8"))])
        out = []
        for layer in self.layers:
            w = layer.spacing * spacing_scale  # m
            reserve = max(0.0, w * (1.0 - self.jitter.spacing) - self.min_gap)  # m
            runs = []
            for a, b in self._layer_lines(layer.angle_deg, w, layer.offset, width, height, m_per_px, rng):
                for start, end in self._runs(tone, self.thresholds[layer.level], a, b, m_per_px, reserve, width,
                                             height, rng):
                    runs.append(placement.to_painter(np.array([start, end]) / side))
            out.append(tuple(runs))
        return tuple(out)

    def _layer_lines(self, angle_deg: float, spacing_m: float, offset: float, width: int, height: int,
                     m_per_px: float, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
        """Lines at `angle_deg`, `spacing_m` apart, offset by `offset` spacings from the centre and displaced by the
        spacing jitter, clipped to the image box [0, width] x [0, height] px: (start, end) image px, in ascending k,
        each in the line direction (module docstring, step 3)."""
        angle = np.radians(angle_deg)
        direction = np.array([np.cos(angle), -np.sin(angle)])  # image (x, y); view up is image -y
        normal = np.array([np.sin(angle), np.cos(angle)])
        centre = np.array([width / 2.0, height / 2.0])
        spacing = spacing_m / m_per_px
        reach = 0.5 * float(np.hypot(width, height))
        count = int(np.floor(reach / spacing)) + 1
        lines = []
        for k in range(-count, count + 1):
            shift = 0.5 * self.jitter.spacing * float(rng.uniform(-1.0, 1.0)) * spacing
            base = centre + ((k + offset) * spacing + shift) * normal
            clipped = Hatching._clip(base, direction, -np.inf, np.inf, width, height)
            if clipped is not None:
                lines.append((base + clipped[0] * direction, base + clipped[1] * direction))
        return lines

    def _runs(self, tone: np.ndarray, threshold: float, a: np.ndarray, b: np.ndarray, m_per_px: float,
              reserve: float, width: int, height: int,
              rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
        """Runs (start, end) image px of the line a-b (module docstring, steps 4-5); `reserve` (m) is the gap reserve
        w (1 - spacing jitter) - min_gap of the layer."""
        length = float(np.linalg.norm(b - a)) * m_per_px  # m
        cells = int(np.ceil(length / SAMPLE_STEP))
        if cells == 0:
            return []
        cell = length / cells  # m
        u = (b - a) / length  # image px per m along the line
        t = (np.arange(cells) + 0.5) * cell
        points = a[None, :] + t[:, None] * u[None, :]
        coords = np.vstack([points[:, 1] - PIXEL_CENTRE, points[:, 0] - PIXEL_CENTRE])  # (row, column)
        inside = map_coordinates(tone, coords, order=1, mode="nearest") >= threshold
        if not inside.any():
            return []
        edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
        spans = [[s * cell, e * cell] for s, e in zip(edges[0::2], edges[1::2])]  # m along the line
        bridged = [spans[0]]
        for s, e in spans[1:]:
            if s - bridged[-1][1] <= self.max_gap:
                bridged[-1][1] = e
            else:
                bridged.append([s, e])
        kept = [(s + self.inset, e - self.inset) for s, e in bridged
                if e - s >= self.min_length and e - s > 2.0 * self.inset]
        runs = []
        for i, (s, e) in enumerate(kept):
            v = rng.uniform(-1.0, 1.0, 3)
            low = 0.5 * (kept[i - 1][1] + s) if i > 0 else 0.0
            high = 0.5 * (e + kept[i + 1][0]) if i + 1 < len(kept) else length
            s1 = max(s - self.jitter.length * float(v[0]), low)
            e1 = min(e + self.jitter.length * float(v[1]), high)
            if e1 - s1 < min(e - s, self.min_length):
                s1, e1 = s, e
            start, end = a + s1 * u, a + e1 * u
            limit = float(np.arcsin(min(1.0, reserve / (e1 - s1))))
            turn = float(np.clip(np.radians(self.jitter.angle_deg) * float(v[2]), -limit, limit))
            if turn != 0.0:
                middle = 0.5 * (start + end)
                c, s_ = np.cos(turn), np.sin(turn)
                rotation = np.array([[c, s_], [-s_, c]])  # counter-clockwise in the view (image y down)
                start = middle + rotation @ (start - middle)
                end = middle + rotation @ (end - middle)
                span = end - start
                clipped = Hatching._clip(start, span, 0.0, 1.0, width, height)
                if clipped is None:
                    continue
                start, end = start + clipped[0] * span, start + clipped[1] * span
            runs.append((start, end))
        return runs

    @staticmethod
    def _clip(base: np.ndarray, direction: np.ndarray, t0: float, t1: float, width: int,
              height: int) -> tuple[float, float] | None:
        """Parameter range [t0, t1] of base + t direction inside the box [0, width] x [0, height] px, None when
        empty."""
        for axis, upper in ((0, float(width)), (1, float(height))):
            d = float(direction[axis])
            if abs(d) < 1e-12:
                if not 0.0 <= base[axis] <= upper:
                    return None
                continue
            ta, tb = (0.0 - base[axis]) / d, (upper - base[axis]) / d
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t1 <= t0:
            return None
        return t0, t1
