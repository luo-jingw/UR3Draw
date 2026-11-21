"""Hatching of a target's tone: layers of straight parallel lines, each clipped to the region at or above a tone level
of the blurred target darkness. The runs are a deterministic function of the target and the settings.

`Hatching(sigma, thresholds, layers, min_length, max_gap, inset, gap_spread, gap_seed).lines(target, placement,
spacing_scale, zones)` -> one tuple of runs per layer, each run a (2, 2) array [start, end] in painter m; `zones` are
the direction zones of the target (`DirectionZones`, `hatch_directions.py`):
1. Tone: the target darkness blurred with sigma `sigma` (m on the paper), `BlurredTone.blur` (normalised Gaussian,
   nothing assumed beyond the image edge).
2. Levels: level k (0-based) is the region where the blurred darkness is at or above `thresholds[k]`; the thresholds
   ascend, so the regions are nested. `levels` gives, per pixel, the number of thresholds at or below its blurred
   darkness (0: paper).
3. Layer lines, per zone: in zone z a `HatchLayer` is the lines at the view angle `zones.angles_deg[z]` +
   `turn_deg` (counter-clockwise from view right; view right is image +x = painter +y, view up is image -y = painter
   -x) through the points at (s_k + `offset`) w (w = `spacing` * `spacing_scale`) from the box centre across the
   lines, clipped to the zone's bounding box. s_0 = 0 and the gaps s_k - s_(k-1) = 1 + `gap_spread` u are at least 1,
   so consecutive lines are w to (1 + `gap_spread`) w apart; u in [0, 1) are the draws of
   `numpy.random.default_rng((gap_seed, i, z, 0))` for k = 1, 2, ... (gap k is draw k - 1) and of
   `default_rng((gap_seed, i, z, 1))` for k = -1, -2, ... (gap from s_(k+1) down to s_k), i the layer's index in
   `layers`. The draws do not depend on w, so the spacing scale moves every line in proportion. Each zone takes its
   direction from the nearby contours (or the background direction), and the layers of one zone differ only by their
   turns, so the hatching follows the contours and crossing angles are the differences of the turns.
4. Runs: each line is sampled every `SAMPLE_STEP` (m) at the centres of equal cells; a sample is inside when the
   blurred darkness there (bilinear between pixel centres, nearest beyond the outer centres) is at or above the layer
   level's threshold and the pixel holding the cell centre belongs to the zone. A run is a maximal stretch of inside
   cells, from the first cell's start to the last cell's end.
   Gaps between two runs no longer than `max_gap` are bridged (the runs join); runs shorter than `min_length` are
   then dropped; each kept run is shortened by `inset` (the pencil's tip radius: the mark of a line extends that far
   beyond its end points) at each end where it leaves its tone region or meets the image box, and kept at full
   length where it meets its zone's border, so that the lines of neighbouring zones meet there instead of both
   stopping short; runs no longer than their two shortenings vanish.
Runs are listed zone by zone (ascending label), line by line in ascending k, along each line in the line direction.

Placement: the target's longer side spans the placement's box, one pixel = `placement.size` / max(H, W) m; image
point (x, y) px (pixel (r, c) centred at (c + 0.5, r + 0.5)) is the em point (x, y) / max(H, W) of
`GlyphPlacement.to_painter`.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.ndimage import map_coordinates

from draw_metrics.blurred_tone import BlurredTone
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.sketch_planning.hatch_directions import DirectionZones

SAMPLE_STEP: float = 0.0001  # m, sample cell length along a hatch line
PIXEL_CENTRE: float = 0.5  # px, offset of a pixel centre from its corner
BOX_EDGE_PX: float = 1e-6  # px, a line end this close to the image box edge lies on it


@dataclass(frozen=True)
class HatchLayer:
    level: int  # 0-based tone level; the layer covers the region at or above `thresholds[level]`
    turn_deg: float  # view angle of the lines relative to the zone's base angle, counter-clockwise
    spacing: float  # m between neighbouring lines
    offset: float  # [0, 1), line offset from the box centre across the lines, as a fraction of the spacing


class Hatching:
    def __init__(self, sigma: float, thresholds: tuple[float, ...], layers: tuple[HatchLayer, ...],
                 min_length: float, max_gap: float, inset: float, gap_spread: float, gap_seed: int) -> None:
        """`sigma`, `min_length`, `max_gap`, `inset`: m on the paper; `thresholds`: ascending darkness;
        `gap_spread` (>= 0) and `gap_seed`: the line gaps of step 3."""
        if sigma <= 0.0 or min_length < 0.0 or max_gap < 0.0 or inset < 0.0 or gap_spread < 0.0:
            raise ValueError("sigma must be positive and min_length, max_gap, inset, gap_spread non-negative")
        if len(thresholds) == 0 or any(b <= a for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError(f"thresholds {thresholds} must be non-empty and ascending")
        for layer in layers:
            if not 0 <= layer.level < len(thresholds) or layer.spacing <= 0.0 or not 0.0 <= layer.offset < 1.0:
                raise ValueError(f"layer {layer}: level outside the thresholds, spacing not positive or offset "
                                 f"outside [0, 1)")
        self.sigma = sigma
        self.thresholds = thresholds
        self.layers = layers
        self.min_length = min_length
        self.max_gap = max_gap
        self.inset = inset
        self.gap_spread = gap_spread
        self.gap_seed = gap_seed

    def tone(self, target: TargetImage, placement: GlyphPlacement) -> np.ndarray:
        """(H, W) float64 blurred target darkness."""
        return BlurredTone.blur(target.darkness, self.sigma, max(target.shape) / placement.size)

    def levels(self, target: TargetImage, placement: GlyphPlacement) -> np.ndarray:
        """(H, W) int: number of thresholds at or below the blurred darkness."""
        tone = self.tone(target, placement)
        return np.searchsorted(np.asarray(self.thresholds), tone, side="right")

    def lines(self, target: TargetImage, placement: GlyphPlacement, spacing_scale: float,
              zones: DirectionZones) -> tuple[tuple[np.ndarray, ...], ...]:
        """Per layer (in `layers` order) its runs, each (2, 2) [start, end] painter m; every layer spacing is
        multiplied by `spacing_scale` (> 0); lines are placed per zone of `zones` (on the target's grid)."""
        if spacing_scale <= 0.0:
            raise ValueError(f"spacing_scale {spacing_scale} must be positive")
        if zones.labels.shape != target.shape:
            raise ValueError(f"zone labels {zones.labels.shape} do not match the target {target.shape}")
        tone = self.tone(target, placement)
        side = float(max(target.shape))
        m_per_px = placement.size / side
        height, width = target.shape
        boxes = ndimage.find_objects(zones.labels + 1)
        out = []
        for index, layer in enumerate(self.layers):
            w = layer.spacing * spacing_scale  # m
            runs = []
            for zone, box in enumerate(boxes):
                if box is None:
                    continue
                bounds = (float(box[1].start), float(box[0].start), float(box[1].stop), float(box[0].stop))
                angle = float(zones.angles_deg[zone]) + layer.turn_deg
                for a, b in self._layer_lines(angle, w, layer.offset, index, zone, width, height, bounds, m_per_px):
                    for start, end in self._runs(tone, zones.labels, zone, self.thresholds[layer.level], a, b,
                                                 m_per_px):
                        runs.append(placement.to_painter(np.array([start, end]) / side))
            out.append(tuple(runs))
        return tuple(out)

    def steps(self, index: int, zone: int, count: int) -> np.ndarray:
        """(2 count + 1,) s_k for k = -count ... count of the layer at `index` in `zone` (module docstring, step 3)."""
        up = np.cumsum(1.0 + self.gap_spread * np.random.default_rng((self.gap_seed, index, zone, 0)).random(count))
        down = np.cumsum(1.0 + self.gap_spread * np.random.default_rng((self.gap_seed, index, zone, 1)).random(count))
        return np.concatenate([-down[::-1], [0.0], up])

    def _layer_lines(self, angle_deg: float, spacing_m: float, offset: float, index: int, zone: int, width: int,
                     height: int, bounds: tuple[float, float, float, float],
                     m_per_px: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Lines at `angle_deg`, spacing_m (s_k + `offset`) from the image centre (`steps` of the layer at `index` in
        `zone`), clipped to `bounds` (x0, y0, x1, y1) image px: (start, end) image px, in ascending k, each in the
        line direction (module docstring, step 3)."""
        angle = np.radians(angle_deg)
        direction = np.array([np.cos(angle), -np.sin(angle)])  # image (x, y); view up is image -y
        normal = np.array([np.sin(angle), np.cos(angle)])
        centre = np.array([width / 2.0, height / 2.0])
        spacing = spacing_m / m_per_px
        x0, y0, x1, y1 = bounds
        corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) - centre
        across = corners @ normal  # bounding-box corners across the lines, px from the centre
        reach = float(np.max(np.abs(across)))
        count = int(np.floor(reach / spacing)) + 1  # every gap is at least one spacing, so s_count >= count
        lines = []
        for s in self.steps(index, zone, count):
            position = (s + offset) * spacing
            if position < across.min() or position > across.max():
                continue
            base = centre + position * normal
            clipped = Hatching._clip(base - np.array([x0, y0]), direction, -np.inf, np.inf, x1 - x0, y1 - y0)
            if clipped is not None:
                lines.append((base + clipped[0] * direction, base + clipped[1] * direction))
        return lines

    def _runs(self, tone: np.ndarray, labels: np.ndarray, zone: int, threshold: float, a: np.ndarray, b: np.ndarray,
              m_per_px: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Runs (start, end) image px of the line a-b inside `zone` (module docstring, step 4)."""
        length = float(np.linalg.norm(b - a)) * m_per_px  # m
        cells = int(np.ceil(length / SAMPLE_STEP))
        if cells == 0:
            return []
        cell = length / cells  # m
        u = (b - a) / length  # image px per m along the line
        t = (np.arange(cells) + 0.5) * cell
        points = a[None, :] + t[:, None] * u[None, :]
        coords = np.vstack([points[:, 1] - PIXEL_CENTRE, points[:, 0] - PIXEL_CENTRE])  # (row, column)
        in_tone = map_coordinates(tone, coords, order=1, mode="nearest") >= threshold
        height, width = labels.shape
        rows = np.clip(np.floor(points[:, 1]).astype(np.int64), 0, height - 1)
        cols = np.clip(np.floor(points[:, 0]).astype(np.int64), 0, width - 1)
        in_zone = labels[rows, cols] == zone
        inside = in_tone & in_zone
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
        kept = []
        for s, e in bridged:
            first, after = int(round(s / cell)), int(round(e / cell))  # first cell of the run, first cell after it
            head = self.inset if self._tone_end(in_zone, first - 1, a, width, height) else 0.0
            tail = self.inset if self._tone_end(in_zone, after, b, width, height) else 0.0
            if e - s >= self.min_length and e - s > head + tail:
                kept.append((s + head, e - tail))
        return [(a + s * u, a + e * u) for s, e in kept]

    @staticmethod
    def _tone_end(in_zone: np.ndarray, cell: int, line_end: np.ndarray, width: int, height: int) -> bool:
        """Whether a run bounded by `cell` (the cell just outside it, -1 or len(in_zone) past the line's ends) ends
        at its tone region or the image box rather than at its zone's border (module docstring, step 4)."""
        if 0 <= cell < in_zone.shape[0]:
            return bool(in_zone[cell])
        x, y = float(line_end[0]), float(line_end[1])
        return x <= BOX_EDGE_PX or y <= BOX_EDGE_PX or x >= width - BOX_EDGE_PX or y >= height - BOX_EDGE_PX

    @staticmethod
    def _clip(base: np.ndarray, direction: np.ndarray, t0: float, t1: float, width: float,
              height: float) -> tuple[float, float] | None:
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
