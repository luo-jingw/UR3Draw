"""Metrics of an ink mask against a glyph mask around given stroke end points, on the grid of a `PaperRaster` (the grid
of `arrays/paper_mask`; a pixel is ink when its value is `INK`).

End points are inputs: continuous (row, column) raster coordinates in which pixel (i, j) has its centre at
(i + 0.5, j + 0.5) (`PaperRaster.world_to_px`). This module does not compute or extend medians.

The disc of an end point p with radius R (px) holds the raster pixels whose centre c satisfies |c - p| <= R; pixels
outside the raster are not part of it.

- `stroke_end_overlap(ink_mask, glyph_mask, end_points_px, radius_px)` -> `EndOverlap`: per end point, with G the
  glyph pixels and I the ink pixels in its disc: iou = |I and G| / |I or G|, precision = |I and G| / |I|,
  recall = |I and G| / |G|, each 0 when its denominator is 0, and the four pixel counts (for pooling).
- Crossings. The disc of an end can hold other strokes (crossings, junctions, short neighbouring strokes). The glyph
  reference decides how they count:
  - whole glyph: `glyph_mask` is the union of the stroke outlines (`GlyphRasterizer.mask`) and `ink_mask` the
    recorded ink. Ink on any stroke counts as on the glyph; pixels of other strokes that are not inked count as missed.
  - own stroke: `glyph_mask` is the stroke's own outline (`GlyphRasterizer.stroke_masks`) and `ink_mask` is
    `own_stroke_ink(ink_mask, glyph_mask, stroke_mask)` with the union as its `glyph_mask`: the ink with the pixels
    inside another stroke's outline and outside the own outline cleared. Those pixels then count neither as ink nor
    as glyph, so the disc is in effect reduced by them. Ink on the own outline counts whichever stroke laid it.
- `start_end_similarity(ink_mask, glyph_mask, end_point_px, radius_px, sectors)`: S3 of Wang & Min 2021 (王玉卓,
  闵华松, 基于毛笔建模的机器人书法系统, 智能系统学报 16(4): 707-716, 10.11992/tis.202006033, Section 2.3).
  - Each mask's contour pixels inside the disc are counted: mask pixels with at least one 4-neighbour outside the
    mask (pixels beyond the raster are outside).
  - The pixels are assigned to `sectors` = n equal angular sectors by the angle a = atan2(row - p_row, col - p_col)
    mod 2 pi of their centre about the end point; sector k covers [2 pi k / n, 2 pi (k + 1) / n), with sector 0
    starting at raster +column (world +y).
  - The feature X = (x_1, ..., x_n, x_(n+1)) holds the count per sector and their total.
  - S3 = X . X' / (|X| |X'|), with X of the glyph and X' of the ink, Euclidean norms; 0 when either has no contour
    pixel in the disc.
  - The paper prints the denominator as sqrt(sum x_i) sqrt(sum x'_i). The Euclidean norms make S3 the cosine
    similarity the paper names.
  - The paper's S3 of a stroke is the mean of the values at its start and its end. The paper does not state n or r.
  - Because of the total x_(n+1), two non-empty regions with disjoint sector counts do not score 0. For equal
    totals spread evenly over k sectors each, S3 = k / (k + 1).
- Width against distance from an end:
  - `EndWidthProbe(probe, spacing, reach).stations(median_xy, from_tail)`: stations on a given median polyline
    (world m) every `spacing` of arc length from its first point (from_tail False) or its last point (True), up to
    min(`reach`, L / 2) (L the polyline length), so the stations of the two ends of a polyline do not overlap. The
    normal at a station is perpendicular to the chord from arc length s - `spacing` to s + `spacing` (clipped to
    [0, L]).
  - `EndWidthProbe.widths(mask, stations)`: the width of the run of `mask` through each station across the median:
    the `StrokeWidthProbe` run when the station's own pixel is `INK` (that run contains the station), 0 otherwise.
    A station that is not inked thus has ink width 0 instead of the width of a nearby run.
  - `end_width_profile(ink_width, glyph_width, union_width, distance, bin_edges, crossing_margin)` ->
    `EndWidthProfile`: the error ink width - glyph width (the stroke's own outline) binned by the distance from the
    end. Stations outside their own outline (glyph width 0) and stations at a crossing (union width - glyph width >
    `crossing_margin`) are excluded and counted. Bins are [e_b, e_(b+1)), the last one closed.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.stroke_width import StrokeWidthProbe
from ur3_draw.brush.paper_raster import INK


@dataclass(frozen=True)
class EndOverlap:
    """Per end point, in the order of `end_points_px`."""
    iou: np.ndarray  # (E,)
    precision: np.ndarray  # (E,)
    recall: np.ndarray  # (E,)
    glyph_px: np.ndarray  # (E,) int, |G| in the disc
    ink_px: np.ndarray  # (E,) int, |I| in the disc
    both_px: np.ndarray  # (E,) int, |I and G| in the disc
    disc_px: np.ndarray  # (E,) int, pixels of the disc inside the raster

    @staticmethod
    def concatenate(parts: list["EndOverlap"]) -> "EndOverlap":
        """The ends of `parts` in order, as one `EndOverlap`."""
        return EndOverlap(iou=np.concatenate([p.iou for p in parts]),
                          precision=np.concatenate([p.precision for p in parts]),
                          recall=np.concatenate([p.recall for p in parts]),
                          glyph_px=np.concatenate([p.glyph_px for p in parts]),
                          ink_px=np.concatenate([p.ink_px for p in parts]),
                          both_px=np.concatenate([p.both_px for p in parts]),
                          disc_px=np.concatenate([p.disc_px for p in parts]))


@dataclass(frozen=True)
class EndStations:
    xy: np.ndarray  # (K, 2) world m, on the median
    normal: np.ndarray  # (K, 2) unit, across the median
    distance: np.ndarray  # (K,) m of arc length from the end


@dataclass(frozen=True)
class EndWidthProfile:
    bin_edges: np.ndarray  # (B + 1,) m of distance from the end
    stations: np.ndarray  # (B,) int, stations counted in the bin
    inked_share: np.ndarray  # (B,) share of the counted stations with ink width > 0
    glyph_width: np.ndarray  # (B,) m, mean
    ink_width: np.ndarray  # (B,) m, mean
    mean_error: np.ndarray  # (B,) m, mean of ink width - glyph width
    mean_abs_error: np.ndarray  # (B,) m
    outside: int  # stations excluded because they lie outside their own outline
    crossing: int  # stations excluded at a crossing


@dataclass(frozen=True)
class _Disc:
    rows: slice
    cols: slice
    inside: np.ndarray  # (h, w) bool, pixel centre within the radius
    d_row: np.ndarray  # (h, w) pixel centre row - end point row
    d_col: np.ndarray  # (h, w)


def _disc(shape: tuple[int, int], point_px: np.ndarray, radius_px: float) -> _Disc:
    rows, cols = shape
    p = np.asarray(point_px, dtype=float).reshape(2)
    r0 = max(0, int(np.ceil(p[0] - radius_px - 0.5)))
    r1 = min(rows, int(np.floor(p[0] + radius_px - 0.5)) + 1)
    c0 = max(0, int(np.ceil(p[1] - radius_px - 0.5)))
    c1 = min(cols, int(np.floor(p[1] + radius_px - 0.5)) + 1)
    r1, c1 = max(r0, r1), max(c0, c1)
    d_row = (np.arange(r0, r1, dtype=float) + 0.5 - p[0])[:, None] * np.ones((1, c1 - c0))
    d_col = np.ones((r1 - r0, 1)) * (np.arange(c0, c1, dtype=float) + 0.5 - p[1])[None, :]
    inside = d_row * d_row + d_col * d_col <= radius_px * radius_px
    return _Disc(rows=slice(r0, r1), cols=slice(c0, c1), inside=inside, d_row=d_row, d_col=d_col)


def _check_shapes(ink_mask: np.ndarray, glyph_mask: np.ndarray) -> None:
    if np.shape(ink_mask) != np.shape(glyph_mask) or np.ndim(ink_mask) != 2:
        raise ValueError(f"ink mask {np.shape(ink_mask)}, glyph mask {np.shape(glyph_mask)}")


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Elementwise numerator / denominator, 0 where the denominator is 0."""
    out = np.zeros(len(numerator))
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def stroke_end_overlap(ink_mask: np.ndarray, glyph_mask: np.ndarray, end_points_px: np.ndarray,
                       radius_px: float) -> EndOverlap:
    """`ink_mask`, `glyph_mask` (H, W) on the same raster grid; `end_points_px` (E, 2) continuous (row, column)."""
    _check_shapes(ink_mask, glyph_mask)
    points = np.asarray(end_points_px, dtype=float).reshape(-1, 2)
    counts = np.zeros((len(points), 4), dtype=np.int64)
    for e, p in enumerate(points):
        disc = _disc(np.shape(ink_mask), p, radius_px)
        ink = (np.asarray(ink_mask)[disc.rows, disc.cols] == INK) & disc.inside
        glyph = (np.asarray(glyph_mask)[disc.rows, disc.cols] == INK) & disc.inside
        counts[e] = (np.count_nonzero(glyph), np.count_nonzero(ink), np.count_nonzero(ink & glyph),
                     np.count_nonzero(disc.inside))
    g, i, b = counts[:, 0], counts[:, 1], counts[:, 2]
    return EndOverlap(iou=_ratio(b, i + g - b), precision=_ratio(b, i), recall=_ratio(b, g), glyph_px=g, ink_px=i,
                      both_px=b, disc_px=counts[:, 3])


def own_stroke_ink(ink_mask: np.ndarray, glyph_mask: np.ndarray, stroke_mask: np.ndarray) -> np.ndarray:
    """(H, W) uint8, `INK` / 0: the ink without the pixels that lie inside the glyph (`glyph_mask`, the union of the
    stroke outlines) and outside the stroke's own outline (`stroke_mask`); the ink mask of the own-stroke reference."""
    _check_shapes(ink_mask, glyph_mask)
    _check_shapes(ink_mask, stroke_mask)
    other = (np.asarray(glyph_mask) == INK) & ~(np.asarray(stroke_mask) == INK)
    return np.where((np.asarray(ink_mask) == INK) & ~other, INK, 0).astype(np.uint8)


def _sector_feature(mask: np.ndarray, disc: _Disc, sectors: int) -> np.ndarray:
    """(sectors + 1,) contour pixels of `mask` in the disc per angular sector, then their total."""
    rows, cols = np.shape(mask)
    r0, r1, c0, c1 = disc.rows.start, disc.rows.stop, disc.cols.start, disc.cols.stop
    padded = np.zeros((r1 - r0 + 2, c1 - c0 + 2), dtype=bool)  # one pixel around the window; beyond the raster: out
    a0, a1, b0, b1 = max(0, r0 - 1), min(rows, r1 + 1), max(0, c0 - 1), min(cols, c1 + 1)
    padded[a0 - (r0 - 1):a1 - (r0 - 1), b0 - (c0 - 1):b1 - (c0 - 1)] = np.asarray(mask)[a0:a1, b0:b1] == INK
    core = padded[1:-1, 1:-1]
    interior = core & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    contour = core & ~interior & disc.inside
    angle = np.mod(np.arctan2(disc.d_row[contour], disc.d_col[contour]), 2.0 * np.pi)
    sector = np.minimum(sectors - 1, np.floor(angle * sectors / (2.0 * np.pi)).astype(np.int64))
    counts = np.bincount(sector, minlength=sectors).astype(float)
    return np.r_[counts, counts.sum()]


def start_end_similarity(ink_mask: np.ndarray, glyph_mask: np.ndarray, end_point_px: np.ndarray, radius_px: float,
                         sectors: int) -> float:
    """S3 of one end point (2,) continuous (row, column); `sectors` >= 1."""
    _check_shapes(ink_mask, glyph_mask)
    if sectors < 1:
        raise ValueError(f"sectors {sectors}, expected >= 1")
    disc = _disc(np.shape(ink_mask), end_point_px, radius_px)
    x = _sector_feature(glyph_mask, disc, sectors)
    y = _sector_feature(ink_mask, disc, sectors)
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y) / norm if norm > 0.0 else 0.0


class EndWidthProbe:
    def __init__(self, probe: StrokeWidthProbe, spacing: float, reach: float) -> None:
        """`spacing`, `reach`: m of arc length."""
        self.probe = probe
        self.spacing = spacing
        self.reach = reach

    def stations(self, median_xy: np.ndarray, from_tail: bool) -> EndStations:
        """Stations of the polyline `median_xy` (M, 2) world m, measured from its first point, or from its last
        point when `from_tail`."""
        p = np.asarray(median_xy, dtype=float).reshape(-1, 2)
        if from_tail:
            p = p[::-1]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        length = float(arc[-1])
        if length <= 0.0:
            return EndStations(xy=np.zeros((0, 2)), normal=np.zeros((0, 2)), distance=np.zeros(0))
        distance = np.arange(0.0, min(self.reach, length / 2.0) + 1e-12, self.spacing)

        def at(s: np.ndarray) -> np.ndarray:
            return np.stack([np.interp(s, arc, p[:, 0]), np.interp(s, arc, p[:, 1])], axis=1)

        chord = at(np.minimum(distance + self.spacing, length)) - at(np.maximum(distance - self.spacing, 0.0))
        chord /= np.linalg.norm(chord, axis=1, keepdims=True)
        return EndStations(xy=at(distance), normal=np.stack([-chord[:, 1], chord[:, 0]], axis=1), distance=distance)

    def widths(self, mask: np.ndarray, stations: EndStations) -> np.ndarray:
        """(K,) m, run of `mask` (on the probe's raster grid) through each station, 0 where the station is not
        inked."""
        if len(stations.xy) == 0:
            return np.zeros(0)
        px = np.floor(self.probe.raster.world_to_px(stations.xy)).astype(np.int64)
        rows, cols = np.shape(mask)
        on = (px[:, 0] >= 0) & (px[:, 0] < rows) & (px[:, 1] >= 0) & (px[:, 1] < cols)
        inked = np.zeros(len(px), dtype=bool)
        inked[on] = np.asarray(mask)[px[on, 0], px[on, 1]] == INK
        width = np.zeros(len(px))
        if inked.any():
            width[inked] = self.probe.runs(mask, stations.xy[inked], stations.normal[inked]).width
        return width


def end_width_profile(ink_width: np.ndarray, glyph_width: np.ndarray, union_width: np.ndarray, distance: np.ndarray,
                      bin_edges: np.ndarray, crossing_margin: float) -> EndWidthProfile:
    """Per-station arrays (K,) in m (`EndWidthProbe.widths` of the ink, of the stroke's own outline and of the
    glyph union; `EndStations.distance`); `bin_edges` (B + 1,) m, increasing."""
    ink = np.asarray(ink_width, dtype=float)
    own = np.asarray(glyph_width, dtype=float)
    union = np.asarray(union_width, dtype=float)
    d = np.asarray(distance, dtype=float)
    edges = np.asarray(bin_edges, dtype=float)
    outside = own <= 0.0
    crossing = ~outside & (union - own > crossing_margin)
    keep = ~outside & ~crossing
    which = np.searchsorted(edges, d, side="right") - 1
    which[d == edges[-1]] = len(edges) - 2
    keep &= (which >= 0) & (which < len(edges) - 1)
    bins = len(edges) - 1
    error = ink - own
    nan = np.full(bins, np.nan)
    stations = np.zeros(bins, dtype=np.int64)
    inked, glyph, inked_w, mean, mean_abs = nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy()
    for b in range(bins):
        sel = keep & (which == b)
        stations[b] = int(sel.sum())
        if stations[b]:
            inked[b] = float(np.mean(ink[sel] > 0.0))
            glyph[b] = float(np.mean(own[sel]))
            inked_w[b] = float(np.mean(ink[sel]))
            mean[b] = float(np.mean(error[sel]))
            mean_abs[b] = float(np.mean(np.abs(error[sel])))
    return EndWidthProfile(bin_edges=edges, stations=stations, inked_share=inked, glyph_width=glyph,
                           ink_width=inked_w, mean_error=mean, mean_abs_error=mean_abs, outside=int(outside.sum()),
                           crossing=int(crossing.sum()))
