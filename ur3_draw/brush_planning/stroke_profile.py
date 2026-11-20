"""Width profile of a glyph stroke along its median, in the UR3 painter frame.

`StrokeProfiler.samples(stroke, placement, spacing)`:
1. The median and the outline are placed on the paper (`GlyphPlacement.to_painter`).
2. The median polyline is resampled at N = max(2, ceil(L / spacing) + 1) points evenly spaced in arc length, from
   its first to its last point (L its length), so consecutive samples are L / (N - 1) <= `spacing` apart.
3. The half-width at each sample is its distance to the stroke's own outline polygon (the radius of the largest disc
   centred on the sample that does not cross the outline). Samples outside the outline also get their distance to
   it.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import GlyphStroke
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

MIN_SAMPLES: int = 2
MIN_EDGE: float = 1e-15  # m^2, squared edge length below which an outline edge is a point


@dataclass(frozen=True)
class StrokeSamples:
    xy: np.ndarray  # (N, 2) UR3 painter m along the median, at most `spacing` apart
    half_width: np.ndarray  # (N,) m, distance to the outline


class StrokeProfiler:
    def samples(self, stroke: GlyphStroke, placement: GlyphPlacement, spacing: float) -> StrokeSamples:
        median = placement.to_painter(stroke.median)
        outline = placement.to_painter(stroke.outline)
        xy = StrokeProfiler.resample(median, spacing)
        return StrokeSamples(xy=xy, half_width=StrokeProfiler.outline_distance(xy, outline))

    @staticmethod
    def resample(polyline: np.ndarray, spacing: float) -> np.ndarray:
        """(M, 2) polyline -> (N, 2) points evenly spaced in arc length, at most `spacing` apart."""
        p = np.asarray(polyline, dtype=float)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(MIN_SAMPLES, int(np.ceil(arc[-1] / spacing - 1e-9)) + 1)
        s = np.linspace(0.0, arc[-1], n)
        return np.stack([np.interp(s, arc, p[:, 0]), np.interp(s, arc, p[:, 1])], axis=1)

    @staticmethod
    def outline_distance(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
        """(N,) distance of each of the (N, 2) points to the closed polygon `outline` (K, 2)."""
        a = np.asarray(outline, dtype=float)
        b = np.roll(a, -1, axis=0)
        ab = b - a
        length2 = np.maximum((ab * ab).sum(axis=1), MIN_EDGE)
        q = np.asarray(points, dtype=float)[:, None, :]
        t = np.clip(((q - a[None]) * ab[None]).sum(axis=2) / length2[None], 0.0, 1.0)
        nearest = a[None] + t[:, :, None] * ab[None]
        return np.linalg.norm(nearest - q, axis=2).min(axis=1)
