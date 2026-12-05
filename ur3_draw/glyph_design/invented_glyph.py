"""Invented glyphs as designs: a few strokes, each a cubic Bezier median with a width that changes from start to end.

`InventedGlyphs(settings).design(name, rng)` -> `GlyphDesign` with 2 to `max_strokes` strokes, in the em box:
- median: a cubic Bezier whose control points are uniform in the box less `margin`, redrawn until its chord is at
  least `min_chord`; sampled at `samples` points; written left to right when its chord spans more in x than in y,
  otherwise top to bottom (the habit of `MaskStrokes`), so that a stroke's shape decides its direction;
- width: linear from a start to an end width, both uniform in `width_em`;
- outline: the median offset by half the width to both sides, closed by half-circle caps of `cap_points` points.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.glyph_design.glyph_design import GlyphDesign
from ur3_draw.glyph_design.stroke_svg import StrokeSvg


@dataclass(frozen=True)
class InventedGlyphSettings:
    max_strokes: int = 5
    width_em: tuple[float, float] = (0.03, 0.10)
    margin: float = 0.1
    min_chord: float = 0.2
    samples: int = 40
    cap_points: int = 8


class InventedGlyphs:
    def __init__(self, settings: InventedGlyphSettings) -> None:
        self.s = settings

    def _median(self, rng: np.random.Generator) -> np.ndarray:
        s = self.s
        while True:
            c = rng.uniform(s.margin, 1.0 - s.margin, size=(4, 2))
            if np.linalg.norm(c[3] - c[0]) >= s.min_chord:
                break
        t = np.linspace(0.0, 1.0, s.samples)[:, None]
        u = 1.0 - t
        line = u ** 3 * c[0] + 3 * u * u * t * c[1] + 3 * u * t * t * c[2] + t ** 3 * c[3]
        chord = line[-1] - line[0]
        backwards = chord[0] < 0 if abs(chord[0]) > abs(chord[1]) else chord[1] < 0
        return line[::-1].copy() if backwards else line

    def _outline(self, median: np.ndarray, width: np.ndarray) -> np.ndarray:
        tangent = np.gradient(median, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        half = width[:, None] / 2.0
        left, right = median + half * normal, median - half * normal

        def cap(centre: np.ndarray, start: np.ndarray, radius: float) -> np.ndarray:
            a0 = np.arctan2(*(start - centre)[::-1])
            a = a0 - np.linspace(0.0, np.pi, self.s.cap_points + 2)[1:-1]
            return centre + radius * np.stack([np.cos(a), np.sin(a)], axis=1)

        return np.concatenate([left, cap(median[-1], left[-1], float(half[-1, 0])), right[::-1],
                               cap(median[0], right[0], float(half[0, 0]))])

    def design(self, name: str, rng: np.random.Generator) -> GlyphDesign:
        s = self.s
        strokes = []
        for k in range(int(rng.integers(2, s.max_strokes + 1))):
            median = self._median(rng)
            w0, w1 = rng.uniform(*s.width_em, size=2)
            width = np.linspace(w0, w1, len(median))
            strokes.append(StrokeSvg(outline=self._outline(median, width), median=median, label=f"invented:{name}#{k}"))
        return GlyphDesign(char=name, source="invented", strokes=tuple(strokes))
