"""One stroke of a glyph design as its own SVG file.

`StrokeSvg(outline, median, label)`: the stroke's closed outline and its median in writing direction, both in the em
box [0, 1]^2 (x right, y down). `text()` writes an SVG with viewBox 0 0 `VIEWBOX` `VIEWBOX`: a `<title>` with the
label, `<path class="outline" d="M ... Z">` (straight segments) and `<polyline class="median" points="...">`.
`parse(text)` reads one back; the outline may also use the curves `SvgRingPath` reads (absolute M, L, Q, C, Z).
"""

import re
from dataclasses import dataclass

import numpy as np

from glyph_sources.bezier_sampler import BezierSampler
from glyph_sources.svg_ring_path import SvgRingPath

VIEWBOX: float = 1000.0
_OUTLINE = re.compile(r'<path\b[^>]*class="outline"[^>]*\bd="([^"]+)"', re.S)
_MEDIAN = re.compile(r'<polyline\b[^>]*class="median"[^>]*\bpoints="([^"]+)"', re.S)
_TITLE = re.compile(r"<title>(.*?)</title>", re.S)


@dataclass(frozen=True)
class StrokeSvg:
    outline: np.ndarray  # (N, 2) em, closed
    median: np.ndarray  # (M, 2) em, writing direction, M >= 2
    label: str

    def text(self) -> str:
        o = " L ".join(f"{x * VIEWBOX:.1f} {y * VIEWBOX:.1f}" for x, y in self.outline)
        m = " ".join(f"{x * VIEWBOX:.1f},{y * VIEWBOX:.1f}" for x, y in self.median)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEWBOX:g} {VIEWBOX:g}">\n'
                f"  <title>{self.label}</title>\n"
                f'  <path class="outline" d="M {o} Z" fill="black"/>\n'
                f'  <polyline class="median" points="{m}" fill="none" stroke="red" stroke-width="6"/>\n'
                f"</svg>\n")

    @staticmethod
    def parse(text: str) -> "StrokeSvg":
        outline = _OUTLINE.search(text)
        median = _MEDIAN.search(text)
        if outline is None or median is None:
            raise ValueError("stroke SVG needs a path of class 'outline' and a polyline of class 'median'")
        ring = SvgRingPath(BezierSampler(2.0)).vertices(outline.group(1).strip()) / VIEWBOX
        points = np.array([[float(v) for v in p.split(",")] for p in median.group(1).split()]) / VIEWBOX
        title = _TITLE.search(text)
        return StrokeSvg(outline=ring, median=points, label=title.group(1) if title else "")
