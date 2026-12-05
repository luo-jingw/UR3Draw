"""A glyph drawn as SVG: filled closed paths, read into a mask.

`GlyphSvg.read(text)` takes an SVG document whose `viewBox` is "x y w h" and whose `<path d="...">` elements hold one or
more closed subpaths, each in the subset `SvgRingPath` reads (absolute M, L, Q, C, Z). `mask(size)` fills all subpaths
with the nonzero rule (`RingRasterizer`) on a `size` x `size` raster over the square of side max(w, h) at the
viewBox's top-left corner (rows down). The mask is then normalised by `MaskNormaliser`.
"""

import re
from dataclasses import dataclass

import numpy as np

from glyph_sources.bezier_sampler import BezierSampler
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.svg_ring_path import SvgRingPath

_VIEWBOX = re.compile(r'viewBox\s*=\s*"([^"]+)"')
_PATH = re.compile(r'<path\b[^>]*\bd\s*=\s*"([^"]+)"', re.S)
_SUBPATH = re.compile(r"M[^M]*")
SAMPLE_STEP: float = 0.002  # em per flattened segment


@dataclass(frozen=True)
class GlyphSvg:
    rings: tuple[np.ndarray, ...]  # em box, (N, 2) each

    @staticmethod
    def read(text: str) -> "GlyphSvg":
        box = _VIEWBOX.search(text)
        if box is None:
            raise ValueError("SVG has no viewBox")
        x, y, w, h = (float(v) for v in box.group(1).replace(",", " ").split())
        side = max(w, h)
        parser = SvgRingPath(BezierSampler(SAMPLE_STEP * side))
        rings = []
        for d in _PATH.findall(text):
            for sub in _SUBPATH.findall(d.strip()):
                rings.append((parser.vertices(sub.strip()) - np.array([x, y])) / side)
        if not rings:
            raise ValueError("SVG has no path")
        return GlyphSvg(rings=tuple(rings))

    def mask(self, size: int) -> np.ndarray:
        return RingRasterizer(size).mask(list(self.rings))
