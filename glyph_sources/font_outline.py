"""TrueType / OpenType outline rings of a character, in the em box.

The em box of a font is its OS/2 typographic box: x_em = x / unitsPerEm, y_em = (sTypoAscender - y) / unitsPerEm.
The reader requires sTypoAscender - sTypoDescender = unitsPerEm, which holds for the CJK fonts this project uses
(880 / -120 at 1000 units per em, the ideographic em box). Rings are filled with the nonzero winding rule, the rule
of both TrueType and CFF outlines. Curves are flattened with `BezierSampler`; components are decomposed.

A variable font is read at the given axis location, as (axis tag, user-space value) pairs; an empty location reads
the default instance.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from fontTools.ttLib.ttGlyphSet import _TTGlyphSet

from glyph_sources.bezier_sampler import BezierSampler

OUTLINE_STEP_EM: float = 0.01   # maximum flattening step of the outline curves, em


@dataclass(frozen=True)
class FontOutline:
    char: str
    rings: tuple[np.ndarray, ...]   # (N_k, 2) float64 closed rings, em box, nonzero winding rule


class _RingPen(BasePen):
    """Collects flattened closed contours in font units."""

    def __init__(self, glyph_set: _TTGlyphSet, sampler: BezierSampler) -> None:
        super().__init__(glyph_set)
        self.sampler = sampler
        self.rings: list[np.ndarray] = []
        self._points: list[np.ndarray] = []

    def _moveTo(self, pt: tuple[float, float]) -> None:
        self._points = [np.array([pt], dtype=float)]

    def _lineTo(self, pt: tuple[float, float]) -> None:
        self._points.append(np.array([pt], dtype=float))

    def _qCurveToOne(self, pt1: tuple[float, float], pt2: tuple[float, float]) -> None:
        start = self._points[-1][-1]
        self._points.append(self.sampler.quadratic(start, np.array(pt1, dtype=float), np.array(pt2, dtype=float)))

    def _curveToOne(self, pt1: tuple[float, float], pt2: tuple[float, float], pt3: tuple[float, float]) -> None:
        start = self._points[-1][-1]
        self._points.append(self.sampler.cubic(start, np.array(pt1, dtype=float), np.array(pt2, dtype=float),
                                               np.array(pt3, dtype=float)))

    def _closePath(self) -> None:
        self._finish()

    def _endPath(self) -> None:
        self._finish()

    def _finish(self) -> None:
        ring = np.concatenate(self._points, axis=0)
        if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        if len(ring) >= 3:
            self.rings.append(ring)
        self._points = []


class FontOutlineReader:
    def __init__(self, path: Path, font_number: int, variation: tuple[tuple[str, float], ...]) -> None:
        self.path = path
        self._font = TTFont(path, fontNumber=font_number, lazy=True)
        units = float(self._font["head"].unitsPerEm)
        os2 = self._font["OS/2"]
        if os2.sTypoAscender - os2.sTypoDescender != units:
            raise ValueError(f"{path}: typo box {os2.sTypoAscender}..{os2.sTypoDescender} is not {units} units")
        self.units_per_em = units
        self.ascender = float(os2.sTypoAscender)
        location = {tag: value for tag, value in variation}
        self._glyph_set = self._font.getGlyphSet(location=location) if location else self._font.getGlyphSet()
        self._cmap: dict[int, str] = self._font.getBestCmap()
        self._sampler = BezierSampler(OUTLINE_STEP_EM * units)

    def chars(self) -> list[str]:
        """Characters of the font's best cmap, in code point order."""
        return [chr(code) for code in sorted(self._cmap)]

    def outline(self, char: str) -> FontOutline:
        """Outline rings of `char`; KeyError when the font does not map it. Rings may be empty (a blank glyph)."""
        name = self._cmap[ord(char)]
        pen = _RingPen(self._glyph_set, self._sampler)
        self._glyph_set[name].draw(pen)
        rings = tuple(np.stack([ring[:, 0] / self.units_per_em, (self.ascender - ring[:, 1]) / self.units_per_em],
                               axis=1) for ring in pen.rings)
        return FontOutline(char=char, rings=rings)
