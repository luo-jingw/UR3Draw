"""Make Me a Hanzi `graphics.txt` as a glyph source.

`graphics.txt` holds one JSON object per line with `character`, `strokes` (SVG path data of each stroke outline) and
`medians` (each stroke's median as a list of [x, y] points in writing direction). Both use a 1024 box whose
upper-left corner is (0, 900) and lower-right corner is (1024, -124), y decreasing downward. The em box coordinates
are x / 1024 and (900 - y) / 1024. Strokes are in PRC stroke order.

The file is read once at construction; a glyph's paths are parsed when it is requested.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glyph_sources.bezier_sampler import BezierSampler
from glyph_sources.glyph import Glyph, GlyphStroke
from glyph_sources.svg_ring_path import SvgRingPath

BOX_UNITS: float = 1024.0
BOX_TOP: float = 900.0
OUTLINE_STEP_EM: float = 0.01   # maximum flattening step of the outline curves, em


@dataclass(frozen=True)
class _RawGlyph:
    strokes: tuple[str, ...]
    medians: tuple[tuple[tuple[float, float], ...], ...]


class MakeMeAHanziSource:
    font: str = "makemeahanzi"

    def __init__(self, graphics_path: Path) -> None:
        self._raw: dict[str, _RawGlyph] = {}
        with graphics_path.open(encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                strokes = tuple(str(s) for s in entry["strokes"])
                medians = tuple(tuple((float(p[0]), float(p[1])) for p in m) for m in entry["medians"])
                if len(strokes) != len(medians):
                    raise ValueError(f"{entry['character']!r}: {len(strokes)} strokes but {len(medians)} medians")
                self._raw[str(entry["character"])] = _RawGlyph(strokes, medians)
        self._path = SvgRingPath(BezierSampler(OUTLINE_STEP_EM * BOX_UNITS))

    def chars(self) -> list[str]:
        """Characters in file order."""
        return list(self._raw)

    def glyph(self, char: str) -> Glyph:
        raw = self._raw[char]
        strokes = tuple(
            GlyphStroke(outline=self._to_em(self._path.vertices(d)), median=self._to_em(np.array(m, dtype=float)))
            for d, m in zip(raw.strokes, raw.medians))
        return Glyph(char=char, font=self.font, strokes=strokes)

    @staticmethod
    def _to_em(points: np.ndarray) -> np.ndarray:
        return np.stack([points[:, 0] / BOX_UNITS, (BOX_TOP - points[:, 1]) / BOX_UNITS], axis=1)
