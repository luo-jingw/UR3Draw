"""Stroke-segmented glyph records and the glyph source protocol.

Coordinates are in the em box [0, 1]^2 with x to the right and y down: (0, 0) is the top-left corner of the em box,
(1, 1) the bottom-right corner.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class GlyphStroke:
    outline: np.ndarray        # (N, 2) float64 closed polygon, em box; the last vertex connects to the first
    median: np.ndarray         # (M, 2) float64 polyline in writing direction, em box, M >= 2


@dataclass(frozen=True)
class Glyph:
    char: str
    font: str                  # source id
    strokes: tuple[GlyphStroke, ...]   # writing order


class GlyphSource(Protocol):
    font: str

    def chars(self) -> list[str]: ...

    def glyph(self, char: str) -> Glyph: ...
