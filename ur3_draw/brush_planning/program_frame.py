"""The stroke program's glyph frame (millimetres) against the UR3 painter frame (metres), converted exactly.

`ProgramFrame(placement, paper_top_z)`: glyph-frame x_mm, y_mm (origin at the em box's top-left corner, x right and
y down in the top-down view) and the press depth depth_mm (below the paper top, negative above it) against painter
metres:

    painter x = top-left x + y_mm / 1000,   painter y = top-left y + x_mm / 1000,   z = paper top - depth_mm / 1000.

Exactness. The program's positions and depths are decimals (`Decimal`). The placement's top-left corner and the paper
top are taken as the shortest decimals of their floats (`repr`), the sums are formed in decimal arithmetic without
rounding (`stroke_program.EXACT`, 80 significant digits) and each result is rounded once to float64 (`float(Decimal)`
rounds correctly). The inverse (`glyph_xy`, `depth_mm`) forms the decimal difference to the shortest decimal of a
painter float, also without rounding, so `painter_xy(glyph_xy(p)) == p` and `painter_z(depth_mm(z)) == z` for every
float. Millimetres held as float64 cannot do this: a float near 35 mm resolves 7e-18 m, coarser than the painter floats
near y = 0, and dividing by 1000 alone misses about 2 % of the floats of every binade.

`metres(mm)` converts a length the same way (a float as its shortest decimal).
"""

from decimal import Decimal

import numpy as np

from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.stroke_program import EXACT, ProgramNumbers

THOUSAND: Decimal = Decimal(1000)


class ProgramFrame:
    def __init__(self, placement: GlyphPlacement, paper_top_z: float) -> None:
        self.placement = placement
        self.left_x = ProgramNumbers.decimal(float(placement.top_left_xy[0]))
        self.left_y = ProgramNumbers.decimal(float(placement.top_left_xy[1]))
        self.top = ProgramNumbers.decimal(float(paper_top_z))

    def painter_xy(self, x_mm: Decimal, y_mm: Decimal) -> np.ndarray:
        """(2,) painter m of the glyph-frame point."""
        return np.array([float(EXACT.add(self.left_x, EXACT.divide(y_mm, THOUSAND))),
                         float(EXACT.add(self.left_y, EXACT.divide(x_mm, THOUSAND)))])

    def painter_z(self, depth_mm: Decimal) -> float:
        """Painter z (m) of a press depth below the paper top."""
        return float(EXACT.subtract(self.top, EXACT.divide(depth_mm, THOUSAND)))

    def glyph_xy(self, painter_xy: np.ndarray) -> tuple[Decimal, Decimal]:
        """Glyph-frame (x_mm, y_mm) of a painter point (2,), exact: `painter_xy` gives the point back."""
        px = ProgramNumbers.decimal(float(painter_xy[0]))
        py = ProgramNumbers.decimal(float(painter_xy[1]))
        return (EXACT.multiply(EXACT.subtract(py, self.left_y), THOUSAND),
                EXACT.multiply(EXACT.subtract(px, self.left_x), THOUSAND))

    def depth_mm(self, z: float) -> Decimal:
        """Press depth (mm) of a painter z, exact: `painter_z` gives z back."""
        return EXACT.multiply(EXACT.subtract(self.top, ProgramNumbers.decimal(float(z))), THOUSAND)

    def glyph_xy_float(self, painter_xy: np.ndarray) -> np.ndarray:
        """(N, 2) glyph-frame mm of (N, 2) painter points, in floats (for drawing and geometry)."""
        p = np.asarray(painter_xy, dtype=float).reshape(-1, 2)
        tl = np.asarray(self.placement.top_left_xy, dtype=float)
        return 1e3 * np.stack([p[:, 1] - tl[1], p[:, 0] - tl[0]], axis=1)

    @staticmethod
    def metres(mm: float | Decimal) -> float:
        """A length in mm as m, through decimals (0.5 mm -> the float 0.0005)."""
        return float(EXACT.divide(ProgramNumbers.decimal(mm), THOUSAND))

    @staticmethod
    def millimetres(m: float) -> Decimal:
        """A length in m as an exact decimal of mm (`metres` gives m back)."""
        return EXACT.multiply(ProgramNumbers.decimal(float(m)), THOUSAND)
