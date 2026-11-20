"""Placement of a glyph's em box on the paper, in the UR3 painter frame (metres, axes equal to the world axes).

The em box has x to the right and y down (`glyph_sources.glyph`). In the top-down view of the paper (`cam_high`,
`arrays/paper_mask`) view right is world +y and view down is world +x, so text reads upright when em x maps to
painter +y and em y to painter +x:

    painter x = top_left_x + size * em_y,   painter y = top_left_y + size * em_x.

`top_left_xy` is the painter point of the em corner (0, 0), shown at the top left of the view.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GlyphPlacement:
    top_left_xy: np.ndarray  # (2,) UR3 painter m of the em box corner shown at the top left of the view
    size: float  # m, em box side

    @staticmethod
    def centred(centre_xy: np.ndarray, size: float) -> "GlyphPlacement":
        """Em box of side `size` centred on the painter point `centre_xy` (2,)."""
        centre = np.asarray(centre_xy, dtype=float).reshape(2)
        return GlyphPlacement(top_left_xy=centre - size / 2.0, size=float(size))

    def to_painter(self, em: np.ndarray) -> np.ndarray:
        """(N, 2) em box points -> (N, 2) painter xy, m."""
        p = np.asarray(em, dtype=float).reshape(-1, 2)
        return self.top_left_xy[None, :] + self.size * p[:, ::-1]
