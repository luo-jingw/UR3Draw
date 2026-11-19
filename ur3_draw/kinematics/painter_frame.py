"""The UR3 painter frame: origin at the drawing arm's base position, axes equal to the world axes.

Points convert between frames by a constant translation, so `pen_tip_world - pen_tip_painter` is the same at every
step, as BURGER's canonical contract requires.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PainterFrame:
    origin_world: np.ndarray  # (3,) m, drawing-arm base position

    def to_world(self, p: np.ndarray) -> np.ndarray:
        """(3,) or (N, 3) painter frame -> world."""
        return np.asarray(p, dtype=float) + self.origin_world

    def to_painter(self, p: np.ndarray) -> np.ndarray:
        """(3,) or (N, 3) world -> painter frame."""
        return np.asarray(p, dtype=float) - self.origin_world
