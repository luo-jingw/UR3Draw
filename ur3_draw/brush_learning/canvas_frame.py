"""Glyph-canvas frame of the brush-learning loop and its map to world coordinates.

Canvas frame: millimetres, x to the right and y down, as a glyph on the page seen from the top camera; the canvas is
the square [0, size] x [0, size] mm. World frame (the footprint models' frame, metres): world x = canvas y / 1000,
world y = canvas x / 1000, so the paper raster's rows (world +x) run down the canvas and its columns (world +y) to the
right, and the raster is the canvas image as seen (view right = world +y, view down = world +x, as in the scene's top
view). Directions map the same way without the scale.
"""

import numpy as np

MM_PER_M: float = 1000.0


class CanvasFrame:
    @staticmethod
    def to_world(xy_mm: np.ndarray) -> np.ndarray:
        """(..., 2) canvas mm -> (..., 2) world m."""
        p = np.asarray(xy_mm, dtype=float)
        return p[..., ::-1] / MM_PER_M

    @staticmethod
    def to_canvas(xy_world: np.ndarray) -> np.ndarray:
        """(..., 2) world m -> (..., 2) canvas mm."""
        p = np.asarray(xy_world, dtype=float)
        return p[..., ::-1] * MM_PER_M

    @staticmethod
    def direction_to_canvas(v_world: np.ndarray) -> np.ndarray:
        """(..., 2) world direction -> (..., 2) canvas direction (same length)."""
        return np.asarray(v_world, dtype=float)[..., ::-1]
