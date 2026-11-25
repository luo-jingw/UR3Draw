"""Observation of the stroke policy, from the brush stepper (numpy) and as tensors for imagination.

Parts (`PolicyObservation`):
- `state` (STATE_DIM): the stepper's state vector (pressed, contact - handle, deflection, press level, depth);
- `previous_action` (3): the last action (zeros at the start);
- `reference` (2 * LOOKAHEAD + 2): the next `LOOKAHEAD` reference points every `LOOKAHEAD_SPACING_MM` from the
  progress (`ProgressTracker.lookahead`), relative to the handle, the remaining arc length (mm) and the stroke's
  target width (`stroke_width_mm`, mm);
- `patches` (2, PATCH_PX, PATCH_PX): the ink and the target in a window of `PATCH_MM` around the handle at
  `PATCH_PX_PER_MM`, rows down and columns right as on the canvas; each patch pixel is the mean of the canvas pixels
  it covers (the stepper's raster at 4 px/mm: 2 x 2), the window clipped to the canvas (zeros outside).

The window's pixel grid is fixed to the canvas: its first pixel is the patch pixel that contains the handle minus
PATCH_PX / 2, so the handle lies in the central patch pixel. `vector_of` concatenates state, previous
action and reference divided by `VECTOR_SCALE`.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.world_model import POS_SCALE

LOOKAHEAD: int = 10
LOOKAHEAD_SPACING_MM: float = 2.0
PATCH_MM: float = 40.0
PATCH_PX_PER_MM: float = 2.0
PATCH_PX: int = int(PATCH_MM * PATCH_PX_PER_MM)
VECTOR_DIM: int = STATE_DIM + 3 + 2 * LOOKAHEAD + 2
# divisor of each vector entry: state (pressed, contact x, y, deflection x, y, press, depth, lean x, y), previous
# action, reference
VECTOR_SCALE: np.ndarray = np.concatenate([[1.0, POS_SCALE, POS_SCALE, 1.0, 1.0, 1.0, POS_SCALE, 1.0, 1.0],
                                           [3.0, 3.0, 1.0],
                                           np.full(2 * LOOKAHEAD + 2, POS_SCALE)]).astype(np.float32)


@dataclass(frozen=True)
class PolicyObservation:
    state: np.ndarray
    previous_action: np.ndarray
    reference: np.ndarray
    patches: np.ndarray  # (2, PATCH_PX, PATCH_PX) float32 in [0, 1]

    def vector(self) -> np.ndarray:
        return vector_of(self.state, self.previous_action, self.reference)


def vector_of(state: np.ndarray, previous_action: np.ndarray, reference: np.ndarray) -> np.ndarray:
    raw = np.concatenate([np.asarray(state, np.float32), np.asarray(previous_action, np.float32),
                          np.asarray(reference, np.float32)])
    return (raw / VECTOR_SCALE).astype(np.float32)


def window_origin(handle_mm: np.ndarray) -> np.ndarray:
    """(2,) int: patch-grid (row, col) of the window's first pixel for a handle at (x, y) mm."""
    centre = np.floor(np.asarray(handle_mm)[::-1] * PATCH_PX_PER_MM).astype(np.int64)
    return centre - PATCH_PX // 2


def pooled(canvas: np.ndarray, canvas_px_per_mm: float) -> np.ndarray:
    """Canvas raster (H, W) -> (H / f, W / f) float32 means over f x f blocks, f = canvas px per patch px."""
    f = int(round(canvas_px_per_mm / PATCH_PX_PER_MM))
    h, w = canvas.shape[0] // f, canvas.shape[1] // f
    return canvas[:h * f, :w * f].reshape(h, f, w, f).astype(np.float32).mean(axis=(1, 3))


def crop(grid: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """(H, W) patch-resolution grid -> (PATCH_PX, PATCH_PX) window at `origin`, zeros outside."""
    out = np.zeros((PATCH_PX, PATCH_PX), dtype=np.float32)
    r0, c0 = int(origin[0]), int(origin[1])
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + PATCH_PX, grid.shape[0]), min(c0 + PATCH_PX, grid.shape[1])
    if re > rs and ce > cs:
        out[rs - r0:re - r0, cs - c0:ce - c0] = grid[rs:re, cs:ce]
    return out


def reference_features(lookahead_mm: np.ndarray, handle_mm: np.ndarray, remaining_mm: float,
                       width_mm: float) -> np.ndarray:
    return np.concatenate([(lookahead_mm - handle_mm[None, :]).reshape(-1), [remaining_mm, width_mm]]
                          ).astype(np.float32)
