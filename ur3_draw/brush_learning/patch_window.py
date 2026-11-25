"""Ink and target patches around the handle for the per-step residual policy (numpy).

A patch is a window of `PATCH_MM` around the handle at `PATCH_PX_PER_MM`, rows down and columns right as on the
canvas; each patch pixel is the mean of the canvas pixels it covers (`pooled`: the stepper's raster blocks), the window
clipped to the canvas (zeros outside, `crop`). The window's pixel grid is fixed to the canvas: its first pixel is the
patch pixel that contains the handle minus PATCH_PX / 2 (`window_origin`), so the handle lies in the central patch
pixel.
"""

import numpy as np

PATCH_MM: float = 40.0
PATCH_PX_PER_MM: float = 2.0
PATCH_PX: int = int(PATCH_MM * PATCH_PX_PER_MM)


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
