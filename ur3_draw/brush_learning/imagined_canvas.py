"""Batched canvases for imagined rollouts (torch): soft ink and target at the patch resolution
(`PATCH_PX_PER_MM`), padded by `PAD_MM` on every side so that every window around a handle on the canvas lies
inside; the window crops for the policy's patches and for the world model's ink, and the ink update.

Grid: cell (i, j) covers canvas mm [j / f - PAD_MM, (j + 1) / f - PAD_MM) in x and the same in y with i, f = px per mm;
its centre is the query point of the ink. A window of side n cells for a handle at (x, y) starts at cell
floor((y, x) * f) + PAD_MM * f - n / 2, as `policy_observation.window_origin`.

`ink_window(handle)` returns the flat cell indices of the `INK_WINDOW_PX` window and the query points relative to the
handle; `write(ink, index, values)` replaces those cells (out of place, differentiable).
"""

import numpy as np
import torch

from ur3_draw.brush_learning.policy_observation import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.brush_learning.world_model import WINDOW_MM

PAD_MM: float = 28.0
INK_WINDOW_PX: int = int(2 * WINDOW_MM * PATCH_PX_PER_MM)


class CanvasGrid:
    def __init__(self, canvas_mm: float, device: torch.device) -> None:
        self.f = PATCH_PX_PER_MM
        self.pad_px = int(PAD_MM * self.f)
        self.side = int(round(canvas_mm * self.f)) + 2 * self.pad_px
        self.device = device

    def pad(self, grid: np.ndarray) -> np.ndarray:
        """Canvas-sized patch-resolution grid (H, W) -> padded (side, side)."""
        out = np.zeros((self.side, self.side), dtype=grid.dtype)
        p = self.pad_px
        out[p:p + grid.shape[0], p:p + grid.shape[1]] = grid
        return out

    def _origin(self, handle: torch.Tensor, n: int) -> torch.Tensor:
        """(B, 2) handle mm (x, y) -> (B, 2) long (row, col) of the first cell of an n-cell window."""
        rc = torch.floor(handle.detach().flip(-1) * self.f).long() + self.pad_px - n // 2
        return rc.clamp(0, self.side - n)

    def _index(self, origin: torch.Tensor, n: int) -> torch.Tensor:
        ar = torch.arange(n, device=self.device)
        rows = origin[:, 0:1] + ar[None, :]
        cols = origin[:, 1:2] + ar[None, :]
        return (rows[:, :, None] * self.side + cols[:, None, :]).reshape(len(origin), n * n)

    def patches(self, ink: torch.Tensor, target: torch.Tensor, handle: torch.Tensor) -> torch.Tensor:
        """(B, side * side) x 2, (B, 2) -> (B, 2, PATCH_PX, PATCH_PX)."""
        idx = self._index(self._origin(handle, PATCH_PX), PATCH_PX)
        a = torch.gather(ink, 1, idx).reshape(-1, PATCH_PX, PATCH_PX)
        b = torch.gather(target, 1, idx).reshape(-1, PATCH_PX, PATCH_PX)
        return torch.stack([a, b], dim=1)

    def ink_window(self, handle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 2) -> flat indices (B, n * n) and query points (B, n * n, 2) mm relative to the handle."""
        n = INK_WINDOW_PX
        origin = self._origin(handle, n)
        idx = self._index(origin, n)
        ar = torch.arange(n, device=self.device, dtype=handle.dtype)
        ys = (origin[:, 0:1].to(handle.dtype) + ar[None, :] + 0.5 - self.pad_px) / self.f
        xs = (origin[:, 1:2].to(handle.dtype) + ar[None, :] + 0.5 - self.pad_px) / self.f
        q = torch.stack([xs[:, None, :].expand(-1, n, n), ys[:, :, None].expand(-1, n, n)], dim=-1).reshape(-1, n * n,
                                                                                                         2)
        return idx, q - handle[:, None, :]

    @staticmethod
    def write(ink: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return ink.scatter(1, index, values)
