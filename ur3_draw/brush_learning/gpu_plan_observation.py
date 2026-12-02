"""The plan-residual policy's observation for a batch of brushes in torch, from canvas-resolution ink (the GPU stepper's
raster or the differentiable stepper's soft ink).

- `vector` (B, PLAN_VECTOR_DIM): as `plan_observation.plan_vector` (state, previous action, the plan's next
  `PLAN_LOOKAHEAD` rows relative to the handle, clamped to each glyph's last row), divided by `PLAN_VECTOR_SCALE`;
- `context` (B, 2, PATCH_PX, PATCH_PX): ink and target over `PATCH_MM` at `PATCH_PX_PER_MM`, block means of the
  canvas raster, the window fixed to the pooled grid as `patch_window.window_origin` / `crop` place it (zeros outside
  the canvas): the patches of `PlanRollout`;
- `fovea` (B, 2, FOVEA_PX, FOVEA_PX): ink and target at the canvas resolution (16 mm at 4 px/mm), the window's
  first pixel the canvas pixel of the handle minus FOVEA_PX / 2.

Crops gather with integer windows (no gradient through the window position); the ink enters linearly, so gradients
reach soft ink. `observe` (`plan_observer.PlanObserver`) returns the vector and both patches; `channels` = 2.
"""

import torch

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.brush_learning.plan_observation import PLAN_LOOKAHEAD, PLAN_VECTOR_SCALE
from ur3_draw.brush_learning.pose6 import TWIST

FOVEA_PX: int = 64


class GpuPlanObserver:
    channels: int = 2

    def __init__(self, canvas_px: int, canvas_px_per_mm: float, max_depth_mm: float, device: torch.device) -> None:
        self.canvas_px = canvas_px
        self.px_per_mm = canvas_px_per_mm
        self.pool = int(round(canvas_px_per_mm / PATCH_PX_PER_MM))
        self.fovea_px = FOVEA_PX
        self.max_depth_mm = max_depth_mm
        self.device = device
        self.scale = torch.as_tensor(PLAN_VECTOR_SCALE, device=device)
        self.targets_pooled: torch.Tensor | None = None
        self.targets_full: torch.Tensor | None = None

    def set_targets(self, targets: torch.Tensor) -> None:
        """(B, H, W) bool glyph targets at the canvas resolution."""
        full = targets.to(torch.float32)
        self.targets_full = full
        self.targets_pooled = self._pooled(full)

    def _pooled(self, grid: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.avg_pool2d(grid[:, None], self.pool)[:, 0]

    @staticmethod
    def _crop(grid: torch.Tensor, r0: torch.Tensor, c0: torch.Tensor, n: int) -> torch.Tensor:
        """(B, H, W) -> (B, n, n) windows from (r0, c0) (B,) long, zeros outside the grid."""
        b, h, w = grid.shape
        rr = r0[:, None] + torch.arange(n, device=grid.device)[None]  # (B, n)
        cc = c0[:, None] + torch.arange(n, device=grid.device)[None]
        inside = ((rr >= 0) & (rr < h))[:, :, None] & ((cc >= 0) & (cc < w))[:, None, :]
        flat = (torch.arange(b, device=grid.device)[:, None, None] * h + rr.clamp(0, h - 1)[:, :, None]) * w \
            + cc.clamp(0, w - 1)[:, None, :]
        return grid.reshape(-1)[flat] * inside

    def patches(self, ink: torch.Tensor, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, H, W) ink in [0, 1], (B, 6) handle poses -> context (B, 2, PATCH_PX, PATCH_PX), fovea (B, 2, F, F)."""
        handle = pose[:, 0:2].detach()
        pooled_origin = torch.floor(handle.flip(-1) * PATCH_PX_PER_MM).long() - PATCH_PX // 2
        r0, c0 = pooled_origin[:, 0], pooled_origin[:, 1]
        context = torch.stack([self._crop(self._pooled(ink), r0, c0, PATCH_PX),
                               self._crop(self.targets_pooled, r0, c0, PATCH_PX)], dim=1)
        full_origin = torch.floor(handle.flip(-1) * self.px_per_mm).long() - self.fovea_px // 2
        f0, g0 = full_origin[:, 0], full_origin[:, 1]
        fovea = torch.stack([self._crop(ink, f0, g0, self.fovea_px), self._crop(self.targets_full, f0, g0,
                                                                                  self.fovea_px)], dim=1)
        return context, fovea

    def vector(self, state: torch.Tensor, previous: torch.Tensor, rows: torch.Tensor, lengths: torch.Tensor,
               t: int | torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """(B, STATE_DIM), (B, 6), (B, T, 6) padded rows, (B,) lengths, step t (or (B,) steps), (B, 6) pose ->
        (B, PLAN_VECTOR_DIM)."""
        steps = torch.as_tensor(t, device=rows.device).reshape(-1, 1)  # (B, 1) or (1, 1)
        ahead_t = steps + 1 + torch.arange(PLAN_LOOKAHEAD, device=rows.device)[None, :]
        idx = torch.minimum(ahead_t, (lengths - 1)[:, None]).expand(len(rows), -1)  # (B, L)
        ahead = torch.gather(rows, 1, idx[:, :, None].expand(-1, -1, rows.shape[2])).to(pose.dtype)
        rel = torch.cat([ahead[..., 0:2] - pose[:, None, 0:2],
                         ahead[..., 2:3].clamp(-MAX_HEIGHT_MM, self.max_depth_mm),
                         ahead[..., TWIST:TWIST + 1] - pose[:, None, TWIST:TWIST + 1], ahead[..., 4:6]], dim=-1)
        raw = torch.cat([state.to(pose.dtype), previous.to(pose.dtype), rel.flatten(1)], dim=1)
        return (raw / self.scale.to(pose.dtype)).to(torch.float32)

    def observe(self, state: torch.Tensor, previous: torch.Tensor, rows: torch.Tensor, lengths: torch.Tensor,
                t: int | torch.Tensor, pose: torch.Tensor,
                ink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context, fovea = self.patches(ink, pose)
        return self.vector(state, previous, rows, lengths, t, pose), context, fovea
