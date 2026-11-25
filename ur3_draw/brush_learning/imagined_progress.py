"""Progress along padded reference polylines for a batch of imagined rollouts (torch, no gradient): the batched form
of `stroke_task.ProgressTracker`.

References (B, M, 2) mm are padded after their last point with copies of it; `arc` (B, M) is the arc length at each
point (constant over the padding), `length` (B,) the total. `update(point)` projects the point onto the segments whose
arc span meets [s - BACK_MM, s + AHEAD_MM] and sets s = max(s, arc of the nearest projection); `lookahead(count,
spacing)` interpolates the points at s + j * spacing, clamped to the end.
"""

import torch

from ur3_draw.brush_learning.stroke_task import AHEAD_MM, BACK_MM, END_TOL_MM


class ImaginedProgress:
    def __init__(self, reference: torch.Tensor, arc: torch.Tensor, s: torch.Tensor) -> None:
        self.reference = reference
        self.arc = arc
        self.length = arc[:, -1]
        self.s = s.clone()

    @torch.no_grad()
    def update(self, point: torch.Tensor) -> torch.Tensor:
        a = self.reference[:, :-1]
        b = self.reference[:, 1:]
        ab = b - a
        seg = torch.linalg.norm(ab, dim=-1)
        t = (((point[:, None, :] - a) * ab).sum(-1) / (seg * seg).clamp_min(1e-12)).clamp(0.0, 1.0)
        proj = a + t[..., None] * ab
        dist = torch.linalg.norm(proj - point[:, None, :], dim=-1)
        s = self.s[:, None]
        window = (self.arc[:, 1:] >= s - BACK_MM) & (self.arc[:, :-1] <= s + AHEAD_MM)
        dist = torch.where(window, dist, torch.full_like(dist, float("inf")))
        k = torch.argmin(dist, dim=-1)
        arc_proj = torch.gather(self.arc[:, :-1] + t * seg, 1, k[:, None])[:, 0]
        self.s = torch.maximum(self.s, arc_proj)
        return self.s

    def done(self) -> torch.Tensor:
        return self.s >= self.length - END_TOL_MM

    @torch.no_grad()
    def lookahead(self, count: int, spacing: float) -> torch.Tensor:
        """(B, count, 2) mm."""
        dev = self.s.device
        sq = torch.minimum(self.s[:, None] + spacing * torch.arange(count, device=dev), self.length[:, None])
        m = self.arc.shape[1]
        idx = (torch.searchsorted(self.arc.contiguous(), sq.contiguous(), right=True) - 1).clamp(0, m - 2)
        a0 = torch.gather(self.arc, 1, idx)
        a1 = torch.gather(self.arc, 1, idx + 1)
        w = ((sq - a0) / (a1 - a0).clamp_min(1e-9)).clamp(0.0, 1.0)
        p0 = torch.gather(self.reference, 1, idx[..., None].expand(-1, -1, 2))
        p1 = torch.gather(self.reference, 1, (idx + 1)[..., None].expand(-1, -1, 2))
        return p0 + w[..., None] * (p1 - p0)
