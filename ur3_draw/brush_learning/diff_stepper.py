"""The differentiable brush stepper: the GPU stepper's dynamics (`GpuBrushStepper`) with a soft raster, so that the ink
of a replayed plan has gradients with respect to the rows (torch autograd).

Soft raster: every footprint (belly centre, radius, tip and lean, `GpuBrushStepper._footprint_params`, in canvas mm)
inks a pixel with probability p = sigmoid(-sdf / tau), sdf the signed distance of the pixel centre to the footprint
(`FootprintGeometry.sdf`: the hull of the leaned belly section and the tip, the shape `PaperRaster.stamp` fills with
`ARC_VERTICES` arc segments), over a window around the footprint (its bounding box grown by `WINDOW_SIGMAS` tau and one
pixel). The ink of a pixel is 1 - prod (1 - p) over the footprints, kept as the sum of log(1 - p) (`log_free`), so that
the graph stores per footprint only its window. As tau goes to 0 the soft ink becomes the hard raster's.

Safe maths for the gradients: vector norms are sqrt(x^2 + y^2 + `SAFE_NORM`^2) and the lean direction is the lean
vector over that norm (the exact stepper uses hypot and atan2, whose gradients are undefined at 0); the forward values
differ from the exact stepper's by less than 1e-12 m and 1e-9 rad.

Relaxed switch (`relax_mm` > 0): the towing and loose updates of a pressed contact are blended by the weight
sigmoid((|c - A| - lag) / relax) instead of switching at the lag, so that the press level does not jump when a path
change moves a sub-step across the switch; the exact stepper keeps the switch (`relax_mm` 0).

`soft_ink()` (B, H, W) in [0, 1]; `soft_iou(targets)` (B,) = sum(ink * t) / sum(ink + t - ink * t);
`replay(rows, lengths)` replays plan rows as `GpuBrushStepper.replay_iou` does, leaving the soft ink.
"""

import torch

from ur3_draw.brush_learning.canvas_frame import MM_PER_M
from ur3_draw.brush_learning.footprint_occupancy import FootprintGeometry
from ur3_draw.brush_learning.gpu_stepper import TENSION_TOL, GpuBrushStepper
from ur3_draw.config.brush_config import BrushConfig

SAFE_NORM: float = 1e-12  # m
SAFE_LEAN: float = 1e-9  # rad
WINDOW_SIGMAS: float = 6.0
BELLY_REACH: float = 1.8  # bound of the belly section's extent beyond the contact, per radius (along + offset)


class DiffBrushStepper(GpuBrushStepper):
    def __init__(self, config: BrushConfig, canvas_mm: float, batch: int, device: torch.device,
                 tau_mm: float, relax_mm: float = 0.0) -> None:
        super().__init__(config, canvas_mm, batch, device)
        self.tau_mm = tau_mm
        self.relax_m = relax_mm / MM_PER_M
        leaned = self.c.lean_footprint
        self.geometry = FootprintGeometry(k_width=float(self.c.k_width),
                                          section=0.0 if leaned is None else float(leaned.section))
        rows, cols = self.shape
        self.log_free = torch.zeros(batch * rows * cols, dtype=torch.float64, device=device)

    def reset(self, poses: torch.Tensor) -> None:
        rows, cols = self.shape
        self.log_free = torch.zeros(self.batch * rows * cols, dtype=torch.float64, device=self.device)
        super().reset(poses)

    def _norm(self, v: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + SAFE_NORM * SAFE_NORM)

    def _tension_weight(self, dist: torch.Tensor, lag: torch.Tensor) -> torch.Tensor | None:
        """With `relax_mm` > 0, sigmoid((|c - A| - lag) / relax): the towed and loose updates blend smoothly."""
        if self.relax_m <= 0.0:
            return None
        return torch.sigmoid((dist - lag - TENSION_TOL) / self.relax_m)

    def _lean_magnitude(self, lean_vec: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(lean_vec[:, 0] ** 2 + lean_vec[:, 1] ** 2 + SAFE_LEAN * SAFE_LEAN)

    def _lean_polar(self, lean_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = torch.hypot(lean_vec[:, 0].detach(), lean_vec[:, 1].detach())
        lean = torch.sqrt(lean_vec[:, 0] ** 2 + lean_vec[:, 1] ** 2 + SAFE_LEAN * SAFE_LEAN)
        return lean, lean_vec / lean[:, None], raw != 0.0

    def _ink(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
             lean_dir: torch.Tensor, leaned: torch.Tensor, lean_vec: torch.Tensor, go: torch.Tensor) -> None:
        centre, rho, reach, rho_l, tip_l = self._footprint_params(handle, d, lag, lean, lean_dir)
        if self.lean_cfg is not None:
            radius = torch.where(leaned, rho_l, rho)
            tip = torch.where(leaned[:, None], tip_l, centre + reach[:, None] * self.dir)
        else:
            radius, tip = rho, tip_l
        idx = torch.nonzero(go)[:, 0]
        to_mm = lambda w: torch.stack([w[:, 1], w[:, 0]], dim=-1) * MM_PER_M  # noqa: E731  world m -> canvas mm
        c_mm, t_mm = to_mm(centre[idx]), to_mm(tip[idx])
        r_mm = radius[idx] * MM_PER_M
        lean_canvas = torch.where(leaned[idx, None], torch.stack([lean_vec[idx, 1], lean_vec[idx, 0]], dim=-1),
                                  torch.zeros_like(c_mm))
        fp = torch.cat([c_mm, r_mm[:, None], t_mm, lean_canvas], dim=-1)[:, None, :]  # (N, 1, 7)
        px = self.px_per_mm
        margin = WINDOW_SIGMAS * self.tau_mm + 1.0 / px
        with torch.no_grad():
            ext = BELLY_REACH * r_mm + margin
            lo = torch.minimum(c_mm - ext[:, None], t_mm - margin)
            hi = torch.maximum(c_mm + ext[:, None], t_mm + margin)
            rows, cols = self.shape
            c0 = torch.clamp(torch.floor(lo[:, 0] * px), min=0).long()  # columns along canvas x
            r0 = torch.clamp(torch.floor(lo[:, 1] * px), min=0).long()
            c1 = torch.clamp(torch.ceil(hi[:, 0] * px), max=cols - 1).long()
            r1 = torch.clamp(torch.ceil(hi[:, 1] * px), max=rows - 1).long()
            nr = int((r1 - r0).max().item()) + 1
            nc = int((c1 - c0).max().item()) + 1
        rr = r0[:, None] + torch.arange(nr, device=self.device)[None, :]  # (N, R)
        cc = c0[:, None] + torch.arange(nc, device=self.device)[None, :]  # (N, C)
        ok = (rr[:, :, None] <= r1[:, None, None]) & (cc[:, None, :] <= c1[:, None, None])
        qx = ((cc.to(torch.float64) + 0.5) / px)[:, None, :].expand(-1, nr, -1)
        qy = ((rr.to(torch.float64) + 0.5) / px)[:, :, None].expand(-1, -1, nc)
        queries = torch.stack([qx, qy], dim=-1).reshape(len(idx), nr * nc, 2)
        sdf = self.geometry.sdf(fp, queries)[..., 0]  # (N, Q)
        p = torch.sigmoid(-sdf / self.tau_mm)
        vals = torch.log1p(-torch.clamp(p, max=1.0 - 1e-12)) * ok.reshape(len(idx), -1)
        flat = ((idx[:, None, None] * rows + rr[:, :, None]) * cols + cc[:, None, :]).reshape(len(idx), -1)
        self.log_free = self.log_free.index_add(0, flat.reshape(-1), vals.reshape(-1))

    def soft_ink(self) -> torch.Tensor:
        rows, cols = self.shape
        return 1.0 - torch.exp(self.log_free.reshape(self.batch, rows, cols))

    def soft_iou(self, targets: torch.Tensor) -> torch.Tensor:
        ink = self.soft_ink()
        t = targets.to(ink.dtype)
        inter = (ink * t).flatten(1).sum(-1)
        union = (ink + t - ink * t).flatten(1).sum(-1)
        return inter / union

    def replay(self, rows: torch.Tensor, lengths: torch.Tensor) -> None:
        self.reset(rows[:, 0])
        for t in range(rows.shape[1] - 1):
            active = (t + 1) < lengths
            if not bool(active.any()):
                break
            self.step(rows[:, t + 1] - self.pose6, active)
