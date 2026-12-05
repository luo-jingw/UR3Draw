"""The differentiable brush stepper: the GPU stepper's dynamics (`GpuBrushStepper`) with a soft raster, so that the ink
of a replayed plan has gradients with respect to the rows (torch autograd).

Soft raster: every footprint (belly centre, radius, tip and lean, `GpuBrushStepper._footprint_params`, in canvas mm)
inks a pixel with probability p = sigmoid(-sdf / tau), sdf the signed distance of the pixel centre to the footprint
(`FootprintGeometry.sdf`: the hull of the leaned belly section and the tip, the shape `PaperRaster.stamp` fills with
`ARC_VERTICES` arc segments), over a window around the footprint (its bounding box grown by `WINDOW_SIGMAS` tau and one
pixel). The ink of a pixel is 1 - prod (1 - p) over the footprints, kept as the sum of log(1 - p) (`log_free`), so that
the graph stores per footprint only its window. As tau goes to 0 the soft ink becomes the hard raster's. The windows
are added by `SoftStamp` (`SoftWindow`), whose backward recomputes the windows' SDF from the footprint parameters, so
that the graph keeps per footprint its 7 parameters and window corners rather than the window's intermediates.

Safe maths for the gradients: vector norms are sqrt(x^2 + y^2 + `SAFE_NORM`^2) and the lean direction is the lean
vector over that norm (the exact stepper uses hypot and atan2, whose gradients are undefined at 0); the forward values
differ from the exact stepper's by less than 1e-12 m and 1e-9 rad. Every brush takes the leaned branch (anchor,
ferrule trail, leaned footprint), also at lean 0, where its values equal the upright branch's: the leaned formulas are
smooth through lean 0 and give the derivative with respect to the lean there, which the upright branch lacks. For
the same reason every brush turns by its yaw change, also by 0 (the identity rotation).

Relaxed switch (`relax_mm` > 0): the towing and loose updates of a pressed contact are blended by the weight
sigmoid((|c - A| - lag) / relax) instead of switching at the lag, so that the press level does not jump when a path
change moves a sub-step across the switch; the exact stepper keeps the switch (`relax_mm` 0).

`soft_ink()` (B, H, W) in [0, 1]; `soft_iou(targets)` (B,) = sum(ink * t) / sum(ink + t - ink * t);
`replay(rows, lengths)` replays plan rows as `GpuBrushStepper.replay_iou` does, leaving the soft ink (every row of
`rows` is stepped, a brush past its length inactive, without a host sync);
`load_ink(raster)` sets the soft ink to a raster (B, H, W) bool (inked pixels 1 - `LOADED_FREE`), for windows that
start from a snapshot (`GpuBrushStepper.load_state`). `set_tau(tau_mm)` narrows the soft raster's width; the windows
keep the margin of the constructor's `tau_mm`.

Float32 raster (`fp32_raster`): each window's SDF and log(1 - p) are computed in float32 from the footprint
relative to the window's corner, as log(1 - p) = logsigmoid(sdf / tau) clamped at `LOG_FREE_MIN` (the float64
raster's clamp of p at 1 - 1e-12), by one compiled kernel (`torch.compile`); the sum `log_free` and the stepper stay
float64. On a window batch of 256 footprints of 100 x 100 pixels its log(1 - p) differs from the float64 raster's
by 2e-4 at most and the gradient of the footprints by 1.7e-5 of its largest value.

Window size: by default each sub-step's windows are as large as its largest footprint's and only the brushes that are
down are stamped (host syncs). With `window_px` (or `set_window` between steps) every brush is stamped in every
sub-step through square windows of `window_px` pixels (a brush that is up through a footprint off the canvas,
`FAR_FOOTPRINT`), so that a step runs without a host sync and can be captured in a CUDA graph; a footprint whose
window would be larger is cut to it, and `need_px` (a device scalar) keeps the largest window a stamped footprint
needed since it was last zeroed.
"""

import math
from dataclasses import dataclass

import torch

from ur3_draw.brush_learning.canvas_frame import MM_PER_M
from ur3_draw.brush_learning.footprint_occupancy import FootprintGeometry
from ur3_draw.brush_learning.gpu_stepper import TENSION_TOL, GpuBrushStepper
from ur3_draw.config.brush_config import BrushConfig

SAFE_NORM: float = 1e-12  # m
SAFE_LEAN: float = 1e-9  # rad
WINDOW_SIGMAS: float = 6.0
BELLY_REACH: float = 1.8  # bound of the belly section's extent beyond the contact, per radius (along + offset)
LOADED_FREE: float = 1e-6  # 1 - ink of a loaded inked pixel
FAR_FOOTPRINT: tuple[float, ...] = (-50.0, -50.0, 1.0, -50.0, -49.5, 0.0, 0.0)  # canvas mm: centre, radius, tip, lean
LOG_FREE_MIN: float = math.log(1e-12)  # log(1 - p) at p = 1 - 1e-12


def window_log_free_fp32(local: torch.Tensor, nr: int, nc: int, px: float, tau: torch.Tensor,
                         geometry: FootprintGeometry) -> torch.Tensor:
    """float32 log(1 - p) (N, nr * nc) over the (nr, nc) windows of N footprints `local` (N, 1, 7, float32, mm from
    their window's corner), `tau` a float32 scalar."""
    n = local.shape[0]
    dev = local.device
    qx = ((torch.arange(nc, device=dev, dtype=torch.float32) + 0.5) / px)[None, None, :].expand(n, nr, nc)
    qy = ((torch.arange(nr, device=dev, dtype=torch.float32) + 0.5) / px)[None, :, None].expand(n, nr, nc)
    queries = torch.stack([qx, qy], dim=-1).reshape(n, nr * nc, 2)
    sdf = geometry.sdf(local, queries)[..., 0]
    return torch.clamp(torch.nn.functional.logsigmoid(sdf / tau), min=LOG_FREE_MIN)


COMPILED_WINDOW_LOG_FREE_FP32 = torch.compile(window_log_free_fp32, dynamic=True)


class DiffBrushStepper(GpuBrushStepper):
    def __init__(self, config: BrushConfig, canvas_mm: float, batch: int, device: torch.device,
                 tau_mm: float, relax_mm: float = 0.0, window_px: int | None = None, fp32_raster: bool = False) -> None:
        super().__init__(config, canvas_mm, batch, device)
        self.tau_mm = tau_mm
        self.tau = torch.tensor(tau_mm, dtype=torch.float64, device=device)
        self.relax_m = relax_mm / MM_PER_M
        self.window_px = window_px
        self.need_px = torch.zeros((), dtype=torch.long, device=device)
        self.every = torch.arange(batch, device=device)
        self.far = torch.tensor(FAR_FOOTPRINT, dtype=torch.float64, device=device)
        leaned = self.c.lean_footprint
        self.geometry = FootprintGeometry(k_width=float(self.c.k_width),
                                          section=0.0 if leaned is None else float(leaned.section))
        self.window = SoftWindow(shape=self.shape, px_per_mm=self.px_per_mm, tau=self.tau, geometry=self.geometry,
                                 fp32=fp32_raster)
        rows, cols = self.shape
        self.log_free = torch.zeros(batch * rows * cols, dtype=torch.float64, device=device)

    def reset(self, poses: torch.Tensor) -> None:
        rows, cols = self.shape
        self.log_free = torch.zeros(self.batch * rows * cols, dtype=torch.float64, device=self.device)
        super().reset(poses)

    def set_tau(self, tau_mm: float) -> None:
        """The soft raster's width, at most the constructor's `tau_mm` (the windows' margin)."""
        if tau_mm > self.tau_mm:
            raise ValueError(f"tau {tau_mm} mm exceeds the window margin's {self.tau_mm} mm")
        self.tau.fill_(tau_mm)

    def set_window(self, window_px: int) -> None:
        """Fixed square windows of `window_px` pixels for the following sub-steps."""
        self.window_px = window_px

    def _norm(self, v: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + SAFE_NORM * SAFE_NORM)

    def _inks(self, go: torch.Tensor) -> bool:
        return True if self.window_px is not None else bool(go.any())

    def _tension_weight(self, dist: torch.Tensor, lag: torch.Tensor) -> torch.Tensor | None:
        """With `relax_mm` > 0, sigmoid((|c - A| - lag) / relax): the towed and loose updates blend smoothly."""
        if self.relax_m <= 0.0:
            return None
        return torch.sigmoid((dist - lag - TENSION_TOL) / self.relax_m)

    def _turning(self, delta: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(delta, dtype=torch.bool)

    def _lean_magnitude(self, lean_vec: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(lean_vec[:, 0] ** 2 + lean_vec[:, 1] ** 2 + SAFE_LEAN * SAFE_LEAN)

    def _lean_polar(self, lean_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lean = torch.sqrt(lean_vec[:, 0] ** 2 + lean_vec[:, 1] ** 2 + SAFE_LEAN * SAFE_LEAN)
        return lean, lean_vec / lean[:, None], torch.ones_like(lean, dtype=torch.bool)

    def _ink(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
             lean_dir: torch.Tensor, leaned: torch.Tensor, lean_vec: torch.Tensor, go: torch.Tensor) -> None:
        centre, rho, reach, rho_l, tip_l = self._footprint_params(handle, d, lag, lean, lean_dir)
        if self.lean_cfg is not None:
            radius = torch.where(leaned, rho_l, rho)
            tip = torch.where(leaned[:, None], tip_l, centre + reach[:, None] * self.dir)
        else:
            radius, tip = rho, tip_l
        idx = self.every if self.window_px is not None else torch.nonzero(go)[:, 0]
        to_mm = lambda w: torch.stack([w[:, 1], w[:, 0]], dim=-1) * MM_PER_M  # noqa: E731  world m -> canvas mm
        c_mm, t_mm = to_mm(centre[idx]), to_mm(tip[idx])
        r_mm = radius[idx] * MM_PER_M
        lean_canvas = torch.where(leaned[idx, None], torch.stack([lean_vec[idx, 1], lean_vec[idx, 0]], dim=-1),
                                  torch.zeros_like(c_mm))
        fp = torch.cat([c_mm, r_mm[:, None], t_mm, lean_canvas], dim=-1)
        if self.window_px is not None:
            fp = torch.where(go[:, None], fp, self.far)
            c_mm, r_mm, t_mm = fp[:, 0:2], fp[:, 2], fp[:, 3:5]
        fp = fp[:, None, :]  # (N, 1, 7)
        px = self.px_per_mm
        margin = WINDOW_SIGMAS * self.tau_mm + 1.0 / px
        with torch.no_grad():
            ext = BELLY_REACH * r_mm + margin
            lo = torch.minimum(c_mm - ext[:, None], t_mm - margin)
            hi = torch.maximum(c_mm + ext[:, None], t_mm + margin)
            rows, cols = self.shape
            corners = torch.stack([idx,
                                   torch.clamp(torch.floor(lo[:, 1] * px), min=0).long(),  # rows along canvas y
                                   torch.clamp(torch.floor(lo[:, 0] * px), min=0).long(),  # columns along canvas x
                                   torch.clamp(torch.ceil(hi[:, 1] * px), max=rows - 1).long(),
                                   torch.clamp(torch.ceil(hi[:, 0] * px), max=cols - 1).long()], dim=1)
            if self.window_px is None:
                nr = int((corners[:, 3] - corners[:, 1]).max().item()) + 1
                nc = int((corners[:, 4] - corners[:, 2]).max().item()) + 1
            else:
                size = torch.maximum(corners[:, 3] - corners[:, 1], corners[:, 4] - corners[:, 2]) + 1
                torch.maximum(self.need_px, torch.where(go, size, 0).max(), out=self.need_px)
                nr = nc = self.window_px
        self.log_free = SoftStamp.apply(self.log_free, fp, corners, self.window, nr, nc)

    def load_ink(self, raster: torch.Tensor) -> None:
        free = torch.where(raster.reshape(-1), LOADED_FREE, 1.0).to(torch.float64)
        self.log_free = torch.log(free)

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
            self.step(rows[:, t + 1] - self.pose6, (t + 1) < lengths)


@dataclass(frozen=True)
class SoftWindow:
    """The soft raster of footprint windows: canvas `shape` (rows, cols), `px_per_mm`, the width `tau` (mm, a device
    scalar) and the footprint geometry; `fp32`, the windows computed in float32 (`window_log_free_fp32`). Its one
    tensor is `tau`, so that the autograd graph referencing it (`SoftStamp`) keeps no stepper state."""
    shape: tuple[int, int]
    px_per_mm: float
    tau: torch.Tensor
    geometry: FootprintGeometry
    fp32: bool

    def log_free(self, fp: torch.Tensor, corners: torch.Tensor, nr: int,
                 nc: int) -> tuple[torch.Tensor, torch.Tensor]:
        """log(1 - p) over the (nr, nc) windows of N footprints `fp` (N, 1, 7) at `corners` (N, 5: batch index, row
        0, column 0, last row, last column; pixels beyond the last row or column give 0), and the flat raster
        indices."""
        rows, cols = self.shape
        px = self.px_per_mm
        dev = fp.device
        idx, r0, c0, r1, c1 = corners.unbind(1)
        rr = r0[:, None] + torch.arange(nr, device=dev)[None, :]  # (N, R)
        cc = c0[:, None] + torch.arange(nc, device=dev)[None, :]  # (N, C)
        ok = (rr[:, :, None] <= r1[:, None, None]) & (cc[:, None, :] <= c1[:, None, None])
        if self.fp32:
            origin = (torch.stack([c0, r0], dim=-1).to(fp.dtype) / px)[:, None, :]  # (N, 1, 2) the corner, mm
            local = torch.cat([fp[..., 0:2] - origin, fp[..., 2:3], fp[..., 3:5] - origin, fp[..., 5:7]], dim=-1)
            free = COMPILED_WINDOW_LOG_FREE_FP32(local.float(), nr, nc, px, self.tau.float(), self.geometry)
            vals = free.to(fp.dtype) * ok.reshape(len(idx), -1)
        else:
            qx = ((cc.to(torch.float64) + 0.5) / px)[:, None, :].expand(-1, nr, -1)
            qy = ((rr.to(torch.float64) + 0.5) / px)[:, :, None].expand(-1, -1, nc)
            queries = torch.stack([qx, qy], dim=-1).reshape(len(idx), nr * nc, 2)
            sdf = self.geometry.sdf(fp, queries)[..., 0]  # (N, Q)
            p = torch.sigmoid(-sdf / self.tau)
            vals = torch.log1p(-torch.clamp(p, max=1.0 - 1e-12)) * ok.reshape(len(idx), -1)
        # padded window pixels (value 0) may lie beyond the canvas edge; their indices are clamped into it
        r_in, c_in = torch.clamp(rr, max=rows - 1), torch.clamp(cc, max=cols - 1)
        flat = ((idx[:, None, None] * rows + r_in[:, :, None]) * cols + c_in[:, None, :]).reshape(-1)
        return vals.reshape(-1), flat


class SoftStamp(torch.autograd.Function):
    """`log_free` plus the windowed log(1 - p) of N footprints (`SoftWindow.log_free`). The backward recomputes the
    windows from the saved footprint parameters and corners and returns the gradient of the footprint parameters;
    `log_free` passes its gradient through."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, log_free: torch.Tensor, fp: torch.Tensor,
                corners: torch.Tensor, window: SoftWindow, nr: int, nc: int) -> torch.Tensor:
        vals, flat = window.log_free(fp, corners, nr, nc)
        ctx.save_for_backward(fp, corners)
        ctx.window, ctx.nr, ctx.nc = window, nr, nc
        return log_free.index_add(0, flat, vals)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
        fp, corners = ctx.saved_tensors
        with torch.enable_grad():
            leaf = fp.detach().requires_grad_(True)
            vals, flat = ctx.window.log_free(leaf, corners, ctx.nr, ctx.nc)
            (g_fp,) = torch.autograd.grad(vals, leaf, grad[flat])
        return grad, g_fp, None, None, None, None
