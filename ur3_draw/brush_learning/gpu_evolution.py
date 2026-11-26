"""Evolution strategies on smooth 6-axis row offsets for many glyphs at once on the GPU stepper (`GpuBrushStepper`).

The search of `scripts/brush_learning_ceiling.py` batched over glyphs: per glyph the offsets are knots every
`knot_rows` rows (linear in between, as `numpy.interp`), in units of `scale`; each generation every glyph samples
`pairs` antithetic perturbations of std `sigma`, all candidates of all glyphs (`glyphs * 2 * pairs` replays) run as
one GPU batch, and each glyph's knots move by Adam (`lr`) along its rank-centred antithetic estimate; the best
candidate of each glyph is kept. `run(rows, targets)` returns per glyph the start IoU, the best IoU, the best rows and
the curve of the best IoU per generation.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class EvolutionSettings:
    generations: int = 100
    pairs: int = 32
    sigma: float = 0.3
    lr: float = 0.05
    knot_rows: int = 4
    scale: tuple[float, ...] = (0.5, 0.5, 0.3, 0.05, 0.03, 0.03)
    seed: int = 0


@dataclass(frozen=True)
class EvolutionResult:
    start_iou: np.ndarray  # (G,)
    best_iou: np.ndarray  # (G,)
    best_rows: list[np.ndarray]  # G x (T_i, 6)
    curves: np.ndarray  # (generations + 1, G)


class GpuEvolution:
    def __init__(self, brush: BrushConfig, canvas_mm: float, settings: EvolutionSettings,
                 device: torch.device) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.s = settings
        self.device = device

    def _interp(self, knots: torch.Tensor, rows: int) -> torch.Tensor:
        """(N, K, 6) knots -> (N, rows, 6) offsets, linear between knots every `knot_rows` rows."""
        e = self.s.knot_rows
        t = torch.arange(rows, device=self.device)
        k0 = torch.clamp(t // e, max=knots.shape[1] - 2)
        w = ((t - k0 * e).to(torch.float64) / e)[None, :, None]
        return (1.0 - w) * knots[:, k0] + w * knots[:, k0 + 1]

    def run(self, rows: list[np.ndarray], targets: list[np.ndarray]) -> EvolutionResult:
        s, dev = self.s, self.device
        g_count = len(rows)
        lengths = torch.as_tensor([len(r) for r in rows], device=dev)
        t_max = int(lengths.max())
        base = torch.as_tensor(np.stack([np.concatenate([r, np.repeat(r[-1:], t_max - len(r), 0)]) for r in rows]),
                               dtype=torch.float64, device=dev)  # (G, T, 6)
        tgt = torch.as_tensor(np.stack(targets), device=dev)
        k = (t_max - 1) // s.knot_rows + 2
        scale = torch.as_tensor(s.scale, dtype=torch.float64, device=dev)
        theta = torch.zeros(g_count, k, 6, dtype=torch.float64, device=dev)
        m, v = torch.zeros_like(theta), torch.zeros_like(theta)
        gen = torch.Generator(device=dev).manual_seed(s.seed)
        stepper0 = GpuBrushStepper(self.brush, self.canvas_mm, g_count, dev)
        start = stepper0.replay_iou(base, lengths, tgt)
        del stepper0
        best = start.clone()
        best_rows = base.clone()
        curves = [best.cpu().numpy()]
        n = 2 * s.pairs
        stepper = GpuBrushStepper(self.brush, self.canvas_mm, g_count * n, dev)
        rep_len = lengths.repeat_interleave(n)
        rep_tgt = tgt.repeat_interleave(n, dim=0)
        for step in range(1, s.generations + 1):
            eps = torch.randn(g_count, s.pairs, k, 6, generator=gen, device=dev, dtype=torch.float64)
            cand = torch.cat([theta[:, None] + s.sigma * eps, theta[:, None] - s.sigma * eps], dim=1)  # (G, n, K, 6)
            offs = self._interp(cand.reshape(g_count * n, k, 6), t_max) * scale
            cand_rows = base.repeat_interleave(n, dim=0) + offs
            f = stepper.replay_iou(cand_rows, rep_len, rep_tgt).reshape(g_count, n)
            top, arg = f.max(1)
            better = top > best
            best = torch.where(better, top, best)
            pick = cand_rows.reshape(g_count, n, t_max, 6)[torch.arange(g_count, device=dev), arg]
            best_rows = torch.where(better[:, None, None], pick, best_rows)
            ranks = torch.argsort(torch.argsort(f, dim=1), dim=1).to(torch.float64) / (n - 1) - 0.5
            grad = ((ranks[:, :s.pairs] - ranks[:, s.pairs:])[:, :, None, None] * eps).mean(1) / s.sigma
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            theta = theta + s.lr * (m / (1 - 0.9 ** step)) / (torch.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            curves.append(best.cpu().numpy())
        out_rows = [best_rows[i, :int(lengths[i])].cpu().numpy() for i in range(g_count)]
        return EvolutionResult(start_iou=start.cpu().numpy(), best_iou=best.cpu().numpy(), best_rows=out_rows,
                               curves=np.stack(curves))
