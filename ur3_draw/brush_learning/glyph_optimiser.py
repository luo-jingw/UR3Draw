"""Per-glyph gradient optimisation of plan rows through the differentiable stepper (`DiffBrushStepper`), judged in the
exact GPU stepper.

The rows of a batch of glyphs move by smooth 6-axis offsets (knots every `knot_rows` rows, linear in between, in
units of `scale`, as the ES search of `gpu_evolution.py`); each iteration replays the offset rows in the
differentiable stepper and takes an Adam step (`lr`) on the knots along the gradient of the soft IoU (`tau_mm`; the
tension switch relaxed by `relax_mm`). Every `check_every` iterations the offset rows replay in the exact stepper
(`GpuBrushStepper.replay_iou`) and the best rows by the exact IoU are kept. `run(rows, targets)` returns per glyph
the start and best exact IoU, the best rows and the curves.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class GradientSettings:
    iterations: int = 60
    lr: float = 0.05
    tau_mm: float = 0.05
    relax_mm: float = 0.0
    knot_rows: int = 4
    scale: tuple[float, ...] = (0.5, 0.5, 0.3, 0.05, 0.03, 0.03)
    check_every: int = 5


@dataclass(frozen=True)
class GradientResult:
    start_iou: np.ndarray
    best_iou: np.ndarray
    best_rows: list[np.ndarray]
    exact_curve: np.ndarray  # (checks, G)
    soft_curve: np.ndarray  # (iterations, G)
    seconds: float


class GlyphOptimiser:
    def __init__(self, brush: BrushConfig, canvas_mm: float, settings: GradientSettings,
                 device: torch.device) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.s = settings
        self.device = device

    def _interp(self, knots: torch.Tensor, rows: int) -> torch.Tensor:
        e = self.s.knot_rows
        t = torch.arange(rows, device=self.device)
        k0 = torch.clamp(t // e, max=knots.shape[1] - 2)
        w = ((t - k0 * e).to(torch.float64) / e)[None, :, None]
        return (1.0 - w) * knots[:, k0] + w * knots[:, k0 + 1]

    def run(self, rows: list[np.ndarray], targets: list[np.ndarray]) -> GradientResult:
        s, dev = self.s, self.device
        g_count = len(rows)
        lengths = torch.as_tensor([len(r) for r in rows], device=dev)
        t_max = int(lengths.max())
        base = torch.as_tensor(np.stack([np.concatenate([r, np.repeat(r[-1:], t_max - len(r), 0)]) for r in rows]),
                               dtype=torch.float64, device=dev)
        tgt = torch.as_tensor(np.stack(targets), device=dev)
        scale = torch.as_tensor(s.scale, dtype=torch.float64, device=dev)
        knots = torch.zeros(g_count, (t_max - 1) // s.knot_rows + 2, 6, dtype=torch.float64, device=dev,
                            requires_grad=True)
        opt = torch.optim.Adam([knots], lr=s.lr)
        soft = DiffBrushStepper(self.brush, self.canvas_mm, g_count, dev, s.tau_mm, s.relax_mm)
        hard = GpuBrushStepper(self.brush, self.canvas_mm, g_count, dev)
        start = time.time()
        with torch.no_grad():
            first = hard.replay_iou(base, lengths, tgt)
        best = first.clone()
        best_rows = base.clone()
        exact_curve, soft_curve = [first.cpu().numpy()], []
        for it in range(1, s.iterations + 1):
            cand = base + self._interp(knots, t_max) * scale
            soft.replay(cand, lengths)
            f = soft.soft_iou(tgt)
            opt.zero_grad(set_to_none=True)
            (-f.sum()).backward()
            opt.step()
            soft_curve.append(f.detach().cpu().numpy())
            if it % s.check_every == 0 or it == s.iterations:
                with torch.no_grad():
                    cand = base + self._interp(knots, t_max) * scale
                    exact = hard.replay_iou(cand, lengths, tgt)
                    better = exact > best
                    best = torch.where(better, exact, best)
                    best_rows = torch.where(better[:, None, None], cand, best_rows)
                exact_curve.append(best.cpu().numpy())
        out_rows = [best_rows[i, :int(lengths[i])].cpu().numpy() for i in range(g_count)]
        return GradientResult(start_iou=first.cpu().numpy(), best_iou=best.cpu().numpy(), best_rows=out_rows,
                              exact_curve=np.stack(exact_curve), soft_curve=np.stack(soft_curve),
                              seconds=time.time() - start)
