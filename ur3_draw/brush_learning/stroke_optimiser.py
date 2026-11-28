"""Per-stroke optimisation of plan rows in writing order through the differentiable stepper, judged in the exact one.

A batch of glyphs, each with rows (T, 6) to start from, its `StrokeSegments` and per glyph stroke the outline on the
canvas (H, W bool). Segment s of every glyph is optimised in round s (glyphs with fewer segments are done): the exact
stepper (`GpuBrushStepper`) stands at the segment's first step with every earlier segment written by its optimised
rows, and its state (`BrushStepperState`) is the constant start. The rows t + 1 of the segment's steps t move by
offsets at knots every `knot_rows` rows (linear in between, in units of `scale`); each iteration restores the start in
a `DiffBrushStepper` (soft raster of width tau, tension switch relaxed by `relax_mm`), sets its ink to the stroke's ink
from earlier segments of the same stroke (a stroke written in several runs; none otherwise), writes the segment and
takes an Adam step (`lr`) on the soft IoU of that ink against the stroke's outline. Tau goes geometrically from
`tau_mm` at the first iteration to `tau_final_mm` at the last: the soft ink of many overlapping footprints reaches
beyond the exact raster's by a margin that shrinks with tau, so a wide tau moves the rows and a narrow one fits the
outline's edge. Every `check_every` iterations
and at the end the offset rows run in the exact stepper from the same start; the best rows by the exact stroke IoU are
kept, the start rows included. The exact stepper then writes the segment with its best rows and moves on.

`run(rows, segments, outlines, targets)` returns per glyph the exact IoU per stroke of the start rows (each from the
optimised earlier strokes) and of the best rows (for a stroke of several segments, those of its last segment, its
earlier segments' optimised ink included), the rows, and the whole-glyph IoU of the best rows against `targets`.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.gpu_stepper import BrushStepperState, GpuBrushStepper
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class StrokeSettings:
    iterations: int = 40
    lr: float = 0.05
    tau_mm: float = 0.05
    tau_final_mm: float = 0.05
    relax_mm: float = 0.02
    knot_rows: int = 4
    scale: tuple[float, ...] = (0.5, 0.5, 0.3, 0.05, 0.03, 0.03)
    check_every: int = 5


@dataclass(frozen=True)
class StrokeResult:
    start_iou: list[np.ndarray]  # per glyph (strokes,): exact IoU of the start rows' ink, NaN if never written
    best_iou: list[np.ndarray]  # per glyph (strokes,)
    rows: list[np.ndarray]  # per glyph (T, 6)
    glyph_iou: np.ndarray  # (G,) whole-glyph IoU of the best rows
    seconds: float


def _iou(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    inter = (mask & target).flatten(1).sum(-1).to(torch.float64)
    union = (mask | target).flatten(1).sum(-1).to(torch.float64)
    return inter / union.clamp_min(1.0)


class StrokeOptimiser:
    def __init__(self, brush: BrushConfig, canvas_mm: float, settings: StrokeSettings, device: torch.device) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.s = settings
        self.device = device

    def _tau(self, it: int) -> float:
        """Soft-raster width (mm) at iteration `it` of 1 ... `iterations`."""
        s = self.s
        frac = (it - 1) / max(s.iterations - 1, 1)
        return s.tau_mm * (s.tau_final_mm / s.tau_mm) ** frac

    def _interp(self, knots: torch.Tensor, rows: int) -> torch.Tensor:
        e = self.s.knot_rows
        t = torch.arange(rows, device=self.device)
        k0 = torch.clamp(t // e, max=knots.shape[1] - 2)
        w = ((t - k0 * e).to(torch.float64) / e)[None, :, None]
        return (1.0 - w) * knots[:, k0] + w * knots[:, k0 + 1]

    @staticmethod
    def _write(stepper: GpuBrushStepper, start: BrushStepperState, ink: torch.Tensor, cand: torch.Tensor,
               steps: torch.Tensor) -> None:
        """From `start` with `ink`, step to the candidate rows (A, L, 6); glyph a takes its first `steps[a]`."""
        stepper.restore(start)
        stepper.load_ink(ink)
        for j in range(cand.shape[1]):
            stepper.step(cand[:, j] - stepper.pose6, j < steps)

    def run(self, rows: list[np.ndarray], segments: list[StrokeSegments], outlines: list[np.ndarray],
            targets: list[np.ndarray]) -> StrokeResult:
        """`outlines[g]` (strokes, H, W) bool; `targets[g]` (H, W) bool, the whole glyph."""
        s, dev = self.s, self.device
        g_count = len(rows)
        lengths = torch.as_tensor([len(r) for r in rows], device=dev)
        t_max = int(lengths.max())
        cur = torch.as_tensor(np.stack([np.concatenate([r, np.repeat(r[-1:], t_max - len(r), 0)]) for r in rows]),
                              dtype=torch.float64, device=dev)
        outline_t = [torch.as_tensor(o, device=dev) for o in outlines]
        stroke_ink = [torch.zeros_like(o) for o in outline_t]
        start_iou = [np.full(len(o), np.nan) for o in outlines]
        best_iou = [np.full(len(o), np.nan) for o in outlines]
        scale = torch.as_tensor(s.scale, dtype=torch.float64, device=dev)
        exact = GpuBrushStepper(self.brush, self.canvas_mm, g_count, dev)
        exact.reset(cur[:, 0])
        began = time.time()
        for r in range(max(len(sg) for sg in segments)):
            act = [g for g in range(g_count) if len(segments[g]) > r]
            idx = torch.as_tensor(act, device=dev)
            first = torch.as_tensor([int(segments[g].start[r]) for g in act], device=dev)
            steps = torch.as_tensor([int(segments[g].end[r] - segments[g].start[r]) for g in act], device=dev)
            stroke = [int(segments[g].stroke[r]) for g in act]
            span = int(steps.max())
            pick = torch.clamp(first[:, None] + 1 + torch.arange(span, device=dev)[None, :], max=t_max - 1)
            base = cur[idx[:, None], pick]
            outline = torch.stack([outline_t[g][k] for g, k in zip(act, stroke)])
            ink = torch.stack([stroke_ink[g][k] for g, k in zip(act, stroke)])
            start = exact.snapshot().select(idx)
            knots = torch.zeros(len(act), (span - 1) // s.knot_rows + 2, 6, dtype=torch.float64, device=dev,
                                requires_grad=True)
            opt = torch.optim.Adam([knots], lr=s.lr)
            hard = GpuBrushStepper(self.brush, self.canvas_mm, len(act), dev)
            with torch.no_grad():
                self._write(hard, start, ink, base, steps)
                best = _iou(hard.mask(), outline)
            first_iou = best.clone()
            best_rows = base.clone()
            for it in range(1, s.iterations + 1):
                soft = DiffBrushStepper(self.brush, self.canvas_mm, len(act), dev, self._tau(it), s.relax_mm)
                cand = base + self._interp(knots, span) * scale
                self._write(soft, start, ink, cand, steps)
                f = soft.soft_iou(outline)
                opt.zero_grad(set_to_none=True)
                (-f.sum()).backward()
                opt.step()
                del soft, f
                if it % s.check_every == 0 or it == s.iterations:
                    with torch.no_grad():
                        cand = base + self._interp(knots, span) * scale
                        self._write(hard, start, ink, cand, steps)
                        score = _iou(hard.mask(), outline)
                        better = score > best
                        best = torch.where(better, score, best)
                        best_rows = torch.where(better[:, None, None], cand, best_rows)
            with torch.no_grad():
                self._write(hard, start, ink, best_rows, steps)
                written = hard.mask()
                live = torch.zeros(g_count, dtype=torch.bool, device=dev)
                live[idx] = True
                for a, g in enumerate(act):
                    n = int(steps[a])
                    cur[g, int(first[a]) + 1:int(first[a]) + 1 + n] = best_rows[a, :n]
                    k = stroke[a]
                    stroke_ink[g][k] |= written[a]
                    start_iou[g][k] = float(first_iou[a])
                    best_iou[g][k] = float(best[a])
                full = torch.zeros(g_count, span, 6, dtype=torch.float64, device=dev)
                full_steps = torch.zeros(g_count, dtype=torch.long, device=dev)
                full[idx] = best_rows
                full_steps[idx] = steps
                for j in range(span):
                    exact.step(full[:, j] - exact.pose6, live & (j < full_steps))
            print(f"stroke round {r + 1}: {len(act)} glyphs, {span} steps, IoU {float(first_iou.mean()):.4f} -> "
                  f"{float(best.mean()):.4f} ({time.time() - began:.0f} s)", flush=True)
        whole = _iou(exact.mask(), torch.as_tensor(np.stack(targets), device=dev)).cpu().numpy()
        return StrokeResult(start_iou=start_iou, best_iou=best_iou,
                            rows=[cur[g, :int(lengths[g])].cpu().numpy() for g in range(g_count)], glyph_iou=whole,
                            seconds=time.time() - began)
