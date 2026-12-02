"""One iteration of the per-stroke optimisation (`stroke_optimiser.py`) captured as a CUDA graph, so that the thousands
of small kernels of a segment's forward and backward pass launch at once.

`StrokeIterationGraph(brush, canvas_mm, start, ink, base, steps, outline, knot_rows, scale, lr, tau_mm, relax_mm,
smooth, start_offset)`:
a batch of segments, each from its stepper state `start` (`BrushStepperState`) with the stroke's earlier ink `ink`
(B, H, W bool), its rows `base` (B, L, 6) of which glyph a takes the first `steps[a]`, and its stroke's outline (B, H, W
bool). It owns the knot offsets `knots` (B, K, 6; zero at first, knots every `knot_rows` rows, linear in between, in
units of `scale`) and their Adam state (`lr`). `iterate(tau)`: restore `start` in a `DiffBrushStepper` (soft raster of
width tau, at most `tau_mm`; tension switch relaxed by `relax_mm`; fixed windows), load `ink`, write the rows
`rows()` = base + offsets and take an Adam step on the negative soft IoU against `outline` plus the smoothness penalty,
all by one graph replay.

Smoothness penalty, per segment: the mean over its rows of sum_axis smooth[axis] * (second difference of the offsets in
units of `scale`)^2, the row before the segment (the start, already written) at `start_offset` (B, 6; the offset the
earlier segments left on it, in units of `scale`), so that the offsets run on continuously from the earlier segments;
`smooth` all zero leaves the soft IoU alone.

Windows: per row, as wide as the largest footprint of the row in `base` needs plus `WINDOW_SLACK_PX`. Each replay
records per row the largest window its footprints needed; `fit_windows()` reads them (a host sync) and, where they
exceed the windows, widens those rows' windows and captures again; until then those footprints were cut to the window.

Capture: `WARMUP` iteration on a side stream (the knots and the Adam state restored after them), then one iteration
recorded with the gradient unset (the backward pass writes it into the graph's memory, as in PyTorch's whole-network
capture).
"""

import torch

from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.gpu_stepper import BrushStepperState
from ur3_draw.config.brush_config import BrushConfig

WINDOW_SLACK_PX: int = 8
WARMUP: int = 1


class StrokeIterationGraph:
    def __init__(self, brush: BrushConfig, canvas_mm: float, start: BrushStepperState, ink: torch.Tensor,
                 base: torch.Tensor, steps: torch.Tensor, outline: torch.Tensor, knot_rows: int,
                 scale: tuple[float, ...], lr: float, tau_mm: float, relax_mm: float,
                 smooth: tuple[float, ...], start_offset: torch.Tensor) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.start = start
        self.ink = ink
        self.base = base
        self.steps = steps
        self.outline = outline
        self.knot_rows = knot_rows
        self.tau_mm = tau_mm
        self.relax_mm = relax_mm
        dev = base.device
        self.scale = torch.as_tensor(scale, dtype=torch.float64, device=dev)
        self.smooth = torch.as_tensor(smooth, dtype=torch.float64, device=dev)
        self.use_smooth = any(v != 0.0 for v in smooth)
        self.start_offset = start_offset
        batch, span = base.shape[0], base.shape[1]
        self.knots = torch.zeros(batch, (span - 1) // knot_rows + 2, 6, dtype=torch.float64, device=dev,
                                 requires_grad=True)
        self.adam = torch.optim.Adam([self.knots], lr=lr, capturable=True)
        self.need = torch.zeros(span, dtype=torch.long, device=dev)
        self.windows = [1] * span
        self.windows = [n + WINDOW_SLACK_PX for n in self._needed()]
        self.captures = 0
        self._capture()

    def rows(self) -> torch.Tensor:
        """(B, L, 6) the rows of the current offsets."""
        with torch.no_grad():
            return self.base + self._offsets(self.knots)

    def iterate(self, tau_mm: float) -> None:
        self.soft.set_tau(tau_mm)
        self.graph.replay()

    def fit_windows(self) -> None:
        need = self.need.tolist()
        if any(n > w for n, w in zip(need, self.windows)):
            self.windows = [max(w, n + WINDOW_SLACK_PX) for n, w in zip(need, self.windows)]
            self._capture()

    def _units(self, knots: torch.Tensor) -> torch.Tensor:
        """(B, L, 6) the offsets of the rows in units of `scale`."""
        e = self.knot_rows
        span = self.base.shape[1]
        t = torch.arange(span, device=knots.device)
        k0 = torch.clamp(t // e, max=knots.shape[1] - 2)
        w = ((t - k0 * e).to(torch.float64) / e)[None, :, None]
        return (1.0 - w) * knots[:, k0] + w * knots[:, k0 + 1]

    def _offsets(self, knots: torch.Tensor) -> torch.Tensor:
        return self._units(knots) * self.scale

    def _roughness(self, knots: torch.Tensor) -> torch.Tensor:
        """(B,) the smoothness penalty of the offsets."""
        u = self._units(knots)
        ext = torch.cat([self.start_offset[:, None], u], dim=1)
        d2 = ext[:, 2:] - 2.0 * ext[:, 1:-1] + ext[:, :-2]
        valid = (torch.arange(d2.shape[1], device=u.device)[None, :] + 1 < self.steps[:, None]).to(torch.float64)
        per_row = (d2 ** 2 * self.smooth).sum(-1)
        return (per_row * valid).sum(-1) / valid.sum(-1).clamp_min(1.0)

    def _stepper(self) -> DiffBrushStepper:
        return DiffBrushStepper(self.brush, self.canvas_mm, self.base.shape[0], self.base.device, self.tau_mm,
                                self.relax_mm, self.windows[0])

    def _write(self, soft: DiffBrushStepper, rows: torch.Tensor) -> None:
        """Rows j through windows `windows[j]`; `need[j]` the largest window their footprints needed."""
        soft.restore(self.start)
        soft.load_ink(self.ink)
        for j in range(rows.shape[1]):
            soft.set_window(self.windows[j])
            soft.step(rows[:, j] - soft.pose6, j < self.steps)
            with torch.no_grad():
                self.need[j].copy_(soft.need_px)
                soft.need_px.zero_()

    def _needed(self) -> list[int]:
        """Per row the largest window the footprints of `base` need (a forward pass through the current windows)."""
        with torch.no_grad():
            self._write(self._stepper(), self.base)
        return self.need.tolist()

    def _iteration(self, soft: DiffBrushStepper) -> None:
        self._write(soft, self.base + self._offsets(self.knots))
        loss = -soft.soft_iou(self.outline).sum()
        if self.use_smooth:
            loss = loss + self._roughness(self.knots).sum()
        loss.backward()
        self.adam.step()

    def _state(self) -> list[torch.Tensor]:
        state = self.adam.state.get(self.knots, {})
        return [self.knots] + [state[k] for k in sorted(state)]

    def _capture(self) -> None:
        """Warm-up and capture each through their own stepper, the previous ones released first, so that no autograd
        graph of an earlier stream keeps the knots' gradient accumulator alive."""
        self.graph = None
        self.soft = None
        saved = [t.detach().clone() for t in self._state()]
        side = torch.cuda.Stream(device=self.base.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(WARMUP):
                self.adam.zero_grad(set_to_none=True)
                self._iteration(self._stepper())
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            state = self._state()
            for t in state[len(saved):]:
                t.zero_()
            for t, v in zip(state, saved):
                t.copy_(v)
        self.adam.zero_grad(set_to_none=True)
        soft = self._stepper()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._iteration(soft)
        self.soft = soft
        self.graph = graph
        self.captures += 1
