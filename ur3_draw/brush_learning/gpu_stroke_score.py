"""Per-stroke ink of replayed rows in the exact GPU stepper, batched: the counts of `stroke_score.py` for many glyphs.

`GpuStrokeScore.counts(rows, segments, outlines)`: the rows of each glyph replayed in a `GpuBrushStepper` (as
`replay_iou`); at the end of every segment (`StrokeSegments`) the glyph's raster joins the ink of the segment's stroke
and is cleared, so that each stroke's ink is what the brush wrote in its segments (the dynamics do not read the
raster). Returns per glyph (strokes, 3) int: the outline's area, the intersection and the union of the ink with it.
`summary(counts)`: the mean IoU of the strokes of at least `MIN_STROKE_PX` pixels and the pooled IoU of all strokes.
"""

import numpy as np
import torch

from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.stroke_score import MIN_STROKE_PX
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.config.brush_config import BrushConfig


class GpuStrokeScore:
    def __init__(self, brush: BrushConfig, canvas_mm: float, device: torch.device) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.device = device

    def counts(self, rows: list[np.ndarray], segments: list[StrokeSegments],
               outlines: list[np.ndarray]) -> list[np.ndarray]:
        dev = self.device
        g_count = len(rows)
        lengths = torch.as_tensor([len(r) for r in rows], device=dev)
        t_max = int(lengths.max())
        pad = torch.as_tensor(np.stack([np.concatenate([r, np.repeat(r[-1:], t_max - len(r), 0)]) for r in rows]),
                              dtype=torch.float64, device=dev)
        ink = [torch.zeros(o.shape, dtype=torch.bool, device=dev) for o in outlines]
        ends: dict[int, list[tuple[int, int]]] = {}
        for g, sg in enumerate(segments):
            for k, e in zip(sg.stroke, sg.end):
                ends.setdefault(int(e), []).append((g, int(k)))
        st = GpuBrushStepper(self.brush, self.canvas_mm, g_count, dev)
        st.reset(pad[:, 0])
        for t in range(t_max - 1):
            st.step(pad[:, t + 1] - st.pose6, (t + 1) < lengths)
            for g, k in ends.get(t + 1, []):
                ink[g][k] |= st.raster[g] > 0
                st.raster[g] = 0
        out = []
        for g in range(g_count):
            o = torch.as_tensor(outlines[g], device=dev)
            area = o.flatten(1).sum(-1)
            inter = (ink[g] & o).flatten(1).sum(-1)
            union = (ink[g] | o).flatten(1).sum(-1)
            out.append(torch.stack([area, inter, union], dim=1).cpu().numpy())
        return out

    @staticmethod
    def summary(counts: np.ndarray) -> tuple[float, float]:
        """(strokes, 3) counts -> (mean IoU of the strokes of at least `MIN_STROKE_PX` px, pooled IoU)."""
        big = counts[:, 0] >= MIN_STROKE_PX
        mean = float(np.mean(counts[big, 1] / np.maximum(counts[big, 2], 1))) if big.any() else float("nan")
        return mean, float(counts[:, 1].sum() / max(counts[:, 2].sum(), 1))
