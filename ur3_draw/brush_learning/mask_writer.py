"""Masks to brush rows: the glyph-agnostic writer. Its input is normalised masks in the canvas frame; placing the glyph
on the paper and scaling it are the caller's. It reads no font, plan or policy.

`MaskWriter(brush, strokes, path, settings, device)`:
- `write(masks)`: a batch of whole-glyph (H, W) bool canvas masks (`NormMask`); `MaskStrokes.decompose` finds each
  mask's strokes;
- `write_sequences(sequences)`: a batch of `StrokeSequence`s, the strokes given in writing order, each its own mask
  (the stroke's region) and its median (the centreline, in writing direction);
then for each glyph `MaskPathInit.plan` makes start rows from the strokes and `StrokeOptimiser.run` optimises each
stroke's rows against its own region, in order (scheme D's optimiser). Returns per glyph a `MaskWriteResult`: the start
plan, the optimised rows, the per-stroke IoU of the start and the best rows, and the whole-glyph IoU of the best rows.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.mask_path_init import MaskPathInit, MaskPathSettings, MaskPlan
from ur3_draw.brush_learning.mask_strokes import MaskStroke, MaskStrokes, MaskStrokeSettings
from ur3_draw.brush_learning.norm_mask import CANVAS_MM
from ur3_draw.brush_learning.stroke_optimiser import StrokeOptimiser, StrokeSettings
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.brush_learning.stroke_sequence import StrokeSequence
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class MaskWriteResult:
    plan: MaskPlan
    rows: np.ndarray  # (T, 6) canvas mm, optimised
    start_stroke_iou: np.ndarray  # (S,)
    best_stroke_iou: np.ndarray  # (S,)
    glyph_iou: float


class MaskWriter:
    def __init__(self, brush: BrushConfig, strokes: MaskStrokeSettings, path: MaskPathSettings,
                 settings: StrokeSettings, device: torch.device) -> None:
        self.px_per_mm = brush.paper_px_per_m / 1000.0
        self.strokes = MaskStrokes(strokes)
        drag = brush.dragged
        self.init = MaskPathInit(path, drag.k_width, drag.lag_touch * 1000.0, drag.k_lag,
                                 brush.max_depth * 1000.0)
        self.optimiser = StrokeOptimiser(brush, CANVAS_MM, settings, device)

    def plan(self, mask: np.ndarray) -> MaskPlan:
        return self.init.plan(self.strokes.decompose(mask, self.px_per_mm), mask, self.px_per_mm)

    def write(self, masks: list[np.ndarray]) -> list[MaskWriteResult]:
        return self._optimise([self.plan(m) for m in masks])

    def write_sequences(self, sequences: list[StrokeSequence]) -> list[MaskWriteResult]:
        plans = []
        for seq in sequences:
            strokes = [MaskStroke(centreline_mm=m, region=r) for m, r in zip(seq.medians_mm, seq.masks)]
            plans.append(self.init.plan(strokes, seq.target, self.px_per_mm))
        return self._optimise(plans)

    def _optimise(self, plans: list[MaskPlan]) -> list[MaskWriteResult]:
        res = self.optimiser.run([p.rows for p in plans], [StrokeSegments.of(p.stroke_index) for p in plans],
                                 [p.outlines for p in plans], [p.target for p in plans])
        return [MaskWriteResult(plan=p, rows=res.rows[i], start_stroke_iou=res.start_iou[i],
                                best_stroke_iou=res.best_iou[i], glyph_iou=float(res.glyph_iou[i]))
                for i, p in enumerate(plans)]
