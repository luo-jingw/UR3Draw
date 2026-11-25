"""Planned glyphs for training and validating the plan-residual policy, kept on the GPU for imagination.

`PlanPool(glyphs, grid, device)`: the plans' rows padded to the longest plan with copies of the last row
(`rows` (G, T_max, 3) mm), their lengths, and the glyph targets as padded patch-resolution grids (`CanvasGrid`, uint8
= value * 255) with their areas (cells). `glyphs` keeps the `PlannedGlyph` records for rollouts in the stepper.
"""

import numpy as np
import torch

from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.policy_observation import pooled


class PlanPool:
    def __init__(self, glyphs: list[PlannedGlyph], grid: CanvasGrid, px_per_mm: float, device: torch.device) -> None:
        if not glyphs:
            raise ValueError("empty plan pool")
        self.glyphs = glyphs
        t_max = max(len(g.rows) for g in glyphs)
        rows = np.zeros((len(glyphs), t_max, 3), dtype=np.float32)
        targets = np.zeros((len(glyphs), grid.side * grid.side), dtype=np.uint8)
        areas = np.zeros(len(glyphs), dtype=np.float32)
        for i, g in enumerate(glyphs):
            rows[i, :len(g.rows)] = g.rows
            rows[i, len(g.rows):] = g.rows[-1]
            t = grid.pad(pooled(g.target, px_per_mm))
            targets[i] = np.round(t * 255.0).astype(np.uint8).reshape(-1)
            areas[i] = max(float(t.sum()), 1.0)
        self.rows = torch.as_tensor(rows, device=device)
        self.length = torch.as_tensor([len(g.rows) for g in glyphs], device=device)
        self.target = torch.as_tensor(targets, device=device)
        self.area = torch.as_tensor(areas, device=device)
