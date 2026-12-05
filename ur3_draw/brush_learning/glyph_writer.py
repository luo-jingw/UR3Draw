"""A glyph written stroke by stroke on the exact stepper, the tip turned back to a fresh brush's before each stroke.

The brush's tip direction is the one piece of its state that outlasts a lift (`GpuBrushStepper`: contact and press
reset when the brush leaves the paper, the tip direction stays and turns with the handle's twist in the air). A stroke
written after another therefore touches down with the tip where the last stroke left it, not where a fresh brush has
it (`init_angle_deg`); the stroke network and the stroke labels assume a fresh brush.

`GlyphWriter(brush, canvas_mm, air_mm, air_step_mm, device).write(strokes)`: each stroke's rows (T_k, 6), starting
with a row in the air above its first point (`StrokeRows`, `MaskPathInit`), in order. Before every stroke but the
first, the brush moves at `air_mm` above the paper to the stroke's first row, `air_step_mm` per row and at most
`MAX_AIR_TURN` of twist per row, and turns its twist by the angle that brings the tip direction to the fresh brush's;
the stroke's twist channel is offset by the same amount (only changes of twist act on the brush), so each stroke's ink
equals the ink it leaves written alone from a fresh brush. Returns `GlyphWrite`: the rows (T, 6), replayable from a
reset at the first row; the stroke index (T,) (the stroke's rows after its first one carry its index, the first row and
the moves in the air -1); the ink (H, W) bool.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.config.brush_config import BrushConfig

MAX_AIR_TURN: float = math.pi / 4.0


@dataclass(frozen=True)
class GlyphWrite:
    rows: np.ndarray
    index: np.ndarray
    ink: np.ndarray


class GlyphWriter:
    def __init__(self, brush: BrushConfig, canvas_mm: float, air_mm: float, air_step_mm: float,
                 device: torch.device) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.air_mm = air_mm
        self.air_step_mm = air_step_mm
        self.device = device

    def write(self, strokes: list[np.ndarray]) -> GlyphWrite:
        stepper = GpuBrushStepper(self.brush, self.canvas_mm, 1, self.device)
        fresh = stepper.init_dir.cpu().numpy()
        rows: list[np.ndarray] = []
        index: list[int] = []
        for k, stroke in enumerate(strokes):
            r = stroke.copy()
            if k == 0:
                stepper.reset(torch.as_tensor(r[0], dtype=torch.float64, device=self.device)[None])
            else:
                here = stepper.snapshot().pose6[0].cpu().numpy()
                tip = stepper.snapshot().dir[0].cpu().numpy()
                turn = math.remainder(math.atan2(fresh[1], fresh[0]) - math.atan2(tip[1], tip[0]), 2.0 * math.pi)
                r[:, 3] += here[3] + turn - r[0, 3]
                n = max(math.ceil(float(np.linalg.norm(r[0, :2] - here[:2])) / self.air_step_mm),
                        math.ceil(abs(turn) / MAX_AIR_TURN), 1)
                f = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
                move = here + f * (r[0] - here)
                move[:, 2] = -self.air_mm
                for row in move:
                    self._step(stepper, row)
                rows.append(move)
                index += [-1] * len(move)
                self._step(stepper, r[0])
            for row in r[1:]:
                self._step(stepper, row)
            rows.append(r)
            index += [-1] + [k] * (len(r) - 1)
        return GlyphWrite(rows=np.concatenate(rows), index=np.array(index, dtype=np.int64),
                          ink=stepper.mask()[0].cpu().numpy())

    def _step(self, stepper: GpuBrushStepper, row: np.ndarray) -> None:
        target = torch.as_tensor(row, dtype=torch.float64, device=self.device)[None]
        stepper.step(target - stepper.snapshot().pose6)
