"""Writing a whole glyph with a stroke controller in the brush stepper: the glyph's stroke tasks in order on one
paper (the first after a reset, the others with `keep_ink`), scored against the glyph target (IoU, precision,
recall of the final canvas ink)."""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_learning.stroke_stepper import StrokeStepper
from ur3_draw.brush_learning.glyph_strokes import GlyphTask
from ur3_draw.brush_learning.policy_rollout import InkScore, StrokeController, StrokeRollout, ink_score


@dataclass(frozen=True)
class GlyphRecord:
    mask: np.ndarray
    score: InkScore
    steps: int


class GlyphRollout:
    def __init__(self, stepper: StrokeStepper) -> None:
        self.stepper = stepper
        self.rollout = StrokeRollout(stepper)

    def run(self, glyph: GlyphTask, controller: StrokeController) -> GlyphRecord:
        steps = 0
        for k, task in enumerate(glyph.strokes):
            rec = self.rollout.run(task, controller, keep_ink=k > 0)
            steps += len(rec.actions)
        mask = self.stepper.mask() > 0 if glyph.strokes else np.zeros_like(glyph.target)
        return GlyphRecord(mask=mask.copy(), score=ink_score(mask, glyph.target), steps=steps)
