"""Score of a canvas ink raster against a glyph target: IoU, precision and recall (`ink_score`)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InkScore:
    iou: float
    precision: float
    recall: float


def ink_score(mask: np.ndarray, target: np.ndarray) -> InkScore:
    inter = float((mask & target).sum())
    return InkScore(iou=inter / max(float((mask | target).sum()), 1.0), precision=inter / max(float(mask.sum()), 1.0),
                    recall=inter / max(float(target.sum()), 1.0))
