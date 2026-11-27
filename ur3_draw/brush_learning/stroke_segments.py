"""The steps of each glyph stroke in a planned glyph's rows, in writing order.

Step t moves the brush from row t to row t + 1. Its ink belongs to the glyph stroke of row t + 1, or of row t where
row t + 1 has none (stroke index -1, in the air), as `stroke_score.py` attributes it; a step between two rows without a
stroke (the approach in the air) belongs to the next stroke, such steps after the last stroke to the last one.
`StrokeSegments.of(stroke_index)`: the runs of consecutive steps of one stroke in order (they tile the steps 0 to
T - 2); a glyph stroke written in several runs has several segments.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StrokeSegments:
    stroke: np.ndarray  # (S,) glyph stroke of each segment
    start: np.ndarray  # (S,) its first step
    end: np.ndarray  # (S,) one past its last step

    @staticmethod
    def of(stroke_index: np.ndarray) -> "StrokeSegments":
        si = np.asarray(stroke_index)
        owner = np.where(si[1:] >= 0, si[1:], si[:-1])
        if not (owner >= 0).any():
            raise ValueError("no step belongs to a stroke")
        following = -1
        for t in range(len(owner) - 1, -1, -1):
            if owner[t] < 0:
                owner[t] = following
            else:
                following = owner[t]
        owner[owner < 0] = owner[owner >= 0][-1]
        cut = np.flatnonzero(np.diff(owner)) + 1
        start = np.concatenate([[0], cut])
        end = np.concatenate([cut, [len(owner)]])
        return StrokeSegments(stroke=owner[start], start=start, end=end)

    def __len__(self) -> int:
        return len(self.stroke)
