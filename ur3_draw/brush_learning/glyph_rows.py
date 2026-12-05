"""A glyph's rows from its strokes' rows: the strokes in order, joined by straight moves in the air.

`GlyphRows(air_mm, air_step_mm).join(strokes)`: each stroke's rows (T_k, 6) start with a row in the air above its
first point (`StrokeRows`, `MaskPathInit`); between strokes the brush moves at `air_mm` above the paper from the last
row's point to the next stroke's first, `air_step_mm` per row. Returns the rows (T, 6) and the stroke index (T,): the
stroke's rows after its first one carry its index, the first row and the moves in the air -1.
"""

import numpy as np


class GlyphRows:
    def __init__(self, air_mm: float, air_step_mm: float) -> None:
        self.air_mm = air_mm
        self.air_step_mm = air_step_mm

    def join(self, strokes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        index: list[int] = []
        for k, r in enumerate(strokes):
            if rows:
                here, there = rows[-1][-1, :2], r[0, :2]
                n = max(int(np.ceil(np.linalg.norm(there - here) / self.air_step_mm)), 1)
                f = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
                if len(f):
                    move = np.zeros((len(f), 6))
                    move[:, :2] = here + f * (there - here)
                    move[:, 2] = -self.air_mm
                    rows.append(move)
                    index += [-1] * len(f)
            rows.append(r)
            index += [-1] + [k] * (len(r) - 1)
        return np.concatenate(rows), np.array(index, dtype=np.int64)
