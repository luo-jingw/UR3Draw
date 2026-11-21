"""Drawing order of the strokes within one group (the contours, or one hatch layer): greedy nearest neighbour with
reversal.

`StrokeOrder.order(strokes, start)` with strokes (N_i >= 2, 2) painter m and the pen position `start` (2,) (None at
the beginning of the drawing):
- the first stroke is the one whose nearer end lies closest to `start`, drawn from that end (with `start` None: the
  group's first stroke, as given);
- each further stroke is the remaining stroke whose nearer end lies closest to the end of the stroke drawn before,
  drawn from that end (reversed when its end point is nearer than its start point);
- ties: among start points, or among end points, the stroke listed first; between the nearest start point and the
  nearest end point, the start point.

On a hatch layer, whose runs are listed line by line, this gives boustrophedon order: the nearest end of a remaining
run is usually the near end of a run on the neighbouring line, so consecutive lines are drawn in opposite directions.
"""

import numpy as np


class StrokeOrder:
    @staticmethod
    def order(strokes: tuple[np.ndarray, ...], start: np.ndarray | None) -> list[np.ndarray]:
        """The strokes in drawing order, each in its drawing direction."""
        if not strokes:
            return []
        starts = np.array([s[0] for s in strokes], dtype=float)
        ends = np.array([s[-1] for s in strokes], dtype=float)
        remaining = np.ones(len(strokes), dtype=bool)
        ordered = []
        position = None if start is None else np.asarray(start, dtype=float).reshape(2)
        for _ in range(len(strokes)):
            if position is None:
                k, reverse = 0, False
            else:
                d_start = np.where(remaining, np.linalg.norm(starts - position, axis=1), np.inf)
                d_end = np.where(remaining, np.linalg.norm(ends - position, axis=1), np.inf)
                k_start, k_end = int(np.argmin(d_start)), int(np.argmin(d_end))
                if d_end[k_end] < d_start[k_start]:
                    k, reverse = k_end, True
                else:
                    k, reverse = k_start, False
            remaining[k] = False
            stroke = np.asarray(strokes[k], dtype=float)
            stroke = stroke[::-1].copy() if reverse else stroke.copy()
            ordered.append(stroke)
            position = stroke[-1]
        return ordered
