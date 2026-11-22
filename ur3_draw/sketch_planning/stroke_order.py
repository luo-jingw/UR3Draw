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
`StrokeOrder.improve(ordered, start)` shortens the hops of an ordered group by 2-opt with reversal: reversing the
positions i..j reverses their order and their directions, which changes only the two hops at the ends of the
stretch, d(end[i-1], start[i]) + d(end[j], start[j+1]) -> d(end[i-1], end[j]) + d(start[i], start[j+1]) (the hop
from `start`, the pen position before the group, counts for i = 0; with `start` None it is 0). Each pass takes, for
i = 0 ... n - 2 in turn, the j with the largest saving and applies it when the saving exceeds `MIN_SAVING`; passes
repeat until one applies none. It returns (index into `ordered`, reversed) in the new drawing order.
"""

import numpy as np

MIN_SAVING: float = 1e-9  # m, smallest hop saving a 2-opt move must bring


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

    @staticmethod
    def improve(ordered: list[np.ndarray], start: np.ndarray | None) -> list[tuple[int, bool]]:
        n = len(ordered)
        order = list(range(n))
        flip = [False] * n
        s = np.array([np.asarray(p, dtype=float)[0] for p in ordered]).reshape(n, 2)
        e = np.array([np.asarray(p, dtype=float)[-1] for p in ordered]).reshape(n, 2)
        origin = None if start is None else np.asarray(start, dtype=float).reshape(2)
        improved = n > 1
        while improved:
            improved = False
            for i in range(n - 1):
                prev = origin if i == 0 else e[i - 1]
                j = np.arange(i + 1, n)
                nxt = np.vstack([s[i + 2:], np.full((1, 2), np.nan)]) if i + 2 <= n else np.full((0, 2), np.nan)
                tail_before = np.where(j + 1 < n, np.linalg.norm(e[j] - nxt, axis=1), 0.0)
                tail_after = np.where(j + 1 < n, np.linalg.norm(s[i] - nxt, axis=1), 0.0)
                head_before = 0.0 if prev is None else float(np.linalg.norm(prev - s[i]))
                head_after = np.zeros(len(j)) if prev is None else np.linalg.norm(e[j] - prev, axis=1)
                saving = head_before + tail_before - head_after - tail_after
                k = int(np.argmax(saving))
                if saving[k] > MIN_SAVING:
                    jj = int(j[k])
                    order[i:jj + 1] = order[i:jj + 1][::-1]
                    flip[i:jj + 1] = [not f for f in flip[i:jj + 1][::-1]]
                    s[i:jj + 1], e[i:jj + 1] = e[i:jj + 1][::-1].copy(), s[i:jj + 1][::-1].copy()
                    improved = True
        return list(zip(order, flip))
