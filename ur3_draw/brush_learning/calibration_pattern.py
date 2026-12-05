"""The calibration pattern: strokes written before the characters, whose ink identifies the brush's footprint factors
(`brush_identifier.py`).

`PatternStroke(name, kind, path, depth_mm, step_mm, hold_rows, flick_rows, lean)`: a stroke along the polyline
`path` (canvas mm, x right, y down) pressed `depth_mm`, one row per `step_mm` of arc length:
- descent: `DESCENT_ROWS` rows from `AIR_MM` above the paper to the depth, at the path's start;
- `hold_rows` rows held there;
- the path's samples, the last `flick_rows` of them rising linearly to the paper top while moving (a flick);
- lift: `LIFT_ROWS` rows up to `AIR_MM` above the paper at the last point.
The handle leans by `lean` (the canvas lean vector, rad) through the whole stroke; twist 0.

`CalibrationPattern(strokes)`:
- `rows()`: (T, 6) rows (`pose6.py`): from `AIR_MM` above the first stroke's start through every stroke, the moves
  between strokes at `AIR_MM` at most `TRANSIT_MM` per row with the lean changing linearly to the next stroke's.
- `spans()`: per stroke its first and last row.
- `boxes(margin_mm)`: per stroke the box (x0, y0, x1, y1 mm) around its path.
`CalibrationPattern.default()` on the 100 mm canvas:
- depth ladder: 8 lines along +x, 26 mm at 1 mm per row, −0.5 to 3.0 mm deep (the lines of
  `ur3_draw/brush_pipeline/height_calibration.py`);
- speed: 2 mm deep at 0.5 and 2 mm per row;
- hold: 3 mm deep, 10 rows held before moving;
- flick: 2.5 mm deep, rising over the last 8 rows;
- turns: a 90° corner and a 150° turn, 2 mm deep;
- lean: 2 mm deep with the handle leaned 15° towards +x, −x, +y and −y, and 25° towards +y.
"""

import math
from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_learning.pose6 import POSE6_DIM

AIR_MM: float = 3.0  # height above the paper between strokes
DESCENT_ROWS: int = 6
LIFT_ROWS: int = 4
TRANSIT_MM: float = 5.0  # largest move per row in the air


@dataclass(frozen=True)
class PatternStroke:
    name: str
    kind: str
    path: tuple[tuple[float, float], ...]
    depth_mm: float
    step_mm: float = 1.0
    hold_rows: int = 0
    flick_rows: int = 0
    lean: tuple[float, float] = (0.0, 0.0)

    def samples(self) -> np.ndarray:
        """(N, 2) points every `step_mm` of arc length along the path, both ends included."""
        pts = np.asarray(self.path, dtype=np.float64)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(math.ceil(arc[-1] / self.step_mm)) + 1)
        s = np.linspace(0.0, arc[-1], n)
        return np.stack([np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])], axis=1)

    def stroke_rows(self) -> np.ndarray:
        """(R, 6) rows of the stroke from the first descent row to the last lift row."""
        pts = self.samples()
        d = self.depth_mm
        depth = [-AIR_MM + (d + AIR_MM) * k / DESCENT_ROWS for k in range(1, DESCENT_ROWS + 1)]
        xy = [pts[0]] * DESCENT_ROWS
        depth += [d] * self.hold_rows
        xy += [pts[0]] * self.hold_rows
        n = len(pts)
        for i in range(n):
            k = i - (n - self.flick_rows)
            depth.append(d * (1.0 - (k + 1) / self.flick_rows) if self.flick_rows > 0 and k >= 0 else d)
            xy.append(pts[i])
        last = depth[-1]
        depth += [last + (-AIR_MM - last) * k / LIFT_ROWS for k in range(1, LIFT_ROWS + 1)]
        xy += [pts[-1]] * LIFT_ROWS
        rows = np.zeros((len(depth), POSE6_DIM), dtype=np.float64)
        rows[:, 0:2] = np.asarray(xy)
        rows[:, 2] = depth
        rows[:, 4:6] = self.lean
        return rows


def _line(name: str, kind: str, x0: float, y: float, length: float, depth: float, step_mm: float = 1.0,
          hold_rows: int = 0, flick_rows: int = 0, lean: tuple[float, float] = (0.0, 0.0)) -> PatternStroke:
    return PatternStroke(name, kind, ((x0, y), (x0 + length, y)), depth, step_mm, hold_rows, flick_rows, lean)


class CalibrationPattern:
    def __init__(self, strokes: tuple[PatternStroke, ...]) -> None:
        self.strokes = strokes
        self._rows, self._spans = self._build()

    @staticmethod
    def default() -> "CalibrationPattern":
        lean15, lean25 = math.radians(15.0), math.radians(25.0)
        ladder = tuple(_line(f"depth{d:+.1f}", "ladder", 6.0, 6.0 + 11.0 * k, 26.0, d)
                       for k, d in enumerate(np.arange(-0.5, 3.01, 0.5)))
        c2 = 40.0
        turn = math.radians(150.0)
        other = (
            _line("slow", "speed", c2, 6.0, 26.0, 2.0, step_mm=0.5),
            _line("fast", "speed", c2, 17.0, 26.0, 2.0, step_mm=2.0),
            _line("hold", "hold", c2, 28.0, 20.0, 3.0, hold_rows=10),
            _line("flick", "flick", c2, 39.0, 22.0, 2.5, flick_rows=8),
            PatternStroke("corner90", "turn", ((c2, 50.0), (c2 + 18.0, 50.0), (c2 + 18.0, 64.0)), 2.0),
            PatternStroke("turn150", "turn", ((c2, 73.0), (c2 + 18.0, 73.0),
                                              (c2 + 18.0 + 15.0 * math.cos(turn), 73.0 + 15.0 * math.sin(turn))),
                          2.0),
            _line("lean+x", "lean", 72.0, 6.0, 22.0, 2.0, lean=(lean15, 0.0)),
            _line("lean-x", "lean", 72.0, 17.0, 22.0, 2.0, lean=(-lean15, 0.0)),
            _line("lean+y", "lean", 72.0, 28.0, 22.0, 2.0, lean=(0.0, lean15)),
            _line("lean-y", "lean", 72.0, 39.0, 22.0, 2.0, lean=(0.0, -lean15)),
            _line("lean25+y", "lean", 72.0, 50.0, 22.0, 2.0, lean=(0.0, lean25)),
        )
        return CalibrationPattern(ladder + other)

    def _build(self) -> tuple[np.ndarray, list[tuple[int, int]]]:
        first = self.strokes[0]
        start = np.zeros(POSE6_DIM)
        start[0:2] = first.path[0]
        start[2] = -AIR_MM
        start[4:6] = first.lean
        rows = [start[None]]
        spans = []
        count = 1
        for stroke in self.strokes:
            target = np.zeros(POSE6_DIM)
            target[0:2] = stroke.path[0]
            target[2] = -AIR_MM
            target[4:6] = stroke.lean
            here = rows[-1][-1]
            n = int(math.ceil(np.linalg.norm(target[0:2] - here[0:2]) / TRANSIT_MM))
            if n > 0:
                k = np.arange(1, n + 1)[:, None] / n
                rows.append(here[None] + (target - here)[None] * k)
                count += n
            body = stroke.stroke_rows()
            spans.append((count, count + len(body) - 1))
            rows.append(body)
            count += len(body)
        return np.concatenate(rows, axis=0), spans

    def rows(self) -> np.ndarray:
        return self._rows.copy()

    def spans(self) -> list[tuple[int, int]]:
        return list(self._spans)

    def boxes(self, margin_mm: float) -> list[tuple[float, float, float, float]]:
        out = []
        for stroke in self.strokes:
            p = np.asarray(stroke.path)
            out.append((float(p[:, 0].min() - margin_mm), float(p[:, 1].min() - margin_mm),
                        float(p[:, 0].max() + margin_mm), float(p[:, 1].max() + margin_mm)))
        return out
