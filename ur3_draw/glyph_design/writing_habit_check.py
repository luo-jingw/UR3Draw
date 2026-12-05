"""Checks of a glyph design against human writing habits, for the agent to read after every change to a design.

`WritingHabitCheck(table)` (`table`: cnchar's `StrokeTypeTable`); `check(design, standard)` with `standard` the same
character's Make Me a Hanzi glyph (its stroke order and medians are the human reference) -> `HabitReport`:
- count: the design's strokes against the standard's and cnchar's counts;
- order: the design's strokes matched one to one to the standard's (`linear_sum_assignment` on the mean distance
  between medians resampled to `SAMPLES` points, both designs scaled by their own union's bounding box); stroke k should
  match standard stroke k;
- direction: a stroke whose reversed median is nearer its match than the median itself by more than `REVERSE_MARGIN`
  (of the bounding box) runs backwards;
- shape: the median segmented under cnchar's stroke type at the matched position (`LimbSegmenter`); every limb's
  direction should lie within its kind's range.
`HabitReport.lines()` gives one line per stroke (match, flags, cnchar type, fit score) and a last line with the
verdict: "habits: ok" or the number of flagged strokes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from glyph_sources.glyph import Glyph
from glyph_sources.limb_segmentation import LimbSegmenter
from glyph_sources.stroke_types import StrokeTypeTable
from ur3_draw.glyph_design.glyph_design import GlyphDesign

SAMPLES: int = 16
REVERSE_MARGIN: float = 0.02


@dataclass(frozen=True)
class StrokeHabit:
    index: int
    match: int | None  # standard stroke index
    type_name: str | None  # cnchar stroke type at the matched position
    fit_score: float | None
    flags: tuple[str, ...]


@dataclass(frozen=True)
class HabitReport:
    char: str
    count: int
    standard_count: int
    cnchar_count: int | None
    strokes: tuple[StrokeHabit, ...]

    def flagged(self) -> int:
        return sum(1 for s in self.strokes if s.flags) + (self.count != self.standard_count)

    def lines(self) -> list[str]:
        out = [f"{self.char}: {self.count} strokes (standard {self.standard_count}, cnchar {self.cnchar_count})"]
        for s in self.strokes:
            fit = "" if s.fit_score is None else f" fit {s.fit_score:.2f}"
            out.append(f"  stroke {s.index}: matches standard {s.match} {s.type_name or ''}{fit}"
                       f"  {'; '.join(s.flags) if s.flags else 'ok'}")
        n = self.flagged()
        out.append("habits: ok" if n == 0 else f"habits: {n} flagged")
        return out


def _resample(line: np.ndarray, n: int) -> np.ndarray:
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.linspace(0.0, arc[-1], n)
    return np.stack([np.interp(at, arc, line[:, 0]), np.interp(at, arc, line[:, 1])], axis=1)


def _unit(medians: list[np.ndarray], outlines: list[np.ndarray]) -> list[np.ndarray]:
    pts = np.concatenate(outlines, axis=0)
    low, high = pts.min(axis=0), pts.max(axis=0)
    size = float((high - low).max())
    return [(m - low) / size for m in medians]


class WritingHabitCheck:
    def __init__(self, table: StrokeTypeTable) -> None:
        self.table = table
        self.segmenter = LimbSegmenter()

    def check(self, design: GlyphDesign, standard: Glyph) -> HabitReport:
        mine = _unit([s.median for s in design.strokes], [s.outline for s in design.strokes])
        ref = _unit([s.median for s in standard.strokes], [s.outline for s in standard.strokes])
        a = np.stack([_resample(m, SAMPLES) for m in mine])
        b = np.stack([_resample(m, SAMPLES) for m in ref])
        forward = np.linalg.norm(a[:, None] - b[None], axis=-1).mean(-1)
        backward = np.linalg.norm(a[:, None, ::-1] - b[None], axis=-1).mean(-1)
        rows, cols = linear_sum_assignment(np.minimum(forward, backward))
        match = {int(r): int(c) for r, c in zip(rows, cols)}
        types = self.table.types(design.char, len(standard.strokes))
        habits = []
        for k, stroke in enumerate(design.strokes):
            flags: list[str] = []
            j = match.get(k)
            type_name, fit = None, None
            if j is None:
                flags.append("no standard stroke left to match (extra stroke)")
            else:
                if j != k:
                    flags.append(f"order: written at position {k}, the standard writes it at position {j}")
                if backward[k, j] + REVERSE_MARGIN < forward[k, j]:
                    flags.append("direction: written backwards")
                if types is not None:
                    seg = self.segmenter.segment(stroke.median, types[j])
                    type_name, fit = seg.name, seg.fit_score
                    for kind, ok, dev in zip(seg.limbs, seg.in_range, seg.deviations_deg):
                        if not ok:
                            flags.append(f"shape: {kind.value} off its direction by {dev:+.0f} deg")
            habits.append(StrokeHabit(index=k, match=j, type_name=type_name, fit_score=fit, flags=tuple(flags)))
        return HabitReport(char=design.char, count=len(design.strokes), standard_count=len(standard.strokes),
                           cnchar_count=self.table.stroke_count(design.char), strokes=tuple(habits))
