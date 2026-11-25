"""Markdown table of a glyph's stroke-shape score (`GlyphShapeScore`, `draw_metrics/stroke_shape_score.py`), the text
an agent reads beside the overlay and the IoU.

`ShapeScoreTable.markdown(title, notes, score, target)` -> str: a heading with `title`, the lines of `notes` (e.g. the
glyph IoU), the glyph score with its part counts and the score's definition, then one row per scored feature: the
stroke (1-based, as in the overlays) and its score, the part, its reference category and score, the feature, its
measured value, the reference median [interquartile range], the signed distance z and the feature score. With `target`
(the score of the target outline on its own parts) the stroke, part and feature scores and the value carry the
target's in parentheses. A missing part (the target measures it, the ink does not) is one row with its reason; the
unscored parts follow as a list. Missing values are "–".
"""

import numpy as np

from draw_metrics.stroke_shape_score import MISSING, FeatureScore, GlyphShapeScore, PartScore

MISSING_VALUE: str = "–"
DEFINITION: str = ("feature score 2 (1 - Phi(0.674 |z|)), z = (value - median) / (upper or lower quartile - median): "
                   "1 at the reference median, 0.5 at a quartile, 0.18 at twice that distance; part score the mean of "
                   "its features, stroke and glyph scores the mean of their parts")


class ShapeScoreTable:
    @staticmethod
    def markdown(title: str, notes: list[str], score: GlyphShapeScore, target: GlyphShapeScore | None) -> str:
        f = ShapeScoreTable._number
        nan = float("nan")
        strokes = {} if target is None else {s.stroke: s for s in target.strokes}
        parts: dict[tuple[int, str], PartScore] = {} if target is None else {
            (s.stroke, p.part): p for s in target.strokes for p in s.parts}
        features: dict[tuple[int, str, str], FeatureScore] = {} if target is None else {
            (s.stroke, p.part, x.feature): x for s in target.strokes for p in s.parts for x in p.features}

        def pair(v: float, t: float | None, digits: int) -> str:
            return f(v, digits) if t is None else f"{f(v, digits)} ({f(t, digits)})"

        lines = [f"# {title}", ""]
        lines += [f"- {n}" for n in notes]
        lines += [f"- shape score {f(score.score, 3)} over {score.parts} parts ({score.missing} missing on the ink, "
                  f"scored 0); {score.unscored} parts unscored", f"- {DEFINITION}", "",
                  "| Stroke | Stroke score | Part | Category | Part score | Feature | Value | Reference median [IQR] "
                  "| z | Score |", "|" + "---|" * 10]
        for s in score.strokes:
            ts = None if target is None else (strokes[s.stroke].score if s.stroke in strokes else nan)
            stroke = f"{s.stroke + 1} | {pair(s.score, ts, 2)}"
            for p in s.parts:
                tp = None if target is None else (parts[(s.stroke, p.part)].score if (s.stroke, p.part) in parts
                                                  else nan)
                part = f"{p.part} | {p.category} | {pair(p.score, tp, 2)}"
                if p.status == MISSING:
                    lines.append(f"| {stroke} | {part} | missing: {p.reason} | | | | |")
                    stroke = " | "
                    continue
                for x in p.features:
                    tx = features.get((s.stroke, p.part, x.feature))
                    tv = None if target is None else (nan if tx is None else tx.value)
                    tz = None if target is None else (nan if tx is None else tx.score)
                    lines.append(f"| {stroke} | {part} | {x.feature} | {pair(x.value, tv, 2)} | {f(x.median, 2)} "
                                 f"[{f(x.low, 2)}, {f(x.high, 2)}] | {f(x.z, 1)} | {pair(x.score, tz, 2)} |")
                    stroke, part = " | ", " | | "
        unscored = [f"stroke {s.stroke + 1} {u.part} ({u.label}): {u.reason}" for s in score.strokes
                    for u in s.unscored]
        if unscored:
            lines += ["", "Unscored parts:", ""] + [f"- {u}" for u in unscored]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _number(v: float, digits: int) -> str:
        """`v` with `digits` decimals (-0 as 0), `MISSING_VALUE` for NaN."""
        return f"{round(v, digits) + 0.0:.{digits}f}" if np.isfinite(v) else MISSING_VALUE
