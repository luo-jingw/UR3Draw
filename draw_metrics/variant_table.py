"""Per-stroke measures of the variants of one glyph's stroke program in one run, side by side (`program_glyphs.py arm`
or `replay` with `--variants`).

A variant is one program of the glyph, labelled by its file stem `<font>_<char>_<label>`. Per variant
(`VariantMeasures`): the glyph measures of its ink (IoU, precision, recall, the IoU of its ideal replay, rows, missing
and excess pixels) and per glyph stroke (`VariantStroke`):
- from `GlyphDiagnostics.measure_paths`: head and tail disc IoU, missing and excess pixels, mean |width error| (mm);
- the foot disc IoU of a hook stroke (`HookFeet`, `draw_metrics/hook_feet.py`), NaN for other strokes;
- the process summary (`ProgramProcess`) over the program strokes that write the glyph stroke: their pressed rows, the
  largest tip lag, |cross-track error|, contact miss and |depth error| at their keypoints (mm);
- the stroke-shape score against BCSS (`StrokeShapeScore.score`, `draw_metrics/stroke_shape_score.py`), NaN for a
  stroke without a counted part; per variant the glyph's shape score.

`VariantTable.strokes(diagnostics, feet, process, shape)` builds the `VariantStroke`s of one variant;
`VariantTable.markdown(title, glyphs)` writes per glyph a table of the glyph measures (one row per variant) and a table
of the stroke measures (one row per glyph stroke and variant, grouped by stroke). Glyph strokes are numbered from 1 as
in the overlays; "–" marks a missing value.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.glyph_diagnostics import StrokeDiagnostics
from draw_metrics.program_process import ProgramProcess
from draw_metrics.stroke_shape_score import GlyphShapeScore

MISSING: str = "–"


@dataclass(frozen=True)
class VariantStroke:
    stroke: int  # glyph stroke, 0-based
    head: float  # head disc IoU
    tail: float  # tail disc IoU
    foot: float  # foot disc IoU, NaN without a hook
    missing_px: int
    excess_px: int
    abs_width_error_mm: float
    pressed_rows: int  # pressed rows of the program strokes writing it
    tip_lag_max_mm: float
    tip_cross_max_mm: float
    contact_miss_max_mm: float
    depth_error_max_mm: float
    shape: float  # stroke-shape score; NaN without a counted part

    def to_record(self) -> dict[str, object]:
        def v(x: float) -> float | None:
            return round(float(x), 4) if np.isfinite(x) else None

        return dict(stroke=self.stroke, head=v(self.head), tail=v(self.tail), foot=v(self.foot),
                    missing_px=self.missing_px, excess_px=self.excess_px,
                    abs_width_error_mm=v(self.abs_width_error_mm), pressed_rows=self.pressed_rows,
                    tip_lag_max_mm=v(self.tip_lag_max_mm), tip_cross_max_mm=v(self.tip_cross_max_mm),
                    contact_miss_max_mm=v(self.contact_miss_max_mm), depth_error_max_mm=v(self.depth_error_max_mm),
                    shape=v(self.shape))


@dataclass(frozen=True)
class VariantMeasures:
    label: str
    program: str  # file stem
    font: str
    char: str
    iou: float
    precision: float
    recall: float
    replay_iou: float
    rows: int
    missing_px: int
    excess_px: int
    shape_score: float  # the glyph's stroke-shape score; NaN without a counted part
    strokes: tuple[VariantStroke, ...]  # glyph stroke order

    def to_record(self) -> dict[str, object]:
        return dict(label=self.label, program=self.program, font=self.font, char=self.char, iou=self.iou,
                    precision=self.precision, recall=self.recall, replay_iou=self.replay_iou, rows=self.rows,
                    missing_px=self.missing_px, excess_px=self.excess_px,
                    shape_score=self.shape_score if np.isfinite(self.shape_score) else None,
                    strokes=[s.to_record() for s in self.strokes])


class VariantTable:
    @staticmethod
    def strokes(diagnostics: tuple[StrokeDiagnostics, ...], feet: np.ndarray, process: ProgramProcess,
                shape: GlyphShapeScore) -> tuple[VariantStroke, ...]:
        """One `VariantStroke` per glyph stroke of `diagnostics`; `feet` (S,) foot disc IoU, NaN without a foot."""
        scores = {s.stroke: s.score for s in shape.strokes}
        out = []
        for d in diagnostics:
            mine = [s for s in process.strokes if s.stroke == d.stroke]

            def most(values: list[float]) -> float:
                finite = [v for v in values if np.isfinite(v)]
                return float(max(finite)) if finite else float("nan")

            out.append(VariantStroke(
                stroke=d.stroke, head=d.head_overlap, tail=d.tail_overlap, foot=float(feet[d.stroke]),
                missing_px=d.missing_px, excess_px=d.excess_px, abs_width_error_mm=d.abs_width_error_mm,
                pressed_rows=sum(s.pressed_rows for s in mine),
                tip_lag_max_mm=most([s.tip_lag_max_mm for s in mine]),
                tip_cross_max_mm=most([s.tip_cross_max_mm for s in mine]),
                contact_miss_max_mm=most([s.contact_miss_max_mm for s in mine]),
                depth_error_max_mm=most([s.depth_error_max_mm for s in mine]),
                shape=float(scores.get(d.stroke, float("nan")))))
        return tuple(out)

    @staticmethod
    def markdown(title: str, glyphs: list[list[VariantMeasures]]) -> str:
        """`glyphs`: per glyph its variants in run order."""
        f = VariantTable._number
        lines = [f"# {title}", ""]
        for variants in glyphs:
            first = variants[0]
            lines += [f"## {first.char} ({first.font}): variants {', '.join(v.label for v in variants)}", "",
                      "| Variant | Program | IoU | Precision | Recall | Replay IoU | Rows | Missing / excess px | "
                      "Shape |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for v in variants:
                lines.append(f"| {v.label} | {v.program} | {v.iou:.3f} | {v.precision:.3f} | {v.recall:.3f} | "
                             f"{v.replay_iou:.3f} | {v.rows} | {v.missing_px} / {v.excess_px} | "
                             f"{f(v.shape_score, 3)} |")
            lines += ["", "| Stroke | Variant | Head | Tail | Foot | Missing | Excess | \\|W err\\| mm | "
                      "Pressed rows | Tip lag max mm | \\|Cross\\| max mm | Contact miss max mm | "
                      "\\|Depth err\\| max mm | Shape |",
                      "|" + "---|" * 14]
            for k in range(len(first.strokes)):
                for v in variants:
                    s = v.strokes[k]
                    lines.append(f"| {s.stroke + 1} | {v.label} | {f(s.head, 2)} | {f(s.tail, 2)} | {f(s.foot, 2)} | "
                                 f"{s.missing_px} | {s.excess_px} | {f(s.abs_width_error_mm, 2)} | {s.pressed_rows} | "
                                 f"{f(s.tip_lag_max_mm, 2)} | {f(s.tip_cross_max_mm, 2)} | "
                                 f"{f(s.contact_miss_max_mm, 2)} | {f(s.depth_error_max_mm, 2)} | "
                                 f"{f(s.shape, 2)} |")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _number(v: float, digits: int) -> str:
        """`v` with `digits` decimals (-0 as 0), `MISSING` for NaN."""
        return f"{round(v, digits) + 0.0:.{digits}f}" if np.isfinite(v) else MISSING
