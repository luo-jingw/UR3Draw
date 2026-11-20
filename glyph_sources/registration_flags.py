"""Quality flags of a stroke registration: observations with fixed thresholds, not pass/fail checks.

A registered glyph is flagged when
- the share of the font ink assigned to a stroke is below `ASSIGNED_MIN` (ink assigned);
- the smallest relative Jacobian determinant of the deformation is below `FOLD_DET_MIN` (fold or collapse);
- a stroke's share ratio lies outside `SHARE_RATIO_RANGE` (share ratio);
- a stroke has less than `MEDIAN_INSIDE_MIN` of its median samples inside its own outline (median inside).
A failed registration carries its failure text and no flags from the strokes.
"""

from dataclasses import dataclass

from glyph_sources.stroke_registration import RegistrationReport

ASSIGNED_MIN: float = 0.97              # flag: share of the font ink assigned to a stroke below this
SHARE_RATIO_RANGE: tuple[float, float] = (0.5, 2.0)   # flag: a stroke's share ratio outside this range
MEDIAN_INSIDE_MIN: float = 0.9          # flag: a stroke's median samples inside its outline below this share
FOLD_DET_MIN: float = 0.05              # flag: smallest relative Jacobian determinant below this (fold or collapse)


@dataclass(frozen=True)
class GlyphFlags:
    char: str
    failure: str                        # empty when the registration produced a glyph
    reasons: tuple[str, ...]            # one text per flag
    ink_assigned: bool
    fold: bool
    share_ratio: bool                   # at least one stroke
    median_inside: bool                 # at least one stroke

    @staticmethod
    def of(report: RegistrationReport) -> "GlyphFlags":
        reasons: list[str] = []
        ink_assigned = report.ink_assigned_share < ASSIGNED_MIN
        fold = report.min_jacobian_det < FOLD_DET_MIN
        share_ratio = median_inside = False
        if ink_assigned:
            reasons.append(f"ink assigned {report.ink_assigned_share:.3f}")
        if fold:
            reasons.append(f"min Jacobian det {report.min_jacobian_det:.3f}")
        for k, q in enumerate(report.strokes):
            if q.empty:
                continue
            if not SHARE_RATIO_RANGE[0] <= q.share_ratio <= SHARE_RATIO_RANGE[1]:
                share_ratio = True
                reasons.append(f"stroke {k + 1} share ratio {q.share_ratio:.2f}")
            if q.median_inside < MEDIAN_INSIDE_MIN:
                median_inside = True
                reasons.append(f"stroke {k + 1} median inside {q.median_inside:.2f}")
        return GlyphFlags(char=report.char, failure=report.failure, reasons=tuple(reasons), ink_assigned=ink_assigned,
                          fold=fold, share_ratio=share_ratio, median_inside=median_inside)

    def flagged(self) -> bool:
        """A failure or at least one flag."""
        return bool(self.failure or self.reasons)
