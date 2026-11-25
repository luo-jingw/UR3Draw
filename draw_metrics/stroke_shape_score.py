"""Stroke-shape score: where the measured shape of each stroke end, 折 corner and hook of a glyph's ink falls in a
reference distribution of the same part category (the BCSS brush-written 楷书 statistics,
`draw_metrics/bcss_shape_reference.py`), reported beside IoU.

Feature score. For a feature value x of a part in category c, with the reference median m and quartiles q1 <= m <= q3
of that feature in c, the signed robust distance
    z = (x - m) / max(q3 - m, MIN_HALF_SPREAD)   for x >= m,
    z = (x - m) / max(m - q1, MIN_HALF_SPREAD)   for x < m
(z = +1 / -1 at the quartiles) and the score
    s = erfc(Q75 |z| / sqrt(2)) = 2 (1 - Phi(Q75 |z|)),   Q75 = Phi^-1(0.75),
the two-sided tail probability of x under the split normal distribution with that median and those quartiles: 1 at
the median, 0.5 at a quartile, 0.18 at twice the quartile's distance from the median, 0.04 at three times. A value
drawn from the split normal scores 0.5 on average. Features are the attributes of `EndShape`, `CornerShape` and
`HookShape` named by the reference category (`FeatureReference.feature`).

Part score: the mean of the scores of the part's features whose value is finite; a NaN feature (an overhang of an end
whose direction gives the other axis, a taper not reached within its search window) is left out. A part all of whose
features are NaN scores NaN and is listed as unscored.

Categories (`ShapeReference`): an end belongs to the end category whose `end`, limb kinds and range of the outward
direction (math angle theta = -`EndShape.direction_deg`, 0 right, 90 up; inclusive, wrapping through 180) it matches;
a corner or hook to the category listing its (limb before, limb after) kinds. Parts of no category are unscored.

Parts of a stroke (`StrokeShapeScorer.stroke(stroke, ink, expected, in_range)`):
- the part list is that of `expected` (the shape of the stroke's target outline measured with the same median, body
  width and segmentation) when given, else that of `ink`; the parts are the measured ends ("head", "tail"), corners
  ("corner k") and hooks ("hook k", k the limb boundary);
- a listed part whose category exists and that `ink` measured is scored;
- a listed part that `ink` skipped is missing: with the same median, width and segmentation as the target, a part the
  target measures is skipped on the ink only for a reason of the ink (no ink on the end limb, fewer inked chords than
  needed, no ink at the corner or bend). `MissingParts.ZERO` scores it 0 and counts it; `MissingParts.EXCLUDED` lists
  it as unscored;
- a part `ink` measured that is not listed (the target skipped it) is unscored ("ink only");
- every part of a stroke whose segmentation has a limb out of its direction range (`in_range` False) is unscored.
Stroke score: the mean of the scores of its counted parts (scored and, under ZERO, missing); NaN without one.
Glyph score (`StrokeShapeScorer.glyph`): the mean over every counted part of every stroke, so each end, corner and
hook weighs the same.
"""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.special import erfc

from draw_metrics.stroke_shape import CornerShape, EndShape, HookShape, StrokeShape
from glyph_sources.stroke_types import LimbKind

Q75: float = 0.6744897501960817  # Phi^-1(0.75): the quartile of the standard normal
MIN_HALF_SPREAD: float = 0.02  # least half spread (q3 - m, m - q1) in the feature's unit, against a zero division
SCORED: str = "scored"
MISSING: str = "missing"
DIGITS: int = 4  # decimals of the JSON records


class MissingParts(Enum):
    ZERO = "zero"  # a part the target measures and the ink does not scores 0 and counts
    EXCLUDED = "excluded"  # such a part is listed as unscored


@dataclass(frozen=True)
class FeatureReference:
    feature: str  # attribute of EndShape / CornerShape / HookShape
    n: int  # reference values with a finite value
    median: float
    low: float  # 25th percentile
    high: float  # 75th percentile

    @staticmethod
    def of(feature: str, values: list[float]) -> "FeatureReference":
        """Median and quartiles (`np.percentile`, linear) of the finite `values`; NaN without one."""
        v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
        if len(v) == 0:
            return FeatureReference(feature=feature, n=0, median=float("nan"), low=float("nan"), high=float("nan"))
        return FeatureReference(feature=feature, n=int(len(v)), median=float(np.median(v)),
                                low=float(np.percentile(v, 25)), high=float(np.percentile(v, 75)))


@dataclass(frozen=True)
class EndCategory:
    name: str
    end: str  # HEAD or TAIL
    kinds: tuple[LimbKind, ...]  # limb kinds of the end's limb
    theta_deg: tuple[float, float]  # inclusive range of the outward math angle, low to high counter-clockwise
    features: tuple[FeatureReference, ...]

    def matches(self, shape: EndShape) -> bool:
        return shape.end == self.end and shape.limb_kind in self.kinds and self.in_range(-shape.direction_deg)

    def in_range(self, theta: float) -> bool:
        span = (self.theta_deg[1] - self.theta_deg[0]) % 360.0
        return (theta - self.theta_deg[0]) % 360.0 <= span


@dataclass(frozen=True)
class JointCategory:
    """A 折 corner or hook category."""
    name: str
    kinds: tuple[tuple[LimbKind, LimbKind], ...]  # (limb before, limb after)
    features: tuple[FeatureReference, ...]


@dataclass(frozen=True)
class PartSample:
    """One reference part: its category name and its measured shape."""
    category: str
    shape: EndShape | CornerShape | HookShape


@dataclass(frozen=True)
class ShapeReference:
    name: str
    ends: tuple[EndCategory, ...]
    corners: tuple[JointCategory, ...]
    hooks: tuple[JointCategory, ...]

    def end_category(self, shape: EndShape) -> EndCategory | None:
        return next((c for c in self.ends if c.matches(shape)), None)

    def corner_category(self, shape: CornerShape) -> JointCategory | None:
        return next((c for c in self.corners if shape.kinds in c.kinds), None)

    def hook_category(self, shape: HookShape) -> JointCategory | None:
        return next((c for c in self.hooks if shape.kinds in c.kinds), None)

    def category(self, name: str) -> EndCategory | JointCategory:
        found = [c for c in (*self.ends, *self.corners, *self.hooks) if c.name == name]
        if len(found) != 1:
            raise KeyError(f"{self.name}: {len(found)} categories named {name!r}")
        return found[0]

    def fitted(self, samples: list[PartSample], name: str) -> "ShapeReference":
        """The same categories and features with their statistics taken from `samples` (e.g. the reference without
        one sample image, for a leave-one-out score)."""

        def refit(category: EndCategory | JointCategory) -> tuple[FeatureReference, ...]:
            mine = [s.shape for s in samples if s.category == category.name]
            return tuple(FeatureReference.of(f.feature, [float(getattr(p, f.feature)) for p in mine])
                         for f in category.features)

        return ShapeReference(name=name, ends=tuple(replace(c, features=refit(c)) for c in self.ends),
                              corners=tuple(replace(c, features=refit(c)) for c in self.corners),
                              hooks=tuple(replace(c, features=refit(c)) for c in self.hooks))


@dataclass(frozen=True)
class FeatureScore:
    feature: str
    value: float
    median: float
    low: float
    high: float
    z: float  # signed robust distance (module docstring)
    score: float

    def to_record(self) -> dict[str, object]:
        return dict(feature=self.feature, value=_number(self.value), median=_number(self.median),
                    low=_number(self.low), high=_number(self.high), z=_number(self.z), score=_number(self.score))


@dataclass(frozen=True)
class PartScore:
    part: str  # "head", "tail", "corner k", "hook k"
    category: str
    status: str  # SCORED or MISSING
    reason: str  # why missing ("" when scored)
    score: float  # mean feature score; 0 when missing (MissingParts.ZERO)
    features: tuple[FeatureScore, ...]  # () when missing

    def to_record(self) -> dict[str, object]:
        return dict(part=self.part, category=self.category, status=self.status, reason=self.reason,
                    score=_number(self.score), features=[f.to_record() for f in self.features])


@dataclass(frozen=True)
class UnscoredPart:
    part: str  # "head", "tail", "corner k", "hook k"
    label: str  # end and limb kind ("tail 捺") or limb kinds ("横→竖(折)")
    reason: str

    def to_record(self) -> dict[str, str]:
        return dict(part=self.part, label=self.label, reason=self.reason)


@dataclass(frozen=True)
class StrokeShapeScore:
    stroke: int  # glyph stroke, 0-based
    score: float  # mean over `parts`; NaN without one
    parts: tuple[PartScore, ...]  # counted parts
    unscored: tuple[UnscoredPart, ...]

    def to_record(self) -> dict[str, object]:
        return dict(stroke=self.stroke, score=_number(self.score), parts=[p.to_record() for p in self.parts],
                    unscored=[u.to_record() for u in self.unscored])


@dataclass(frozen=True)
class GlyphShapeScore:
    score: float  # mean over every counted part of every stroke; NaN without one
    parts: int  # counted parts (scored + missing)
    missing: int  # counted parts missing on the ink (score 0)
    unscored: int
    strokes: tuple[StrokeShapeScore, ...]  # glyph stroke order

    def to_record(self) -> dict[str, object]:
        return dict(score=_number(self.score), parts=self.parts, missing=self.missing, unscored=self.unscored,
                    strokes=[s.to_record() for s in self.strokes])


class StrokeShapeScorer:
    """Scores measured parts against `reference` (module docstring); holds no state between strokes."""

    def __init__(self, reference: ShapeReference, missing: MissingParts) -> None:
        self.reference = reference
        self.missing = missing

    @staticmethod
    def feature(reference: FeatureReference, value: float) -> FeatureScore:
        m = reference.median
        spread = max(reference.high - m, MIN_HALF_SPREAD) if value >= m else max(m - reference.low, MIN_HALF_SPREAD)
        z = (value - m) / spread
        return FeatureScore(feature=reference.feature, value=value, median=m, low=reference.low,
                            high=reference.high, z=float(z), score=float(erfc(Q75 * abs(z) / np.sqrt(2.0))))

    def part(self, part: str, category: EndCategory | JointCategory,
             shape: EndShape | CornerShape | HookShape) -> PartScore:
        """The score of a measured part in `category`; NaN when no feature has a finite value."""
        features = tuple(self.feature(f, float(getattr(shape, f.feature))) for f in category.features
                         if np.isfinite(float(getattr(shape, f.feature))) and np.isfinite(f.median))
        score = float(np.mean([f.score for f in features])) if features else float("nan")
        return PartScore(part=part, category=category.name, status=SCORED, reason="", score=score,
                         features=features)

    def stroke(self, stroke: int, ink: StrokeShape | None, expected: StrokeShape | None,
               in_range: bool) -> StrokeShapeScore:
        """The parts of one glyph stroke (module docstring). `ink` None: the stroke was not measured (zero-length
        median or body width), no part."""
        if ink is None:
            return StrokeShapeScore(stroke=stroke, score=float("nan"), parts=(), unscored=())
        listed = self._parts(ink if expected is None else expected)
        measured = self._parts(ink)
        skipped = {s.part: s.reason for s in ink.skipped}
        parts: list[PartScore] = []
        unscored: list[UnscoredPart] = []
        for name, (label, shape) in listed.items():
            category = self._category(shape)
            if not in_range:
                unscored.append(UnscoredPart(name, label, "a limb of the stroke is out of its direction range"))
            elif category is None:
                unscored.append(UnscoredPart(name, label, self._no_category(shape)))
            elif name not in measured:
                reason = skipped.get(name, "not measured on the ink")
                if self.missing == MissingParts.ZERO:
                    parts.append(PartScore(part=name, category=category.name, status=MISSING, reason=reason,
                                           score=0.0, features=()))
                else:
                    unscored.append(UnscoredPart(name, label, f"missing on the ink: {reason}"))
            else:
                scored = self.part(name, category, measured[name][1])
                if np.isfinite(scored.score):
                    parts.append(scored)
                else:
                    unscored.append(UnscoredPart(name, label, "no feature with a finite value"))
        for name, (label, _) in measured.items():
            if name not in listed:
                unscored.append(UnscoredPart(name, label, "measured on the ink only"))
        score = float(np.mean([p.score for p in parts])) if parts else float("nan")
        return StrokeShapeScore(stroke=stroke, score=score, parts=tuple(parts), unscored=tuple(unscored))

    @staticmethod
    def glyph(strokes: tuple[StrokeShapeScore, ...]) -> GlyphShapeScore:
        parts = [p for s in strokes for p in s.parts]
        return GlyphShapeScore(score=float(np.mean([p.score for p in parts])) if parts else float("nan"),
                               parts=len(parts), missing=sum(p.status == MISSING for p in parts),
                               unscored=sum(len(s.unscored) for s in strokes), strokes=strokes)

    def _category(self, shape: EndShape | CornerShape | HookShape) -> EndCategory | JointCategory | None:
        if isinstance(shape, EndShape):
            return self.reference.end_category(shape)
        if isinstance(shape, CornerShape):
            return self.reference.corner_category(shape)
        return self.reference.hook_category(shape)

    def _no_category(self, shape: EndShape | CornerShape | HookShape) -> str:
        if isinstance(shape, EndShape) and any(c.end == shape.end and shape.limb_kind in c.kinds
                                               for c in self.reference.ends):
            return f"outward direction {-shape.direction_deg:.0f} deg outside its category's range"
        return "no reference category"

    @staticmethod
    def _parts(shape: StrokeShape) -> dict[str, tuple[str, EndShape | CornerShape | HookShape]]:
        """Part name -> (label, shape) of the measured parts."""
        out: dict[str, tuple[str, EndShape | CornerShape | HookShape]] = {}
        for e in shape.ends:
            out[e.end] = (f"{e.end} {'untyped' if e.limb_kind is None else e.limb_kind.value}", e)
        for c in shape.corners:
            out[f"corner {c.boundary}"] = (f"{c.kinds[0].value}→{c.kinds[1].value}", c)
        for h in shape.hooks:
            out[f"hook {h.boundary}"] = (f"{h.kinds[0].value}→{h.kinds[1].value}", h)
        return out


def _number(v: float) -> float | None:
    return round(float(v), DIGITS) if np.isfinite(v) else None

