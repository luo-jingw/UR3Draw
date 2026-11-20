"""Type-constrained limb segmentation of a stroke median.

A stroke type names its limbs in writing order (`StrokeType.limbs`, e.g. 横折钩 = 横, 竖(折), 钩(左上)). The median
(em box, x right, y down, writing direction) is resampled to N equal arc-length segments, and the segments are split
into the K limbs in order, each limb at least `MIN_LIMB_EM` long and at most `max_share` of the stroke's arc length,
so that the summed agreement sum_i cos(theta_i - c_k(i)) of each segment's direction theta_i with the expected
direction c_k of its limb is maximal (exact dynamic programme over the limb boundaries). The fit score is that sum
divided by N: 1 when every segment points in its limb's expected direction, 0 when perpendicular on average. The
corners are the median points at the K - 1 limb boundaries.

Directions are screen angles in degrees: 0 = right (+x), 90 = down (+y), -90 = up, 180 = left. A limb's measured
direction is its chord direction (first to last point of the limb), which is the length-weighted mean of its segment
directions. A limb lies within range when its measured direction lies in [low, high] of its kind (`LIMB_TEMPLATES`).
For a stroke type with two names (merged codes x, w, y, v, e), each name's limb sequence is segmented and the name
with the higher fit score is chosen.

`LIMB_TEMPLATES`: each centre is the median measured direction of that limb kind over the 72,547 Make Me a Hanzi
strokes with a cnchar type (`scripts/report_stroke_types.py`, per-limb-kind table), rounded; the ranges are fixed
sectors around the centres. Hook kinds take at most 40 % of the stroke's arc length: in the stroke types with one
name, hooks take at most 34 % (p99) of their stroke.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from glyph_sources.stroke_types import LimbKind, StrokeType

SAMPLE_SPACING_EM: float = 0.005    # resampling step of the median; shorter when the median is too short
MIN_LIMB_EM: float = 0.015          # minimum arc length of one limb, as a whole number of segments


@dataclass(frozen=True)
class LimbTemplate:
    centre_deg: float                # expected direction, the DP's target
    low_deg: float                   # accepted measured directions [low, high], low <= centre <= high
    high_deg: float
    max_share: float                 # largest share of the stroke's arc length the limb may take


LIMB_TEMPLATES: dict[LimbKind, LimbTemplate] = {
    LimbKind.HENG: LimbTemplate(-7.0, -30.0, 15.0, 1.0),
    LimbKind.SHU: LimbTemplate(86.0, 60.0, 115.0, 1.0),
    LimbKind.PIE: LimbTemplate(118.0, 90.0, 175.0, 1.0),
    LimbKind.NA: LimbTemplate(30.0, 0.0, 60.0, 1.0),
    LimbKind.DIAN: LimbTemplate(42.0, 10.0, 80.0, 1.0),
    LimbKind.DIAN2: LimbTemplate(101.0, 35.0, 130.0, 1.0),
    LimbKind.TI: LimbTemplate(-29.0, -80.0, -5.0, 1.0),
    LimbKind.SLANT: LimbTemplate(64.0, 35.0, 95.0, 1.0),
    LimbKind.LIE: LimbTemplate(24.0, -20.0, 60.0, 1.0),
    LimbKind.FOLD_DOWN: LimbTemplate(102.0, 60.0, 140.0, 1.0),
    LimbKind.FOLD_RIGHT: LimbTemplate(0.0, -35.0, 20.0, 1.0),
    LimbKind.FOLD_RISE: LimbTemplate(-7.0, -70.0, 15.0, 1.0),
    LimbKind.BEND_DOWN: LimbTemplate(79.0, 40.0, 140.0, 1.0),
    LimbKind.BEND_RIGHT: LimbTemplate(-2.0, -30.0, 40.0, 1.0),
    LimbKind.BEND_EAR: LimbTemplate(71.0, 20.0, 130.0, 1.0),
    LimbKind.HOOK_DOWN_LEFT: LimbTemplate(129.0, 90.0, 175.0, 0.4),
    LimbKind.HOOK_UP_LEFT: LimbTemplate(-156.0, -185.0, -90.0, 0.4),
    LimbKind.HOOK_UP: LimbTemplate(-86.0, -150.0, -40.0, 0.4),
}


@dataclass(frozen=True)
class LimbSegmentation:
    name: str                               # chosen name of the stroke type
    limbs: tuple[LimbKind, ...]             # limb kinds of the chosen name, K
    points: np.ndarray                      # (N + 1, 2) resampled median, em
    boundaries: tuple[int, ...]             # K + 1 indices into `points`: 0, the K - 1 corners, N
    corners: np.ndarray                     # (K - 1, 2) corner positions, em
    lengths: tuple[float, ...]              # arc length of each limb, em
    directions_deg: tuple[float, ...]       # measured chord direction of each limb
    deviations_deg: tuple[float, ...]       # measured minus expected direction, wrapped to [-180, 180)
    in_range: tuple[bool, ...]              # measured direction within the limb kind's range
    turns_deg: tuple[float, ...]            # K - 1 signed direction changes between consecutive limbs
    fit_score: float                        # mean segment agreement of the chosen name, in [-1, 1]
    name_scores: tuple[float, ...]          # fit score of every name of the stroke type, same order as its names

    def all_in_range(self) -> bool:
        return all(self.in_range)


@dataclass(frozen=True)
class _Split:
    boundaries: tuple[int, ...]
    score: float


class LimbSegmenter:
    def segment(self, median: np.ndarray, stroke_type: StrokeType) -> LimbSegmentation:
        """Segmentation of `median` (M, 2), em box, writing direction, under the best-fitting name of
        `stroke_type`."""
        length = float(np.sum(np.linalg.norm(np.diff(median, axis=0), axis=1)))
        if length <= 0.0:
            raise ValueError("median has zero length")
        min_segments = math.ceil(MIN_LIMB_EM / SAMPLE_SPACING_EM - 1e-9)
        most_limbs = max(len(limbs) for limbs in stroke_type.limbs)
        segments = max(math.ceil(length / SAMPLE_SPACING_EM - 1e-9), most_limbs * min_segments)
        points = self._resample(median, segments)
        step = np.diff(points, axis=0)
        theta = np.arctan2(step[:, 1], step[:, 0])
        splits = [self._split(theta, limbs, min_segments) for limbs in stroke_type.limbs]
        best = int(np.argmax([s.score for s in splits]))
        limbs = stroke_type.limbs[best]
        bounds = splits[best].boundaries
        chords = points[list(bounds[1:])] - points[list(bounds[:-1])]
        directions = np.degrees(np.arctan2(chords[:, 1], chords[:, 0]))
        deviations: list[float] = []
        in_range: list[bool] = []
        for kind, direction in zip(limbs, directions):
            expected = LIMB_TEMPLATES[kind]
            d = self._wrap(float(direction) - expected.centre_deg)
            deviations.append(d)
            in_range.append(expected.low_deg - expected.centre_deg <= d <= expected.high_deg - expected.centre_deg)
        turns = tuple(self._wrap(float(b - a)) for a, b in zip(directions[:-1], directions[1:]))
        segment_length = length / segments
        return LimbSegmentation(
            name=stroke_type.names[best], limbs=limbs, points=points, boundaries=bounds,
            corners=points[list(bounds[1:-1])],
            lengths=tuple(float(b - a) * segment_length for a, b in zip(bounds[:-1], bounds[1:])),
            directions_deg=tuple(float(d) for d in directions), deviations_deg=tuple(deviations),
            in_range=tuple(in_range), turns_deg=turns, fit_score=splits[best].score,
            name_scores=tuple(s.score for s in splits))

    @staticmethod
    def _resample(median: np.ndarray, segments: int) -> np.ndarray:
        """`segments` + 1 points at equal arc-length steps, both end points kept."""
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))])
        s = np.linspace(0.0, arc[-1], segments + 1)
        return np.stack([np.interp(s, arc, median[:, 0]), np.interp(s, arc, median[:, 1])], axis=1)

    @staticmethod
    def _split(theta: np.ndarray, limbs: tuple[LimbKind, ...], min_segments: int) -> _Split:
        """Order-preserving assignment of the N segment directions `theta` (rad) to the limbs, each limb at least
        `min_segments` and at most max(min_segments, floor(max_share N)) segments, maximising the summed cosine
        agreement."""
        n, k_count = len(theta), len(limbs)
        centres = np.radians([LIMB_TEMPLATES[k].centre_deg for k in limbs])
        gain = np.cos(theta[None, :] - centres[:, None])
        cumulative = np.concatenate([np.zeros((k_count, 1)), np.cumsum(gain, axis=1)], axis=1)   # (K, N + 1)
        best = np.full((k_count + 1, n + 1), -np.inf)
        best[0, 0] = 0.0
        start = np.zeros((k_count + 1, n + 1), dtype=int)
        ends = np.arange(min_segments, n + 1)
        for k in range(1, k_count + 1):
            # best[k, i] = cumulative[k-1, i] + max over i - upper <= j <= i - min_segments of
            #              (best[k-1, j] - cumulative[k-1, j])
            upper = max(min_segments, math.floor(LIMB_TEMPLATES[limbs[k - 1]].max_share * n))
            width = upper - min_segments + 1
            offset = np.concatenate([np.full(width - 1, -np.inf), best[k - 1] - cumulative[k - 1]])
            windows = sliding_window_view(offset, width)[ends - min_segments]   # j = i - upper ... i - min_segments
            pick = np.argmax(windows, axis=1)
            best[k, ends] = cumulative[k - 1, ends] + windows[np.arange(len(ends)), pick]
            start[k, ends] = ends - upper + pick
        bounds = [n]
        for k in range(k_count, 0, -1):
            bounds.append(int(start[k, bounds[-1]]))
        return _Split(boundaries=tuple(reversed(bounds)), score=float(best[k_count, n]) / n)

    @staticmethod
    def _wrap(degrees: float) -> float:
        return (degrees + 180.0) % 360.0 - 180.0
