"""Shape ratios of one stroke's mask at its ends, at its 折 corners and at its hook.

`stroke_shape(mask, median, body_width, segmentation, px_per_em)` -> `StrokeShape`.

Inputs:
- `mask` (H, W): the ink attributed to the stroke, ink where the value is `INK`. The caller decides the attribution.
  For a glyph stroke, the target is the stroke's own outline raster (`GlyphRasterizer.stroke_masks`) and the brush
  ink is `own_stroke_ink(ink, glyph union, own outline)`: the ink without the pixels that lie inside another stroke's
  outline and outside the own outline, so a crossing stroke does not widen the chords; ink outside every outline is
  kept and counts for every stroke whose chords reach it.
- `median` (M, 2): the stroke's median in writing direction, continuous (row, column) coordinates of `mask`, in which
  pixel (i, j) has its centre at (i + 0.5, j + 0.5) and a point (r, c) lies in pixel (floor r, floor c). Pixels outside
  the mask are paper.
- `body_width` w (px): the scale of every window below, the stroke's nominal body width. The ratios are normalised by
  widths measured on the mask, not by w, so a target and an ink mask of the same stroke measured with the same median
  and w share their windows.
- `segmentation`: the `LimbSegmentation` of the same median in em (`LimbSegmenter.segment`), or None. Its limb
  lengths times `px_per_em` place the limb boundaries on `median` by arc length (the median in px must be the em
  median scaled by `px_per_em`; a total length that differs by more than 1 % raises ValueError). With None the
  median is one limb and no corner or hook is measured.

Directions are screen angles atan2(d row, d column) in degrees: 0 = +column (right), 90 = +row (down), the em box's
convention (x right, y down) for an upright view such as the paper raster or a character image.

Chord. For a centre c and a unit normal n the mask is sampled at c + j d n, j = -J ... J, d = `CHORD_STEP_PX`,
J = ceil(reach / d); the chord is d times the number of samples in the run of consecutive inked samples that contains
j = 0, and 0 when c is not inked. reach = `CHORD_REACH` x the width the chord is compared with (w in the body windows,
W elsewhere).

End axis. The median is oriented from the end inward, P(t) at arc length t in [0, L], and continued beyond the end
by the ray P(t) = P(0) - t u for t < 0, u the outward end direction. The chord normal at t is perpendicular to
P(t + h) - P(t - h), h = `NORMAL_HALF_SPAN` w (t + h clipped to L; u where that difference vanishes).

Ends (head: the median's first point; tail: its last), with L_e the length of the end's limb (the first or last limb
of the segmentation, the whole median without one):
- outward direction u = unit(P(`DIRECTION_SPAN`[0] w) - P(min(`DIRECTION_SPAN`[1] w, 0.8 L_e)));
- folded-back median end: when the median point outermost along u within min(`FOLD_REACH` w, L_e / 2) of the end
  is not the end itself (a median whose last samples turn back into the stroke), the median is cut there, L_e is
  shortened by the cut (`median_trim` = cut / W) and u is taken again on the cut median;
- tip t_T: when P(0) is inked, the outermost inked sample of the ray P(t), t = 0, -d, -2d, ... >= -`TIP_REACH` w,
  marching until a run of paper samples longer than `TIP_GAP` w; when P(0) is not inked, the first inked sample of
  P(t), t = d, 2d, ... <= L_e (the ink stops short of the median end). Without one the end is skipped. The tip is
  P(t_T); a = t - t_T is the axial distance from the tip;
- W (`width`): the median of the nonzero chords (reach `CHORD_REACH` w) at t = 1.5 w, 1.5 w + 1 px, ... below
  min(L_e, 5 w) (`BODY_WINDOW`); at least `MIN_CHORDS` are needed;
- `widest`: the largest chord at a = 0, d, ... <= `WIDEST_REACH` W, / W;
- `taper`: the smallest a on the same grid at which the chord reaches `TAPER_LEVEL` W, / W, searched up to
  min(L_e - t_T, `TAPER_REACH` W); NaN when the chord does not reach it there;
- `tip_extension`: -t_T / W, the tip's distance beyond the median end (negative when the ink stops short of it);
- overhang beyond the body outline, in straight coordinates from the tip T: a' = (T - p) . u, v' = (p - T) . n_u,
  over the inked pixel centres p within 5 W of T (`OVERHANG_CROP`). Body zone: 2 W <= a' <= 4 W (`OVERHANG_BODY`),
  |v'| <= 1.2 W; near zone: -0.05 W <= a' <= 1.5 W, |v'| <= 1.5 W (`OVERHANG_NEAR`); both need more than
  `MIN_ZONE_PX` pixels. For an end with |u_column|
  >= |u_row| (horizontal-ish) the topmost and bottommost body-zone pixel of every column are fitted with lines
  row = f(column) (at least 4 columns); `overhang_above` = max over near-zone pixels of (f_top(column) - row) / W and
  `overhang_below` = max (row - f_bottom(column)) / W, and the left / right values are NaN. Otherwise the leftmost
  and rightmost pixels of every row are fitted with column = f(row): `overhang_left` = max (f_left(row) - column) / W,
  `overhang_right` = max (column - f_right(row)) / W, above / below NaN. Positive values stick out of the body's
  outline lines extrapolated to the end;
- a tail whose limb is a hook kind is not measured as an end (it is the hook's tip, `HookShape.tip_taper`).

折 corners: every limb boundary k (limb A = k - 1, limb B = k) whose limb B kind is a 折 kind (`FOLD_KINDS`). With the
corner point c = the median point at the boundary:
- each limb's window: t = 1 w, 1 w + 1 px, ... <= min(4 w, its length - 0.5 w) from c along the median
  (`CORNER_WINDOW`, `WINDOW_MARGIN`), backwards on A and forwards on B; a window shorter than `MIN_SPAN` w skips the
  corner. d_A = unit(window point nearest c - farthest point of A), d_B = unit(farthest - nearest of B), both in
  writing direction; `turn_deg` = the signed angle from d_A to d_B; a corner with |turn| < `MIN_TURN_DEG` is skipped;
- outer normals: n_A = perp(d_A) on the side away from d_B, n_B = perp(d_B) on the side of d_A (for 横折: up and
  right);
- chords across each window at the fixed normal n_A (n_B); W_A, W_B (`width_before`, `width_after`) = their median
  (at least `MIN_CHORDS` nonzero). The outer edge point of a window sample is the centre of the pixel holding the
  last inked sample of its run along +n; across = (e - c) . n_X is fitted against along = (e - c) . d_X with a line
  across = alpha_X + beta_X along (at least 4 points): the limb's outer edge line;
- mitre point m: the intersection of the two outer edge lines;
- f_A(p) = (p - c) . n_A - alpha_A - beta_A (p - c) . d_A, the distance of a pixel centre p beyond A's outer edge
  line across A (f_B likewise);
- corner zone (`CORNER_ZONE` Z): the inked pixel centres with (p - c) . d_A >= -Z W_B (at most Z W_B back along A
  from c), (p - c) . d_B <= Z W_A, f_A <= Z W_A and f_B <= Z W_B, 8-connected inside the zone to the pixel of c (or
  to the zone pixel nearest c within `CORNER_SEED_REACH` w). For 横折 the zone spans the columns from 1.5 W_v left of
  the 竖's centre line to 1.5 W_v right of its outer edge line and the rows from 1.5 W_h above the 横's outer edge
  line to 1.5 W_h below its centre line;
- `shoulder_before` = max f_A over the zone / W_A, the ink beyond A's outer edge line next to B; `shoulder_after` =
  max f_B / W_B;
- `mitre_inset` = (m - p*) . b / ((W_A + W_B) / 2), b = unit(n_A + n_B) the outward bisector and p* the zone pixel
  farthest along b: positive when the outermost corner ink lies inside the mitre point (a cut or rounded corner),
  negative when it sticks out beyond it.

Hooks: the boundary into a hook limb kind (`HOOK_KINDS`, always the last limb), limb A before it, bend point c:
- W_A (`limb_width`): the median of the nonzero chords at the end-axis normals at t = 1 w, 1 w + 1 px, ... <=
  min(3 w, L_A - 0.5 w) before c (`HOOK_WINDOW`); d_A = unit(window point nearest c - farthest point);
- hook direction h = unit(P(L) - P(max(s_c, L - `HOOK_DIRECTION_SPAN` w))) on the median's arc length s, s_c at c;
  `angle_deg` = the angle between h and -d_A: 0 when the hook folds back along the limb;
- bend width: 2 x the largest Euclidean distance transform value (distance from an inked pixel's centre to the
  nearest paper pixel's centre; outside the mask is paper) over the inked pixels within `BEND_WINDOW` w of c that are
  8-connected inside that disc to the pixel of c: the diameter of the largest inscribed disc centred near the bend. A
  straight band of chord width W gives W to W + 1 px. `bend_ratio` = bend width / W_A. A chord does not serve here:
  across a sharp bend the normal of the median turns along one of the limbs;
- `tip_taper`: the tip and taper of the tail end axis with u = h (as for an end, folded-back end removed), with W_A
  as the reference width: the smallest a at which the chord reaches `TAPER_LEVEL` W_A, / W_A, searched up to the
  hook limb's length + `BEND_WINDOW` w; NaN when not reached.

Every part that cannot be measured is listed in `StrokeShape.skipped` with its reason.

These definitions follow the measurements behind `docs/brush_reference_evidence.md` → Brush stroke shapes (skeleton
branches of character images, chords perpendicular to the branch, a 0.8 W taper level, body outline lines fitted 2-4
W from the tip, 横折 outer edges fitted on the limbs and intersected): `docs/stroke_shapes.md` lists where they differ.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from glyph_sources.limb_segmentation import LimbSegmentation
from glyph_sources.stroke_types import LimbKind
from ur3_draw.brush.paper_raster import INK

CHORD_STEP_PX: float = 0.5  # sample step along chords, tip marches and end profiles
CHORD_REACH: float = 3.0  # chord samples reach this many reference widths on each side
NORMAL_HALF_SPAN: float = 0.3  # w, half span of the chord that sets the normal along an axis
DIRECTION_SPAN: tuple[float, float] = (0.5, 2.5)  # w, arc lengths from the end that set the outward direction
FOLD_REACH: float = 1.0  # w from a median end within which a fold-back is removed
TIP_REACH: float = 4.0  # w, how far beyond the median end the tip is searched
TIP_GAP: float = 0.1  # w, longest paper gap the tip march crosses
BODY_WINDOW: tuple[float, float] = (1.5, 5.0)  # w, arc lengths from the end of the chords that give W
BODY_WINDOW_STEP_PX: float = 1.0
MIN_CHORDS: int = 3
WIDEST_REACH: float = 1.5  # W from the tip
TAPER_LEVEL: float = 0.8  # chord / W at which the taper ends
TAPER_REACH: float = 8.0  # W from the tip
OVERHANG_BODY: tuple[float, float] = (2.0, 4.0)  # W from the tip, body zone of the outline lines
OVERHANG_BODY_HALF: float = 1.2  # W, half width of the body zone
OVERHANG_NEAR: tuple[float, float] = (-0.05, 1.5)  # W from the tip, near zone
OVERHANG_NEAR_HALF: float = 1.5  # W
OVERHANG_CROP: float = 5.0  # W around the tip
MIN_ZONE_PX: int = 10
MIN_LINE_POINTS: int = 4
CORNER_WINDOW: tuple[float, float] = (1.0, 4.0)  # w from the corner along each limb: edge lines and widths
HOOK_WINDOW: tuple[float, float] = (1.0, 3.0)  # w before the bend: the limb width
WINDOW_MARGIN: float = 0.5  # w kept clear of the limb's far end
MIN_SPAN: float = 0.5  # w, shortest edge / width window
MIN_TURN_DEG: float = 30.0
CORNER_ZONE: float = 1.5  # corner zone reach, in limb widths (module docstring)
CORNER_SEED_REACH: float = 0.5  # w, search radius for an inked pixel when the corner / bend point is not inked
HOOK_DIRECTION_SPAN: float = 0.8  # w at the hook's end that set its direction
BEND_WINDOW: float = 1.0  # w on each side of the bend point
LENGTH_TOLERANCE: float = 0.01  # relative mismatch of the segmentation and median lengths that raises
FOLD_KINDS: frozenset[LimbKind] = frozenset({LimbKind.FOLD_DOWN, LimbKind.FOLD_RIGHT, LimbKind.FOLD_RISE})
HOOK_KINDS: frozenset[LimbKind] = frozenset({LimbKind.HOOK_DOWN_LEFT, LimbKind.HOOK_UP_LEFT, LimbKind.HOOK_UP})
HEAD: str = "head"
TAIL: str = "tail"


@dataclass(frozen=True)
class EndShape:
    end: str  # HEAD or TAIL
    limb_kind: LimbKind | None  # kind of the end's limb; None without a segmentation
    direction_deg: float  # outward end direction u, screen angle
    width: float  # W, px
    widest: float  # largest chord within WIDEST_REACH W of the tip / W
    taper: float  # axial distance from the tip to the first chord >= TAPER_LEVEL W, / W; NaN when not reached
    tip_extension: float  # tip beyond the (unfolded) median end / W (negative: the ink stops short of it)
    median_trim: float  # arc length of a folded-back median end that was removed / W (0 when none)
    overhang_above: float  # / W; NaN for a vertical-ish end or without enough pixels
    overhang_below: float
    overhang_left: float  # / W; NaN for a horizontal-ish end or without enough pixels
    overhang_right: float
    tip_rc: np.ndarray  # (2,) continuous (row, column)
    widest_rc: np.ndarray  # (2, 2) ends of the widest chord
    taper_rc: np.ndarray  # (2,) axis point where the taper ends; NaN when not reached


@dataclass(frozen=True)
class CornerShape:
    boundary: int  # k: limb k - 1 -> limb k of the segmentation
    kinds: tuple[LimbKind, LimbKind]  # (limb A, limb B)
    turn_deg: float  # signed angle from d_A to d_B
    width_before: float  # W_A, px
    width_after: float  # W_B, px
    shoulder_before: float  # ink beyond A's outer edge line / W_A
    shoulder_after: float  # ink beyond B's outer edge line / W_B
    mitre_inset: float  # mitre point minus outermost ink along the outward bisector / mean(W_A, W_B)
    corner_rc: np.ndarray  # (2,) median point at the boundary
    mitre_rc: np.ndarray  # (2,)
    outermost_rc: np.ndarray  # (2,) p*
    edge_before_rc: np.ndarray  # (2, 2) A's outer edge line from its window's far end to the mitre point
    edge_after_rc: np.ndarray  # (2, 2) B's outer edge line from the mitre point to its window's far end


@dataclass(frozen=True)
class HookShape:
    boundary: int  # k: limb k - 1 -> the hook limb k
    kinds: tuple[LimbKind, LimbKind]  # (limb A, hook kind)
    angle_deg: float  # between the hook direction and the reversed limb direction
    limb_width: float  # W_A, px
    bend_width: float  # px, diameter of the largest inscribed disc about the bend
    bend_ratio: float  # bend_width / W_A
    tip_taper: float  # / W_A; NaN when not reached
    bend_centre_rc: np.ndarray  # (2,) centre of that disc
    tip_rc: np.ndarray  # (2,)
    taper_rc: np.ndarray  # (2,); NaN when not reached


@dataclass(frozen=True)
class SkippedPart:
    part: str  # HEAD, TAIL, "corner k" or "hook k"
    reason: str


@dataclass(frozen=True)
class StrokeShape:
    ends: tuple[EndShape, ...]
    corners: tuple[CornerShape, ...]
    hooks: tuple[HookShape, ...]
    skipped: tuple[SkippedPart, ...]


@dataclass(frozen=True)
class _Chords:
    width: np.ndarray  # (K,) px, 0 where the centre is not inked
    low_rc: np.ndarray  # (K, 2) last inked sample on the -n side
    high_rc: np.ndarray  # (K, 2) last inked sample on the +n side


@dataclass(frozen=True)
class _Crop:
    r0: int  # first row of the crop in the mask
    c0: int
    ink: np.ndarray  # (h, w) bool
    centres: np.ndarray  # (h, w, 2) continuous (row, column) pixel centres


@dataclass(frozen=True)
class _Tip:
    t: float  # axis parameter of the tip
    rc: np.ndarray  # (2,)


@dataclass(frozen=True)
class _Line:
    alpha: float
    beta: float


class _Ink:
    """Pixel lookups and chords on one mask."""

    def __init__(self, mask: np.ndarray) -> None:
        if np.ndim(mask) != 2:
            raise ValueError(f"mask of shape {np.shape(mask)}, expected (H, W)")
        self.ink = np.asarray(mask) == INK
        self.shape = self.ink.shape

    def inked(self, rc: np.ndarray) -> np.ndarray:
        """(...,) bool for continuous points (..., 2); outside the mask is paper."""
        p = np.floor(np.asarray(rc, dtype=float)).astype(np.int64)
        rows, cols = self.shape
        on = (p[..., 0] >= 0) & (p[..., 0] < rows) & (p[..., 1] >= 0) & (p[..., 1] < cols)
        out = np.zeros(p.shape[:-1], dtype=bool)
        out[on] = self.ink[p[on][:, 0], p[on][:, 1]]
        return out

    def chords(self, centres: np.ndarray, normals: np.ndarray, reach: float) -> _Chords:
        c = np.asarray(centres, dtype=float).reshape(-1, 2)
        n = np.asarray(normals, dtype=float).reshape(-1, 2)
        half = int(np.ceil(reach / CHORD_STEP_PX))
        offsets = np.arange(-half, half + 1) * CHORD_STEP_PX
        samples = c[:, None, :] + offsets[None, :, None] * n[:, None, :]
        inked = self.inked(samples)
        up = inked[:, half:]
        down = inked[:, half::-1]
        up_run = np.where((~up).any(axis=1), np.argmax(~up, axis=1), up.shape[1]) - 1
        down_run = np.where((~down).any(axis=1), np.argmax(~down, axis=1), down.shape[1]) - 1
        centre = inked[:, half]
        width = np.where(centre, (up_run + down_run + 1) * CHORD_STEP_PX, 0.0)
        up_run = np.maximum(up_run, 0)
        down_run = np.maximum(down_run, 0)
        return _Chords(width=width, low_rc=c - (down_run * CHORD_STEP_PX)[:, None] * n,
                       high_rc=c + (up_run * CHORD_STEP_PX)[:, None] * n)

    def pixels_near(self, centre_rc: np.ndarray, radius: float) -> np.ndarray:
        """(P, 2) centres of the inked pixels within the square of half side `radius` about `centre_rc`."""
        r0 = max(0, int(np.floor(centre_rc[0] - radius)))
        r1 = min(self.shape[0], int(np.ceil(centre_rc[0] + radius)) + 1)
        c0 = max(0, int(np.floor(centre_rc[1] - radius)))
        c1 = min(self.shape[1], int(np.ceil(centre_rc[1] + radius)) + 1)
        if r1 <= r0 or c1 <= c0:
            return np.zeros((0, 2))
        rows, cols = np.nonzero(self.ink[r0:r1, c0:c1])
        return np.stack([rows + r0 + 0.5, cols + c0 + 0.5], axis=1)


class _Polyline:
    """Arc-length parametrisation of a polyline (M, 2), clipped to [0, L]."""

    def __init__(self, points: np.ndarray) -> None:
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        keep = np.r_[True, step > 1e-12]
        self.points = p[keep]
        self.arc = np.r_[0.0, np.cumsum(step[step > 1e-12])]
        self.length = float(self.arc[-1])

    def at(self, s: np.ndarray | float) -> np.ndarray:
        q = np.clip(np.asarray(s, dtype=float), 0.0, self.length)
        return np.stack([np.interp(q, self.arc, self.points[:, 0]), np.interp(q, self.arc, self.points[:, 1])],
                        axis=-1)


class _EndAxis:
    """The median from an end inward, P(t) for t in [0, L], continued by the ray P(0) - t u for t < 0."""

    def __init__(self, path: _Polyline, outward: np.ndarray, half_span: float) -> None:
        self.path = path
        self.u = outward
        self.half_span = half_span

    def points(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        on = self.path.at(t)
        ray = self.path.at(0.0) - np.minimum(t, 0.0)[..., None] * self.u
        return np.where((t < 0.0)[..., None], ray, on)

    def normals(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        d = self.points(np.minimum(t + self.half_span, self.path.length)) - self.points(t - self.half_span)
        norm = np.linalg.norm(d, axis=-1, keepdims=True)
        d = np.where(norm > 1e-9, d / np.maximum(norm, 1e-12), -self.u)
        return np.stack([-d[..., 1], d[..., 0]], axis=-1)


class StrokeShapeMeter:
    """Measures one stroke (module docstring); holds no state between strokes."""

    def measure(self, mask: np.ndarray, median: np.ndarray, body_width: float,
                segmentation: LimbSegmentation | None, px_per_em: float) -> StrokeShape:
        ink = _Ink(mask)
        line = _Polyline(median)
        w = float(body_width)
        if w <= 0.0 or line.length <= 0.0:
            raise ValueError(f"body width {w} px, median length {line.length} px")
        limbs, starts = self._limbs(line, segmentation, px_per_em)
        ends: list[EndShape] = []
        corners: list[CornerShape] = []
        hooks: list[HookShape] = []
        skipped: list[SkippedPart] = []
        for end in (HEAD, TAIL):
            kind = None if limbs is None else (limbs[0] if end == HEAD else limbs[-1])
            limb_length = (starts[1] - starts[0]) if end == HEAD else (starts[-1] - starts[-2])
            if kind in HOOK_KINDS:
                skipped.append(SkippedPart(end, "hook tip, measured as a hook"))
                continue
            result = self._end(ink, line, w, end, kind, limb_length)
            if isinstance(result, str):
                skipped.append(SkippedPart(end, result))
            else:
                ends.append(result)
        if limbs is not None:
            for k in range(1, len(limbs)):
                if limbs[k] in FOLD_KINDS:
                    part = self._corner(ink, line, w, k, limbs, starts)
                    if isinstance(part, str):
                        skipped.append(SkippedPart(f"corner {k}", part))
                    else:
                        corners.append(part)
                elif limbs[k] in HOOK_KINDS:
                    part = self._hook(ink, line, w, k, limbs, starts)
                    if isinstance(part, str):
                        skipped.append(SkippedPart(f"hook {k}", part))
                    else:
                        hooks.append(part)
        return StrokeShape(ends=tuple(ends), corners=tuple(corners), hooks=tuple(hooks), skipped=tuple(skipped))

    @staticmethod
    def _limbs(line: _Polyline, segmentation: LimbSegmentation | None,
               px_per_em: float) -> tuple[tuple[LimbKind, ...] | None, np.ndarray]:
        """The limb kinds (None without a segmentation) and the K + 1 limb start arc lengths (px) on the median."""
        if segmentation is None:
            return None, np.array([0.0, line.length])
        starts = px_per_em * np.r_[0.0, np.cumsum(segmentation.lengths)]
        if abs(starts[-1] - line.length) > LENGTH_TOLERANCE * line.length:
            raise ValueError(f"segmentation length {starts[-1]:.2f} px, median length {line.length:.2f} px")
        return segmentation.limbs, starts * (line.length / starts[-1])

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray | None:
        norm = float(np.linalg.norm(v))
        return None if norm < 1e-9 else np.asarray(v, dtype=float) / norm

    @staticmethod
    def _angle(v: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(v[0], v[1])))

    @staticmethod
    def _unfold(path: _Polyline, outward: np.ndarray, w: float, limb_length: float) -> tuple[_Polyline, float]:
        """`path` from its outermost point along `outward` within min(FOLD_REACH w, limb_length / 2) of its start,
        and the arc length removed (0 when the start is outermost)."""
        t = np.arange(0.0, min(FOLD_REACH * w, 0.5 * limb_length) + 1e-9, CHORD_STEP_PX)
        k = int(np.argmax(path.at(t) @ outward))
        if k == 0:
            return path, 0.0
        cut = float(t[k])
        return _Polyline(np.concatenate([path.at(cut)[None, :], path.points[path.arc > cut]])), cut

    @staticmethod
    def _tip(ink: _Ink, axis: _EndAxis, w: float, limit: float) -> _Tip | None:
        """The tip on `axis` (module docstring, ends); None without ink up to `limit`."""
        if ink.inked(axis.points(0.0)):
            t = -np.arange(0.0, TIP_REACH * w + 1e-9, CHORD_STEP_PX)
            inked = ink.inked(axis.points(t))
            index = np.arange(len(t))
            last_inked = np.maximum.accumulate(np.where(inked, index, 0))
            beyond = np.flatnonzero((index - last_inked) * CHORD_STEP_PX > TIP_GAP * w)
            last = int(last_inked[beyond[0] - 1] if len(beyond) else last_inked[-1])
            return _Tip(t=float(t[last]), rc=axis.points(float(t[last])))
        t = np.arange(CHORD_STEP_PX, max(limit, CHORD_STEP_PX) + 1e-9, CHORD_STEP_PX)
        hit = np.flatnonzero(ink.inked(axis.points(t)))
        if len(hit) == 0:
            return None
        return _Tip(t=float(t[hit[0]]), rc=axis.points(float(t[hit[0]])))

    @staticmethod
    def _first_reach(ink: _Ink, axis: _EndAxis, tip: _Tip, reference: float, limit: float) -> tuple[float, np.ndarray]:
        """Axial distance (px) from the tip to the first chord >= TAPER_LEVEL x `reference` up to `limit` px, and
        that axis point; NaN and NaN point when not reached."""
        a = np.arange(0.0, max(limit, 0.0) + 1e-9, CHORD_STEP_PX)
        t = tip.t + a
        chords = ink.chords(axis.points(t), axis.normals(t), CHORD_REACH * reference).width
        hit = np.flatnonzero(chords >= TAPER_LEVEL * reference)
        if len(hit) == 0:
            return float("nan"), np.full(2, np.nan)
        return float(a[hit[0]]), axis.points(float(t[hit[0]]))

    def _end(self, ink: _Ink, line: _Polyline, w: float, end: str, kind: LimbKind | None,
             limb_length: float) -> EndShape | str:
        if limb_length <= BODY_WINDOW[0] * w:
            return f"end limb shorter than {BODY_WINDOW[0]} w"
        path = line if end == HEAD else _Polyline(line.points[::-1])
        u = self._unit(path.at(DIRECTION_SPAN[0] * w) - path.at(min(DIRECTION_SPAN[1] * w, 0.8 * limb_length)))
        if u is None:
            return "end direction undefined"
        path, trim = self._unfold(path, u, w, limb_length)
        limb_length -= trim
        u = self._unit(path.at(DIRECTION_SPAN[0] * w) - path.at(min(DIRECTION_SPAN[1] * w, 0.8 * limb_length)))
        if u is None:
            return "end direction undefined"
        axis = _EndAxis(path, u, NORMAL_HALF_SPAN * w)
        tip = self._tip(ink, axis, w, limb_length)
        if tip is None:
            return "no ink on the end limb"
        t_body = np.arange(BODY_WINDOW[0] * w, min(limb_length, BODY_WINDOW[1] * w), BODY_WINDOW_STEP_PX)
        body = ink.chords(axis.points(t_body), axis.normals(t_body), CHORD_REACH * w).width
        body = body[body > 0.0]
        if len(body) < MIN_CHORDS:
            return f"fewer than {MIN_CHORDS} inked chords in the body window"
        width = float(np.median(body))
        a = np.arange(0.0, WIDEST_REACH * width + 1e-9, CHORD_STEP_PX)
        t = tip.t + a
        near = ink.chords(axis.points(t), axis.normals(t), CHORD_REACH * width)
        k = int(np.argmax(near.width))
        taper, taper_rc = self._first_reach(ink, axis, tip, width, min(limb_length - tip.t, TAPER_REACH * width))
        overhang = self._overhang(ink, tip.rc, u, width)
        return EndShape(end=end, limb_kind=kind, direction_deg=self._angle(u), width=width,
                        widest=float(near.width[k]) / width, taper=taper / width, tip_extension=-tip.t / width,
                        median_trim=trim / width,
                        overhang_above=overhang[0], overhang_below=overhang[1], overhang_left=overhang[2],
                        overhang_right=overhang[3], tip_rc=tip.rc,
                        widest_rc=np.stack([near.low_rc[k], near.high_rc[k]]), taper_rc=taper_rc)

    @staticmethod
    def _overhang(ink: _Ink, tip_rc: np.ndarray, u: np.ndarray, width: float) -> tuple[float, float, float, float]:
        """(above, below, left, right) / W, NaN where not defined (module docstring, ends)."""
        nan = float("nan")
        p = ink.pixels_near(tip_rc, OVERHANG_CROP * width)
        if len(p) == 0:
            return nan, nan, nan, nan
        rel = p - tip_rc[None, :]
        axial = -(rel @ u)
        across = rel @ np.array([-u[1], u[0]])
        body = ((axial >= OVERHANG_BODY[0] * width) & (axial <= OVERHANG_BODY[1] * width)
                & (np.abs(across) <= OVERHANG_BODY_HALF * width))
        near = ((axial >= OVERHANG_NEAR[0] * width) & (axial <= OVERHANG_NEAR[1] * width)
                & (np.abs(across) <= OVERHANG_NEAR_HALF * width))
        if body.sum() <= MIN_ZONE_PX or near.sum() <= MIN_ZONE_PX:
            return nan, nan, nan, nan
        horizontal = abs(u[1]) >= abs(u[0])
        key, value = (1, 0) if horizontal else (0, 1)  # group by column, extreme rows; or by row, extreme columns
        groups, group = np.unique(p[body, key], return_inverse=True)
        if len(groups) < MIN_LINE_POINTS:
            return nan, nan, nan, nan
        low = np.full(len(groups), np.inf)
        high = np.full(len(groups), -np.inf)
        np.minimum.at(low, group, p[body, value])
        np.maximum.at(high, group, p[body, value])
        fit_low = np.polyfit(groups, low, 1)
        fit_high = np.polyfit(groups, high, 1)
        x, y = p[near, key], p[near, value]
        beyond_low = float(np.max(np.polyval(fit_low, x) - y)) / width
        beyond_high = float(np.max(y - np.polyval(fit_high, x))) / width
        if horizontal:
            return beyond_low, beyond_high, nan, nan
        return nan, nan, beyond_low, beyond_high

    @staticmethod
    def _window(window: tuple[float, float], w: float, start: float, length: float,
                backwards: bool) -> np.ndarray | None:
        """Arc lengths on the median of a limb window (`window` w from the boundary at `start`, at most the limb
        `length` - WINDOW_MARGIN w), nearest the boundary first; None when shorter than MIN_SPAN w."""
        far = min(window[1] * w, length - WINDOW_MARGIN * w)
        if far - window[0] * w < MIN_SPAN * w:
            return None
        t = np.arange(window[0] * w, far + 1e-9, BODY_WINDOW_STEP_PX)
        return start - t if backwards else start + t

    @staticmethod
    def _edge_line(ink: _Ink, line: _Polyline, s: np.ndarray, corner: np.ndarray, d: np.ndarray, n: np.ndarray,
                   w: float) -> tuple[float, _Line] | str:
        """Median chord width at the fixed normal `n` over the window `s`, and the outer edge line across =
        alpha + beta along."""
        chords = ink.chords(line.at(s), np.repeat(n[None, :], len(s), axis=0), CHORD_REACH * w)
        inked = chords.width > 0.0
        if inked.sum() < max(MIN_CHORDS, MIN_LINE_POINTS):
            return f"fewer than {max(MIN_CHORDS, MIN_LINE_POINTS)} inked chords in a limb window"
        edge = np.floor(chords.high_rc[inked]) + 0.5
        rel = edge - corner[None, :]
        beta, alpha = np.polyfit(rel @ d, rel @ n, 1)
        return float(np.median(chords.width[inked])), _Line(alpha=float(alpha), beta=float(beta))

    def _corner(self, ink: _Ink, line: _Polyline, w: float, k: int, limbs: tuple[LimbKind, ...],
                starts: np.ndarray) -> CornerShape | str:
        s_c = float(starts[k])
        s_a = self._window(CORNER_WINDOW, w, s_c, s_c - starts[k - 1], backwards=True)
        s_b = self._window(CORNER_WINDOW, w, s_c, starts[k + 1] - s_c, backwards=False)
        if s_a is None or s_b is None:
            return "limb shorter than the edge window"
        c = line.at(s_c)
        d_a = self._unit(line.at(s_a[0]) - line.at(s_a[-1]))
        d_b = self._unit(line.at(s_b[-1]) - line.at(s_b[0]))
        if d_a is None or d_b is None:
            return "limb direction undefined"
        turn = float((self._angle(d_b) - self._angle(d_a) + 180.0) % 360.0 - 180.0)
        if abs(turn) < MIN_TURN_DEG:
            return f"turn below {MIN_TURN_DEG:.0f} degrees"
        perp_a = np.array([-d_a[1], d_a[0]])
        perp_b = np.array([-d_b[1], d_b[0]])
        n_a = -np.sign(d_b @ perp_a) * perp_a
        n_b = np.sign(d_a @ perp_b) * perp_b
        fit_a = self._edge_line(ink, line, s_a, c, d_a, n_a, w)
        fit_b = self._edge_line(ink, line, s_b, c, d_b, n_b, w)
        if isinstance(fit_a, str):
            return fit_a
        if isinstance(fit_b, str):
            return fit_b
        (w_a, e_a), (w_b, e_b) = fit_a, fit_b
        g = np.stack([n_a - e_a.beta * d_a, n_b - e_b.beta * d_b])
        mitre = c + np.linalg.solve(g, np.array([e_a.alpha, e_b.alpha]))
        half = CORNER_ZONE * max(w_a, w_b) + float(np.linalg.norm(mitre - c)) + 2.0
        crop = self._crop(ink, c, half)
        rel = crop.centres - c[None, None, :]
        beyond_a = rel @ n_a - e_a.alpha - e_a.beta * (rel @ d_a)
        beyond_b = rel @ n_b - e_b.alpha - e_b.beta * (rel @ d_b)
        zone = (crop.ink & (rel @ d_a >= -CORNER_ZONE * w_b) & (rel @ d_b <= CORNER_ZONE * w_a)
                & (beyond_a <= CORNER_ZONE * w_a) & (beyond_b <= CORNER_ZONE * w_b))
        part = self._component(crop, zone, c, CORNER_SEED_REACH * w)
        if part is None:
            return "no ink at the corner"
        window = crop.centres[part]
        beyond_a, beyond_b = beyond_a[part], beyond_b[part]
        bisector = self._unit(n_a + n_b)
        outermost = window[int(np.argmax(window @ bisector))]
        far_a = line.at(s_a[-1]) - c
        far_b = line.at(s_b[-1]) - c
        return CornerShape(boundary=k, kinds=(limbs[k - 1], limbs[k]), turn_deg=turn, width_before=w_a,
                           width_after=w_b, shoulder_before=float(beyond_a.max()) / w_a,
                           shoulder_after=float(beyond_b.max()) / w_b,
                           mitre_inset=float((mitre - outermost) @ bisector) / (0.5 * (w_a + w_b)), corner_rc=c,
                           mitre_rc=mitre, outermost_rc=outermost,
                           edge_before_rc=np.stack([self._on_line(c, d_a, n_a, e_a, far_a @ d_a), mitre]),
                           edge_after_rc=np.stack([mitre, self._on_line(c, d_b, n_b, e_b, far_b @ d_b)]))

    @staticmethod
    def _on_line(c: np.ndarray, d: np.ndarray, n: np.ndarray, edge: _Line, along: float) -> np.ndarray:
        return c + along * d + (edge.alpha + edge.beta * along) * n

    @staticmethod
    def _crop(ink: _Ink, centre: np.ndarray, half: float) -> _Crop:
        r0 = max(0, int(np.floor(centre[0] - half)))
        r1 = max(r0, min(ink.shape[0], int(np.ceil(centre[0] + half)) + 1))
        c0 = max(0, int(np.floor(centre[1] - half)))
        c1 = max(c0, min(ink.shape[1], int(np.ceil(centre[1] + half)) + 1))
        rows, cols = np.meshgrid(np.arange(r0, r1) + 0.5, np.arange(c0, c1) + 0.5, indexing="ij")
        return _Crop(r0=r0, c0=c0, ink=ink.ink[r0:r1, c0:c1], centres=np.stack([rows, cols], axis=-1))

    @staticmethod
    def _component(crop: _Crop, region: np.ndarray, seed_rc: np.ndarray, seed_reach: float) -> np.ndarray | None:
        """bool (h, w): the pixels of `region` 8-connected inside it to the pixel of `seed_rc`, or to the region pixel
        nearest `seed_rc` within `seed_reach` when that pixel is not in the region; None without one."""
        labels, _ = ndimage.label(region, structure=np.ones((3, 3), dtype=bool))
        ri, ci = int(np.floor(seed_rc[0])) - crop.r0, int(np.floor(seed_rc[1])) - crop.c0
        seed = int(labels[ri, ci]) if 0 <= ri < region.shape[0] and 0 <= ci < region.shape[1] else 0
        if seed == 0:
            pr, pc = np.nonzero(region)
            if len(pr) == 0:
                return None
            dist = np.linalg.norm(crop.centres[pr, pc] - seed_rc[None, :], axis=1)
            j = int(np.argmin(dist))
            if dist[j] > seed_reach:
                return None
            seed = int(labels[pr[j], pc[j]])
        return labels == seed

    def _hook(self, ink: _Ink, line: _Polyline, w: float, k: int, limbs: tuple[LimbKind, ...],
              starts: np.ndarray) -> HookShape | str:
        s_c = float(starts[k])
        s_a = self._window(HOOK_WINDOW, w, s_c, s_c - starts[k - 1], backwards=True)
        if s_a is None:
            return "limb shorter than the width window"
        d_a = self._unit(line.at(s_a[0]) - line.at(s_a[-1]))
        hook = self._unit(line.at(line.length) - line.at(max(s_c, line.length - HOOK_DIRECTION_SPAN * w)))
        if d_a is None or hook is None:
            return "limb or hook direction undefined"
        along = _EndAxis(line, -d_a, NORMAL_HALF_SPAN * w)
        limb = ink.chords(along.points(s_a), along.normals(s_a), CHORD_REACH * w).width
        limb = limb[limb > 0.0]
        if len(limb) < MIN_CHORDS:
            return f"fewer than {MIN_CHORDS} inked chords in the limb window"
        w_a = float(np.median(limb))
        c = line.at(s_c)
        crop = self._crop(ink, c, BEND_WINDOW * w + CHORD_REACH * w_a + 2.0)
        distance = ndimage.distance_transform_edt(np.pad(crop.ink, 1))[1:-1, 1:-1]
        near = crop.ink & (np.linalg.norm(crop.centres - c[None, None, :], axis=-1) <= BEND_WINDOW * w)
        part = self._component(crop, near, c, CORNER_SEED_REACH * w)
        if part is None:
            return "no ink at the bend"
        j = np.unravel_index(int(np.argmax(np.where(part, distance, -1.0))), part.shape)
        bend_width = 2.0 * float(distance[j])
        angle = float(np.degrees(np.arccos(np.clip(hook @ -d_a, -1.0, 1.0))))
        tail_path, trim = self._unfold(_Polyline(line.points[::-1]), hook, w, line.length - s_c)
        tail = _EndAxis(tail_path, hook, NORMAL_HALF_SPAN * w)
        hook_length = line.length - s_c - trim
        tip = self._tip(ink, tail, w, hook_length)
        if tip is None:
            return "no ink on the hook"
        taper, taper_rc = self._first_reach(ink, tail, tip, w_a, hook_length + BEND_WINDOW * w - tip.t)
        return HookShape(boundary=k, kinds=(limbs[k - 1], limbs[k]), angle_deg=angle, limb_width=w_a,
                         bend_width=bend_width, bend_ratio=bend_width / w_a, tip_taper=taper / w_a,
                         bend_centre_rc=crop.centres[j], tip_rc=tip.rc, taper_rc=taper_rc)


def stroke_shape(mask: np.ndarray, median: np.ndarray, body_width: float, segmentation: LimbSegmentation | None,
                 px_per_em: float) -> StrokeShape:
    """The shape of one stroke (module docstring)."""
    return StrokeShapeMeter().measure(mask, median, body_width, segmentation, px_per_em)
