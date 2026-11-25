# Stroke Shapes

`draw_metrics/stroke_shape.py` measures the shape of one stroke's mask at its two ends, at its 折 corners and at its
hook, as ratios to widths measured on the same mask. It applies alike to a brush-written character image, a glyph
outline (the target of the brush planner) and brush ink, so the three can be compared.
`scripts/report_stroke_shapes.py` applies it to the BCSS sample images, to glyph outlines of the four main sources
and to the ideal-tracking ink of the existing planner. The shape score (section Shape score,
`draw_metrics/stroke_shape_score.py`) places each measured part of a glyph's ink in the BCSS distribution of its kind;
`scripts/program_glyphs.py` reports it beside IoU (`docs/ur3_brush.md` → Stroke programs).

## Interface

```python
def stroke_shape(mask: np.ndarray, median: np.ndarray, body_width: float, segmentation: LimbSegmentation | None,
                 px_per_em: float) -> StrokeShape: ...

class StrokeShapeMeter:                  # holds no state between strokes
    def measure(self, mask, median, body_width, segmentation, px_per_em) -> StrokeShape: ...

@dataclass(frozen=True)
class StrokeShape:
    ends: tuple[EndShape, ...]          # head and tail, those measured
    corners: tuple[CornerShape, ...]    # one per 折 limb boundary measured
    hooks: tuple[HookShape, ...]        # the hook boundary, when measured
    skipped: tuple[SkippedPart, ...]    # part ("head", "tail", "corner k", "hook k") and reason

@dataclass(frozen=True)
class EndShape:
    end: str                            # "head" or "tail"
    limb_kind: LimbKind | None          # kind of the end's limb; None without a segmentation
    direction_deg: float                # outward end direction u, screen angle
    width: float                        # W, px
    widest: float                       # / W
    taper: float                        # / W; NaN when not reached
    tip_extension: float                # / W
    median_trim: float                  # / W
    overhang_above: float               # / W; NaN for a vertical-ish end
    overhang_below: float
    overhang_left: float                # / W; NaN for a horizontal-ish end
    overhang_right: float
    tip_rc, widest_rc, taper_rc: np.ndarray   # overlay geometry, (row, column)

@dataclass(frozen=True)
class CornerShape:
    boundary: int                       # k: limb k - 1 -> limb k
    kinds: tuple[LimbKind, LimbKind]
    turn_deg: float
    width_before: float                 # W_A, px
    width_after: float                  # W_B, px
    shoulder_before: float              # / W_A
    shoulder_after: float               # / W_B
    mitre_inset: float                  # / mean(W_A, W_B)
    corner_rc, mitre_rc, outermost_rc, edge_before_rc, edge_after_rc: np.ndarray

@dataclass(frozen=True)
class HookShape:
    boundary: int
    kinds: tuple[LimbKind, LimbKind]    # (limb before, hook kind)
    angle_deg: float
    limb_width: float                   # W_A, px
    bend_width: float                   # px
    bend_ratio: float                   # bend_width / W_A
    tip_taper: float                    # / W_A; NaN when not reached
    bend_centre_rc, tip_rc, taper_rc: np.ndarray
```

Exported from `draw_metrics`. Nothing is asserted; every part that cannot be measured is listed in `skipped`.

## Inputs

- `mask` (H, W): ink where the value is `INK`; pixels outside the array are paper. Pixel (i, j) has its centre at
  (i + 0.5, j + 0.5); a continuous point (r, c) lies in pixel (⌊r⌋, ⌊c⌋).
- `median` (M, 2): the stroke's median in writing direction, continuous (row, column) of `mask`.
- `body_width` w (px): the scale of every search window. The ratios are normalised by widths measured on the mask,
  not by w; a target and an ink mask measured with the same median and w share their windows.
- `segmentation`: `LimbSegmenter.segment` of the same median in em (`docs/glyph_sources.md` → Stroke types), or None.
  Its limb lengths × `px_per_em` place the limb boundaries on the median by arc length; a total that differs from
  the median's length by more than 1 % raises `ValueError`. Without it the median is one limb, and no corner or hook
  is measured.
- Directions are screen angles atan2(Δrow, Δcolumn): 0° right, 90° down, the em box's convention for an upright view
  (the paper raster, a character image).

Attribution of a mask to one stroke is the caller's choice. The report uses:
- glyph target: the stroke's own outline raster (`GlyphRasterizer.stroke_masks`);
- brush ink: `own_stroke_ink(ink, glyph union, own outline)` (`draw_metrics/stroke_end_overlap.py`): the ink without
  the pixels inside another stroke's outline and outside the own outline. A crossing stroke then does not widen the
  chords; ink outside every outline is kept and reaches every stroke whose chords run into it;
- BCSS images: the whole character mask (no per-stroke masks exist).

## Definitions

Chord. For a centre c and a unit normal n, the mask is sampled at c + j·0.5 px·n, |j| ≤ reach / 0.5 px; the chord is
0.5 px × the number of samples in the run of consecutive inked samples containing j = 0, and 0 when c is not inked.
The reach is 3 × the width the chord is compared with (w in the body windows, W elsewhere).

End axis. The median oriented from the end inward, P(t), t ∈ [0, L], continued beyond the end by the ray
P(t) = P(0) − t·u for t < 0. The chord normal at t is perpendicular to P(t + 0.3 w) − P(t − 0.3 w).

### Ends

For the head and the tail, with L_e the length of the end's limb (first or last limb; the whole median without a
segmentation):

| Quantity | Definition |
|---|---|
| u | unit(P(0.5 w) − P(min(2.5 w, 0.8 L_e))), the outward end direction |
| `median_trim` | when the median point outermost along u within min(1 w, L_e / 2) of the end is not the end itself (a median whose last samples turn back), the median is cut there and u is taken again; the cut / W |
| tip | P(0) inked: the outermost inked sample of the ray from P(0) along u within 4 w, crossing paper gaps of at most 0.1 w. P(0) not inked: the first inked sample on the median within L_e. a = axial distance from the tip |
| W (`width`) | median of the nonzero chords at t = 1.5 w, 1.5 w + 1 px, … < min(L_e, 5 w); at least 3 |
| `widest` | largest chord at a ∈ [0, 1.5 W] (0.5 px steps) / W |
| `taper` | smallest a at which the chord reaches 0.8 W, / W, searched up to min(L_e − t_tip, 8 W); NaN when not reached |
| `tip_extension` | the tip's distance beyond the (cut) median end / W; negative when the ink stops short of it |
| overhang | straight coordinates from the tip T: a′ = (T − p)·u, v′ across u, over inked pixel centres within 5 W. Body zone 2 W ≤ a′ ≤ 4 W, \|v′\| ≤ 1.2 W; near zone −0.05 W ≤ a′ ≤ 1.5 W, \|v′\| ≤ 1.5 W (each more than 10 pixels). Horizontal-ish end (\|u_column\| ≥ \|u_row\|): the topmost and bottommost body-zone pixel per column are fitted with lines; `overhang_above` = max over the near zone of (top line − row) / W, `overhang_below` = max (row − bottom line) / W. Vertical-ish end: per row, `overhang_left` / `overhang_right` likewise. Positive = sticks out of the body's outline lines extrapolated to the end |

A tail whose limb is a hook kind is measured as the hook (`tip_taper`), not as an end.

### 折 corners

At every limb boundary into a 折 limb kind (竖(折), 横(折), 提(折)), limb A before and limb B after, corner point c on
the median:

| Quantity | Definition |
|---|---|
| windows | t = 1 w, 1 w + 1 px, … ≤ min(4 w, limb length − 0.5 w) from c along each limb; shorter than 0.5 w: skipped |
| d_A, d_B, `turn_deg` | window chord directions in writing direction; signed turn from d_A to d_B; \|turn\| < 30°: skipped |
| n_A, n_B | outer normals: perp(d_A) away from d_B, perp(d_B) towards d_A (横折: up, right) |
| W_A, W_B | median chord across each window at the fixed normal (at least 3 nonzero) |
| outer edge lines | per window sample, the centre of the pixel holding the last inked sample along +n; a least-squares line across = α + β·along in the limb's frame (at least 4 points) |
| mitre point m | the intersection of the two outer edge lines |
| corner zone | inked pixels with (p − c)·d_A ≥ −1.5 W_B, (p − c)·d_B ≤ 1.5 W_A, at most 1.5 W_A beyond A's line and 1.5 W_B beyond B's line, 8-connected in the zone to c's pixel |
| `shoulder_before`, `shoulder_after` | max distance of a zone pixel beyond A's (B's) outer edge line, across that limb, / W_A (W_B) |
| `mitre_inset` | (m − p*)·b / mean(W_A, W_B), b = unit(n_A + n_B) and p* the zone pixel farthest along b; positive when the outermost corner ink lies inside the mitre point |

### Hooks

At the boundary into a hook limb kind (钩(左下), 钩(左上), 钩(上)), limb A before it, bend point c:

| Quantity | Definition |
|---|---|
| W_A (`limb_width`) | median of the nonzero chords at the end-axis normals at t = 1 w … ≤ min(3 w, L_A − 0.5 w) before c |
| `angle_deg` | angle between the hook direction (median chord over its last 0.8 w, from c at most) and the reversed limb direction; 0 when the hook folds back along the limb |
| `bend_width` | 2 × the largest Euclidean distance transform value (pixel centre to nearest paper pixel centre) over the inked pixels within 1 w of c that are 8-connected inside that disc to c's pixel: the diameter of the largest inscribed disc near the bend. A straight band of width W gives W to W + 1 px |
| `bend_ratio` | `bend_width` / W_A |
| `tip_taper` | the tail's tip found as for an end with u = the hook direction; the smallest a at which the chord reaches 0.8 W_A, / W_A, searched through the hook and 1 w past the bend; NaN when not reached |

A constant-width bend whose inner side is a sharp notch has `bend_ratio` = 2 / (1 + sin(angle / 2)), whether the
outer side is mitred or round: the notch and the two outer edges bound the disc (Synthetic check). At 62° that is
1.32.

### Differences from the reference measurement

The statistics in `docs/brush_reference_evidence.md` → Brush stroke shapes were taken with skeleton branches of the
BCSS images. This module follows them, with these differences:

- Taper is measured from the tip. The reference measured it from the skeleton end and added the tip's distance
  beyond the skeleton end, which for a blunt end is about half a width (skeleton retraction). The reference value
  corresponds to max(`taper`, `tip_extension`) on a skeleton median (BCSS reproduction).
- One width W per end, the median chord 1.5–5 w from the median end; the reference used it for the widest chord and
  the 75th percentile of the branch's chords for the taper.
- Overhang: above / below only for horizontal-ish ends, left / right only for vertical-ish ones; the reference
  stored left / right of vertical-ish ends in the above / below columns of the down-right category.
- The hook bend is an inscribed disc, not a chord. Across a sharp bend the chord normal of the median turns along one
  of the limbs, and the chord then runs along the limb or the hook base: with chords perpendicular to the median
  (normal span 0.6 w) within 1 w of the bend, the BCSS bends read 3.6–4.0 W, the chord reach. The reference's
  2.09 W was a chord measure (normal from the branch direction 0.6 w0 towards the limb, 0.3–2 w0 from the skeleton
  end). Its "about 1.2 W for a constant-width bend" is below the inscribed disc of a constant-width bend at 66°
  (1.29, Synthetic check formula).
- Corners: the limbs come from the stroke-type segmentation instead of the counters (holes) of 口-like components;
  the corner zone reproduces the reference's corner window; the edge windows start 1 w from the corner point
  instead of at a quarter of the counter's width.
- Chord = number of inked samples × 0.5 px; the reference's chord counted the centre sample twice (+0.5 px).

## Measurements

### Synthetic check

`scripts/report_stroke_shapes.py synthetic` (400 px raster, `runs/brush/model_eval/phase2/synthetic.log`):

| Case | Quantity | Measured | Expected |
|---|---|---|---|
| square end, band of 20 px | widest / taper / overhang above | 1.000 / 0.000 / 0.000 | 1 / 0 / 0 |
| square end, median ends 15 px inside | tip_extension | 0.725 | 0.75 |
| semicircular end | taper | 0.150 | 0.200 (continuous) |
| end blob of radius 15 px on W 20 px | widest / overhang above / below | 1.500 / 0.250 / 0.250 | 1.5 / 0.25 / 0.25 |
| linear taper over 3 W | taper | 2.100 | 2.400 (continuous) |
| 横折, square corner (W 16 / 24 px) | shoulders / mitre_inset | 0.000, 0.000 / 0.000 | 0 / 0 |
| 横折, outer corner rounded with r 20 px | mitre_inset | 0.389 | 0.414 = (√2 − 1) r / mean W |
| 横折, 6 px shoulder above the 横 at the 竖 | shoulder_before | 0.375 | 0.375 |
| hook 45° / 62° / 75°, constant width 24 px (mitred or round outer join) | bend_ratio | 1.455 / 1.333 / 1.250 | 2 / (1 + sin(angle / 2)) = 1.446 / 1.320 / 1.243 |
| the same with a disc of radius 0.8 W at the bend | bend_ratio | 1.592 / 1.592 / 1.572 | 1.6 |
| every hook case | angle_deg | 45 / 62 / 75 | 45 / 62 / 75 |

The taper of a pointed end is short by the part narrower than about one pixel and by the pixel steps of the chord:
3 px of tip and 3 px of chord for the linear taper at a slope of 1 px of width per 3 px of length (0.3 W at W =
20 px). The same physical shape therefore gives slightly shorter tapers at a coarser raster.

### BCSS sample images

`report_stroke_shapes.py bcss` on the 100 BCSS sample images (400 × 400 px; 1,016 skeleton branches, 41 counters
with an outer corner; 11.6 s in one process), medians from `SkeletonBranches`. Reference: the values of
`docs/brush_reference_evidence.md` → Brush stroke shapes and their measurements. Median [interquartile range]:

| Category | n (reference n) | Quantity | This metric | Reference |
|---|---|---|---|---|
| 横 head | 152 (151) | widest | 1.04 [0.92, 1.17] | 1.04 [0.92, 1.16] |
| | | taper | 0.67 [0.45, 0.96] | — |
| | | max(taper, tip_extension) | 0.71 [0.53, 1.00] | 0.75 [0.54, 1.32] |
| | | overhang above / below | −0.04 [−0.26, 0.40] / 0.38 [0.14, 0.88] | −0.05 [−0.25, 0.42] / 0.41 [0.17, 0.97] |
| 横 tail | 105 (105) | widest | 1.24 [1.10, 1.44] | 1.27 [1.10, 1.46] |
| | | taper | 0.24 [0.16, 0.46] | — |
| | | max(taper, tip_extension) | 0.52 [0.40, 0.68] | 0.50 [0.39, 0.66] |
| | | overhang above / below | 0.30 [−0.01, 0.64] / 0.22 [−0.02, 0.71] | 0.34 [0.01, 0.77] / 0.22 [−0.01, 0.65] |
| 竖 head | 43 (44) | widest | 1.03 [0.94, 1.16] | 1.02 [0.94, 1.17] |
| | | taper; max(taper, tip_extension) | 0.70 [0.45, 0.94]; 0.71 [0.55, 0.94] | 0.71 [0.53, 1.16] |
| | | overhang left / right | 0.76 [0.26, 1.14] / 0.14 [−0.12, 0.68] | 0.74 [0.30, 1.32] / 0.26 [−0.20, 0.67] |
| 竖 tail | 45 (46) | widest | 1.16 [1.06, 1.36] | 1.17 [1.06, 1.34] |
| | | taper; max(taper, tip_extension) | 0.29 [0.19, 0.42]; 0.53 [0.41, 0.66] | 0.52 [0.40, 0.65] |
| | | overhang left / right | 0.18 [0.05, 0.86] / 0.01 [−0.12, 0.22] | 0.20 [0.05, 0.92] / 0.01 [−0.11, 0.21] |
| 撇 tail | 51 (50) | widest | 0.69 [0.62, 0.74] | 0.70 [0.62, 0.76] |
| | | taper (= max(taper, tip_extension)) | 1.90 [1.65, 2.21] | 1.89 [1.63, 2.27] |
| down-right | 53 (53) | widest | 1.52 [1.31, 1.78] | 1.50 [1.18, 1.87] |
| | | taper; max(taper, tip_extension) | 0.26 [0.14, 0.38]; 0.55 [0.44, 0.81] | 0.50 [0.38, 0.64] |
| | 37 of 53 | overhang above / below | −0.38 [−0.79, −0.24] / 1.32 [0.95, 1.60] | −0.38 [−0.69, −0.17] / 1.37 [0.98, 1.87] |
| 横折 corner | 18 (25) | shoulder before (横) / after (竖) | 0.08 [0.03, 0.50] / 0.03 [0.00, 0.11] | 0.06 [0.04, 0.27] / 0.03 [0.02, 0.07] |
| | | mitre_inset | 0.58 [0.24, 0.82] | 0.58 [0.36, 0.86] |
| hook | 15 (15) | angle_deg | 62.5 [51.0, 69.3] | 66.5 [60.1, 75.7] |
| | | bend_ratio | 1.13 [1.04, 1.20] | 2.09 [1.48, 2.22] (chord) |
| | | tip_taper | 0.94 [0.88, 1.15] | 0.89 [0.73, 1.14] |

- Every reference median lies within the interquartile range of this metric and every measured median within the
  reference's, except two quantities whose definitions differ (Differences from the reference measurement):
  - Taper from the tip is shorter than the reference at blunt ends (横 / 竖 tails 0.24 / 0.29 against 0.50 / 0.52,
    down-right 0.26 against 0.50): the reference counted the skeleton's retraction from the tip, about half a width
    at a blunt end. max(taper, tip_extension) on the skeleton medians gives 0.52 / 0.53 / 0.55, the reference
    values. Heads and 撇 tails, which end in a point, agree either way.
  - The bend ratio is 1.13 against the reference's 2.09. With chords perpendicular to the median within 1 w of the
    bend, the same hooks give 3.72 [3.62, 3.98]: the chord runs along the limb up to its reach. Each BCSS bend
    set against a constant-width bend at its own angle, 2 / (1 + sin(angle / 2)) (Synthetic check): median ratio
    0.81, 1 of 15 above 1 (000841, 1.26 against 1.23). Under this definition the BCSS hook bends do not swell.
- The counts per category differ from the reference's by at most 1 (the interpolated end direction moves single
  ends across a category boundary).
- Corners: 26 counters kept, 15 excluded with the reference's exclusion list (`--corner-exclude`, counters that are
  not 横折 corners); of the 26, 8 are skipped because a limb window is shorter than 0.5 w (small counters) or holds
  fewer than 4 inked chords. The kept corners include whole-image cases where another stroke touches the corner
  (images 001898, 004719): no per-stroke masks exist for the images.
- The 撇 tail overhang (14 horizontal-ish ends: above 1.20, below −0.90) and the 37 horizontal-ish down-right ends
  are the ends whose direction defines above / below; the reference's down-right column mixed in left / right.

### Glyph outlines and ideal-tracking ink

`report_stroke_shapes.py glyphs`: the 300 GB2312 characters of `runs/brush/technique_eval/phase5/chars300_seed0.txt` in
the four main sources, placed at 7 and 15 cm on the paper raster (4,000 px/m: 280 and 600 px per em), with the
registration cache. Masks: `target` = the stroke's own outline; `none` / `ends` = the ideal-tracking ink of the
existing planner (kinematic footprint model, `configs/brush.json`, `--technique none` / `ends` with
`TechniqueSettings.default()`), rebuilt from the 16 obs dirs of `runs/brush/technique_eval/phase5/ideal/` and attributed
with `own_stroke_ink`. Every rebuilt plan has the stored row count and every rebuilt whole-glyph overlap equals the
stored `replay_overlap` (max |difference| 0). 288 tasks, 16 processes, 136–138 s wall (two runs, equal results);
0.07–0.42 s per target glyph and 0.16–0.50 s per ink glyph (plan, replay and measurement).

Counts per source; the counts are the same for the three masks and both boxes within the numbers given:

| Source | Glyphs | Strokes | Strokes out of range | Ends measured (15 cm) | 折 corners | Hooks | Registration failures |
|---|---|---|---|---|---|---|---|
| makemeahanzi | 300 | 2,834 | 7 | 5,446 | 316 | 212 | — |
| ma_shan_zheng | 299 | 2,831 | 30 | 5,071–5,073 (7 cm: 4,995–4,996) | 243 | 210 | 门 |
| lxgw_wenkai | 297 | 2,807 | 20 | 5,413 | 318 | 192 | 沁 袒 莹 |
| noto_serif_sc | 295 | 2,788 | 68 | 5,355 | 318–320 | 189–193 | 策 订 识 嗜 袒 |

Every character of the set is typed (cnchar stroke count equal to Make Me a Hanzi's). Strokes with a limb out of its
direction range are measured and left out of the category tables (the "out of range" column). Parts not measured
(target, 15 cm; the ink counts differ by at most 2):

| Source | Hook tails (measured as hooks) | End limb shorter than 1.5 w | Fewer than 3 inked chords in the body window | Corner limb shorter than the edge window | Hook limb shorter than the width window | Parts skipped on strokes out of range |
|---|---|---|---|---|---|---|
| makemeahanzi | 212 | 2 | 4 | 5 | 0 | 9 |
| ma_shan_zheng | 211 | 317 | 51 | 71 | 1 | 26 |
| lxgw_wenkai | 193 | 3 | 3 | 2 | 1 | 7 |
| noto_serif_sc | 195 | 11 | 2 | 2 | 2 | 37 |

- Ma Shan Zheng's strokes are thick for their length: of its 317 ends with a limb shorter than 1.5 w, 244 belong
  to 点 strokes, and 49 of its 71 skipped corners to 横折 with a limb shorter than 2 w. Its 点 tails measured are
  238 against 357–382 in the other sources. At 7 cm, 127 of its ends have fewer than 3 inked chords in the body
  window (51 at 15 cm).
- Folded-back median ends (`median_trim` > 0, target at 15 cm): Make Me a Hanzi 5 of 5,446 ends, Ma Shan Zheng 79
  of 5,071, LXGW WenKai 45 of 5,413, Noto Serif SC 75 of 5,355; the registered medians fold back more often than the
  template's.
- Hook angles depend only on the median, so they are equal for target and ink.

Tables: median [interquartile range] per source, mask and box; "main four" pools the four sources. The bold rows
name the category and give the BCSS value under this metric.

#### Summary

The four sources pooled, 15 cm, medians target / `none` / `ends`, with BCSS under this metric:

| Category | Quantity | Target / none / ends | BCSS |
|---|---|---|---|
| head 横 | widest; taper; overhang below | 1.04 / 1.03 / 1.02; 0.29 / 0.38 / 0.47; 0.20 / 0.23 / 0.26 | 1.04; 0.67; 0.38 |
| tail 横 | widest; taper; overhang above | 1.17 / 1.12 / 1.12; 0.32 / 0.34 / 0.47; 0.17 / 0.13 / 0.11 | 1.24; 0.24; 0.30 |
| head 竖 | widest; taper; overhang left | 1.22 / 1.13 / 1.14; 0.41 / 0.40 / 0.42; 0.34 / 0.58 / 0.60 | 1.03; 0.70; 0.76 |
| tail 竖 | widest; taper | 1.11 / 1.05 / 1.05; 0.25 / 0.38 / 0.44 | 1.16; 0.29 |
| tail 撇 | widest; taper | 0.74 / 0.73 / 0.67; 1.84 / 1.87 / 2.18 | 0.69; 1.90 |
| tail 点 | widest; taper; overhang below | 1.53 / 1.49 / 1.48; 0.13 / 0.18 / 0.23; 1.47 / 1.32 / 1.33 | 1.52; 0.26; 1.32 |
| 横→竖(折) | shoulder before; after; mitre inset | 0.08 / 0.07 / 0.07; 0.24 / 0.08 / 0.08; 0.35 / 0.52 / 0.51 | 0.08; 0.03; 0.58 |
| hooks | angle; bend ratio; tip taper | 68.1 (all masks); 1.31 / 1.21 / 1.21; 1.31 / 1.16 / 1.39 | 62.5; 1.13; 0.94 |

- The ink of the existing planner loses the targets' end and corner features that are wider than the body: 横 tail
  blobs (Noto Serif SC 1.62 → 1.20), serifed 竖 heads (Noto Serif SC 1.35 → 1.06; Make Me a Hanzi's pressed heads
  keep 1.38 of 1.41), the 竖 side of 横折 shoulders (0.24 → 0.08) and part of the hook bend (1.31 → 1.21). It rounds 横折 outer
  corners (inset 0.35 → 0.52) and sticks out to the left at 竖 heads (0.34 → 0.58).
- `ends` lengthens tapers over `none` (横 tail 0.34 → 0.47, 撇 tail 1.87 → 2.18, hook tips 1.16 → 1.39) and leaves
  the widest chords, overhangs, corners and bends within 0.06.
- Against BCSS, the pooled targets and inks have narrower 横 tails (1.17 / 1.12 against 1.24), shorter 横 head
  tapers (0.29–0.47 against 0.67) and wider 竖 heads (1.13–1.22 against 1.03); 撇 and 点 tails agree within
  0.05 in widest chord.
- 7 against 15 cm (pooled): target widest chords and overhangs agree within 0.04 and target tapers within 0.01,
  except 撇 tails (1.74 against 1.84: the sub-pixel tip, Synthetic check); ink tapers of `ends` are longer at 7 cm
  (横 tail 0.57 against 0.47).

#### Ends: widest

| end, source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| **head 横**, BCSS 1.04 [0.92, 1.17] (n 152) | | | | | | |
| makemeahanzi | 1.00 [0.93, 1.15] | 0.99 [0.91, 1.14] | 0.97 [0.88, 1.13] | 1.00 [0.94, 1.16] | 1.00 [0.91, 1.13] | 1.00 [0.89, 1.11] |
| ma_shan_zheng | 1.09 [0.97, 1.24] | 1.07 [0.94, 1.25] | 1.07 [0.93, 1.25] | 1.09 [0.97, 1.24] | 1.09 [0.95, 1.29] | 1.08 [0.94, 1.29] |
| lxgw_wenkai | 1.04 [1.01, 1.11] | 1.03 [1.00, 1.10] | 1.03 [1.00, 1.10] | 1.04 [1.00, 1.12] | 1.03 [1.00, 1.11] | 1.03 [1.00, 1.11] |
| noto_serif_sc | 1.03 [1.00, 1.42] | 1.03 [0.94, 1.34] | 1.00 [0.88, 1.33] | 1.06 [1.00, 1.38] | 1.00 [0.94, 1.32] | 1.00 [0.86, 1.28] |
| main four | 1.04 [0.97, 1.18] | 1.03 [0.95, 1.17] | 1.02 [0.93, 1.17] | 1.06 [1.00, 1.18] | 1.03 [0.95, 1.18] | 1.01 [0.93, 1.17] |
| **tail 横**, BCSS 1.24 [1.10, 1.44] (n 105) | | | | | | |
| makemeahanzi | 1.12 [1.09, 1.16] | 1.12 [1.08, 1.16] | 1.10 [1.06, 1.15] | 1.14 [1.10, 1.18] | 1.12 [1.07, 1.17] | 1.08 [1.04, 1.12] |
| ma_shan_zheng | 1.26 [1.14, 1.39] | 1.21 [1.10, 1.33] | 1.21 [1.10, 1.32] | 1.26 [1.15, 1.40] | 1.21 [1.11, 1.31] | 1.21 [1.09, 1.31] |
| lxgw_wenkai | 1.13 [1.08, 1.17] | 1.07 [1.03, 1.11] | 1.06 [1.03, 1.11] | 1.13 [1.07, 1.18] | 1.07 [1.03, 1.12] | 1.07 [1.00, 1.12] |
| noto_serif_sc | 1.62 [1.45, 2.22] | 1.20 [1.10, 1.51] | 1.21 [1.10, 1.52] | 1.63 [1.44, 2.21] | 1.21 [1.10, 1.50] | 1.19 [1.08, 1.46] |
| main four | 1.17 [1.09, 1.42] | 1.12 [1.06, 1.24] | 1.12 [1.05, 1.24] | 1.18 [1.10, 1.42] | 1.13 [1.06, 1.25] | 1.11 [1.04, 1.24] |
| **head 竖**, BCSS 1.03 [0.94, 1.16] (n 43) | | | | | | |
| makemeahanzi | 1.41 [1.32, 1.48] | 1.38 [1.28, 1.46] | 1.38 [1.28, 1.47] | 1.42 [1.33, 1.50] | 1.38 [1.28, 1.46] | 1.41 [1.31, 1.50] |
| ma_shan_zheng | 1.13 [1.01, 1.26] | 1.11 [1.01, 1.25] | 1.12 [1.01, 1.26] | 1.13 [1.02, 1.26] | 1.14 [1.02, 1.27] | 1.13 [1.03, 1.28] |
| lxgw_wenkai | 1.12 [1.07, 1.21] | 1.09 [1.03, 1.19] | 1.10 [1.04, 1.21] | 1.12 [1.08, 1.22] | 1.15 [1.08, 1.25] | 1.14 [1.06, 1.25] |
| noto_serif_sc | 1.35 [1.05, 1.64] | 1.06 [1.04, 1.11] | 1.06 [1.04, 1.12] | 1.34 [1.06, 1.64] | 1.09 [1.06, 1.18] | 1.12 [1.06, 1.21] |
| main four | 1.22 [1.08, 1.45] | 1.13 [1.04, 1.32] | 1.14 [1.04, 1.34] | 1.22 [1.08, 1.45] | 1.18 [1.08, 1.34] | 1.19 [1.08, 1.37] |
| **tail 竖**, BCSS 1.16 [1.06, 1.36] (n 45) | | | | | | |
| makemeahanzi | 1.02 [0.91, 1.15] | 0.98 [0.89, 1.05] | 0.97 [0.89, 1.05] | 1.04 [0.93, 1.17] | 1.00 [0.88, 1.06] | 1.00 [0.92, 1.08] |
| ma_shan_zheng | 1.17 [1.05, 1.31] | 1.15 [1.03, 1.30] | 1.16 [1.02, 1.36] | 1.18 [1.05, 1.31] | 1.15 [1.03, 1.31] | 1.15 [1.00, 1.33] |
| lxgw_wenkai | 1.16 [1.10, 1.22] | 1.10 [1.04, 1.23] | 1.10 [1.03, 1.24] | 1.16 [1.09, 1.23] | 1.10 [1.03, 1.25] | 1.09 [1.03, 1.24] |
| noto_serif_sc | 1.04 [1.02, 1.16] | 1.01 [0.99, 1.11] | 1.00 [0.97, 1.16] | 1.06 [1.03, 1.16] | 1.03 [1.00, 1.16] | 1.03 [1.00, 1.18] |
| main four | 1.11 [1.01, 1.22] | 1.05 [0.98, 1.19] | 1.05 [0.97, 1.20] | 1.11 [1.03, 1.23] | 1.06 [1.00, 1.20] | 1.06 [1.00, 1.21] |
| **tail 撇**, BCSS 0.69 [0.62, 0.74] (n 51) | | | | | | |
| makemeahanzi | 0.74 [0.69, 0.78] | 0.70 [0.64, 0.75] | 0.64 [0.59, 0.70] | 0.76 [0.71, 0.81] | 0.70 [0.65, 0.76] | 0.68 [0.62, 0.73] |
| ma_shan_zheng | 0.77 [0.66, 0.91] | 0.75 [0.64, 0.90] | 0.70 [0.59, 0.86] | 0.78 [0.68, 0.92] | 0.76 [0.65, 0.90] | 0.70 [0.59, 0.88] |
| lxgw_wenkai | 0.75 [0.71, 0.83] | 0.76 [0.72, 0.84] | 0.70 [0.66, 0.77] | 0.77 [0.72, 0.85] | 0.78 [0.73, 0.86] | 0.69 [0.64, 0.77] |
| noto_serif_sc | 0.69 [0.63, 0.77] | 0.71 [0.66, 0.80] | 0.64 [0.59, 0.72] | 0.71 [0.65, 0.79] | 0.73 [0.67, 0.81] | 0.66 [0.59, 0.77] |
| main four | 0.74 [0.67, 0.81] | 0.73 [0.67, 0.81] | 0.67 [0.60, 0.75] | 0.75 [0.69, 0.83] | 0.74 [0.68, 0.83] | 0.68 [0.62, 0.77] |
| **tail 点**, BCSS 1.52 [1.31, 1.78] (n 53) | | | | | | |
| makemeahanzi | 1.57 [1.47, 1.64] | 1.58 [1.49, 1.67] | 1.56 [1.47, 1.67] | 1.57 [1.48, 1.65] | 1.56 [1.45, 1.66] | 1.52 [1.43, 1.64] |
| ma_shan_zheng | 1.91 [1.57, 2.40] | 1.77 [1.44, 2.25] | 1.76 [1.43, 2.25] | 1.86 [1.55, 2.29] | 1.75 [1.50, 2.14] | 1.77 [1.52, 2.09] |
| lxgw_wenkai | 1.18 [1.14, 1.24] | 1.16 [1.11, 1.23] | 1.16 [1.12, 1.22] | 1.19 [1.16, 1.25] | 1.18 [1.13, 1.24] | 1.17 [1.12, 1.23] |
| noto_serif_sc | 1.66 [1.38, 2.05] | 1.59 [1.38, 2.00] | 1.60 [1.36, 1.98] | 1.67 [1.41, 2.06] | 1.59 [1.38, 1.95] | 1.58 [1.35, 1.94] |
| main four | 1.53 [1.23, 1.76] | 1.49 [1.23, 1.71] | 1.48 [1.21, 1.71] | 1.52 [1.25, 1.76] | 1.48 [1.23, 1.70] | 1.45 [1.22, 1.70] |

#### Ends: taper

| end, source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| **head 横**, BCSS 0.67 [0.45, 0.96] (n 152) | | | | | | |
| makemeahanzi | 0.63 [0.42, 0.87] | 0.76 [0.47, 1.02] | 0.83 [0.45, 1.12] | 0.62 [0.40, 0.85] | 0.70 [0.50, 0.95] | 0.80 [0.34, 1.11] |
| ma_shan_zheng | 0.34 [0.21, 0.55] | 0.38 [0.20, 0.62] | 0.40 [0.25, 0.67] | 0.33 [0.21, 0.53] | 0.34 [0.19, 0.65] | 0.41 [0.24, 0.72] |
| lxgw_wenkai | 0.22 [0.17, 0.43] | 0.24 [0.17, 0.55] | 0.32 [0.19, 0.58] | 0.23 [0.17, 0.43] | 0.25 [0.18, 0.57] | 0.36 [0.20, 0.69] |
| noto_serif_sc | 0.17 [0.09, 0.31] | 0.28 [0.16, 0.59] | 0.47 [0.16, 0.97] | 0.17 [0.11, 0.31] | 0.29 [0.14, 0.71] | 0.64 [0.16, 1.14] |
| main four | 0.29 [0.17, 0.59] | 0.38 [0.19, 0.75] | 0.47 [0.23, 0.85] | 0.29 [0.17, 0.58] | 0.40 [0.20, 0.74] | 0.50 [0.22, 0.91] |
| **tail 横**, BCSS 0.24 [0.16, 0.46] (n 105) | | | | | | |
| makemeahanzi | 0.53 [0.47, 0.58] | 0.60 [0.53, 0.69] | 0.67 [0.59, 0.76] | 0.52 [0.44, 0.58] | 0.63 [0.55, 0.70] | 0.76 [0.67, 0.87] |
| ma_shan_zheng | 0.18 [0.13, 0.25] | 0.25 [0.20, 0.32] | 0.30 [0.25, 0.38] | 0.18 [0.13, 0.25] | 0.28 [0.22, 0.35] | 0.40 [0.33, 0.47] |
| lxgw_wenkai | 0.32 [0.23, 0.42] | 0.32 [0.21, 0.45] | 0.47 [0.37, 0.53] | 0.32 [0.21, 0.41] | 0.36 [0.21, 0.47] | 0.57 [0.45, 0.65] |
| noto_serif_sc | 0.18 [0.00, 0.56] | 0.22 [0.16, 0.55] | 0.40 [0.25, 0.69] | 0.18 [0.00, 0.56] | 0.25 [0.14, 0.55] | 0.55 [0.33, 0.76] |
| main four | 0.32 [0.16, 0.50] | 0.34 [0.21, 0.55] | 0.47 [0.30, 0.63] | 0.31 [0.16, 0.50] | 0.39 [0.23, 0.58] | 0.57 [0.39, 0.74] |
| **head 竖**, BCSS 0.70 [0.45, 0.94] (n 43) | | | | | | |
| makemeahanzi | 0.46 [0.38, 0.54] | 0.44 [0.33, 0.52] | 0.45 [0.35, 0.52] | 0.44 [0.35, 0.54] | 0.38 [0.27, 0.46] | 0.42 [0.31, 0.54] |
| ma_shan_zheng | 0.34 [0.20, 0.47] | 0.34 [0.17, 0.45] | 0.35 [0.18, 0.47] | 0.32 [0.20, 0.47] | 0.29 [0.17, 0.40] | 0.33 [0.17, 0.44] |
| lxgw_wenkai | 0.44 [0.19, 0.57] | 0.42 [0.18, 0.58] | 0.42 [0.20, 0.60] | 0.42 [0.18, 0.56] | 0.36 [0.15, 0.53] | 0.41 [0.18, 0.62] |
| noto_serif_sc | 0.40 [0.26, 0.49] | 0.41 [0.23, 0.47] | 0.44 [0.26, 0.49] | 0.39 [0.26, 0.47] | 0.33 [0.20, 0.41] | 0.43 [0.24, 0.53] |
| main four | 0.41 [0.24, 0.53] | 0.40 [0.22, 0.50] | 0.42 [0.24, 0.52] | 0.40 [0.23, 0.53] | 0.34 [0.19, 0.46] | 0.39 [0.22, 0.54] |
| **tail 竖**, BCSS 0.29 [0.19, 0.42] (n 45) | | | | | | |
| makemeahanzi | 0.53 [0.45, 0.72] | 0.62 [0.51, 0.85] | 0.72 [0.56, 0.94] | 0.53 [0.44, 0.68] | 0.64 [0.53, 0.87] | 0.74 [0.53, 0.92] |
| ma_shan_zheng | 0.29 [0.19, 0.54] | 0.34 [0.20, 0.61] | 0.41 [0.22, 0.72] | 0.30 [0.18, 0.54] | 0.35 [0.19, 0.64] | 0.50 [0.23, 0.79] |
| lxgw_wenkai | 0.22 [0.18, 0.27] | 0.29 [0.21, 0.36] | 0.37 [0.22, 0.42] | 0.22 [0.17, 0.28] | 0.30 [0.20, 0.39] | 0.44 [0.23, 0.53] |
| noto_serif_sc | 0.15 [0.10, 0.22] | 0.35 [0.22, 0.50] | 0.46 [0.27, 0.56] | 0.16 [0.11, 0.22] | 0.38 [0.22, 0.50] | 0.50 [0.29, 0.68] |
| main four | 0.25 [0.17, 0.48] | 0.38 [0.23, 0.57] | 0.44 [0.28, 0.64] | 0.25 [0.17, 0.48] | 0.41 [0.23, 0.59] | 0.51 [0.27, 0.72] |
| **tail 撇**, BCSS 1.90 [1.65, 2.21] (n 51) | | | | | | |
| makemeahanzi | 1.80 [1.58, 2.03] | 1.95 [1.71, 2.22] | 2.18 [1.93, 2.44] | 1.70 [1.44, 1.95] | 1.90 [1.62, 2.14] | 2.15 [1.88, 2.45] |
| ma_shan_zheng | 1.62 [1.04, 2.11] | 1.74 [1.15, 2.24] | 1.93 [1.24, 2.40] | 1.57 [0.97, 2.07] | 1.67 [1.10, 2.16] | 1.93 [1.21, 2.45] |
| lxgw_wenkai | 1.79 [1.37, 2.06] | 1.72 [1.22, 2.00] | 2.11 [1.67, 2.36] | 1.69 [1.26, 1.96] | 1.61 [1.19, 1.92] | 2.12 [1.61, 2.41] |
| noto_serif_sc | 2.23 [1.69, 2.63] | 2.13 [1.49, 2.58] | 2.59 [1.95, 2.98] | 2.11 [1.60, 2.52] | 1.94 [1.41, 2.43] | 2.51 [1.70, 3.01] |
| main four | 1.84 [1.43, 2.19] | 1.87 [1.41, 2.25] | 2.18 [1.72, 2.57] | 1.74 [1.33, 2.10] | 1.78 [1.36, 2.15] | 2.16 [1.63, 2.56] |
| **tail 点**, BCSS 0.26 [0.14, 0.38] (n 53) | | | | | | |
| makemeahanzi | 0.20 [0.16, 0.24] | 0.22 [0.18, 0.29] | 0.27 [0.21, 0.34] | 0.21 [0.16, 0.26] | 0.26 [0.19, 0.34] | 0.33 [0.25, 0.42] |
| ma_shan_zheng | 0.11 [0.05, 0.16] | 0.16 [0.11, 0.22] | 0.19 [0.10, 0.26] | 0.12 [0.07, 0.18] | 0.18 [0.12, 0.24] | 0.26 [0.14, 0.34] |
| lxgw_wenkai | 0.10 [0.07, 0.14] | 0.19 [0.16, 0.27] | 0.25 [0.22, 0.31] | 0.10 [0.07, 0.15] | 0.21 [0.16, 0.32] | 0.33 [0.28, 0.40] |
| noto_serif_sc | 0.10 [0.05, 0.16] | 0.14 [0.11, 0.20] | 0.19 [0.12, 0.26] | 0.10 [0.05, 0.16] | 0.16 [0.11, 0.24] | 0.25 [0.12, 0.36] |
| main four | 0.13 [0.08, 0.20] | 0.18 [0.14, 0.25] | 0.23 [0.17, 0.30] | 0.14 [0.08, 0.20] | 0.21 [0.14, 0.30] | 0.31 [0.23, 0.39] |

#### Ends: overhang

| end, source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| **head 横 (below)**, BCSS 0.38 [0.14, 0.88] (n 152) | | | | | | |
| makemeahanzi | 0.18 [0.07, 0.32] | 0.19 [0.04, 0.37] | 0.18 [0.02, 0.42] | 0.17 [0.04, 0.32] | 0.17 [-0.00, 0.38] | 0.17 [-0.04, 0.49] |
| ma_shan_zheng | 0.75 [0.50, 1.06] | 0.92 [0.54, 1.39] | 0.94 [0.55, 1.42] | 0.73 [0.49, 1.08] | 0.91 [0.51, 1.39] | 0.91 [0.51, 1.41] |
| lxgw_wenkai | 0.12 [0.02, 0.29] | 0.13 [-0.00, 0.45] | 0.15 [0.01, 0.61] | 0.08 [0.00, 0.26] | 0.09 [-0.03, 0.38] | 0.14 [-0.00, 0.66] |
| noto_serif_sc | 0.00 [-0.05, 0.45] | 0.00 [-0.07, 0.53] | 0.01 [-0.07, 0.48] | 0.00 [-0.00, 0.44] | 0.00 [-0.06, 0.50] | 0.00 [-0.11, 0.48] |
| main four | 0.20 [0.00, 0.63] | 0.23 [0.00, 0.80] | 0.26 [0.00, 0.85] | 0.18 [0.00, 0.61] | 0.21 [0.00, 0.76] | 0.24 [-0.00, 0.87] |
| **tail 横 (above)**, BCSS 0.30 [-0.01, 0.64] (n 105) | | | | | | |
| makemeahanzi | 0.11 [-0.07, 0.22] | 0.10 [-0.11, 0.22] | 0.06 [-0.14, 0.21] | 0.08 [-0.08, 0.24] | 0.05 [-0.13, 0.22] | 0.00 [-0.19, 0.19] |
| ma_shan_zheng | 0.17 [-0.04, 0.55] | 0.16 [-0.05, 0.56] | 0.15 [-0.05, 0.56] | 0.15 [-0.04, 0.51] | 0.15 [-0.05, 0.55] | 0.15 [-0.05, 0.56] |
| lxgw_wenkai | 0.19 [0.10, 0.28] | 0.15 [0.06, 0.28] | 0.15 [0.06, 0.27] | 0.17 [0.08, 0.26] | 0.12 [0.03, 0.25] | 0.11 [0.04, 0.24] |
| noto_serif_sc | 0.37 [-0.03, 0.72] | 0.10 [-0.00, 0.33] | 0.04 [-0.04, 0.30] | 0.37 [-0.00, 0.73] | 0.05 [-0.00, 0.30] | -0.00 [-0.13, 0.25] |
| main four | 0.17 [-0.00, 0.35] | 0.13 [-0.01, 0.30] | 0.11 [-0.03, 0.29] | 0.16 [-0.02, 0.35] | 0.09 [-0.03, 0.28] | 0.07 [-0.09, 0.26] |
| **head 竖 (left)**, BCSS 0.76 [0.26, 1.14] (n 43) | | | | | | |
| makemeahanzi | 0.89 [0.70, 1.07] | 1.08 [0.87, 1.31] | 1.09 [0.90, 1.35] | 0.88 [0.67, 1.05] | 1.06 [0.82, 1.25] | 1.11 [0.88, 1.36] |
| ma_shan_zheng | 0.10 [-0.06, 0.35] | 0.39 [0.06, 0.88] | 0.43 [0.09, 0.96] | 0.08 [-0.07, 0.36] | 0.35 [0.06, 0.82] | 0.38 [0.08, 0.86] |
| lxgw_wenkai | 0.44 [0.27, 0.60] | 0.60 [0.38, 0.79] | 0.58 [0.37, 0.80] | 0.41 [0.25, 0.58] | 0.55 [0.33, 0.75] | 0.56 [0.32, 0.80] |
| noto_serif_sc | 0.14 [0.05, 0.22] | 0.38 [0.25, 0.49] | 0.38 [0.25, 0.49] | 0.13 [0.00, 0.23] | 0.34 [0.22, 0.48] | 0.36 [0.23, 0.50] |
| main four | 0.34 [0.10, 0.70] | 0.58 [0.30, 0.99] | 0.60 [0.31, 1.02] | 0.32 [0.08, 0.69] | 0.54 [0.27, 0.95] | 0.57 [0.28, 0.99] |
| **tail 竖 (left)**, BCSS 0.18 [0.05, 0.86] (n 45) | | | | | | |
| makemeahanzi | 0.04 [-0.03, 0.16] | -0.03 [-0.11, 0.07] | -0.04 [-0.11, 0.14] | 0.02 [-0.04, 0.15] | -0.05 [-0.13, 0.06] | -0.04 [-0.13, 0.18] |
| ma_shan_zheng | 0.05 [-0.12, 0.21] | 0.08 [-0.12, 0.58] | 0.11 [-0.09, 0.62] | 0.05 [-0.12, 0.20] | 0.06 [-0.13, 0.57] | 0.07 [-0.11, 0.62] |
| lxgw_wenkai | 0.06 [-0.01, 0.14] | 0.03 [-0.04, 0.20] | 0.04 [-0.03, 0.24] | 0.08 [-0.02, 0.14] | 0.01 [-0.06, 0.16] | 0.00 [-0.05, 0.20] |
| noto_serif_sc | 0.02 [-0.00, 0.07] | 0.03 [-0.01, 0.26] | 0.03 [-0.01, 0.28] | 0.00 [-0.00, 0.06] | 0.01 [-0.00, 0.20] | 0.01 [-0.01, 0.25] |
| main four | 0.04 [-0.02, 0.14] | 0.02 [-0.05, 0.23] | 0.03 [-0.05, 0.27] | 0.02 [-0.03, 0.13] | 0.00 [-0.07, 0.20] | 0.01 [-0.06, 0.29] |
| **tail 点 (below)**, BCSS 1.32 [0.95, 1.60] (n 37) | | | | | | |
| makemeahanzi | 1.44 [1.31, 1.58] | 1.33 [1.20, 1.46] | 1.33 [1.20, 1.46] | 1.42 [1.30, 1.57] | 1.30 [1.15, 1.44] | 1.36 [1.20, 1.51] |
| ma_shan_zheng | 1.75 [1.49, 2.01] | 1.43 [1.27, 1.70] | 1.46 [1.28, 1.73] | 1.71 [1.47, 1.94] | 1.40 [1.23, 1.59] | 1.44 [1.24, 1.63] |
| lxgw_wenkai | 1.19 [1.06, 1.42] | 1.03 [0.91, 1.16] | 1.06 [0.94, 1.18] | 1.16 [1.02, 1.43] | 1.01 [0.89, 1.15] | 1.04 [0.89, 1.16] |
| noto_serif_sc | 1.72 [1.43, 1.90] | 1.60 [1.33, 1.72] | 1.61 [1.37, 1.79] | 1.72 [1.44, 1.88] | 1.57 [1.33, 1.71] | 1.59 [1.35, 1.85] |
| main four | 1.47 [1.25, 1.71] | 1.32 [1.11, 1.53] | 1.33 [1.12, 1.55] | 1.45 [1.24, 1.71] | 1.29 [1.07, 1.50] | 1.34 [1.10, 1.56] |

#### End counts (target, 15 cm / 7 cm)

| source | head 横 | tail 横 | head 竖 | tail 竖 | tail 撇 | tail 点 | tail 捺 |
|---|---|---|---|---|---|---|---|
| makemeahanzi | 1089 / 1089 | 745 / 745 | 617 / 617 | 488 / 488 | 501 / 501 | 382 / 380 | 83 / 83 |
| ma_shan_zheng | 1040 / 1034 | 718 / 713 | 611 / 611 | 484 / 484 | 495 / 494 | 238 / 208 | 83 / 83 |
| lxgw_wenkai | 1076 / 1076 | 736 / 736 | 611 / 611 | 481 / 481 | 515 / 515 | 375 / 373 | 80 / 80 |
| noto_serif_sc | 1047 / 1047 | 717 / 716 | 607 / 607 | 479 / 479 | 507 / 507 | 357 / 357 | 76 / 76 |
| main four | 4252 / 4246 | 2916 / 2910 | 2446 / 2446 | 1932 / 1932 | 2018 / 2017 | 1352 / 1318 | 322 / 322 |

#### Ends: tail 捺, widest [IQR] / taper median

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| makemeahanzi | 0.90 [0.85, 0.94] / 1.25 | 0.90 [0.84, 0.94] / 1.28 | 0.88 [0.82, 0.91] / 1.34 | 0.90 [0.86, 0.95] / 1.23 | 0.90 [0.84, 0.95] / 1.28 | 0.85 [0.79, 0.90] / 1.40 |
| ma_shan_zheng | 1.28 [1.20, 1.36] / 0.70 | 1.04 [1.02, 1.11] / 0.72 | 1.04 [1.02, 1.10] / 0.77 | 1.29 [1.19, 1.34] / 0.70 | 1.22 [1.15, 1.28] / 0.72 | 1.20 [1.15, 1.26] / 0.80 |
| lxgw_wenkai | 1.14 [1.11, 1.17] / 0.39 | 1.11 [1.08, 1.13] / 0.44 | 1.10 [1.07, 1.13] / 0.49 | 1.16 [1.12, 1.21] / 0.38 | 1.12 [1.09, 1.16] / 0.47 | 1.12 [1.07, 1.15] / 0.61 |
| noto_serif_sc | 1.32 [1.21, 1.44] / 0.70 | 1.16 [1.10, 1.23] / 0.74 | 1.14 [1.10, 1.23] / 0.81 | 1.33 [1.22, 1.46] / 0.70 | 1.15 [1.10, 1.22] / 0.70 | 1.16 [1.07, 1.21] / 0.87 |
| main four | 1.17 [1.05, 1.30] / 0.70 | 1.07 [1.01, 1.14] / 0.73 | 1.07 [0.99, 1.13] / 0.78 | 1.18 [1.05, 1.30] / 0.70 | 1.12 [1.00, 1.20] / 0.72 | 1.11 [0.98, 1.19] / 0.83 |

#### 横折 corners (横→竖(折)): shoulder_before

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 0.08 [0.03, 0.50] (n 18) | | | | | | |
| makemeahanzi | 0.07 [0.04, 0.14] (243) | 0.07 [0.05, 0.10] (243) | 0.07 [0.05, 0.11] (243) | 0.09 [0.06, 0.16] (243) | 0.07 [0.06, 0.10] (243) | 0.07 [0.06, 0.09] (243) |
| ma_shan_zheng | 0.07 [0.04, 0.12] (180) | 0.07 [0.04, 0.12] (180) | 0.06 [0.04, 0.12] (180) | 0.07 [0.04, 0.12] (180) | 0.07 [0.04, 0.11] (180) | 0.06 [0.04, 0.10] (180) |
| lxgw_wenkai | 0.04 [0.03, 0.06] (245) | 0.03 [0.02, 0.05] (245) | 0.03 [0.02, 0.05] (245) | 0.04 [0.03, 0.07] (245) | 0.03 [0.03, 0.05] (245) | 0.03 [0.03, 0.06] (245) |
| noto_serif_sc | 1.20 [1.11, 1.35] (241) | 0.29 [0.14, 0.44] (241) | 0.28 [0.13, 0.44] (241) | 1.17 [1.04, 1.38] (241) | 0.25 [0.15, 0.40] (241) | 0.26 [0.16, 0.41] (241) |
| main four | 0.08 [0.04, 0.88] (909) | 0.07 [0.04, 0.16] (909) | 0.07 [0.04, 0.15] (909) | 0.09 [0.05, 0.84] (909) | 0.08 [0.04, 0.15] (909) | 0.08 [0.04, 0.15] (909) |

#### 横折 corners (横→竖(折)): shoulder_after

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 0.03 [0.00, 0.11] (n 18) | | | | | | |
| makemeahanzi | 0.30 [0.23, 0.38] (243) | 0.23 [0.15, 0.29] (243) | 0.23 [0.16, 0.30] (243) | 0.31 [0.23, 0.38] (243) | 0.21 [0.12, 0.30] (243) | 0.21 [0.10, 0.32] (243) |
| ma_shan_zheng | 0.05 [0.01, 0.16] (180) | 0.03 [-0.02, 0.09] (180) | 0.03 [-0.01, 0.11] (180) | 0.05 [0.01, 0.15] (180) | 0.06 [-0.00, 0.18] (180) | 0.07 [-0.00, 0.16] (180) |
| lxgw_wenkai | 0.08 [0.06, 0.11] (245) | 0.06 [0.02, 0.10] (245) | 0.06 [0.03, 0.10] (245) | 0.08 [0.05, 0.12] (245) | 0.10 [0.06, 0.14] (245) | 0.10 [0.06, 0.15] (245) |
| noto_serif_sc | 0.61 [0.55, 0.66] (241) | 0.07 [0.03, 0.10] (241) | 0.07 [0.03, 0.10] (241) | 0.60 [0.53, 0.67] (241) | 0.11 [0.06, 0.16] (241) | 0.11 [0.06, 0.16] (241) |
| main four | 0.24 [0.08, 0.53] (909) | 0.08 [0.03, 0.16] (909) | 0.08 [0.03, 0.17] (909) | 0.24 [0.08, 0.52] (909) | 0.12 [0.06, 0.20] (909) | 0.11 [0.06, 0.20] (909) |

#### 横折 corners (横→竖(折)): mitre_inset

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 0.58 [0.24, 0.82] (n 18) | | | | | | |
| makemeahanzi | 1.11 [0.83, 1.41] (243) | 1.18 [0.92, 1.62] (243) | 1.18 [0.90, 1.62] (243) | 1.08 [0.80, 1.39] (243) | 1.04 [0.78, 1.49] (243) | 1.11 [0.74, 1.66] (243) |
| ma_shan_zheng | 0.79 [0.55, 1.12] (180) | 0.90 [0.68, 1.23] (180) | 0.88 [0.66, 1.20] (180) | 0.77 [0.54, 1.11] (180) | 0.79 [0.58, 1.07] (180) | 0.79 [0.56, 1.11] (180) |
| lxgw_wenkai | 0.29 [0.25, 0.34] (245) | 0.43 [0.35, 0.49] (245) | 0.43 [0.35, 0.50] (245) | 0.29 [0.22, 0.34] (245) | 0.38 [0.30, 0.45] (245) | 0.39 [0.30, 0.45] (245) |
| noto_serif_sc | -0.26 [-0.32, -0.21] (241) | 0.22 [0.10, 0.34] (241) | 0.23 [0.11, 0.32] (241) | -0.27 [-0.33, -0.20] (241) | 0.16 [0.03, 0.28] (241) | 0.15 [0.02, 0.27] (241) |
| main four | 0.35 [-0.07, 0.93] (909) | 0.52 [0.32, 1.03] (909) | 0.51 [0.32, 1.03] (909) | 0.35 [-0.07, 0.91] (909) | 0.46 [0.27, 0.88] (909) | 0.46 [0.26, 0.88] (909) |

#### All 折 corners: mitre_inset (n)

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| makemeahanzi | 1.01 [0.75, 1.41] (309) | 1.23 [0.90, 1.74] (309) | 1.26 [0.90, 1.71] (309) | 0.99 [0.73, 1.38] (309) | 1.05 [0.78, 1.65] (309) | 1.14 [0.74, 1.82] (309) |
| ma_shan_zheng | 0.77 [0.48, 1.21] (238) | 0.91 [0.65, 1.39] (238) | 0.92 [0.64, 1.38] (238) | 0.76 [0.48, 1.15] (238) | 0.81 [0.51, 1.22] (238) | 0.80 [0.54, 1.22] (238) |
| lxgw_wenkai | 0.29 [0.21, 0.35] (308) | 0.44 [0.35, 0.54] (308) | 0.45 [0.36, 0.53] (308) | 0.28 [0.20, 0.35] (308) | 0.40 [0.31, 0.50] (308) | 0.40 [0.30, 0.49] (308) |
| noto_serif_sc | -0.25 [-0.30, -0.11] (310) | 0.28 [0.14, 0.47] (310) | 0.27 [0.14, 0.46] (310) | -0.25 [-0.32, -0.11] (310) | 0.20 [0.05, 0.40] (310) | 0.19 [0.06, 0.38] (310) |
| main four | 0.39 [-0.06, 0.98] (1165) | 0.62 [0.34, 1.21] (1165) | 0.62 [0.34, 1.20] (1165) | 0.38 [-0.07, 0.95] (1165) | 0.54 [0.29, 1.05] (1165) | 0.53 [0.28, 1.09] (1165) |

#### Hooks, all kinds: angle_deg

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 62.52 [51.02, 69.33] (n 15) | | | | | | |
| makemeahanzi | 68.07 [63.00, 76.60] (211) | 68.07 [63.00, 76.60] (211) | 68.07 [63.00, 76.60] (211) | 68.07 [63.02, 76.63] (211) | 68.07 [63.02, 76.63] (211) | 68.07 [63.02, 76.63] (211) |
| ma_shan_zheng | 66.00 [56.35, 76.70] (205) | 66.00 [56.35, 76.70] (205) | 66.00 [56.35, 76.70] (205) | 66.05 [56.38, 76.80] (205) | 66.05 [56.38, 76.80] (205) | 66.05 [56.38, 76.80] (205) |
| lxgw_wenkai | 59.03 [52.76, 65.80] (191) | 59.03 [52.76, 65.80] (191) | 59.03 [52.76, 65.80] (191) | 59.03 [52.80, 65.87] (191) | 59.03 [52.80, 65.87] (191) | 59.03 [52.80, 65.87] (191) |
| noto_serif_sc | 79.66 [75.14, 91.40] (186) | 79.64 [75.04, 91.28] (187) | 79.64 [75.04, 91.28] (187) | 79.66 [75.21, 91.46] (186) | 79.65 [75.14, 91.32] (187) | 79.65 [75.14, 91.32] (187) |
| main four | 68.07 [58.21, 79.39] (793) | 68.06 [58.19, 79.39] (794) | 68.06 [58.19, 79.39] (794) | 68.07 [58.34, 79.41] (793) | 68.06 [58.32, 79.40] (794) | 68.06 [58.32, 79.40] (794) |

#### Hooks, all kinds: bend_ratio

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 1.13 [1.04, 1.20] (n 15) | | | | | | |
| makemeahanzi | 1.53 [1.42, 1.65] | 1.34 [1.27, 1.45] | 1.35 [1.27, 1.46] | 1.52 [1.41, 1.67] | 1.34 [1.28, 1.44] | 1.35 [1.27, 1.43] |
| ma_shan_zheng | 1.29 [1.14, 1.47] | 1.16 [1.07, 1.31] | 1.16 [1.07, 1.29] | 1.30 [1.14, 1.48] | 1.21 [1.11, 1.37] | 1.21 [1.11, 1.37] |
| lxgw_wenkai | 1.30 [1.20, 1.34] | 1.18 [1.12, 1.25] | 1.18 [1.12, 1.25] | 1.30 [1.21, 1.37] | 1.25 [1.17, 1.32] | 1.24 [1.16, 1.32] |
| noto_serif_sc | 1.21 [1.15, 1.26] | 1.15 [1.09, 1.22] | 1.15 [1.09, 1.22] | 1.23 [1.16, 1.27] | 1.18 [1.11, 1.25] | 1.18 [1.11, 1.25] |
| main four | 1.31 [1.19, 1.47] | 1.21 [1.12, 1.33] | 1.21 [1.12, 1.32] | 1.32 [1.20, 1.47] | 1.25 [1.16, 1.34] | 1.25 [1.15, 1.34] |

#### Hooks, all kinds: tip_taper

| source | target 15 cm | none 15 cm | ends 15 cm | target 7 cm | none 7 cm | ends 7 cm |
|---|---|---|---|---|---|---|
| BCSS 0.94 [0.88, 1.15] (n 15) | | | | | | |
| makemeahanzi | 1.21 [1.06, 1.35] | 1.20 [1.05, 1.38] | 1.34 [1.18, 1.52] | 1.19 [1.04, 1.35] | 1.10 [0.97, 1.31] | 1.32 [1.17, 1.47] |
| ma_shan_zheng | 0.92 [0.65, 1.12] | 0.85 [0.56, 1.07] | 1.03 [0.73, 1.31] | 0.90 [0.63, 1.12] | 0.76 [0.58, 1.00] | 1.02 [0.74, 1.28] |
| lxgw_wenkai | 1.57 [1.41, 1.73] | 1.16 [0.89, 1.46] | 1.58 [1.25, 1.95] | 1.56 [1.37, 1.71] | 1.19 [0.97, 1.41] | 1.66 [1.38, 1.97] |
| noto_serif_sc | 1.59 [1.36, 1.85] | 1.50 [1.21, 1.84] | 1.72 [1.44, 2.04] | 1.58 [1.35, 1.83] | 1.42 [1.15, 1.74] | 1.72 [1.43, 2.04] |
| main four | 1.31 [1.01, 1.59] | 1.16 [0.87, 1.47] | 1.39 [1.11, 1.75] | 1.31 [1.00, 1.58] | 1.11 [0.86, 1.39] | 1.40 [1.14, 1.76] |

#### Hooks by kind (target 15 cm): n: bend_ratio / tip_taper medians

| source | 卧→钩(上) | 弯(下)→钩(左上) | 弯(右)→钩(上) | 弯(耳)→钩(左上) | 斜→钩(上) | 横→钩(左下) | 竖(折)→钩(左上) | 竖→钩(左上) |
|---|---|---|---|---|---|---|---|---|
| makemeahanzi | 8: 1.60 / 1.45 | 7: 1.57 / 1.03 | 17: 1.51 / 1.43 | 10: 1.63 / 1.43 | 12: 1.54 / 1.41 | 26: 2.04 / 0.81 | 71: 1.41 / 1.16 | 60: 1.61 / 1.25 |
| ma_shan_zheng | 8: 1.34 / 1.62 | 7: 1.22 / 0.88 | 17: 1.12 / 1.00 | 9: 1.38 / 0.62 | 12: 1.25 / 1.15 | 26: 2.20 / 0.81 | 66: 1.13 / 0.71 | 60: 1.41 / 1.01 |
| lxgw_wenkai | 6: 1.36 / 1.64 | 7: 1.23 / 1.58 | 17: 1.11 / 1.92 | 9: 1.29 / 1.38 | 12: 1.09 / 2.20 | 8: 1.54 / 0.75 | 72: 1.27 / 1.52 | 60: 1.33 / 1.55 |
| noto_serif_sc | 3: 1.29 / 1.87 | 7: 1.14 / 1.59 | 15: 1.23 / 2.21 | 5: 1.17 / 1.21 | 15: 1.25 / 1.97 | 12: 2.64 / 0.55 | 70: 1.17 / 1.56 | 59: 1.23 / 1.51 |
| main four | 25: 1.40 / 1.56 | 28: 1.23 / 1.19 | 66: 1.20 / 1.64 | 33: 1.32 / 1.22 | 51: 1.26 / 1.76 | 72: 2.10 / 0.80 | 279: 1.26 / 1.24 | 239: 1.36 / 1.37 |

### Observed in the overlays

`report_stroke_shapes.py overlays` for 永口心我九司 (`runs/brush/model_eval/phase2/overlays/`): per source at 15 cm,
and LXGW WenKai at 7 cm, about 140 ends, 12 corners and 18 hooks per sheet set (target, `none`, `ends`). Inspected:
every corner and hook sheet except Ma Shan Zheng's 7 cm (not rendered), and the ends sheets of Make Me a Hanzi and
LXGW WenKai.
- Tips sit at the outermost ink along the end direction, the widest chord across the stroke, and the taper end where
  the chord reaches 0.8 W, for heads, blunt tails, 撇 tips and 点.
- A registered median whose end folds back into the stroke (LXGW WenKai 永 stroke 3, 12 px) made the chord normals
  run along the stroke (widest 3.8); with the fold-back cut (`median_trim`) the widest chord is 1.42 W.
- The 撇 head of 永 in Make Me a Hanzi, whose own outline is a broad triangle, reads widest 2.1–2.2 in the target
  and both inks.
- Noto Serif SC 横折: the Song corner triangle above the 竖 gives shoulders before of 1.1–1.5 W_A and mitre insets of
  −0.40 to −0.06 in the target; the ink keeps a smaller knob (shoulder 0.1–0.8 W_A, inset −0.04 to 0.24).
- LXGW WenKai 横折: square target corners (inset 0.27–0.36) come out rounder in the ink (0.39–0.43 at 15 cm,
  0.33–0.39 at 7 cm).
- Make Me a Hanzi 横折: the 竖(折) leans inward, so its outer edge line meets the 横's far above the corner, and the
  inset reads 0.8–1.7 W while the corner is a rounded bump; Ma Shan Zheng's insets range from 0 to 1.1 with the
  corner's shape.
- Hooks: the inscribed disc sits in the bend for every hook kind. The ink's bend disc is smaller than the target's
  (Make Me a Hanzi 1.42–1.69 against 1.19–1.48 on these characters). LXGW WenKai and Noto Serif SC hooks taper over
  1.0–2.6 W.

## Shape score

`draw_metrics/stroke_shape_score.py` scores the measured ends, 折 corners and hooks of a glyph's ink by where each
feature falls in the distribution of the same part category in the BCSS brush-written 楷书 samples
(`draw_metrics/bcss_shape_reference.py`). IoU against a Kai outline rewards the outline's own end and corner shapes;
the score rewards the shapes of brush-written ends (a 横 head pressed below its body, a 竖 head sticking out to the
left, thin long 撇 tails, corners without shoulders, hooks whose bend does not swell), whatever the target outline
does there.

### Interface

```python
# draw_metrics/stroke_shape_score.py
FeatureReference(feature, n, median, low, high)   # feature: attribute of EndShape / CornerShape / HookShape;
                                                  # .of(feature, values) median and quartiles of the finite values
EndCategory(name, end, kinds, theta_deg, features)  # end "head" / "tail", limb kinds, inclusive outward-angle range
JointCategory(name, kinds, features)                # corner or hook: (limb before, limb after) kinds
PartSample(category, shape)                         # one reference part
ShapeReference(name, ends, corners, hooks)
    .end_category(shape) / .corner_category(shape) / .hook_category(shape) -> category | None
    .category(name) -> EndCategory | JointCategory
    .fitted(samples: list[PartSample], name) -> ShapeReference  # same categories, statistics from the samples
class MissingParts(Enum): ZERO, EXCLUDED
class StrokeShapeScorer:
    def __init__(self, reference: ShapeReference, missing: MissingParts) -> None: ...
    @staticmethod
    def feature(reference: FeatureReference, value: float) -> FeatureScore: ...
    def part(self, part: str, category: EndCategory | JointCategory,
             shape: EndShape | CornerShape | HookShape) -> PartScore: ...
    def stroke(self, stroke: int, ink: StrokeShape | None, expected: StrokeShape | None,
               in_range: bool) -> StrokeShapeScore: ...
    @staticmethod
    def glyph(strokes: tuple[StrokeShapeScore, ...]) -> GlyphShapeScore: ...
FeatureScore(feature, value, median, low, high, z, score)
PartScore(part, category, status, reason, score, features)   # status "scored" | "missing"
UnscoredPart(part, label, reason)
StrokeShapeScore(stroke, score, parts, unscored)
GlyphShapeScore(score, parts, missing, unscored, strokes)     # .to_record() on each: JSON-ready, NaN as None

# draw_metrics/bcss_shape_reference.py
BCSS_REFERENCE: ShapeReference

# draw_metrics/glyph_stroke_shapes.py
class GlyphStrokeShapes:
    def __init__(self, raster: PaperRaster, origin_xy: np.ndarray, types: StrokeTypeTable) -> None: ...
    def inputs(self, glyph: Glyph, placement: GlyphPlacement) -> GlyphStrokeInputs: ...  # crop, medians, w, segments
    @staticmethod
    def measure(inputs: GlyphStrokeInputs, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                ink: np.ndarray | None) -> tuple[MeasuredStrokeShape, ...]: ...  # ink None: the target outlines

# draw_metrics/shape_score_table.py
class ShapeScoreTable:
    @staticmethod
    def markdown(title: str, notes: list[str], score: GlyphShapeScore, target: GlyphShapeScore | None) -> str: ...
```

`GlyphStrokeShapes` holds the per-stroke inputs of section Glyph outlines and ideal-tracking ink (median on the raster,
w, segmentation, crop of 0.15 em around the em box, `own_stroke_ink` for ink); `report_stroke_shapes.py glyphs` and
`program_glyphs.py` both measure through it. The score types and `BCSS_REFERENCE` are exported from `draw_metrics`.

### Definition

Feature score. For a feature value x of a part in category c, with the BCSS median m and quartiles q1 ≤ m ≤ q3 of that
feature in c:

- z = (x − m) / max(q3 − m, 0.02) for x ≥ m, z = (x − m) / max(m − q1, 0.02) for x < m (± 1 at the quartiles; the
  0.02 floor only guards a zero spread);
- s = erfc(Q75 |z| / √2) = 2 (1 − Φ(Q75 |z|)), Q75 = Φ⁻¹(0.75) = 0.6745: the two-sided tail probability of x under the
  split normal distribution with that median and those quartiles. s = 1 at the median, 0.5 at a quartile, 0.18 at
  twice the quartile's distance, 0.04 at three times. A value drawn from that distribution scores 0.5 on average.

Part score: the mean of the scores of its features with a finite value (an overhang along the other axis, a taper not
reached in its window and NaN reference values are left out); a part with no finite feature is unscored. Stroke
score: the mean of its counted parts. Glyph score: the mean over every counted part of the glyph, so each end, corner
and hook weighs the same.

Parts. The parts of a stroke are listed by its target outline: the outline and the ink are measured with the same
median, w and segmentation, so a part the outline measures is skipped on the ink only for a reason of the ink (no ink
on the end limb, fewer inked chords than needed, no ink at the corner or bend). Such a part is missing: it scores 0 and
counts (`MissingParts.ZERO`, the default), or is listed as unscored (`MissingParts.EXCLUDED`). A part measured on the
ink but not on the outline is unscored ("ink only"); so is every part of a stroke with a limb out of its direction
range, and every part without a category. Without a target (scoring an outline or a BCSS image), the parts are the
measured ones.

Categories and features (`BCSS_REFERENCE`; θ the outward math angle of the end, −`EndShape.direction_deg`, 0 right,
90 up, inclusive, as the BCSS end classes):

| Category | Glyph parts | θ range | n | Features: median [interquartile range] |
|---|---|---|---|---|
| 横 head | head of a 横 | \|θ\| ≥ 155° | 152 | widest 1.04 [0.92, 1.17], taper 0.67 [0.45, 0.96], overhang above −0.04 [−0.26, 0.40], below 0.38 [0.14, 0.88] |
| 横 tail | tail of a 横 or 横(折) | −15° to 30° | 105 | widest 1.24 [1.10, 1.44], taper 0.24 [0.16, 0.46], above 0.30 [−0.01, 0.64], below 0.22 [−0.02, 0.71] |
| 竖 head | head of a 竖 | 65° to 115° | 43 | widest 1.03 [0.94, 1.16], taper 0.70 [0.45, 0.94], left 0.76 [0.26, 1.14], right 0.14 [−0.12, 0.68] |
| 竖 tail | tail of a 竖 or 竖(折) | −115° to −65° | 45 | widest 1.16 [1.06, 1.36], taper 0.29 [0.19, 0.42], left 0.18 [0.05, 0.86], right 0.01 [−0.12, 0.22] |
| 撇 tail | tail of a 撇 | −155° to −115° | 51 | widest 0.69 [0.62, 0.74], taper 1.90 [1.65, 2.21] |
| down-right | tail of a 点 | −60° to −15° | 53 (37) | widest 1.52 [1.31, 1.78], taper 0.26 [0.14, 0.38], above −0.38 [−0.79, −0.24], below 1.32 [0.95, 1.60] (37 horizontal-ish) |
| 横折 corner | 横 → 竖(折) | — | 18 | shoulder before 0.08 [0.03, 0.50], after 0.03 [0.00, 0.11], mitre inset 0.58 [0.24, 0.82] |
| hook | 竖, 竖(折), 弯(下) → 钩(左上); 斜, 卧 → 钩(上) | — | 15 | bend ratio 1.13 [1.04, 1.20], tip taper 0.94 [0.88, 1.15] |

Values in W of the same mask, tapers from the tip (the BCSS sample images table above, rounded here; the module holds
4 decimals). Not scored: the hook angle (it depends only on the median, which the ink shares with its target), the
撇 tail overhang (14 horizontal-ish BCSS ends), 横 → 钩(左下) and 弯(右) → 钩(上) hooks (the BCSS hooks are branches
whose body runs down into the bend, −150° ≤ θ_f ≤ −20°), 弯(耳) hooks, other 折 corners, and every end kind without a
BCSS class: heads of 撇, 点, 提 and 捺, tails of 捺 and 提. 捺 tails, where 铺毫 shows, therefore have no score.

Caveats of the reference:
- the BCSS ends were separated geometrically, so about 10–25 % of the heads are misassigned, and the images mix
  writers and brush sizes: the quartiles are wider than one writer's, and the score is lenient;
- a BCSS image is one mask for the whole character, so crossing strokes widen its chords; the ink's strokes are
  attributed with `own_stroke_ink`;
- the BCSS images have 400 px per em, the ink at 7 cm 280: pointed tapers read slightly shorter on the coarser raster
  (Synthetic check);
- the 撇 tail class requires a taper of at least 1.5 W, which cuts its distribution below;
- corners (n 18) and hooks (n 15) rest on few samples.

### Calibration

#### BCSS samples

`report_stroke_shapes.py bcss --scores` (12 s, one process): the 482 parts of the eight categories in the 100 images,
scored against `BCSS_REFERENCE` (plain) and against the reference refitted without the image they belong to
(leave-one-out). `BCSS_REFERENCE` differs from the reference fitted on the same samples by at most 4.9e-5 (rounding),
with equal counts.

| Scored | Image score median [IQR] | Image score mean | Part score median [IQR] | Part score mean |
|---|---|---|---|---|
| plain | 0.50 [0.41, 0.55] | 0.478 | 0.49 [0.34, 0.64] | 0.487 |
| leave-one-out | 0.49 [0.40, 0.54] | 0.467 | 0.49 [0.32, 0.64] | 0.476 |

Mean part score per category, plain / leave-one-out: 横 head 0.49 / 0.49, 横 tail 0.48 / 0.48, 竖 head 0.50 / 0.48,
竖 tail 0.47 / 0.46, 撇 tail 0.51 / 0.50, down-right 0.48 / 0.47, 横折 corner 0.47 / 0.44, hook 0.46 / 0.42; every
feature 0.42–0.52 plain. The samples sit at the middle, as a split normal fitted to their quartiles predicts (0.5);
leaving an image out lowers its score by 0.011 on average, most for the corners and hooks (few samples).

#### Glyph outlines

`report_stroke_shapes.py glyphs --scores` on the 300 characters of the section above, target outlines only, each glyph
on its own measured parts (16 processes, 36 s). Glyph score median [IQR] / mean, counted / unscored parts:

| Source | 7 cm | 15 cm | Parts counted / unscored (15 cm) |
|---|---|---|---|
| makemeahanzi | 0.52 [0.48, 0.55] / 0.516 | 0.52 [0.48, 0.56] / 0.522 | 4,253 / 1,721 |
| ma_shan_zheng | 0.44 [0.40, 0.49] / 0.439 | 0.44 [0.39, 0.48] / 0.436 | 3,913 / 1,611 |
| lxgw_wenkai | 0.54 [0.49, 0.57] / 0.530 | 0.54 [0.50, 0.58] / 0.539 | 4,165 / 1,758 |
| noto_serif_sc | 0.41 [0.38, 0.45] / 0.418 | 0.41 [0.38, 0.45] / 0.417 | 3,853 / 2,009 |
| main four | 0.48 [0.42, 0.53] / 0.476 | 0.48 [0.42, 0.54] / 0.479 | 16,184 / 7,099 |

Unscored parts of the main four at 15 cm: 5,907 without a category (heads of 撇 1,971, of 点 1,336, tails of 提 488,
...), 946 ends of a scored kind whose direction lies outside the category's range, 246 parts of strokes out of range.

Mean part score per category at 15 cm (7 cm within 0.04 except makemeahanzi 撇 tails 0.42 against 0.49 and 横折
corners 0.42 against 0.38):

| Category | makemeahanzi | ma_shan_zheng | lxgw_wenkai | noto_serif_sc | main four |
|---|---|---|---|---|---|
| 横 head | 0.59 | 0.43 | 0.56 | 0.47 | 0.51 |
| 横 tail | 0.53 | 0.53 | 0.61 | 0.34 | 0.51 |
| 竖 head | 0.49 | 0.46 | 0.57 | 0.48 | 0.50 |
| 竖 tail | 0.44 | 0.43 | 0.56 | 0.49 | 0.48 |
| 撇 tail | 0.49 | 0.30 | 0.43 | 0.38 | 0.40 |
| down-right | 0.68 | 0.41 | 0.44 | 0.43 | 0.51 |
| 横折 corner | 0.38 | 0.54 | 0.61 | 0.07 | 0.39 |
| hook | 0.22 | 0.31 | 0.16 | 0.29 | 0.24 |

- The two Kai sources score 0.52–0.54 (median per glyph), at or slightly above the BCSS images themselves (median
  0.50, mean 0.48): their parts sit nearer the BCSS medians on many features than a single brush-written sample does.
  The score measures closeness to the typical brush-written part, not brush-likeness as such: a clean Kai outline
  scores as high as brush ink. The Song face (Noto Serif SC)
  scores lowest (0.41), through its 横 tail blobs (widest 1.65), 横折 knobs (shoulders 1.20 / 0.61) and flat heads.
- Every source scores low on hooks (0.16–0.31): their bends swell (bend ratio 1.21–1.48 against 1.13) and their tips
  taper longer (Make Me a Hanzi 1.21, LXGW WenKai 1.57, Noto Serif SC 1.59 against 0.94).
- Make Me a Hanzi, the target of the agent rounds, departs most at the 竖 head (widest 1.41 against 1.03, feature score
  0.10), the hook bend (1.48, 0.02), the 横折 shoulder after the turn (0.30 against 0.03, 0.10) and the 横 / 竖 tail
  tapers (0.53 / 0.50 against 0.24 / 0.29, 0.39 / 0.30); its 横 head press below the body is half the BCSS one (0.18
  against 0.38).

#### Arm ink of the agent rounds

`program_glyphs.py process` on the stored arm episodes of the agent rounds (`docs/ur3_brush.md` → Agent rounds with
stroke programs, P0–P3: `prog3_r{0,1,2,3}`; Agent rounds with process diagnostics and variants, V0–V3:
`var2_r{0,1,2,3}`): 永我心天风大, `makemeahanzi`, 7 cm; 29 counted parts per round (no part missing on the ink), 2.4 s
per file of six episodes. Target: the Make Me a Hanzi outline scored on its own parts. Means over the six characters:

| Round | Arm IoU | Glyph shape score | 横 head (7) | 横 tail (4) | 竖 head (1) | 撇 tail (6) | down-right (5) | 横折 corner (1) | hook (5) |
|---|---|---|---|---|---|---|---|---|---|
| target | 1 | 0.528 | 0.65 | 0.51 | 0.70 | 0.62 | 0.61 | 0.47 | 0.11 |
| P0 (export) | 0.846 | 0.460 | 0.51 | 0.40 | 0.42 | 0.54 | 0.60 | 0.53 | 0.05 |
| P1 | 0.905 | 0.540 | 0.60 | 0.41 | 0.49 | 0.72 | 0.67 | 0.49 | 0.07 |
| P2 | 0.920 | 0.500 | 0.57 | 0.42 | 0.39 | 0.63 | 0.67 | 0.50 | 0.02 |
| P3 = V0 | 0.930 | 0.515 | 0.57 | 0.43 | 0.37 | 0.70 | 0.67 | 0.50 | 0.03 |
| V1 | 0.938 | 0.502 | 0.55 | 0.43 | 0.37 | 0.63 | 0.68 | 0.49 | 0.03 |
| V2 | 0.947 | 0.499 | 0.55 | 0.45 | 0.37 | 0.60 | 0.67 | 0.52 | 0.05 |
| V3 (best) | 0.951 | 0.509 | 0.56 | 0.44 | 0.37 | 0.62 | 0.67 | 0.52 | 0.12 |

Per character, arm IoU / shape score (target score in the first row):

| Round | 永 | 我 | 心 | 天 | 风 | 大 |
|---|---|---|---|---|---|---|
| target | 0.514 | 0.549 | 0.555 | 0.582 | 0.365 | 0.602 |
| P0 | 0.807 / 0.332 | 0.840 / 0.435 | 0.809 / 0.535 | 0.881 / 0.502 | 0.845 / 0.368 | 0.894 / 0.588 |
| P1 | 0.862 / 0.494 | 0.886 / 0.443 | 0.900 / 0.650 | 0.940 / 0.552 | 0.905 / 0.454 | 0.937 / 0.645 |
| P3 | 0.893 / 0.441 | 0.914 / 0.447 | 0.935 / 0.574 | 0.954 / 0.581 | 0.934 / 0.408 | 0.950 / 0.638 |
| V3 | 0.931 / 0.449 | 0.936 / 0.509 | 0.951 / 0.579 | 0.967 / 0.555 | 0.955 / 0.337 | 0.965 / 0.625 |

Mean feature score (median value) where the target or the ink is far from BCSS, target / P0 / V3:

| Category, feature | BCSS median | Target | P0 | V3 |
|---|---|---|---|---|
| 横 head, overhang below | 0.38 | 0.54 (0.13) | 0.37 (0.05) | 0.38 (0.03) |
| 横 head, taper | 0.67 | 0.61 (0.67) | 0.38 (0.91) | 0.44 (0.73) |
| 横 tail, taper | 0.24 | 0.32 (0.58) | 0.17 (0.73) | 0.28 (0.57) |
| 竖 head, widest | 1.03 | 0.07 (1.36) | 0.13 (1.31) | 0.05 (1.38) |
| 竖 head, overhang left | 0.76 | 0.95 (0.72) | 0.71 (0.97) | 0.51 (1.13) |
| 撇 tail, taper | 1.90 | 0.68 (1.89) | 0.45 (2.22) | 0.66 (1.85) |
| 横折 corner, shoulder after | 0.03 | 0.01 (0.32) | 0.31 (0.15) | 0.07 (0.25) |
| hook, bend ratio | 1.13 | 0.00 (1.47) | 0.03 (1.44) | 0.00 (1.44) |
| hook, tip taper | 0.94 | 0.21 (1.62) | 0.07 (1.61) | 0.23 (1.62) |

#### IoU against the shape score

- Over the rounds the arm IoU rises from 0.846 to 0.951 while the shape score rises once, from 0.460 (P0) to 0.540
  (P1), and stays at 0.50–0.52 after it, below the target's 0.528. The ink of the first round moved its ends towards
  the target's; the later IoU gains (station widths and offsets along the bodies) do not touch the measured parts,
  and where they move a part towards the outline they move it towards the outline's departures from BCSS.
- Stroke level, the 160 stroke-rounds with a score (Spearman): stroke score against missing + excess pixels
  ρ = −0.44 (p 4.5e-9); head part score against head disc IoU ρ = +0.03 (p 0.81), tail part score against tail disc
  IoU ρ = +0.05 (p 0.58). The parts' shape is a measure apart from the end discs.
- P0 → V3 per stroke (20 strokes with a score): 10 better in both (pixels −65 to −508, score +0.05 to +0.33, largest
  永 3 横撇 0.34 → 0.67), 9 better in pixels with the score within ±0.05 (the hooks 心 2, 我 5, 永 2, 风 2 at
  0.01–0.29), and one conflict: 风 3 (撇), −187 px while its score falls 0.81 → 0.42 as its tail follows the target's
  blunter 撇 tail (widest 0.67 → 0.75, taper 1.79 → 1.63; target 0.76 / 1.52, BCSS 0.69 / 1.90).
- Levers of the variant runs (each variant against its parent on the strokes it edits, as in `docs/ur3_brush.md` →
  Agent rounds with process diagnostics and variants; 221 stroke comparisons with a score; better / worse at
  ±0.05 score and ±5 px; strokes with an identical program in variant and parent differ by at most 0.066, 90th
  percentile 0):

| Round | Variant | Lever | Strokes | Δpx median | Δ stroke score median [min, max] | Score better / worse | Pixels better / worse | Agree / conflict | Δ glyph IoU mean | Δ glyph score mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | stations and position fixes | 20 | −16 | 0.00 [−0.17, +0.14] | 2 / 2 | 13 / 3 | 1 / 2 | +0.0054 | −0.003 |
| 1 | b | 出锋 (lift while moving) | 11 | +12 | 0.00 [−0.44, +0.14] | 2 / 4 | 0 / 10 | 4 / 2 | −0.0036 | −0.035 |
| 1 | c | 逆锋 back-move 3 rows | 11 | +2 | 0.00 [−0.08, +0.01] | 0 / 1 | 3 / 5 | 0 / 1 | −0.0008 | −0.017 |
| 1 | d | arc margin 0.3 mm | 20 | +2 | 0.00 [−0.10, +0.03] | 0 / 1 | 5 / 3 | 1 / 0 | +0.0004 | −0.008 |
| 1 | e | depth lead 1.4 rows | 6 | +72 | −0.04 [−0.24, +0.05] | 0 / 2 | 0 / 6 | 2 / 0 | −0.0456 | −0.063 |
| 2 | a | stations and position fixes | 17 | −13 | 0.00 [−0.08, +0.09] | 2 / 1 | 11 / 0 | 1 / 0 | +0.0058 | +0.007 |
| 2 | b | end hold 4 → 2 rows | 20 | −3 | 0.00 [−0.12, +0.03] | 0 / 3 | 5 / 0 | 0 / 2 | +0.0013 | −0.009 |
| 2 | c | head press hold → 0 rows | 9 | −1 | 0.00 [−0.01, +0.02] | 0 / 0 | 0 / 1 | 0 / 0 | 0.0000 | 0.000 |
| 2 | d | speed 3 mm per row | 16 | +11 | +0.01 [−0.37, +0.18] | 2 / 3 | 0 / 12 | 3 / 1 | −0.0064 | −0.013 |
| 2 | e | lean 8° on 撇 / 捺 bodies | 7 | +108 | −0.06 [−0.16, +0.14] | 2 / 4 | 1 / 5 | 3 / 2 | −0.0221 | −0.012 |
| 2 | f | air twist (first form) | 16 | 0 | 0.00 [−0.03, +0.03] | 0 / 0 | 3 / 3 | 0 / 0 | −0.0018 | 0.000 |
| 2 | g | arc margin 0.6 mm | 5 | −4 | 0.00 [0.00, +0.11] | 1 / 0 | 2 / 2 | 0 / 1 | +0.0011 | +0.018 |
| 3 | a | stations, fixes, end hold 4 → 2 | 19 | −8 | 0.00 [−0.08, +0.11] | 2 / 1 | 12 / 1 | 2 / 0 | +0.0031 | +0.005 |
| 3 | b | end hold 2 → 0 rows | 18 | +4 | 0.00 [−0.34, +0.09] | 3 / 6 | 1 / 8 | 6 / 1 | −0.0019 | −0.037 |
| 3 | c | air twist, swing direction kept | 20 | 0 | 0.00 [−0.01, +0.05] | 1 / 0 | 1 / 3 | 0 / 1 | −0.0006 | +0.008 |
| 3 | d | arc margin 1.0 / 0.6 / 0.3 mm | 6 | +4 | 0.00 [−0.02, +0.05] | 0 / 0 | 2 / 2 | 0 / 0 | −0.0004 | +0.003 |

  The score moves (by 0.05 or more) on 45 of the 221 comparisons; of the 36 where the pixels move too, 23 agree and
  13 conflict. Agreement: the depth lead, the removed end hold (2 → 0) and the speed-up worsen both; the station
  corrections mostly leave the score unchanged. The conflicts lie where the Make Me a Hanzi outline departs from BCSS:
  - 撇 tails (7: 永 3 in rounds 1a, 1b, 3b; 风 1 and 风 3 in 2b; 风 3 in 2d, 2e): the outline's 撇 tails are blunter
    and shorter than the BCSS ones (风 3: widest 0.76, taper 1.52 against 0.69, 1.90), and the ink's lie on either
    side of the BCSS medians. A change towards the outline gains pixels and loses score (a longer end hold, 2 rows
    against 4: 风 1, 风 3 −0.12 and −0.07 with 5–7 px fewer); a change from a thinner, longer tail to the BCSS
    medians gains score and loses pixels (出锋 on 永 3: widest 0.62 → 0.69, taper 2.08 → 1.81, +0.14 with 15 px
    more);
  - hook tips (2: 我 3 in 1a, 1b): a shorter tip taper (1.44 → 1.30 → 1.07, BCSS 0.94) raises the score with more
    pixels off the outline, whose tip tapers over 1.62;
  - 横 heads (4: 天 1 in 1c, 永 2 in 2e and 2g, 风 2 in 3c): the press below the head shrinks towards the BCSS 0.38
    (永 2: 0.85 → 0.44 when its corner lean is removed, 0.85 → 0.50 with the arc margin; 风 2 0.84 → 0.67) with more
    pixels; the longer 逆锋 back-move of 天 1 lengthens the head taper 0.68 → 1.11 (BCSS 0.67) with fewer.

## Commands

From the repository root (a worktree needs `PYTHONPATH=<worktree>`), CPU only:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py synthetic
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py bcss --images <BCSS clone>/instances \
    --corner-exclude 002079.png,12.png,006440.png,004783.png,27.png,008301.png,008317.png,008349.png,008357.png,008373.png,008981.png,008989.png,40.png,006916.png:6 \
    --out runs/brush/model_eval/phase2/bcss.json --gallery <directory outside the repository>
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py glyphs \
    --chars runs/brush/technique_eval/phase5/chars300_seed0.txt --cache-dir data/generated/ur3/phase5_glyph_cache \
    --dirs runs/brush/technique_eval/phase5/ideal/*/ --workers 16 --out-dir runs/brush/model_eval/phase2 \
    --bcss runs/brush/model_eval/phase2/bcss.json
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py overlays --chars 永口心我九司 \
    --fonts lxgw_wenkai --size 0.15 --dirs runs/brush/technique_eval/phase5/ideal/{none,ends}_15_lxgw_wenkai \
    --cache-dir data/generated/ur3/phase5_glyph_cache --out-dir runs/brush/model_eval/phase2/overlays
# shape score: the BCSS samples (plain and leave-one-out) and the target outlines
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py bcss --images <BCSS clone>/instances \
    --corner-exclude <as above> --scores runs/brush/shape_score/bcss_scores.json
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py glyphs \
    --chars runs/brush/technique_eval/phase5/chars300_seed0.txt --cache-dir data/generated/ur3/phase5_glyph_cache \
    --workers 16 --out-dir runs/brush/shape_score/fonts --scores runs/brush/shape_score/fonts/scores.json
# shape score of stored arm episodes (one call per file)
PYTHONPATH=. .venv/bin/python scripts/program_glyphs.py process --brush configs/brush_dragged.json \
    --cache-dir data/generated/ur3/phase5_glyph_cache --out-dir runs/brush/shape_score/rounds \
    --episodes data/generated/ur3/brush_program/var2_r3.canonical.h5
```

The BCSS images (github.com/Rvosuke/BCSS, `instances/`) carry no licence for redistribution; they are read from a
local clone, and the gallery crops stay outside the repository and `runs/`. `runs/brush/model_eval/phase2/` holds
`bcss.json`, `glyphs.json` (counts, skip reasons and the tables of every category, including those not shown here),
`records.csv.gz` (one row per measured or skipped part), the logs and the overlays.

`runs/brush/shape_score/` holds the score's calibration: `bcss_scores.json` (per image and category, numbers and
image file names only), `fonts/` (`scores.json`, and the `glyphs` outputs of that run), `rounds/process_<file>/`
(`_process.*` and `_shape.*` per episode of `prog3_r{0,1,2,3}`, `var2_r{0,1,2,3}` and the variant runs
`var2_r{1,2,3}v`), `round_scores.md` and the scratch tools in `scripts/` (`round_scores.py`: the round, stroke and
lever tables; `lever_detail.py`; `inspect_parts.py`: inspection tiles of the measured parts of an episode;
`missing_check.py`: the missing-part rules on an erased stroke; `compare_identity.py`: outputs against master).

`glyphs` and `overlays` also read obs dirs of the dragged model (the recorded `dragged` object rebuilt as a
`DraggedFootprintConfig`) and of the contact path (`motion.contact_path`); their mask labels are the technique followed
by "/dragged" and "+path" or "+path(arc_threshold_deg=X)". The `records.csv.gz` column `boundary` holds the limb
boundary index of each corner and hook, so an ink part joins the target's part of the same stroke (per-stroke
differences in `docs/ur3_brush.md` → Measurements → Contact path for the dragged model).
