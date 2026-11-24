# Glyph Sources

The `glyph_sources` package provides stroke-segmented, ordered glyphs: each `Glyph` holds its strokes in writing
order, each `GlyphStroke` a closed outline polygon and a median polyline in writing direction, both in the em box
[0, 1]² with x to the right and y down. Make Me a Hanzi `graphics.txt` is the template source; other fonts become
glyph sources by registering the template's strokes onto their outlines, so every font inherits the template's
stroke order (PRC) and stroke count.

## Data and licenses

`scripts/fetch_glyph_data.sh` downloads every file anonymously at a pinned upstream version into
`data/glyph_sources/` (gitignored, 88 MB) and checks its SHA-256 (full hashes in the script). A file already present
with the pinned hash is not downloaded again; a mismatch fails the run.

| Source id | Upstream pin | Files | License | Style |
|---|---|---|---|---|
| `makemeahanzi` | github.com/skishore/makemeahanzi @ `bddc96d4` (2026-03-08) | `makemeahanzi/graphics.txt` (30.8 MB, sha256 `a28c478b…`), `COPYING`, `APL/ARPHICPL.TXT` | Arphic Public License (SPDX `Arphic-1999`) for `graphics.txt` (`COPYING`) | Kai, derived from Arphic PL KaitiM GB and Arphic PL UKai |
| `ma_shan_zheng` | github.com/google/fonts @ `cc5661d4` (2026-11-19), `ofl/mashanzheng/` | `MaShanZheng-Regular.ttf` (Version 2.003, sha256 `6d2546bb…`), `OFL.txt` | SIL OFL 1.1 | brush Kai |
| `lxgw_wenkai` | github.com/lxgw/LxgwWenKai release v1.530 (2026-10-17); `OFL.txt` at the tag's commit `4becfb4d` | `LXGWWenKai-Regular.ttf` (Version 1.530, sha256 `2d73eea9…`, equal to the digest GitHub reports for the release asset), `OFL.txt` | SIL OFL 1.1, with Reserved Font Names 霞鹜, 霞鶩, 落霞孤鹜, 落霞孤鶩 and LXGW and an additional permission text in `OFL.txt` | Kai |
| `noto_serif_sc` | github.com/google/fonts @ `cc5661d4`, `ofl/notoserifsc/` | `NotoSerifSC[wght].ttf` (variable, wght 200–900, default 200; Version 2.003, sha256 `050080d9…`), `OFL.txt` | SIL OFL 1.1 | Song (Ming), read at wght 400 |
| `zhi_mang_xing` | github.com/google/fonts @ `cc5661d4`, `ofl/zhimangxing/` | `ZhiMangXing-Regular.ttf` (Version 2.001, sha256 `644e0cae…`), `OFL.txt` | SIL OFL 1.1 | running-cursive brush (xingshu) |

All four fonts have 1000 units per em and OS/2 typographic ascender / descender 880 / −120, the ideographic em box
that `FontOutlineReader` requires.

The same script fetches the cnchar stroke-type data into `data/glyph_sources/cnchar/` (Stroke types → Data).

## Coverage

Measured by `scripts/profile_glyph_sources.py` (`runs/brush/glyphs/coverage.json`). GB2312 level 1 is the 3,755
characters of bytes 0xB0A1–0xD7F9 decoded with Python's gb2312 codec (rows B0–D7; D7FA–D7FE are rejected by the
codec).

| Source | Characters (cmap or file) | CJK Unified Ideographs U+4E00–U+9FFF | ∩ Make Me a Hanzi | ∩ GB2312 level 1 |
|---|---|---|---|---|
| `makemeahanzi` | 9,574 | 9,534 | 9,574 | 3,755 |
| `ma_shan_zheng` | 7,015 | 6,763 | 6,763 | 3,755 |
| `lxgw_wenkai` | 46,926 | 20,992 | 9,574 | 3,755 |
| `noto_serif_sc` | 30,928 | 20,992 | 9,574 | 3,755 |
| `zhi_mang_xing` | 7,015 | 6,763 | 6,763 | 3,755 |

A registered font's characters (`RegisteredFontSource.chars()`) are the template characters the font maps: 6,763
for Ma Shan Zheng and Zhi Mang Xing, 9,574 for LXGW WenKai and Noto Serif SC. All five sources cover GB2312
level 1 completely.

## Package

| File | Content |
|---|---|
| `glyph.py` | `GlyphStroke`, `Glyph`, `GlyphSource` (protocol: `font`, `chars()`, `glyph(char)`) |
| `hanzi_graphics.py` | `MakeMeAHanziSource`: reads `graphics.txt` once (0.21 s), parses a glyph on request (836–858 glyphs/s); em = (x / 1024, (900 − y) / 1024) |
| `svg_ring_path.py`, `bezier_sampler.py` | single-ring SVG path flattening (absolute M, L, Q, C, Z, the subset `graphics.txt` uses) and Bezier flattening with a step of at most 0.01 em |
| `font_outline.py` | `FontOutline`, `FontOutlineReader(path, font_number, variation)`: fontTools outline rings in the em box (x / upem, (sTypoAscender − y) / upem), nonzero winding rule, components decomposed, variable fonts read at an axis location |
| `ring_raster.py` | `RingRasterizer`: nonzero-winding scanline rasterisation of rings in the em box |
| `deformation_field.py` | `DeformationField`: global moment map plus a Gaussian-RBF displacement on a G × G node grid, its Jacobian determinant |
| `free_form_aligner.py` | `FreeFormAligner`: coarse-to-fine fit of the field |
| `stroke_snap.py` | `StrokeSnapper`: per-stroke translation onto the target ink |
| `stroke_partition.py` | `StrokePartitioner`: nearest-stroke assignment of the ink and the ink tube along a median |
| `median_refiner.py` | `MedianRefiner`: centring of a mapped median on its stroke region |
| `mask_outline.py` | `MaskOutliner`: largest component → hole-filled → marching-squares outline → Douglas–Peucker |
| `fragment_merger.py` | `FragmentMerger`: unassigned ink fragments joined to the stroke component they touch most |
| `polyline.py` | resampling, polygon area |
| `stroke_registration.py` | `RegistrationConfig`, `StrokeQuality`, `RegistrationReport`, `RegistrationResult`, `StrokeRegistrar` |
| `registered_font.py` | `RegisteredFontSource`, `RegistrationError` |
| `font_catalog.py` | `SourceSpec`, `FontSpec`, `FontCatalog`: the template and the four fonts, their files, licenses and axis locations |
| `char_sets.py` | `CharSets.gb2312_level1()` |
| `overlay_image.py` | `GlyphOverlayRenderer`: three-panel inspection images |
| `registration_flags.py` | `GlyphFlags`: the quality flags of a `RegistrationReport` and their thresholds (Measurements) |
| `registration_cache.py`, `cached_font.py` | `RegistrationCache`: one file per (font, character) under a key of the registration configuration and the pinned files; `CachedFontSource`: a registered font read from and written to the cache (`docs/glyph_batch.md`) |
| `source_set.py` | `GlyphSourceSet`, `GlyphLookup`: the template and the registered fonts of one process by source id, with or without the cache |
| `stroke_types.py` | `LimbKind`, `StrokeType`, `StrokeNameParser`, `StrokeTypeTable`: cnchar stroke types of a character and the limb sequence of each stroke-type name (Stroke types) |
| `limb_segmentation.py` | `LimbTemplate`, `LIMB_TEMPLATES`, `LimbSegmentation`, `LimbSegmenter`: type-constrained split of a median into limbs and corners (Stroke types) |

```python
class FontOutlineReader:
    def __init__(self, path: Path, font_number: int, variation: tuple[tuple[str, float], ...]) -> None: ...
    def chars(self) -> list[str]: ...                       # best cmap, code point order
    def outline(self, char: str) -> FontOutline: ...       # KeyError when not mapped

class StrokeRegistrar:
    def __init__(self, config: RegistrationConfig) -> None: ...
    def register(self, template: Glyph, target: FontOutline, font: str) -> RegistrationResult: ...

@dataclass(frozen=True)
class RegistrationResult:
    glyph: Glyph | None              # None when the registration failed
    mapped_template: Glyph | None    # template strokes mapped into the target em box
    report: RegistrationReport

class RegisteredFontSource:          # GlyphSource
    def __init__(self, font: str, template: GlyphSource, reader: FontOutlineReader,
                 registrar: StrokeRegistrar) -> None: ...
    def chars(self) -> list[str]: ...                       # template characters the font maps, template order
    def registration(self, char: str) -> RegistrationResult: ...
    def glyph(self, char: str) -> Glyph: ...                # raises RegistrationError on a failed registration
```

`RegisteredFontSource` keeps no per-glyph state: each `glyph` call registers anew. The outline of a stroke is
closed implicitly (the last vertex connects to the first); its orientation is not normalised.

## Registration method

`StrokeRegistrar.register` with `RegistrationConfig.default()`:

1. **Alignment** (128 × 128 raster of the em box). The template ink (union of stroke outlines) and the target ink
   (font outline, nonzero rule) are rasterised. The global map matches the ink centroid and per-axis standard
   deviation of the template to the target's. A displacement field D (Gaussian RBF, nodes on a G × G grid,
   σ = 1 / (G − 1)) is then fitted in three levels — (blur 4 px, G = 3), (2.5 px, 5), (1.5 px, 7), 60 L-BFGS
   iterations each — minimising Σ over template pixels of (B(target)(f(p)) − B(template)(p))² / |template ink| +
   1.0 · Σ (neighbouring node differences)² + 0.1 · Σ coeff², with B a Gaussian blur. The sum runs over the template
   grid, so the field maps template em to target em directly.
2. **Snap** (256 × 256 raster). Each template stroke's outline and median are mapped by the field; the stroke is then
   translated by the integer pixel shift t (|t_x|, |t_y| ≤ 20 px) that minimises the mean distance from its median
   samples (every 1.5 px) to the target ink plus 0.01 · |t|² px. A median already in the ink stays in place.
3. **Partition.** Each target ink pixel belongs to the mapped stroke mask(s) nearest to it (Euclidean distance,
   0 inside; a pixel inside several masks belongs to all). Each mapped median is centred on its region: every sample
   moves along its normal (±12 px, 0.5 px steps) to the maximum of the ink distance transform inside the region, and
   the offsets are smoothed (median filter of 5, Gaussian σ = 2 samples). The region is extended by the stroke's ink
   tube, the union of discs on the centred median with radius min(D, 1.25 · median D), D the ink distance
   transform; a disc of radius D lies in the ink, so crossings belong to both strokes, as in the template.
4. **Fragments.** Each region is reduced to its largest 8-connected component, with holes filled. The ink no
   component covers is split into 8-connected fragments; each joins the component that shares the most pixels with
   its one-pixel border, and a fragment touching no component stays unassigned.
5. **Outline.** Each component is traced by marching squares and simplified (0.5 px). The median is trimmed to the
   samples between the first and the last one inside the component and simplified (0.3 px). A stroke with no outline
   or a trimmed median of fewer than two points fails the registration.

The analytic gradient of the alignment energy agrees with central finite differences within about 2 % (bilinear
sampling of the gradient image).

Design measurements on 60 GB2312 characters × 4 fonts (seed 1) that fixed this configuration:

| Variant | Failed glyphs (MSZ / WenKai / Noto / ZMX) | Folds, min det < 0.05 (same order) | Mean IoU deformed (same order) |
|---|---|---|---|
| target-grid objective, smoothness 0.1 | 0 / 0 / 4 / 9 | 1 / 0 / 6 / 7 | 0.713 / 0.783 / 0.730 / 0.603 |
| target-grid objective, smoothness 1.0 | 0 / 0 / 4 / 11 | 0 / 0 / 2 / 0 | 0.668 / 0.750 / 0.698 / 0.547 |
| template-grid objective, smoothness 1.0 | 2 / 0 / 3 / 10 | 0 / 0 / 0 / 3 | 0.661 / 0.731 / 0.658 / 0.549 |
| + global map from ink bounding boxes instead of moments | 2 / 0 / 3 / 14 | 0 / 0 / 0 / 4 | 0.662 / 0.732 / 0.657 / 0.555 |
| + per-stroke weights (small strokes up to 8×) | 3 / 3 / 4 / 15 | 0 / 0 / 0 / 2 | 0.658 / 0.730 / 0.653 / 0.552 |
| template-grid objective, smoothness 1.0, + snap (adopted) | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 3 | 0.658 / 0.725 / 0.648 / 0.547 |

Magnitude weight = smoothness / 10 in every row; the fragment step was not yet part of these runs. The failures
without the snap were small strokes (dots of 心, 衤, 讠, 灬) that the coarse levels moved off the ink: in 惫 (Noto
Serif SC) the global map put the last dot of 心 at x 0.71–0.87 em, on the target dot, and the 3 × 3 level moved it
to x 0.83–1.01 em.

The fragment step, measured on the 300-character sample below (same characters, before → after), raises the ink
assigned to a stroke from mean 0.993 / 0.994 / 0.985 / 0.983 to 0.997 / 0.998 / 0.997 / 0.995 and its p5 from
0.976 / 0.980 / 0.947 / 0.943 to 0.996 / 0.997 / 0.996 / 0.978 (Ma Shan Zheng / LXGW WenKai / Noto Serif SC /
Zhi Mang Xing), with the same failures and share-ratio distributions, and adds about 0.02 s per glyph.

## Measurements

### Sample of 300 characters

`scripts/profile_glyph_sources.py --sample 300 --workers 7` (`runs/brush/glyphs/`): the fixed set 永你好世界 plus
295 characters drawn with seed 0 from GB2312 level 1 (all of which every source covers), the same 300 characters for
every font. 32-thread host shared with two other jobs; 7 worker processes, one BLAS thread each.

| Measure | Ma Shan Zheng | LXGW WenKai | Noto Serif SC (wght 400) | Zhi Mang Xing |
|---|---|---|---|---|
| Failed registrations | 1 (斋) | 0 | 4 (订 思 策 忍) | 10 |
| Stroke-count agreement (glyphs) | 0.997 | 1.000 | 0.987 | 0.967 |
| Ink assigned to a stroke, mean / p5 / min | 0.997 / 0.996 / 0.971 | 0.998 / 0.997 / 0.974 | 0.997 / 0.996 / 0.882 | 0.995 / 0.978 / 0.922 |
| Union of stroke outlines outside the ink, mean | 0.0027 | 0.0023 | 0.0017 | 0.0042 |
| Stroke area ratio to template, p5 / p50 / p95 | 0.99 / 1.55 / 2.44 | 1.14 / 1.58 / 2.36 | 0.96 / 1.48 / 2.31 | 0.57 / 1.40 / 2.94 |
| Stroke share ratio, p5 / p50 / p95 | 0.72 / 1.09 / 1.68 | 0.80 / 1.08 / 1.61 | 0.69 / 1.06 / 1.61 | 0.49 / 1.19 / 2.39 |
| Strokes with share ratio in [0.5, 2] | 0.976 | 0.998 | 0.987 | 0.827 |
| Median samples inside own outline, mean | 0.998 | 0.999 | 0.996 | 0.994 |
| Strokes with every median sample inside | 0.938 | 0.973 | 0.884 | 0.887 |
| Strokes with < 0.9 of the median inside | 0.0014 | 0.0007 | 0.0107 | 0.0127 |
| IoU global map → deformed and snapped, mean | 0.396 → 0.664 | 0.392 → 0.727 | 0.303 → 0.645 | 0.305 → 0.545 |
| Min relative Jacobian det, p5 / min | 0.51 / 0.28 | 0.59 / 0.34 | 0.46 / 0.15 | 0.18 / −0.16 |
| Largest stroke snap, p50 / p95 / max em | 0.017 / 0.046 / 0.110 | 0.012 / 0.028 / 0.065 | 0.017 / 0.051 / 0.110 | 0.046 / 0.089 / 0.110 |
| Strokes whose region had fragments | 0.241 | 0.233 | 0.312 | 0.293 |
| Ink pixels merged per glyph, p50 / p95 (256 px per em) | 19 / 261 | 26 / 295 | 92 / 777 | 61 / 593 |
| Glyphs flagged or failed | 62 | 8 | 62 | 229 |
| … a stroke share ratio outside [0.5, 2] | 58 | 6 | 32 | 217 |
| … ink assigned < 0.97 | 0 | 0 | 8 | 15 |
| … a stroke with < 0.9 of its median inside | 4 | 2 | 31 | 34 |
| … fold (min det < 0.05) | 0 | 0 | 0 | 6 |
| Seconds per glyph, one process, p50 / p95 | 0.34 / 0.42 | 0.35 / 0.43 | 0.33 / 0.43 | 0.32 / 0.41 |
| Glyphs/s, one process / 7 processes | 2.94 / 17.5 | 2.85 / 16.9 | 2.95 / 17.8 | 3.11 / 19.0 |

Share ratio = (stroke area / target ink area) / (template stroke area / template ink area), 1 when the stroke takes
the same share of the ink as in the template. The area ratio's median above 1 is the fonts' heavier ink: the target
ink area is larger than the template's. The flags are observations with the thresholds of the profiling script. The
per-glyph reports are `runs/brush/glyphs/reports_<font>.jsonl`, the failures and flags with reasons
`flags_<font>.txt`, and the overlays `overlays/<font>_fixed.png` (永你好世界) and `overlays/<font>_flagged.png` (the
eight most severe: failures first, then the largest share-ratio deviation).

### GB2312 level 1

The same script with `--sample 3755` (`runs/brush/glyphs/gb2312_level1/`, 25 MB): every GB2312 level-1 character
in every font, 7 worker processes, 13 min 50 s wall time for the four fonts.

| Measure | Ma Shan Zheng | LXGW WenKai | Noto Serif SC (wght 400) | Zhi Mang Xing |
|---|---|---|---|---|
| Failed registrations | 8 (0.21 %) | 7 (0.19 %) | 31 (0.83 %) | 100 (2.66 %) |
| Stroke-count agreement (glyphs) | 0.998 | 0.998 | 0.992 | 0.973 |
| Registered strokes | 36,593 | 36,605 | 36,397 | 35,655 |
| Ink assigned to a stroke, mean / p5 / min | 0.997 / 0.996 / 0.920 | 0.998 / 0.997 / 0.936 | 0.997 / 0.996 / 0.785 | 0.995 / 0.992 / 0.801 |
| Union of stroke outlines outside the ink, mean | 0.0027 | 0.0022 | 0.0017 | 0.0047 |
| Stroke area ratio to template, p5 / p50 / p95 | 1.00 / 1.56 / 2.47 | 1.14 / 1.58 / 2.37 | 0.98 / 1.48 / 2.30 | 0.55 / 1.40 / 2.99 |
| Stroke share ratio, p5 / p50 / p95 | 0.73 / 1.10 / 1.71 | 0.80 / 1.09 / 1.61 | 0.71 / 1.06 / 1.60 | 0.48 / 1.18 / 2.47 |
| Strokes with share ratio in [0.5, 2] | 0.976 | 0.996 | 0.988 | 0.827 |
| Median samples inside own outline, mean | 0.998 | 0.999 | 0.996 | 0.993 |
| Strokes with every median sample inside | 0.932 | 0.969 | 0.887 | 0.884 |
| Strokes with < 0.9 of the median inside | 0.0013 | 0.0005 | 0.0078 | 0.0161 |
| IoU global map → deformed and snapped, mean | 0.399 → 0.662 | 0.401 → 0.726 | 0.317 → 0.648 | 0.311 → 0.542 |
| Min relative Jacobian det, p5 / min | 0.50 / −0.66 | 0.59 / 0.34 | 0.43 / 0.13 | 0.14 / −0.58 |
| Largest stroke snap, p50 / p95 / max em | 0.016 / 0.042 / 0.110 | 0.012 / 0.029 / 0.110 | 0.017 / 0.048 / 0.110 | 0.042 / 0.090 / 0.110 |
| Strokes whose region had fragments | 0.227 | 0.230 | 0.313 | 0.300 |
| Ink pixels merged per glyph, p50 / p95 | 18 / 298 | 26 / 317 | 80 / 771 | 76 / 820 |
| Glyphs flagged or failed | 731 | 178 | 635 | 2,793 |
| … a stroke share ratio outside [0.5, 2] | 691 | 147 | 366 | 2,644 |
| … ink assigned < 0.97 | 17 | 17 | 76 | 134 |
| … a stroke with < 0.9 of its median inside | 46 | 19 | 270 | 557 |
| … fold (min det < 0.05) | 5 | 0 | 1 | 100 |
| Seconds per glyph, one process, p50 / p95 | 0.34 / 0.43 | 0.35 / 0.45 | 0.35 / 0.45 | 0.32 / 0.44 |
| Glyphs/s, one process / 7 processes | 2.90 / 18.7 | 2.79 / 17.8 | 2.85 / 18.2 | 3.04 / 19.6 |
| Wall time for the 3,755 characters, 7 processes | 201 s | 211 s | 207 s | 192 s |

Failed characters:
- Ma Shan Zheng: 斋菇门闷需亦窗赛.
- LXGW WenKai: 袒汉袱莹沁墨证.
- Noto Serif SC: 订思策忍祁讼息识袄袒诞嗡吭灿叮萄袱讯祝讥餐烤恤惹吟嗜初裙证贮葱; 14 of the 31 have a left
  component that starts with a dot (讠: 订讼识诞讯讥证; 礻 or 衤: 祁袄袒袱祝初裙), 5 contain 心 (思忍息恤惹).
- Zhi Mang Xing: 100 characters (`flags_zhi_mang_xing.txt`), among them 16 with 辶 (逞逛迷返迄途逗逸遁迪迫遏迸逼迭逆).

### Observed failure modes

From the flagged overlays of the 300-character sample:
- A component placed differently in the target font: in 订 (Noto Serif SC) the target is wider than the template and
  讠 is mapped across the left edge of the em box; 讠's dot gets no region. In 思 and 忍 (Noto Serif SC) the last dot
  of 心 is mapped to the right edge of the em box, beyond the target's ink, and gets no region.
- A template stroke landing between two target strokes: in 但 and 担 (Noto Serif SC) the template's bottom 一 lands
  on the lower part of 日; its region is 日's lower verticals, and the target's bottom 一, which touches no stroke
  component, stays unassigned (ink assigned 0.882 and 0.894).
- Joined strokes of the running-cursive Zhi Mang Xing: several template strokes share one continuous target stroke;
  share ratios spread (p5 0.49, p95 2.39) and 6 of 300 deformations fold.

## Stroke types

Make Me a Hanzi has no stroke types. `StrokeTypeTable` attaches cnchar's stroke types to its strokes when both
sources have the same stroke count, and `LimbSegmenter` splits each typed median into the limbs its type names, which
locates the corners (折, 钩). Neither feeds the brush planner.

### Data

cnchar (github.com/theajack/cnchar), order plugin, pinned at commit `b8397db3` (2026-08-02, the latest commit of the
default branch on 2026-11-20); the data files were last changed in `7413db9b` (2023-03-19, stroke orders) and
`7ed2b519` (2021-07-29, stroke table). Fetched by `scripts/fetch_glyph_data.sh` into `data/glyph_sources/cnchar/`:

| File | Upstream path | Size | SHA-256 | Content |
|---|---|---|---|---|
| `stroke-order-jian.json` | `src/cnchar/plugin/order/dict/stroke-order-jian.json` | 157,396 B | `412e3beb…` | 6,939 simplified characters, each a string of stroke codes in writing order (永 = `kresl`) |
| `stroke-table.json` | `src/cnchar/plugin/order/dict/stroke-table.json` | 2,415 B | `3d8faaf8…` | 26 codes, each with name, shape, plain / folded type and fold count |
| `LICENSE` | `LICENSE` | 1,125 B | `d1bd3660…` | MIT, copyright 2017 – present theajack |

Both JSON files are untrusted input: `StrokeTypeTable` reads them with `json.load` only and checks their structure
(one-letter codes, string names, numeric fold counts, single-character keys, code strings over the 26 codes).

### Coverage

`scripts/report_stroke_types.py` (`runs/brush/stroke_types/`), over the 9,574 Make Me a Hanzi characters:

| Characters | Count |
|---|---|
| in cnchar | 6,811 |
| typed: equal stroke count | 6,807 (72,547 strokes) |
| stroke count differs (Make Me a Hanzi / cnchar) | 4: 棻 12 / 11, 濛 17 / 16, 皙 13 / 12, 脩 11 / 10 |
| not in cnchar | 2,763 |
| GB2312 level 1 typed | 3,755 of 3,755 |
| flagged by the order check | 47 (Order check) |

### Interface

```python
class StrokeTypeTable:
    def __init__(self, order_path: Path, table_path: Path) -> None: ...
    def chars(self) -> list[str]: ...                          # characters with a stroke order, file order
    def stroke_count(self, char: str) -> int | None: ...       # None when cnchar has no order for char
    def stroke_types(self) -> tuple[StrokeType, ...]: ...      # the 26 codes, table order
    def types(self, char: str, stroke_count: int) -> tuple[StrokeType, ...] | None: ...
        # None when char is missing or cnchar's stroke count differs from stroke_count

@dataclass(frozen=True)
class StrokeType:
    code: str                                     # one letter
    names: tuple[str, ...]                        # one name; two for the merged codes x, w, y, v, e
    fold_count: int                               # cnchar foldCount
    limbs: tuple[tuple[LimbKind, ...], ...]       # limb sequence of each name

class LimbSegmenter:
    def segment(self, median: np.ndarray, stroke_type: StrokeType) -> LimbSegmentation: ...

@dataclass(frozen=True)
class LimbSegmentation:
    name: str                       # chosen name (best fit for merged codes)
    limbs: tuple[LimbKind, ...]     # K limbs of that name
    points: np.ndarray              # (N + 1, 2) resampled median, em
    boundaries: tuple[int, ...]     # K + 1 indices into points: 0, the K - 1 corners, N
    corners: np.ndarray             # (K - 1, 2) corner positions on the median, em
    lengths: tuple[float, ...]      # arc length per limb, em
    directions_deg: tuple[float, ...]   # measured chord direction per limb
    deviations_deg: tuple[float, ...]   # measured minus expected direction, wrapped to [-180, 180)
    in_range: tuple[bool, ...]      # measured direction within the limb kind's range
    turns_deg: tuple[float, ...]    # signed direction change between consecutive limbs
    fit_score: float                # mean segment agreement, [-1, 1]
    name_scores: tuple[float, ...]  # fit score of every name
```

### Names and limbs

Each stroke-type name is read as a sequence of limbs, one per morpheme; 横, 竖, 撇, 捺, 点, 点2 (cnchar's name of code
d), 提, 斜 and 卧 are limbs of their own kind, and 折, 弯 and 钩 take their kind from the limb before them:

| Morpheme | Previous limb | Limb kind |
|---|---|---|
| 折 | 横, 横(折) | 竖(折) |
| 折 | 竖, 竖(折) | 横(折) |
| 折 | 撇 | 提(折) |
| 弯 | none | 弯(下) |
| 弯 | 竖, 竖(折) | 弯(右) |
| 弯 | 撇 | 弯(耳) |
| 钩 | 横 | 钩(左下) |
| 钩 | 竖, 竖(折), 弯(下), 弯(耳) | 钩(左上) |
| 钩 | 弯(右), 斜, 卧 | 钩(上) |

Examples: 横折钩 = 横, 竖(折), 钩(左上); 横折折撇 = 横, 竖(折), 横(折), 撇; 竖弯钩 = 竖, 弯(右), 钩(上); 横撇弯钩 = 横, 撇,
弯(耳), 钩(左上). Every name of the 26 codes parses; the number of limbs is cnchar's fold count + 1 for every name
except 横撇弯钩 (4 limbs; code w has fold count 4, which 横折折折钩 matches). Five codes carry two names: x = 竖折撇 /
竖折折, w = 横折折折钩 / 横撇弯钩, y = 斜钩 / 卧钩, v = 横折折 / 横折弯, e = 横撇 / 横钩. Code o is named 横斜钩 only and
also covers 乙 and 横折弯钩 (九, 几); its limbs are 横, 斜, 钩(上).

### Segmentation method

Directions are screen angles in the em box: 0° right, 90° down, −90° up, ±180° left.

1. The median is resampled to N equal arc-length segments, N = max(⌈L / 0.005 em⌉, 3 · most limbs of any name).
2. For each name of the type, the segments are split in order into its K limbs by an exact dynamic programme that
   maximises Σ cos(θ_i − c_k(i)) over the segments, θ_i the segment direction and c_k the centre of its limb kind.
   Each limb takes at least 3 segments (0.015 em at the nominal spacing); a hook takes at most 40 % of the segments.
3. Fit score = that maximum / N. For a merged code the name with the higher fit score is chosen.
4. Each limb's measured direction is its chord direction (the length-weighted mean of its segment directions); it lies
   within range when it falls in the kind's [low, high]. Corners are the median points at the limb boundaries.

The limb kinds (`LIMB_TEMPLATES`): each centre is the median measured direction of the kind over the 72,547 typed
strokes, rounded (the measured medians below are within 2° of the centres); the ranges are fixed sectors around them.
The 40 % hook bound lies above the hooks of the single-name types: the p99 of their hook's share of the stroke is at
most 0.34 (竖钩).

| Limb kind | Centre (°) | Range (°) | Max share | Limbs | Measured p1 / p50 / p99 (°) | In range |
|---|---|---|---|---|---|---|
| 横 | −7 | [−30, 15] | 1.0 | 29,179 | −17 / −6 / 3 | 0.997 |
| 竖 | 86 | [60, 115] | 1.0 | 16,061 | 65 / 86 / 99 | 0.997 |
| 撇 | 118 | [90, 175] | 1.0 | 14,348 | 95 / 119 / 164 | 0.996 |
| 捺 | 30 | [0, 60] | 1.0 | 2,157 | 5 / 30 / 47 | 0.998 |
| 点 | 42 | [10, 80] | 1.0 | 9,212 | 24 / 42 / 64 | 0.999 |
| 点2 | 101 | [35, 130] | 1.0 | 1,031 | 42 / 101 / 117 | 0.996 |
| 提 | −29 | [−80, −5] | 1.0 | 2,720 | −74 / −29 / −10 | 0.995 |
| 斜 | 64 | [35, 95] | 1.0 | 358 | 45 / 65 / 78 | 1.000 |
| 卧 | 24 | [−20, 60] | 1.0 | 145 | 18 / 25 / 42 | 1.000 |
| 竖(折) | 102 | [60, 140] | 1.0 | 7,049 | 87 / 103 / 124 | 0.999 |
| 横(折) | 0 | [−35, 20] | 1.0 | 530 | −8 / 2 / 76 | 0.723 |
| 提(折) | −7 | [−70, 15] | 1.0 | 924 | −18 / −7 / 5 | 0.999 |
| 弯(下) | 79 | [40, 140] | 1.0 | 145 | 71 / 79 / 83 | 1.000 |
| 弯(右) | −2 | [−30, 40] | 1.0 | 1,257 | −21 / −2 / 7 | 1.000 |
| 弯(耳) | 71 | [20, 130] | 1.0 | 159 | 66 / 70 / 78 | 0.994 |
| 钩(左下) | 129 | [90, 175] | 0.4 | 702 | 124 / 129 / 139 | 1.000 |
| 钩(左上) | −156 | [−185, −90] | 0.4 | 3,362 | −170 / −156 / −143 | 0.998 |
| 钩(上) | −86 | [−150, −40] | 0.4 | 1,214 | −117 / −86 / −59 | 0.999 |

Segmentation takes 0.06–0.09 ms per stroke in one process; the whole report runs in about 22 s.

### Measured agreement

Over the 72,547 typed strokes, 99.46 % have every limb within range; over the 6,807 typed characters, 95.75 % have
every stroke within range (96.42 % of the 6,760 characters the order check does not flag). Counting corners as
turning-angle peaks of the median instead (fixed thresholds, top-k peaks with end windows excluded, chord splitting)
agreed with cnchar's fold count for at most 50.2 % of characters (93.9 % of strokes).

Per stroke type and chosen name (fit score: mean segment agreement; corner |turn|: direction change between adjacent
limbs at each corner, in order):

| Code | Name | Limbs | Strokes | Fit p5 / p50 | All limbs in range | Corner \|turn\| p50 (°) |
|---|---|---|---|---|---|---|
| a | 横折折撇 | 横 竖(折) 横(折) 撇 | 170 | 0.898 / 0.909 | 0.141 | 96 / 24 / 39 |
| b | 竖弯 | 竖 弯(右) | 543 | 0.932 / 0.961 | 0.996 | 91 |
| c | 横折 | 横 竖(折) | 4,688 | 0.900 / 0.935 | 0.998 | 110 |
| d | 点2 | 点2 | 1,031 | 0.645 / 0.964 | 0.996 | — |
| o | 横斜钩 | 横 斜 钩(上) | 174 | 0.697 / 0.850 | 1.000 | 78 / 139 |
| j | 横 | 横 | 20,188 | 0.941 / 0.987 | 0.998 | — |
| l | 捺 | 捺 | 2,157 | 0.888 / 0.951 | 0.998 | — |
| r | 横折钩 | 横 竖(折) 钩(左上) | 1,644 | 0.944 / 0.963 | 0.976 | 98 / 107 |
| f | 竖 | 竖 | 12,758 | 0.888 / 0.949 | 0.997 | — |
| g | 竖钩 | 竖 钩(左上) | 1,109 | 0.909 / 0.960 | 0.998 | 115 |
| k | 点 | 点 | 8,944 | 0.935 / 0.976 | 0.999 | — |
| s | 撇 | 撇 | 11,604 | 0.755 / 0.889 | 0.998 | — |
| n | 撇折 | 撇 提(折) | 924 | 0.904 / 0.938 | 0.961 | 118 |
| x | 竖折撇 | 竖 横(折) 撇 | 7 | 0.935 / 0.955 | 1.000 | 94 / 119 |
| x | 竖折折 | 竖 横(折) 竖(折) | 3 | 0.936 / 0.951 | 1.000 | 81 / 94 |
| w | 横折折折钩 | 横 竖(折) 横(折) 竖(折) 钩(左上) | 35 | 0.942 / 0.957 | 1.000 | 119 / 110 / 108 / 99 |
| w | 横撇弯钩 | 横 撇 弯(耳) 钩(左上) | 159 | 0.918 / 0.932 | 0.987 | 118 / 42 / 124 |
| z | 竖折折钩 | 竖 横(折) 竖(折) 钩(左上) | 270 | 0.931 / 0.960 | 0.970 | 88 / 108 / 101 |
| i | 提 | 提 | 1,905 | 0.690 / 0.953 | 0.996 | — |
| t | 弯钩 | 弯(下) 钩(左上) | 145 | 0.863 / 0.904 | 1.000 | 126 |
| y | 斜钩 | 斜 钩(上) | 184 | 0.916 / 0.943 | 1.000 | 137 |
| y | 卧钩 | 卧 钩(上) | 145 | 0.830 / 0.877 | 1.000 | 136 |
| v | 横折折 | 横 竖(折) 横(折) | 44 | 0.937 / 0.945 | 0.977 | 97 / 87 |
| v | 横折弯 | 横 竖(折) 弯(右) | 3 | 0.944 / 0.953 | 1.000 | 94 / 91 |
| e | 横撇 | 横 撇 | 1,216 | 0.887 / 0.953 | 0.999 | 132 |
| e | 横钩 | 横 钩(左下) | 702 | 0.934 / 0.956 | 1.000 | 133 |
| p | 横折提 | 横 竖(折) 提 | 155 | 0.964 / 0.972 | 1.000 | 105 / 130 |
| q | 横折折折 | 横 竖(折) 横(折) 竖(折) | 1 | 0.965 / 0.965 | 1.000 | 95 / 93 / 96 |
| h | 竖提 | 竖 提 | 660 | 0.938 / 0.961 | 0.985 | 114 |
| m | 撇点 | 撇 点 | 268 | 0.895 / 0.918 | 1.000 | 59 |
| u | 竖弯钩 | 竖 弯(右) 钩(上) | 711 | 0.946 / 0.956 | 0.999 | 82 / 86 |

横折折撇 by context: in 辶 (code strings ending in `kal`, 137 strokes) no stroke has its third limb 横(折) within range;
in 廴 and 及 (ending in `al` without the 点, 33 strokes) 72.7 % have every limb within range. 289 typed characters have
a stroke out of range, 47 of them flagged by the order check. Of the other 242, 140 are out of range only through
横折折撇; by code, 144 of the 242 have an out-of-range 横折折撇, 39 a 横折钩, 33 a 撇折, 9 a 竖 and 8 a 竖折折钩.

Merged codes: the chosen names over all strokes, and over component families whose stroke type is known (every stroke
of that code in the listed characters):

| Code | Chosen over all strokes | Family (characters) | Strokes | Chosen |
|---|---|---|---|---|
| w | 横折折折钩 35, 横撇弯钩 159 | 阝 (那邦阳队阶防邓邪都部院际陈降限) | 15 | 横撇弯钩 15 |
| | | 乃 (乃仍扔奶艿孕秀透诱携莠绣锈) | 13 | 横折折折钩 13 |
| y | 斜钩 184, 卧钩 145 | 心 at the bottom (心必志思忘念忠怎总急意) | 11 | 卧钩 11 |
| | | 戈 (戈我找式武代成戒或伐战) | 11 | 斜钩 11 |
| e | 横撇 1,216, 横钩 702 | 宀, 冖, 买 (安宝家它完定宜室宁守宇官写军冠买农) | 17 | 横钩 13, 横撇 4 |
| | | 又, 夕, 夂, 水, 之 (又双叉对水夕外多名之冬久各务条处) | 18 | 横撇 18 |
| v | 横折折 44, 横折弯 3 | 殳, 几 without hook (殳没投设股般殴段殷毅役疫朵沿船铅躲跺剁垛) | 20 | 横折折 20 |
| x | 竖折撇 7, 竖折折 3 | 专 (专传转砖抟啭) | 6 | 竖折撇 6 |

Direction separates 阝 from 乃 and 心 from 戈. The second limbs of 横撇 and 横钩 overlap in direction (横钩 of the
宀 / 冖 family 116–133°, 横撇 of the 又 family 122–143°) and differ in length (17–25 % against 53–81 % of the stroke);
the 40 % hook bound excludes 横钩 for the long second limbs, and for the short ones the choice follows the direction
alone (宝, 室 and 冠, at 116–121°, chose 横撇). The last limbs of 横折折 and 横折弯 have nearly the same expected
direction (横(折) 0°, 弯(右) −2°), so direction does not separate them: every 殳 and 几 stroke chose 横折折.

### Order check

A stroke is flagged when its first limb's measured direction lies more than 30° outside its kind's range; a character
is flagged when any stroke is. The number of flagged characters is the same for margins of 30° and 40° (47) and 48
for 20°. Of the 47:
- 24 are cleared by swapping the types of two adjacent strokes: 冉 苒 髯 聃 蚺 盖 篝 耩 觏 遘 鞲 锺 陧 芈 (横 and 竖),
  寝 皲 郓 (提 and 竖), 滚 磙 衮 (撇 and 点), 髓 撅 虐 谑;
- 7 are cleared by reversing the flagged strokes' medians: 邶 雌 鲺 麒 麟 (a 横 whose median runs right to left,
  160–180°), 哌 笫 (a 撇 measured at −55° and −9°);
- 16 are cleared by neither: 兜 啟 夔 毂 瀚 燮 癃 篼 翰 蒯 蔸 蠹 衙 裒 躞 齑. 蒯 has a 横 and a 竖 swapped two strokes
  apart (strokes 1 and 3); 兜 and 啟 have four consecutive strokes flagged (4–7, 7–10), 夔 and 衙 the strokes 5, 8, 9,
  12 and 5, 11, 13.

### Observed in the overlays

`runs/brush/stroke_types/overlays/` (88 panels, 85 characters: 永 and fixed sets, the failure-prone types of the
turning-angle probe, merged codes, order flags, the lowest fit scores, out-of-range strokes and 12 random characters):
- Corners land at the 折 of 横折, 横折钩, 竖折折钩 and 横折折折钩 (乃, 仍), at the ear corners of 阝, at the turn of
  竖弯钩 (光, 见, 儿) and at the 撇–点 turn of 撇点 (女, 好, 巡); where the median cuts a corner diagonally, the
  corner lies on the diagonal.
- 辶 (这, 巡, 迓, 遨, 遴, 邀): the median of 横折折撇 runs 横 then down and ends; 横(折) gets the minimum length
  (0.015 em, p50) and 撇 0.05 em (p50) at the end of the median, and 横(折) is measured at 61–79° (137 strokes).
- 七: the median of 竖弯钩 ends without the upturn; the hook limb is measured at 6°.
- 横折钩 of 方 and its compounds (放, 施, 旗, 芳, 遨): the 横 limb slopes down at 15–33°.
- 撇折 of 牙 and 发 (伢, 讶, 芽) and of 兂 (僭, 谮): the 撇 limb is vertical (82–90°).
- 竖折折钩 of 亏, 号 and 丂 (匏, 枵, 鄂, 颚, 羲): the first limb slopes down-left at 116–121°.
- 点2 covers two dot directions: the left dot of 宀 and 冖 (90–120°, 909 of 1,031 strokes) and the first dot of 火
  (炎, 灰, 秋, 淡: 30–70°, 74 strokes, fit score about 0.5).
- 九, 几, 乙 under 横斜钩: the corners land at the 折 and at the hook; the down-and-right part of 横折弯钩 is one 斜 limb
  (乙: fit 0.66).
- 肠: Make Me a Hanzi's strokes 5 and 6 of 𠃓 do not take the shapes of cnchar's 横撇弯钩 and 撇 (横 measured at 44°,
  撇 at 74° with fit 0.31), without crossing the order check's margin.

## Other stroke-segmented sources

Checked on 2026-11-20 through the repositories' README and license files; nothing from these is downloaded or used.

| Source | Pinned commit | Content | License | Use for this project |
|---|---|---|---|---|
| Hanzi Writer data (github.com/chanind/hanzi-writer-data) | `68d10a4b` | 9,574 per-character JSON files plus `all.json`, extracted from Make Me a Hanzi | Arphic Public License (README) | same glyphs and style as the template |
| AnimCJK (github.com/parsimonhi/animCJK) | `c63765b1` | `graphicsZhHans.txt` 8,360 lines, `graphicsZhHant.txt` 1,839, `graphicsJa.txt` 7,343, plus Korean files; JSON lines starting with `character` and `strokes` (SVG outline paths); built on Make Me a Hanzi and the Arphic PL KaitiM fonts, characters missing there assembled from parts of other characters (README) | Arphic Public License for `graphics*` and SVG files, LGPL for the other files (README) | traditional-Chinese, Japanese and Korean character sets; one Kai style |
| KanjiVG (github.com/KanjiVG/kanjivg) | `9d7220df` | one SVG per Japanese kanji; each stroke a centreline path (`fill:none`, `stroke-width:3`) with a stroke-type attribute (e.g. ㇔, ㇏); no outlines | CC BY-SA 3.0 | centrelines only, Japanese character set |
| CCSE (github.com/lizhaoliu-Lec/CCSE) | `5bd299cd` | handwritten and Kaiti stroke-extraction datasets (instance segmentation, COCO format) on Google Drive | no license file or license statement in the repository | not usable under the open-license constraint |
| CASIA-OLHWDB online handwriting | — | not verified: `nlpr.ia.ac.cn/databases/handwriting/Download.html` did not respond from this host | not verified | — |

## 瘦金体 (Slender Gold) fonts

Checked on 2026-11-23 for a 瘦金体 font whose licence allows use and redistribution in a public repository (SIL OFL,
Apache-2.0, public domain or similar). None was found; no 瘦金体 font is a glyph source, and nothing below is
downloaded or used.

| Font | Where found | Licence evidence | Use for this project |
|---|---|---|---|
| 宋徽宗瘦金体 (`SJshoujin-Regular`, Version 0.000) | `fontModel/瘦金简体.TTF` (12.6 MB) in github.com/caicaibuchicai/textFont, an iOS demo app | the font's `name` table (read from the file's header and name table only) gives the vendor URL www.sjtype.com and no copyright or licence string; the repository's MIT licence is its author's licence for the app code | not usable: no licence from the font's vendor |
| 汉仪瘦金书繁 (Hanyi) | the jaywcjlove/free-font catalogue (`docs/index.html`) | listed as 个人免费 (free for personal use); not checked at the foundry | not usable under the open-licence constraint |

Searched without a 瘦金体 font under an open licence: the open-source list of jaywcjlove/free-font
(`docs/open-source.html`, no 瘦金 entry) and its full list (`docs/index.html`, whose one 瘦金 entry is 汉仪瘦金书繁
above); the 80 fonts of KonghaYao/chinese-free-web-font-storage (`index.json`, `packages/`); the GitHub repository
search for 瘦金, 瘦金体, 瘦金书, 瘦金書, shoujin, shoujinti and "ShouJin font" (one font-related result, the textFont
repository above); the Gitee repository search for 瘦金 (no result).
