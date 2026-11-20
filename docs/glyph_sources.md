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

## Coverage

Measured by `scripts/profile_glyph_sources.py` (`runs/phase2_glyphs/coverage.json`). GB2312 level 1 is the 3,755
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

`scripts/profile_glyph_sources.py --sample 300 --workers 7` (`runs/phase2_glyphs/`): the fixed set 永你好世界 plus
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
per-glyph reports are `runs/phase2_glyphs/reports_<font>.jsonl`, the failures and flags with reasons
`flags_<font>.txt`, and the overlays `overlays/<font>_fixed.png` (永你好世界) and `overlays/<font>_flagged.png` (the
eight most severe: failures first, then the largest share-ratio deviation).

### GB2312 level 1

The same script with `--sample 3755` (`runs/phase2_glyphs/gb2312_level1/`, 25 MB): every GB2312 level-1 character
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

## Other stroke-segmented sources

Checked on 2026-11-20 through the repositories' README and license files; nothing from these is downloaded or used.

| Source | Pinned commit | Content | License | Use for this project |
|---|---|---|---|---|
| Hanzi Writer data (github.com/chanind/hanzi-writer-data) | `68d10a4b` | 9,574 per-character JSON files plus `all.json`, extracted from Make Me a Hanzi | Arphic Public License (README) | same glyphs and style as the template |
| AnimCJK (github.com/parsimonhi/animCJK) | `c63765b1` | `graphicsZhHans.txt` 8,360 lines, `graphicsZhHant.txt` 1,839, `graphicsJa.txt` 7,343, plus Korean files; JSON lines starting with `character` and `strokes` (SVG outline paths); built on Make Me a Hanzi and the Arphic PL KaitiM fonts, characters missing there assembled from parts of other characters (README) | Arphic Public License for `graphics*` and SVG files, LGPL for the other files (README) | traditional-Chinese, Japanese and Korean character sets; one Kai style |
| KanjiVG (github.com/KanjiVG/kanjivg) | `9d7220df` | one SVG per Japanese kanji; each stroke a centreline path (`fill:none`, `stroke-width:3`) with a stroke-type attribute (e.g. ㇔, ㇏); no outlines | CC BY-SA 3.0 | centrelines only, Japanese character set |
| CCSE (github.com/lizhaoliu-Lec/CCSE) | `5bd299cd` | handwritten and Kaiti stroke-extraction datasets (instance segmentation, COCO format) on Google Drive | no license file or license statement in the repository | not usable under the open-license constraint |
| CASIA-OLHWDB online handwriting | — | not verified: `nlpr.ia.ac.cn/databases/handwriting/Download.html` did not respond from this host | not verified | — |
