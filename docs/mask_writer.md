# Mask Writer

A glyph-agnostic brush writer whose only input is a normalised glyph mask. It does not read font stroke data, the
planner's rows or a policy. Placing the glyph on the paper and its size are the caller's (the sheet run's
`GlyphFrame`). An agent gives the mask as SVG.

## Input

- `GlyphSvg` (`ur3_draw/brush_learning/glyph_svg.py`): an SVG with a `viewBox` and `<path d>` elements of closed
  subpaths (absolute M, L, Q, C, Z), filled with the nonzero rule on a square raster over the viewBox.
- `MaskNormaliser` (`norm_mask.py`): the ink's bounding box scaled so that its longer side fills the 70 mm em box,
  centred on the 100 mm canvas at 4 px/mm (400 × 400), nearest sampling. `NormMask` keeps the scale and offset back to
  the source mask.

## Writer

`MaskWriter` (`mask_writer.py`):
1. `MaskStrokes` (`mask_strokes.py`): the mask smoothed (Gaussian 0.5 mm, threshold 0.5), skeletonised; the skeleton
   graph's spurs (shorter than 1.5 × the half-width at their junction + 1 mm) removed, edges shorter than 3 mm between
   junctions contracted, and edge ends paired through junctions by the smallest turn below 50°. Each stroke runs left
   to right when its chord spans more in x than in y, otherwise top to bottom; strokes are ordered by start point
   (8 mm row bins, then left). A stroke's region is its nearest-centreline pixels plus its tube (discs of the ink
   half-width along the centreline, capped at 1.2 × the median), within the ink.
2. `MaskPathInit` (`mask_path_init.py`): per stroke, the centreline resampled every 1.4 mm; the depth is the ink
   half-width / `k_width`, clipped to [0.5 mm, max depth]; the handle leads each sample along the tangent by the
   contact's lag `lag_touch` + `k_lag` d; 6 rows of descent from 5 mm above the paper, 4 rows of lift, straight moves in
   the air at 3 mm per row; twist and lean 0.
3. Scheme D's optimiser (`StrokeOptimiser`) on each stroke against its region: 240 iterations, knots every 2 rows,
   τ 0.05 → 0.01 mm, smoothness 0.05 on twist and lean.

`scripts/mask_write.py --svg ... --font-chars ...` writes the rows, the normalised masks, `sheet.png` and
`mask_write.json`.

## Pilot

`runs/brush_learning/mask_writer/` (2026-12-03, RTX 5090 shared with an Isaac Sim process and another user's job):
- 永: an SVG of five closed paths traced by the agent from an 800 px Ma Shan Zheng render with a 50 px grid
  (`agent_svg/yong.svg`). Against the render: IoU 0.907 (precision 0.965, recall 0.937; `agent_svg/yong_vs_font.png`).
- 武: the Ma Shan Zheng canvas raster of the training pool, used only as a mask.

| Glyph | Strokes found | Rows | Start IoU | Optimised IoU | Scheme D on the font's strokes |
|---|---|---|---|---|---|
| 永 (agent SVG) | 4 | 220 | 0.786 | 0.978 | — |
| 武 (font mask) | 7 | 295 | 0.829 | 0.973 | 0.985 |

- IoU is the whole glyph against the normalised mask, under ideal tracking in the GPU stepper.
- The handle lead raises 武's start IoU from 0.604 (handle on the centreline, `font_test`, not kept) to 0.829.
- The batch of the two glyphs took 1,707 s.
- 永's strokes: the dot and the vertical hook joined into one stroke, the right-hand short falling stroke and the
  right-falling stroke joined into one; the rising stroke and its falling sweep form one stroke.

## On the sheet

`scripts/brush_sheet_student.py --char <c> --rows <mask writer rows> --target <normalised mask .npy> --stretch 3
--calibrate-cameras` with the camera offsets of `docs/brush_pipeline.md` → Camera calibration
(`runs/brush_pipeline/mask_glyph/`, 2026-12-03): the paper at (6, −4) mm and 3°, 1 mm thicker than assumed; the rows
followed open loop three times slower than saved; scored against the normalised mask.

| Glyph | IoU (precision / recall) | Glyph arm time (s) |
|---|---|---|
| 永 (agent SVG) | 0.894 (0.958 / 0.931) | 34.6 |
| 武 (font mask) | 0.851 (0.899 / 0.941) | 45.9 |

- 武's ink spills past the short top-left horizontal stroke (`武_x3/glyph.png`). In the pilot's last stroke round the
  optimiser kept its start rows (0.692).

## Per-stroke designs

The agent hands the writer one SVG per stroke instead of one mask (`ur3_draw/glyph_design/`,
`scripts/glyph_design.py`):
- `StrokeSvg`: a stroke's closed outline (`<path class="outline">`) and its median in writing direction
  (`<polyline class="median">`), viewBox 0 0 1000 1000. `GlyphDesign`: `stroke_NN.svg` per stroke and `design.json`
  (char, source, the files in writing order).
- Commands: `sources`; `lookup CHAR --font F` (Make Me a Hanzi strokes, or those strokes registered onto a font);
  `reference CHAR --font F` (the font's own outline as an image); `preview` (strokes in colour with direction arrows
  and indices; overlay and IoU against a reference); `edit --stroke K` (translate, scale, rotate, width, reverse);
  `borrow` (a stroke of another glyph or font fitted onto stroke K's median ends); `order`.
- `StrokeSequence.of(outlines, medians)`: the strokes scaled together so the union's bounding box fills the em box,
  each outline filled on the canvas raster; `MaskWriter.write_sequences` uses each stroke's mask as its region and its
  median as its centreline. The start depth comes from each stroke's own half-width.

Pilot (`runs/brush_learning/glyph_design/`, `runs/brush_learning/mask_writer/designs/`,
`runs/brush_pipeline/design_glyph/`, 2026-12-03): 永 and 武 looked up from the Ma Shan Zheng registration, no edits.

| Glyph | Strokes | Union vs the font's outline | Start IoU | Optimised IoU | Sheet IoU (precision / recall) |
|---|---|---|---|---|---|
| 永 | 5 | 0.976 | 0.869 | 0.979 | 0.912 (0.975 / 0.933) |
| 武 | 8 | 0.965 | 0.857 | 0.975 | 0.912 (0.966 / 0.942) |

- Optimised and sheet IoU are against the design's own union; the sheet runs are those of section On the sheet
  (calibrated cameras, stretch 3).
- The batch of the two glyphs took 2,037 s on the shared GPU.
- 永 from Zhi Mang Xing (`永_行书/`): union IoU 0.952 against the font, but the preview shows strokes 3 and 4
  assigned the wrong regions and folding medians; it was not written.

## Agent-written designs

The agent writes each stroke's outline and median itself, reading coordinates off the font's reference image on a
grid (`scripts/glyph_design.py reference`, zoomed crops by `runs/brush_sheet/yong_agent/ref_zoom.py`); nothing is
registered. The stroke split follows the brush's motion, so a cursive glyph may join or split strokes differently
from Make Me a Hanzi (`WritingHabitCheck` then flags the joined strokes as off the standard).
Checks run after each change:
- `preview` against the reference (union IoU);
- per stroke, the stroke written alone by `smp3c` in the twin (`runs/brush_sheet/yong_agent/stroke_view.py`: region,
  median, ink inside / outside, IoU);
- median centring (`runs/brush_sheet/yong_agent/median_check.py`): along the median, the half-widths to the region's
  edge on both sides and the offset to the middle, in em units of 1000.

永 against Ma Shan Zheng and Zhi Mang Xing (`runs/brush_sheet/yong_agent/design_history/`, 2026-12-04); twin IoU of
the whole glyph by `smp3c` (`scripts/stroke_net_eval.py`):

| Version | Change | Union vs reference | Twin IoU | Strokes alone |
|---|---|---|---|---|
| Ma Shan Zheng v1 | first outlines and medians | 0.877 | 0.874 | 0.83 / 0.92 / 0.84 / 0.82 / 0.87 |
| v2 | outlines at the junctions | 0.895 | 0.877 | 0.83 / 0.92 / 0.84 / 0.84 / 0.87 |
| v3 | all outlines traced again from zoomed crops | 0.918 | 0.847 | 0.81 / 0.90 / 0.76 / 0.83 / 0.86 |
| v4 | medians centred (outlines unchanged) | 0.918 | 0.920 | 0.88 / 0.90 / 0.92 / 0.93 / 0.96 |
| v5 | hook median | 0.918 | 0.923 | 0.88 / 0.91 / 0.92 / 0.93 / 0.96 |
| Zhi Mang Xing v1 | 横撇 then 提 joined to a hairline; 撇 and 捺 one stroke | 0.790 | 0.855 | 0.83 / 0.84 / 0.88 / 0.89 / 0.86 |
| v2 | hook, 横撇's blob and 提 traced again | 0.802 | 0.855 | 0.82 / 0.82 / 0.91 / 0.77 / 0.86 |
| v3 | medians centred | 0.802 | 0.908 | 0.91 / 0.92 / 0.90 / 0.82 / 0.90 |

- The registered designs of the same references: Ma Shan Zheng 0.951 twin (strokes 0.91–0.97), Zhi Mang Xing 0.774.
- Medians off the middle of the stroke by 10–30 units put the ink on one side: in v3 → v4 only the medians changed
  and 横撇 went from 0.760 to 0.919 alone. At corners the centring check casts into the other arm of the stroke and
  reports large offsets that are not off-centre medians.
- The 提 of the Zhi Mang Xing design (a hairline of 13–20 units) is written to 0.82 alone; most of the missed pixels
  are on the edge of its wide start.
- The agent's wall time for the two designs: 763.7 s from the first design to the last change, the two alternating,
  including writing the per-stroke view and the centring check (`yong_agent/timeline.jsonl`).
- On the sheet: `docs/brush_pipeline.md` → Stroke-model glyphs on the sheet.

### Zhi Mang Xing, six glyphs, with an independent review

Designs in `runs/brush_sheet/xing6/design/` from the brief `runs/brush_sheet/xing6/design_brief.md`: a stroke is one
continuous brush contact; per stroke the landing and lift, continuations, turns, overlaps, coverage, order and one
motion are answered in `notes.md`; the checks above run after every change; targets: union vs reference ≥ 0.85, each
stroke alone ≥ 0.85. 永 was designed by the main agent, 武 鸣 义 孩 龟 by one agent each, in parallel, from the brief
alone.

Review: one agent given only the references, previews and per-stroke views, the designers' notes read after its
verdict. Verdicts: 义 龟 good; 武 鸣 孩 acceptable; 永 a wrong split (its 提 runs over the arch into the 撇捺 in
unbroken ink). Recurring: a lift and the next landing placed at the 楷书 strokes' boundary in unbroken ink; landings
away from the visible pressed head; notes naming features the ink does not show. Each finding went back to its
designer, who checked it on a zoomed crop: 武 merged the long 横 with 止's middle 竖 and 短横 (6 → 5 strokes); 鸣 moved
stroke 2's landing onto the pointed head and kept stroke 1's 148° return (solid ink between the two passes); 孩 cut
the enclosed slit out of stroke 3 and moved stroke 1's landing, and kept strokes 3 and 4 apart (a 12–15 unit taper
with white on both sides); 永 merged 横撇 + 提 with 撇捺 (4 → 3).

Ink against the reference (`runs/brush_sheet/xing6/ref_ink_eval.py`; the twin's whole-glyph ink of `smp3c` against
the font's image mapped by each design's own normalisation; `runs/brush_sheet/xing6/compare/ref_ink.{json,png}`),
strokes in brackets:

| Glyph | Registered | Agent, first round | Agent, after review |
|---|---|---|---|
| 永 | 0.773 (5) | 0.819 (4) | 0.802 (3) |
| 武 | 0.889 (8) | 0.906 (6) | 0.901 (5) |
| 鸣 | 0.832 (8) | 0.886 (3) | 0.888 (3) |
| 义 | 0.957 (3) | 0.931 (3) | 0.931 (3) |
| 孩 | 0.831 (9) | 0.898 (6) | 0.895 (6) |
| 龟 | 0.948 (7) | 0.935 (6) | 0.935 (6) |
| Mean | 0.872 | 0.896 | 0.892 |

- Mean design union vs reference 0.977 / 0.944 / 0.945; mean ink vs the design's own union 0.872 / 0.919 / 0.913.
- The agent's splits gain where the registration splits joined cursive ink (永 武 鸣 孩) and lose 0.013–0.026 where
  the registered split already follows the brush (义 龟): there the hand-traced outlines are further from the font
  than the registered ones (0.955 and 0.967 against 0.981 and 0.976).
- The review changed the split of four glyphs and moved the mean ink vs reference by −0.004; 永's merged stroke is
  written to 0.848 alone (whole glyph vs its design 0.894 → 0.872).
- Ink of each stroke written alone that falls outside its own region lands mostly outside every region; on another
  stroke's region at most 51 px a stroke (`stroke_view.py`, orange).
- Wall time from `design_start` to `design_done` (`timeline.jsonl`), first round: 义 408 s, 武 933 s, 龟 1,273 s,
  鸣 1,392 s, 孩 1,419 s; to the last `design_done` after the review, waiting included: 鸣 2,723 s, 孩 2,876 s,
  武 3,080 s.
- `DesignPreview.union` fills each stroke on its own and joins the masks; filled together under the nonzero rule,
  two overlapping strokes with opposite outline orientation cancelled (孩 first-round design: 1,106 of 173,335 px,
  preview IoU 0.960 against 0.966).

### Zhi Mang Xing, six glyphs, designed again under two criteria

`runs/brush_sheet/xing6/redo/`: six fresh designer agents, one per glyph, none reading the earlier designs; brief
`redo/design_brief.md`. A design meets two criteria: the union of the stroke regions aligns with the reference
(target: raw union IoU ≥ 0.95 by `raw_overlay.py`, no grey or red band wider than about 5 units), and the strokes
and their order are those of a person writing the glyph (the five stroke questions); strokes may overlap. Outlines
take 20–80 points with `Q` / `C` curves allowed. After every change the agent also writes the whole glyph in the
twin (`xing6/glyph_view.py`: union vs reference, ink vs union, ink vs reference). No review round.

Ink vs reference by `smp3c` (measured as `runs/brush_sheet/xing6/ref_ink_eval.py` does, rows from `scripts/stroke_net_eval.py`, `redo/net/`),
strokes in brackets, and the same designs on the simulated sheet (`runs/brush_sheet/yong3/write_sheet.py`, stretch
2, 20 Hz; `redo/sheet_a/` 永 武 龟, `redo/sheet_b/` 鸣 义 孩; IoU against the design's own union):

| Glyph | Registered | Agent | Agent union vs reference | Agent twin vs union | Agent sheet vs union | Design time (s) |
|---|---|---|---|---|---|---|
| 永 | 0.773 (5) | 0.884 (3) | 0.967 | 0.895 | 0.830 | 1,406 |
| 武 | 0.889 (8) | 0.900 (5) | 0.966 | 0.910 | 0.858 | 1,283 |
| 鸣 | 0.832 (8) | 0.894 (5) | 0.962 | 0.908 | 0.874 | 2,273 |
| 义 | 0.957 (3) | 0.938 (3) | 0.963 | 0.952 | 0.872 | 489 |
| 孩 | 0.831 (9) | 0.900 (5) | 0.961 | 0.912 | 0.798 | 2,269 |
| 龟 | 0.948 (7) | 0.937 (7) | 0.976 | 0.943 | 0.890 | 1,525 |
| Mean | 0.872 | 0.909 | 0.966 | 0.920 | 0.854 | |

- Registered designs: union vs reference 0.977 mean, ink vs their union 0.872; the agent's 0.966 and 0.920. The
  registered union is closer to the reference and written worse.
- Against the earlier agent designs (0.892 after review), the mean ink vs reference rises by 0.017; 永 goes from
  0.802 to 0.884 (union vs reference 0.873 → 0.967).
- Twin to sheet: −0.034 to −0.114 per glyph, recall falling more than precision; both sheet runs: paper top error
  +0.06 mm, 81 IK solves unconverged, all in the survey phase.
- The agents' raw union IoU at their own em coordinates (`raw_overlay.py`) is 0.962–0.976; the column above maps the
  reference by the design's normalisation (`StrokeSequence.of`).
