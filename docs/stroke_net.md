# Stroke Network

A learned stroke writer: one forward pass from one stroke of a glyph design to the brush's actions for that stroke.
A glyph is its strokes in the design's order, written one after another with moves in the air (`GlyphWriter`). The
network does not know the character; placement on the paper, size and stroke order are the caller's.

## Interface

- Input (`StrokeFrame`): the stroke's box, the outline's bounding box grown by 10 % per side, square.
  - `image`: the outline filled on 96 × 96 pixels over the box;
  - `direction_image`: the design's median (its writing direction) drawn 3 px wide on the same pixels, each segment
    holding the arc parameter of its end, 0.2 at the start to 1 at the end;
  - `size_input`: log(box side / 30 mm).
- Output: 32 knots × (x, y, depth, twist, lean x, lean y) in the box's frame (x, y in half-sides, depth over the
  side). `StrokeRows` samples the knots into one pressed row every 1.4 mm of their path (3 to 96 rows) and adds 6
  rows of descent from 5 mm above the paper and 4 rows of lift, as `MaskPathInit`.
- `SampledStrokeNet(knots, width, supersample)` (`ur3_draw/brush_learning/sampled_stroke_net.py`), residual: the
  same inputs; a top-down feature pyramid to 48 × 48 sampled at each base knot's x, y, joined with a global vector,
  the base knot and its index, three 1-D convolutions along the knots to each knot's correction (zero at first).
- `StrokeNet(knots, width, residual, supersample)`: 4 stride-2 convolution stages (32, 64, 128, 128 channels) on the
  two images and two coordinate channels, a head of two 256-unit layers. With `residual`, the head also reads the base
  knots (the rows `MaskPathInit` makes from the outline and median) and the output is the base plus the head's
  correction, which starts at zero. `supersample` s: the mask input filled on s × 96 pixels a side and averaged to
  96 (each pixel's covered fraction); 1, a binary mask.

## Strokes into a glyph

The brush's tip direction is the one piece of the stepper's state that outlasts a lift: contact and press reset when
the brush leaves the paper; the tip direction stays and turns with the handle's twist in the air. The network and its
labels assume a fresh brush at every stroke (the tip at `init_angle_deg`).

- `GlyphRows` (straight moves in the air, twist and lean 0): a stroke after another touches down with the tip the last
  stroke left.
- `GlyphWriter`: before each stroke after the first, the move in the air also turns the twist by the angle that brings
  the tip back to the fresh brush's (at most 45° a row), and the stroke's twist channel is offset by that angle (only
  changes of twist act on the brush). Each stroke then leaves the ink it leaves written alone: on the six evaluation
  glyphs the written glyph equals the union of the strokes written alone from fresh brushes pixel for pixel, and the
  returned rows replayed from a reset give the same ink (`net_replay_px` 0).

## Data

From the design pipeline (`scripts/stroke_data_gen.py`, `runs/brush_learning/stroke_data/`), designs normalised per
glyph (`StrokeSequence`):
- kai: Ma Shan Zheng, LXGW WenKai and Make Me a Hanzi (Kai), 70 characters each;
- xing: Zhi Mang Xing, kept when the design's union matches the font's outline at IoU ≥ 0.93 and the writing-habit
  check flags nothing;
- invented: `InventedGlyphs`, each stroke written left to right when it spans more in x, otherwise top to bottom.
- The evaluation characters (永 武, the 12 evaluation hanzi) and the 64 held-out hanzi stay out.

Labels: each stroke alone, its `MaskPathInit` rows optimised by `StrokeOptimiser` (60 iterations, knots every 2
rows, τ 0.05 → 0.01 mm), the pressed part resampled to the knots.

| Set | Glyphs | Strokes | Label IoU, start → optimised | Seconds |
|---|---|---|---|---|
| v1 kai | 210 | 2,147 | — | — |
| v1 xing | 150 | 1,238 | — | — |
| v1 kai + xing + invented (random directions), batch 256 | 790 | 4,928 | 0.826 → 0.935 | 3,157 |
| v2 invented (canonical directions), batch 1,024 | 430 | 1,543 | 0.874 → 0.957 | 2,204 |
| unlabelled (`--no-labels`): kai 1,583, xing 204, invented 3,000 glyphs | 4,787 | 27,554 | — | 619 |

- The labels' knots, written back through `StrokeRows`, reach 0.900 against the optimiser's 0.944 (256 strokes of
  v1).
- Label time: 256 strokes a batch took 0.86 s a stroke; 1,024 a batch 1.24 s a stroke (the invented strokes span the
  whole canvas, so the cropped canvas did not apply).

## Runs

Per-stroke exact IoU of each validation stroke written alone (every 20th stroke held back), and whole-glyph IoU of
the network's single pass on six glyphs outside the training data (永 武 from their designs; 鸣 义 孩 龟 looked up in
Ma Shan Zheng), against the rule's rows (`MaskPathInit` from the medians, one glyph plan). Glyph IoU with the strokes
joined by `GlyphRows` (tip carried over) unless marked `GlyphWriter`:

| Run | Training | Validation per stroke | 永 / 武 / 鸣 / 义 / 孩 / 龟 |
|---|---|---|---|
| rule | — | 0.798 (v1-style labels) | 0.869 / 0.857 / 0.818 / 0.944 / 0.830 / 0.880 |
| `v2` | mask only; imitation of the rule's knots (16), then 250 soft-IoU steps | 0.850 best, 0.818 last | 0.764 / 0.735 / 0.676 / 0.836 / 0.805 / 0.834 |
| `sup1` | mask only; imitation of the optimised labels (v1 data) | 0.548 | 0.560 / 0.501 / 0.532 / 0.740 / 0.648 / 0.495 |
| `sup2` | mask and direction; imitation of the optimised labels (v2 data), ±8° / ±10 % augmentation, AdamW | 0.776 | 0.775 / 0.835 / 0.712 / 0.862 / 0.795 / 0.842 |
| `res1` | as `sup2`, residual on the rule's knots; 4,000 imitation steps, then 1,500 soft-IoU steps (τ 0.05 → 0.02 mm, batch 256) on the 27,554 unlabelled strokes | 0.910 | 0.868 / 0.899 / 0.865 / 0.918 / 0.842 / 0.914 |
| `res1`, `GlyphWriter` | | | 0.923 / 0.935 / 0.884 / 0.962 / 0.910 / 0.939 |
| `res2`, `GlyphWriter` | `res1` and 1,200 more soft-IoU steps (τ 0.02 → 0.01 mm; best of 3,000 planned, stopped) | 0.917 | 0.926 / 0.941 / 0.889 / 0.968 / 0.908 / 0.934 |
| `smp1`, `GlyphWriter` | `SampledStrokeNet` width 64; 1,000 imitation steps, then 3,000 soft-IoU steps (τ 0.05 → 0.01 mm) on the 27,554 unlabelled strokes | 0.938 | 0.948 / 0.956 / 0.935 / 0.969 / 0.941 / 0.956 (mean 0.951) |
| `smp3`, `GlyphWriter` | `smp1`'s settings on the 58,107 unlabelled strokes (below) | 0.939 | 0.946 / 0.959 / 0.938 / 0.972 / 0.938 / 0.961 (mean 0.952) |
| `smp3c`, `GlyphWriter` | `smp3` and 3,000 more soft-IoU steps (learning rate 1e-4 → 1e-5, geometric; τ 0.01 mm) | 0.945 | 0.951 / 0.958 / 0.944 / 0.973 / 0.949 / 0.958 (mean 0.956) |

- `sup1`: on the validation strokes the prediction lay as far from the reversed label as from the label (invented
  strokes: 0.066 against 0.077), with random stroke directions in the data; training error 0.0003, validation
  0.005–0.066.
- `sup2`: the validation label error stops falling at 2,000 steps (0.0017) while the training error falls to 0.0003;
  the training strokes reach 0.817 against their labels' 0.900 (`runs/brush_learning/stroke_net/sup2/curves.png`).
- `res1`: in imitation the validation label error stops falling at 500 steps (0.00048) and the validation IoU at
  about 1,000 (0.845) while the training error keeps falling; in the soft-IoU steps the validation IoU rises from
  0.845 to 0.910 and still rises at the last step (`res1/curves.png`).
- `res1` on the 247 validation strokes (`res1/val_strokes.npz`): the network 0.910 against its labels' 0.900 and the
  base's 0.822. By source: invented 0.951, kai 0.916, xing 0.849. By median length: under 10 mm 0.859, 10–20 mm
  0.882, 20–35 mm 0.904, 35–60 mm 0.917, over 60 mm 0.942. The kai strokes' misses are bands one or two canvas pixels
  (0.25–0.5 mm) wide along the outline and the thin spikes and hook tips (`res1/val_worst_kai.png`).
- Ceiling of the output (`res1/oracle_knots.json`): the 247 validation strokes' 32 knots optimised directly through
  `StrokeRows` and the soft raster (Adam, 300 steps, τ 0.02 → 0.01 mm), from `res1`'s output, reach 0.974 exact IoU
  (invented 0.995, kai 0.971, xing 0.953), still rising at the last step; `res1` gives 0.910 on the same strokes and
  0.912 on as many training strokes.
- Mask input supersampled 4 times a side (`aa1`, otherwise `res1`'s settings, imitation 1,500 steps): validation IoU
  0.845 after imitation as `res1`; in the soft-IoU steps 0.877 / 0.881 / 0.885 / 0.889 at 300 / 400 / 500 / 600
  against `res1`'s 0.891 / 0.893 / 0.890 / 0.897 (stopped at 600).
- Head (`SampledStrokeNet`, the features at each base knot, against `StrokeNet`'s flattened features), imitation only
  (1,500 steps, the same data and augmentation): validation IoU 0.865 (width 32) and 0.866 (width 64) against
  `res1`'s 0.845; validation label error 0.00037 and 0.00038 against 0.00048.
- The validation strokes of the labelled data and the unlabelled strokes come from the same characters of the kai
  fonts (every 7th GB2312 level-1 character from the i-th): from `res1` on, the kai validation strokes are among the
  soft-IoU strokes (their labels unused). The six evaluation glyphs and the 64 held-out characters are in no data.
- Held-out glyphs: the 64 held-out characters looked up in Ma Shan Zheng, written by the network (`GlyphWriter`):
  `smp1` at 1,000 soft-IoU steps 0.937 mean (median 0.939, lowest 0.891 瓜; 12 of 64 at 0.95 or more) against the
  rule's 0.860; `smp1` at 3,000 0.942 (median 0.943, lowest 0.899 冻; 17 of 64 at 0.95 or more; its 505 strokes
  written alone 0.927). The lowest five (冻 郐 瓜 鸭 妮, 0.899–0.911): ink past the outer side of multi-turn strokes
  (the ear of 阝, the hook of 小) and short of tapered ends (`smp1/heldout/worst5.png`).
- `smp3` (`smp1`'s settings, the soft-IoU steps on 58,107 unlabelled strokes: kai 52,959 of the three kai fonts,
  every 2nd character each; xing 1,648; invented 3,500): validation IoU 0.939 at 3,000; the six glyphs 0.946 / 0.959
  / 0.938 / 0.972 / 0.938 / 0.961 (mean 0.952) against `smp1`'s 0.951; the 64 held-out glyphs 0.948 mean (median
  0.950, lowest 0.906 瓜; 33 of 64 at 0.95 or more; at least `smp1`'s on 56 of 64; its strokes written alone 0.936).
- Width 128 (`SampledStrokeNet`, imitation learning rate 1e-3): the imitation loss reached 73 at 200 steps and the
  validation IoU 0.769 at 1,000; at 3e-4, 0.856 at 400 and 0.866 at 1,000. With 1,500 imitation steps at 3e-4 and the soft-IoU
  steps on `smp3`'s data planned over 4,000 steps (learning rate 1e-4 → 1e-5, τ 0.05 → 0.01 mm; `smp4`, stopped
  at 1,800): validation IoU 0.922 / 0.929 at 1,000 / 1,800 against `smp3`'s 0.925 / 0.931 (width 64).
- `smp3c`: the validation IoU 0.938 → 0.945 over the 3,000 steps, flat at the end, the training strokes' 0.937 →
  0.944 (`smp3c/curves.png`); the 64 held-out glyphs 0.952 mean (median 0.953, lowest 0.909 瓜; 40 of 64 at 0.95 or
  more; at least `smp3`'s on 56 of 64; the five lowest 瓜 妮 鸭 厶 冻, 0.909–0.935). The checkpoint at 2,200 steps:
  0.951 on 61 of the glyphs against `smp3`'s 0.948 on them.
- The rule on the 64 held-out glyphs with its strokes joined as the network's are (`GlyphWriter`, the tip turned back
  before every stroke): 0.880 mean (median 0.881, lowest 0.822 阽; 1 of 64 at
  0.95 or more) against 0.860 with the tip carried over; `smp3c` is ahead of it on all 64. In the tiles the rule's
  ink runs to one side of many strokes, missing one edge and passing the other.
- Comparison of the designs (`compare/designs.png`): the mean IoU of the six glyphs and of the 64 held-out glyphs by
  design, and the six glyphs written by the rule, `sup2`, `res1`, `res1` with `GlyphWriter`, `smp1` and `smp3c`.
- The stroke model of the writing pipeline: `smp3c` (`runs/brush_learning/stroke_net/smp3c/net_best.pt`).
- `smp1`: the validation IoU 0.924 / 0.932 / 0.934 / 0.938 at 1,000 / 1,500 / 2,000 / 3,000 soft-IoU steps, the
  training strokes' within 0.003 of it (`smp1/curves.png`). `smp2` (two passes, otherwise `smp1`): 0.916 and 0.921
  at 500 and 1,000 against `smp1`'s 0.913 and 0.924 (stopped).
- Time per imitation step (batch 256): 0.066 s without augmentation; 0.28 s with augmentation on the CPU; 0.02 s with
  the inputs cached on the device and augmentation by `grid_sample`.
- Time per soft-IoU step: batch 32, 3.85 s (sim forward 1.55 s, backward 2.66 s); batch 128, 4.19 s; batch 256,
  5.91 s; batch 256 in length buckets, about 2 s alone, 3.2 s in `res1` with the evaluation every 100 steps
  (1,500 steps in 4,810 s, full canvas).
- Where a soft-IoU step's time goes (batch 256 of the unlabelled strokes, median length 60 mm, 75 rows, 8 sub-steps a
  row): the soft raster, each sub-step's footprint windows (the batch's largest footprint, about 110 × 110 pixels)
  evaluated element by element in float64. One window batch (256 footprints, 100 × 100 pixels), forward and
  backward: float64 4.5–11.5 ms, float32 compiled 0.64 ms. The masks were rasterised on the CPU at every step.
- `SoftBatch` (masks once per batch, fixed windows, no host sync) with the float32 raster against the earlier step,
  in one process on the same batch, the GPU shared with two training runs: 3.19 s against 7.12 s a step, the soft
  IoU equal to six digits. The windows of the 108 batches of the unlabelled strokes span 77–188 pixels.
- One such step under the profiler (GPU shared with two training runs): 572,790 CUDA kernels, their time 2.0 s in sum
  against 3.2 s of wall time unprofiled; most are the stepper's element-wise operations on (B,) tensors (`aten::mul`
  134k calls, 1.8 µs each).
