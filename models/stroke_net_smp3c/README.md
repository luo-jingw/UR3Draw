# Stroke network `smp3c`

The stroke model of the brush writing pipeline (`docs/stroke_net.md`): from a stroke's mask (its outline and median,
`StrokeSequence`) it predicts the brush rows (x, y, depth, twist, lean x, lean y per row, canvas mm) that write it
with the simulated brush (`configs/brush_dragged_lean.json`).

- File: `net_best.pt` (14.5 MB; sha256 `8547141d649ca9f1…`), a dict: `state` (the `SampledStrokeNet` state dict),
  `knots` 32, `width` 64, `arch` "sampled", `supersample` 1, `passes` 1, `residual` True. Loaded by
  `scripts/stroke_net_eval.py`.
- Training (`docs/stroke_net.md`, row `smp3c`): `smp3` (1,000 imitation steps, then 3,000 soft-IoU steps on 58,107
  unlabelled strokes) and 3,000 more soft-IoU steps (learning rate 1e-4 → 1e-5, τ 0.01 mm). Validation IoU 0.945;
  64 held-out glyphs 0.952 mean.
- Training data: strokes from Make Me a Hanzi (Arphic Public License) and SIL OFL fonts (`docs/glyph_sources.md`).

Use (the glyph data first: `bash scripts/fetch_glyph_data.sh`, pinned versions, checked by sha256):

    .venv/bin/python scripts/stroke_net_eval.py --net models/stroke_net_smp3c/net_best.pt --out OUT \
        --design real_arm/examples/designs/永_msz --em-mm 45

writes `OUT/rows/永_msz_net.npy`, the rows `scripts/real_brush_plan.py` turns into a real-arm plan (`real_arm/`).
From a fresh copy of the repository this reproduces `real_arm/examples/rows/` exactly (all three 永, largest
difference 0.0; simulated IoU 永_kai 0.959, 永_msz 0.951, 永_xing 0.755).
