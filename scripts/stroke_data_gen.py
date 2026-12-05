"""Stroke network data from the design pipeline: per-stroke SVG designs, each stroke written alone by the optimiser.

Usage: .venv/bin/python scripts/stroke_data_gen.py --out DIR [--kai-chars 70] [--xing-chars 150] [--invented 430]
       [--iterations 60] [--batch 1024] [--knots 32] [--no-crop]

1. Designs (`GlyphDesign`, saved under `DIR/designs/<source>/<name>/`):
   - kai: `--kai-chars` characters from each of Ma Shan Zheng, LXGW WenKai and Make Me a Hanzi (Kai), font i taking
     every `--kai-stride`-th GB2312 level-1 character from the i-th (stride 7: a different slice for each);
   - xing: Zhi Mang Xing characters, kept when the design's union matches the font's outline at IoU >= `XING_MIN_IOU`
     (`DesignPreview`) and the writing-habit check flags nothing (`WritingHabitCheck`), up to `--xing-chars` kept;
   - invented: `--invented` glyphs of `InventedGlyphs` (seed 0).
   The evaluation and held-out characters stay out (`excluded`). With `--designs-from D`, the designs saved under
   `D/designs/` are read instead (sources from their directory names), e.g. to label the same strokes again.
2. Strokes: each design normalised as a `StrokeSequence`; each stroke its outline, median and mask.
3. Labels: each stroke alone, its `MaskPathInit` rows optimised by `StrokeOptimiser` (`--iterations`, knots every 2
   rows, τ 0.05 → 0.01 mm, smoothness 0.05 on twist and lean), in batches of `--batch` strokes of similar length; the
   best rows' pressed part resampled by arc length to `--knots` knots in the stroke's `StrokeFrame`. With cropping
   (the default), a batch runs on a square canvas of side the batch's largest stroke extent + 2 `CROP_MARGIN_MM`,
   rounded up to `CROP_STEP_MM` (at most the full canvas), each stroke shifted so that its bounding box starts
   `CROP_MARGIN_MM` from the corner, and its rows shifted back.
With `--no-labels` there is no optimisation: each sample's label and base are the rule's knots (`with_base`), for
fine-tuning through the brush, which needs no label.
Writes `DIR/strokes.npz` (`StrokeData`) and `DIR/labels.json` (per source: glyphs, strokes; per stroke the start and
best exact IoU; seconds).
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from glyph_sources.char_sets import CharSets
from glyph_sources.font_catalog import FONTS, TEMPLATE, FontCatalog
from glyph_sources.registered_font import RegistrationError
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from glyph_sources.stroke_types import StrokeTypeTable
from scripts.stroke_net_train import excluded
from ur3_draw.brush_learning.mask_path_init import MaskPathInit, MaskPathSettings
from ur3_draw.brush_learning.mask_strokes import MaskStroke
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, PX_PER_MM
from ur3_draw.brush_learning.stroke_frame import StrokeFrame
from ur3_draw.brush_learning.stroke_net_data import (StrokeData, StrokeDataBuilder, StrokeSample, resample_rows,
                                                      with_base)
from ur3_draw.brush_learning.stroke_optimiser import StrokeOptimiser, StrokeSettings
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.brush_learning.stroke_sequence import StrokeSequence
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.glyph_design.design_preview import DesignPreview
from ur3_draw.glyph_design.glyph_design import GlyphDesign
from ur3_draw.glyph_design.invented_glyph import InventedGlyphs, InventedGlyphSettings
from ur3_draw.glyph_design.writing_habit_check import WritingHabitCheck

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/glyph_sources"
BRUSH = REPO / "configs/brush_dragged_lean.json"
KAI_FONTS: tuple[str, ...] = ("ma_shan_zheng", "lxgw_wenkai", TEMPLATE.font)
XING_FONT: str = "zhi_mang_xing"
XING_MIN_IOU: float = 0.93
CHECK_PX: int = 400
CROP_MARGIN_MM: float = 12.0
CROP_STEP_MM: float = 10.0


def designs(a: argparse.Namespace) -> list[tuple[str, GlyphDesign]]:
    skip = excluded()
    source_set = GlyphSourceSet(DATA, [f.source.font for f in FONTS], None)
    covered = set(source_set.template.chars())
    chars = [c for c in CharSets.gb2312_level1() if c in covered and c not in skip]
    out: list[tuple[str, GlyphDesign]] = []
    for i, font in enumerate(KAI_FONTS):
        kept = 0
        for c in chars[i::a.kai_stride]:
            if kept == a.kai_chars:
                break
            try:
                out.append(("kai", GlyphDesign.of_glyph(source_set.glyph(font, c))))
                kept += 1
            except (RegistrationError, KeyError):
                continue
    table = StrokeTypeTable(DATA / "cnchar/stroke-order-jian.json", DATA / "cnchar/stroke-table.json")
    habits = WritingHabitCheck(table)
    reader = FontCatalog(DATA).reader(XING_FONT)
    preview = DesignPreview(CHECK_PX)
    kept = 0
    for c in chars[3::7]:
        if kept == a.xing_chars:
            break
        try:
            d = GlyphDesign.of_glyph(source_set.glyph(XING_FONT, c))
        except (RegistrationError, KeyError):
            continue
        reference = RingRasterizer(CHECK_PX).mask(list(reader.outline(c).rings))
        _, iou = preview.render(d, reference)
        if iou is None or iou < XING_MIN_IOU:
            continue
        if habits.check(d, source_set.glyph(TEMPLATE.font, c)).flagged():
            continue
        out.append(("xing", d))
        kept += 1
    rng = np.random.default_rng(0)
    invented = InventedGlyphs(InventedGlyphSettings())
    out += [("invented", invented.design(f"i{k:04d}", rng)) for k in range(a.invented)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kai-chars", type=int, default=70)
    p.add_argument("--kai-stride", type=int, default=7)
    p.add_argument("--xing-chars", type=int, default=150)
    p.add_argument("--invented", type=int, default=430)
    p.add_argument("--iterations", type=int, default=60)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--crop", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--designs-from", type=Path, default=None)
    p.add_argument("--no-labels", action="store_true")
    p.add_argument("--knots", type=int, default=32)
    a = p.parse_args()
    dev = torch.device("cuda")
    brush = BrushConfig.load(BRUSH)
    began = time.time()
    if a.designs_from is None:
        found = designs(a)
    else:
        found = [(d.parent.name, GlyphDesign.load(d)) for d in sorted((a.designs_from / "designs").glob("*/*"))]
    counts: dict[str, dict[str, int]] = {}
    strokes: list[tuple[str, np.ndarray, np.ndarray]] = []
    for source, d in found:
        if a.designs_from is None:
            d.save(a.out / "designs" / source / f"{d.source}_{d.char}")
        seq = StrokeSequence.of([s.outline for s in d.strokes], [s.median for s in d.strokes])
        for k, (o, m) in enumerate(zip(seq.outlines_mm, seq.medians_mm)):
            strokes.append((f"{source}:{d.source}:{d.char}#{k}", o, m))
        c = counts.setdefault(source, {"glyphs": 0, "strokes": 0})
        c["glyphs"] += 1
        c["strokes"] += len(d.strokes)
    print(json.dumps({"designs": counts, "seconds": round(time.time() - began)}), flush=True)
    if a.no_labels:
        builder = StrokeDataBuilder(GlyphSourceSet(DATA, [], None), brush, a.knots)
        plain = []
        for name, o, m in strokes:
            frame = StrokeFrame.of_outline(o)
            plain.append(StrokeSample(name=name, outline_mm=o, median_mm=m, frame=frame, knots=np.zeros((a.knots, 6))))
        samples = [replace(s, knots=s.base) for s in with_base(builder, plain)]
        StrokeData.save(a.out / "strokes.npz", samples)
        (a.out / "labels.json").write_text(json.dumps({"designs": counts, "labels": None,
                                                       "seconds": time.time() - began}) + "\n")
        print(json.dumps({"strokes": len(samples), "seconds": round(time.time() - began)}))
        return
    ps = MaskPathSettings()
    drag = brush.dragged
    init = MaskPathInit(ps, drag.k_width, drag.lag_touch * 1000.0, drag.k_lag, brush.max_depth * 1000.0)
    settings = replace(StrokeSettings(), iterations=a.iterations, knot_rows=2, tau_mm=0.05, tau_final_mm=0.01,
                       smooth=(0.0, 0.0, 0.0, 0.05, 0.05, 0.05))
    length = [float(np.linalg.norm(np.diff(m, axis=0), axis=1).sum()) for _, _, m in strokes]
    order = np.argsort(length)
    samples: list[StrokeSample] = []
    record: dict[str, list[float]] = {}
    for b in range(0, len(order), a.batch):
        chunk = [strokes[i] for i in order[b:b + a.batch]]
        side = CANVAS_MM
        shifts = [np.zeros(2) for _ in chunk]
        if a.crop:
            extent = max(float((o.max(axis=0) - o.min(axis=0)).max()) for _, o, _ in chunk)
            side = min(float(np.ceil((extent + 2 * CROP_MARGIN_MM) / CROP_STEP_MM) * CROP_STEP_MM), CANVAS_MM)
            shifts = [CROP_MARGIN_MM - o.min(axis=0) if side < CANVAS_MM else np.zeros(2) for _, o, _ in chunk]
        raster = RingRasterizer(int(round(side * PX_PER_MM)))
        plans, masks = [], []
        for (_, o, m), shift in zip(chunk, shifts):
            mask = raster.mask([(o + shift) / side])
            plans.append(init.plan([MaskStroke(centreline_mm=m + shift, region=mask)], mask, PX_PER_MM))
            masks.append(mask)
        res = StrokeOptimiser(brush, side, settings, dev).run(
            [q.rows for q in plans], [StrokeSegments.of(q.stroke_index) for q in plans], [q.outlines for q in plans],
            masks)
        for (name, o, m), rows, shift, s0, s1 in zip(chunk, res.rows, shifts, res.start_iou, res.best_iou):
            frame = StrokeFrame.of_outline(o)
            rows = rows.copy()
            rows[:, :2] -= shift
            pressed = rows[ps.descend_rows:len(rows) - ps.lift_rows]
            samples.append(StrokeSample(name=name, outline_mm=o, median_mm=m, frame=frame,
                                        knots=frame.to_norm(resample_rows(pressed, a.knots))))
            record[name] = [float(s0[0]), float(s1[0])]
        mean = np.nanmean(np.array(list(record.values())), axis=0)
        print(f"labels {len(samples)}/{len(strokes)} (canvas {side:.0f} mm): start {mean[0]:.3f} -> best {mean[1]:.3f} "
              f"({time.time() - began:.0f} s)", flush=True)
    StrokeData.save(a.out / "strokes.npz", samples)
    (a.out / "labels.json").write_text(json.dumps({"designs": counts, "iterations": a.iterations,
                                                   "seconds": time.time() - began, "strokes": record},
                                                  ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
