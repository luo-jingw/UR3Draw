"""Glyphs written by the stroke network against the rule start rows and a short refinement (`docs/stroke_net.md`).

Usage: .venv/bin/python scripts/stroke_net_eval.py --net DIR/net.pt --out DIR [--design D ...] [--chars 鸣义]
       [--refine 30] [--device cpu] [--em-mm 45]

Glyphs: glyph design directories (`GlyphDesign`) and characters looked up in `--font` (Make Me a Hanzi strokes
registered onto it), each a `StrokeSequence`. Per glyph and method, the glyph's rows replayed by the exact stepper
(`GpuBrushStepper`); IoU of the whole glyph against the union of the stroke masks:
- rule: `MaskPathInit` from the strokes' medians (needs the medians);
- net: `StrokeNet` on each stroke's mask and the design's writing direction (its median), and the size
  (`StrokeFrame`), for a residual network also the rule's knots (`StrokeDataBuilder.label`), its knots to rows
  (`StrokeRows`), the strokes written in order by `GlyphWriter` (the tip turned back to a fresh brush's in the air);
- net + refine (only with `--refine` > 0): the net's rows through `StrokeOptimiser` for `--refine` iterations per
  stroke (τ 0.05 → 0.01 mm, knots every 2 rows, smoothness 0.05 on twist and lean).
Also the network's per-stroke IoU, each stroke written alone from a fresh brush (the glyph's strokes as one batch),
the seconds per method and `net_replay_px`, the pixels where the net's rows replayed from a reset differ from
`GlyphWriter`'s ink.
Writes `<out>/eval.json`, `<out>/sheet.png` (per glyph: target, rule, net[, net + refine]; grey target, black ink
inside, red outside) and `<out>/rows/<glyph>_net.npy` (and `_refine.npy`).
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from glyph_sources.font_catalog import FONTS
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.glyph_writer import GlyphWriter
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.mask_path_init import MaskPathInit, MaskPathSettings
from ur3_draw.brush_learning.mask_strokes import MaskStroke
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, EM_MM, PX_PER_MM
from ur3_draw.brush_learning.stroke_frame import StrokeFrame, StrokeRows
from ur3_draw.brush_learning.sampled_stroke_net import SampledStrokeNet
from ur3_draw.brush_learning.stroke_net import StrokeNet
from ur3_draw.brush_learning.stroke_net_data import StrokeDataBuilder, StrokeSample
from ur3_draw.brush_learning.stroke_net_trainer import StrokeNetTrainer
from ur3_draw.brush_learning.stroke_optimiser import StrokeOptimiser, StrokeSettings
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.brush_learning.stroke_sequence import StrokeSequence
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.glyph_design.glyph_design import GlyphDesign

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/glyph_sources"
BRUSH = REPO / "configs/brush_dragged_lean.json"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def ink(brush: BrushConfig, rows: np.ndarray, dev: torch.device) -> np.ndarray:
    s = GpuBrushStepper(brush, CANVAS_MM, 1, dev)
    r = torch.as_tensor(rows, dtype=torch.float64, device=dev)[None]
    s.reset(r[:, 0])
    for t in range(1, r.shape[1]):
        s.step(r[:, t] - s.pose6)
    return s.mask()[0].cpu().numpy()


def overlay(a: np.ndarray, target: np.ndarray) -> Image.Image:
    img = np.full(a.shape + (3,), 255, np.uint8)
    img[target] = (200, 200, 200)
    img[a & target] = (25, 25, 25)
    img[a & ~target] = (215, 60, 45)
    return Image.fromarray(img)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--net", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--design", type=Path, nargs="*", default=[])
    p.add_argument("--chars", default="")
    p.add_argument("--font", default="ma_shan_zheng")
    p.add_argument("--refine", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--em-mm", type=float, default=EM_MM, help="the glyph's em box (its longer side), mm")
    a = p.parse_args()
    dev = torch.device(a.device)
    brush = BrushConfig.load(BRUSH)
    saved = torch.load(a.net, map_location=dev)
    if saved.get("arch", "flat") == "sampled":
        net = SampledStrokeNet(saved["knots"], saved["width"], saved["supersample"], saved.get("passes", 1))
    else:
        net = StrokeNet(saved["knots"], saved["width"], saved.get("residual", False), saved.get("supersample", 1))
    net = net.to(dev).eval()
    net.load_state_dict(saved["state"])
    ps = MaskPathSettings()
    builder = StrokeDataBuilder(GlyphSourceSet(DATA, [], None), brush, saved["knots"])
    srows = StrokeRows(ps.row_mm, ps.air_mm, ps.descend_rows, ps.lift_rows)
    writer = GlyphWriter(brush, CANVAS_MM, ps.air_mm, ps.air_step_mm, dev)
    predictor = StrokeNetTrainer(net, brush, srows, dev)
    drag = brush.dragged
    rule = MaskPathInit(ps, drag.k_width, drag.lag_touch * 1000.0, drag.k_lag, brush.max_depth * 1000.0)
    glyphs: list[tuple[str, StrokeSequence]] = []
    for d in a.design:
        g = GlyphDesign.load(d)
        glyphs.append((d.name, StrokeSequence.of([s.outline for s in g.strokes], [s.median for s in g.strokes],
                                                 a.em_mm)))
    if a.chars:
        source_set = GlyphSourceSet(DATA, [f.source.font for f in FONTS], None)
        for c in a.chars:
            g = source_set.glyph(a.font, c)
            glyphs.append((c, StrokeSequence.of([s.outline for s in g.strokes], [s.median for s in g.strokes], a.em_mm)))
    (a.out / "rows").mkdir(parents=True, exist_ok=True)
    result: dict[str, dict] = {}
    tiles = []
    for name, seq in glyphs:
        t0 = time.time()
        strokes = [MaskStroke(centreline_mm=m, region=r) for m, r in zip(seq.medians_mm, seq.masks)]
        rule_rows = rule.plan(strokes, seq.target, PX_PER_MM).rows
        t_rule = time.time() - t0
        t0 = time.time()
        frames = [StrokeFrame.of_outline(o) for o in seq.outlines_mm]
        samples = [StrokeSample(name=f"{name}#{k}", outline_mm=o, median_mm=m, frame=f,
                                knots=np.zeros((saved["knots"], 6)),
                                base=builder.label(o, m, f) if net.residual else None)
                   for k, (o, m, f) in enumerate(zip(seq.outlines_mm, seq.medians_mm, frames))]
        with torch.no_grad():
            knots = predictor.predict(samples).to(torch.float64)
        per_stroke = [srows.rows(f.to_mm(k)).cpu().numpy() for f, k in zip(frames, knots)]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_net = time.time() - t0
        written = writer.write(per_stroke)
        net_rows, index = written.rows, written.index
        t_max = max(len(r) for r in per_stroke)
        padded = np.stack([np.concatenate([r, np.repeat(r[-1:], t_max - len(r), 0)]) for r in per_stroke])
        alone = GpuBrushStepper(brush, CANVAS_MM, len(per_stroke), dev).replay_iou(
            torch.as_tensor(padded, device=dev), torch.tensor([len(r) for r in per_stroke], device=dev),
            torch.as_tensor(np.stack(seq.masks), device=dev)).cpu().numpy()
        methods = [("rule", rule_rows), ("net", net_rows)]
        np.save(a.out / "rows" / f"{name}_net.npy", net_rows)
        t_refine = 0.0
        if a.refine > 0:
            t0 = time.time()
            settings = replace(StrokeSettings(), iterations=a.refine, knot_rows=2, tau_mm=0.05, tau_final_mm=0.01,
                               smooth=(0.0, 0.0, 0.0, 0.05, 0.05, 0.05))
            refined = StrokeOptimiser(brush, CANVAS_MM, settings, dev).run(
                [net_rows], [StrokeSegments.of(index)], [seq.masks], [seq.target]).rows[0]
            t_refine = time.time() - t0
            np.save(a.out / "rows" / f"{name}_refine.npy", refined)
            methods.append(("refine", refined))
        inks = {k: ink(brush, r, dev) for k, r in methods}
        result[name] = {"strokes": len(per_stroke), "rule_iou": iou(inks["rule"], seq.target),
                        "net_iou": iou(inks["net"], seq.target),
                        "net_stroke_iou_alone": np.round(alone, 4).tolist(), "rule_s": t_rule, "net_s": t_net,
                        "net_replay_px": int((inks["net"] != written.ink).sum())}
        if a.refine > 0:
            result[name].update(refine_iou=iou(inks["refine"], seq.target), refine_s=t_refine,
                                refine_iterations=a.refine)
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result[name].items()
                                if k != "net_stroke_iou_alone"}), flush=True)
        font = ImageFont.truetype(FONT, 18)
        panels = [Image.fromarray(np.where(seq.target, 40, 255).astype(np.uint8)).convert("RGB"),
                  overlay(inks["rule"], seq.target), overlay(inks["net"], seq.target)]
        captions = ["mask", f"rule {result[name]['rule_iou']:.3f}", f"net {result[name]['net_iou']:.3f} "
                    f"({t_net * 1000:.0f} ms)"]
        if a.refine > 0:
            panels.append(overlay(inks["refine"], seq.target))
            captions.append(f"net + {a.refine} it {result[name]['refine_iou']:.3f} ({t_refine:.0f} s)")
        tile = Image.new("RGB", (len(panels) * 400, 430), "white")
        for i, (im, cap) in enumerate(zip(panels, captions)):
            tile.paste(im, (i * 400, 30))
            ImageDraw.Draw(tile).text((i * 400 + 8, 4), f"{name}: {cap}", fill=(0, 0, 0), font=font)
        tiles.append(tile)
    sheet = Image.new("RGB", (tiles[0].width, 430 * len(tiles)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, (0, 430 * i))
    sheet.save(a.out / "sheet.png")
    (a.out / "eval.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
