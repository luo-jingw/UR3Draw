"""Brush rows from glyph masks alone (`MaskWriter`): SVG files, font glyph rasters or per-stroke designs, normalised
into the canvas frame.

Usage: .venv/bin/python scripts/mask_write.py --out DIR [--svg A.svg ...] [--font-chars 武鸣] [--design D1 D2 ...]

- `--svg`: each file read by `GlyphSvg` (filled closed paths), rasterised at `SVG_RASTER` px, then `MaskNormaliser`.
- `--font-chars`: the `ma_shan_zheng:<char>` targets of `--pool` (the canvas rasters scheme D was scored on), through
  `MaskNormaliser` as well; only the mask is used, not the glyph's strokes or plan.
- `--design`: glyph design directories (`GlyphDesign`, one SVG per stroke in writing order), each a `StrokeSequence`
  (per-stroke masks and medians) written by `MaskWriter.write_sequences`; named after the directory.
- Writer: `MaskStrokeSettings()`, `MaskPathSettings()`, and scheme D's optimiser settings (`--iterations`, knots every
  `--knot-rows` rows, τ `--tau` → `--tau-final` mm, smoothness `--smooth` on twist and lean).
Writes `<out>/rows/<name>.npy` (T, 6 canvas mm), `<out>/masks/<name>.png` (the normalised mask),
`<out>/sheet.png` (per glyph: the mask with the strokes' centrelines and start points, the start rows' ink, the
optimised rows' ink; grey target, black ink inside, red ink outside) and `<out>/mask_write.json` (per glyph: strokes,
rows, per-stroke IoU start → best, glyph IoU start → best, seconds).
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ur3_draw.brush_learning.glyph_svg import GlyphSvg
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.mask_path_init import MaskPathSettings
from ur3_draw.brush_learning.mask_strokes import MaskStrokeSettings
from ur3_draw.brush_learning.mask_writer import MaskWriter
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, PX_PER_MM, MaskNormaliser
from ur3_draw.brush_learning.stroke_optimiser import StrokeSettings
from ur3_draw.brush_learning.stroke_sequence import StrokeSequence
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.glyph_design.glyph_design import GlyphDesign

REPO = Path(__file__).resolve().parents[1]
SVG_RASTER: int = 1024
FONT: str = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
COLOURS = [(220, 40, 40), (40, 120, 220), (30, 160, 80), (200, 120, 0), (150, 60, 200), (0, 150, 160), (120, 120, 0),
           (220, 0, 150)]


def ink_of(brush: BrushConfig, rows: np.ndarray, dev: torch.device) -> np.ndarray:
    stepper = GpuBrushStepper(brush, CANVAS_MM, 1, dev)
    r = torch.as_tensor(rows, dtype=torch.float64, device=dev)[None]
    stepper.reset(r[:, 0])
    for t in range(1, r.shape[1]):
        stepper.step(r[:, t] - stepper.pose6)
    return stepper.mask()[0].cpu().numpy().astype(bool)


def overlay(ink: np.ndarray, target: np.ndarray) -> Image.Image:
    img = np.full(ink.shape + (3,), 255, np.uint8)
    img[target] = (200, 200, 200)
    img[ink & target] = (25, 25, 25)
    img[ink & ~target] = (215, 60, 45)
    return Image.fromarray(img)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--svg", type=Path, nargs="*", default=[])
    p.add_argument("--font-chars", default="")
    p.add_argument("--design", type=Path, nargs="*", default=[])
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--iterations", type=int, default=240)
    p.add_argument("--knot-rows", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--tau-final", type=float, default=0.01)
    p.add_argument("--smooth", type=float, default=0.05, help="smoothness weight on twist and lean")
    args = p.parse_args()
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    normaliser = MaskNormaliser()
    names, masks = [], []
    for path in args.svg:
        names.append(path.stem)
        masks.append(normaliser.normalise(GlyphSvg.read(path.read_text()).mask(SVG_RASTER)).mask)
    if args.font_chars:
        by = {g.name: g for s in SOURCES for g in TrainingPool.load(args.pool)[s]}
        for c in args.font_chars:
            names.append(f"font_{c}")
            masks.append(normaliser.normalise(by[f"ma_shan_zheng:{c}"].target.astype(bool)).mask)
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    settings = replace(StrokeSettings(), iterations=args.iterations, knot_rows=args.knot_rows, tau_mm=args.tau,
                       tau_final_mm=args.tau_final, smooth=(0.0, 0.0, 0.0, args.smooth, args.smooth, args.smooth))
    writer = MaskWriter(brush, MaskStrokeSettings(), MaskPathSettings(), settings, dev)
    sequences = []
    for directory in args.design:
        d = GlyphDesign.load(directory)
        sequences.append(StrokeSequence.of([s.outline for s in d.strokes], [s.median for s in d.strokes]))
        names.append(directory.name)
        masks.append(sequences[-1].target)
    begun = time.time()
    results = (writer.write(masks[:len(masks) - len(sequences)]) if len(masks) > len(sequences) else []) \
        + (writer.write_sequences(sequences) if sequences else [])
    seconds = time.time() - begun
    font = ImageFont.truetype(FONT, 18)
    summary = {}
    tiles = []
    for name, mask, res in zip(names, masks, results):
        np.save(args.out / "rows" / f"{name}.npy", res.rows)
        Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(args.out / "masks" / f"{name}.png")
        start_ink = ink_of(brush, res.plan.rows, dev)
        best_ink = ink_of(brush, res.rows, dev)
        start_iou = float((start_ink & mask).sum() / max((start_ink | mask).sum(), 1))
        summary[name] = {"strokes": int(len(res.plan.outlines)), "rows": int(len(res.rows)),
                         "start_stroke_iou": np.round(res.start_stroke_iou, 4).tolist(),
                         "best_stroke_iou": np.round(res.best_stroke_iou, 4).tolist(),
                         "start_glyph_iou": start_iou, "best_glyph_iou": res.glyph_iou,
                         "seconds": seconds / len(names)}
        strokes_img = Image.fromarray(np.where(mask, 215, 255).astype(np.uint8)).convert("RGB")
        d = ImageDraw.Draw(strokes_img)
        idx = res.plan.stroke_index
        for k in range(len(res.plan.outlines)):
            pts = res.plan.rows[(idx == k) & (res.plan.rows[:, 2] > 0), :2] * PX_PER_MM - 0.5
            if len(pts) > 1:
                d.line([tuple(q) for q in pts], fill=COLOURS[k % len(COLOURS)], width=3)
                d.ellipse((pts[0, 0] - 4, pts[0, 1] - 4, pts[0, 0] + 4, pts[0, 1] + 4), fill=COLOURS[k % len(COLOURS)])
        row = [strokes_img, overlay(start_ink, mask), overlay(best_ink, mask)]
        tile = Image.new("RGB", (3 * mask.shape[1], mask.shape[0] + 30), "white")
        for i, im in enumerate(row):
            tile.paste(im, (i * mask.shape[1], 30))
        ImageDraw.Draw(tile).text((8, 4), f"{name}: strokes {len(res.plan.outlines)}, start IoU {start_iou:.3f}, "
                                          f"optimised {res.glyph_iou:.3f}", fill=(0, 0, 0), font=font)
        tiles.append(tile)
        print(name, json.dumps({k: v for k, v in summary[name].items() if "stroke_iou" not in k}), flush=True)
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "white")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    sheet.save(args.out / "sheet.png")
    (args.out / "mask_write.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                          "glyphs": summary}, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
