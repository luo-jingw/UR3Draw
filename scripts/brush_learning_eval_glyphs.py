"""Evaluate stroke controllers on whole glyphs in the brush stepper: Make Me a Hanzi characters (medians as
references), characters of other scripts from LXGW WenKai outlines and invented glyphs (`PseudoGlyphs`), both split
by the skeleton (`SkeletonStrokes`). Em box 70 mm at canvas offset 15 mm on a 100 mm canvas, 4 px/mm.

Controllers: `naive` (`CentrelineFollower`, aim 4, 2 mm per step) and one `StrokeActor` per `--actor NAME=PATH`.
Writes `--out/glyphs.json` (per glyph and controller: IoU, precision, recall, steps, strokes; means per set) and one
sheet per set, `--out/glyphs_<set>.png` (rows: controllers; target grey, ink inside black, outside red; the first row
shows the skeleton references in blue over the target).

Usage: .venv/bin/python scripts/brush_learning_eval_glyphs.py --out runs/brush_learning/eval/glyphs_v1 \
    --actor bc=runs/brush_learning/policy/bc_v1/actor.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.glyph_rollout import GlyphRollout
from ur3_draw.brush_learning.glyph_strokes import GlyphTask, GlyphTaskBuilder
from ur3_draw.brush_learning.policy_rollout import ActorController, CentrelineFollower, StrokeController
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.stroke_policy import load_actor
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
TILE = 150


def tile(mask: np.ndarray | None, glyph: GlyphTask, px_per_mm: float) -> Image.Image:
    img = np.full((*glyph.target.shape, 3), 255, np.uint8)
    img[glyph.target] = (205, 205, 205)
    if mask is not None:
        img[mask & glyph.target] = (20, 20, 20)
        img[mask & ~glyph.target] = (225, 50, 50)
    im = Image.fromarray(img)
    if mask is None:
        d = ImageDraw.Draw(im)
        for task in glyph.strokes:
            pts = [tuple(p * px_per_mm) for p in task.reference]
            d.line(pts, fill=(40, 90, 220), width=3)
            d.ellipse([pts[0][0] - 5, pts[0][1] - 5, pts[0][0] + 5, pts[0][1] + 5], fill=(40, 160, 60))
    return im.resize((TILE, TILE))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi", default="中国人文字书法学写画山水")
    parser.add_argument("--other", default="ABRSag&3ΩЖあク")
    parser.add_argument("--other-font", default="lxgw_wenkai")
    parser.add_argument("--pseudo", type=int, default=8)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--actor", action="append", default=[])
    args = parser.parse_args()
    device = torch.device("cuda")
    stepper = BrushStepper(BrushConfig.load(args.brush), CANVAS_MM)
    builder = GlyphTaskBuilder(CANVAS_MM, stepper.px_per_mm, EM_MM, ORIGIN_MM)
    catalog = FontCatalog(args.glyph_data)
    hanzi = MakeMeAHanziSource(catalog.path(catalog.template()))
    reader = catalog.reader(args.other_font)
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, stepper.px_per_mm, EM_MM, ORIGIN_MM)
    rng = np.random.default_rng(11)
    sets = {"hanzi": [builder.from_glyph(hanzi.glyph(c)) for c in args.hanzi],
            "other": [builder.from_rings(f"{args.other_font}:{c}", reader.outline(c).rings) for c in args.other],
            "pseudo": [builder.from_mask(f"pseudo:{i}", pseudo.mask(rng)) for i in range(args.pseudo)]}
    controllers: dict[str, StrokeController] = {"naive": CentrelineFollower(stepper.px_per_mm, 2.0, 4)}
    for spec in args.actor:
        name, path = spec.split("=", 1)
        controllers[name] = ActorController(load_actor(Path(path), device), device)
    rollout = GlyphRollout(stepper)
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, list[dict[str, object]]]] = {}
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for set_name, glyphs in sets.items():
        results[set_name] = {name: [] for name in controllers}
        rows = [[tile(None, g, stepper.px_per_mm) for g in glyphs]]
        for name, controller in controllers.items():
            row = []
            for g in glyphs:
                rec = rollout.run(g, controller)
                results[set_name][name].append({"glyph": g.name, "strokes": len(g.strokes), "iou": rec.score.iou,
                                                "precision": rec.score.precision, "recall": rec.score.recall,
                                                "steps": rec.steps})
                row.append(tile(rec.mask, g, stepper.px_per_mm))
            rows.append(row)
            r = results[set_name][name]
            summary.setdefault(set_name, {})[name] = {
                "iou_mean": float(np.mean([x["iou"] for x in r])),
                "precision_mean": float(np.mean([x["precision"] for x in r])),
                "recall_mean": float(np.mean([x["recall"] for x in r]))}
            print(set_name, name, {k: round(v, 3) for k, v in summary[set_name][name].items()}, flush=True)
        labels = ["strokes"] + list(controllers)
        sheet = Image.new("RGB", (80 + TILE * len(glyphs), TILE * len(rows)), "white")
        draw = ImageDraw.Draw(sheet)
        for r, (label, row) in enumerate(zip(labels, rows)):
            draw.text((4, r * TILE + TILE // 2), label, fill=(0, 0, 0))
            for c, im in enumerate(row):
                sheet.paste(im, (80 + c * TILE, r * TILE))
        sheet.save(args.out / f"glyphs_{set_name}.png")
    (args.out / "glyphs.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "summary": summary, "rows": results}, indent=1,
                                                     ensure_ascii=False))


if __name__ == "__main__":
    main()
