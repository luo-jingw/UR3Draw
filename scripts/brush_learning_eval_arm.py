"""Run stroke controllers closed-loop on the UR3 in MuJoCo (`ArmBrushStepper`) and, for the same glyphs, under ideal
tracking (`BrushStepper`), and compare the ink.

Glyphs: `--hanzi` (Make Me a Hanzi), `--other` (LXGW WenKai, skeleton strokes) and `--pseudo` invented glyphs (seed
11, as `brush_learning_eval_glyphs.py`); em box 70 mm centred on the paper. Controllers: `naive` and one `StrokeActor`
per `--actor NAME=PATH`. Writes `--out/arm.json` (per glyph and controller: IoU, precision, recall under ideal tracking
and on the arm, steps, mean and 95th-percentile tracking errors in xy and depth on pressed steps) and
`--out/arm.png` (rows: ideal and arm per controller).

Usage: MUJOCO_GL=egl .venv/bin/python scripts/brush_learning_eval_arm.py --out runs/brush_learning/eval/arm_v1 \
    --actor bptt=runs/brush_learning/policy/bptt_v2/best_actor.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.glyph_rollout import GlyphRollout
from ur3_draw.brush_learning.glyph_strokes import GlyphTask, GlyphTaskBuilder
from ur3_draw.brush_learning.policy_rollout import ActorController, CentrelineFollower, StrokeController
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.stroke_policy import load_actor
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
TILE = 150
CAMERA = (64, 64)


def tile(mask: np.ndarray, glyph: GlyphTask) -> Image.Image:
    img = np.full((*glyph.target.shape, 3), 255, np.uint8)
    img[glyph.target] = (205, 205, 205)
    img[mask & glyph.target] = (20, 20, 20)
    img[mask & ~glyph.target] = (225, 50, 50)
    return Image.fromarray(img).resize((TILE, TILE))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    parser.add_argument("--hanzi", default="中文书法永")
    parser.add_argument("--other", default="ABag&Жあ")
    parser.add_argument("--pseudo", type=int, default=3)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--command-delay", type=int, default=0)
    parser.add_argument("--anchor", choices=["commanded", "actual"], default="actual",
                        help="the pose an action moves from on the arm (ArmBrushStepper)")
    parser.add_argument("--actor", action="append", default=[])
    args = parser.parse_args()
    device = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    ideal = BrushStepper(brush, CANVAS_MM)
    cell = Workcell(REPO, brush)
    rig = DrawingRig.build(cell, 1, cell.backend_config(CAMERA, CAMERA, args.command_delay), "brush")
    arm = ArmBrushStepper(rig, cell, CANVAS_MM, args.anchor)
    builder = GlyphTaskBuilder(CANVAS_MM, ideal.px_per_mm, EM_MM, ORIGIN_MM)
    catalog = FontCatalog(args.glyph_data)
    hanzi = MakeMeAHanziSource(catalog.path(catalog.template()))
    reader = catalog.reader("lxgw_wenkai")
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, ideal.px_per_mm, EM_MM, ORIGIN_MM)
    rng = np.random.default_rng(11)
    glyphs = ([builder.from_glyph(hanzi.glyph(c)) for c in args.hanzi]
              + [builder.from_rings(f"lxgw_wenkai:{c}", reader.outline(c).rings) for c in args.other]
              + [builder.from_mask(f"pseudo:{i}", pseudo.mask(rng)) for i in range(args.pseudo)])
    controllers: dict[str, StrokeController] = {"naive": CentrelineFollower(ideal.px_per_mm, 2.0, 4)}
    for spec in args.actor:
        name, path = spec.split("=", 1)
        controllers[name] = ActorController(load_actor(Path(path), device), device)
    rows, tiles = [], {}
    for name, controller in controllers.items():
        tiles[name] = {"ideal": [], "arm": []}
        for g in glyphs:
            rec_ideal = GlyphRollout(ideal).run(g, controller)
            arm.errors = []
            errors: list[tuple[float, float]] = []
            rollout = GlyphRollout(arm)
            rec_arm = rollout.run(g, controller)
            errors = arm.errors
            xy = np.array([e[0] for e in errors]) if errors else np.zeros(1)
            dz = np.array([e[1] for e in errors]) if errors else np.zeros(1)
            rows.append({"controller": name, "glyph": g.name, "ideal_iou": rec_ideal.score.iou,
                         "arm_iou": rec_arm.score.iou, "arm_precision": rec_arm.score.precision,
                         "arm_recall": rec_arm.score.recall, "ideal_steps": rec_ideal.steps,
                         "arm_steps": rec_arm.steps, "track_xy_mm_mean": float(xy.mean()),
                         "track_xy_mm_p95": float(np.percentile(xy, 95)), "track_depth_mm_mean": float(dz.mean())})
            print(rows[-1], flush=True)
            tiles[name]["ideal"].append(tile(rec_ideal.mask, g))
            tiles[name]["arm"].append(tile(rec_arm.mask, g))
    summary = {}
    for name in controllers:
        r = [x for x in rows if x["controller"] == name]
        summary[name] = {k: float(np.mean([x[k] for x in r])) for k in
                         ("ideal_iou", "arm_iou", "arm_precision", "arm_recall", "track_xy_mm_mean",
                          "track_depth_mm_mean")}
        print(name, {k: round(v, 3) for k, v in summary[name].items()})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "arm.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                   "summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    labels = [(n, m) for n in controllers for m in ("ideal", "arm")]
    sheet = Image.new("RGB", (110 + TILE * len(glyphs), TILE * len(labels)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (n, m) in enumerate(labels):
        draw.text((4, r * TILE + TILE // 2), f"{n} {m}", fill=(0, 0, 0))
        for c, im in enumerate(tiles[n][m]):
            sheet.paste(im, (110 + c * TILE, r * TILE))
    sheet.save(args.out / "arm.png")


if __name__ == "__main__":
    main()
