"""Per-stroke teachers: glyph rows optimised stroke by stroke in writing order (`StrokeOptimiser`), each stroke against
its own outline from the brush state the earlier, already optimised strokes leave.

Glyphs: the evaluation sets (`evaluation_glyphs`) of the characters `--hanzi` of `--hanzi-font`, the LXGW WenKai
characters `--other` and `--pseudo` invented glyphs (the last two with the skeleton's strokes), or with `--pool` the
training hanzi of the pool (`--pool-slice` of those before the last `--validation`, less the names of `--exclude`, only
the names of `--include` if given); stroke outlines from the glyph's strokes (`stroke_targets`, or with
`--targets own_width` each stroke at its own width through the crossings, `OwnWidthTargets`). Start rows: the
planner's, a saved `FoveaActor`'s commanded poses (`--init-policy`), or saved rows (`--init-rows DIR/<glyph>.npy`).
`--glyph-batch` glyphs at a time in order of length.
Writes `--out/rows/<glyph>.npy` and `--out/stroke_teachers.json` (per glyph: the stroke areas, the per-stroke exact
IoU of the start rows and of the best rows, the whole-glyph IoU of the start and the best rows, seconds), after every
batch; `--resume` skips the glyphs already there.

Usage: .venv/bin/python scripts/brush_learning_stroke_teachers.py --out runs/brush_learning/six_axis/rl/stroke_eval \\
    --hanzi 中国人
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from scripts.brush_learning_ceiling import fovea_rows
from ur3_draw.brush_learning.eval_sets import evaluation_glyphs
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.own_width_targets import OwnWidthTargets
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.stroke_optimiser import StrokeOptimiser, StrokeSettings
from ur3_draw.brush_learning.stroke_score import MIN_STROKE_PX, stroke_targets
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.brush_learning.training_pool import TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="")
    p.add_argument("--pseudo", type=int, default=0)
    p.add_argument("--pool", type=Path, default=None)
    p.add_argument("--pool-slice", default="0:100000")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--exclude", type=Path, default=None, help="JSON file whose 'glyphs' are left out")
    p.add_argument("--include", type=Path, default=None, help="JSON file whose 'glyphs' are the only ones kept")
    p.add_argument("--init-policy", type=Path, default=None)
    p.add_argument("--init-rows", type=Path, default=None)
    p.add_argument("--glyph-batch", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    defaults = StrokeSettings()
    p.add_argument("--iterations", type=int, default=defaults.iterations)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--knot-rows", type=int, default=defaults.knot_rows)
    p.add_argument("--tau", type=float, default=defaults.tau_mm)
    p.add_argument("--tau-final", type=float, default=None, help="soft-raster width at the last iteration (--tau)")
    p.add_argument("--relax", type=float, default=defaults.relax_mm)
    p.add_argument("--smooth", type=float, nargs="+", default=list(defaults.smooth),
                   help="smoothness weight per axis (x y depth twist lean_x lean_y), or one for all axes")
    p.add_argument("--targets", choices=["registered", "own_width"], default="registered",
                   help="stroke outlines: the registered ones, or each stroke at its own width through crossings")
    args = p.parse_args()
    if len(args.smooth) not in (1, 6):
        p.error("--smooth takes 1 or 6 values")
    smooth = tuple(args.smooth * 6 if len(args.smooth) == 1 else args.smooth)
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    stroke_glyph: dict[str, Glyph] = {}
    if args.pool is not None:
        sources = GlyphSourceSet(args.glyph_data, [args.hanzi_font], None)
        a, b = (int(x) for x in args.pool_slice.split(":"))
        glyphs = TrainingPool.load(args.pool)["hanzi"][:-args.validation][a:b]
        if args.exclude is not None:
            excluded = set(json.loads(args.exclude.read_text())["glyphs"])
            glyphs = [g for g in glyphs if g.name not in excluded]
        if args.include is not None:
            included = set(json.loads(args.include.read_text())["glyphs"])
            glyphs = [g for g in glyphs if g.name in included]
        stroke_glyph = {g.name: sources.glyph(args.hanzi_font, g.name.split(":", 1)[1]) for g in glyphs}
    else:
        glyphs = []
        sets = evaluation_glyphs(builder.tasks.px_per_mm, args.glyph_data, args.hanzi_font, args.hanzi, args.other,
                                 args.pseudo)
        for src, mask in (x for v in sets.values() for x in v):
            g = builder.build(src) if mask is None else builder.build(src, name=src.char, target=mask)
            glyphs.append(g)
            stroke_glyph[g.name] = src
    saved = args.out / "stroke_teachers.json"
    result = json.loads(saved.read_text())["glyphs"] if args.resume and saved.exists() else {}
    glyphs = [g for g in glyphs if g.name not in result]
    if args.init_rows is not None:
        glyphs = [replace(g, rows=np.load(args.init_rows / f"{g.name.replace(':', '_')}.npy")) for g in glyphs]
    elif args.init_policy is not None:
        glyphs = [replace(g, rows=r) for g, r in zip(glyphs, fovea_rows(args.init_policy, brush, glyphs,
                                                                         args.glyph_batch))]
    print(f"{len(result)} glyphs done, {len(glyphs)} to optimise", flush=True)
    settings = replace(defaults, iterations=args.iterations, lr=args.lr, knot_rows=args.knot_rows, tau_mm=args.tau,
                       tau_final_mm=args.tau if args.tau_final is None else args.tau_final, relax_mm=args.relax,
                       smooth=smooth)
    opt = StrokeOptimiser(brush, CANVAS_MM, settings, dev)
    order = sorted(range(len(glyphs)), key=lambda i: len(glyphs[i].rows))
    for c in range(0, len(order), args.glyph_batch):
        chunk: list[PlannedGlyph] = [glyphs[i] for i in order[c:c + args.glyph_batch]]
        outlines = [np.stack(stroke_targets(stroke_glyph[g.name], builder.tasks) if args.targets == "registered"
                             else OwnWidthTargets().build(stroke_glyph[g.name], builder.tasks)) for g in chunk]
        gt = GlyphTensors.of(chunk, dev)
        start_glyph = GpuBrushStepper(brush, CANVAS_MM, len(chunk), dev).replay_iou(gt.rows, gt.lengths,
                                                                                     gt.targets).cpu().numpy()
        begun = time.time()
        res = opt.run([g.rows for g in chunk], [StrokeSegments.of(g.stroke_index) for g in chunk], outlines,
                      [g.target for g in chunk])
        seconds = time.time() - begun
        for j, g in enumerate(chunk):
            area = outlines[j].reshape(len(outlines[j]), -1).sum(-1)
            big = area >= MIN_STROKE_PX
            result[g.name] = {"stroke_px": area.tolist(), "start_stroke_iou": res.start_iou[j].tolist(),
                              "best_stroke_iou": res.best_iou[j].tolist(),
                              "start_glyph_iou": float(start_glyph[j]), "best_glyph_iou": float(res.glyph_iou[j]),
                              "rows": len(g.rows), "seconds": seconds / len(chunk)}
            np.save(args.out / "rows" / f"{g.name.replace(':', '_')}.npy", res.rows[j])
            print(f"{g.name}: strokes {np.nanmean(res.start_iou[j][big]):.4f} -> {np.nanmean(res.best_iou[j][big]):.4f}"
                  f", glyph {start_glyph[j]:.4f} -> {res.glyph_iou[j]:.4f}", flush=True)
        print(f"batch of {len(chunk)} glyphs ({len(chunk[0].rows)}-{len(chunk[-1].rows)} rows) in {seconds:.0f} s",
              flush=True)
        saved.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "glyphs": result}, indent=1,
                                    ensure_ascii=False))


if __name__ == "__main__":
    main()
