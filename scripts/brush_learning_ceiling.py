"""Per-glyph ceiling of plan corrections: evolution strategies on smooth 6-axis row offsets, judged in the true stepper.

For every glyph of the named evaluation sets (`--hanzi`, `--other`, `--pseudo`), or with `--pool PATH` of the training
pool (`TrainingPool`; `--pool-slice A:B` of each source's training glyphs, or of its last `--validation` glyphs with
`--pool-validation`; glyphs named in `--exclude`, a JSON file with a `glyphs` list, are left out), from the planner's
rows, or with `--program PATTERN` from a stroke program (`{font}`, `{char}`; scheme B's rounds) for the hanzi that have
one, or with `--init-policy PATH` from the commanded poses of a plan-residual policy's rollout (`load_plan_controller`,
or for a `FoveaActor` the GPU rollout, `GpuPlanRollout`; the search then refines the policy's corrections, as expert
iteration), or with `--init-rows DIR` from saved rows (`DIR/<glyph>.npy`, e.g. an earlier search's best; glyphs without
are left out): the offsets are knots every `--knot-rows` rows, linear in between, in units of `--scale` (x, y, depth mm,
twist rad, lean x, y rad). Each generation samples `--pairs` antithetic perturbations of std `--sigma`, replays all
candidates in a `ReplayFarm` and moves the knots by Adam (`--lr`) along the antithetic estimate of the IoU gradient
(ranks centred); the best candidate seen is kept. With `--gpu` the same search runs on the GPU stepper for
`--glyph-batch` glyphs at once (`GpuEvolution`, glyphs taken in order of length); with `--gradient` the offsets follow
the gradient of the soft IoU through the differentiable stepper instead (`GlyphOptimiser`: `--generations` iterations of
Adam with `--lr`, soft raster `--tau`, tension switch relaxed by `--relax`), judged in the exact GPU stepper; with
`--resume` the glyphs already in `--out/ceiling.json` are kept and not searched again. Writes `--out/ceiling.json` (per
glyph: start IoU, best IoU, the curve) and `--out/rows/<glyph>.npy` (best rows).

Usage: .venv/bin/python scripts/brush_learning_ceiling.py --out runs/brush_learning/six_axis/rl/ceiling/planner \\
    --hanzi 中国人 --other AB --pseudo 2
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.plan_rollout import PlanRollout, load_plan_controller
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.glyph_optimiser import GlyphOptimiser, GradientSettings
from ur3_draw.brush_learning.gpu_plan_rollout import GpuPlanRollout
from ur3_draw.brush_learning.gpu_evolution import EvolutionResult, EvolutionSettings, GpuEvolution
from ur3_draw.brush_learning.replay_farm import ReplayFarm
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramCompiler
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def program_rows(builder: PlannedGlyphBuilder, brush: BrushConfig, path: Path, glyph: PlannedGlyph) -> PlannedGlyph:
    compiler = ProgramCompiler(builder.cell.canvas, brush, build_footprint_model(brush, INK_SUBSTEP_DT))
    plan = compiler.compile(GlyphProgram.load(path))
    world = PlanInkReplay(builder.cell.canvas, builder.cell.frame).tips_world(plan)
    painter = builder.cell.frame.to_painter(world)
    return builder.from_compiled(glyph.name, painter[:, :2], builder.cell.paper_top - world[:, 2], plan.yaw,
                                 plan.lean, plan.azimuth, plan.stroke_index, glyph.target)


def interp(knots: np.ndarray, rows: int, every: int) -> np.ndarray:
    """(K, 6) knots -> (rows, 6) offsets, linear between knots every `every` rows."""
    at = np.arange(knots.shape[0]) * every
    t = np.arange(rows)
    return np.stack([np.interp(t, at, knots[:, j]) for j in range(knots.shape[1])], axis=1)


def fovea_rows(path: Path, brush: BrushConfig, glyphs: list[PlannedGlyph], batch: int) -> list[np.ndarray]:
    """Commanded poses of a saved `FoveaActor` writing each glyph in the GPU rollout, `batch` glyphs at a time."""
    dev = torch.device("cuda")
    saved = torch.load(path, map_location=dev)
    actor = FoveaActor(saved["vector_dim"], saved["width"]).to(dev).eval()
    actor.load_state_dict(saved["policy"])
    roll = GpuPlanRollout(brush, CANVAS_MM, dev)
    out: list[np.ndarray] = [np.zeros(0)] * len(glyphs)
    order = sorted(range(len(glyphs)), key=lambda i: len(glyphs[i].rows))
    for c in range(0, len(order), batch):
        idx = order[c:c + batch]
        gt = GlyphTensors.of([glyphs[i] for i in idx], dev)
        rec = roll.run(actor, gt.rows, gt.lengths, gt.targets)
        for j, i in enumerate(idx):
            out[i] = rec.commanded[j, :len(glyphs[i].rows)].cpu().numpy()
    return out


def search_gpu(args: argparse.Namespace, brush: BrushConfig, glyphs: list[PlannedGlyph], scale: np.ndarray) -> None:
    settings = EvolutionSettings(generations=args.generations, pairs=args.pairs, sigma=args.sigma, lr=args.lr,
                                 knot_rows=args.knot_rows, scale=tuple(float(v) for v in scale), seed=args.seed)
    evo = GpuEvolution(brush, CANVAS_MM, settings, torch.device("cuda"))
    grad = GlyphOptimiser(brush, CANVAS_MM, GradientSettings(iterations=args.generations, lr=args.lr, tau_mm=args.tau,
                                                             relax_mm=args.relax, knot_rows=args.knot_rows,
                                                             scale=settings.scale), torch.device("cuda"))
    saved = args.out / "ceiling.json"
    result = json.loads(saved.read_text())["glyphs"] if args.resume and saved.exists() else {}
    glyphs = [g for g in glyphs if g.name not in result]
    print(f"{len(result)} glyphs already done, {len(glyphs)} to search", flush=True)
    order = sorted(range(len(glyphs)), key=lambda i: len(glyphs[i].rows))
    for c in range(0, len(order), args.glyph_batch):
        chunk = [glyphs[i] for i in order[c:c + args.glyph_batch]]
        start = time.time()
        if args.gradient:
            gr = grad.run([g.rows for g in chunk], [g.target for g in chunk])
            res = EvolutionResult(start_iou=gr.start_iou, best_iou=gr.best_iou, best_rows=gr.best_rows,
                                  curves=gr.exact_curve)
        else:
            res = evo.run([g.rows for g in chunk], [g.target for g in chunk])
        seconds = time.time() - start
        for j, g in enumerate(chunk):
            result[g.name] = {"start_iou": float(res.start_iou[j]), "best_iou": float(res.best_iou[j]),
                              "curve": [float(x) for x in res.curves[:, j]], "rows": len(g.rows),
                              "seconds": seconds / len(chunk), "batch_seconds": seconds}
            np.save(args.out / "rows" / f"{g.name.replace(':', '_')}.npy", res.best_rows[j])
            print(f"{g.name}: {res.start_iou[j]:.4f} -> {res.best_iou[j]:.4f}", flush=True)
        print(f"batch of {len(chunk)} glyphs ({len(chunk[0].rows)}-{len(chunk[-1].rows)} rows) in {seconds:.0f} s",
              flush=True)
        (args.out / "ceiling.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                           "glyphs": result}, indent=1, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--program", default=None, help="PATTERN of scheme-B programs for the hanzi")
    p.add_argument("--init-policy", type=Path, default=None)
    p.add_argument("--init-rows", type=Path, default=None)
    p.add_argument("--pool", type=Path, default=None)
    p.add_argument("--pool-slice", default="0:10")
    p.add_argument("--pool-validation", action="store_true")
    p.add_argument("--exclude", type=Path, default=None, help="JSON file whose 'glyphs' are not searched")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--knot-rows", type=int, default=4)
    p.add_argument("--scale", default="0.5,0.5,0.3,0.05,0.03,0.03")
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--glyph-batch", type=int, default=32)
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    if args.pool is not None:
        pool = TrainingPool.load(args.pool)
        a, b = (int(x) for x in args.pool_slice.split(":"))
        glyphs = [g for s in SOURCES for g in (pool[s][-args.validation:] if args.pool_validation
                                               else pool[s][:-args.validation][a:b])]
        if args.exclude is not None:
            excluded = set(json.loads(args.exclude.read_text())["glyphs"])
            glyphs = [g for g in glyphs if g.name not in excluded]
    else:
        sets = evaluation_sets(builder, args.glyph_data, args.hanzi_font, args.hanzi, args.other, args.pseudo)
        glyphs = [g for v in sets.values() for g in v]
    if args.program is not None:
        starts = []
        for g in glyphs:
            font, char = g.name.split(":", 1)
            path = Path(args.program.format(font=font, char=char))
            starts.append(program_rows(builder, brush, path, g) if path.exists() else g)
        glyphs = starts
    if args.init_rows is not None:
        named = [(g, args.init_rows / f"{g.name.replace(':', '_')}.npy") for g in glyphs]
        glyphs = [replace(g, rows=np.load(f)) for g, f in named if f.exists()]  # glyphs without saved rows are left out
        print(f"{len(glyphs)} of {len(named)} glyphs start from saved rows", flush=True)
    if args.resume and (args.out / "ceiling.json").exists():
        done = json.loads((args.out / "ceiling.json").read_text())["glyphs"]
        glyphs = [g for g in glyphs if g.name not in done]
    if args.init_policy is not None and torch.load(args.init_policy, map_location="cpu")["residual"] == "fovea":
        glyphs = [replace(g, rows=r) for g, r in zip(glyphs, fovea_rows(args.init_policy, brush, glyphs,
                                                                         args.glyph_batch))]
    elif args.init_policy is not None:
        stepper = BrushStepper(brush, CANVAS_MM)
        controller = load_plan_controller(args.init_policy, torch.device("cuda"), stepper.px_per_mm, ORIGIN_MM, EM_MM)
        glyphs = [replace(g, rows=PlanRollout(stepper).run(g, controller).commanded) for g in glyphs]
    scale = np.array([float(v) for v in args.scale.split(",")])
    if args.gpu:
        search_gpu(args, brush, glyphs, scale)
        return
    farm = ReplayFarm(glyphs, args.brush, args.workers)
    rng = np.random.default_rng(args.seed)
    result = {}
    try:
        for gi, g in enumerate(glyphs):
            if (args.out / "rows" / f"{g.name.replace(':', '_')}.npy").exists() and g.name in result:
                continue
            start = time.time()
            t_rows = len(g.rows)
            k = (t_rows - 1) // args.knot_rows + 2
            theta = np.zeros((k, 6))
            m, v = np.zeros_like(theta), np.zeros_like(theta)
            base = farm.score([(gi, g.rows)])[0]
            best, best_rows = base, g.rows.copy()
            curve = [base]
            for gen in range(1, args.generations + 1):
                eps = rng.standard_normal((args.pairs, k, 6))
                cands = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
                rows = [g.rows + interp(c, t_rows, args.knot_rows) * scale for c in cands]
                f = farm.score([(gi, r) for r in rows])
                i = int(np.argmax(f))
                if f[i] > best:
                    best, best_rows = float(f[i]), rows[i]
                ranks = np.argsort(np.argsort(f)) / (len(f) - 1) - 0.5
                grad = ((ranks[:args.pairs] - ranks[args.pairs:])[:, None, None] * eps).mean(0) / args.sigma
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad ** 2
                theta = theta + args.lr * (m / (1 - 0.9 ** gen)) / (np.sqrt(v / (1 - 0.999 ** gen)) + 1e-8)
                curve.append(best)
                if gen % 25 == 0:
                    print(f"{g.name} gen {gen} best {best:.4f} mean {f.mean():.4f} ({time.time() - start:.0f} s)",
                          flush=True)
            result[g.name] = {"start_iou": base, "best_iou": best, "curve": curve, "rows": t_rows,
                              "seconds": time.time() - start}
            np.save(args.out / "rows" / f"{g.name.replace(':', '_')}.npy", best_rows)
            (args.out / "ceiling.json").write_text(json.dumps({"args": {k2: str(v2) for k2, v2 in vars(args).items()},
                                                               "glyphs": result}, indent=1, ensure_ascii=False))
            print(f"{g.name}: {base:.4f} -> {best:.4f}", flush=True)
    finally:
        farm.close()


if __name__ == "__main__":
    main()
