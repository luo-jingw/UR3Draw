"""Score saved fovea plan-residual policies (`FoveaActor`) on training-pool glyphs that no teacher covers, in the exact
GPU rollout (`GpuPlanRollout`).

Glyphs: the first `--per-source` training glyphs of each source of the pool (`--pool`; the last `--validation` of each
source are left out, as in `brush_learning_plan_scale.py`) that have no rows (`<glyph>.npy`) in any `--teacher`
directory, so no policy trained on those teachers has seen them. Each `--policy` writes every glyph (`--batch` at a
time, glyphs in order of length); the plan's exact replay is the reference. Writes `--out` (JSON: the glyph names, per
policy and for the plan the IoU per glyph and the mean per source) and prints the means. With `--strokes` the hanzi
are also scored per stroke (`GpuStrokeScore` on the written rows against the registered glyph's stroke outlines): per
glyph the mean IoU of its strokes of at least 100 px, and over the hanzi that mean and the pooled IoU. Each policy is
observed as it was trained (`ObserverChoice.of_saved`: privileged or sensed).

Usage: .venv/bin/python scripts/brush_learning_heldout_eval.py --out runs/brush_learning/six_axis/rl/heldout.json \\
    --pool runs/brush_learning/six_axis/rl/pool_v1.npz \\
    --teacher runs/brush_learning/six_axis/rl/scale_bc/teacher_rows \\
    --policy runs/brush_learning/six_axis/rl/scale_bc/best_policy.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_plan_observation import GpuPlanObserver
from ur3_draw.brush_learning.gpu_plan_rollout import GpuPlanRollout
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.gpu_stroke_score import GpuStrokeScore
from ur3_draw.brush_learning.observer_choice import ObserverChoice
from ur3_draw.brush_learning.plan_observer import ObserverFactory
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.stroke_score import stroke_targets
from ur3_draw.brush_learning.stroke_segments import StrokeSegments
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def score(brush: BrushConfig, glyphs: list[PlannedGlyph], actor: FoveaActor | None, batch: int,
          dev: torch.device, observer: ObserverFactory = GpuPlanObserver) -> tuple[np.ndarray, list[np.ndarray]]:
    """IoU per glyph and the written rows of the actor's rollout (observed by `observer`), or of the plan's exact
    replay without an actor."""
    out = np.zeros(len(glyphs))
    rows: list[np.ndarray] = [g.rows for g in glyphs]
    order = np.argsort([len(g.rows) for g in glyphs])
    roll = GpuPlanRollout(brush, CANVAS_MM, dev, observer)
    for c in range(0, len(order), batch):
        idx = order[c:c + batch]
        gt = GlyphTensors.of([glyphs[i] for i in idx], dev)
        if actor is None:
            iou = GpuBrushStepper(brush, CANVAS_MM, len(idx), dev).replay_iou(gt.rows, gt.lengths, gt.targets)
        else:
            rec = roll.run(actor, gt.rows, gt.lengths, gt.targets)
            iou = rec.iou
            for j, i in enumerate(idx):
                rows[i] = rec.commanded[j, :len(glyphs[i].rows)].cpu().numpy()
        out[idx] = iou.cpu().numpy()
    return out, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--teacher", type=Path, nargs="+", required=True)
    p.add_argument("--policy", type=Path, nargs="+", required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--per-source", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--strokes", action="store_true")
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    p.add_argument("--hanzi-font", default="ma_shan_zheng")
    args = p.parse_args()
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    pool = TrainingPool.load(args.pool)

    def unseen(g: PlannedGlyph) -> bool:
        return not any((d / f"{g.name.replace(':', '_')}.npy").exists() for d in args.teacher)

    picked = {s: [g for g in pool[s][:-args.validation] if unseen(g)][:args.per_source] for s in SOURCES}
    glyphs = [g for s in SOURCES for g in picked[s]]
    source = [s for s in SOURCES for _ in picked[s]]
    print({s: len(v) for s, v in picked.items()}, flush=True)

    hanzi = [i for i, t in enumerate(source) if t == "hanzi"] if args.strokes else []
    scorer = GpuStrokeScore(brush, CANVAS_MM, dev)
    if hanzi:
        builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, 70.0, 15.0)
        sources = GlyphSourceSet(args.glyph_data, [args.hanzi_font], None)
        outlines = [np.stack(stroke_targets(sources.glyph(args.hanzi_font, glyphs[i].name.split(":", 1)[1]),
                                            builder.tasks)) for i in hanzi]
        segments = [StrokeSegments.of(glyphs[i].stroke_index) for i in hanzi]

    def summary(scored: tuple[np.ndarray, list[np.ndarray]]) -> dict[str, object]:
        ious, rows = scored
        means = {s: float(np.mean([v for v, t in zip(ious, source) if t == s])) for s in SOURCES if picked[s]}
        out: dict[str, object] = {"mean": float(ious.mean()), "by_source": means, "iou": ious.tolist()}
        if hanzi:
            counts = []
            for c in range(0, len(hanzi), args.batch):
                part = hanzi[c:c + args.batch]
                counts += scorer.counts([rows[i] for i in part], segments[c:c + args.batch],
                                        outlines[c:c + args.batch])
            per = [GpuStrokeScore.summary(k)[0] for k in counts]
            pooled = np.concatenate(counts)
            out["hanzi_stroke"] = {"mean": float(np.mean(per)), "pooled": GpuStrokeScore.summary(pooled)[1],
                                   "per_glyph": per}
        return out

    result: dict[str, object] = {"glyphs": [g.name for g in glyphs], "plan": summary(score(brush, glyphs, None,
                                                                                            args.batch, dev))}

    def report(name: str) -> None:
        r = result[name]
        extra = f" hanzi per stroke {r['hanzi_stroke']['mean']:.4f}" if "hanzi_stroke" in r else ""
        print(name, r["mean"], r["by_source"], extra, flush=True)

    report("plan")
    for path in args.policy:
        saved = torch.load(path, map_location=dev)
        choice = ObserverChoice.of_saved(saved)
        actor = FoveaActor(saved["vector_dim"], saved["width"], choice.channels).to(dev).eval()
        actor.load_state_dict(saved["policy"])
        result[str(path)] = summary(score(brush, glyphs, actor, args.batch, dev, choice.factory(REPO)))
        report(str(path))
        del actor
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
