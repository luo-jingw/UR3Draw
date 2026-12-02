"""Train the fovea plan residual at scale (`PlanScaleTrainer`): teacher labels with DAgger and BPTT through the exact
differentiable stepper, all on the GPU.

Glyphs: the training pool (`--pool`, `TrainingPool`); the last `--validation` of each source validate, the others
train when one of the `--teacher` directories holds rows for them (`<glyph>.npy`) and `--exclude` (a JSON file with a
`glyphs` list, e.g. the held-out evaluation's output) does not name them. Every candidate's rows are replayed
in the exact GPU stepper and the best one per glyph is its teacher, if it beats the plan; a glyph with rows in a
`--prefer` directory (the first one that has them) takes those instead, whatever their whole-glyph IoU (teachers of
another objective, e.g. per-stroke teachers). The buffer starts with the
teachers' replays (all training glyphs, `--initial-batch` at a time); then every `--collect-every` iterations the
actor writes `--collect-glyphs` random training glyphs (DAgger), and with `--bptt-every` > 0 BPTT windows start from
its snapshots. Validation every `--eval-every` iterations; the best actor is kept.

Writes to `--out`: `teachers.json` (per glyph the teacher's source and IoU, the plan's IoU), `scale_log.jsonl`,
`policy.pt` and `best_policy.pt` ({"policy": state dict, "residual": "fovea", "vector_dim", "width", "observation",
"sensed", "channels"}), `summary.json` (validation IoU per glyph and source at the best and last evaluation).

`--observation sensed` trains on what the workcell measures (`SensedPlanObserver`: force reading with
`--force-noise` N, wrist-camera patches with `--camera-noise` per image pixel and their validity) instead of the
simulator's bristle state and exact ink (`privileged`, the default).

Usage: .venv/bin/python scripts/brush_learning_plan_scale.py --out runs/brush_learning/six_axis/rl/scale_bc \\
    --pool runs/brush_learning/six_axis/rl/pool_v1.npz --teacher runs/brush_learning/six_axis/rl/teacher_grad/rows \\
    runs/brush_learning/six_axis/rl/teacher_es_h/rows runs/brush_learning/six_axis/rl/teacher_ei_merged
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.observer_choice import OBSERVATIONS, PRIVILEGED, ObserverChoice
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors, PlanScaleTrainer, ScaleSettings
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.sensed_observation import SensedSettings
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
REPLAY_BATCH = 512


def replay_ious(brush: BrushConfig, glyphs: list[PlannedGlyph], rows: list[np.ndarray],
                dev: torch.device) -> np.ndarray:
    order = np.argsort([len(r) for r in rows])
    out = np.zeros(len(rows))
    for c in range(0, len(order), REPLAY_BATCH):
        idx = order[c:c + REPLAY_BATCH]
        gt = GlyphTensors.of([glyphs[i] for i in idx], dev, [rows[i] for i in idx])
        st = GpuBrushStepper(brush, CANVAS_MM, len(idx), dev)
        out[idx] = st.replay_iou(gt.rows, gt.lengths, gt.targets).cpu().numpy()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--teacher", type=Path, nargs="+", required=True)
    p.add_argument("--prefer", type=Path, nargs="*", default=[], help="teacher directories taken first where present")
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--max-train", type=int, default=0, help="0: every glyph with a teacher")
    p.add_argument("--exclude", type=Path, default=None, help="JSON file whose 'glyphs' are never trained on")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--initial-batch", type=int, default=256, help="glyphs per teacher-replay rollout at the start")
    p.add_argument("--observation", choices=OBSERVATIONS, default=PRIVILEGED)
    p.add_argument("--force-noise", type=float, default=SensedSettings().force_noise)
    p.add_argument("--camera-noise", type=float, default=SensedSettings().camera_noise)
    p.add_argument("--sense", choices=("both", "state", "camera"), default="both",
                   help="sensed observation: what replaces the privileged input (ablations: only the state or only "
                        "the ink patches)")
    defaults = ScaleSettings()
    for f, v in asdict(defaults).items():
        p.add_argument("--" + f.replace("_", "-"), type=type(v), default=v)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    settings = ScaleSettings(**{f: getattr(args, f) for f in asdict(defaults)})
    choice = ObserverChoice(args.observation, SensedSettings(force_noise=args.force_noise,
                                                             camera_noise=args.camera_noise, seed=args.seed,
                                                             sense_state=args.sense in ("both", "state"),
                                                             sense_camera=args.sense in ("both", "camera")))
    pool = TrainingPool.load(args.pool)
    val_glyphs = [g for s in SOURCES for g in pool[s][-args.validation:]]
    source_of = {g.name: s for s in SOURCES for g in pool[s]}
    train_all = [g for s in SOURCES for g in pool[s][:-args.validation]]
    start = time.time()
    named = {g.name: g for g in train_all}
    excluded = set(json.loads(args.exclude.read_text())["glyphs"]) if args.exclude is not None else set()
    have = [g for g in train_all if g.name not in excluded
            and any((d / f"{g.name.replace(':', '_')}.npy").exists() for d in args.teacher + args.prefer)]
    if args.max_train > 0:
        have = have[:args.max_train]
    cands_g, cands_r, cands_src = [], [], []
    preferred: dict[str, str] = {}
    for g in have:
        for d in args.prefer:
            f = d / f"{g.name.replace(':', '_')}.npy"
            if f.exists() and len(np.load(f)) == len(g.rows):
                preferred[g.name] = str(d)
                break
    for g in have:
        for d in ([Path(preferred[g.name])] if g.name in preferred else args.teacher):
            f = d / f"{g.name.replace(':', '_')}.npy"
            if f.exists():
                r = np.load(f)
                if len(r) == len(g.rows):
                    cands_g.append(g)
                    cands_r.append(r)
                    cands_src.append(str(d))
    teacher_iou = replay_ious(brush, cands_g, cands_r, dev)
    plan_iou = dict(zip([g.name for g in have], replay_ious(brush, have, [g.rows for g in have], dev)))
    best: dict[str, tuple[float, np.ndarray, str]] = {}
    for g, r, src, iou in zip(cands_g, cands_r, cands_src, teacher_iou):
        if g.name in preferred or (iou > plan_iou[g.name] and (g.name not in best or iou > best[g.name][0])):
            best[g.name] = (float(iou), r, src)
    train = [named[n] for n in [g.name for g in have] if n in best]
    teachers = {g.name: {"teacher_iou": best[g.name][0], "plan_iou": float(plan_iou[g.name]),
                         "source": best[g.name][2]} for g in train}
    (args.out / "teachers.json").write_text(json.dumps(teachers, indent=1, ensure_ascii=False))
    for s in SOURCES:
        sel = [v for g, v in teachers.items() if source_of[g] == s]
        if sel:
            print(f"{s}: {len(sel)} teachers, plan {np.mean([v['plan_iou'] for v in sel]):.4f} -> teacher "
                  f"{np.mean([v['teacher_iou'] for v in sel]):.4f}", flush=True)
    print(f"{len(train)} training glyphs with teachers ({time.time() - start:.0f} s); {len(val_glyphs)} validation",
          flush=True)
    train_t = GlyphTensors.of(train, dev)
    teacher_t = GlyphTensors.of(train, dev, [best[g.name][1] for g in train]).rows
    val_t = GlyphTensors.of(val_glyphs, dev)
    actor = FoveaActor(PLAN_VECTOR_DIM, args.width, choice.channels).to(dev)
    if args.init is not None:
        actor.load_state_dict(torch.load(args.init, map_location=dev)["policy"])
    trainer = PlanScaleTrainer(actor, train_t, teacher_t, val_t, brush, CANVAS_MM, settings, dev,
                               choice.factory(REPO))
    plan_val = replay_ious(brush, val_glyphs, [g.rows for g in val_glyphs], dev)
    print(f"validation plan IoU {plan_val.mean():.4f}", flush=True)
    order = torch.argsort(train_t.lengths)
    for c in range(0, len(order), args.initial_batch):
        trainer.collect(follow_teacher=True, glyphs=order[c:c + args.initial_batch])
    print(f"teacher replays: {trainer.buffer.count} samples ({time.time() - start:.0f} s)", flush=True)

    def save(path: Path) -> None:
        torch.save({"policy": actor.state_dict(), "residual": "fovea", "vector_dim": PLAN_VECTOR_DIM,
                    "width": args.width, **choice.record()}, path)

    state = {"best": -1.0, "best_iou": None, "last_iou": None, "best_iteration": 0}

    def on_eval(iteration: int, ious: torch.Tensor) -> None:
        state["last_iou"] = ious.cpu().numpy()
        if float(ious.mean()) > state["best"]:
            state["best"], state["best_iou"], state["best_iteration"] = float(ious.mean()), ious.cpu().numpy(), \
                iteration
            save(args.out / "best_policy.pt")
        save(args.out / "policy.pt")

    log = trainer.train(on_eval)
    with open(args.out / "scale_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")

    def by_source(ious: np.ndarray) -> dict[str, float]:
        return {s: float(np.mean([v for g, v in zip(val_glyphs, ious) if source_of[g.name] == s])) for s in SOURCES}

    summary = {"settings": asdict(settings), **choice.record(), "train_glyphs": len(train),
               "plan_val": by_source(plan_val),
               "plan_val_mean": float(plan_val.mean()), "best_iteration": state["best_iteration"],
               "best_val_mean": state["best"], "best_val": by_source(state["best_iou"]),
               "last_val": by_source(state["last_iou"]),
               "val": {g.name: {"plan": float(a), "best": float(b), "last": float(c)}
                       for g, a, b, c in zip(val_glyphs, plan_val, state["best_iou"], state["last_iou"])}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("best", summary["best_val_mean"], summary["best_val"], "plan", summary["plan_val"], flush=True)


if __name__ == "__main__":
    main()
