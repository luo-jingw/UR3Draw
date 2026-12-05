"""Stroke network data and training (`StrokeNet`, `docs/stroke_net.md`).

Usage:
  .venv/bin/python scripts/stroke_net_train.py data --out D.npz [--chars 1000] [--fonts ma_shan_zheng ...]
  .venv/bin/python scripts/stroke_net_train.py relabel --data D.npz --knots 32 --out D32.npz
  .venv/bin/python scripts/stroke_net_train.py train --data D.npz --out DIR [--imitate-steps N] [--finetune-steps N]

- `data`: every `stride`-th character of GB2312 level 1 that Make Me a Hanzi covers, up to `--chars`, less the
  evaluation and held-out characters (`EXCLUDED`, the 64 held-out hanzi of `HELDOUT`), as `StrokeSample`s of each font
  (`StrokeDataBuilder`).
- `relabel`: the same strokes with their imitation labels resampled to `--knots` knots (no new registration).
- `rebase`: the same strokes with their base knots (`with_base`), for a residual network (`train --residual`).
- `train`: `VALIDATION` of the strokes (every 20th) held back; `--imitate-steps` imitation steps (batch
  `--imitate-batch`, learning rate `--imitate-lr`, on the device's cached inputs, each sample rotated within
  ±`--turn` degrees and scaled within ±`--scale`: `StrokeNetTrainer.imitate_augmented`), then `--finetune-steps`
  soft-IoU steps (batch `--finetune-batch`, learning rate from `--finetune-lr` to `--finetune-lr-final` and τ from
  `--tau` to `--tau-final` mm, each geometrically over the steps, relaxed switch 0.02 mm, smoothness `--smooth`,
  imitation anchor `--anchor`) on the training strokes or on `--finetune-data` (its labels unused unless the anchor
  is positive). The knot count is the data's. The mask input is supersampled `--supersample` times a side
  (`StrokeFrame.image`; 1, a binary mask). `--arch`: `flat` (`StrokeNet`, `--residual` optional) or `sampled`
  (`SampledStrokeNet` of `--passes`, residual; needs `rebase` data), of `--width`. With `--init`, parameters the
  initial network lacks are left at their initialisation.
  A soft-IoU batch is one of the strokes' length buckets (`StrokeNetTrainer.soft_batches`): the strokes sorted by
  their median's length, cut into runs of the batch size, a random run per step, so that a batch's strokes take
  similar numbers of steps. Per soft-IoU step the log keeps the loss, the soft IoU, the window used, the largest
  window needed and the seconds since training began.
  Every `--eval-every` steps and at the end, on the first `--eval-strokes` validation strokes and as many training
  strokes: the label error (mean squared, without augmentation) and the exact IoU of each stroke written alone; the
  training loss is logged every step. Writes `DIR/net.pt` (state dict and settings), `DIR/train.json` (the curves, the
  validation IoU, seconds) and `DIR/net_best.pt`, the network at the best validation IoU.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from glyph_sources.char_sets import CharSets
from glyph_sources.font_catalog import FONTS
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.mask_path_init import MaskPathSettings
from ur3_draw.brush_learning.stroke_frame import StrokeRows
from ur3_draw.brush_learning.sampled_stroke_net import SampledStrokeNet
from ur3_draw.brush_learning.stroke_net import StrokeNet
from ur3_draw.brush_learning.stroke_net_data import StrokeData, StrokeDataBuilder, StrokeSample, with_base
from ur3_draw.brush_learning.stroke_net_trainer import StrokeNetTrainer
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/glyph_sources"
BRUSH = REPO / "configs/brush_dragged_lean.json"
HELDOUT = REPO / "runs/brush_learning/six_axis/rl/heldout/heldout_glyphs.json"
EXCLUDED: str = "永武中国人文字书法学写画山水"
VALIDATION: int = 20
KNOTS: int = 16  # knots of the labels `data` builds
WIDTH: int = 32


def stroke_rows() -> StrokeRows:
    s = MaskPathSettings()
    return StrokeRows(s.row_mm, s.air_mm, s.descend_rows, s.lift_rows)


def excluded() -> set[str]:
    names = json.loads(HELDOUT.read_text())["glyphs"]
    return set(EXCLUDED) | {n.split(":", 1)[1] for n in names if n.startswith("ma_shan_zheng:")}


def evaluate(trainer: StrokeNetTrainer, samples: list[StrokeSample]) -> tuple[float, float]:
    """(mean exact IoU, mean squared label error) of `samples`."""
    trainer.net.eval()
    with torch.no_grad():
        knots = trainer.predict(samples)
        target = torch.as_tensor(np.stack([s.knots for s in samples]), dtype=torch.float32, device=knots.device)
        mse = float(torch.mean((knots - target) ** 2))
        rows, lengths = trainer.stroke_rows(samples, knots)
        iou = trainer.exact_iou(rows, lengths, trainer.masks(samples))
    trainer.net.train()
    return float(np.mean(iou)), mse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("data")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--chars", type=int, default=1000)
    q.add_argument("--stride", type=int, default=3)
    q.add_argument("--fonts", nargs="+", default=["ma_shan_zheng"])
    q = sub.add_parser("relabel")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--knots", type=int, required=True)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("rebase")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("train")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--imitate-steps", type=int, default=3000)
    q.add_argument("--imitate-batch", type=int, default=256)
    q.add_argument("--imitate-lr", type=float, default=1e-3)
    q.add_argument("--turn", type=float, default=0.0)
    q.add_argument("--scale", type=float, default=0.0)
    q.add_argument("--finetune-steps", type=int, default=0)
    q.add_argument("--finetune-batch", type=int, default=256)
    q.add_argument("--finetune-lr", type=float, default=1e-4)
    q.add_argument("--finetune-lr-final", type=float, default=None)
    q.add_argument("--tau", type=float, default=0.05)
    q.add_argument("--tau-final", type=float, default=None)
    q.add_argument("--smooth", type=float, default=0.1)
    q.add_argument("--anchor", type=float, default=0.1)
    q.add_argument("--eval-every", type=int, default=500)
    q.add_argument("--eval-strokes", type=int, default=256)
    q.add_argument("--init", type=Path, default=None, help="net.pt to start from")
    q.add_argument("--residual", action="store_true", help="correct the samples' base knots (needs `rebase` data)")
    q.add_argument("--finetune-data", type=Path, default=None, help="strokes for the soft-IoU steps (labels unused)")
    q.add_argument("--supersample", type=int, default=1, help="mask input: 1 binary, s > 1 covered fraction")
    q.add_argument("--arch", choices=["flat", "sampled"], default="flat", help="StrokeNet or SampledStrokeNet")
    q.add_argument("--width", type=int, default=WIDTH)
    q.add_argument("--passes", type=int, default=1, help="SampledStrokeNet passes")
    a = p.parse_args()
    dev = torch.device("cuda")
    brush = BrushConfig.load(BRUSH)
    if a.command == "data":
        skip = excluded()
        source_set = GlyphSourceSet(DATA, [f.source.font for f in FONTS], None)
        covered = set(source_set.template.chars())
        chars = [c for c in CharSets.gb2312_level1()[::a.stride] if c in covered and c not in skip][:a.chars]
        began = time.time()
        samples = StrokeDataBuilder(source_set, brush, KNOTS).build(chars, a.fonts)
        StrokeData.save(a.out, samples)
        print(json.dumps({"chars": len(chars), "fonts": a.fonts, "strokes": len(samples),
                          "seconds": round(time.time() - began, 1)}))
        return
    if a.command == "relabel":
        builder = StrokeDataBuilder(GlyphSourceSet(DATA, [], None), brush, a.knots)
        old = StrokeData.load(a.data)
        StrokeData.save(a.out, [replace(s, knots=builder.label(s.outline_mm, s.median_mm, s.frame)) for s in old])
        print(json.dumps({"strokes": len(old), "knots": a.knots}))
        return
    if a.command == "rebase":
        old = StrokeData.load(a.data)
        builder = StrokeDataBuilder(GlyphSourceSet(DATA, [], None), brush, old[0].knots.shape[0])
        StrokeData.save(a.out, with_base(builder, old))
        print(json.dumps({"strokes": len(old)}))
        return
    samples = StrokeData.load(a.data)
    knots_n = samples[0].knots.shape[0]
    val = samples[::VALIDATION]
    train = [s for i, s in enumerate(samples) if i % VALIDATION]
    if a.arch == "sampled":
        net = SampledStrokeNet(knots_n, a.width, a.supersample, a.passes).to(dev)
    else:
        net = StrokeNet(knots_n, a.width, a.residual, a.supersample).to(dev)

    def saved_net() -> dict:
        return {"state": net.state_dict(), "knots": knots_n, "width": a.width, "residual": net.residual,
                "supersample": a.supersample, "arch": a.arch, "passes": a.passes}

    if a.init is not None:
        net.load_state_dict(torch.load(a.init, map_location=dev)["state"], strict=False)
    trainer = StrokeNetTrainer(net, brush, stroke_rows(), dev)
    trainer.set_lr(a.imitate_lr)
    trainer.cache(train + val)
    rng = np.random.default_rng(0)
    log: dict[str, list] = {"imitate": [], "finetune": [], "val_iou": [], "curve": []}
    val_eval = val[:a.eval_strokes]
    train_eval = train[::max(len(train) // a.eval_strokes, 1)][:a.eval_strokes]

    def checkpoint(label: str, step: int) -> float:
        v_iou, v_mse = evaluate(trainer, val_eval)
        t_iou, t_mse = evaluate(trainer, train_eval)
        log["val_iou"].append((label, v_iou))
        log["curve"].append({"stage": label.split()[0], "step": step, "val_iou": v_iou, "val_mse": v_mse,
                             "train_iou": t_iou, "train_mse": t_mse})
        return v_iou

    checkpoint("start 0", 0)
    began = time.time()
    for step in range(a.imitate_steps):
        names = [train[i].name for i in rng.integers(0, len(train), a.imitate_batch)]
        log["imitate"].append(trainer.imitate_augmented(names, rng, a.turn, a.scale))
        if (step + 1) % a.eval_every == 0:
            checkpoint(f"imitate {step + 1}", step + 1)
            c = log["curve"][-1]
            print(f"imitate {step + 1}: loss {np.mean(log['imitate'][-100:]):.5f}, "
                  f"mse train {c['train_mse']:.5f} / val {c['val_mse']:.5f}, "
                  f"exact IoU train {c['train_iou']:.4f} / val {c['val_iou']:.4f} ({time.time() - began:.0f} s)",
                  flush=True)
    trainer.set_lr(a.finetune_lr)
    a.out.mkdir(parents=True, exist_ok=True)
    best = max(v for _, v in log["val_iou"])
    torch.save(saved_net(), a.out / "net_best.pt")
    tau_final = a.tau if a.tau_final is None else a.tau_final
    lr_final = a.finetune_lr if a.finetune_lr_final is None else a.finetune_lr_final
    tune = train if a.finetune_data is None else StrokeData.load(a.finetune_data)
    if a.finetune_data is not None and a.finetune_steps > 0:
        trainer.cache(train + val + tune)
    if a.finetune_steps > 0:
        t0 = time.time()
        batches = trainer.soft_batches(tune, a.finetune_batch)
        print(f"{len(batches)} soft-IoU batches, windows {min(b.window_px for b in batches)}-"
              f"{max(b.window_px for b in batches)} px ({time.time() - t0:.0f} s)", flush=True)
    for step in range(a.finetune_steps):
        batch = batches[int(rng.integers(0, len(batches)))]
        tau = a.tau * (tau_final / a.tau) ** (step / max(a.finetune_steps - 1, 1))
        trainer.set_lr(a.finetune_lr * (lr_final / a.finetune_lr) ** (step / max(a.finetune_steps - 1, 1)))
        r = trainer.finetune(batch, tau, 0.02, a.smooth, a.anchor)
        log["finetune"].append((r.loss, r.soft_iou, r.window_px, r.need_px, round(time.time() - began, 2)))
        if (step + 1) % a.eval_every == 0 or step + 1 == a.finetune_steps:
            checkpoint(f"finetune {step + 1}", a.imitate_steps + step + 1)
            if log["val_iou"][-1][1] > best:
                best = log["val_iou"][-1][1]
                torch.save(saved_net(), a.out / "net_best.pt")
            print(f"finetune {step + 1}: soft IoU {np.mean([x[1] for x in log['finetune'][-50:]]):.4f}, val exact IoU "
                  f"{log['val_iou'][-1][1]:.4f} ({time.time() - began:.0f} s)", flush=True)
    torch.save(saved_net(), a.out / "net.pt")
    (a.out / "train.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                  "train_strokes": len(train), "val_strokes": len(val),
                                                  "seconds": time.time() - began, **log}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
