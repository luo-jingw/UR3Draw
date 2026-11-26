"""Check the differentiable stepper (`DiffBrushStepper`): soft against hard ink, gradients against finite differences.

For the planner's rows of the evaluation glyphs (`--hanzi`, `--other`, `--pseudo`) and, with `--rows DIR`, saved rows
of them: per `--tau` the soft IoU, the hard IoU (`GpuBrushStepper`) and the pixels where soft ink > 0.5 and the hard
raster differ. Gradient check on the first glyph: the soft IoU's derivative along `--directions` random smooth row
perturbations (x, y, depth, twist, lean; every pressed row) from autograd against the central difference with step
`--eps`; NaN gradients counted; forward + backward time and peak GPU memory. Writes `summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_diff_stepper.py --out runs/brush_learning/six_axis/diff_check
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--rows", type=Path, default=None)
    p.add_argument("--tau", default="0.02,0.05,0.1")
    p.add_argument("--directions", type=int, default=4)
    p.add_argument("--eps", type=float, default=1e-3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, 70.0, 15.0)
    sets = evaluation_sets(builder, REPO / "data/glyph_sources", "ma_shan_zheng", args.hanzi, args.other, args.pseudo)
    glyphs = [g for v in sets.values() for g in v]
    cases = [(f"plan {g.name}", g.rows, g.target) for g in glyphs]
    if args.rows is not None:
        for g in glyphs:
            f = args.rows / f"{g.name.replace(':', '_')}.npy"
            if f.exists():
                cases.append((f"rows {g.name}", np.load(f), g.target))
    t_len = max(len(r) for _, r, _ in cases)
    rows = torch.as_tensor(np.stack([np.concatenate([r, np.repeat(r[-1:], t_len - len(r), 0)]) for _, r, _ in cases]),
                           device=dev)
    lengths = torch.as_tensor([len(r) for _, r, _ in cases], device=dev)
    targets = torch.as_tensor(np.stack([t for _, _, t in cases]), device=dev)
    hard = GpuBrushStepper(brush, CANVAS_MM, len(cases), dev)
    hard_iou = hard.replay_iou(rows, lengths, targets).cpu().numpy()
    hard_mask = hard.mask()
    summary: dict[str, object] = {"cases": [c for c, _, _ in cases], "hard_iou": hard_iou.tolist(), "tau": {}}
    for tau in (float(x) for x in args.tau.split(",")):
        soft = DiffBrushStepper(brush, CANVAS_MM, len(cases), dev, tau)
        with torch.no_grad():
            soft.replay(rows, lengths)
            s_iou = soft.soft_iou(targets).cpu().numpy()
            diff = ((soft.soft_ink() > 0.5) != hard_mask).flatten(1).sum(-1).cpu().numpy()
        summary["tau"][str(tau)] = {"soft_iou": s_iou.tolist(), "differing_px": diff.tolist(),
                                    "abs_iou_gap_mean": float(np.abs(s_iou - hard_iou).mean())}
        print(f"tau {tau}: |soft - hard| IoU mean {np.abs(s_iou - hard_iou).mean():.5f}, max "
              f"{np.abs(s_iou - hard_iou).max():.5f}; differing px (soft > 0.5) mean {diff.mean():.1f}", flush=True)
        for c, h, s_, d in zip(summary["cases"], hard_iou, s_iou, diff):
            print(f"  {c}: hard {h:.4f} soft {s_:.4f} differing {d}", flush=True)
    # gradient check on the first case
    tau = float(args.tau.split(",")[1 if "," in args.tau else 0])
    name, r0, t0 = cases[0]
    base = torch.as_tensor(r0, device=dev)[None]
    tgt = torch.as_tensor(t0, device=dev)[None]
    ln = torch.as_tensor([len(r0)], device=dev)
    st = DiffBrushStepper(brush, CANVAS_MM, 1, dev, tau)
    pressed = torch.as_tensor(r0[:, 2] > 0, device=dev)
    scale = torch.tensor([0.3, 0.3, 0.2, 0.03, 0.02, 0.02], dtype=torch.float64, device=dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    x = base.clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    st.replay(x, ln)
    f = st.soft_iou(tgt)[0]
    f.backward()
    torch.cuda.synchronize()
    fb_s = time.time() - start
    grad = x.grad.detach()
    rows_grad = []
    for k in range(args.directions):
        raw = torch.randn(base.shape[1] // 8 + 2, 6, generator=gen, device=dev, dtype=torch.float64)
        t = torch.arange(base.shape[1], device=dev)
        k0 = torch.clamp(t // 8, max=raw.shape[0] - 2)
        w = ((t - k0 * 8).to(torch.float64) / 8)[:, None]
        direction = ((1 - w) * raw[k0] + w * raw[k0 + 1]) * scale * pressed[:, None]
        auto = float((grad[0] * direction).sum())
        with torch.no_grad():
            st.replay(base + args.eps * direction[None], ln)
            fp = float(st.soft_iou(tgt)[0])
            st.replay(base - args.eps * direction[None], ln)
            fm = float(st.soft_iou(tgt)[0])
        fd = (fp - fm) / (2 * args.eps)
        rows_grad.append({"autograd": auto, "finite_difference": fd})
        print(f"direction {k}: autograd {auto:.6e} finite difference {fd:.6e}", flush=True)
    summary["gradient"] = {"case": name, "tau": tau, "eps": args.eps, "directions": rows_grad,
                           "nan_entries": int(torch.isnan(grad).sum()), "soft_iou": float(f.detach()),
                           "forward_backward_s": fb_s, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    print("gradient", {k: v for k, v in summary["gradient"].items() if k != "directions"}, flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
