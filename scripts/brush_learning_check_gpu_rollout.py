"""Check the GPU plan rollout (`GpuPlanRollout`) against the CPU one (`PlanRollout`) and time it.

On the evaluation glyphs (`--hanzi`, `--other`, `--pseudo`, planner rows): a new `FoveaActor` (zero residual) against
the exact replay of the plan rows (`GpuBrushStepper.replay_iou`); with `--policy PATH` a saved step residual
(`StrokeActor`, `ContextPolicy`) in the GPU rollout against `PlanRollout` with `load_plan_controller` in the CPU
stepper: per glyph IoU and the commanded poses' largest difference in x and y (the depth is clipped in the air). Then
the time of a GPU rollout of `--batch` training-pool glyphs (`--pool`) with the new `FoveaActor`. Writes
`summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_gpu_rollout.py \\
    --out runs/brush_learning/six_axis/rl/gpu_rollout_check \\
    --policy runs/brush_learning/six_axis/rl/hybrid_bc/best_policy.pt --pool runs/brush_learning/six_axis/rl/pool_v1.npz
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_plan_rollout import ContextPolicy, GpuPlanRollout
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanRollout, load_plan_controller
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0


def batch(glyphs: list[PlannedGlyph], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = max(len(g.rows) for g in glyphs)
    rows = torch.as_tensor(np.stack([np.concatenate([g.rows, np.repeat(g.rows[-1:], t - len(g.rows), 0)])
                                     for g in glyphs]), device=dev)
    return rows, torch.as_tensor([len(g.rows) for g in glyphs], device=dev), \
        torch.as_tensor(np.stack([g.target for g in glyphs]), device=dev)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--policy", type=Path, default=None)
    p.add_argument("--pool", type=Path, default=None)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    sets = evaluation_sets(builder, REPO / "data/glyph_sources", "ma_shan_zheng", args.hanzi, args.other, args.pseudo)
    glyphs = [g for v in sets.values() for g in v]
    rows, lengths, targets = batch(glyphs, dev)
    roll = GpuPlanRollout(brush, CANVAS_MM, dev)
    fresh = FoveaActor(PLAN_VECTOR_DIM).to(dev).eval()
    zero = roll.run(fresh, rows, lengths, targets)
    exact = GpuBrushStepper(brush, CANVAS_MM, len(glyphs), dev).replay_iou(rows, lengths, targets)
    summary: dict[str, object] = {"glyphs": [g.name for g in glyphs],
                                  "zero_residual_iou": zero.iou.tolist(), "replay_iou": exact.tolist(),
                                  "zero_residual_max_xy_diff": float((zero.commanded - rows)[..., 0:2].abs().max())}
    print("zero residual", [round(float(x), 4) for x in zero.iou], "replay", [round(float(x), 4) for x in exact],
          "max xy diff", summary["zero_residual_max_xy_diff"], flush=True)
    if args.policy is not None:
        saved = torch.load(args.policy, map_location=dev)
        controller = load_plan_controller(args.policy, dev, 4.0, ORIGIN_MM, EM_MM)
        assert isinstance(controller, PlanActorController), "a step residual is needed"
        gpu = roll.run(ContextPolicy(controller.actor), rows, lengths, targets)
        cpu_iou, diffs = [], []
        for i, g in enumerate(glyphs):
            rec = PlanRollout(BrushStepper(brush, CANVAS_MM)).run(g, controller)
            cpu_iou.append(rec.score.iou)
            diffs.append(float(np.abs(gpu.commanded[i, :len(g.rows), 0:2].cpu().numpy() - rec.commanded[:, 0:2]).max()))
        summary["policy"] = {"path": str(args.policy), "residual": saved["residual"], "gpu_iou": gpu.iou.tolist(),
                             "cpu_iou": cpu_iou, "max_pose_diff": diffs}
        print("policy GPU", [round(float(x), 4) for x in gpu.iou], "CPU", [round(x, 4) for x in cpu_iou],
              "max pose diff", [f"{d:.1e}" for d in diffs], flush=True)
    if args.pool is not None:
        pool = TrainingPool.load(args.pool)
        chosen = [g for s in SOURCES for g in pool[s][:args.batch // len(SOURCES) + 1]][:args.batch]
        rows, lengths, targets = batch(chosen, dev)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        rec = roll.run(fresh, rows, lengths, targets, record_stride=4, snapshot_every=16)
        torch.cuda.synchronize()
        seconds = time.time() - start
        summary["timing"] = {"glyphs": len(chosen), "steps": int(rows.shape[1] - 1), "seconds": seconds,
                             "ms_per_step": 1000 * seconds / (rows.shape[1] - 1), "samples": len(rec.samples.glyph),
                             "snapshots": len(rec.snapshots.glyph),
                             "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "mean_iou": float(rec.iou.mean())}
        print("timing", summary["timing"], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
