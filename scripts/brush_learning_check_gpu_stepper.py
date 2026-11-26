"""Check the GPU stepper (`GpuBrushStepper`) against the CPU stepper (`BrushStepper`): ink, poses and state vectors.

Cases: `--programs` random 6-axis handle programs (`StrokeSampler`, orientation probability 1, seed `--seed`) run as
one batch; the planner's rows of the evaluation glyphs `--hanzi`, `--other`, `--pseudo` replayed (`replay_iou`); with
`--rows DIR`, saved rows of those glyphs (`DIR/<glyph>.npy`, e.g. ES results) replayed too. Printed: differing pixels
per case and in total, the largest pose and state-vector differences, and the time of a batch of `--batch` copies of
the first glyph against `--batch` CPU replays. Writes `summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_gpu_stepper.py --out runs/brush_learning/six_axis/gpu_check
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.eval_sets import evaluation_sets
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.replay_farm import replay_iou
from ur3_draw.brush_learning.stroke_sampler import StrokeSampler, StrokeSamplerSettings
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--programs", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hanzi", default="中国人")
    p.add_argument("--other", default="AB")
    p.add_argument("--pseudo", type=int, default=2)
    p.add_argument("--rows", type=Path, default=None)
    p.add_argument("--batch", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    brush = BrushConfig.load(args.brush)
    cpu = BrushStepper(brush, CANVAS_MM)
    summary: dict[str, object] = {}
    # random programs
    sampler = StrokeSampler(StrokeSamplerSettings(orientation_probability=1.0))
    rng = np.random.default_rng(args.seed)
    programs = [sampler.sample(rng) for _ in range(args.programs)]
    gpu = GpuBrushStepper(brush, CANVAS_MM, len(programs), dev)
    t_max = max(len(pr.actions) for pr in programs)
    gpu.reset(torch.as_tensor(np.stack([pr.start for pr in programs]), device=dev))
    pose_err = state_err = 0.0
    for t in range(t_max):
        acts = np.zeros((len(programs), 6))
        active = np.zeros(len(programs), dtype=bool)
        for i, pr in enumerate(programs):
            if t < len(pr.actions):
                acts[i] = pr.actions[t]
                active[i] = True
        gpu.step(torch.as_tensor(acts, device=dev), torch.as_tensor(active, device=dev))
    g_mask = gpu.mask().cpu().numpy()
    g_pose = gpu.pose().cpu().numpy()
    g_state = gpu.state_vector().cpu().numpy()
    diffs = []
    for i, pr in enumerate(programs):
        cpu.reset(pr.start)
        for a in pr.actions:
            cpu.step(a)
        diffs.append(int(np.count_nonzero((cpu.mask() > 0) != g_mask[i])))
        pose_err = max(pose_err, float(np.abs(cpu.pose() - g_pose[i]).max()))
        state_err = max(state_err, float(np.abs(cpu.state_vector() - g_state[i]).max()))
    summary["programs"] = {"count": len(programs), "differing_px_total": int(sum(diffs)),
                           "programs_with_differences": int(sum(d > 0 for d in diffs)),
                           "inked_px_total": int(g_mask.sum()), "pose_err_max": pose_err, "state_err_max": state_err}
    print("programs", summary["programs"], flush=True)
    # planned glyphs and saved rows
    builder = PlannedGlyphBuilder(REPO, brush, PlannerSettings(), CANVAS_MM, 70.0, 15.0)
    sets = evaluation_sets(builder, REPO / "data/glyph_sources", "ma_shan_zheng", args.hanzi, args.other, args.pseudo)
    glyphs = [g for v in sets.values() for g in v]
    cases = [(f"plan {g.name}", g.rows, g.target) for g in glyphs]
    if args.rows is not None:
        for g in glyphs:
            path = args.rows / f"{g.name.replace(':', '_')}.npy"
            if path.exists():
                cases.append((f"rows {g.name}", np.load(path), g.target))
    t_len = max(len(r) for _, r, _ in cases)
    padded = np.stack([np.concatenate([r, np.repeat(r[-1:], t_len - len(r), 0)]) for _, r, _ in cases])
    gpu = GpuBrushStepper(brush, CANVAS_MM, len(cases), dev)
    ious_g = gpu.replay_iou(torch.as_tensor(padded, device=dev), torch.as_tensor([len(r) for _, r, _ in cases],
                                                                                   device=dev),
                            torch.as_tensor(np.stack([tg for _, _, tg in cases]), device=dev)).cpu().numpy()
    g_mask = gpu.mask().cpu().numpy()
    rows_out = []
    for i, (name, rows, target) in enumerate(cases):
        iou_c = replay_iou(cpu, rows, target)
        d = int(np.count_nonzero((cpu.mask() > 0) != g_mask[i]))
        rows_out.append({"case": name, "iou_cpu": iou_c, "iou_gpu": float(ious_g[i]), "differing_px": d})
        print(rows_out[-1], flush=True)
    summary["replays"] = rows_out
    # throughput
    g0 = glyphs[0]
    start = time.time()
    for _ in range(4):
        replay_iou(cpu, g0.rows, g0.target)
    cpu_s = (time.time() - start) / 4
    batch = GpuBrushStepper(brush, CANVAS_MM, args.batch, dev)
    rows_b = torch.as_tensor(np.repeat(g0.rows[None], args.batch, 0), device=dev)
    rows_b = rows_b + torch.randn_like(rows_b) * torch.tensor([0.2, 0.2, 0.1, 0.0, 0.0, 0.0], device=dev,
                                                              dtype=rows_b.dtype)
    lengths = torch.full((args.batch,), len(g0.rows), device=dev)
    targets = torch.as_tensor(np.repeat(g0.target[None], args.batch, 0), device=dev)
    torch.cuda.synchronize()
    start = time.time()
    batch.replay_iou(rows_b, lengths, targets)
    torch.cuda.synchronize()
    gpu_s = time.time() - start
    summary["throughput"] = {"glyph": g0.name, "rows": len(g0.rows), "cpu_replay_s": cpu_s, "gpu_batch": args.batch,
                             "gpu_batch_s": gpu_s, "gpu_replays_per_s": args.batch / gpu_s,
                             "cpu_replays_per_s_one_process": 1.0 / cpu_s,
                             "gpu_mib": torch.cuda.max_memory_allocated() / 2**20}
    print("throughput", summary["throughput"], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
