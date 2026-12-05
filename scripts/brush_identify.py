"""Brush identification from a calibration pattern (`ur3_draw/brush_learning/brush_identifier.py`,
`calibration_pattern.py`): which footprint factors matter for the glyphs, which the pattern determines, and the fit.

Usage:
  .venv/bin/python scripts/brush_identify.py matter --out DIR [--levels 0.1 0.2]
  .venv/bin/python scripts/brush_identify.py pattern --out DIR [--step 0.05]
  .venv/bin/python scripts/brush_identify.py fit --out DIR --draw 0.1,1 --draw 0.2,3 [--workers 24]
  .venv/bin/python scripts/brush_identify.py configs --out DIR --fit DIR/fit_camera.json [--truth]

- `matter`: each factor of `MISMATCH_FIELDS` alone at 1 ± each level (`one_field`): the mean IoU of the plan's rows
  on the held-out glyphs (`--glyphs`, 192) and of scheme D's rows on its 64 hanzi (`--rows-dir`), in the GPU stepper.
  Writes `matter.json`.
- `pattern`: the pattern's ink with the nominal brush (`pattern.png`, the strokes' boxes in grey); per factor at
  1 ± `--step`: the pixels that change, per stroke, and the cosine between the factors' signed changes. Writes
  `identifiability.json`.
- `fit`: per draw `scale,seed` the world brush `BrushMismatch(scale, seed)`; its pattern ink observed exactly
  (`--observe exact`) or through the wrist camera from inspection poses (`--observe camera`: `PatternCamera`, the
  world's reading with the sensed student's camera noise, the candidates' without noise); the factors fitted from the
  nominal brush (`BrushIdentifier.fit`, bound `--bound`). Then on the held-out glyphs the
  plan's rows written by the world brush and by the twin (nominal, then identified): the IoU of the world's ink with
  the twin's, and each one's IoU with the target. Writes `fit_<observe>.json` after each draw.
- `configs`: per draw of `--fit` the brush config of the fitted factors (with `--truth`, of the draw's own factors),
  `<out>/<draw>.json`, for `brush_alignment_eval.py --twin-brush-dir` and `brush_learning_stroke_teachers.py --brush`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ur3_draw.brush_learning.brush_identifier import BrushIdentifier, mismatch
from ur3_draw.brush_learning.brush_mismatch import MISMATCH_FIELDS, BrushMismatch, one_field, with_factors
from ur3_draw.brush_learning.calibration_pattern import CalibrationPattern
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.observer_choice import CANVAS, GEOMETRY
from ur3_draw.brush_learning.pattern_camera import PatternCamera
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.sensed_observation import SensedSettings
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.runtime.wrist_geometry import WristGeometry

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
BATCH = 64


class GlyphSet:
    """The held-out glyphs in batches of `BATCH` (plan rows), and scheme D's rows on the glyphs that have them."""

    def __init__(self, pool: Path, glyphs: Path, rows_dir: Path, dev: torch.device) -> None:
        by_name = {g.name: (s, g) for s in SOURCES for g in TrainingPool.load(pool)[s]}
        names = json.loads(glyphs.read_text())["glyphs"]
        self.glyphs: list[PlannedGlyph] = [by_name[n][1] for n in names]
        order = np.argsort([len(g.rows) for g in self.glyphs])
        self.plan = [GlyphTensors.of([self.glyphs[i] for i in order[c:c + BATCH]], dev)
                     for c in range(0, len(order), BATCH)]
        files = {i: rows_dir / f"{g.name.replace(':', '_')}.npy" for i, g in enumerate(self.glyphs)}
        d_index = sorted((i for i, f in files.items() if f.exists()), key=lambda i: len(self.glyphs[i].rows))
        self.d = [GlyphTensors.of([self.glyphs[i] for i in d_index[c:c + BATCH]], dev,
                                  [np.load(files[i]) for i in d_index[c:c + BATCH]])
                  for c in range(0, len(d_index), BATCH)]
        self.dev = dev

    def replay(self, config: BrushConfig, batches: list[GlyphTensors]) -> tuple[np.ndarray, list[torch.Tensor]]:
        """IoU with the targets (G,) and the ink per batch."""
        ious, masks = [], []
        for gt in batches:
            stepper = GpuBrushStepper(config, CANVAS_MM, gt.rows.shape[0], self.dev)
            ious.append(stepper.replay_iou(gt.rows, gt.lengths, gt.targets).cpu().numpy())
            masks.append(stepper.mask())
        return np.concatenate(ious), masks


def pair_iou(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    out = []
    for x, y in zip(a, b):
        inter = (x & y).flatten(1).sum(-1).to(torch.float64)
        union = (x | y).flatten(1).sum(-1).to(torch.float64)
        out.append((inter / union.clamp_min(1.0)).cpu().numpy())
    return float(np.concatenate(out).mean())


def run_matter(args: argparse.Namespace, nominal: BrushConfig) -> None:
    gs = GlyphSet(args.pool, args.glyphs, args.rows_dir, torch.device("cuda"))
    base_plan = float(gs.replay(nominal, gs.plan)[0].mean())
    base_d = float(gs.replay(nominal, gs.d)[0].mean())
    out: dict[str, object] = {"nominal": {"plan": base_plan, "scheme_d": base_d}, "fields": {}}
    print("nominal", round(base_plan, 4), round(base_d, 4), flush=True)
    for name in MISMATCH_FIELDS:
        entry = {}
        for level in args.levels:
            for sign in (-1.0, 1.0):
                factor = 1.0 + sign * level
                config = one_field(nominal, name, factor)
                entry[f"{factor:.2f}"] = {"plan": float(gs.replay(config, gs.plan)[0].mean()),
                                          "scheme_d": float(gs.replay(config, gs.d)[0].mean())}
        out["fields"][name] = entry
        print(name, {k: (round(v["plan"] - base_plan, 4), round(v["scheme_d"] - base_d, 4))
                     for k, v in entry.items()}, flush=True)
    (args.out / "matter.json").write_text(json.dumps(out, indent=1))


def run_pattern(args: argparse.Namespace, nominal: BrushConfig) -> None:
    pattern = CalibrationPattern.default()
    ident = BrushIdentifier(nominal, pattern.rows(), args.workers)
    dim = len(MISMATCH_FIELDS)
    factors = np.ones((1 + 2 * dim, dim))
    for i in range(dim):
        factors[1 + 2 * i, i] = 1.0 + args.step
        factors[2 + 2 * i, i] = 1.0 - args.step
    masks = ident.masks(factors)
    ident.close()
    base = masks[0]
    px = nominal.paper_px_per_m / 1000.0
    boxes = [tuple(int(round(v * px)) for v in b) for b in pattern.boxes(4.0)]
    signed = []
    fields = {}
    for i, name in enumerate(MISMATCH_FIELDS):
        up, down = masks[1 + 2 * i], masks[2 + 2 * i]
        change = up ^ down
        signed.append(up.astype(np.float64) - down.astype(np.float64))
        per_stroke = {s.name: int(change[y0:y1, x0:x1].sum()) for s, (x0, y0, x1, y1) in zip(pattern.strokes, boxes)}
        fields[name] = {"changed_px": int(change.sum()), "up_px": int((up ^ base).sum()),
                        "down_px": int((down ^ base).sum()), "per_stroke": per_stroke}
        top = sorted(per_stroke.items(), key=lambda kv: -kv[1])[:3]
        print(name, fields[name]["changed_px"], top, flush=True)
    s = np.stack([v.ravel() for v in signed])
    norm = np.linalg.norm(s, axis=1)
    cosine = (s @ s.T) / np.maximum(np.outer(norm, norm), 1e-9)
    out = {"step": args.step, "ink_px": int(base.sum()), "rows": int(len(pattern.rows())), "fields": fields,
           "cosine": {a: {b: float(cosine[i, j]) for j, b in enumerate(MISMATCH_FIELDS)}
                      for i, a in enumerate(MISMATCH_FIELDS)}}
    (args.out / "identifiability.json").write_text(json.dumps(out, indent=1))
    picture = np.where(base, 0, 255).astype(np.uint8)
    for x0, y0, x1, y1 in boxes:
        picture[max(y0, 0):y1, [max(x0, 0), min(x1, picture.shape[1] - 1)]] &= 160
        picture[[max(y0, 0), min(y1, picture.shape[0] - 1)], max(x0, 0):x1] &= 160
    Image.fromarray(picture).save(args.out / "pattern.png")
    print("cosine above 0.5:", [(a, b, round(float(cosine[i, j]), 2)) for i, a in enumerate(MISMATCH_FIELDS)
                                for j, b in enumerate(MISMATCH_FIELDS) if j > i and abs(cosine[i, j]) > 0.5])


def run_fit(args: argparse.Namespace, nominal: BrushConfig) -> None:
    pattern = CalibrationPattern.default()
    rows = pattern.rows()
    ident = BrushIdentifier(nominal, rows, args.workers)
    dev = torch.device("cuda")
    gs = GlyphSet(args.pool, args.glyphs, args.rows_dir, dev)
    nominal_iou, nominal_masks = gs.replay(nominal, gs.plan)
    out: dict[str, object] = {"bound": args.bound, "population": args.population, "generations": args.generations,
                              "observe": args.observe, "draws": {}}
    camera: PatternCamera | None = None
    noise = SensedSettings().camera_noise
    if args.observe == "camera":
        torch.manual_seed(args.seed)
        camera = PatternCamera(WristGeometry.load(REPO / GEOMETRY), CanvasConfig.load(REPO / CANVAS).pen_yaw,
                               nominal.paper_px_per_m / 1000.0, ident.shape, pattern.boxes(4.0), noise, dev)
        out["camera"] = {"noise": noise, "valid_share": dict(zip((s.name for s in pattern.strokes),
                                                                  camera.valid_share)),
                         "poses": camera.poses.tolist()}
        print("camera valid share", [round(v, 2) for v in camera.valid_share], flush=True)

    def observe(masks: np.ndarray, noisy: bool) -> np.ndarray:
        return masks if camera is None else camera.read(masks, noise if noisy else 0.0)
    for spec in args.draw:
        scale, seed = float(spec.split(",")[0]), int(spec.split(",")[1])
        truth = BrushMismatch.factors(seed, scale)
        world = BrushMismatch(scale, seed).config(nominal)
        observed = observe(ident.masks(np.array([[truth[n] for n in MISMATCH_FIELDS]])), True)[0]
        start = mismatch(observe(ident.masks(np.ones((1, len(MISMATCH_FIELDS)))), False)[0], observed)
        result = ident.fit(observed, args.bound, args.population, args.generations, args.seed,
                           None if camera is None else lambda m: observe(m, False))
        identified = with_factors(nominal, result.factors)
        world_iou, world_masks = gs.replay(world, gs.plan)
        twin_iou, twin_masks = gs.replay(identified, gs.plan)
        entry = {"scale": scale, "seed": seed, "truth": truth, "fitted": result.factors,
                 "error": {n: result.factors[n] / truth[n] - 1.0 for n in MISMATCH_FIELDS},
                 "pattern_mismatch": {"nominal": start, "fitted": result.mismatch}, "replays": result.replays,
                 "seconds": result.seconds, "history": result.history,
                 "glyphs": {"world_vs_twin_nominal": pair_iou(world_masks, nominal_masks),
                            "world_vs_twin_identified": pair_iou(world_masks, twin_masks),
                            "plan_world": float(world_iou.mean()), "plan_twin_nominal": float(nominal_iou.mean()),
                            "plan_twin_identified": float(twin_iou.mean())}}
        out["draws"][f"brush{round(scale * 100):02d}_s{seed}"] = entry
        print(spec, "pattern mismatch", round(start, 4), "->", round(result.mismatch, 4), f"{result.seconds:.0f} s",
              {n[:12]: round(v, 3) for n, v in entry["error"].items()}, entry["glyphs"], flush=True)
        (args.out / f"fit_{args.observe}.json").write_text(json.dumps(out, indent=1))
    ident.close()


def run_configs(args: argparse.Namespace, nominal: BrushConfig) -> None:
    draws = json.loads(args.fit.read_text())["draws"]
    for name, entry in draws.items():
        factors = entry["truth"] if args.truth else entry["fitted"]
        with_factors(nominal, factors).save(args.out / f"{name}.json")
        print(name, {k.replace("lean_footprint.", "lean."): round(v, 3) for k, v in factors.items()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["matter", "pattern", "fit", "configs"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--glyphs", type=Path, default=REPO / "runs/brush_learning/six_axis/sensed/heldout_full.json")
    p.add_argument("--rows-dir", type=Path,
                   default=REPO / "runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows")
    p.add_argument("--levels", type=float, nargs="+", default=[0.1, 0.2])
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--draw", action="append", default=[])
    p.add_argument("--bound", type=float, default=0.3)
    p.add_argument("--population", type=int, default=8, help="members per factor")
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--observe", choices=["exact", "camera"], default="exact")
    p.add_argument("--fit", type=Path, default=None)
    p.add_argument("--truth", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nominal = BrushConfig.load(args.brush)
    if args.command == "matter":
        run_matter(args, nominal)
    elif args.command == "pattern":
        run_pattern(args, nominal)
    elif args.command == "configs":
        if args.fit is None:
            raise SystemExit("configs needs --fit")
        run_configs(args, nominal)
    else:
        if not args.draw:
            raise SystemExit("fit needs at least one --draw scale,seed")
        run_fit(args, nominal)


if __name__ == "__main__":
    main()
