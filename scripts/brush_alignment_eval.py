"""Alignment evaluation: plan-residual students and open-loop rows written by a brush that differs from the model, the
model run beside it as a twin (`TwinRollout`, `ur3_draw/brush_learning/twin_rollout.py`).

Usage: .venv/bin/python scripts/brush_alignment_eval.py --out FILE.json \\
    --condition nominal=0,0,0,0,0 --condition brush10_s1=0.1,1,0,0,0 [--per-source N] [--methods ...]

Glyphs: those of `--glyphs` (a held-out evaluation's JSON, its "glyphs"), taken from `--pool`; with `--per-source` the
first N of each source. Condition `NAME=scale,seed,depth_mm,mount_mm,mount_deg`:
- the world brush `BrushMismatch(scale, seed).config(nominal)` (`brush_mismatch.py`); the twin is the nominal brush
  (`--brush`), or with `--twin-brush-dir` the config `<dir>/<NAME>.json` where it exists (e.g. the brush identified
  from the calibration pattern, `scripts/brush_identify.py configs`);
- the world presses `depth_mm` deeper than commanded (the paper top that much higher than assumed);
- the wrist camera's mount off by `mount_mm` and `mount_deg` (`mounted_geometry`, seed `seed`), for the methods that
  read the camera.
Methods (`--methods`):
- `plan`: the plan's rows, open loop;
- `scheme_d`: the per-stroke optimised rows of `--rows-dir` (`<glyph>.npy`), open loop, on the glyphs that have them;
- `oracle`: the privileged student (`--privileged`) on the world brush's state and exact ink (`WorldSource`);
- `twin`: the privileged student on the twin's state and exact ink (`TwinSource`);
- `sensed`: the sensed student (`--sensed`) on the world (force from its depth, ink through the camera model);
- `map`: the privileged student on the world brush's state and the camera's ink map (`CameraInkMap`): the ink
  reconstruction alone;
- `map_twin`: the twin's state and the camera's ink map;
- `fused`: the twin's state and the twin's ink corrected by the camera (`FusedInkMap`).
The camera maps read with the noise of the sensed student's settings and the condition's mount, with hover readings
before each segment unless `--no-hover`.
Writes `--out`: per condition its parameters, the brush factors, and per method the mean IoU of the world's ink, per
source, and per glyph (with the twin's IoU for the students). Prints a table of the means.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.brush_mismatch import BrushMismatch, mounted_geometry
from ur3_draw.brush_learning.camera_ink_map import CameraInkMap
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.fused_ink_map import FusedInkMap
from ur3_draw.brush_learning.gpu_plan_observation import GpuPlanObserver
from ur3_draw.brush_learning.input_source import InputSource, TwinSource, WorldSource
from ur3_draw.brush_learning.observer_choice import CANVAS, GEOMETRY, PRIVILEGED, SENSED, ObserverChoice
from ur3_draw.brush_learning.plan_observer import ObserverFactory
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.sensed_observation import SensedSettings, sensed_factory
from ur3_draw.brush_learning.training_pool import SOURCES, TrainingPool
from ur3_draw.brush_learning.twin_rollout import TwinRollout
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.runtime.wrist_geometry import WristGeometry

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
METHODS: tuple[str, ...] = ("plan", "scheme_d", "oracle", "twin", "sensed", "map", "map_twin", "fused")
STUDENTS: frozenset[str] = frozenset({"oracle", "twin", "map", "map_twin", "fused"})


def load_actor(path: Path, dev: torch.device, expected: str) -> FoveaActor:
    saved = torch.load(path, map_location=dev)
    choice = ObserverChoice.of_saved(saved)
    if choice.name != expected:
        raise SystemExit(f"{path}: observation {choice.name}, expected {expected}")
    actor = FoveaActor(saved["vector_dim"], saved["width"], choice.channels).to(dev).eval()
    actor.load_state_dict(saved["policy"])
    return actor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=Path, default=REPO / "runs/brush_learning/six_axis/rl/pool_v1.npz")
    p.add_argument("--glyphs", type=Path, default=REPO / "runs/brush_learning/six_axis/sensed/heldout_full.json")
    p.add_argument("--per-source", type=int, default=0)
    p.add_argument("--privileged", type=Path,
                   default=REPO / "runs/brush_learning/six_axis/sensed/full_privileged/best_policy.pt")
    p.add_argument("--sensed", type=Path,
                   default=REPO / "runs/brush_learning/six_axis/sensed/full_sensed/best_policy.pt")
    p.add_argument("--rows-dir", type=Path,
                   default=REPO / "runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows")
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--condition", action="append", required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--no-hover", action="store_true")
    p.add_argument("--twin-brush-dir", type=Path, default=None)
    args = p.parse_args()
    dev = torch.device("cuda")
    nominal = BrushConfig.load(args.brush)
    pool = TrainingPool.load(args.pool)
    by_name = {g.name: (s, g) for s in SOURCES for g in pool[s]}
    names = json.loads(args.glyphs.read_text())["glyphs"]
    if args.per_source > 0:
        names = [n for s in SOURCES for n in [m for m in names if by_name[m][0] == s][:args.per_source]]
    glyphs: list[PlannedGlyph] = [by_name[n][1] for n in names]
    source = [by_name[n][0] for n in names]
    order = np.argsort([len(g.rows) for g in glyphs])
    batches = [order[c:c + args.batch] for c in range(0, len(order), args.batch)]
    tensors = [GlyphTensors.of([glyphs[i] for i in idx], dev) for idx in batches]
    d_rows = {i: np.load(args.rows_dir / f"{g.name.replace(':', '_')}.npy") for i, g in enumerate(glyphs)
              if (args.rows_dir / f"{g.name.replace(':', '_')}.npy").exists()}
    d_index = np.array(sorted(d_rows, key=lambda i: len(d_rows[i])))
    d_batches = [d_index[c:c + args.batch] for c in range(0, len(d_index), args.batch)]
    d_tensors = [GlyphTensors.of([glyphs[i] for i in idx], dev, [d_rows[i] for i in idx]) for idx in d_batches]
    privileged = load_actor(args.privileged, dev, PRIVILEGED) if STUDENTS & set(args.methods) else None
    sensed_saved = torch.load(args.sensed, map_location=dev) if "sensed" in args.methods else None
    sensed = load_actor(args.sensed, dev, SENSED) if sensed_saved is not None else None
    geometry = WristGeometry.load(REPO / GEOMETRY)
    pen_yaw = CanvasConfig.load(REPO / CANVAS).pen_yaw
    settings = ObserverChoice.of_saved(sensed_saved).sensed if sensed_saved is not None else SensedSettings()
    noise = settings.camera_noise
    px_per_mm = nominal.paper_px_per_m / 1000.0
    print({s: source.count(s) for s in SOURCES}, "scheme D glyphs", len(d_index), flush=True)

    def summarise(ious: np.ndarray, index: np.ndarray) -> dict[str, object]:
        src = [source[i] for i in index]
        return {"mean": float(ious.mean()), "by_source": {s: float(np.mean([v for v, t in zip(ious, src) if t == s]))
                                                          for s in SOURCES if s in src},
                "iou": ious.tolist(), "glyphs": [names[i] for i in index]}

    result: dict[str, object] = {"glyphs": names, "conditions": {}}
    for spec in args.condition:
        name, values = spec.split("=", 1)
        scale, seed, depth, mount_mm, mount_deg = (float(v) for v in values.split(","))
        seed = int(seed)
        world = BrushMismatch(scale, seed).config(nominal)
        twin_file = None if args.twin_brush_dir is None else args.twin_brush_dir / f"{name}.json"
        twin_brush = BrushConfig.load(twin_file) if twin_file is not None and twin_file.exists() else nominal
        rollout = TwinRollout(world, twin_brush, CANVAS_MM, dev)
        imaging = (mounted_geometry(geometry, mount_mm / 1000.0, np.radians(mount_deg), seed)
                   if mount_mm > 0.0 or mount_deg > 0.0 else None)
        entry: dict[str, object] = {"scale": scale, "seed": seed, "depth_mm": depth, "mount_mm": mount_mm,
                                    "mount_deg": mount_deg, "factors": BrushMismatch.factors(seed, scale),
                                    "twin_brush": str(twin_file) if twin_brush is not nominal else "nominal"}
        t0 = time.time()
        for method in args.methods:
            if method in ("plan", "scheme_d"):
                runs = zip(batches, tensors) if method == "plan" else zip(d_batches, d_tensors)
                ious, index = [], []
                for idx, gt in runs:
                    ious.append(rollout.replay(gt.rows, gt.lengths, gt.targets, depth).cpu().numpy())
                    index.append(idx)
                entry[method] = summarise(np.concatenate(ious), np.concatenate(index))
                continue
            actor = sensed if method == "sensed" else privileged
            factory: ObserverFactory = (sensed_factory(ObserverChoice.of_saved(sensed_saved).sensed, geometry,
                                                       pen_yaw, imaging) if method == "sensed" else GpuPlanObserver)
            ious, twin_ious, index, hover_reads = [], [], [], 0
            for idx, gt in zip(batches, tensors):
                src: InputSource
                if method in ("map", "map_twin", "fused"):
                    kind = FusedInkMap if method == "fused" else CameraInkMap
                    src = kind(geometry, pen_yaw, px_per_mm, noise, dev, "world" if method == "map" else "twin",
                               imaging, not args.no_hover)
                else:
                    src = TwinSource() if method == "twin" else WorldSource()
                observer = factory(gt.targets.shape[1], nominal.paper_px_per_m / 1000.0,
                                   nominal.max_depth * 1000.0, dev)
                rec = rollout.run(actor, gt.rows, gt.lengths, gt.targets, observer, src, depth)
                ious.append(rec.iou.cpu().numpy())
                twin_ious.append(rec.twin_iou.cpu().numpy())
                index.append(idx)
                hover_reads += src.hover_reads if isinstance(src, CameraInkMap) else 0
            out = summarise(np.concatenate(ious), np.concatenate(index))
            out["twin_mean"] = float(np.concatenate(twin_ious).mean())
            out["hover_reads"] = hover_reads
            entry[method] = out
        entry["seconds"] = time.time() - t0
        result["conditions"][name] = entry
        print(name, {m: round(entry[m]["mean"], 4) for m in args.methods}, f"{entry['seconds']:.0f} s", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
