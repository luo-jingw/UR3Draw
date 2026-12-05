"""The kinematic footprint's factors fitted to the ink an Isaac Sim FEM tuft wrote for the calibration pattern.

Usage: .venv/bin/python experiments/engine_compare/isaac_brush_fit.py --pattern runs/engines/isaac_train/pattern \
           --out runs/engines/isaac_train/fit [--bound 2.0]

- Observed: `<pattern>/isaac.npz` → `final_ink`, the pattern's cell raster written in Isaac Sim
  (`canvas_rows_replay.py --pattern`, `isaac_glyph_replay.py`), in the canvas mask's orientation.
- Fit: `BrushIdentifier.fit` from the nominal brush `--brush`: differential evolution on the log factors of
  `MISMATCH_FIELDS`, each within [1 / (1 + `--bound`), 1 + `--bound`] narrowed to the valid configs: `press_ratio`
  stays at least 1, and each lean gain times `MAX_LEAN` below `GAIN_LIMIT` (`DraggedFootprintModel.set_lean`); the
  mismatch is the cells where the model's ink and the observed
  ink differ, over the observed inked cells.
- Writes `<out>/fit.json` (factors, mismatch and IoU against the observed ink for the nominal and the fitted model,
  ink areas, replays, seconds), `<out>/isaac_fitted.json` (the fitted brush config) and `<out>/pattern.png` (per
  model against the Isaac ink: black both, orange only Isaac, blue only the model).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ur3_draw.brush_learning.brush_identifier import BrushIdentifier, mismatch
from ur3_draw.brush_learning.brush_mismatch import MISMATCH_FIELDS, with_factors
from ur3_draw.brush_learning.calibration_pattern import CalibrationPattern
from ur3_draw.brush_learning.pose6 import MAX_LEAN
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[2]
GAIN_LIMIT = 0.98


def limits(nominal: BrushConfig, bound: float) -> tuple[tuple[float, float], ...]:
    out = []
    for name in MISMATCH_FIELDS:
        lo, hi = 1.0 / (1.0 + bound), 1.0 + bound
        if name == "press_ratio":
            lo = max(lo, 1.001 / nominal.dragged.press_ratio)
        if name.startswith("lean_footprint."):
            gain = getattr(nominal.dragged.lean_footprint, name.split(".")[1])
            hi = min(hi, GAIN_LIMIT / (gain * MAX_LEAN))
        out.append((lo, hi))
    return tuple(out)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def against(model: np.ndarray, observed: np.ndarray) -> np.ndarray:
    img = np.full(model.shape + (3,), 255, np.uint8)
    img[observed & ~model] = (235, 140, 40)
    img[model & ~observed] = (60, 120, 220)
    img[model & observed] = (25, 25, 25)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pattern", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged_lean.json")
    p.add_argument("--bound", type=float, default=2.0)
    p.add_argument("--population", type=int, default=8, help="members per factor")
    p.add_argument("--generations", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nominal = BrushConfig.load(args.brush)
    observed = np.load(args.pattern / "isaac.npz")["final_ink"].astype(bool)
    identifier = BrushIdentifier(nominal, CalibrationPattern.default().rows(), args.workers)
    try:
        start = identifier.masks(np.ones((1, len(MISMATCH_FIELDS))))[0]
        box = limits(nominal, args.bound)
        result = identifier.fit(observed, args.bound, args.population, args.generations, args.seed, limits=box)
        fitted = identifier.masks(np.array([[result.factors[f] for f in MISMATCH_FIELDS]]))[0]
    finally:
        identifier.close()
    with_factors(nominal, result.factors).save(args.out / "isaac_fitted.json")
    summary = {
        "factors": result.factors, "limits": dict(zip(MISMATCH_FIELDS, box)),
        "mismatch_nominal": mismatch(start, observed), "mismatch_fitted": result.mismatch,
        "iou_nominal": iou(start, observed), "iou_fitted": iou(fitted, observed),
        "area_isaac_px": int(observed.sum()), "area_nominal_px": int(start.sum()), "area_fitted_px": int(fitted.sum()),
        "replays": result.replays, "seconds": result.seconds, "history": result.history,
    }
    (args.out / "fit.json").write_text(json.dumps(summary, indent=1) + "\n")
    picture = np.concatenate([against(np.zeros_like(observed), observed), np.full((observed.shape[0], 8, 3), 255,
                              np.uint8), against(start, observed), np.full((observed.shape[0], 8, 3), 255, np.uint8),
                              against(fitted, observed)], axis=1)
    Image.fromarray(picture).save(args.out / "pattern.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
