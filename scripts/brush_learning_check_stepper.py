"""Check that the brush-learning stepper writes the ink of the scene's `BrushInk` for the same 6-axis handle poses.

For `--programs` random handle programs (`StrokeSampler`, seed `--seed`) the stepper runs the program; with
`--orientation` each program also gets a random smooth orientation (`random_orientation`: twist and lean vector
interpolated between random keys, lean up to `--max-lean-deg`) added to the program's per-step changes. The
commanded poses after each step are fed to a `BrushInk` of the brush scene as tip positions with yaw = pen yaw + twist, the lean and its
world azimuth, with the canvas placed on the paper so that the two rasters share their pixel grid. Printed per
program: inked pixels of each and the number of differing pixels over the canvas. Writes `summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_stepper.py --out runs/brush_learning/check_stepper
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.brush_learning.pose6 import TWIST, vertical, world_lean_vector
from ur3_draw.brush_learning.stroke_sampler import StrokeSampler, StrokeSamplerSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_rig import Workcell

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
GRID_OFFSET_PX = (60, 20)  # canvas corner on the paper raster (rows, columns)


def random_orientation(rng: np.random.Generator, count: int, max_lean: float) -> np.ndarray:
    """(count, 3) twist and canvas lean vector, linear between random keys every 5-20 rows: twist in +-0.6 rad,
    lean magnitude up to `max_lean` towards a random direction."""
    keys = [0]
    while keys[-1] < count - 1:
        keys.append(min(count - 1, keys[-1] + int(rng.integers(5, 21))))
    twist = rng.uniform(-0.6, 0.6, len(keys))
    lean = rng.uniform(0.0, max_lean, len(keys))
    direction = rng.uniform(-np.pi, np.pi, len(keys))
    values = np.stack([twist, lean * np.cos(direction), lean * np.sin(direction)], axis=1)
    rows = np.arange(count)
    return np.stack([np.interp(rows, keys, values[:, j]) for j in range(3)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    parser.add_argument("--programs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--orientation", action="store_true")
    parser.add_argument("--max-lean-deg", type=float, default=25.0)
    args = parser.parse_args()
    config = BrushConfig.load(args.brush)
    cell = Workcell(REPO, config)
    scene = cell.factory.brush_scene(cell.canvas, cell.brush)
    ink = BrushInk(scene.arm_scene.model, scene.paper_texture_id, scene.tuft_geom_id, cell.canvas, cell.frame,
                   cell.brush)
    px_per_m = config.paper_px_per_m
    paper_origin = cell.paper_centre - np.asarray(cell.canvas.paper.size_xy) / 2.0
    origin = paper_origin + np.asarray(GRID_OFFSET_PX, dtype=float) / px_per_m
    stepper = BrushStepper(config, CANVAS_MM)
    sampler = StrokeSampler(StrokeSamplerSettings(canvas_mm=CANVAS_MM))
    rng = np.random.default_rng(args.seed)
    size_px = int(round(CANVAS_MM * px_per_m / MM_PER_M))
    rows = []
    for i in range(args.programs):
        program = sampler.sample(rng)
        start = vertical(program.start)
        actions = vertical(np.asarray(program.actions, dtype=float))
        if args.orientation:
            orientation = random_orientation(rng, len(actions) + 1, np.radians(args.max_lean_deg))
            start[TWIST:] = orientation[0]
            actions[:, TWIST:] = np.diff(orientation, axis=0)
        stepper.reset(start)
        commanded = [stepper.pose()]
        for action in actions:
            stepper.step(action)
            commanded.append(stepper.pose())
        stepper_mask = stepper.mask() > 0
        ink.reset()
        for pose in commanded:
            xy = origin + CanvasFrame.to_world(pose[:2])
            lean = world_lean_vector(pose)
            beta = float(np.hypot(lean[0], lean[1]))
            ink.update(np.array([xy[0], xy[1], cell.paper_top - pose[2] / MM_PER_M]),
                       cell.canvas.pen_yaw + float(pose[TWIST]), beta, float(np.arctan2(lean[1], lean[0])))
        scene_mask = ink.record().paper_mask > 0
        r0, c0 = GRID_OFFSET_PX
        crop = scene_mask[r0:r0 + size_px, c0:c0 + size_px]
        outside = int(scene_mask.sum() - crop.sum())
        diff = int(np.count_nonzero(crop != stepper_mask))
        rows.append({"program": i, "steps": int(len(actions)), "stepper_px": int(stepper_mask.sum()),
                     "scene_px": int(scene_mask.sum()), "scene_px_outside_canvas": outside, "differing_px": diff})
        print(rows[-1])
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"programs": args.programs, "seed": args.seed, "brush": str(args.brush),
               "orientation": args.orientation, "max_lean_deg": args.max_lean_deg,
               "differing_px_total": int(sum(r["differing_px"] for r in rows)),
               "scene_px_outside_canvas_total": int(sum(r["scene_px_outside_canvas"] for r in rows)), "rows": rows}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("differing px total", summary["differing_px_total"], "outside", summary["scene_px_outside_canvas_total"])


if __name__ == "__main__":
    main()
