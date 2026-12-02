"""Check that the brush-learning stepper writes the ink of the scene's `BrushInk` for the same 6-axis handle poses.

For `--programs` random handle programs (`StrokeSampler`, seed `--seed`) the stepper runs the program; with
`--orientation` every program gets the sampler's random smooth orientation (`StrokeSamplerSettings`:
`orientation_probability` 1, lean up to `--max-lean-deg`). The commanded poses after each step are fed to a
`BrushInk` of the brush scene as tip positions with yaw = pen yaw + twist, the lean and its world azimuth, with the
canvas placed on the paper so that the two rasters share their pixel grid. Printed per
program: inked pixels of each and the number of differing pixels over the canvas. Writes `summary.json` to `--out`.

Usage: .venv/bin/python scripts/brush_learning_check_stepper.py --out runs/brush_learning/check_stepper
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.canvas_frame import MM_PER_M, CanvasFrame
from ur3_draw.brush_learning.pose6 import TWIST, world_lean_vector
from ur3_draw.brush_learning.stroke_sampler import StrokeSampler, StrokeSamplerSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_rig import Workcell
from ur3_draw.runtime.paper_sheet import PaperSheet
from ur3_draw.scene.sheet_spec import PAPER_GEOM

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0
GRID_OFFSET_PX = (60, 20)  # canvas corner on the paper raster (rows, columns)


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
    model = scene.arm_scene.model
    ink = BrushInk(model, scene.paper_texture_id, scene.tuft_geom_id, cell.canvas, cell.frame, cell.brush,
                   PaperSheet(model, model.geom(PAPER_GEOM).id, cell.paper_centre))
    px_per_m = config.paper_px_per_m
    paper_origin = cell.paper_centre - np.asarray(cell.canvas.paper.size_xy) / 2.0
    origin = paper_origin + np.asarray(GRID_OFFSET_PX, dtype=float) / px_per_m
    stepper = BrushStepper(config, CANVAS_MM)
    sampler = StrokeSampler(StrokeSamplerSettings(canvas_mm=CANVAS_MM,
                                                  orientation_probability=1.0 if args.orientation else 0.0,
                                                  max_lean_deg=args.max_lean_deg))
    rng = np.random.default_rng(args.seed)
    size_px = int(round(CANVAS_MM * px_per_m / MM_PER_M))
    rows = []
    for i in range(args.programs):
        program = sampler.sample(rng)
        stepper.reset(program.start)
        commanded = [stepper.pose()]
        for action in program.actions:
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
        rows.append({"program": i, "steps": int(len(program.actions)), "stepper_px": int(stepper_mask.sum()),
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
