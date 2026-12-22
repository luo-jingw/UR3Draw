"""Find the paper's top with the held brush: at each point the tip goes down `--step-mm` at a time from `--from-mm`
over the assumed paper top (`--paper-top`), one motion per step, so that in step mode the operator sees each step
before the next. When the tip touches the paper (a wet mark, the bristles bending), the operator refuses the next step;
the last step done is the contact. Then the tip rises `--rise-mm` and goes to the next point.

Writes `--out` (JSON): per point its contact height over the assumed paper top (mm; null when no contact down to
`--to-mm`), and `lower_mm`, minus their mean: the value of `follow_tool_path.py --lower-mm` (positive: the paper lies
lower than assumed). `--check`: offline, every step allowed.

Usage (robot host, server with --arm left --tool-tip-mm 0 0 255, the brush held):
    .venv/bin/python scripts/brush_touch.py --at -0.005 0.300 --at -0.035 0.270 --at 0.025 0.330 --out touch.json"""

import argparse
import json
from pathlib import Path

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.planner.grasp_synthesis import down_rot
from pick_anything.real.tool_path import ToolPath
from pick_anything.real.tool_path_runner import LiveRun, make_run

from brush_pick import vertical

OPERATOR = "refused by operator"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--at", type=float, nargs=2, action="append", required=True, help="m, world xy (repeat)")
    ap.add_argument("--paper-top", type=float, default=0.7505, help="m, world z assumed")
    ap.add_argument("--from-mm", type=float, default=5.0)
    ap.add_argument("--to-mm", type=float, default=-4.0)
    ap.add_argument("--step-mm", type=float, default=1.0)
    ap.add_argument("--rise-mm", type=float, default=30.0)
    ap.add_argument("--tool-tip-mm", type=float, nargs=3, default=(0.0, 0.0, 255.0))
    ap.add_argument("--tool-floor-mm", type=float, default=-12.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-joint-vel", type=float, default=0.4)
    ap.add_argument("--max-joint-acc", type=float, default=1.5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=None)
    a = ap.parse_args()
    table = site_facts.table_z()
    run, _ = make_run(a.check, np.asarray(a.tool_tip_mm), a.tool_floor_mm, a.paper_top + a.rise_mm / 1000, table,
                      a.max_joint_vel, a.max_joint_acc, True, a.log)
    rot = down_rot(0.0)
    heights = np.arange(a.from_mm, a.to_mm - 1e-9, -a.step_mm)
    results = []
    for k, xy in enumerate(np.asarray(a.at, dtype=float), 1):
        z = lambda mm: a.paper_top + mm / 1000
        why = run.run(ToolPath("touch", a.paper_top, (vertical(f"point {k}: tip to {heights[0]:+.0f} mm", xy,
                                                               z(a.rise_mm), z(heights[0]), rot, None),)))
        if why:
            print(f"stopped: {why}")
            break
        contact = None
        for h0, h1 in zip(heights[:-1], heights[1:]):
            why = run.run(ToolPath("touch", a.paper_top,
                                   (vertical(f"point {k}: tip to {h1:+.0f} mm (Enter; refuse once it touches)", xy,
                                             z(h0), z(h1), rot, None),)))
            if why:
                if isinstance(run, LiveRun) and OPERATOR in why:
                    contact = float(h0)
                break
        results.append(dict(point=xy.tolist(), contact_mm=contact))
        print(f"point {k} ({xy[0]:.3f}, {xy[1]:.3f}): contact at {contact} mm over the assumed paper top")
        last = contact if contact is not None else float(heights[-1]) if not why else float(h0)
        why = run.run(ToolPath("touch", a.paper_top, (vertical(f"point {k}: rise", xy, z(last), z(a.rise_mm), rot,
                                                               None),)))
        if why:
            print(f"stopped: {why}")
            break
    found = [r["contact_mm"] for r in results if r["contact_mm"] is not None]
    out = dict(paper_top_assumed=a.paper_top, points=results,
               lower_mm=round(-float(np.mean(found)), 2) if found else None)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
