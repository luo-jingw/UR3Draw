"""Move the left gripper's pinch straight up or down by `--mm` (negative: down), its orientation kept: one `execute`
through the robot server (step mode: the operator confirms it).

Usage (robot host, the server running with --arm left):  .venv/bin/python scripts/brush_raise.py --mm 100"""

import argparse

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.real.tool_path import ToolPath
from pick_anything.real.tool_path_runner import make_run

from brush_pick import vertical


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mm", type=float, required=True)
    a = ap.parse_args()
    table = site_facts.table_z()
    run, joints = make_run(False, np.zeros(3), -12.0, -np.inf, table, 0.4, 1.5, False, None)
    q = np.asarray(run.client.state()["joints"], dtype=float)
    p, R = joints.tip_of(q)  # the pinch (no tool)
    seg = vertical(f"pinch {'up' if a.mm > 0 else 'down'} {abs(a.mm):.0f} mm (from {100 * (p[2] - table):.1f} cm over "
                   f"the table)", p[:2], p[2], p[2] + a.mm / 1000, R, None)
    why = run.run(ToolPath("raise", p[2], (seg,)))
    print("done" if not why else f"stopped: {why}")


if __name__ == "__main__":
    main()
