"""Move the held brush's tip horizontally by `--dx --dy` (m, world), its height and orientation kept: one `execute`
through the robot server.

Usage (robot host, the server running with --arm left):
    .venv/bin/python scripts/brush_shift.py --dx 0.02 --dy 0 [--tool-tip-mm 0 0 200.2]"""

import argparse

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.real.tool_path import ToolPath
from pick_anything.real.tool_path_runner import make_run

from brush_pick import sideways


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dy", type=float, required=True)
    ap.add_argument("--tool-tip-mm", type=float, nargs=3, default=(0.0, 0.0, 200.2))
    a = ap.parse_args()
    run, joints = make_run(False, np.asarray(a.tool_tip_mm), -12.0, -np.inf, site_facts.table_z(), 0.4, 1.5, True, None)
    p, R = joints.tip_of(np.asarray(run.client.state()["joints"], dtype=float))
    q = p + np.array([a.dx, a.dy, 0.0])
    seg = sideways(f"tip moved by ({a.dx * 1000:+.1f}, {a.dy * 1000:+.1f}) mm", p, q, R, None)
    why = run.run(ToolPath("shift", p[2], (seg,)))
    print(f"tip from ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}) to ({q[0]:.4f}, {q[1]:.4f})", "done" if not why else why)


if __name__ == "__main__":
    main()
