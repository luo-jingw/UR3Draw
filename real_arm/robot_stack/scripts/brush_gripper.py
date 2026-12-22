"""Open or close the left gripper with the arm held where it is: one `execute` of the arm's own joints with the new
gripper target (the server changes the gripper with the arm at rest and waits until it stops moving). In step mode the
operator confirms it at the server's terminal, so the brush can be held between the fingers before pressing Enter.

Usage (robot host, the server running with --arm left):
    .venv/bin/python scripts/brush_gripper.py close      # on the handle (target 0: the fingers stop on it)
    .venv/bin/python scripts/brush_gripper.py open       # hold the brush first: it drops"""

import argparse

import numpy as np

from pick_anything.control.segment_executor import CONTROL_HZ
from pick_anything.real.protocol import RobotClient
from pick_anything.real.tool_path_runner import OPEN


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("open", "close"))
    ap.add_argument("--target", type=float, default=None, help="stroke fraction (default: open 0.433, close 0)")
    a = ap.parse_args()
    target = a.target if a.target is not None else (OPEN if a.action == "open" else 0.0)
    client = RobotClient()
    q = np.asarray(client.state()["joints"], dtype=float)
    label = (f"gripper {a.action} to {target:.3f}, the arm still"
             + (": the brush between the fingers, its tip on the table?" if a.action == "close" else
                ": holding the brush?"))
    r = client.execute(q[None], np.array([target]), label, CONTROL_HZ)
    g = r.state.get("gripper", {})
    print(f"{a.action}: {'done' if not r.stopped else r.stopped}; opening {r.state.get('opening', float('nan')):.3f}, "
          f"target {r.state.get('opening_target', float('nan')):.3f}, grip state {g.get('grip_state')}")


if __name__ == "__main__":
    main()
