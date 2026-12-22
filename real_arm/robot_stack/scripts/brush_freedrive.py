"""Turn the left arm's freedrive (teach mode) on or off through the robot server, which keeps the gripper as it is.
While it is on, the arm is moved by hand and the server refuses every motion. The operator confirms at the server.

Usage (robot host, the server running with --arm left):  .venv/bin/python scripts/brush_freedrive.py on|off"""

import argparse

from pick_anything.real.protocol import RobotClient

WAIT_S = 600.0  # the operator's confirmation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("state", choices=("on", "off"))
    a = ap.parse_args()
    h, _ = RobotClient().request({"cmd": "freedrive", "on": a.state == "on"}, timeout=WAIT_S)
    print(f"freedrive {a.state}: " + ("done" if h.get("ok") else h.get("refused", "refused")))


if __name__ == "__main__":
    main()
