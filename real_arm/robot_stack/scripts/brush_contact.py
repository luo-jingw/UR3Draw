"""The brush's length from a contact: with the arm held (freedrive) where the brush tip just touches the paper, the tip
lies on the brush's axis, taken as the pinch frame's z, at the paper top `--contact-z`; the tip is then t = (contact −
pinch z) / R_zz along it. Writes `--out` (JSON: the tip in the pinch frame in mm, the pinch pose, the tilt) and, with
`--set`, gives the tip to the robot server's guard.

Usage (robot host, the server running with --arm left):
    .venv/bin/python scripts/brush_contact.py --out runs/brush_writing/contact.json --set"""

import argparse
import json
from pathlib import Path

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.real.protocol import RobotClient
from pick_anything.real.tool_path_runner import make_run

PAPER_OVER_TABLE = 0.0005  # m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--contact-z", type=float, default=None, help="m, world (default: the table top + 0.5 mm)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", action="store_true", help="set the tip on the robot server's guard")
    a = ap.parse_args()
    table = site_facts.table_z()
    contact = a.contact_z if a.contact_z is not None else table + PAPER_OVER_TABLE
    run, joints = make_run(False, np.zeros(3), -12.0, -np.inf, table, 0.4, 1.5, False, None)
    st = run.client.state()
    p, R = joints.tip_of(np.asarray(st["joints"], dtype=float))
    length = (contact - p[2]) / R[2, 2]
    tip = p + R[:, 2] * length
    tilt = float(np.degrees(np.arccos(min(1.0, -R[2, 2]))))
    out = dict(tip_mm=[0.0, 0.0, round(float(length) * 1000, 1)], contact_z=contact, pinch=p.round(5).tolist(),
               pinch_over_table_cm=round(float(p[2] - table) * 100, 2), tip_xy=tip[:2].round(4).tolist(),
               tilt_deg=round(tilt, 2), opening=st.get("opening"), joints_virtual=st["joints"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    if a.set:
        h, _ = RobotClient().request({"cmd": "tool", "tip_mm": out["tip_mm"]})
        print("guard tool tip:", h)


if __name__ == "__main__":
    main()
