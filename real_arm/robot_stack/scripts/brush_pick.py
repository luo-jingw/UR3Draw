"""Take the brush from its stand with the left gripper, or put it back (`docs/real_robot.md`, Brush writing).

The brush stands upright in its stand, its tip on the stand's floor `--floor-mm` over the table; the gripper holds the
handle `--grip-mm` over the table, so the tip is `--grip-mm` − `--floor-mm` below the pinch (the server's and the
writing's `--tool-tip-mm`). Tool poses are the tip's, vertical, twist reference along world x (the writing's).

The gripper comes in from the side: its open side (pinch-frame x; world +y at twist reference along x) faces the
handle, so the handle slides between the fingers. Above the pinch the fingers leave about 9 cm free (the gripper's
base starts 9.2 cm above it in the model), so the handle may stand at most that much above the grip height.
present: (transit to) the open gripper with its pinch `--grip-mm` over the table at `--at`, for the operator to put
the brush between the fingers by hand, its tip on the table (then `brush_gripper.py close`; the tip lies `--grip-mm`
below the pinch: the server's and the writing's `--tool-tip-mm 0 0 <grip-mm>` with `--floor-mm 0`).
pick: (transit to) the open gripper `--side-mm` beside the handle at the grip height, on the side `--from` — the
operator sets the stand so that the handle lies on the fingers' path before confirming the next motion —; slide in;
close; up until the tip is `--clear-mm` over the table (out of the stand).
place: (transit to) the tip `--clear-mm` over the stand; down to 2 mm over the floor; open; slide out to the side.

Usage (robot host, the server running with --arm left --tool-tip-mm 0 0 255):
    .venv/bin/python scripts/brush_pick.py --mode present --at -0.20 0.14 --grip-mm 200 --floor-mm 0 [--check]
    .venv/bin/python scripts/brush_pick.py --mode pick --at -0.20 0.20 --grip-mm 200 --clear-mm 100 [--check]"""

import argparse
from pathlib import Path

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.planner.grasp_synthesis import down_rot
from pick_anything.real.tool_path import ToolPath, ToolSegment
from pick_anything.real.tool_path_runner import OPEN, make_run

SPEED = 0.015  # m/s of the tip, straight up or down
STEP = 0.002  # m between samples
TRANSIT_OVER_TABLE = 0.05  # m: the least height of the tip while crossing


def vertical(label: str, xy: np.ndarray, z0: float, z1: float, rot: np.ndarray, opening: float | None) -> ToolSegment:
    n = max(1, int(np.ceil(abs(z1 - z0) / STEP)))
    z = np.linspace(z0, z1, n + 1)
    tip = np.column_stack([np.full(n + 1, xy[0]), np.full(n + 1, xy[1]), z])
    return ToolSegment(label, "vertical", tip, np.repeat(rot[None], n + 1, axis=0),
                       np.r_[0.0, np.full(n, abs(z1 - z0) / n / SPEED)], opening)


def sideways(label: str, a: np.ndarray, b: np.ndarray, rot: np.ndarray, opening: float | None) -> ToolSegment:
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP)))
    tip = a + (b - a) * np.linspace(0.0, 1.0, n + 1)[:, None]
    return ToolSegment(label, "sideways", tip, np.repeat(rot[None], n + 1, axis=0),
                       np.r_[0.0, np.full(n, np.linalg.norm(b - a) / n / SPEED)], opening)


def still(label: str, xy: np.ndarray, z: float, rot: np.ndarray, opening: float) -> ToolSegment:
    return ToolSegment(label, "gripper", np.array([[xy[0], xy[1], z]]), rot[None], np.zeros(1), opening)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("present", "pick", "place"), required=True)
    ap.add_argument("--at", type=float, nargs=2, required=True, help="m, world xy of the handle")
    ap.add_argument("--grip-mm", type=float, default=260.0)
    ap.add_argument("--floor-mm", type=float, default=5.0)
    ap.add_argument("--side-mm", type=float, default=60.0)
    ap.add_argument("--from", dest="side", choices=("+y", "-y"), default="-y", help="world side the gripper comes from")
    ap.add_argument("--clear-mm", type=float, default=150.0)
    ap.add_argument("--close", type=float, default=0.0, help="gripper target that holds the handle (stroke fraction)")
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--tool-floor-mm", type=float, default=-12.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-joint-vel", type=float, default=0.4)
    ap.add_argument("--max-joint-acc", type=float, default=1.5)
    ap.add_argument("--log", type=Path, default=None)
    a = ap.parse_args()
    table = site_facts.table_z()
    tip_mm = np.array([0.0, 0.0, a.grip_mm - a.floor_mm])
    xy, rot = np.asarray(a.at, dtype=float), down_rot(np.radians(a.yaw_deg))
    floor, clear = table + a.floor_mm / 1000, table + a.clear_mm / 1000
    side = np.array([0.0, a.side_mm / 1000 * (1 if a.side == "+y" else -1)])
    if abs(rot[:2, 0] @ np.array([0.0, 1.0])) < 0.99:
        raise SystemExit("--yaw-deg must keep the gripper's open side along world y")
    here, beside = np.r_[xy, floor], np.r_[xy + side, floor]
    if a.mode == "present":
        segs = (still("open gripper at the handover pose: put the brush between the fingers by hand", xy, floor, rot,
                      OPEN),)
    elif a.mode == "pick":
        segs = (sideways("slide onto the handle (stand on the fingers' path?)", beside, here, rot, OPEN),
                still("close on the handle", xy, floor, rot, a.close),
                vertical("lift the brush out of the stand", xy, floor, clear, rot, a.close))
    else:
        segs = (vertical("lower the brush into the stand", xy, clear, floor + 0.002, rot, None),
                still("open", xy, floor + 0.002, rot, OPEN),
                sideways("slide out to the side", here + [0, 0, 0.002], beside + [0, 0, 0.002], rot, OPEN))
    # empty-handed (pick) the gripper goes straight to its first pose; with the brush (place) the tip crosses at least
    # TRANSIT_OVER_TABLE over the table
    transit = table + TRANSIT_OVER_TABLE if a.mode == "place" else -np.inf
    run, _ = make_run(a.check, tip_mm, a.tool_floor_mm, transit, table, a.max_joint_vel,
                      a.max_joint_acc, a.mode == "place", a.log)
    print(f"brush {a.mode} at ({xy[0]:.3f}, {xy[1]:.3f}) m: tool tip {tip_mm[2]:.0f} mm below the pinch")
    why = run.run(ToolPath("brush", floor, segs))
    print("finished" if not why else f"stopped at {why}")


if __name__ == "__main__":
    main()
