"""Turn the left arm's wrist 3, every other joint held: back to its home value (`left_arm.HOME_JOINTS_LEFT`), or with
`--world` to where the gripper faces the world as it does at home (its closing direction's heading the same; the base
may have turned since). One `execute` through the robot server, which takes the mirrored world's right-arm joints
(`pick_anything.real.mirror`).

Usage (robot host, the server running with --arm left):  .venv/bin/python scripts/brush_wrist3_home.py [--world]"""

import argparse

import mujoco
import numpy as np

from pick_anything.control.segment_executor import CONTROL_HZ
from pick_anything.real.left_arm import HOME_JOINTS_LEFT, facing_home, heading
from pick_anything.real.mirror import ArmMirror
from pick_anything.real.motion_guard import arm_scene
from pick_anything.real.protocol import RobotClient
from pick_anything.real.tool_path import split
from pick_anything.real.ur_analytic_ik import UrAnalyticIK
from pick_anything.scene.episode_setup import EpisodeSetup
from pick_anything.scene.pick_scene import ARM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--world", action="store_true", help="face the world as at home instead of wrist 3's home value")
    a = ap.parse_args()
    layout = EpisodeSetup.default().layout
    scene = arm_scene(layout)
    mujoco.mj_forward(scene.model, scene.data)
    mirror = ArmMirror(scene.model, layout.teleop_home[ARM])
    client = RobotClient()
    st = client.state()
    q = np.asarray(st["joints"], dtype=float)
    left = mirror.real(q, np.asarray(HOME_JOINTS_LEFT, dtype=float))
    target = left.copy()
    target[5] = HOME_JOINTS_LEFT[5]
    if a.world:
        ik = UrAnalyticIK(scene.model, arm="left", site="left/gripper/pinch")
        target = facing_home(ik, left)
        print(f"gripper heading {np.degrees(heading(ik, left)):.1f}° -> {np.degrees(heading(ik, target)):.1f}° "
              f"(home {np.degrees(heading(ik, HOME_JOINTS_LEFT)):.1f}°)")
    goal = mirror.virtual(target, q)
    print(f"left wrist 3 {np.degrees(left[5]):.1f}° -> {np.degrees(target[5]):.1f}°; other left joints unchanged")
    path = split(np.stack([q, goal]))
    r = client.execute(path, np.full(len(path), float(st["opening_target"])), "wrist 3: the gripper facing the world as at home" if a.world else "wrist 3 back to its home angle",
                       CONTROL_HZ)
    print("done" if not r.stopped else r.stopped)


if __name__ == "__main__":
    main()
