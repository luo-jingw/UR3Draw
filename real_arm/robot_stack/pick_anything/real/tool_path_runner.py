"""Tool paths (`tool_path.ToolPath`) executed through the robot server, or checked offline by the server's own guard.

Before a segment whose first tip pose is not where the tool is (more than `REACHED` m or rad), a transit is put in
(`ToolPathJoints.transit`: up to `transit_height`, across, down). A segment's gripper target is its `opening`, or the
target in force. Each segment is one `execute`, so in step mode the operator confirms each one.

- `OfflineRun`: no server; the left arm starts at the mirror of the policy's start pose, or with the tool held, over
  the path's first tip pose at the transit height (where a pick leaves it); every motion is mapped to the left arm (`ArmMirror.path_to_left`) and planned by `MotionGuard` with the tool tip check; prints one line a motion.
- `LiveRun`: the robot server (`protocol.RobotClient`); stops at the first motion refused or stopped and returns why.
`run(path)` returns '' when every segment ran, otherwise the label and the reason of the first one that did not.
`run_joined(path)`: the transit and every segment as one motion, so the strokes follow one another without a stop:
each part is first smoothed (`smoothed`: the rows' corners, one every 0.1 s, would otherwise set the acceleration) and
slowed by itself to `JOIN_MARGIN` of the speed and acceleration caps, so that the server does not slow the whole motion
to its slowest part's pace."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from ..control.segment_executor import CONTROL_HZ
from ..scene.episode_setup import EpisodeSetup
from ..scene.pick_scene import ARM
from .mirror import ArmMirror
from .motion_guard import GuardLimits, MotionGuard, arm_scene, slowdown
from .protocol import RobotClient
from .tool_path import ToolMount, ToolPath, ToolPathJoints, ToolSegment, homed_between, split
from .left_arm import HOME_JOINTS_LEFT, facing_home, heading, wrist3_range
from .ur_analytic_ik import UrAnalyticIK

JOIN_MARGIN = 0.9  # of the caps each joined part is timed to (the server times to 0.95 of them)
JOIN_TRIES = 6  # slow-down rounds per joined part: slowed, checked on the left arm, slowed by what is still over
SMOOTH = 3.0  # waypoints (0.1 s at 30 Hz, one row): the Gaussian smoothing of a joined part; the tip leaves the stroke
# path by at most ~1.3 mm (永 rows), and the strokes run ~3x faster than at the rows' corners
RAMP = 4  # waypoints over which a joined part speeds up from rest and slows to rest (0.13 s at 30 Hz)
REACHED = 0.002  # m or rad: a segment starting this near the tool needs no transit
OPEN = 0.433  # stroke fraction: the gripper's open command


@dataclass(frozen=True)
class Outcome:
    label: str
    stopped: str  # '' when it ran
    seconds: float
    info: dict


class ToolRun(Protocol):
    def run(self, path: ToolPath) -> str: ...


def joined(joints: ToolPathJoints, path: ToolPath, q: np.ndarray, transit_height: float, vel: float, acc: float,
           mirror: ArmMirror, face: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """(N, 6) waypoints at the joints' rate: with `face` (mirrored joints -> the same with the gripper facing the world
    as at home, `Facing`) first that turn of wrist 3 alone, then a transit to the first segment where needed, every
    segment, and with `face` that turn again at the end; with `face.rotation` (the tool vertical, the gripper facing
    the world as at home) also a turn to it after every stroke (`tool_path.homed_between`); each
    part timed by itself to `JOIN_MARGIN` of the caps and eased at both ends (`retimed`), so that no joint's speed jumps where
    two parts meet. The caps bind the left arm's joints, which the server checks: each part is slowed, mapped to them
    (`mirror`) and checked, and slowed by what is still over, for up to `JOIN_TRIES` rounds."""
    parts, now = [], np.asarray(q, dtype=float)
    left_now = mirror.real(now, np.asarray(HOME_JOINTS_LEFT, dtype=float))

    def add(label: str, part: np.ndarray) -> None:
        nonlocal left_now, now
        scale, timed, left = 1.0, part, None
        for _ in range(JOIN_TRIES):
            timed = retimed(part, scale, RAMP)
            left, why = mirror.path_to_left(timed, left_now)
            if left is None:
                raise ValueError(f"{label}: the mirrored path: {why}")
            over = max(slowdown(left, joints.hz, JOIN_MARGIN * vel, JOIN_MARGIN * acc))
            if over <= 1.0:
                break
            scale *= over * 1.02
        left_now = left[-1]
        parts.append(timed if not parts else timed[1:])
        now = part[-1]

    def turn(label: str) -> None:
        goal = face(now)
        if float(np.abs(goal - now).max()) > 1e-4:
            add(label, split(np.stack([now, goal])))

    if face is not None:
        turn("facing home")
    segs = list(path.segments)
    if face is not None and getattr(face, "rotation", None) is not None:
        segs = homed_between(segs, face.rotation)
    if needs_transit(joints, now, segs[0]):
        segs.insert(0, joints.transit("transit", joints.tip_of(now), (segs[0].tip[0], segs[0].rotation[0]),
                                      transit_height, segs[0].opening))
    for seg in segs:
        add(seg.label, smoothed(joints.segment(seg, now), SMOOTH))
    if face is not None:
        turn("facing home at the end")
    return np.concatenate([np.asarray(q, dtype=float)[None], np.concatenate(parts)[1:]])


class Facing:
    """Mirrored (virtual right-arm) joints -> the same with the left wrist 3 turned so that the gripper faces the world
    as at home (`left_arm.facing_home`), the other joints kept."""

    def __init__(self, model, mirror: ArmMirror) -> None:
        self.ik = UrAnalyticIK(model, arm="left", site="left/gripper/pinch")
        self.mirror = mirror
        h = heading(self.ik, HOME_JOINTS_LEFT)
        y, z = np.array([np.cos(h), np.sin(h), 0.0]), np.array([0.0, 0.0, -1.0])
        self.rotation = np.stack([np.cross(y, z), y, z], axis=1)  # the tool vertical, facing the world as at home

    def __call__(self, q: np.ndarray) -> np.ndarray:
        left = self.mirror.real(q, np.asarray(HOME_JOINTS_LEFT, dtype=float))
        return self.mirror.virtual(facing_home(self.ik, left), q)


def smoothed(path: np.ndarray, sigma: float) -> np.ndarray:
    """The waypoints Gaussian-smoothed over `sigma` waypoints, both ends kept exactly: padded by point reflection
    about each end (a straight run is kept), filtered, and the small change left at the ends taken out linearly."""
    if sigma <= 0.0 or len(path) < 3:
        return path.copy()
    m = min(len(path) - 1, int(4 * sigma) + 1)
    pad = np.concatenate([2 * path[0] - path[1:m + 1][::-1], path, 2 * path[-1] - path[-m - 1:-1][::-1]])
    s = gaussian_filter1d(pad, sigma, axis=0, mode="nearest")[m:m + len(path)]
    w = np.linspace(0.0, 1.0, len(path))[:, None]
    return s + (1 - w) * (path[0] - s[0]) + w * (path[-1] - s[-1])


def retimed(path: np.ndarray, scale: float, ramp: int) -> np.ndarray:
    """The waypoints (equal time steps) slowed `scale` times and eased in and out over `ramp` steps (each step's time
    divided by a factor rising linearly from 1/ramp to 1 and back), resampled at equal steps on a cubic spline through
    them: a joint's speed changes over several steps, so the acceleration falls with the square of the slow-down as
    the server's time scaling assumes (linear resampling would keep each corner's jump within one step)."""
    n = len(path) - 1
    if n < 1:
        return path.copy()
    k = np.arange(n)
    factor = np.clip(np.minimum((k + 1) / ramp, (n - k) / ramp), 1.0 / ramp, 1.0)
    t = np.r_[0.0, np.cumsum(max(scale, 1.0) / factor)]
    at = np.arange(0.0, t[-1] + 1e-9, 1.0)
    if at[-1] < t[-1] - 1e-9:
        at = np.r_[at, t[-1]]
    return CubicSpline(t, path, axis=0, bc_type="clamped")(at)


def needs_transit(joints: ToolPathJoints, q: np.ndarray, seg: ToolSegment) -> bool:
    p, R = joints.tip_of(q)
    turn = float(np.arccos(np.clip((np.trace(R.T @ seg.rotation[0]) - 1) / 2, -1.0, 1.0)))
    return float(np.linalg.norm(p - seg.tip[0])) > REACHED or turn > REACHED


class OfflineRun:
    def __init__(self, model, joints: ToolPathJoints, limits: GuardLimits, table_z: float, transit_height: float,
                 held: bool, log: Path | None = None) -> None:
        """`held`: the gripper starts closed on the tool (target 0), else open."""
        layout = EpisodeSetup.default().layout
        self.joints, self.transit_height, self.log = joints, transit_height, log
        self.mirror = ArmMirror(model, layout.teleop_home[ARM])
        self.guard = MotionGuard(table_z, limits, layout=layout, arm=0)
        self.q = np.asarray(layout.teleop_home[ARM], dtype=float)
        self.q_left = self.mirror.real(self.q, np.asarray(layout.teleop_home[0], dtype=float))
        self.grip = 0.0 if held else OPEN
        self.total = 0.0
        self.face: Callable[[np.ndarray], np.ndarray] | None = None  # `joined`'s turns to face home, first and last

    def one(self, seg: ToolSegment) -> Outcome:
        path = self.joints.segment(seg, self.q)
        left, why = self.mirror.path_to_left(np.concatenate([self.q[None], path[1:]]), self.q_left)
        if left is None:
            return Outcome(seg.label, f"the mirrored path: {why}", 0.0, {})
        grip = self.grip if seg.opening is None else seg.opening
        mp = self.guard.plan(left, np.full(len(left), grip), self.q_left, self.grip)
        info = dict(waypoints=len(path), scale=round(mp.scale, 2), speed=round(mp.for_speed, 2),
                    accel=round(mp.for_accel, 2), pinch_low_cm=round((mp.pinch[:, 2].min() - self.guard.table_z) * 100, 1),
                    pinch_high_cm=round((mp.pinch[:, 2].max() - self.guard.table_z) * 100, 1),
                    tool_low_mm=None if mp.tool_low is None else round(mp.tool_low * 1000, 1),
                    wrist3=[round(float(left[:, 5].min()), 2), round(float(left[:, 5].max()), 2)],
                    elbow_deg=round(float(np.degrees(np.abs(left[:, 2]).min())), 1))
        if mp.problems:
            return Outcome(seg.label, "; ".join(mp.problems), mp.seconds, info)
        self.q, self.q_left, self.grip = path[-1], mp.ticks[-1], grip
        self.total += mp.seconds
        return Outcome(seg.label, "", mp.seconds, info)

    def run(self, path: ToolPath) -> str:
        if self.grip < OPEN / 2 and self.total == 0.0:  # held: start over the first tip pose
            seg = path.segments[0]
            p = np.r_[seg.tip[0][:2], max(seg.tip[0][2], self.transit_height)]
            q = self.joints.solve(p, seg.rotation[0], self.q)
            if q is None:
                return f"start: no pose holds the tool over the first tip pose at {p[2]:.3f} m"
            left = self.mirror.real(q, self.q_left)
            if left is None:
                return "start: no left-arm pose"
            self.q, self.q_left = q, left
            self.total = 1e-9
        for seg in path.segments:
            if needs_transit(self.joints, self.q, seg):
                t = self.joints.transit(f"transit to {seg.label}", self.joints.tip_of(self.q),
                                        (seg.tip[0], seg.rotation[0]), self.transit_height, seg.opening)
                if (why := self.report(self.one(t))):
                    return why
            if (why := self.report(self.one(seg))):
                return why
        return ""

    def run_joined(self, path: ToolPath) -> str:
        L = self.guard.limits
        full = joined(self.joints, path, self.q, self.transit_height, L.joint_vel, L.joint_acc, self.mirror, self.face)
        left, why = self.mirror.path_to_left(full, self.q_left)
        if left is None:
            return f"the mirrored path: {why}"
        mp = self.guard.plan(left, np.full(len(left), self.grip), self.q_left, self.grip)
        self.total += mp.seconds
        print(f"  joined: {len(full)} waypoints, {mp.seconds:.1f} s (the server slows it ×{mp.scale:.2f}: ×"
              f"{mp.for_speed:.2f} speed, ×{mp.for_accel:.2f} accel), tool lowest {mp.tool_low * 1000:.1f} mm, wrist 3 "
              f"{np.degrees(left[:, 5].min()):.0f}–{np.degrees(left[:, 5].max()):.0f}°"
              + (f" | REFUSED: {'; '.join(mp.problems)}" if mp.problems else ""), flush=True)
        return "; ".join(mp.problems)

    def report(self, o: Outcome) -> str:
        i = o.info
        line = (f"  {o.label:30s} {o.seconds:5.1f} s" + (f" (slowed ×{i['scale']:.2f}), pinch {i['pinch_low_cm']}–"
                f"{i['pinch_high_cm']} cm, tool lowest {i['tool_low_mm']} mm, wrist 3 {i['wrist3']}, elbow ≥ "
                f"{i['elbow_deg']}°" if i else "") + (f" | REFUSED: {o.stopped}" if o.stopped else ""))
        print(line, flush=True)
        if self.log:
            with open(self.log, "a") as f:
                f.write(json.dumps(dict(label=o.label, stopped=o.stopped, seconds=o.seconds, info=o.info)) + "\n")
        return f"{o.label}: {o.stopped}" if o.stopped else ""


class LiveRun:
    def __init__(self, client: RobotClient, joints: ToolPathJoints, transit_height: float, mirror: ArmMirror,
                 log: Path | None = None) -> None:
        self.client, self.joints, self.transit_height, self.log = client, joints, transit_height, log
        self.mirror = mirror
        self.after: Callable[[str], None] | None = None  # called with a segment's label once it has run
        self.face: Callable[[np.ndarray], np.ndarray] | None = None  # `joined`'s turns to face home, first and last

    def one(self, seg: ToolSegment) -> Outcome:
        st = self.client.state()
        q = np.asarray(st["joints"], dtype=float)
        grip = float(st["opening_target"]) if seg.opening is None else seg.opening
        path = self.joints.segment(seg, q)
        path = np.concatenate([q[None], path[1:]])
        r = self.client.execute(path, np.full(len(path), grip), seg.label, CONTROL_HZ)
        return Outcome(seg.label, r.stopped, r.duration, r.info)

    def run(self, path: ToolPath) -> str:
        for seg in path.segments:
            q = np.asarray(self.client.state()["joints"], dtype=float)
            if needs_transit(self.joints, q, seg):
                t = self.joints.transit(f"transit to {seg.label}", self.joints.tip_of(q),
                                        (seg.tip[0], seg.rotation[0]), self.transit_height, seg.opening)
                if (why := self.report(self.one(t))):
                    return why
            if (why := self.report(self.one(seg))):
                return why
            if self.after is not None:
                self.after(seg.label)
        return ""

    def run_joined(self, path: ToolPath, vel: float, acc: float) -> str:
        st = self.client.state()
        q = np.asarray(st["joints"], dtype=float)
        grip = float(st["opening_target"]) if path.segments[0].opening is None else path.segments[0].opening
        full = joined(self.joints, path, q, self.transit_height, vel, acc, self.mirror, self.face)
        r = self.client.execute(full, np.full(len(full), grip), f"{path.glyph}: the whole glyph in one motion",
                                CONTROL_HZ)
        return self.report(Outcome(f"{path.glyph} (joined)", r.stopped, r.duration, r.info))

    def report(self, o: Outcome) -> str:
        print(f"  {o.label}: {'done' if not o.stopped else o.stopped} ({o.seconds:.1f} s)", flush=True)
        if self.log:
            with open(self.log, "a") as f:
                f.write(json.dumps(dict(label=o.label, stopped=o.stopped, seconds=o.seconds, info=o.info)) + "\n")
        return f"{o.label}: {o.stopped}" if o.stopped else ""


def make_run(check: bool, tool_tip_mm: np.ndarray, tool_floor_mm: float, transit_height: float, table_z: float,
             joint_vel: float, joint_acc: float, held: bool, log: Path | None) -> tuple[ToolRun, ToolPathJoints]:
    """The runner (`OfflineRun` when `check`, starting with the tool `held` or not; else `LiveRun` on the robot
    server) and its joints solver."""
    scene = arm_scene(EpisodeSetup.default().layout)
    mujoco.mj_forward(scene.model, scene.data)
    joints = ToolPathJoints(UrAnalyticIK(scene.model), ToolMount(np.asarray(tool_tip_mm, dtype=float) / 1000),
                            CONTROL_HZ)
    mirror = ArmMirror(scene.model, EpisodeSetup.default().layout.teleop_home[ARM])
    if check:
        limits = GuardLimits(joint_vel=joint_vel, joint_acc=joint_acc,
                             tool_tip=tuple(np.asarray(tool_tip_mm, dtype=float) / 1000), min_tool=tool_floor_mm / 1000,
                             wrist3_range=wrist3_range())
        run = OfflineRun(scene.model, joints, limits, table_z, transit_height, held, log)
    else:
        run = LiveRun(RobotClient(), joints, transit_height, mirror, log)
    run.face = Facing(scene.model, mirror)
    return run, joints
