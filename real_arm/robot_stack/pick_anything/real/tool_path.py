"""A held tool's tip path (a brush writing a glyph) as joint paths the robot server executes, on the left arm through
the mirror (`pick_anything.real.mirror`).

The path comes from a plan file (`ToolPath.load`, written by VlaDrawingWriting's `scripts/real_brush_plan.py`): the
tip's world pose per sample, the sample's duration, cut into labelled segments (approach, strokes, moves in the air,
retreat), in the real world, for the left arm. A sample's tip pose (p, R) — R the tip site's axes, z along the tool
from the handle to the tip — is held by the pinch at (p − R t, R), `t` the tip in the pinch frame (`ToolMount`); the
left pinch pose is the right pinch pose (S p, S R F) of the mirrored world, the server's right arm, whose analytic IK
gives the joints: each sample's solution nearest the previous one, the first nearest the arm's joints now.

`ToolPathJoints.segment` samples a segment at the server's rate by its own durations (linear in the joints) and
splits steps above `MAX_STEP` so that every waypoint passes the server's step check; the server then slows a motion
down as a whole where a joint would pass its speed or acceleration caps. `tip_of` gives the tip pose the arm holds at
given joints, and `transit` a segment from one tip pose to another: up to a height (where the start is lower), across
in a straight line to that height over the end (or the end's own height where higher), down to the end; the tip never
passes below the lower of that height and its ends."""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .mirror import mirror_pose
from .ur_analytic_ik import UrAnalyticIK

MAX_STEP = 0.05  # rad between waypoints (the server refuses above 0.15)
JUMP = 0.3  # rad: the most a joint may change between consecutive samples


@dataclass(frozen=True)
class ToolSegment:
    label: str
    kind: str  # "approach", "stroke", "air", "retreat"
    tip: np.ndarray  # (N, 3) world m
    rotation: np.ndarray  # (N, 3, 3) tip site axes as columns
    seconds: np.ndarray  # (N,) from the previous sample
    opening: float | None = None  # gripper target during the segment (stroke fraction); None: as it is


@dataclass(frozen=True)
class ToolPath:
    glyph: str
    paper_top: float  # m, world z
    segments: tuple[ToolSegment, ...]

    @staticmethod
    def load(path: Path) -> "ToolPath":
        j = json.loads(Path(path).read_text())
        segs = tuple(ToolSegment(s["label"], s["kind"], np.array(s["tip"], dtype=float),
                                 np.array(s["rotation"], dtype=float).reshape(-1, 3, 3),
                                 np.array(s["seconds"], dtype=float)) for s in j["segments"])
        return ToolPath(j["glyph"], float(j["placement"]["paper_top"]), segs)

    def lowered(self, by: float) -> "ToolPath":
        """The whole path moved down by `by` m (a paper top measured lower than the plan's)."""
        d = np.array([0.0, 0.0, by])
        return ToolPath(self.glyph, self.paper_top - by,
                        tuple(ToolSegment(s.label, s.kind, s.tip - d, s.rotation, s.seconds) for s in self.segments))


@dataclass(frozen=True)
class ToolMount:
    tip: np.ndarray  # (3,) m, the tool's tip in the pinch frame

    def pinch(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        return p - R @ self.tip


TRANSIT_SPEED = 0.3  # m/s of the tip (the joint caps slow it where needed)
TRANSIT_STEP = 0.005  # m between transit samples


class ToolPathJoints:
    def __init__(self, ik: UrAnalyticIK, mount: ToolMount, hz: float) -> None:
        """`ik`: the right arm's (the mirrored world's)."""
        self.ik, self.mount, self.hz = ik, mount, hz

    def solve(self, p: np.ndarray, R: np.ndarray, ref: np.ndarray) -> np.ndarray | None:
        """The mirrored world's right-arm joints holding the left tool tip at (p, R), nearest `ref`."""
        pp, RR = mirror_pose(self.mount.pinch(p, R), R)
        best, dist = None, np.inf
        for q in self.ik.solve(pp, RR).values():
            qn = self.ik.near(q, ref)
            if qn is not None and float(np.abs(qn - ref).max()) < dist:
                best, dist = qn, float(np.abs(qn - ref).max())
        return best

    def samples(self, seg: ToolSegment, ref: np.ndarray) -> np.ndarray:
        """(N, 6) joints per sample; raises when a sample has no solution or would jump."""
        out, last = [], np.asarray(ref, dtype=float)
        for k, (p, R) in enumerate(zip(seg.tip, seg.rotation)):
            q = self.solve(p, R, last)
            if q is None:
                raise ValueError(f"{seg.label}: sample {k} has no solution within the joint limits")
            if out and float(np.abs(q - last).max()) > JUMP:
                raise ValueError(f"{seg.label}: sample {k} jumps {float(np.abs(q - last).max()):.2f} rad")
            out.append(q)
            last = q
        return np.array(out)

    def segment(self, seg: ToolSegment, ref: np.ndarray) -> np.ndarray:
        """Waypoints at `hz` along the segment's own timing, steps split to at most `MAX_STEP`."""
        seg = dense(seg)
        q = self.samples(seg, ref)
        t = np.cumsum(seg.seconds)
        at = np.arange(0.0, t[-1] + 1e-9, 1.0 / self.hz)
        if at[-1] < t[-1] - 1e-9:
            at = np.r_[at, t[-1]]
        path = np.stack([np.interp(at, t, q[:, j]) for j in range(6)], axis=1)
        return split(path)

    def tip_of(self, q_virtual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The left tool tip's world pose held at the mirrored world's right-arm joints."""
        p, R = self.ik.fk(np.asarray(q_virtual, dtype=float))
        pl, Rl = mirror_pose(p, R)
        return pl + Rl @ self.mount.tip, Rl

    def transit(self, label: str, start: tuple[np.ndarray, np.ndarray], end: tuple[np.ndarray, np.ndarray],
                height: float, opening: float | None) -> ToolSegment:
        """Tip poses from `start` up to `height` (world z) where it is lower, across to `height` over `end` (or
        `end`'s z where higher), down to `end`; the orientation turns to `end`'s along the first of these legs that is
        not empty (a tool left tilted turns upright as it rises)."""
        (a, Ra), (b, Rb) = start, end
        corners = [a, np.r_[a[:2], max(height, a[2])], np.r_[b[:2], max(height, b[2])], b]
        turning = next((k for k in range(3) if np.linalg.norm(corners[k + 1] - corners[k]) > 1e-9), 0)
        pts, rots = [a], [Ra]
        for k, (u, w) in enumerate(zip(corners[:-1], corners[1:])):
            n = max(1, int(np.ceil(np.linalg.norm(w - u) / TRANSIT_STEP)))
            for i in range(1, n + 1):
                pts.append(u + (w - u) * i / n)
                rots.append(Ra if k < turning else (turned(Ra, Rb, i / n) if k == turning else Rb))
        pts = np.array(pts)
        step = np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1) / TRANSIT_SPEED]
        return ToolSegment(label, "transit", pts, np.array(rots), np.maximum(step, 1e-3 * (step > 0)), opening)


TURN_STEP = 0.05  # rad: the most a sample's orientation turns from the last before the IK
MOVE_STEP = 0.002  # m


def dense(seg: ToolSegment) -> ToolSegment:
    """The segment with poses put in between samples that turn more than `TURN_STEP` or move more than `MOVE_STEP`
    (position linear, orientation `turned`), each sample's duration shared out, so that the IK follows a turn in steps
    its continuity check can tell from a jump to another branch."""
    tips, rots, secs = [seg.tip[0]], [seg.rotation[0]], [seg.seconds[0]]
    for k in range(1, len(seg.tip)):
        a, b, Ra, Rb = seg.tip[k - 1], seg.tip[k], seg.rotation[k - 1], seg.rotation[k]
        turn = float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0)))
        n = max(1, int(np.ceil(max(turn / TURN_STEP, float(np.linalg.norm(b - a)) / MOVE_STEP))))
        for i in range(1, n + 1):
            tips.append(a + (b - a) * i / n)
            rots.append(Rb if i == n else turned(Ra, Rb, i / n))
            secs.append(seg.seconds[k] / n)
    return ToolSegment(seg.label, seg.kind, np.array(tips), np.array(rots), np.array(secs), seg.opening)


def split(path: np.ndarray) -> np.ndarray:
    """Waypoints inserted (linearly) wherever a joint changes more than `MAX_STEP` between two."""
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(float(np.abs(b - a).max()) / MAX_STEP)))
        out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    return np.array(out)


HOME_TURN_STEP = 0.005  # s per sample of a turn to face home (the joint caps time it)


def homed_between(segments: list[ToolSegment], home: np.ndarray) -> list[ToolSegment]:
    """After every stroke a turn in place (the tip held) to the rotation `home`; every air segment then turns from
    `home` to its own last rotation as it moves (positions and timing kept). Each stroke's orientation is reached the
    short way from `home`, so wrist 3 does not wind up over the strokes."""
    out = []
    for seg in segments:
        if seg.kind == "air":
            a = float(np.arccos(np.clip((np.trace(seg.rotation[0].T @ home) - 1) / 2, -1.0, 1.0)))
            n = max(2, int(np.ceil(a / TURN_STEP)) + 1)
            s = np.linspace(0.0, 1.0, n)
            out.append(ToolSegment(f"{seg.label}: facing home", "turn", np.repeat(seg.tip[:1], n, axis=0),
                                   np.array([turned(seg.rotation[0], home, v) for v in s]),
                                   np.r_[0.0, np.full(n - 1, HOME_TURN_STEP)], seg.opening))
            m = len(seg.tip)
            s = np.linspace(0.0, 1.0, m)
            out.append(ToolSegment(seg.label, seg.kind, seg.tip, np.array([turned(home, seg.rotation[-1], v) for v in s]),
                                   seg.seconds, seg.opening))
        else:
            out.append(seg)
    return out


def turned(Ra: np.ndarray, Rb: np.ndarray, s: float) -> np.ndarray:
    """The rotation a fraction `s` of the way from `Ra` to `Rb`."""
    qa, qb = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(qa, Ra.ravel())
    mujoco.mju_mat2Quat(qb, Rb.ravel())
    if qa @ qb < 0:
        qb = -qb
    q = (1 - s) * qa + s * qb  # normalised linear interpolation: the turns here are small
    q /= np.linalg.norm(q)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)
