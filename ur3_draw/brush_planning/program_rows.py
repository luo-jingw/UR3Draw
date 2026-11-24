"""Rows of a compiled stroke program: UR3 painter-frame positions with the handle pose of each row.

`ProgramPose(twist_deg, lean_deg, azimuth_deg)`: the handle pose of a keypoint or row (`ProgramKeypoint` fields of
the same names). `toward(other, a)` interpolates linearly at a in [0, 1]: twist and lean linearly; the azimuth the
shorter way round, an end with lean 0 taking the other end's azimuth (its azimuth has no meaning), so a lean that
starts from vertical keeps one direction.

`ProgramRows` accumulates the rows, each with its pose and the program stroke that emitted it:
- `start(point, pose, stroke)`: the first row;
- `go(point, step, pose, stroke)`: an air move, the arithmetic of `BrushTargetBuilder`'s rows: n = ceil(|move| /
  step) rows (xyz distance), row k at start + (point - start) k / n, none when already there; the pose goes linearly
  to `pose` over the rows (None: the last row's pose is kept);
- `segment(point, step, pose, stroke)`: the rows into a keypoint: one row with `step` None, else n = ceil(max(|xy
  move|, |z move|) / step) rows, row k < n at start + (point - start) k / n with the pose interpolated, the last row
  exactly at `point` with `pose`;
- `hold(count, stroke)`: `count` copies of the last row.
"""

from dataclasses import dataclass

import numpy as np

SAME_POINT: float = 1e-12  # m, a move shorter than this adds no air row (as `BrushTargetBuilder`)
ROW_EPS: float = 1e-9  # rounding tolerance of row counts (as `BrushTargetBuilder`)


@dataclass(frozen=True)
class ProgramPose:
    twist_deg: float
    lean_deg: float
    azimuth_deg: float

    def toward(self, other: "ProgramPose", a: float) -> "ProgramPose":
        start_az = other.azimuth_deg if self.lean_deg == 0.0 else self.azimuth_deg
        end_az = self.azimuth_deg if other.lean_deg == 0.0 else other.azimuth_deg
        turn = (end_az - start_az + 180.0) % 360.0 - 180.0
        return ProgramPose(twist_deg=self.twist_deg + (other.twist_deg - self.twist_deg) * a,
                           lean_deg=self.lean_deg + (other.lean_deg - self.lean_deg) * a,
                           azimuth_deg=start_az + turn * a)


class ProgramRows:
    def __init__(self) -> None:
        self.xyz: list[np.ndarray] = []
        self.pose: list[ProgramPose] = []
        self.stroke: list[int] = []

    def empty(self) -> bool:
        return not self.xyz

    def last(self) -> np.ndarray:
        return self.xyz[-1]

    def add(self, point: np.ndarray, pose: ProgramPose, stroke: int) -> int:
        self.xyz.append(np.asarray(point, dtype=float))
        self.pose.append(pose)
        self.stroke.append(stroke)
        return len(self.xyz) - 1

    def start(self, point: np.ndarray, pose: ProgramPose, stroke: int) -> int:
        if self.xyz:
            raise ValueError("the rows have started")
        return self.add(point, pose, stroke)

    def go(self, point: np.ndarray, step: float, pose: ProgramPose | None, stroke: int) -> None:
        start = self.xyz[-1]
        start_pose = self.pose[-1]
        point = np.asarray(point, dtype=float)
        distance = float(np.linalg.norm(point - start))
        if distance <= SAME_POINT:
            return
        n = max(1, int(np.ceil(distance / step - ROW_EPS)))
        for k in range(1, n + 1):
            row_pose = start_pose if pose is None else (pose if k == n else start_pose.toward(pose, k / n))
            self.add(start + (point - start) * k / n, row_pose, stroke)

    def segment(self, point: np.ndarray, step: float | None, pose: ProgramPose, stroke: int) -> int:
        start = self.xyz[-1]
        start_pose = self.pose[-1]
        point = np.asarray(point, dtype=float)
        n = 1
        if step is not None:
            move = max(float(np.linalg.norm(point[:2] - start[:2])), abs(float(point[2] - start[2])))
            n = max(1, int(np.ceil(move / step - ROW_EPS)))
        for k in range(1, n):
            self.add(start + (point - start) * k / n, start_pose.toward(pose, k / n), stroke)
        return self.add(point, pose, stroke)

    def hold(self, count: int, stroke: int) -> None:
        for _ in range(count):
            self.add(self.xyz[-1].copy(), self.pose[-1], stroke)
