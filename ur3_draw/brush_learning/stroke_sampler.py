"""Random handle programs for hindsight targets: one brush stroke per program, written by moving the commanded handle
pose (canvas mm, `brush_stepper.py`); the ink a program leaves becomes the target of the policy.

A program is the start pose (x, y, depth) and one action (dx, dy, dd) per control step. Construction
(`StrokeSamplerSettings`, all lengths in mm, speeds in mm per control step):
1. start in the air at a random point of the central square, height `start_height`;
2. entry: optionally a reverse move (藏锋-like, against the first heading) while descending, then the descent to the
   first depth over 1-4 steps;
3. 1 to `max_segments` segments: an arc of random length, curvature and speed, the depth ramping linearly to a new
   random depth; between segments either a smooth bend or a turning point (a sharp turn by 60-170 degrees, optionally
   with a dwell in place that presses deeper);
4. exit: either a flick (the depth ramps to 0 while moving on) or a return (a stop and a short move back), then the
   lift to `start_height` and two steps in the air.
Programs whose handle leaves the margin square are drawn again.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StrokeSamplerSettings:
    canvas_mm: float = 100.0
    margin_mm: float = 12.0
    start_box: tuple[float, float] = (25.0, 75.0)
    start_height: tuple[float, float] = (0.5, 3.0)
    depth: tuple[float, float] = (0.8, 9.0)
    speed: tuple[float, float] = (0.4, 3.0)  # mm per step (8-60 mm/s)
    segment_length: tuple[float, float] = (4.0, 40.0)
    max_curvature: float = 1.0 / 12.0  # 1 / mm
    max_segments: int = 4
    turn_probability: float = 0.35
    entry_reverse_probability: float = 0.35
    flick_probability: float = 0.5


@dataclass(frozen=True)
class HandleProgram:
    start: np.ndarray  # (3,) x, y, depth mm
    actions: np.ndarray  # (T, 3) dx, dy, dd mm per step

    def poses(self) -> np.ndarray:
        """(T + 1, 3) commanded poses before clipping."""
        return np.vstack([self.start[None, :], self.start[None, :] + np.cumsum(self.actions, axis=0)])


class StrokeSampler:
    def __init__(self, settings: StrokeSamplerSettings) -> None:
        self.settings = settings

    def sample(self, rng: np.random.Generator) -> HandleProgram:
        for _ in range(1000):
            poses = self._poses(rng)
            lo = self.settings.margin_mm
            hi = self.settings.canvas_mm - self.settings.margin_mm
            if np.all(poses[:, :2] >= lo) and np.all(poses[:, :2] <= hi):
                return HandleProgram(start=poses[0].copy(), actions=np.diff(poses, axis=0))
        raise RuntimeError("no program inside the margin square after 1000 draws")

    def _poses(self, rng: np.random.Generator) -> np.ndarray:
        s = self.settings

        def u(bounds: tuple[float, float]) -> float:
            return float(rng.uniform(*bounds))

        p = rng.uniform(*s.start_box, size=2)
        height = u(s.start_height)
        heading = float(rng.uniform(-np.pi, np.pi))
        speed = u(s.speed)
        depth = u(s.depth)
        poses = [np.array([p[0], p[1], -height])]
        if rng.random() < s.entry_reverse_probability:  # reverse entry while descending
            back = float(rng.uniform(1.5, 5.0))
            n = max(2, int(np.ceil(back / max(speed, 0.6))))
            for k in range(1, n + 1):
                q = p - (back * k / n) * np.array([np.cos(heading), np.sin(heading)])
                poses.append(np.array([q[0], q[1], -height + (height + 0.6 * depth) * k / n]))
            p = poses[-1][:2].copy()
        n = int(rng.integers(1, 5))
        start_depth = poses[-1][2]
        for k in range(1, n + 1):
            poses.append(np.array([p[0], p[1], start_depth + (depth - start_depth) * k / n]))
        d = depth
        for segment in range(int(rng.integers(1, s.max_segments + 1))):
            if segment > 0:
                if rng.random() < s.turn_probability:
                    heading += float(rng.choice([-1.0, 1.0]) * rng.uniform(np.radians(60), np.radians(170)))
                    if rng.random() < 0.5:  # dwell pressing deeper
                        target = min(s.depth[1], d + float(rng.uniform(0.0, 2.0)))
                        steps = int(rng.integers(2, 7))
                        for k in range(1, steps + 1):
                            poses.append(np.array([p[0], p[1], d + (target - d) * k / steps]))
                        d = target
                else:
                    heading += float(rng.normal(0.0, np.radians(20)))
                speed = u(s.speed)
            length = u(s.segment_length)
            curvature = float(rng.uniform(-s.max_curvature, s.max_curvature))
            end_depth = float(np.clip(d + rng.normal(0.0, 2.0), *s.depth))
            steps = max(1, int(np.ceil(length / speed)))
            for k in range(1, steps + 1):
                heading += curvature * length / steps
                p = p + (length / steps) * np.array([np.cos(heading), np.sin(heading)])
                poses.append(np.array([p[0], p[1], d + (end_depth - d) * k / steps]))
            d = end_depth
        if rng.random() < s.flick_probability:  # flick: depth to 0 while moving on
            steps = int(rng.integers(2, 9))
            for k in range(1, steps + 1):
                p = p + speed * np.array([np.cos(heading), np.sin(heading)])
                poses.append(np.array([p[0], p[1], d * (1.0 - k / steps)]))
        else:  # return: stop, a short move back, lift
            back = float(rng.uniform(0.5, 3.0))
            steps = int(rng.integers(1, 4))
            for k in range(1, steps + 1):
                p = p - (back / steps) * np.array([np.cos(heading), np.sin(heading)])
                poses.append(np.array([p[0], p[1], d]))
        last = poses[-1][2]
        steps = int(rng.integers(1, 4))
        for k in range(1, steps + 1):
            poses.append(np.array([p[0], p[1], last + (-height - last) * k / steps]))
        poses.append(poses[-1].copy())
        poses.append(poses[-1].copy())
        return np.array(poses)
