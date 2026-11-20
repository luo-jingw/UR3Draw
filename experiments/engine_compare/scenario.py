"""Shared bristle-tuft scenario of the engine comparison: tuft geometry, bristle dynamics and handle paths.

Every engine benchmark builds its tuft from `TuftGeometry.bristle_lines()` and drives the handle along
`HandlePath.position(t)`. Only numpy is used, so the module imports in every engine environment.

Frames: world z up, the paper plane is z = 0. The handle frame has its origin at the ferrule centre, z along the
handle axis (up); bristles hang towards −z. Press depth d is the depth of the handle-axis rest tip below the plane,
so the ferrule is at z = length − d.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TuftGeometry:
    """Converging tuft: ring bristles run straight from the ferrule towards a point on the axis."""

    length: float                          # m, axial rest length from the ferrule to the tip plane
    ring_radii: tuple[float, ...]          # m, bristle-centre radius of each ring at the ferrule
    ring_counts: tuple[int, ...]           # bristles per ring
    tip_convergence: float                 # bristle-tip radius / ferrule radius of the same bristle
    segments: int                          # rigid segments per bristle
    bristle_radius: float                  # m, capsule radius of a segment

    def bristle_count(self) -> int:
        return int(sum(self.ring_counts))

    def bristle_lines(self) -> tuple[np.ndarray, np.ndarray]:
        """Ferrule points and tip points of every bristle, each (n, 3), handle frame."""
        bases: list[np.ndarray] = []
        tips: list[np.ndarray] = []
        for ring, (radius, count) in enumerate(zip(self.ring_radii, self.ring_counts)):
            offset = 0.5 * ring * np.pi / count     # rings rotated against each other
            for k in range(count):
                angle = offset + 2.0 * np.pi * k / count
                radial = np.array([np.cos(angle), np.sin(angle), 0.0])
                bases.append(radius * radial)
                tips.append(self.tip_convergence * radius * radial + np.array([0.0, 0.0, -self.length]))
        return np.array(bases), np.array(tips)

    def segment_length(self) -> np.ndarray:
        """(n,) m, segment length of each bristle."""
        bases, tips = self.bristle_lines()
        return np.linalg.norm(tips - bases, axis=1) / self.segments


@dataclass(frozen=True)
class BristleDynamics:
    """Engine-neutral bristle parameters; each engine maps them onto its own joint and contact model."""

    bend_stiffness: float                  # N m / rad per joint
    bend_damping: float                    # N m s / rad per joint
    joint_armature: float                  # kg m^2 per joint DOF (added rotor inertia)
    segment_mass: float                    # kg
    friction: float                        # Coulomb coefficient, bristle against paper


@dataclass(frozen=True)
class MotionSettings:
    speed: float                           # m/s, drag speed and press speed
    approach_height: float                 # m, rest tip above the plane at t = 0
    press_dwell: float                     # s, at depth before the drag
    end_dwell: float                       # s, at the end of the drag
    line_length: float                     # m, straight drag length
    turn_leg: float                        # m, each leg of the 90-degree turn


@dataclass(frozen=True)
class ScenarioCase:
    name: str
    kind: str                              # "line" or "turn"
    depth: float                           # m
    heading_deg: float                     # first-leg heading, world, 0 = +x, 90 = +y


class HandlePath:
    """Ferrule-centre position over time: approach, press at constant speed, dwell, drag, dwell."""

    def __init__(self, case: ScenarioCase, tuft: TuftGeometry, motion: MotionSettings) -> None:
        self.case = case
        self.motion = motion
        self.z_top = tuft.length + motion.approach_height
        self.z_press = tuft.length - case.depth
        self.t_press = (self.z_top - self.z_press) / motion.speed
        self.t_drag0 = self.t_press + motion.press_dwell
        heading = np.deg2rad(case.heading_deg)
        first = np.array([np.cos(heading), np.sin(heading)])
        if case.kind == "line":
            self.legs = [(first, motion.line_length)]
        elif case.kind == "turn":
            second = np.array([-first[1], first[0]])   # left turn by 90 degrees
            self.legs = [(first, motion.turn_leg), (second, motion.turn_leg)]
        else:
            raise ValueError(f"unknown case kind {case.kind}")
        self.drag_length = float(sum(length for _, length in self.legs))
        self.t_drag1 = self.t_drag0 + self.drag_length / motion.speed
        self.duration = self.t_drag1 + motion.end_dwell

    def travel(self, t: float) -> float:
        """m of horizontal travel at time t."""
        return float(np.clip((t - self.t_drag0) * self.motion.speed, 0.0, self.drag_length))

    def position(self, t: float) -> np.ndarray:
        """(3,) world m of the ferrule centre at time t."""
        z = self.z_top - self.motion.speed * min(max(t, 0.0), self.t_press)
        s = self.travel(t)
        xy = np.zeros(2)
        for direction, length in self.legs:
            step = min(s, length)
            xy = xy + step * direction
            s -= step
        return np.array([xy[0], xy[1], max(z, self.z_press)])

    def velocity(self, t: float) -> np.ndarray:
        """(3,) world m/s of the ferrule centre at time t."""
        v = np.zeros(3)
        if 0.0 <= t < self.t_press:
            v[2] = -self.motion.speed
        if self.t_drag0 <= t < self.t_drag1:
            v[:2] = self.motion.speed * self.motion_direction(t)
        return v

    def motion_direction(self, t: float) -> np.ndarray:
        """(2,) unit drag direction at time t (first leg before the drag)."""
        s = self.travel(t)
        for direction, length in self.legs:
            if s < length:
                return direction
            s -= length
        return self.legs[-1][0]


DEFAULT_TUFT = TuftGeometry(
    length=0.025,
    ring_radii=(0.0012, 0.0024, 0.0036),
    ring_counts=(6, 12, 18),
    tip_convergence=0.15,
    segments=10,
    bristle_radius=0.0004,
)

# Armature 1e-7 kg m^2 dominates the segment inertia (quasi-static bristles, 1 ms steps); damping is critical for one
# joint, 2 sqrt(k a).
DEFAULT_DYNAMICS = BristleDynamics(
    bend_stiffness=3e-3,
    bend_damping=2.0 * (3e-3 * 1e-7) ** 0.5,
    joint_armature=1e-7,
    segment_mass=2e-6,
    friction=0.3,
)

DEFAULT_MOTION = MotionSettings(
    speed=0.04,
    approach_height=0.002,
    press_dwell=0.2,
    end_dwell=0.1,
    line_length=0.030,
    turn_leg=0.015,
)

FULL_DEPTHS_MM: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
FULL_HEADINGS_DEG: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
REDUCED_DEPTHS_MM: tuple[float, ...] = (2.0, 6.0, 10.0, 14.0)
REDUCED_HEADINGS_DEG: tuple[float, ...] = (0.0, 90.0, 225.0)


def build_cases(depths_mm: tuple[float, ...], headings_deg: tuple[float, ...], turn_heading_deg: float) -> list[ScenarioCase]:
    """Straight lines for every depth x heading, plus one turn per depth."""
    cases: list[ScenarioCase] = []
    for depth_mm in depths_mm:
        for heading in headings_deg:
            cases.append(ScenarioCase(f"line_d{depth_mm:04.1f}_h{heading:03.0f}", "line", depth_mm * 1e-3, heading))
        cases.append(ScenarioCase(f"turn_d{depth_mm:04.1f}_h{turn_heading_deg:03.0f}", "turn", depth_mm * 1e-3,
                                  turn_heading_deg))
    return cases


def select_cases(name: str) -> list[ScenarioCase]:
    """Case sets: "full" (8 depths x 8 headings + 8 turns), "reduced" (4 x 3 + 4), "sensitivity" (2 x 1 + 2)."""
    if name == "full":
        return build_cases(FULL_DEPTHS_MM, FULL_HEADINGS_DEG, 0.0)
    if name == "reduced":
        return build_cases(REDUCED_DEPTHS_MM, REDUCED_HEADINGS_DEG, 0.0)
    if name == "sensitivity":
        return build_cases((4.0, 10.0), (0.0,), 0.0)
    raise ValueError(f"unknown case set {name}")
