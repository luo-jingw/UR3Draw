"""The brush tuft's shape in the Isaac Sim mirror, from the ferrule to the bristle tip, bent to the footprint.

`TuftShape(length, radius)`:
- `frames(tip, axis, footprint, paper_top)` (`TuftFrames`): `SECTIONS` sections along a centre line from the ferrule
  (`length` up the tool axis `axis` from the tip site `tip`):
  - lifted (footprint NaN): straight down the axis to the tip, the radius tapering from `radius`;
  - pressed (footprint: belly centre xy, belly radius, bristle tip xy, bristle direction xy): the centre line bends
    from the ferrule (tangent down the axis) to the footprint's belly centre on the paper (a cubic Bezier, tangent
    along the bristle direction), then lies on the paper to the footprint's tip; the section's half height flattens
    to `FLAT_HALF_HEIGHT` at the paper while its half width goes to the belly radius;
  each section carries two unit vectors across the centre line (`across`: horizontal where it can be, `up`).
- `tube(frames, ratio)`: the vertices (`SECTIONS` x `RING`, 3) of a tube of `ratio` times the sections' size, kept
  above the paper; `faces`: its quads.
"""

from dataclasses import dataclass

import numpy as np

RING: int = 20  # tube vertices per section
SECTIONS: int = 28
TIP_RADIUS: float = 0.0003  # m
FLAT_HALF_HEIGHT: float = 0.0008  # m, the pressed section's half height on the paper
PAPER_CLEARANCE: float = 0.0001  # m


@dataclass(frozen=True)
class TuftFrames:
    centre: np.ndarray  # (S, 3) m, world
    across: np.ndarray  # (S, 3) unit
    up: np.ndarray  # (S, 3) unit
    half_width: np.ndarray  # (S,) m, along `across`
    half_height: np.ndarray  # (S,) m, along `up`
    paper_top: float  # m


class TuftShape:
    def __init__(self, length: float, radius: float) -> None:
        self.length, self.radius = length, radius
        faces = []
        for k in range(SECTIONS - 1):
            for j in range(RING):
                a, b = k * RING + j, k * RING + (j + 1) % RING
                faces.append((a, b, b + RING, a + RING))
        self.faces = np.array(faces)

    def _profile(self, s: np.ndarray) -> np.ndarray:
        """Radius along the tuft, s in [0, 1] from the ferrule: a belly near the ferrule tapering to the tip."""
        return TIP_RADIUS + (self.radius - TIP_RADIUS) * np.clip(1.0 - s, 0.0, 1.0) ** 0.7 * (1.0 + 0.15 * np.sin(
            np.pi * np.clip(s, 0.0, 1.0)))

    def frames(self, tip: np.ndarray, axis: np.ndarray, footprint: np.ndarray, paper_top: float) -> TuftFrames:
        ferrule = tip + self.length * axis
        s = np.linspace(0.0, 1.0, SECTIONS)
        radius = self._profile(s)
        flat = np.zeros(SECTIONS)
        if np.isnan(footprint[0]):
            centre = ferrule[None, :] - s[:, None] * self.length * axis[None, :]
            tangents = np.repeat(-axis[None, :], SECTIONS, axis=0)
        else:
            belly = np.array([footprint[0], footprint[1], paper_top])
            bristle_tip = np.array([footprint[3], footprint[4], paper_top])
            direction = np.array([footprint[5], footprint[6], 0.0])
            reach = np.linalg.norm(bristle_tip - belly)
            span = np.linalg.norm(belly - ferrule)
            n_curve = int(SECTIONS * span / (span + reach + 1e-9))
            n_curve = max(4, min(SECTIONS - 2, n_curve))
            u = np.linspace(0.0, 1.0, n_curve)
            p0, p3 = ferrule, belly
            p1 = p0 - 0.45 * span * axis
            p2 = p3 - 0.35 * span * direction
            curve = ((1 - u) ** 3)[:, None] * p0 + (3 * (1 - u) ** 2 * u)[:, None] * p1 \
                + (3 * (1 - u) * u ** 2)[:, None] * p2 + (u ** 3)[:, None] * p3
            v = np.linspace(0.0, 1.0, SECTIONS - n_curve + 1)[1:]
            line = belly[None, :] + v[:, None] * (bristle_tip - belly)[None, :]
            centre = np.concatenate([curve, line])
            tangents = np.gradient(centre, axis=0)
            t_curve = np.linspace(0.0, 1.0, n_curve)
            radius = np.concatenate([self.radius + (footprint[2] - self.radius) * t_curve ** 1.5,
                                     footprint[2] * (1.0 - v) + TIP_RADIUS * v])
            flat = np.concatenate([np.clip((t_curve - 0.6) / 0.4, 0.0, 1.0), np.ones(len(v))])
        across = np.zeros((SECTIONS, 3))
        up = np.zeros((SECTIONS, 3))
        for k in range(SECTIONS):
            t = tangents[k] / (np.linalg.norm(tangents[k]) + 1e-12)
            ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            a = np.cross(t, ref)
            across[k] = a / (np.linalg.norm(a) + 1e-12)
            up[k] = np.cross(t, across[k])
        return TuftFrames(centre=centre, across=across, up=up, half_width=radius,
                          half_height=radius * (1.0 - flat) + FLAT_HALF_HEIGHT * flat, paper_top=paper_top)

    def tube(self, frames: TuftFrames, ratio: float) -> np.ndarray:
        angles = np.linspace(0.0, 2.0 * np.pi, RING, endpoint=False)
        ring = frames.centre[:, None, :] \
            + (ratio * frames.half_width)[:, None, None] * np.cos(angles)[None, :, None] * frames.across[:, None, :] \
            + (ratio * frames.half_height)[:, None, None] * np.sin(angles)[None, :, None] * frames.up[:, None, :]
        ring[..., 2] = np.maximum(ring[..., 2], frames.paper_top + PAPER_CLEARANCE)
        return ring.reshape(-1, 3)
