"""Standalone kinematic brush footprint (the model of the brush demo, centred brush), for the baseline and the fit.

Belly disc of radius r = k_radius·d centred on the handle axis; bristle tip at r + k_tail·d from the axis along the
bristle direction u; footprint = convex hull of disc and tip. On every update with horizontal travel s > 0, u moves
towards the trailing direction (−motion) by the fraction min(1, s / turn_length) and is renormalised. u is undefined
until the first horizontal move after touching (footprint = disc) and is cleared when the brush leaves the paper.
"""

from dataclasses import dataclass

import numpy as np

from experiments.engine_compare.footprint_metrics import convex_hull

DISC_POINTS = 32


@dataclass(frozen=True)
class KinematicParams:
    k_radius: float
    k_tail: float
    turn_length: float             # m


@dataclass(frozen=True)
class KinematicFootprint:
    centre_xy: np.ndarray          # (2,)
    radius: float                  # m
    tip_xy: np.ndarray             # (2,)
    bristle_dir: np.ndarray | None # (2,) unit
    polygon_xy: np.ndarray         # (K, 2)


DEFAULT_PARAMS = KinematicParams(k_radius=0.5, k_tail=0.6, turn_length=0.004)


class KinematicFootprintModel:
    def __init__(self, params: KinematicParams) -> None:
        self.params = params
        self.u: np.ndarray | None = None
        self.prev_xy: np.ndarray | None = None
        angles = np.linspace(0.0, 2.0 * np.pi, DISC_POINTS, endpoint=False)
        self.unit_disc = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def reset(self) -> None:
        self.u = None
        self.prev_xy = None

    def advance(self, xy: np.ndarray, depth: float) -> KinematicFootprint | None:
        xy = np.asarray(xy, dtype=np.float64)
        if depth <= 0.0:
            self.reset()
            return None
        if self.prev_xy is not None:
            delta = xy - self.prev_xy
            dist = float(np.linalg.norm(delta))
            if dist > 1e-9:
                trailing = -delta / dist
                if self.u is None:
                    self.u = trailing
                else:
                    moved = self.u + min(1.0, dist / self.params.turn_length) * (trailing - self.u)
                    norm = float(np.linalg.norm(moved))
                    self.u = moved / norm if norm > 1e-9 else trailing
        self.prev_xy = xy.copy()
        radius = self.params.k_radius * depth
        disc = xy + radius * self.unit_disc
        if self.u is None:
            return KinematicFootprint(xy, radius, xy.copy(), None, disc)
        tip = xy + self.u * (radius + self.params.k_tail * depth)
        polygon = convex_hull(np.vstack([disc, tip[None]]))
        return KinematicFootprint(xy, radius, tip, self.u.copy(), polygon)
