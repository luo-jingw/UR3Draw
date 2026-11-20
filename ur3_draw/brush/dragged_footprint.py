"""Dragged-contact brush footprint (`FootprintModel`): the bristles' contact patch is towed behind the handle at a
depth-dependent lag, holds where it is when the handle moves into the bristles or stays still, grows while it is not
under tension, and keeps its deflection across lifts.

World xy in metres; press depth d = paper top - tip-site z, clipped to `max_depth`; the handle xy h is the tip site's
xy (the brush axis at the paper plane). Parameters: `DraggedFootprintConfig` (k_width, lag_touch, k_lag, k_tip,
press_ratio, press_time, release_length, init_angle_deg); `substep_dt` is the time of one `advance` call (one ink
sub-step: 1 / (20 Hz x 8) s in `BrushInk`).

State owned by `DraggedFootprintModel`:
- contact c (world xy): the belly centre on the paper, None while lifted;
- deflection u (world unit vector): from the handle axis towards the contact and the bristle tip; kept across lifts;
- press level p in [0, 1]: growth of the belly while the contact is not under tension; 0 while lifted.

Per `advance(h, depth)`, with lag r = lag_touch + k_lag * d:
1. lift (d <= 0): no footprint; c is cleared and p = 0; u is kept.
2. touch-down (the first update with d > 0 after a lift or `reset`): c = h + r * u.
3. tension (|h - c| > r + `TENSION_TOL`): the contact is towed along the line to the handle until it is at the lag,
   c <- h + r * (c - h) / |c - h|, a discrete pursuit whose limit for small steps is the tractrix; p falls by the
   contact's travel |delta c| / release_length, to at least 0. The update is defined for any handle step, also one
   longer than the lag or one that crosses the contact: c ends on the segment from the new handle position to the
   old contact.
   loose (|h - c| <= r + `TENSION_TOL`: the handle held, moved into the bristles, or pressed deeper in place; also
   the touch-down update): c stays; p rises by substep_dt / press_time, to at most 1. `TENSION_TOL` keeps a towed
   contact, which sits at the lag up to rounding, from reading as tension while the handle is held.
4. u = (c - h) / |c - h| when |c - h| > `MIN_NORM`, otherwise u is kept (the handle exactly over the contact).
5. footprint: belly disc of radius rho = k_width * d * (1 + (press_ratio - 1) * p) centred on c; bristle tip at
   c + k_tip * d * u; outline the convex hull of the disc and the tip as in the kinematic model (the tip, the two
   tangent points at +-acos(rho / R) from u, R = k_tip * d, and the far arc in `ARC_VERTICES` segments,
   counter-clockwise), or the disc alone in `ARC_VERTICES` segments when R <= rho.

`reset()` lifts the brush and sets u to the view angle `init_angle_deg` (view right = world +y, view up = world -x).

Swept width: `swept_width` = rho0 + max(rho0, R * |u . n|), rho0 = k_width * d (dragged, p = 0), n the unit normal
of the heading: the kinematic formula with the dragged belly radius and the tip reach.
"""

import numpy as np

from ur3_draw.brush.footprint_model import ARC_VERTICES
from ur3_draw.brush.footprint_protocol import BrushFootprint, FootprintModel
from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig

MIN_NORM: float = 1e-12  # m, handle-to-contact distance below which the deflection is kept
TENSION_TOL: float = 1e-9  # m, stretch beyond the lag below which the contact counts as loose


class DraggedFootprintModel(FootprintModel):
    def __init__(self, config: DraggedFootprintConfig, max_depth: float, substep_dt: float) -> None:
        if max_depth <= 0.0 or substep_dt <= 0.0:
            raise ValueError(f"max_depth {max_depth} and substep_dt {substep_dt} must be positive")
        self._config = config
        self._max_depth = max_depth
        self._press_step = substep_dt / config.press_time
        angle = np.radians(config.init_angle_deg)
        self._init_dir = np.array([-np.sin(angle), np.cos(angle)])  # view (right, up) -> world (x, y)
        self._dir = self._init_dir.copy()
        self._contact: np.ndarray | None = None
        self._press = 0.0

    def reset(self) -> None:
        """Lifted brush, deflection at `init_angle_deg`, press level 0."""
        self._dir = self._init_dir.copy()
        self._contact = None
        self._press = 0.0

    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None:
        """Moves the handle to `tip_xy` (2,) at press depth `depth` (m); the footprint there, None when depth <= 0."""
        if depth <= 0.0:
            self._contact = None
            self._press = 0.0
            return None
        c = self._config
        h = np.array(tip_xy, dtype=float).reshape(2)
        d = min(depth, self._max_depth)
        lag = c.lag_touch + c.k_lag * d
        if self._contact is None:  # touch-down: at the lag along the kept deflection, a loose update
            self._contact = h + lag * self._dir
            self._press = min(1.0, self._press + self._press_step)
            return self._footprint(h, d)
        offset = self._contact - h
        dist = float(np.linalg.norm(offset))
        if dist > lag + TENSION_TOL:
            towed = h + (lag / dist) * offset
            self._press = max(0.0, self._press - float(np.linalg.norm(towed - self._contact)) / c.release_length)
            self._contact = towed
            offset = towed - h
            dist = lag
        else:
            self._press = min(1.0, self._press + self._press_step)
        if dist > MIN_NORM:
            self._dir = offset / dist
        return self._footprint(h, d)

    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float:
        """Width (m) of the band covered by the dragged footprint (press level 0) at `depth` with unit `bristle_dir`
        (2,) moving along `heading` (2,): the outline's extent perpendicular to the heading. 0 when depth <= 0."""
        if depth <= 0.0:
            return 0.0
        c = self._config
        d = min(depth, self._max_depth)
        rho = c.k_width * d
        reach = c.k_tip * d
        h = np.asarray(heading, dtype=float)
        h = h / np.linalg.norm(h)
        normal = np.array([-h[1], h[0]])
        return float(rho + max(rho, reach * abs(float(np.dot(bristle_dir, normal)))))

    def _footprint(self, handle: np.ndarray, d: float) -> BrushFootprint:
        c = self._config
        centre = self._contact.copy()
        rho = c.k_width * d * (1.0 + (c.press_ratio - 1.0) * self._press)
        reach = c.k_tip * d
        tip = centre + reach * self._dir
        phi = float(np.arctan2(self._dir[1], self._dir[0]))
        if reach > rho:
            half = float(np.arccos(rho / reach))
            angles = np.linspace(phi + half, phi + 2.0 * np.pi - half, ARC_VERTICES + 1)
            arc = centre + rho * np.stack([np.cos(angles), np.sin(angles)], axis=1)
            polygon = np.vstack([tip[None, :], arc])
        else:
            angles = phi + np.linspace(0.0, 2.0 * np.pi, ARC_VERTICES, endpoint=False)
            polygon = centre + rho * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return BrushFootprint(centre_xy=centre, radius=rho, tip_xy=tip, bristle_dir=self._dir.copy(),
                              polygon_xy=polygon, handle_xy=handle)
