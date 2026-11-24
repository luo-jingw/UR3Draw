"""Kinematic brush footprint (`FootprintModel`): the ink-contact outline of the brush for each (tip xy, press depth)
update. The belly is centred on the handle axis, so `BrushFootprint.handle_xy` equals `centre_xy`.

All quantities are world xy in metres; the press depth d is the paper-top height minus the tip-site z.

Footprint at depth d > 0 (d above `max_depth` is taken as `max_depth`):
- belly: a disc of radius r = `k_radius` * d centred on the tip xy (the handle axis);
- bristle tip: the point at distance R = r + `k_tail` * d from the centre along the bristle direction u;
- outline: the convex hull of the disc and the bristle tip, i.e. the tip, the two tangent points at
  +-acos(r / R) from u and the far arc of the disc between them, sampled with `ARC_VERTICES` segments,
  counter-clockwise.

Bristle direction u (unit), owned by `BrushFootprintModel`:
- on touch-down (the first update with d > 0 after a lift or `reset`) u is the tip-set direction u_set, the view
  angle `tip_set_angle_deg` (view right = world +y, view up = world -x);
- each later pressed update that moves the tip by delta (|delta| > `MIN_MOVE`) turns u towards
  u_eq = normalize((1 - b) * (-delta / |delta|) + b * u_set), b = `tip_set_bias`:
  u <- normalize(u + min(1, |delta| / `turn_length`) * (u_eq - u)). When the blend or the turned vector has no
  direction (norm below `MIN_NORM`), u is kept;
- an update with d <= 0 lifts the brush: u returns to u_set and the next pressed update is a touch-down.

The handle yaw (`set_yaw`) and lean (`set_lean`) are ignored: the footprints depend only on the (tip xy, depth)
updates.

Swept width: a footprint of constant shape moved along the unit heading h covers a band whose width is the outline's
extent along n = h rotated by +90 deg: `swept_width` = r + max(r, R * |u . n|) for the continuous outline. The sampled
arc of `advance` lies inside the continuous outline by at most r * (1 - cos(pi / ARC_VERTICES)).
"""

import numpy as np

from ur3_draw.brush.footprint_protocol import BrushFootprint, FootprintModel
from ur3_draw.config.brush_config import BrushConfig

ARC_VERTICES: int = 32  # arc segments of the outline
MIN_MOVE: float = 1e-7  # m, tip travel below which the bristle direction is kept
MIN_NORM: float = 1e-9  # norm below which a direction blend has no direction


class BrushFootprintModel(FootprintModel):
    def __init__(self, config: BrushConfig) -> None:
        self._config = config
        angle = np.radians(config.tip_set_angle_deg)
        self._tip_set = np.array([-np.sin(angle), np.cos(angle)])  # view (right, up) -> world (x, y)
        self._dir = self._tip_set.copy()
        self._last_xy: np.ndarray | None = None

    def reset(self) -> None:
        """Lifted brush: bristle direction at the tip set, no last tip position."""
        self._dir = self._tip_set.copy()
        self._last_xy = None

    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None:
        """Moves the tip to `tip_xy` (2,) at press depth `depth` (m); the footprint there, None when depth <= 0."""
        if depth <= 0.0:
            self.reset()
            return None
        xy = np.array(tip_xy, dtype=float).reshape(2)
        if self._last_xy is not None:
            self._turn(xy - self._last_xy)
        self._last_xy = xy
        return self._footprint(xy, min(depth, self._config.max_depth))

    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float:
        """Width (m) of the band covered by the footprint at `depth` with unit `bristle_dir` (2,) moving along
        `heading` (2,): the outline's extent perpendicular to the heading. 0 when depth <= 0."""
        if depth <= 0.0:
            return 0.0
        c = self._config
        d = min(depth, c.max_depth)
        r = c.k_radius * d
        reach = r + c.k_tail * d
        h = np.asarray(heading, dtype=float)
        h = h / np.linalg.norm(h)
        normal = np.array([-h[1], h[0]])
        return float(r + max(r, reach * abs(float(np.dot(bristle_dir, normal)))))

    def set_yaw(self, yaw: float) -> None:
        """Ignored (module docstring): the kinematic footprint does not depend on the handle yaw."""
        return None

    def set_lean(self, lean: float, lean_azimuth: float) -> None:
        """Ignored (module docstring): the kinematic footprint does not depend on the handle lean."""
        return None

    def _turn(self, delta: np.ndarray) -> None:
        dist = float(np.linalg.norm(delta))
        if dist <= MIN_MOVE:
            return
        bias = self._config.tip_set_bias
        target = (1.0 - bias) * (-delta / dist) + bias * self._tip_set
        norm = float(np.linalg.norm(target))
        if norm <= MIN_NORM:
            return
        turned = self._dir + min(1.0, dist / self._config.turn_length) * (target / norm - self._dir)
        norm = float(np.linalg.norm(turned))
        if norm > MIN_NORM:
            self._dir = turned / norm

    def _footprint(self, xy: np.ndarray, d: float) -> BrushFootprint:
        c = self._config
        r = c.k_radius * d
        reach = r + c.k_tail * d
        tip = xy + reach * self._dir
        phi = float(np.arctan2(self._dir[1], self._dir[0]))
        half = float(np.arccos(min(1.0, r / reach)))
        angles = np.linspace(phi + half, phi + 2.0 * np.pi - half, ARC_VERTICES + 1)
        arc = xy + r * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return BrushFootprint(centre_xy=xy.copy(), radius=r, tip_xy=tip, bristle_dir=self._dir.copy(),
                              polygon_xy=np.vstack([tip[None, :], arc]), handle_xy=xy.copy())
