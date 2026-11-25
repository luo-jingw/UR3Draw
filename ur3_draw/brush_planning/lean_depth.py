"""Press depth for a leaned handle that keeps the dragged band's width (ISSUE-065): the depth d' at which the steady
drag footprint of the dragged-contact model, leaned by beta towards the azimuth phi, sweeps the band that the vertical
handle sweeps at the planned depth d.

Steady drag (`DraggedFootprintModel`, module docstring; glyph-frame millimetres, x right and y down in the top-down
view): along a straight heading m at depth d the contact trails the lean anchor A by the lag r(d) = lag_touch +
k_lag d, c = A - r m, with the press level at 0; the ferrule lies over F = A + t k_o tan(beta), k_o = L cos(beta) - d
its height above the paper (L the brush's `tuft_length`, the model's ferrule length) and t the lean direction, so the
deflection is u = (c - F) / |c - F|. With the leaned footprint (`DraggedFootprintConfig.lean_footprint`) the tilt in
the deflection plane beta_u = beta (-u . t) scales the belly radius rho = k_width d (1 + width_gain beta_u) and the
tip reach R = k_tip d (1 + tip_gain beta_u); the belly is the oblique section (`SectionShape` of section * beta)
centred at c + rho offset t with semi-axes rho along (along t) and rho across; without it the belly is the disc of
radius k_width d and R = k_tip d. The footprint is the hull of the belly and the tip c + R u, and its extent across m
is the band's width:
    W(d, beta) = max(e + h, tip) - min(e - h, tip), e = (c + rho offset t) . n, tip = (c + R u) . n,
    h = rho sqrt((along (t . n))^2 + (across (t_perp . n))^2), n the unit normal of m.
At beta = 0 it is the dragged swept width 2 k_width d.

Rule: d' solves W(d', beta) = W(d, 0) = 2 k_width d by bisection on [0, max_depth] (W grows with the depth); a lean
that narrows the band below 2 k_width d even at `max_depth` gives `max_depth`. Planned depths at or above `max_depth`
press with the footprint of `max_depth`, so they are compensated from it. At lean 0 the depth is returned unchanged.
The rule holds for steady drag: at a touch-down, a press in place or a turn the footprint differs from the steady one,
and the rule gives the steady depth there too. Depths are rounded to 1 um, the resolution of exported programs.

Lead: a lean with a component against the heading moves the anchor's offset from the ferrule, k_o tan(beta), against
the motion; once that component, k_o tan(beta) (-t . m), exceeds the lag the contact runs ahead and the tip flips
(ISSUE-061). `anchor_lead` is that component as a share of the lag r(d) (0 for a lean across or along the motion).

Centre: the leaned band is not centred on the contact (the belly bulges towards the lean, the tip reaches out on the
far side); `band_shift_mm` is the signed distance of the band's centre line from the contact path at the compensated
depth, positive to the left of the heading. Moving a contact keypoint by minus this shift along the left normal puts
the band's centre line where the vertical handle's was.
"""

import math
from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.lean_section import SectionShape
from ur3_draw.config.brush_config import BrushConfig

BISECTION_STEPS: int = 60  # halvings of [0, max_depth]: far below 1 um
DEPTH_DECIMALS: int = 3  # mm, rounding of compensated depths (1 um)


@dataclass(frozen=True)
class SteadyFootprint:
    """The steady drag footprint across the heading (glyph-frame mm)."""
    width_mm: float  # extent across the heading
    left_mm: float  # edge on the left of the heading in the view (y down), from the contact
    right_mm: float  # edge on the right, from the contact
    tilt_rad: float  # beta_u, the tilt in the deflection plane
    deviation_deg: float  # angle of u from -m, positive when the tip points to the left of the heading


class LeanDepthRule:
    def __init__(self, brush: BrushConfig) -> None:
        if brush.dragged is None:
            raise ValueError("the lean depth rule needs the dragged-contact model")
        self._dragged = brush.dragged
        self._ferrule_mm = 1e3 * brush.tuft_length
        self._max_depth_mm = 1e3 * brush.max_depth

    @staticmethod
    def lean_dir(azimuth_deg: float) -> np.ndarray:
        """(2,) glyph-frame unit vector of the program azimuth (painter (cos, sin) is glyph (sin, cos))."""
        a = math.radians(azimuth_deg)
        return np.array([math.sin(a), math.cos(a)])

    def steady(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> SteadyFootprint:
        """Steady drag footprint at `depth_mm` (clipped to `max_depth`) leaned by `lean_deg` towards `azimuth_deg`
        moving along `heading_xy` (glyph frame, any length > 0)."""
        c = self._dragged
        m = np.asarray(heading_xy, dtype=float)
        m = m / np.linalg.norm(m)
        left = np.array([m[1], -m[0]])  # left of the heading in the view (y down)
        d = min(max(depth_mm, 0.0), self._max_depth_mm)
        if d <= 0.0:
            return SteadyFootprint(width_mm=0.0, left_mm=0.0, right_mm=0.0, tilt_rad=0.0, deviation_deg=0.0)
        beta = math.radians(lean_deg)
        t = self.lean_dir(azimuth_deg)
        lag = 1e3 * c.lag_touch + c.k_lag * d
        k_o = self._ferrule_mm * math.cos(beta) - d
        trail = -lag * m - (k_o * math.tan(beta)) * t  # c - F, with c at the origin's lag behind A
        u = trail / np.linalg.norm(trail)
        rho = c.k_width * d
        reach = c.k_tip * d
        tilt = 0.0
        shape = SectionShape(along=1.0, across=1.0, offset=0.0)
        leaned = c.lean_footprint
        if leaned is not None and beta > 0.0:
            tilt = beta * -float(u @ t)
            rho *= 1.0 + leaned.width_gain * tilt
            reach *= 1.0 + leaned.tip_gain * tilt
            shape = SectionShape.of(leaned.section * beta, c.k_width)
        t_perp = np.array([-t[1], t[0]])
        centre = rho * shape.offset * float(t @ left)
        half = rho * math.hypot(shape.along * float(t @ left), shape.across * float(t_perp @ left))
        tip = reach * float(u @ left)
        hi = max(centre + half, tip)
        lo = min(centre - half, tip)
        deviation = math.degrees(math.atan2(float(u @ left), float(u @ -m)))
        return SteadyFootprint(width_mm=hi - lo, left_mm=hi, right_mm=-lo, tilt_rad=tilt, deviation_deg=deviation)

    def depth_mm(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float:
        """The compensated depth (mm) of a keypoint planned at `depth_mm` for the vertical handle (rule above);
        `depth_mm` itself at lean 0 or depth <= 0."""
        if lean_deg == 0.0 or depth_mm <= 0.0:
            return depth_mm
        target = 2.0 * self._dragged.k_width * min(depth_mm, self._max_depth_mm)
        lo, hi = 0.0, self._max_depth_mm
        if self.steady(hi, lean_deg, azimuth_deg, heading_xy).width_mm <= target:
            return round(hi, DEPTH_DECIMALS)
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            if self.steady(mid, lean_deg, azimuth_deg, heading_xy).width_mm < target:
                lo = mid
            else:
                hi = mid
        return round(0.5 * (lo + hi), DEPTH_DECIMALS)

    def anchor_lead(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float:
        """k_o tan(beta) max(0, -t . m) / r(d) at `depth_mm` (module docstring, Lead)."""
        m = np.asarray(heading_xy, dtype=float)
        m = m / np.linalg.norm(m)
        d = min(max(depth_mm, 0.0), self._max_depth_mm)
        beta = math.radians(lean_deg)
        against = max(0.0, -float(self.lean_dir(azimuth_deg) @ m))
        lag = 1e3 * self._dragged.lag_touch + self._dragged.k_lag * d
        return (self._ferrule_mm * math.cos(beta) - d) * math.tan(beta) * against / lag

    def band_shift_mm(self, depth_mm: float, lean_deg: float, azimuth_deg: float, heading_xy: np.ndarray) -> float:
        """Signed distance (mm, positive to the left of the heading) of the steady band's centre line from the contact
        at `depth_mm` (the depth pressed, e.g. the compensated one); 0 at lean 0."""
        if lean_deg == 0.0 or depth_mm <= 0.0:
            return 0.0
        s = self.steady(depth_mm, lean_deg, azimuth_deg, heading_xy)
        return 0.5 * (s.left_mm - s.right_mm)
