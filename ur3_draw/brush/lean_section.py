"""Oblique section of the contact cone: the belly outline of a leaned dragged footprint (`DraggedFootprintModel` with
`DraggedFootprintConfig.lean_footprint`).

The contact cone has its apex at the tip site, the press depth d below the paper, its axis along the brush axis and the
half-angle gamma = atan(k), k = k_width, so the paper cuts the cone of a vertical handle in the dragged belly disc of
radius k d. Leaned by beta towards the world-xy unit vector t (the handle's top), with beta + gamma < pi / 2, the paper
cuts it in an ellipse symmetric about the lean plane. Along t it spans d tan(beta - gamma) to d tan(beta + gamma) from
the apex's xy; the axis meets the paper at d tan(beta). A point p of the cone (apex at the origin, x along t, z up)
satisfies p . a = |p| cos(gamma) with the axis a = (sin beta, 0, cos beta). Per upright radius k d (`SectionShape`):
- along: the semi-axis along t, (tan(beta + gamma) - tan(beta - gamma)) / (2 k);
- across: the semi-axis across t, sqrt(((x sin beta + cos beta) / cos gamma)^2 - x^2 - 1) / k at the centre
  x = (tan(beta + gamma) + tan(beta - gamma)) / 2 (per unit d);
- offset: the centre's distance beyond the axis point towards t, (x - tan beta) / k.
At beta 0 the section is the disc (along = across = 1, offset 0). Leaned, it reaches further on the lean side, under
the ferrule, where the cone's lowest generator lies flattest (offset + along: 1.13 at 10 deg, 1.38 at 20 deg for
k 0.5), than on the other side (along - offset: 0.95, 0.96).

`SectionOutline.polygon` places the section on the contact (the axis point) and returns the convex hull of the ellipse
and the bristle tip: the affine map that takes the ellipse to the unit circle keeps tangency and orientation, so the
outline is the tip, the two tangent points and the far arc, as for the upright disc.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SectionShape:
    along: float  # semi-axis along the lean direction t, per upright belly radius
    across: float  # semi-axis across t, per upright belly radius
    offset: float  # centre beyond the axis point towards t, per upright belly radius

    @staticmethod
    def of(lean: float, k: float) -> "SectionShape":
        """Section of the cone of half-angle atan(k) leaned by `lean` (rad); requires lean + atan(k) < pi / 2."""
        gamma = math.atan(k)
        if not 0.0 <= lean < 0.5 * math.pi - gamma:
            raise ValueError(f"lean {lean} rad with cone half-angle {gamma} rad: the section is not an ellipse")
        upper = math.tan(lean + gamma)
        lower = math.tan(lean - gamma)
        x = 0.5 * (upper + lower)
        y2 = ((x * math.sin(lean) + math.cos(lean)) / math.cos(gamma)) ** 2 - x * x - 1.0
        return SectionShape(along=0.5 * (upper - lower) / k, across=math.sqrt(y2) / k,
                            offset=(x - math.tan(lean)) / k)


class SectionOutline:
    @staticmethod
    def polygon(contact: np.ndarray, radius: float, lean_dir: np.ndarray, shape: SectionShape, tip: np.ndarray,
                vertices: int) -> np.ndarray:
        """(K, 2) counter-clockwise outline: the section of upright radius `radius` (m) on the axis point `contact`
        (2,), oriented along the unit `lean_dir` (2,), hulled with the bristle tip `tip` (2,): the tip, then the far arc
        in `vertices` segments between the tangent points; the ellipse alone in `vertices` segments when the tip lies
        inside it."""
        t = np.asarray(lean_dir, dtype=float)
        n = np.array([-t[1], t[0]])
        centre = contact + (radius * shape.offset) * t
        a = radius * shape.along
        b = radius * shape.across
        rel = tip - centre
        q = np.array([float(rel @ t) / a, float(rel @ n) / b])
        norm = float(np.hypot(q[0], q[1]))
        phi = float(np.arctan2(q[1], q[0]))
        if norm > 1.0:
            half = float(np.arccos(1.0 / norm))
            angles = np.linspace(phi + half, phi + 2.0 * np.pi - half, vertices + 1)
        else:
            angles = phi + np.linspace(0.0, 2.0 * np.pi, vertices, endpoint=False)
        arc = centre + (a * np.cos(angles))[:, None] * t + (b * np.sin(angles))[:, None] * n
        return np.vstack([tip[None, :], arc]) if norm > 1.0 else arc
