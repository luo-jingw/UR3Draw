"""Occupancy of dragged-contact footprints at query points, in torch: exact (from the recorded footprints) and soft
(differentiable, for footprints a model predicts), for a vertical or leaned handle.

A footprint (..., S, `FOOTPRINT_DIM`) = belly centre c (x, y), belly radius rho, bristle tip t (x, y), the sub-step's
lean vector l (x, y, rad, canvas frame) (`brush_stepper.SubstepFootprint`), all in mm in one frame. The belly is the
section of the contact cone (`ur3_draw/brush/lean_section.py`, `SectionShape` of the lean section * |l| for a cone of
half-angle atan(k_width)): an ellipse with semi-axes rho along and rho across, centred at c + rho offset e_l along
the lean direction e_l = l / |l|; the disc of radius rho at c for a vertical handle or a brush without the leaned
footprint (section 0). The footprint is the convex hull of the belly and the tip.

Signed distance (`FootprintGeometry.sdf`): the affine map that keeps the ellipse's centre and takes it to the circle
of radius rho (scaling 1 / along along e_l and 1 / across across it) keeps the hull, so the distance is that of the
mapped query to the uneven capsule from the ellipse centre (radius rho) to the mapped tip (radius 0): with h = |t' -
c'|, axis e = (t' - c') / h, b = rho / h, a = sqrt(1 - b^2), local coordinates (x, y) = (|cross(e, q' - c')|, dot(e,
q' - c')), k = -b x + a y: k < 0: |q' - c'| - rho; k > a h: |q' - t'|; otherwise a x + b y - rho; for h <= rho:
|q' - c'| - rho. The sign is exact; the magnitude is that of the mapped frame (along and across lie within 0.95-1.2
for leans below 25 deg). The polygon the raster stamps (`ARC_VERTICES` arc segments) lies inside this outline by at
most rho (1 - cos(pi / ARC_VERTICES)), 0.5 % of rho.

`inside` is True where any valid footprint contains the query; `soft` is 1 - prod_k (1 - sigmoid(-sdf_k /
temperature)) over valid footprints.
"""

import math
from dataclasses import dataclass

import torch

from ur3_draw.config.brush_config import BrushConfig

FOOTPRINT_DIM: int = 7  # centre x, y, radius, tip x, y, lean x, y
EPS: float = 1e-6
LEAN_EPS: float = 1e-5  # rad, below it the lean direction is taken as canvas x


@dataclass(frozen=True)
class FootprintGeometry:
    k_width: float  # belly radius per depth, the cone's half-angle tangent
    section: float  # lean section per lean (`LeanFootprintConfig.section`), 0 without the leaned footprint

    @staticmethod
    def of(brush: BrushConfig) -> "FootprintGeometry":
        dragged = brush.dragged
        if dragged is None:
            raise ValueError("the footprint geometry needs the dragged-contact model")
        leaned = dragged.lean_footprint
        return FootprintGeometry(k_width=float(dragged.k_width),
                                 section=0.0 if leaned is None else float(leaned.section))

    def shape(self, lean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Section of the cone leaned by `lean` (..., rad) * `section`: along, across, offset per upright radius."""
        k = self.k_width
        gamma = math.atan(k)
        b = lean * self.section
        upper = torch.tan(b + gamma)
        lower = torch.tan(b - gamma)
        x = 0.5 * (upper + lower)
        y2 = ((x * torch.sin(b) + torch.cos(b)) / math.cos(gamma)) ** 2 - x * x - 1.0
        return 0.5 * (upper - lower) / k, torch.sqrt(y2.clamp_min(EPS)) / k, (x - torch.tan(b)) / k

    def sdf(self, footprints: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """(..., S, FOOTPRINT_DIM), (..., Q, 2) -> (..., Q, S) signed distance (mm, negative inside)."""
        c = footprints[..., None, :, 0:2]  # (..., 1, S, 2)
        rho = footprints[..., None, :, 2]
        t = footprints[..., None, :, 3:5]
        lean = footprints[..., None, :, 5:7]
        q = queries[..., :, None, :]  # (..., Q, 1, 2)
        beta = torch.sqrt((lean * lean).sum(-1) + EPS * EPS)
        upright = torch.zeros_like(lean)
        upright[..., 0] = 1.0  # any direction: the section of a vertical handle is the disc
        e_l = torch.where((beta > LEAN_EPS)[..., None], lean / beta[..., None], upright)
        n_l = torch.stack([-e_l[..., 1], e_l[..., 0]], dim=-1)
        along, across, offset = self.shape(beta)
        centre = c + (rho * offset / beta)[..., None] * lean  # offset * e_l, smooth through lean 0

        def mapped(p: torch.Tensor) -> torch.Tensor:
            rel = p - centre
            return centre + ((rel * e_l).sum(-1) / along)[..., None] * e_l \
                + ((rel * n_l).sum(-1) / across)[..., None] * n_l

        qm = mapped(q)
        tm = mapped(t)
        axis = tm - centre
        h = torch.linalg.norm(axis, dim=-1).clamp_min(EPS)
        e = axis / h[..., None]
        d = qm - centre
        y = (d * e).sum(-1)
        x = (d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]).abs()
        b = (rho / h).clamp(max=1.0 - EPS)
        a = torch.sqrt(1.0 - b * b)
        k = -b * x + a * y
        disc = torch.linalg.norm(d, dim=-1) - rho
        tip = torch.linalg.norm(qm - tm, dim=-1)
        side = a * x + b * y - rho
        capsule = torch.where(k < 0.0, disc, torch.where(k > a * h, tip, side))
        return torch.where(h <= rho, disc, capsule)

    def inside(self, footprints: torch.Tensor, valid: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """(..., S, FOOTPRINT_DIM), (..., S) bool, (..., Q, 2) -> (..., Q) bool."""
        sdf = self.sdf(footprints, queries)
        return ((sdf <= 0.0) & valid[..., None, :]).any(-1)

    def soft(self, footprints: torch.Tensor, valid: torch.Tensor, queries: torch.Tensor,
             temperature: float) -> torch.Tensor:
        """(..., S, FOOTPRINT_DIM), (..., S) float in [0, 1], (..., Q, 2) -> (..., Q) soft occupancy in [0, 1]."""
        sdf = self.sdf(footprints, queries)
        p = torch.sigmoid(-sdf / temperature) * valid[..., None, :]
        return 1.0 - torch.prod(1.0 - p, dim=-1)
