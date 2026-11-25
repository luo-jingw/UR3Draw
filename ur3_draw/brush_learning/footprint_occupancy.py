"""Occupancy of dragged-contact footprints at query points, in torch: exact (from the recorded footprints) and soft
(differentiable, for footprints a model predicts).

A footprint is the convex hull of the belly disc (centre c, radius rho) and the bristle tip t (`brush_stepper.py`), or
the disc alone when t lies inside it. Its signed distance at a point q is that of an uneven capsule from c (radius
rho) to t (radius 0): with h = |t - c|, axis e = (t - c) / h, b = rho / h, a = sqrt(1 - b^2), local coordinates
(x, y) = (|cross(e, q - c)|, dot(e, q - c)), k = -b x + a y:
k < 0: |q - c| - rho; k > a h: |q - t|; otherwise a x + b y - rho. For h <= rho: |q - c| - rho.
The polygon the raster stamps (`ARC_VERTICES` arc segments) lies inside this outline by at most
rho (1 - cos(pi / ARC_VERTICES)), 0.5 % of rho.

Footprints: (..., S, 5) = centre x, y, radius, tip x, y (mm), with a validity mask (..., S); queries (..., Q, 2) in the
same frame. `inside` is True where any valid footprint contains the query; `soft` is 1 - prod_k (1 - sigmoid(-sdf_k
/ temperature)) over valid footprints.
"""

import torch

EPS: float = 1e-6


def footprint_sdf(footprints: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """(..., S, 5), (..., Q, 2) -> (..., Q, S) signed distance (mm, negative inside)."""
    c = footprints[..., None, :, 0:2]  # (..., 1, S, 2)
    rho = footprints[..., None, :, 2]
    t = footprints[..., None, :, 3:5]
    q = queries[..., :, None, :]  # (..., Q, 1, 2)
    axis = t - c
    h = torch.linalg.norm(axis, dim=-1).clamp_min(EPS)
    e = axis / h[..., None]
    d = q - c
    y = (d * e).sum(-1)
    x = (d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]).abs()
    b = (rho / h).clamp(max=1.0 - EPS)
    a = torch.sqrt(1.0 - b * b)
    k = -b * x + a * y
    disc = torch.linalg.norm(d, dim=-1) - rho
    tip = torch.linalg.norm(q - t, dim=-1)
    side = a * x + b * y - rho
    capsule = torch.where(k < 0.0, disc, torch.where(k > a * h, tip, side))
    return torch.where(h <= rho, disc, capsule)


def inside(footprints: torch.Tensor, valid: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """(..., S, 5), (..., S) bool, (..., Q, 2) -> (..., Q) bool."""
    sdf = footprint_sdf(footprints, queries)
    return ((sdf <= 0.0) & valid[..., None, :]).any(-1)


def soft(footprints: torch.Tensor, valid: torch.Tensor, queries: torch.Tensor, temperature: float) -> torch.Tensor:
    """(..., S, 5), (..., S) float in [0, 1], (..., Q, 2) -> (..., Q) soft occupancy in [0, 1]."""
    sdf = footprint_sdf(footprints, queries)
    p = torch.sigmoid(-sdf / temperature) * valid[..., None, :]
    return 1.0 - torch.prod(1.0 - p, dim=-1)
