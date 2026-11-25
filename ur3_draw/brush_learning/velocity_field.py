"""Velocity-field residual of the plan (scheme C, field form, torch): the correction of the plan's next step as a
field over the glyph's normalised square, conditioned on the glyph.

The normalised square: the glyph's em box on the canvas ([`origin_mm`, `origin_mm` + `em_mm`] on both axes) mapped to
[-1, 1]^2. At a control step towards plan row t + 1 the field is evaluated at a query (`FIELD_QUERY_DIM`): the handle's
position in the square (2), the plan's unit heading at row t + 1 (2: from row t to row t + 2, 0 where the plan stands
still; it tells two passes through one point apart), the depth of row t + 1 / `POS_SCALE` and its pressed flag. The
condition is the glyph target over the em box at `FIELD_GRID` x `FIELD_GRID` (`em_grid`), encoded by a CNN into a
feature map (`FIELD_MAP_DIM` channels at `FIELD_GRID` / 4) sampled bilinearly at the query position and a global code
(`FIELD_CODE_DIM`). An MLP of the sampled features, the code, Fourier features of the position (`FIELD_OCTAVES`) and
the rest of the query gives the residual: tanh * `PLAN_RESIDUAL_LIMIT` (6-axis, `pose6.py`), added to the plan base
action (`plan_follower.plan_base_action`), as the per-step residual's output is. The last layer starts at zero, so the
field starts as the plan itself. Unlike the per-step residual it sees neither the brush state nor the ink: the
correction depends only on where the handle is in the glyph and on the plan there.
"""

import math

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.stroke_policy import PLAN_RESIDUAL_LIMIT
from ur3_draw.brush_learning.world_model import POS_SCALE

FIELD_GRID: int = 64
FIELD_MAP_DIM: int = 64
FIELD_CODE_DIM: int = 128
FIELD_OCTAVES: int = 4
FIELD_QUERY_DIM: int = 6
STILL_MM: float = 1e-6


def em_grid(target: np.ndarray, px_per_mm: float, origin_mm: float, em_mm: float) -> np.ndarray:
    """(FIELD_GRID, FIELD_GRID) float: the canvas raster `target` over the em box, averaged into cells."""
    o = int(round(origin_mm * px_per_mm))
    n = int(round(em_mm * px_per_mm))
    box = np.asarray(target, dtype=np.float32)[o:o + n, o:o + n]
    edges = np.linspace(0, n, FIELD_GRID + 1).round().astype(int)
    rows = np.add.reduceat(box, edges[:-1], axis=0) / np.diff(edges)[:, None]
    return (np.add.reduceat(rows, edges[:-1], axis=1) / np.diff(edges)[None, :]).astype(np.float32)


def plan_headings(rows: np.ndarray) -> np.ndarray:
    """(T, 2) unit heading of each row from row t - 1 to row t + 1 (clamped), 0 where still."""
    xy = np.asarray(rows, dtype=float)[:, :2]
    ahead = xy[np.minimum(np.arange(len(xy)) + 1, len(xy) - 1)]
    behind = xy[np.maximum(np.arange(len(xy)) - 1, 0)]
    d = ahead - behind
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(n > STILL_MM, d / np.maximum(n, STILL_MM), 0.0).astype(np.float32)


def field_query(handle_xy: torch.Tensor, row: torch.Tensor, heading: torch.Tensor, origin_mm: float,
                em_mm: float) -> torch.Tensor:
    """(B, 2) handle mm, (B, 6) plan row t + 1, (B, 2) its heading -> (B, FIELD_QUERY_DIM)."""
    p = (handle_xy - origin_mm) / em_mm * 2.0 - 1.0
    depth = row[:, 2:3]
    return torch.cat([p, heading, depth / POS_SCALE, (depth > 0).to(p.dtype)], dim=-1)


class VelocityFieldResidual(nn.Module):
    def __init__(self, width: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, FIELD_MAP_DIM, 3, stride=2, padding=1), nn.SiLU())
        self.code = nn.Sequential(
            nn.Conv2d(FIELD_MAP_DIM, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
            nn.Linear(64 * (FIELD_GRID // 16) ** 2, FIELD_CODE_DIM), nn.SiLU())
        inputs = FIELD_MAP_DIM + FIELD_CODE_DIM + 4 * FIELD_OCTAVES + FIELD_QUERY_DIM
        self.mlp = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, len(PLAN_RESIDUAL_LIMIT)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("limit", torch.tensor(PLAN_RESIDUAL_LIMIT), persistent=False)
        self.register_buffer("freq", (2.0 ** torch.arange(FIELD_OCTAVES)) * math.pi, persistent=False)

    def encode(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, FIELD_GRID, FIELD_GRID) -> feature map (B, FIELD_MAP_DIM, G/4, G/4), code (B, FIELD_CODE_DIM)."""
        fmap = self.conv(grid[:, None])
        return fmap, self.code(fmap)

    def residual(self, fmap: torch.Tensor, code: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w), (B, FIELD_CODE_DIM), (B, FIELD_QUERY_DIM) -> (B, 6) residual."""
        p = query[:, 0:2]
        # grid_sample's (x, y) are (column, row) in [-1, 1]: canvas x along the columns, y along the rows
        sampled = nn.functional.grid_sample(fmap, p[:, None, None, :], align_corners=False)[:, :, 0, 0]
        x = p[..., None] * self.freq
        fourier = torch.cat([torch.sin(x).flatten(1), torch.cos(x).flatten(1)], dim=-1)
        out = self.mlp(torch.cat([sampled, code, fourier, query], dim=-1))
        return torch.tanh(out) * self.limit
