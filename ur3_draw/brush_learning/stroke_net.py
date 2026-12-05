"""The stroke network: a normalised stroke mask, the design's writing direction and the stroke's size to the stroke's
knots in the same normalised frame.

`StrokeNet(knots, width, residual, supersample)`: input images (B, 2, `INPUT_PX`, `INPUT_PX`), the mask
(`StrokeFrame.image` at the network's `supersample`: 1 a binary mask, s > 1 each pixel's covered fraction) and the
direction (`StrokeFrame.direction_image`), with two coordinate channels appended (x and y in [-1, 1]), and the size
input (B, 1) (`StrokeFrame.size_input`); four stride-2 convolution stages (3 x 3, GELU,
channels `width` × 1, 2, 4, 4) down to 6 x 6, flattened, joined with the size input, two hidden layers of 8 `width`
units, and a linear layer to `knots` x 6 (x, y, depth, twist, lean x, lean y; `StrokeFrame` units).
With `residual`, the head also reads the base knots (B, K, 6) (`StrokeSample.base`, the rule's start rows) and the
output is the base plus the head's correction; the last layer starts at zero, so the untrained network writes the
base.
"""

import torch
from torch import nn

from ur3_draw.brush_learning.stroke_frame import INPUT_PX


class StrokeNet(nn.Module):
    def __init__(self, knots: int, width: int, residual: bool, supersample: int) -> None:
        super().__init__()
        self.knots = knots
        self.residual = residual
        self.supersample = supersample
        chans = [4, width, 2 * width, 4 * width, 4 * width]
        layers: list[nn.Module] = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GELU()]
        self.encoder = nn.Sequential(*layers)
        side = INPUT_PX // 16
        extra = 1 + (knots * 6 if residual else 0)
        self.head = nn.Sequential(nn.Linear(4 * width * side * side + extra, 8 * width), nn.GELU(),
                                  nn.Linear(8 * width, 8 * width), nn.GELU(), nn.Linear(8 * width, knots * 6))
        if residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        grid = torch.linspace(-1.0, 1.0, INPUT_PX)
        self.register_buffer("coords", torch.stack(torch.meshgrid(grid, grid, indexing="xy"))[None])

    def forward(self, image: torch.Tensor, size: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([image, self.coords.expand(image.shape[0], -1, -1, -1)], dim=1)
        z = self.encoder(x).flatten(1)
        if not self.residual:
            return self.head(torch.cat([z, size], dim=1)).reshape(-1, self.knots, 6)
        out = self.head(torch.cat([z, size, base.flatten(1)], dim=1)).reshape(-1, self.knots, 6)
        return base + out
