"""The stroke network with a head that reads the image features at each base knot: a correction per knot from the
features where the knot lies, so that a knot's correction follows the outline near it.

`SampledStrokeNet(knots, width, supersample, passes)`, always residual: the same inputs and output as `StrokeNet` with
`residual` (images (B, 2, `INPUT_PX`, `INPUT_PX`), mask at `supersample` and direction, two coordinate channels
appended; size (B, 1); base knots (B, K, 6) in `StrokeFrame` units; output base + correction).
- Encoder: four stages, each a stride-2 and a stride-1 3 x 3 convolution with GELU, channels `width` × 1, 2, 4, 4
  (48, 24, 12, 6 pixels a side).
- Feature map: a top-down pyramid to 48 x 48, each stage taken to 2 `width` channels by a 1 x 1 convolution and added
  to the upsampled (bilinear) coarser level, then a 3 x 3 convolution with GELU.
- Per knot: the feature map sampled (bilinear, `grid_sample`) at the base knot's x, y (the frame's half-sides are the
  image's [-1, 1]), a global vector (the last stage averaged, joined with the size input, through a linear layer and
  GELU to 2 `width`), the base knot's 6 values and its index in [0, 1].
- Along the knots: three 1-D convolutions of kernel 5 (4 `width` channels, GELU) and a 1 x 1 convolution to the 6
  corrections, which starts at zero, so that the untrained network writes the base.
- `passes` > 1: each further pass samples the feature map at the knots the previous pass gave (their x, y) and adds
  its own correction (its own 1-D convolutions, last layer at zero), the knot's input values being the previous
  pass's knots.
"""

import torch
from torch import nn

from ur3_draw.brush_learning.stroke_frame import INPUT_PX

KNOT_KERNEL: int = 5


class SampledStrokeNet(nn.Module):
    def __init__(self, knots: int, width: int, supersample: int, passes: int) -> None:
        super().__init__()
        self.knots = knots
        self.residual = True
        self.supersample = supersample
        self.passes = passes
        chans = [4, width, 2 * width, 4 * width, 4 * width]
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GELU())
            for a, b in zip(chans[:-1], chans[1:]))
        f = 2 * width
        self.lateral = nn.ModuleList(nn.Conv2d(c, f, 1) for c in chans[1:])
        self.smooth = nn.Sequential(nn.Conv2d(f, f, 3, padding=1), nn.GELU())
        self.globe = nn.Sequential(nn.Linear(4 * width + 1, f), nn.GELU())
        self.along = self._along(2 * f + 7, 4 * width)
        self.refine = nn.ModuleList(self._along(2 * f + 7, 4 * width) for _ in range(passes - 1))
        grid = torch.linspace(-1.0, 1.0, INPUT_PX)
        self.register_buffer("coords", torch.stack(torch.meshgrid(grid, grid, indexing="xy"))[None])
        self.register_buffer("index", torch.linspace(0.0, 1.0, knots)[None, None])

    @staticmethod
    def _along(inp: int, h: int) -> nn.Sequential:
        net = nn.Sequential(nn.Conv1d(inp, h, KNOT_KERNEL, padding=KNOT_KERNEL // 2), nn.GELU(),
                            nn.Conv1d(h, h, KNOT_KERNEL, padding=KNOT_KERNEL // 2), nn.GELU(),
                            nn.Conv1d(h, h, KNOT_KERNEL, padding=KNOT_KERNEL // 2), nn.GELU(),
                            nn.Conv1d(h, 6, 1))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    def forward(self, image: torch.Tensor, size: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        x = torch.cat([image, self.coords.expand(image.shape[0], -1, -1, -1)], dim=1)
        levels = []
        for stage in self.stages:
            x = stage(x)
            levels.append(x)
        top = self.lateral[-1](levels[-1])
        for level, lateral in zip(reversed(levels[:-1]), reversed(self.lateral[:-1])):
            top = lateral(level) + nn.functional.interpolate(top, size=level.shape[-2:], mode="bilinear",
                                                             align_corners=False)
        fmap = self.smooth(top)
        g = self.globe(torch.cat([levels[-1].mean(dim=(2, 3)), size], dim=1))[:, :, None].expand(-1, -1, self.knots)
        index = self.index.expand(image.shape[0], -1, -1)
        knots = base
        for along in [self.along, *self.refine]:
            sampled = nn.functional.grid_sample(fmap, knots[:, None, :, :2], align_corners=False)[:, :, 0]  # (B, F, K)
            feats = torch.cat([sampled, g, knots.transpose(1, 2), index], dim=1)
            knots = knots + along(feats).transpose(1, 2)
        return knots
