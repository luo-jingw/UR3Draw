"""Per-step plan-residual actor (torch, scheme C): the correction of the plan's next step from the plan observation.

`StrokeActor(vector_dim, width)` encodes the two patches (ink, target; `patch_window.py`) with a small CNN (4 strided
convolutions to 5 x 5, then a linear layer), concatenates the code with the plan observation vector
(`plan_observation.py`, `vector_dim` entries) and maps it with an MLP (`width` units, two hidden layers) to a 6-axis
output (`pose6.py`). The output goes
through tanh, is scaled to `PLAN_RESIDUAL_LIMIT` and is added to the plan's next step
(`plan_follower.plan_base_action`) without clipping the sum; the last layer starts at zero, so a new actor replays the
plan exactly.
"""

import torch
from torch import nn

from ur3_draw.brush_learning.patch_window import PATCH_PX
from ur3_draw.brush_learning.plan_follower import plan_base_action

# the plan base's correction: x, y, depth mm, twist rad, lean vector rad (10 deg)
PLAN_RESIDUAL_LIMIT: tuple[float, ...] = (1.5, 1.5, 0.75, 0.2, 0.175, 0.175)
CODE_DIM: int = 256


class PatchEncoder(nn.Module):
    def __init__(self, channels: int = 2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU())
        side = PATCH_PX // 16
        self.out = nn.Linear(128 * side * side, CODE_DIM)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.out(self.conv(patches).flatten(1)))


class _Head(nn.Module):
    def __init__(self, outputs: int, vector_dim: int, width: int = 256) -> None:
        super().__init__()
        self.encoder = PatchEncoder()
        self.mlp = nn.Sequential(nn.Linear(CODE_DIM + vector_dim, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.encoder(patches), vector], dim=-1))


class StrokeActor(nn.Module):
    def __init__(self, vector_dim: int, width: int = 256) -> None:
        super().__init__()
        self.vector_dim = vector_dim
        self.width = width
        self.head = _Head(len(PLAN_RESIDUAL_LIMIT), vector_dim, width)
        self.register_buffer("plan_limit", torch.tensor(PLAN_RESIDUAL_LIMIT), persistent=False)
        last = self.head.mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """(B, vector_dim), (B, 2, PATCH_PX, PATCH_PX) -> (B, 6) action."""
        return plan_base_action(vector) + torch.tanh(self.head(vector, patches)) * self.plan_limit
