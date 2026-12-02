"""Per-step plan-residual actor with a high-resolution fovea (torch, scheme C at scale).

`FoveaActor(vector_dim, width, channels)` encodes the context patches (`channels` of them: ink and target, and with
the sensed observation the camera's validity; `PATCH_PX` at `PATCH_PX_PER_MM`) with the CNN of
`stroke_policy.PatchEncoder` and the fovea patches (the same channels, `FOVEA_PX` at the canvas resolution,
`gpu_plan_observation.py`) with a second CNN (`FoveaEncoder`: 4 strided convolutions to FOVEA_PX / 16, a linear
layer), concatenates both codes with the plan observation vector and maps them with an MLP (`width` units, three hidden
layers) to a 6-axis output: tanh, scaled to `PLAN_RESIDUAL_LIMIT`, added to the plan's next step
(`plan_follower.plan_base_action`). The last layer starts at zero, so a new actor replays the plan exactly.
"""

import torch
from torch import nn

from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.stroke_policy import CODE_DIM, PLAN_RESIDUAL_LIMIT, PatchEncoder


class FoveaEncoder(nn.Module):
    def __init__(self, channels: int = 2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=1, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.SiLU())
        side = FOVEA_PX // 16
        self.out = nn.Linear(128 * side * side, CODE_DIM)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.out(self.conv(patches).flatten(1)))


class FoveaActor(nn.Module):
    def __init__(self, vector_dim: int, width: int = 512, channels: int = 2) -> None:
        super().__init__()
        self.vector_dim = vector_dim
        self.width = width
        self.channels = channels
        self.context = PatchEncoder(channels)
        self.fovea = FoveaEncoder(channels)
        self.mlp = nn.Sequential(nn.Linear(2 * CODE_DIM + vector_dim, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, len(PLAN_RESIDUAL_LIMIT)))
        self.register_buffer("plan_limit", torch.tensor(PLAN_RESIDUAL_LIMIT), persistent=False)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def residual(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor) -> torch.Tensor:
        """(B, 6) residual in units of `PLAN_RESIDUAL_LIMIT` (tanh output)."""
        code = torch.cat([self.context(context), self.fovea(fovea), vector], dim=-1)
        return torch.tanh(self.mlp(code))

    def forward(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor) -> torch.Tensor:
        """(B, vector_dim), (B, C, PATCH_PX, PATCH_PX), (B, C, FOVEA_PX, FOVEA_PX) -> (B, 6) action."""
        return plan_base_action(vector) + self.residual(vector, context, fovea) * self.plan_limit
