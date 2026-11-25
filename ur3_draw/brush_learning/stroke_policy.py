"""Stroke policy networks (torch): actor and critic over the policy observation (`policy_observation.py`).

Each network encodes the two patches (ink, target) with a small CNN (4 strided convolutions to 5 x 5, then a linear
layer) and concatenates the code with the observation vector (`VECTOR_DIM`), followed by an MLP. The critic outputs a
value. The actor's output goes through tanh and is scaled to `ACTION_LIMIT` (dx, dy, dd mm per control step); a
residual actor (`residual=True`) adds it to the centreline follower's action (`base_follower.base_action`), clips the
sum to `ACTION_LIMIT` and starts with a zero last layer, i.e. as the follower.
"""

from pathlib import Path

import torch
from torch import nn

from ur3_draw.brush_learning.base_follower import base_action

from ur3_draw.brush_learning.policy_observation import PATCH_PX, VECTOR_DIM

ACTION_LIMIT: tuple[float, float, float] = (3.5, 3.5, 1.5)
CODE_DIM: int = 256


class PatchEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU())
        side = PATCH_PX // 16
        self.out = nn.Linear(128 * side * side, CODE_DIM)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.out(self.conv(patches).flatten(1)))


class _Head(nn.Module):
    def __init__(self, outputs: int, width: int = 256) -> None:
        super().__init__()
        self.encoder = PatchEncoder()
        self.mlp = nn.Sequential(nn.Linear(CODE_DIM + VECTOR_DIM, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.encoder(patches), vector], dim=-1))


class StrokeActor(nn.Module):
    def __init__(self, residual: bool = False) -> None:
        super().__init__()
        self.residual = residual
        self.head = _Head(3)
        self.register_buffer("limit", torch.tensor(ACTION_LIMIT))
        if residual:
            last = self.head.mlp[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """(B, VECTOR_DIM), (B, 2, PATCH_PX, PATCH_PX) -> (B, 3) action mm."""
        out = torch.tanh(self.head(vector, patches)) * self.limit
        if not self.residual:
            return out
        return torch.maximum(torch.minimum(base_action(vector) + out, self.limit), -self.limit)


def load_actor(path: Path, device: torch.device) -> StrokeActor:
    """An actor saved as {"actor": state dict, "residual": bool (absent: False)}."""
    saved = torch.load(path, map_location=device)
    actor = StrokeActor(residual=bool(saved.get("residual", False))).to(device)
    actor.load_state_dict(saved["actor"])
    actor.eval()
    return actor


class StrokeCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = _Head(1)

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.head(vector, patches)[..., 0]
