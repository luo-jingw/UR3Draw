"""Stroke policy networks (torch): actor and critic over the policy observation (`policy_observation.py`).

Each network encodes the two patches (ink, target) with a small CNN (4 strided convolutions to 5 x 5, then a linear
layer) and concatenates the code with the observation vector (`VECTOR_DIM`), followed by an MLP. The critic outputs a
value. The actor's output goes through tanh and is scaled to `ACTION_LIMIT` (dx, dy, dd mm per control step). With
a base (`base`), the actor is a residual with a zero last layer at the start: `"centreline"` adds the output to the
centreline follower's action (`base_follower.base_action`) and clips the sum to `ACTION_LIMIT`; `"plan"` adds a
6-axis output (`pose6.py`) to the plan's next step (`plan_follower.plan_base_action`, observation of
`plan_observation.py`), scaled to `PLAN_RESIDUAL_LIMIT` instead, without clipping the sum, so that a zero residual
replays the plan exactly.
`vector_dim` is the observation vector's length (`VECTOR_DIM` or `PLAN_VECTOR_DIM`).
"""

from pathlib import Path

import torch
from torch import nn

from ur3_draw.brush_learning.base_follower import base_action
from ur3_draw.brush_learning.plan_follower import plan_base_action

from ur3_draw.brush_learning.policy_observation import PATCH_PX, VECTOR_DIM

ACTION_LIMIT: tuple[float, float, float] = (3.5, 3.5, 1.5)
# the plan base's correction: x, y, depth mm, twist rad, lean vector rad (10 deg)
PLAN_RESIDUAL_LIMIT: tuple[float, ...] = (1.5, 1.5, 0.75, 0.2, 0.175, 0.175)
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
    def __init__(self, outputs: int, vector_dim: int, width: int = 256) -> None:
        super().__init__()
        self.encoder = PatchEncoder()
        self.mlp = nn.Sequential(nn.Linear(CODE_DIM + vector_dim, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.encoder(patches), vector], dim=-1))


BASES: tuple[str, ...] = ("none", "centreline", "plan")


class StrokeActor(nn.Module):
    def __init__(self, residual: bool = False, base: str | None = None, vector_dim: int = VECTOR_DIM) -> None:
        super().__init__()
        self.base = base if base is not None else ("centreline" if residual else "none")
        if self.base not in BASES:
            raise ValueError(f"base {self.base!r}, expected one of {BASES}")
        self.residual = self.base != "none"
        self.vector_dim = vector_dim
        self.head = _Head(len(PLAN_RESIDUAL_LIMIT) if self.base == "plan" else 3, vector_dim)
        self.register_buffer("limit", torch.tensor(ACTION_LIMIT))
        self.register_buffer("plan_limit", torch.tensor(PLAN_RESIDUAL_LIMIT), persistent=False)
        if self.residual:
            last = self.head.mlp[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """(B, vector_dim), (B, 2, PATCH_PX, PATCH_PX) -> (B, 3) action mm, (B, 6) with the plan base."""
        raw = torch.tanh(self.head(vector, patches))
        if self.base == "plan":
            return plan_base_action(vector) + raw * self.plan_limit
        out = raw * self.limit
        if self.base == "none":
            return out
        return torch.maximum(torch.minimum(base_action(vector) + out, self.limit), -self.limit)


def load_actor(path: Path, device: torch.device) -> StrokeActor:
    """An actor saved as {"actor": state dict, "residual": bool (absent: False), "base": str (absent: from
    "residual"), "vector_dim": int (absent: `VECTOR_DIM`)}."""
    saved = torch.load(path, map_location=device)
    actor = StrokeActor(residual=bool(saved.get("residual", False)), base=saved.get("base"),
                        vector_dim=int(saved.get("vector_dim", VECTOR_DIM))).to(device)
    state = {k: v for k, v in saved["actor"].items() if k != "plan_limit"}  # a constant, saved by early plan actors
    actor.load_state_dict(state)
    actor.eval()
    return actor


class StrokeCritic(nn.Module):
    def __init__(self, vector_dim: int = VECTOR_DIM) -> None:
        super().__init__()
        self.head = _Head(1, vector_dim)

    def forward(self, vector: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return self.head(vector, patches)[..., 0]
