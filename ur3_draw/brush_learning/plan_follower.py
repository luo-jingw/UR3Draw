"""Base action of the plan-residual policy (torch): move the commanded pose to the plan's next row, read from the
observation vector (`plan_observation.py`, scale undone): (dx, dy) of row t + 1 relative to the handle, its depth
minus the current depth, its twist relative to the handle's, its lean vector minus the current one (state). With a
zero residual the brush replays the plan."""

import torch

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_SCALE
from ur3_draw.brush_learning.pose6 import POSE6_DIM

NEXT0: int = STATE_DIM + POSE6_DIM  # first entry of row t + 1 in the vector


def plan_base_action(vector: torch.Tensor) -> torch.Tensor:
    """(B, PLAN_VECTOR_DIM) -> (B, 6)."""
    raw = vector * torch.as_tensor(PLAN_VECTOR_SCALE, device=vector.device)
    nxt = raw[:, NEXT0:NEXT0 + POSE6_DIM]
    return torch.cat([nxt[:, 0:2], nxt[:, 2:3] - raw[:, 6:7], nxt[:, 3:4], nxt[:, 4:6] - raw[:, 7:9]], dim=-1)
