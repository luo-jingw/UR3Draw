"""Base action of the plan-residual policy (torch): move the commanded pose to the plan's next row, read from the
observation vector (`plan_observation.py`, scale undone): (dx, dy) of row t + 1 relative to the handle and its depth
minus the current depth. With a zero residual the brush replays the plan."""

import torch

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_SCALE

NEXT0: int = STATE_DIM + 3  # first entry of row t + 1 in the vector


def plan_base_action(vector: torch.Tensor) -> torch.Tensor:
    """(B, PLAN_VECTOR_DIM) -> (B, 3) mm."""
    raw = vector * torch.as_tensor(PLAN_VECTOR_SCALE, device=vector.device)
    nxt = raw[:, NEXT0:NEXT0 + 3]
    return torch.stack([nxt[:, 0], nxt[:, 1], nxt[:, 2] - raw[:, 6]], dim=-1)
