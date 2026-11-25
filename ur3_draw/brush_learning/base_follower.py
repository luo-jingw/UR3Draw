"""Base action of the residual stroke policy (torch): the centreline follower written as a function of the policy's
observation vector, so that the same formula runs in the brush stepper and in imagination.

From the vector (divided by `VECTOR_SCALE`, undone here): the depth d (state), the lookahead point `AIM` (relative to
the handle), the remaining length and the stroke's target width w. Move: towards the lookahead point at
`SPEED_MM` per step (less when it is closer), scaled by clip(d / w, 0, 1), so the handle waits in the air and while
descending until it presses to the width; depth change clip(w - d, -1.5, 1.5) (the dragged footprint's belly
diameter is k_width * 2 * d = d, so a depth equal to the width covers it); when the remaining length is below
`END_MM`: no move and the lift to 2 mm above the paper. The dragged contact trails the handle and the progress
follows the contact, so `AIM` = 4 (8 mm ahead of the progress) keeps the handle moving forward (the best of the
centreline follower's settings on held-out hindsight strokes).
"""

import torch

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.policy_observation import LOOKAHEAD, VECTOR_SCALE

AIM: int = 4
SPEED_MM: float = 2.0
END_MM: float = 0.5
REF0: int = STATE_DIM + 3  # first reference entry in the vector


def base_action(vector: torch.Tensor) -> torch.Tensor:
    """(B, VECTOR_DIM) -> (B, 3) mm."""
    raw = vector * torch.as_tensor(VECTOR_SCALE, device=vector.device)
    depth = raw[:, 6]
    ahead = raw[:, REF0 + 2 * AIM:REF0 + 2 * AIM + 2]
    remaining = raw[:, REF0 + 2 * LOOKAHEAD]
    width = raw[:, REF0 + 2 * LOOKAHEAD + 1]
    dist = torch.linalg.norm(ahead, dim=-1, keepdim=True).clamp_min(1e-6)
    press = (depth / width.clamp_min(1e-6)).clamp(0.0, 1.0)[:, None]
    move = ahead / dist * torch.minimum(dist, torch.full_like(dist, SPEED_MM)) * press
    dd = (width - depth).clamp(-1.5, 1.5)
    done = (remaining < END_MM)[:, None]
    lift = torch.stack([torch.zeros_like(depth), torch.zeros_like(depth), -2.0 - depth], dim=-1)
    return torch.where(done, lift, torch.cat([move, dd[:, None]], dim=-1))
