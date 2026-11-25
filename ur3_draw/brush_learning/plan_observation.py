"""Observation of the plan-residual policy: the brush state, the previous action, the plan's next poses and the ink and
glyph-target patches around the handle.

Vector (`PLAN_VECTOR_DIM`): the stepper's state vector (`STATE_DIM`), the previous action (3: x, y, depth), and
the plan rows t + 1 ... t + `PLAN_LOOKAHEAD` (clamped to the last row) as (x - handle x, y - handle y, depth) mm, the
depth clipped
to [-`MAX_HEIGHT_MM`, max depth] as the stepper clips it; divided by `PLAN_VECTOR_SCALE`. Patches: ink and glyph
target, `PATCH_PX` cells over `PATCH_MM` at `PATCH_PX_PER_MM` (`policy_observation.py`).
"""

import numpy as np

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, STATE_DIM
from ur3_draw.brush_learning.world_model import POS_SCALE

PLAN_LOOKAHEAD: int = 8
PLAN_VECTOR_DIM: int = STATE_DIM + 3 + 3 * PLAN_LOOKAHEAD
PLAN_VECTOR_SCALE: np.ndarray = np.concatenate([[1.0, POS_SCALE, POS_SCALE, 1.0, 1.0, 1.0, POS_SCALE, 1.0, 1.0],
                                                [3.0, 3.0, 1.0],
                                                np.full(3 * PLAN_LOOKAHEAD, POS_SCALE)]).astype(np.float32)


def plan_lookahead(rows: np.ndarray, t: int, handle_mm: np.ndarray, max_depth_mm: float) -> np.ndarray:
    """(3 * PLAN_LOOKAHEAD,): rows t + 1 ... relative to the handle in xy, depth clipped."""
    idx = np.minimum(np.arange(t + 1, t + 1 + PLAN_LOOKAHEAD), len(rows) - 1)
    ahead = rows[idx, :3].astype(np.float32).copy()  # position and depth of the 6-axis rows
    ahead[:, :2] -= handle_mm[None, :2]
    ahead[:, 2] = np.clip(ahead[:, 2], -MAX_HEIGHT_MM, max_depth_mm)
    return ahead.reshape(-1)


def plan_vector(state: np.ndarray, previous_action: np.ndarray, lookahead: np.ndarray) -> np.ndarray:
    raw = np.concatenate([np.asarray(state, np.float32), np.asarray(previous_action, np.float32), lookahead])
    return (raw / PLAN_VECTOR_SCALE).astype(np.float32)
