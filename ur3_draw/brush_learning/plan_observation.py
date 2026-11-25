"""Observation of the plan-residual policy: the brush state, the previous action, the plan's next poses and the ink and
glyph-target patches around the handle.

Vector (`PLAN_VECTOR_DIM`): the stepper's state vector (`STATE_DIM`), the previous 6-axis action (`pose6.py`), and the
plan rows t + 1 ... t + `PLAN_LOOKAHEAD` (clamped to the last row), each as (x - handle x, y - handle y mm, depth mm
clipped to [-`MAX_HEIGHT_MM`, max depth] as the stepper clips it, twist - handle twist rad, lean x, lean y rad);
divided by `PLAN_VECTOR_SCALE` (`ROW_SCALE` per row). Patches: ink and glyph target, `PATCH_PX` cells over `PATCH_MM`
at `PATCH_PX_PER_MM` (`policy_observation.py`).
"""

import numpy as np

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, STATE_DIM
from ur3_draw.brush_learning.pose6 import POSE6_DIM, TWIST
from ur3_draw.brush_learning.world_model import LEAN_SCALE, LEAN_STEP_SCALE, POS_SCALE, TWIST_STEP_SCALE

PLAN_LOOKAHEAD: int = 8
STATE_SCALE: tuple[float, ...] = (1.0, POS_SCALE, POS_SCALE, 1.0, 1.0, 1.0, POS_SCALE, LEAN_SCALE, LEAN_SCALE)
ACTION_SCALE: tuple[float, ...] = (3.0, 3.0, 1.0, TWIST_STEP_SCALE, LEAN_STEP_SCALE, LEAN_STEP_SCALE)
ROW_SCALE: tuple[float, ...] = (POS_SCALE, POS_SCALE, POS_SCALE, LEAN_SCALE, LEAN_SCALE, LEAN_SCALE)
PLAN_VECTOR_DIM: int = STATE_DIM + POSE6_DIM + POSE6_DIM * PLAN_LOOKAHEAD
PLAN_VECTOR_SCALE: np.ndarray = np.concatenate([STATE_SCALE, ACTION_SCALE,
                                                np.tile(ROW_SCALE, PLAN_LOOKAHEAD)]).astype(np.float32)


def plan_lookahead(rows: np.ndarray, t: int, handle: np.ndarray, max_depth_mm: float) -> np.ndarray:
    """(POSE6_DIM * PLAN_LOOKAHEAD,): rows t + 1 ... relative to the handle pose (6,) in xy and twist, depth
    clipped."""
    idx = np.minimum(np.arange(t + 1, t + 1 + PLAN_LOOKAHEAD), len(rows) - 1)
    ahead = rows[idx].astype(np.float32).copy()
    ahead[:, :2] -= handle[None, :2]
    ahead[:, 2] = np.clip(ahead[:, 2], -MAX_HEIGHT_MM, max_depth_mm)
    ahead[:, TWIST] -= handle[TWIST]
    return ahead.reshape(-1)


def plan_vector(state: np.ndarray, previous_action: np.ndarray, lookahead: np.ndarray) -> np.ndarray:
    raw = np.concatenate([np.asarray(state, np.float32), np.asarray(previous_action, np.float32), lookahead])
    return (raw / PLAN_VECTOR_SCALE).astype(np.float32)
