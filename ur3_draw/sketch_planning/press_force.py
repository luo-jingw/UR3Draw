"""Planned normal force of pencil rows, for the rig's force loop (`ur3_draw/runtime/force_loop.py`)."""

import numpy as np

from ur3_draw.runtime.drawing_rig import Workcell


def press_force(cell: Workcell, depth: np.ndarray) -> np.ndarray:
    """(n,) N: the planned normal force of rows of planned press depth (n,) m, `PencilConfig.force` of the
    workcell's pencil."""
    pencil = cell.pencil
    if pencil is None:
        raise ValueError("the workcell has no pencil")
    return pencil.holder_stiffness * np.clip(np.asarray(depth, dtype=float), 0.0, pencil.max_depth)
