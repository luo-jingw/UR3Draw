"""Read-out of the dragged-contact model's bristle state (`DraggedFootprintModel.state()`), world xy in metres.

- `contact`: the belly centre on the paper, None while lifted;
- `deflection`: unit vector from the handle axis (the ferrule's xy) towards the contact and the bristle tip, kept
  across lifts;
- `press`: the press level in [0, 1], 0 while lifted;
- `anchor`: the last pressed anchor (the handle axis at the paper plane), None while lifted.

The record is a copy: changing it does not change the model.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DraggedBrushState:
    contact: np.ndarray | None  # (2,) world m
    deflection: np.ndarray  # (2,) unit, world
    press: float  # [0, 1]
    anchor: np.ndarray | None  # (2,) world m
