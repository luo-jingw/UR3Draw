"""The paper's force on the held tool, one model per tool, read after each control step by the wrist force sensor.

`ToolContact(point, force)`: where (world m) and how hard (world N) the paper pushes on the tool; zero force in the
air. `ToolContactModel.contact(data)` reads it from the post-step state. The ink models deposit without applying this
force to the arm: the arm's motion does not feel it.

- `PencilContact` (`pencil_contact.py`): the holder force of `PencilConfig.force` at the tip;
- `BrushContact` (`brush_contact.py`): `BrushContactConfig.stiffness` x depth at the belly centre;
- `ZeroContact`: the pen, whose ink-dot model has no force.
"""

from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np


@dataclass(frozen=True)
class ToolContact:
    point: np.ndarray  # (3,) world m, where the paper pushes on the tool
    force: np.ndarray  # (3,) world N, the paper's force on the tool

    @staticmethod
    def none() -> "ToolContact":
        return ToolContact(point=np.zeros(3), force=np.zeros(3))


class ToolContactModel(Protocol):
    def contact(self, data: mujoco.MjData) -> ToolContact: ...


class ZeroContact:
    """The pen: no contact force."""

    def contact(self, data: mujoco.MjData) -> ToolContact:
        return ToolContact.none()
