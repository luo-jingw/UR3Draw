"""Brush contact force (`ToolContactModel`): `BrushContactConfig.stiffness` x press depth, normal to the paper.

d = `paper_top` - tip-site z (world m); while d > 0 the paper pushes the brush up with stiffness x d at the belly
centre of the dragged-contact state (`BrushInk.bristle_state().contact`) on the paper top, or at the tip's xy when the
ink has no contact point (the kinematic footprint model, or the step the brush lands).
"""

import mujoco
import numpy as np

from ur3_draw.config.brush_contact_config import BrushContactConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.tool_contact import ToolContact


class BrushContact:
    def __init__(self, tip_site_id: int, paper_top: float, ink: BrushInk, config: BrushContactConfig) -> None:
        self._site = tip_site_id
        self._paper_top = paper_top
        self._ink = ink
        self._config = config

    def contact(self, data: mujoco.MjData) -> ToolContact:
        tip = data.site_xpos[self._site]
        depth = self._paper_top - float(tip[2])
        if depth <= 0.0:
            return ToolContact.none()
        state = self._ink.bristle_state()
        xy = state.contact if state is not None and state.contact is not None else tip[:2]
        return ToolContact(point=np.array([xy[0], xy[1], self._paper_top]),
                           force=np.array([0.0, 0.0, self._config.stiffness * depth]))
