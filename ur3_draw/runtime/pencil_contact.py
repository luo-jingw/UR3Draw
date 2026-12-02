"""Pencil contact force (`ToolContactModel`): the holder's normal force at the tip.

d = `paper_top` - z of the pencil's real tip (world m, `PencilInk.physical_tip` of the tool-tip site: the site itself
when the controller knows the pencil's length); while d > 0 the paper pushes the pencil up with
`PencilConfig.force(d)` at the tip's xy on the paper top, the force `PencilInk` deposits with. Station tops (tray,
sharpening area) are not contacts here.
"""

import mujoco
import numpy as np

from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.runtime.tool_contact import ToolContact


class PencilContact:
    def __init__(self, tip_site_id: int, paper_top: float, config: PencilConfig, ink: PencilInk) -> None:
        self._site = tip_site_id
        self._paper_top = paper_top
        self._config = config
        self._ink = ink

    def contact(self, data: mujoco.MjData) -> ToolContact:
        tip = self._ink.physical_tip(data.site_xpos[self._site])
        depth = self._paper_top - float(tip[2])
        if depth <= 0.0:
            return ToolContact.none()
        return ToolContact(point=np.array([tip[0], tip[1], self._paper_top]),
                           force=np.array([0.0, 0.0, self._config.force(depth)]))
