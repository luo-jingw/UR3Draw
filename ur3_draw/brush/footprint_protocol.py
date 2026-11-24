"""Footprint interface shared by the brush footprint models: the `BrushFootprint` record and the `FootprintModel`
protocol.

A footprint model turns a sequence of (handle xy, press depth) updates into ink-contact outlines. World xy in metres;
the press depth d is the paper-top height minus the tip-site z, and the brush is pressed when d > 0. The handle xy is
the tip site's xy. `set_yaw` gives the handle's rotation about its own axis, the world-z yaw in radians (for a leaned
handle the twist of `ToolOrientation`, `ur3_draw/kinematics/tool_orientation.py`); `set_lean` gives the lean of the
handle axis from vertical and the lean's azimuth (the direction towards which the handle's top leans, world xy). For a
vertical handle the tip site's xy is where the brush axis meets the paper plane. A model may ignore the yaw and the
lean.

Implementations: `BrushFootprintModel` (`footprint_model.py`, kinematic) and `DraggedFootprintModel`
(`dragged_footprint.py`). `build_footprint_model` (`footprint_factory.py`) selects one from a `BrushConfig`.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class BrushFootprint:
    centre_xy: np.ndarray  # (2,) world m, belly centre
    radius: float  # m, belly radius
    tip_xy: np.ndarray  # (2,) world m, bristle tip
    bristle_dir: np.ndarray  # (2,) unit, world, from the belly centre towards the bristle tip
    polygon_xy: np.ndarray  # (K, 2) convex outline, world m, counter-clockwise
    handle_xy: np.ndarray  # (2,) world m, handle axis at the paper plane (equal to centre_xy for the kinematic model)


class FootprintModel(Protocol):
    def reset(self) -> None:
        """Lifted brush at the start of an episode: the model's initial bristle state."""
        ...

    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None:
        """Moves the handle to `tip_xy` (2,) at press depth `depth` (m); the footprint there, None when depth <= 0
        (lifted)."""
        ...

    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float:
        """Width (m) of the band covered by a footprint of constant shape at `depth` with unit `bristle_dir` (2,)
        moving along `heading` (2,); 0 when depth <= 0."""
        ...

    def set_yaw(self, yaw: float) -> None:
        """Sets the handle yaw about world z (rad, absolute) before the next `advance`; the first call after `reset`
        sets the reference yaw, later calls rotate the bristle state by the change (models that ignore the yaw: a
        no-op)."""
        ...

    def set_lean(self, lean: float, lean_azimuth: float) -> None:
        """Sets the handle's lean before the next `advance`: `lean` (rad, [0, pi / 2)) of the axis from vertical,
        `lean_azimuth` (rad) the world-xy direction towards which the handle's top leans, from +x towards +y; lean 0
        is the vertical handle (models that ignore the lean: a no-op)."""
        ...
