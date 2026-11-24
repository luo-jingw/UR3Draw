"""Ink interface of the drawing scene: one implementation per tool, `InkPool` (pen), `BrushInk` (brush) and
`PencilInk` (pencil).

`UR3DrawingEnv` calls `reset` after it resets the `MjData` (an `mj_forward` follows) and `update` with the post-step
tip-site position, yaw and lean after each control step. The tip yaw is the rotation of the tool about world z (rad):
the angle of the tip site's y axis in world xy, the convention of `PenIK.pen_down_quat` and `CanvasConfig.pen_yaw`
(for a leaned tool the twist of `ToolOrientation`, `ur3_draw/kinematics/tool_orientation.py`). The tip lean and its
azimuth (rad) are those of `ToolOrientation`: the tool axis from vertical, and the world-xy direction towards which
the tool's top leans; 0 and 0 (the defaults) are the vertical tool. The returned `InkChange` says what the caller does
before the next rendering: `mj_kinematics` when the ink changed geom poses, `CameraRenderer.upload_texture` when it
changed a texture.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class InkChange:
    kinematics: bool  # geom poses changed: mj_kinematics before rendering
    texture_id: int | None  # texture changed: upload before rendering


@dataclass(frozen=True)
class InkRecord:
    """Per-episode ink arrays; None where the tool has no such data."""

    dots_xyz: np.ndarray | None  # (N, 3) world m, pen dots in placement order
    press_depth: np.ndarray | None  # (T,) m, brush and pencil, after each step; 0 in the air
    bristle_dir: np.ndarray | None  # (T, 2) brush, unit while pressed, (0, 0) in the air
    footprint_radius: np.ndarray | None  # (T,) m, brush belly radius; 0 in the air
    paper_mask: np.ndarray | None  # (H, W) uint8, brush, final paper raster (rows along world +x)
    yaw: np.ndarray | None  # (T,) rad, brush, the tip yaw of each update
    paper_tone: np.ndarray | None  # (H, W) uint8, pencil, final darkness round(255 * D) (rows along world +x)


class InkModel(Protocol):
    def reset(self) -> InkChange: ...

    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange:
        """The tip site's world position (3,) m, its yaw about world z (rad), its lean from vertical (rad) and the
        lean's azimuth (rad) after a control step; the default lean is the vertical tool."""
        ...

    def count(self) -> int:
        """Inking updates so far."""
        ...

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        """Share of the (N, 2) world target points covered by the ink."""
        ...

    def record(self) -> InkRecord: ...
