"""Ink interface of the drawing scene: one implementation per tool, `InkPool` (pen) and `BrushInk` (brush).

`UR3DrawingEnv` calls `reset` after it resets the `MjData` (an `mj_forward` follows) and `update` with the post-step
tip-site position after each control step. The returned `InkChange` says what the caller does before the next
rendering: `mj_kinematics` when the ink changed geom poses, `CameraRenderer.upload_texture` when it changed a texture.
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
    press_depth: np.ndarray | None  # (T,) m, brush, after each step; 0 in the air
    bristle_dir: np.ndarray | None  # (T, 2) brush, unit while pressed, (0, 0) in the air
    footprint_radius: np.ndarray | None  # (T,) m, brush belly radius; 0 in the air
    paper_mask: np.ndarray | None  # (H, W) uint8, brush, final paper raster (rows along world +x)


class InkModel(Protocol):
    def reset(self) -> InkChange: ...

    def update(self, tip_world: np.ndarray) -> InkChange: ...

    def count(self) -> int:
        """Inking updates so far."""
        ...

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        """Share of the (N, 2) world target points covered by the ink."""
        ...

    def record(self) -> InkRecord: ...
