"""The paper's ink from the twin's prediction corrected by the wrist camera (an `InputSource` of `TwinRollout`).

`FusedInkMap(...)` (the arguments of `CameraInkMap`) is the camera map with one change: before the readings of each
step (`predict`), the cells the twin inked since the last step are set to ink. The readings then overwrite every cell
the camera sees, so a cell holds the camera's last reading if the camera has seen it since the twin last inked it, and
the twin's ink otherwise: the new ink under and behind the brush, which the camera does not see while writing, comes
from the twin; what the twin got wrong is replaced where the camera looks.
"""

import torch

from ur3_draw.brush_learning.camera_ink_map import CameraInkMap
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper


class FusedInkMap(CameraInkMap):
    def reset(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        super().reset(world, twin)
        self.twin_seen = twin.mask().clone()
        self.map = torch.maximum(self.map, self.twin_seen.to(self.map.dtype))

    def predict(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        now = twin.mask()
        new = now & ~self.twin_seen
        self.map = torch.where(new, torch.ones_like(self.map), self.map)
        self.twin_seen = now.clone()
