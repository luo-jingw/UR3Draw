"""Footprint model selection: the only place that decides which `FootprintModel` a `BrushConfig` means.

- `BrushConfig.dragged` is None: `BrushFootprintModel(config)` (kinematic);
- otherwise: `DraggedFootprintModel(config.dragged, config.max_depth, substep_dt, config.tuft_length)`, the tuft
  length being the distance from the tip site back along the brush axis to the ferrule (`BrushSpecBuilder`).

`substep_dt` is the time (s) of one `advance` call; `BrushInk` advances `INK_SUBSTEPS` = 8 times per 20 Hz control
step, i.e. 1 / 160 s. The kinematic model does not depend on time.
"""

from ur3_draw.brush.dragged_footprint import DraggedFootprintModel
from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush.footprint_protocol import FootprintModel
from ur3_draw.config.brush_config import BrushConfig


def build_footprint_model(config: BrushConfig, substep_dt: float) -> FootprintModel:
    if config.dragged is None:
        return BrushFootprintModel(config)
    return DraggedFootprintModel(config.dragged, config.max_depth, substep_dt, config.tuft_length)
