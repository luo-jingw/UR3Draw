"""Brush geometry and footprint parameters of the UR3 drawing scene, read from and written to `configs/brush.json`.

The brush is held like the pen: its axis is the gripper approach axis (pinch-site z), and its tip, the site
`<arm>/pen_tip`, lies `tip_offset` beyond the pinch site. The visible tuft extends `tuft_length` back from the tip to
the ferrule; the handle continues from the ferrule.

Footprint parameters (`ur3_draw.brush.BrushFootprintModel`), press depth d in metres:
- belly radius `k_radius` * d;
- bristle tip at `k_radius` * d + `k_tail` * d from the handle axis along the bristle direction;
- the bristle direction turns over `turn_length` of travel towards a blend of the trailing direction and the tip-set
  direction, weighted by `tip_set_bias` (0: the bristles trail the motion, a centred brush);
- the tip-set direction is the angle `tip_set_angle_deg` in the top-down view (view right = world +y, view up =
  world -x): 0 = view right, 90 = view up;
- depths above `max_depth` give the footprint of `max_depth`.

`paper_px_per_m` is the resolution of the paper ink raster and of the paper texture.

`dragged` (optional key, a nested object, `DraggedFootprintConfig`) selects the dragged-contact footprint model and
holds its parameters; without it the kinematic model above is used (`ur3_draw.brush.build_footprint_model`). The
kinematic fields stay required either way: `max_depth` clips both models' depths, and the scene and the tuft visual
use the geometry fields. `record` (and `save`) writes the key only when `dragged` is set, so a record without it
round-trips unchanged.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig

DRAGGED_KEY: str = "dragged"  # optional key of the brush JSON
BRUSH_KEYS: frozenset[str] = frozenset({
    "tip_offset", "handle_diameter", "tuft_length", "tuft_diameter", "k_radius", "k_tail", "turn_length",
    "tip_set_bias", "tip_set_angle_deg", "max_depth", "ink_rgb", "paper_px_per_m"})


@dataclass(frozen=True)
class BrushConfig:
    tip_offset: float  # m, brush tip beyond the pinch site along the pinch-site z axis (as the pen)
    handle_diameter: float  # m, held by the gripper
    tuft_length: float  # m, rest length of the visible tuft
    tuft_diameter: float  # m, at the ferrule
    k_radius: float  # belly radius per press depth
    k_tail: float  # bristle-tip reach beyond the belly per press depth
    turn_length: float  # m of travel over which the bristles turn
    tip_set_bias: float  # 0 = centred brush, (0, 1] = tip held towards tip_set_angle_deg
    tip_set_angle_deg: float  # top-down view angle of the tip set (0 = view right, 90 = view up)
    max_depth: float  # m, press depth of the largest footprint
    ink_rgb: tuple[float, float, float]  # [0, 1]
    paper_px_per_m: float  # paper raster resolution
    dragged: DraggedFootprintConfig | None = None  # None: kinematic footprint model

    def __post_init__(self) -> None:
        if not 0.0 <= self.tip_set_bias <= 1.0:
            raise ValueError(f"tip_set_bias {self.tip_set_bias}, expected [0, 1]")
        if not 0.0 < self.max_depth < self.tuft_length:
            raise ValueError(f"max_depth {self.max_depth}, expected (0, tuft_length {self.tuft_length})")
        if self.turn_length <= 0.0 or self.k_radius <= 0.0 or self.k_tail < 0.0 or self.paper_px_per_m <= 0.0:
            raise ValueError("turn_length, k_radius and paper_px_per_m must be positive and k_tail non-negative")

    @staticmethod
    def load(path: Path) -> "BrushConfig":
        raw = json.loads(path.read_text())
        if set(raw) - {DRAGGED_KEY} != BRUSH_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(BRUSH_KEYS)} and optionally "
                             f"{DRAGGED_KEY!r}")
        dragged = DraggedFootprintConfig.from_record(raw[DRAGGED_KEY]) if DRAGGED_KEY in raw else None
        r, g, b = (float(v) for v in raw["ink_rgb"])
        return BrushConfig(
            tip_offset=float(raw["tip_offset"]), handle_diameter=float(raw["handle_diameter"]),
            tuft_length=float(raw["tuft_length"]), tuft_diameter=float(raw["tuft_diameter"]),
            k_radius=float(raw["k_radius"]), k_tail=float(raw["k_tail"]), turn_length=float(raw["turn_length"]),
            tip_set_bias=float(raw["tip_set_bias"]), tip_set_angle_deg=float(raw["tip_set_angle_deg"]),
            max_depth=float(raw["max_depth"]), ink_rgb=(r, g, b), paper_px_per_m=float(raw["paper_px_per_m"]),
            dragged=dragged)

    def record(self) -> dict[str, object]:
        """The recorded form (the brush JSON, the brush record of episode files): the fields, without `dragged` when
        it is None, and `dragged` as `DraggedFootprintConfig.record`."""
        record = asdict(self)
        if self.dragged is None:
            del record[DRAGGED_KEY]
        else:
            record[DRAGGED_KEY] = self.dragged.record()
        return record

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.record(), indent=2) + "\n")
