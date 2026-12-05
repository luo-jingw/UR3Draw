"""A brush and a wrist camera that differ from the models the controller uses: the real brush and camera mount stand-ins
of the alignment evaluation (`twin_rollout.py`).

Brush (`BrushConfig.dragged`, `DraggedFootprintConfig`): the fields of `MISMATCH_FIELDS`, the footprint's width per
depth (`k_width`), the contact's lag (`lag_touch`, `k_lag`), the tip's reach (`k_tip`), the press growth
(`press_ratio`, `press_time`), its release (`release_length`, `k_release`) and the leaned footprint's gains
(`lean_footprint.tip_gain`, `.width_gain`). The fields bounded to [0, 1] (`tip_growth`, `tip_compression`,
`swing_growth`) and the starting deflection are left alone.
- `BrushMismatch(scale, seed).config(nominal)`: every field multiplied by 1 + scale x u, u uniform in [-1, 1], drawn
  per field in the order of `MISMATCH_FIELDS` from `numpy.random.default_rng(seed)`; scale 0 returns `nominal`.
- `BrushMismatch.factors(seed, scale)`: those factors by field.
- `one_field(nominal, name, factor)`: one field multiplied by `factor`.
- `with_factors(nominal, factors)`: every field of `factors` (name -> factor) multiplied by its factor.

Camera: `mounted_geometry(geometry, translation, rotation, seed)` is the wrist geometry of a camera whose pose relative
to the tool tip is off by `translation` m along a random direction and turned by `rotation` rad about a random axis
(both from `default_rng(seed)`), the self mask kept (it is fixed in the image).
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.wrist_geometry import WristGeometry

DRAGGED_FIELDS: tuple[str, ...] = ("k_width", "lag_touch", "k_lag", "k_tip", "press_ratio", "press_time",
                                   "release_length", "k_release")
LEAN_FIELDS: tuple[str, ...] = ("tip_gain", "width_gain")
MISMATCH_FIELDS: tuple[str, ...] = DRAGGED_FIELDS + tuple(f"lean_footprint.{f}" for f in LEAN_FIELDS)


def one_field(nominal: BrushConfig, name: str, factor: float) -> BrushConfig:
    if name not in MISMATCH_FIELDS:
        raise ValueError(f"field {name!r}, expected one of {MISMATCH_FIELDS}")
    dragged = nominal.dragged
    if dragged is None:
        raise ValueError("the mismatch needs the dragged-contact model")
    if name.startswith("lean_footprint."):
        lean = dragged.lean_footprint
        if lean is None:
            raise ValueError("the brush has no leaned footprint")
        key = name.split(".", 1)[1]
        dragged = replace(dragged, lean_footprint=replace(lean, **{key: getattr(lean, key) * factor}))
    else:
        dragged = replace(dragged, **{name: getattr(dragged, name) * factor})
    return replace(nominal, dragged=dragged)


def with_factors(nominal: BrushConfig, factors: dict[str, float]) -> BrushConfig:
    out = nominal
    for name, factor in factors.items():
        out = one_field(out, name, factor)
    return out


@dataclass(frozen=True)
class BrushMismatch:
    scale: float
    seed: int

    @staticmethod
    def factors(seed: int, scale: float) -> dict[str, float]:
        u = np.random.default_rng(seed).uniform(-1.0, 1.0, len(MISMATCH_FIELDS))
        return {name: 1.0 + scale * float(v) for name, v in zip(MISMATCH_FIELDS, u)}

    def config(self, nominal: BrushConfig) -> BrushConfig:
        if self.scale == 0.0:
            return nominal
        return with_factors(nominal, BrushMismatch.factors(self.seed, self.scale))


def mounted_geometry(geometry: WristGeometry, translation: float, rotation: float, seed: int) -> WristGeometry:
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    turn = np.eye(3) + math.sin(rotation) * k + (1.0 - math.cos(rotation)) * (k @ k)
    return WristGeometry(size=geometry.size, focal=geometry.focal, tip_rotation=turn @ geometry.tip_rotation,
                         tip_position=geometry.tip_position + translation * direction,
                         self_mask=geometry.self_mask)
