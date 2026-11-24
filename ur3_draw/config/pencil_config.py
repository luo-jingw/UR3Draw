"""Pencil geometry, holder compliance and graphite parameters of the UR3 drawing scene, read from and written to
`configs/pencil.json`.

The pencil is held like the pen: its axis is the gripper approach axis (pinch-site z), its tip, the site
`<arm>/pen_tip`, lies `tip_offset` beyond the pinch site, and the visible body extends `length` back from the tip
(`PenSpecBuilder` with these four fields). The pencil stays vertical.

Holder: the pencil sits in a compliant holder. The commanded tip lies a press depth d = paper-top height - tip-site z
(m) below the paper; the holder turns it into the normal force F = `holder_stiffness` * clip(d, 0, `max_depth`) (N);
depths above `max_depth` give its force. `depth_for(F)` is the inverse on [0, `holder_stiffness` * `max_depth`].

Graphite (`ur3_draw.pencil.GraphiteCanvas`), per deposit of the tip at one position:
- the deposit is `wear_coefficient` * F * max(slide, `min_slide`) graphite units, slide the tip's sliding length (m)
  since the previous deposit; `min_slide` is the length counted for a stationary deposit;
- it is spread evenly over the raster pixels whose centres lie within `tip_radius` of the tip;
- the darkness of a pixel holding g graphite units is D = `max_darkness` * (1 - exp(-g / `saturation_graphite`)), in
  [0, `max_darkness`] (0 paper, 1 black). Only the ratio `wear_coefficient` / `saturation_graphite` changes D.

`graphite_rgb` ([0, 1]) is the colour of the paper texture at D = 1 (`PencilInk`); `paper_px_per_m` is the resolution
of the graphite raster.

Tip wear (`ur3_draw.pencil.PencilTip`, read when the pencil setup lets tips wear):
- `wear_model`: how a tip's contact radius grows as it deposits, one of `WEAR_MODELS`: `GRAPHITE_WEAR` ("graphite",
  the grade's `dull_rate` per graphite unit up to its `max_tip_radius`) or `ARCHARD_WEAR` ("archard", the tip as a
  cone worn flat by the grade's `archard_rate` x force x sliding length up to its `lead_radius`);
- `cone_half_angle_deg` (degrees, (0, 90)): half-angle of the sharpened lead's cone, read by the archard model only.
Records written before these two fields existed (the `generation` attribute of earlier canonical files) build with
the defaults, the graphite model they were drawn with; `load` requires both in the file.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

GRAPHITE_WEAR: str = "graphite"  # tip radius grows per graphite unit deposited (`PencilGrade.dull_rate`)
ARCHARD_WEAR: str = "archard"  # tip worn as a cone by an Archard volume (`PencilGrade.archard_rate`)
WEAR_MODELS: tuple[str, str] = (GRAPHITE_WEAR, ARCHARD_WEAR)
CONE_HALF_ANGLE_DEG: float = 10.0  # degrees, `cone_half_angle_deg` of records without the field
PENCIL_KEYS: frozenset[str] = frozenset({
    "tip_offset", "diameter", "length", "rgba", "holder_stiffness", "max_depth", "tip_radius", "wear_coefficient",
    "min_slide", "saturation_graphite", "max_darkness", "graphite_rgb", "paper_px_per_m", "wear_model",
    "cone_half_angle_deg"})


@dataclass(frozen=True)
class PencilConfig:
    tip_offset: float  # m, pencil tip beyond the pinch site along the pinch-site z axis (as the pen)
    diameter: float  # m, held by the gripper
    length: float  # m, visible pencil length measured back from the tip
    rgba: tuple[float, float, float, float]  # pencil body colour
    holder_stiffness: float  # N/m, force per m of press depth
    max_depth: float  # m, press depth of the largest force
    tip_radius: float  # m, radius of the graphite contact disc
    wear_coefficient: float  # graphite units per N per m of sliding
    min_slide: float  # m, sliding length counted for a stationary deposit
    saturation_graphite: float  # graphite units per pixel of the darkness scale
    max_darkness: float  # (0, 1], darkness of saturated graphite
    graphite_rgb: tuple[float, float, float]  # [0, 1], texture colour at darkness 1
    paper_px_per_m: float  # graphite raster resolution
    wear_model: str = GRAPHITE_WEAR  # one of WEAR_MODELS
    cone_half_angle_deg: float = CONE_HALF_ANGLE_DEG  # degrees, sharpened lead cone (archard model)

    def __post_init__(self) -> None:
        if self.holder_stiffness <= 0.0 or self.tip_radius <= 0.0 or self.wear_coefficient <= 0.0:
            raise ValueError("holder_stiffness, tip_radius and wear_coefficient must be positive")
        if self.saturation_graphite <= 0.0 or self.paper_px_per_m <= 0.0 or self.min_slide < 0.0:
            raise ValueError("saturation_graphite and paper_px_per_m must be positive and min_slide non-negative")
        if not 0.0 < self.max_depth < self.length:
            raise ValueError(f"max_depth {self.max_depth}, expected (0, length {self.length})")
        if not 0.0 < self.max_darkness <= 1.0:
            raise ValueError(f"max_darkness {self.max_darkness}, expected (0, 1]")
        if not all(0.0 <= c <= 1.0 for c in self.graphite_rgb):
            raise ValueError(f"graphite_rgb {self.graphite_rgb}, expected components in [0, 1]")
        if self.wear_model not in WEAR_MODELS:
            raise ValueError(f"wear_model {self.wear_model!r}, expected one of {WEAR_MODELS}")
        if not 0.0 < self.cone_half_angle_deg < 90.0:
            raise ValueError(f"cone_half_angle_deg {self.cone_half_angle_deg}, expected (0, 90)")

    def force(self, depth: float) -> float:
        """N at press depth `depth` (m): `holder_stiffness` * clip(depth, 0, `max_depth`)."""
        return self.holder_stiffness * min(max(depth, 0.0), self.max_depth)

    def depth_for(self, force: float) -> float:
        """m: the press depth of `force` (N) in [0, `holder_stiffness` * `max_depth`]."""
        if not 0.0 <= force <= self.holder_stiffness * self.max_depth:
            raise ValueError(f"force {force} N, expected [0, {self.holder_stiffness * self.max_depth}] N")
        return force / self.holder_stiffness

    @staticmethod
    def load(path: Path) -> "PencilConfig":
        raw = json.loads(path.read_text())
        if set(raw) != PENCIL_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(PENCIL_KEYS)}")
        r, g, b, a = (float(v) for v in raw["rgba"])
        gr, gg, gb = (float(v) for v in raw["graphite_rgb"])
        return PencilConfig(
            tip_offset=float(raw["tip_offset"]), diameter=float(raw["diameter"]), length=float(raw["length"]),
            rgba=(r, g, b, a), holder_stiffness=float(raw["holder_stiffness"]), max_depth=float(raw["max_depth"]),
            tip_radius=float(raw["tip_radius"]), wear_coefficient=float(raw["wear_coefficient"]),
            min_slide=float(raw["min_slide"]), saturation_graphite=float(raw["saturation_graphite"]),
            max_darkness=float(raw["max_darkness"]), graphite_rgb=(gr, gg, gb),
            paper_px_per_m=float(raw["paper_px_per_m"]), wear_model=str(raw["wear_model"]),
            cone_half_angle_deg=float(raw["cone_half_angle_deg"]))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
