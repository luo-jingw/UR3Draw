"""State of one pencil's tip: its grade, the radius of its graphite contact disc and the pencil's length.

`PencilTip(grade, length, wear_model, cone_half_angle_deg)` starts sharp: radius = `grade.sharp_tip_radius`.
`wear_model` and `cone_half_angle_deg` are the pencil's (`PencilConfig`).
- `wear(graphite)`, `graphite` the units the tip just deposited (`GraphiteCanvas`: a deposit adds G =
  `wear_coefficient` * F * max(slide, `min_slide`) units):
  - `GRAPHITE_WEAR`: the radius grows by `grade.dull_rate` * G, up to `grade.max_tip_radius`;
  - `ARCHARD_WEAR`: the tip is a cone of half-angle alpha = `cone_half_angle_deg` worn to a round flat face (the
    pencil is vertical). The deposit wears off the volume dV = `grade.archard_rate` * F * s, with F * s =
    G / `grade.wear_coefficient` (N m) the force times the sliding length the deposit counted; the face grows as
    r^3 -> r^3 + 3 tan(alpha) dV / pi, so that after a worn volume V since the last sharpening
    r = (r0^3 + 3 V tan(alpha) / pi)^(1/3), r0 = `grade.sharp_tip_radius`, up to `grade.lead_radius` (the cone
    worn down to the lead);
- `sharpen()`: the radius returns to `sharp_tip_radius` and the pencil loses `grade.sharpen_shortening` of its
  length (`ValueError` when nothing would be left).

`state()` -> `TipState`: a read-only copy (grade name, radius, length) for readers that do not own the tip.

`PencilTip.fixed(config)`: the tip of a pencil config that never wears: a grade made of the config's graphite fields
with `dull_rate` and `archard_rate` 0, `sharp_tip_radius` = `max_tip_radius` = `lead_radius` = `config.tip_radius`
and no shortening, length `config.length`. A scene with this tip and no stations draws exactly as one without tip
state.
"""

import math
from dataclasses import dataclass

from ur3_draw.config.pencil_config import GRAPHITE_WEAR, WEAR_MODELS, PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade

FIXED_GRADE: str = "fixed"  # name of the grade `fixed` builds from a pencil config


@dataclass(frozen=True)
class TipState:
    grade: str
    radius: float  # m
    length: float  # m


class PencilTip:
    def __init__(self, grade: PencilGrade, length: float, wear_model: str, cone_half_angle_deg: float) -> None:
        if length <= grade.sharpen_shortening:
            raise ValueError(f"pencil length {length} m, expected more than one sharpening "
                             f"({grade.sharpen_shortening} m)")
        if wear_model not in WEAR_MODELS:
            raise ValueError(f"wear model {wear_model!r}, expected one of {WEAR_MODELS}")
        if not 0.0 < cone_half_angle_deg < 90.0:
            raise ValueError(f"cone half-angle {cone_half_angle_deg} degrees, expected (0, 90)")
        self.grade = grade
        self.radius = grade.sharp_tip_radius
        self.length = length
        self.wear_model = wear_model
        self._cone_growth = 3.0 * math.tan(math.radians(cone_half_angle_deg)) / math.pi  # r^3 added per volume worn

    @staticmethod
    def fixed(config: PencilConfig) -> "PencilTip":
        grade = PencilGrade(name=FIXED_GRADE, wear_coefficient=config.wear_coefficient,
                            saturation_graphite=config.saturation_graphite, max_darkness=config.max_darkness,
                            graphite_rgb=config.graphite_rgb, sharp_tip_radius=config.tip_radius, dull_rate=0.0,
                            max_tip_radius=config.tip_radius, sharpen_shortening=0.0, archard_rate=0.0,
                            lead_radius=config.tip_radius)
        return PencilTip(grade, config.length, config.wear_model, config.cone_half_angle_deg)

    def state(self) -> TipState:
        return TipState(grade=self.grade.name, radius=self.radius, length=self.length)

    def wear(self, graphite: float) -> None:
        if graphite < 0.0:
            raise ValueError(f"graphite {graphite}, expected >= 0")
        if self.wear_model == GRAPHITE_WEAR:
            self.radius = min(self.grade.max_tip_radius, self.radius + self.grade.dull_rate * graphite)
            return
        # ARCHARD_WEAR, the only other model the constructor admits
        volume = self.grade.archard_rate * graphite / self.grade.wear_coefficient  # m^3
        if volume <= 0.0 or self.radius >= self.grade.lead_radius:
            return
        self.radius = min(self.grade.lead_radius, (self.radius ** 3 + self._cone_growth * volume) ** (1.0 / 3.0))

    def sharpen(self) -> None:
        if self.length - self.grade.sharpen_shortening <= 0.0:
            raise ValueError(f"pencil of {self.length} m cannot lose {self.grade.sharpen_shortening} m")
        self.radius = self.grade.sharp_tip_radius
        self.length -= self.grade.sharpen_shortening
