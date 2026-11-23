"""State of one pencil's tip: its grade, the radius of its graphite contact disc and the pencil's length.

`PencilTip(grade, length)` starts sharp: radius = `grade.sharp_tip_radius`.
- `wear(graphite)`: the radius grows by `grade.dull_rate` per graphite unit the tip deposits (units of
  `GraphiteCanvas`: a deposit adds `wear_coefficient` * F * slide), up to `grade.max_tip_radius`;
- `sharpen()`: the radius returns to `sharp_tip_radius` and the pencil loses `grade.sharpen_shortening` of its
  length (`ValueError` when nothing would be left).

`state()` -> `TipState`: a read-only copy (grade name, radius, length) for readers that do not own the tip.

`PencilTip.fixed(config)`: the tip of a pencil config that never wears: a grade made of the config's graphite fields
with `dull_rate` 0, `sharp_tip_radius` = `max_tip_radius` = `config.tip_radius` and no shortening, length
`config.length`. A scene with this tip and no stations draws exactly as one without tip state.
"""

from dataclasses import dataclass

from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade

FIXED_GRADE: str = "fixed"  # name of the grade `fixed` builds from a pencil config


@dataclass(frozen=True)
class TipState:
    grade: str
    radius: float  # m
    length: float  # m


class PencilTip:
    def __init__(self, grade: PencilGrade, length: float) -> None:
        if length <= grade.sharpen_shortening:
            raise ValueError(f"pencil length {length} m, expected more than one sharpening "
                             f"({grade.sharpen_shortening} m)")
        self.grade = grade
        self.radius = grade.sharp_tip_radius
        self.length = length

    @staticmethod
    def fixed(config: PencilConfig) -> "PencilTip":
        grade = PencilGrade(name=FIXED_GRADE, wear_coefficient=config.wear_coefficient,
                            saturation_graphite=config.saturation_graphite, max_darkness=config.max_darkness,
                            graphite_rgb=config.graphite_rgb, sharp_tip_radius=config.tip_radius, dull_rate=0.0,
                            max_tip_radius=config.tip_radius, sharpen_shortening=0.0)
        return PencilTip(grade, config.length)

    def state(self) -> TipState:
        return TipState(grade=self.grade.name, radius=self.radius, length=self.length)

    def wear(self, graphite: float) -> None:
        if graphite < 0.0:
            raise ValueError(f"graphite {graphite}, expected >= 0")
        self.radius = min(self.grade.max_tip_radius, self.radius + self.grade.dull_rate * graphite)

    def sharpen(self) -> None:
        if self.length - self.grade.sharpen_shortening <= 0.0:
            raise ValueError(f"pencil of {self.length} m cannot lose {self.grade.sharpen_shortening} m")
        self.radius = self.grade.sharp_tip_radius
        self.length -= self.grade.sharpen_shortening
