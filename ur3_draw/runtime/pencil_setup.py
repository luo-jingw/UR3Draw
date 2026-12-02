"""What the pencil ink starts with: the held pencil's grade, whether tips wear, and the stations beside the paper.

`PencilSetup(held, wear, stations, grades)` is immutable; each `PencilInk` builds its own tip state from it:
- `held_tip(config)`: the held pencil's `PencilTip`: of the grade `held` (`grades[held]`, length `config.length`, the
  config's `wear_model` and `cone_half_angle_deg`), or `PencilTip.fixed(config)` when `held` is None;
- `tray_tips(config)`: one `PencilTip` (as the held one) or None per tray slot of `stations` (empty without
  stations);
- `wear`: True lets the tips dull with the graphite they deposit (`PencilTip.wear`, by the config's `wear_model`);
  False keeps every radius;
- `stations`: the tray and the sharpening area (`StationLayout`), or None;
- `length_known`: True (the default) moves the tool-tip site with the held pencil's length, so IK places the pencil
  as it is after a sharpening or an exchange; False keeps the site at the configured length, and the pencil's real
  tip lies the shortening above it (`PencilInk.physical_tip`): the controller does not know the length.

`PencilSetup.plain()`: today's pencil: the config's own fixed tip, no wear, no stations; a pencil ink with it draws
exactly as before tip state existed.
"""

from dataclasses import dataclass, field

from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade
from ur3_draw.config.station_config import StationLayout
from ur3_draw.pencil.pencil_tip import PencilTip


@dataclass(frozen=True)
class PencilSetup:
    held: str | None
    wear: bool
    stations: StationLayout | None
    grades: dict[str, PencilGrade] = field(default_factory=dict)
    length_known: bool = True

    def __post_init__(self) -> None:
        if self.held is not None and self.held not in self.grades:
            raise ValueError(f"held grade {self.held!r} not among {sorted(self.grades)}")
        if self.stations is not None:
            missing = {s.grade for s in self.stations.slots if s.grade is not None} - set(self.grades)
            if missing:
                raise ValueError(f"tray grades {sorted(missing)} not among {sorted(self.grades)}")

    @staticmethod
    def plain() -> "PencilSetup":
        return PencilSetup(held=None, wear=False, stations=None)

    def held_tip(self, config: PencilConfig) -> PencilTip:
        if self.held is None:
            return PencilTip.fixed(config)
        return PencilTip(self.grades[self.held], config.length, config.wear_model, config.cone_half_angle_deg)

    def tray_tips(self, config: PencilConfig) -> tuple[PencilTip | None, ...]:
        if self.stations is None:
            return ()
        return tuple(None if s.grade is None else PencilTip(self.grades[s.grade], config.length, config.wear_model,
                                                            config.cone_half_angle_deg)
                     for s in self.stations.slots)
