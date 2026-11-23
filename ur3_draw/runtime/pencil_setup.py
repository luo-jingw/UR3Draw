"""What the pencil ink starts with: the held pencil's grade, whether tips wear, and the stations beside the paper.

`PencilSetup(held, wear, stations, grades)` is immutable; each `PencilInk` builds its own tip state from it:
- `held_tip(config)`: the held pencil's `PencilTip`: of the grade `held` (`grades[held]`, length `config.length`), or
  `PencilTip.fixed(config)` when `held` is None;
- `tray_tips(config)`: one `PencilTip` (length `config.length`) or None per tray slot of `stations` (empty without
  stations);
- `wear`: True lets the tips dull with the graphite they deposit (`PencilTip.wear`); False keeps every radius;
- `stations`: the tray and the sharpening area (`StationLayout`), or None.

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
        return PencilTip(self.grades[self.held], config.length)

    def tray_tips(self, config: PencilConfig) -> tuple[PencilTip | None, ...]:
        if self.stations is None:
            return ()
        return tuple(None if s.grade is None else PencilTip(self.grades[s.grade], config.length)
                     for s in self.stations.slots)
