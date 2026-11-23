"""Station visits between sketch strokes: sharpening the held pencil or exchanging it at the tray.

`ToolEvent(after_stroke, kind, touch, dwell_rows, grade)`: after stroke `after_stroke` of a `SketchStrokes` (-1:
before the first stroke) the tip goes to `touch` (painter m: a station's touch point at its top) and stays there for
`dwell_rows` rows, so that the pencil ink acts (`PencilInk`: the sharpening area sharpens the held pencil, a tray
slot exchanges it with the pencil lying there). `kind` is `SHARPEN` or `EXCHANGE`; `grade` is the grade taken at an
exchange (None for a sharpening). The row builder turns an event into rows (`GlideTargetBuilder`); whether the ink
acts is decided by the ink from the tip's position, not by the event.
"""

from dataclasses import dataclass

SHARPEN: str = "sharpen"
EXCHANGE: str = "exchange"


@dataclass(frozen=True)
class ToolEvent:
    after_stroke: int
    kind: str
    touch: tuple[float, float, float]  # painter m
    dwell_rows: int
    grade: str | None

    def __post_init__(self) -> None:
        if self.kind not in (SHARPEN, EXCHANGE):
            raise ValueError(f"tool event kind {self.kind!r}, expected {SHARPEN!r} or {EXCHANGE!r}")
        if self.after_stroke < -1 or self.dwell_rows < 1:
            raise ValueError("after_stroke >= -1 and dwell_rows >= 1 required")
        if (self.kind == EXCHANGE) != (self.grade is not None):
            raise ValueError("an exchange names its grade; a sharpening does not")
