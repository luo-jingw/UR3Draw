"""Stroke programs: per glyph and stroke an ordered list of keypoints that an agent writes and `ProgramCompiler`
(`ur3_draw/brush_planning/program_compiler.py`) turns into arm rows.

Frame (`ProgramFrame`, `ur3_draw/brush_planning/program_frame.py`): the glyph frame in millimetres. Origin at the em
box's top-left corner, x to the right and y down in the top-down view (`arrays/paper_mask`, `cam_high`, the overlays),
i.e. x_mm = em x * size_mm and y_mm = em y * size_mm; the em box is placed as `GlyphPlacement.centred` on the canvas
centre with side `size_mm` (painter x = top-left x + y_mm / 1000, painter y = top-left y + x_mm / 1000).

`ProgramKeypoint`:
- `x_mm`, `y_mm`: position in the glyph frame; the ink contact or the handle (the stroke's `positions`);
- `depth_mm`: press depth below the paper top, 0 touching, negative in the air above the paper;
- `twist_deg`: handle twist about its own axis, offset from the default yaw (`CanvasConfig.pen_yaw`), counter-clockwise
  in world xy, in [-90, 90];
- `lean_deg`, `azimuth_deg`: handle lean from vertical in [0, 90) and the direction in the UR3 painter xy plane
  towards which the handle's top leans, from painter +x towards +y (in the top-down view painter +x points down and +y
  to the right); lean 0 is the vertical handle of every plan so far;
- `dwell`: rows held at the keypoint after it is reached;
- `step_mm`: the largest move per row on the segment into the keypoint, in xy distance and in depth change, so it
  sets both the travel and the press speed (2 mm per row at 20 Hz is 4 cm/s); None: the keypoint is one row.

`StrokeProgram`: `stroke` (the glyph stroke it writes, 0-based in the glyph's stroke order), `positions`
("contact": the positions are the ink contact of the dragged model and the compiler places the handle through its
contact-path compensation; "handle": the positions are the handle itself), `air` ("auto": the compiler adds the
travel at lift height, the approach and the lift-off around the keypoints; "explicit": the keypoints hold every row,
air rows included) and `keypoints`. A contact stroke has auto air, keypoints at depth >= 0 and a path of nonzero
length. Two options of contact strokes, at their defaults the compiler's rows of before they existed:
- `arc_margin_mm` (>= 0, default 0): the corner arcs swing the handle at the lag plus this margin from the planted
  contact instead of on the lag circle;
- `air_twist_kept` (default False): the touch-down takes the deflection kept from the previous stroke turned by the
  twist change of the air travel before the stroke (the bunch hanging in the air turns with the handle,
  `DraggedFootprintModel.set_yaw` while lifted); False: the kept deflection as the previous stroke left it.

`ProgramMotion`: the program's air moves and contact-stroke landing (lift and approach heights, steps per row, the rows
held at the paper top before a touch-down, the contact strokes' plunge step, corner-arc spacing and threshold).

`GlyphProgram`: `font`, `char`, `size_mm` (em box side), `author` ("export" | "agent"), `note`, `motion`, `strokes`
in writing order.

Numbers. Positions and depths are decimal numbers: they are read from JSON as `Decimal`, kept as `Decimal`, and the
frame transform to painter metres is done in exact decimal arithmetic with one rounding to float64 (`ProgramFrame`), so
a program written from a plan's float rows (`ProgramExporter`) compiles back to the same floats. Decimal operations
use the context `EXACT` (80 significant digits), which does not round program values; JSON text is written without
exponent and trailing zeros. The other values are floats. `ProgramKeypoint.of` builds a keypoint from floats (each
float as its shortest decimal, `repr`).

JSON (`GlyphProgram.save` / `load`, `dumps` / `loads` for the text): an object with the keys of `GlyphProgram`, `motion` an object with the keys of
`ProgramMotion`, each stroke an object with `stroke`, `positions`, `air` and `keypoints`, one keypoint object per line
with all eight keys (`step_mm` null for one row). Every key is required except the stroke options `arc_margin_mm` and
`air_twist_kept`, which are written after `air` only when they differ from their defaults; unknown keys are refused.
"""

import json
from dataclasses import dataclass
from decimal import Context, Decimal
from pathlib import Path

import numpy as np

POSITIONS: tuple[str, str] = ("contact", "handle")
AIRS: tuple[str, str] = ("auto", "explicit")
PROGRAM_AUTHORS: tuple[str, str] = ("export", "agent")
TWIST_BOUND_DEG: float = 90.0  # |twist|; a yaw offset turns wrist_3 only, +-90 deg keeps a 15 cm box reachable
LEAN_BOUND_DEG: float = 90.0  # lean in [0, LEAN_BOUND_DEG)
KEYPOINT_KEYS: tuple[str, ...] = ("x_mm", "y_mm", "depth_mm", "twist_deg", "lean_deg", "azimuth_deg", "dwell",
                                  "step_mm")
STROKE_KEYS: tuple[str, ...] = ("stroke", "positions", "air", "keypoints")
STROKE_OPTION_KEYS: tuple[str, ...] = ("arc_margin_mm", "air_twist_kept")  # optional, written when not default
MOTION_KEYS: tuple[str, ...] = ("lift_height_mm", "approach_height_mm", "travel_step_mm", "approach_step_mm",
                                "rise_step_mm", "touch_dwell", "plunge_step_mm", "arc_step_mm", "arc_threshold_deg")
PROGRAM_KEYS: tuple[str, ...] = ("font", "char", "size_mm", "author", "note", "motion", "strokes")
EXACT: Context = Context(prec=80)  # decimal context of program numbers: no rounding of their values


class ProgramNumbers:
    """Conversion of program numbers between floats, `Decimal` and JSON text."""

    @staticmethod
    def decimal(value: float | int | Decimal) -> Decimal:
        """`value` as a `Decimal`: a float as its shortest decimal (`repr`), an int or `Decimal` unchanged."""
        if isinstance(value, Decimal):
            return value
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return Decimal(int(value))
        return Decimal(repr(float(value)))

    @staticmethod
    def text(value: Decimal | float | int) -> str:
        """JSON number text without exponent and trailing zeros."""
        d = ProgramNumbers.decimal(value)
        if not d.is_finite():
            raise ValueError(f"non-finite number {d}")
        out = format(d.normalize(EXACT), "f")
        return "0" if out in ("-0", "0") else out

    @staticmethod
    def real(value: object, key: str) -> Decimal:
        """A JSON number (`Decimal` or int) of key `key` as a finite `Decimal`."""
        if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
            raise ValueError(f"{key}: {value!r} is not a number")
        d = Decimal(value) if isinstance(value, int) else value
        if not d.is_finite():
            raise ValueError(f"{key}: {value!r} is not finite")
        return d

    @staticmethod
    def count(value: object, key: str) -> int:
        """A JSON integer >= 0 of key `key`."""
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key}: {value!r}, expected an integer >= 0")
        return value


@dataclass(frozen=True)
class ProgramKeypoint:
    x_mm: Decimal  # glyph frame, to the right in the top-down view
    y_mm: Decimal  # glyph frame, down in the top-down view
    depth_mm: Decimal  # below the paper top; 0 touching, < 0 in the air
    twist_deg: float  # handle twist from the default yaw, counter-clockwise in world xy, in [-90, 90]
    lean_deg: float  # handle lean from vertical, in [0, 90)
    azimuth_deg: float  # direction of the lean in the painter xy plane, from painter +x towards +y
    dwell: int  # rows held at the keypoint after it is reached
    step_mm: float | None  # largest xy move or depth change per row on the segment into it; None: one row

    def __post_init__(self) -> None:
        for name in ("x_mm", "y_mm", "depth_mm"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                raise ValueError(f"{name} {value!r}: expected a finite Decimal")
        if not all(np.isfinite(v) for v in (self.twist_deg, self.lean_deg, self.azimuth_deg)):
            raise ValueError(f"non-finite twist, lean or azimuth: {self}")
        if abs(self.twist_deg) > TWIST_BOUND_DEG:
            raise ValueError(f"twist {self.twist_deg} deg outside [-{TWIST_BOUND_DEG}, {TWIST_BOUND_DEG}]")
        if not 0.0 <= self.lean_deg < LEAN_BOUND_DEG:
            raise ValueError(f"lean {self.lean_deg} deg outside [0, {LEAN_BOUND_DEG})")
        if self.dwell < 0:
            raise ValueError(f"dwell {self.dwell}")
        if self.step_mm is not None and not (np.isfinite(self.step_mm) and self.step_mm > 0.0):
            raise ValueError(f"step {self.step_mm} mm, expected > 0 or None")

    @staticmethod
    def of(x_mm: float | Decimal, y_mm: float | Decimal, depth_mm: float | Decimal, twist_deg: float = 0.0,
           lean_deg: float = 0.0, azimuth_deg: float = 0.0, dwell: int = 0,
           step_mm: float | None = None) -> "ProgramKeypoint":
        """A keypoint from floats (each position and depth as its shortest decimal)."""
        return ProgramKeypoint(x_mm=ProgramNumbers.decimal(x_mm), y_mm=ProgramNumbers.decimal(y_mm),
                               depth_mm=ProgramNumbers.decimal(depth_mm), twist_deg=float(twist_deg),
                               lean_deg=float(lean_deg), azimuth_deg=float(azimuth_deg), dwell=int(dwell),
                               step_mm=None if step_mm is None else float(step_mm))

    def moved(self, x_mm: float | Decimal, y_mm: float | Decimal) -> "ProgramKeypoint":
        """The keypoint at another position, its other values kept."""
        return ProgramKeypoint(x_mm=ProgramNumbers.decimal(x_mm), y_mm=ProgramNumbers.decimal(y_mm),
                               depth_mm=self.depth_mm, twist_deg=self.twist_deg, lean_deg=self.lean_deg,
                               azimuth_deg=self.azimuth_deg, dwell=self.dwell, step_mm=self.step_mm)

    def with_values(self, depth_mm: float | Decimal, dwell: int, step_mm: float | None) -> "ProgramKeypoint":
        """The keypoint at its position with another depth, dwell and step, its pose kept."""
        return ProgramKeypoint(x_mm=self.x_mm, y_mm=self.y_mm, depth_mm=ProgramNumbers.decimal(depth_mm),
                               twist_deg=self.twist_deg, lean_deg=self.lean_deg, azimuth_deg=self.azimuth_deg,
                               dwell=int(dwell), step_mm=None if step_mm is None else float(step_mm))

    def xy_mm(self) -> np.ndarray:
        """(2,) float glyph-frame mm (for geometry; the compiler converts the decimals exactly)."""
        return np.array([float(self.x_mm), float(self.y_mm)])

    def to_text(self) -> str:
        step = "null" if self.step_mm is None else ProgramNumbers.text(self.step_mm)
        values = (f"\"x_mm\": {ProgramNumbers.text(self.x_mm)}", f"\"y_mm\": {ProgramNumbers.text(self.y_mm)}",
                  f"\"depth_mm\": {ProgramNumbers.text(self.depth_mm)}",
                  f"\"twist_deg\": {ProgramNumbers.text(self.twist_deg)}",
                  f"\"lean_deg\": {ProgramNumbers.text(self.lean_deg)}",
                  f"\"azimuth_deg\": {ProgramNumbers.text(self.azimuth_deg)}", f"\"dwell\": {self.dwell}",
                  f"\"step_mm\": {step}")
        return "{" + ", ".join(values) + "}"

    @staticmethod
    def from_record(record: object) -> "ProgramKeypoint":
        if not isinstance(record, dict) or set(record) != set(KEYPOINT_KEYS):
            raise ValueError(f"keypoint {record!r}: expected the keys {KEYPOINT_KEYS}")
        step = record["step_mm"]
        return ProgramKeypoint(
            x_mm=ProgramNumbers.real(record["x_mm"], "x_mm"), y_mm=ProgramNumbers.real(record["y_mm"], "y_mm"),
            depth_mm=ProgramNumbers.real(record["depth_mm"], "depth_mm"),
            twist_deg=float(ProgramNumbers.real(record["twist_deg"], "twist_deg")),
            lean_deg=float(ProgramNumbers.real(record["lean_deg"], "lean_deg")),
            azimuth_deg=float(ProgramNumbers.real(record["azimuth_deg"], "azimuth_deg")),
            dwell=ProgramNumbers.count(record["dwell"], "dwell"),
            step_mm=None if step is None else float(ProgramNumbers.real(step, "step_mm")))


@dataclass(frozen=True)
class StrokeProgram:
    stroke: int  # glyph stroke written, 0-based in the glyph's stroke order
    positions: str  # "contact" | "handle"
    air: str  # "auto" | "explicit"
    keypoints: tuple[ProgramKeypoint, ...]
    arc_margin_mm: float = 0.0  # contact strokes: corner arcs at the lag plus this margin from the contact
    air_twist_kept: bool = False  # contact strokes: the kept deflection turns with the air travel's twist change

    def __post_init__(self) -> None:
        if self.stroke < 0:
            raise ValueError(f"stroke index {self.stroke}")
        if not (np.isfinite(self.arc_margin_mm) and self.arc_margin_mm >= 0.0):
            raise ValueError(f"stroke {self.stroke}: arc margin {self.arc_margin_mm} mm, expected >= 0")
        if not isinstance(self.air_twist_kept, bool):
            raise ValueError(f"stroke {self.stroke}: air_twist_kept {self.air_twist_kept!r}, expected a bool")
        if self.positions != "contact" and (self.arc_margin_mm != 0.0 or self.air_twist_kept):
            raise ValueError(f"stroke {self.stroke}: arc_margin_mm and air_twist_kept are options of contact strokes")
        if self.positions not in POSITIONS:
            raise ValueError(f"positions {self.positions!r}, expected one of {POSITIONS}")
        if self.air not in AIRS:
            raise ValueError(f"air {self.air!r}, expected one of {AIRS}")
        if not self.keypoints:
            raise ValueError(f"stroke {self.stroke}: no keypoints")
        if self.positions == "contact":
            if self.air != "auto":
                raise ValueError(f"stroke {self.stroke}: a contact stroke has auto air")
            if any(k.depth_mm < 0 for k in self.keypoints):
                raise ValueError(f"stroke {self.stroke}: contact keypoints lie at depth >= 0 (air moves are auto)")
            xy = np.array([k.xy_mm() for k in self.keypoints])
            if len(xy) < 2 or not np.any(np.linalg.norm(xy - xy[0], axis=1) > 0.0):
                raise ValueError(f"stroke {self.stroke}: a contact stroke needs a path of nonzero length "
                                 "(write a dot in handle positions)")

    def to_text(self) -> str:
        options = ""
        if self.arc_margin_mm != 0.0:
            options += f"\"arc_margin_mm\": {ProgramNumbers.text(self.arc_margin_mm)}, "
        if self.air_twist_kept:
            options += "\"air_twist_kept\": true, "
        lines = [f"  {{\"stroke\": {self.stroke}, \"positions\": {json.dumps(self.positions)}, "
                 f"\"air\": {json.dumps(self.air)}, {options}\"keypoints\": ["]
        lines.append(",\n".join(f"   {k.to_text()}" for k in self.keypoints))
        lines.append("  ]}")
        return "\n".join(lines)

    @staticmethod
    def from_record(record: object) -> "StrokeProgram":
        if (not isinstance(record, dict) or not set(STROKE_KEYS) <= set(record)
                or not set(record) <= set(STROKE_KEYS) | set(STROKE_OPTION_KEYS)):
            raise ValueError(f"stroke {record!r}: expected the keys {STROKE_KEYS} and optionally {STROKE_OPTION_KEYS}")
        keypoints = record["keypoints"]
        if not isinstance(keypoints, list):
            raise ValueError("keypoints: expected a list")
        positions, air = record["positions"], record["air"]
        if not isinstance(positions, str) or not isinstance(air, str):
            raise ValueError(f"positions {positions!r} and air {air!r}: expected strings")
        twist_kept = record.get("air_twist_kept", False)
        if not isinstance(twist_kept, bool):
            raise ValueError(f"air_twist_kept {twist_kept!r}: expected true or false")
        margin = record.get("arc_margin_mm", 0)
        return StrokeProgram(stroke=ProgramNumbers.count(record["stroke"], "stroke"), positions=positions, air=air,
                             keypoints=tuple(ProgramKeypoint.from_record(k) for k in keypoints),
                             arc_margin_mm=float(ProgramNumbers.real(margin, "arc_margin_mm")),
                             air_twist_kept=twist_kept)


@dataclass(frozen=True)
class ProgramMotion:
    lift_height_mm: float  # above the paper top while travelling between strokes
    approach_height_mm: float  # above the paper top where the slow approach starts
    travel_step_mm: float  # per row above the approach height
    approach_step_mm: float  # per row from the approach height down to the paper top
    rise_step_mm: float  # per row from the last keypoint up to the approach height (and a contact stroke's rise)
    touch_dwell: int  # rows held at the end of the approach, before the first keypoint
    plunge_step_mm: float  # contact strokes: touch-down depth and plunge per row to the first keypoint's depth
    arc_step_mm: float  # contact strokes: largest handle move per row of a corner arc
    arc_threshold_deg: float  # contact strokes: turn above which the handle swings an arc about the contact

    def __post_init__(self) -> None:
        steps = (self.lift_height_mm, self.approach_height_mm, self.travel_step_mm, self.approach_step_mm,
                 self.rise_step_mm, self.plunge_step_mm, self.arc_step_mm)
        if not all(np.isfinite(v) and v > 0.0 for v in steps):
            raise ValueError(f"heights and steps must be positive: {self}")
        if self.approach_height_mm > self.lift_height_mm:
            raise ValueError(f"approach height above the lift height: {self}")
        if self.touch_dwell < 0 or not 0.0 <= self.arc_threshold_deg < 180.0:
            raise ValueError(f"touch_dwell >= 0 and arc threshold in [0, 180) required: {self}")

    def to_text(self) -> str:
        values = [f"\"{k}\": {getattr(self, k) if k == 'touch_dwell' else ProgramNumbers.text(getattr(self, k))}"
                  for k in MOTION_KEYS]
        return "{" + ", ".join(values) + "}"

    @staticmethod
    def from_record(record: object) -> "ProgramMotion":
        if not isinstance(record, dict) or set(record) != set(MOTION_KEYS):
            raise ValueError(f"motion {record!r}: expected the keys {MOTION_KEYS}")
        values = {k: float(ProgramNumbers.real(record[k], k)) for k in MOTION_KEYS if k != "touch_dwell"}
        return ProgramMotion(touch_dwell=ProgramNumbers.count(record["touch_dwell"], "touch_dwell"), **values)


@dataclass(frozen=True)
class GlyphProgram:
    font: str
    char: str
    size_mm: Decimal  # em box side
    author: str  # "export" | "agent"
    note: str
    motion: ProgramMotion
    strokes: tuple[StrokeProgram, ...]  # in writing order

    def __post_init__(self) -> None:
        if not isinstance(self.size_mm, Decimal) or not self.size_mm.is_finite() or self.size_mm <= 0:
            raise ValueError(f"size {self.size_mm!r} mm: expected a positive Decimal")
        if self.author not in PROGRAM_AUTHORS:
            raise ValueError(f"author {self.author!r}, expected one of {PROGRAM_AUTHORS}")
        if not self.strokes:
            raise ValueError("a program has at least one stroke")

    def check_glyph(self, font: str, char: str, stroke_count: int) -> None:
        """Raises `ValueError` unless the program is of this glyph and every stroke index lies in it."""
        if (self.font, self.char) != (font, char):
            raise ValueError(f"program of {self.font} {self.char}, glyph {font} {char}")
        beyond = [s.stroke for s in self.strokes if s.stroke >= stroke_count]
        if beyond:
            raise ValueError(f"strokes {beyond} beyond the glyph's {stroke_count} strokes")

    def with_strokes(self, strokes: tuple[StrokeProgram, ...], author: str, note: str) -> "GlyphProgram":
        """The program with other strokes, author and note."""
        return GlyphProgram(font=self.font, char=self.char, size_mm=self.size_mm, author=author, note=note,
                            motion=self.motion, strokes=strokes)

    def save(self, path: Path) -> None:
        path.write_text(self.dumps(), encoding="utf-8")

    def dumps(self) -> str:
        """The JSON text of `save`."""
        head = [f" \"font\": {json.dumps(self.font)},", f" \"char\": {json.dumps(self.char, ensure_ascii=False)},",
                f" \"size_mm\": {ProgramNumbers.text(self.size_mm)},", f" \"author\": {json.dumps(self.author)},",
                f" \"note\": {json.dumps(self.note, ensure_ascii=False)},",
                f" \"motion\": {self.motion.to_text()},", " \"strokes\": ["]
        body = ",\n".join(s.to_text() for s in self.strokes)
        return "{\n" + "\n".join(head) + "\n" + body + "\n ]\n}\n"

    @staticmethod
    def load(path: Path) -> "GlyphProgram":
        return GlyphProgram.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def loads(text: str) -> "GlyphProgram":
        record = json.loads(text, parse_float=Decimal)
        if not isinstance(record, dict) or set(record) != set(PROGRAM_KEYS):
            raise ValueError(f"program: expected the keys {PROGRAM_KEYS}")
        strokes = record["strokes"]
        if not isinstance(strokes, list):
            raise ValueError("strokes: expected a list")
        for key in ("font", "char", "author", "note"):
            if not isinstance(record[key], str):
                raise ValueError(f"{key}: expected a string")
        return GlyphProgram(font=record["font"], char=record["char"],
                            size_mm=ProgramNumbers.real(record["size_mm"], "size_mm"), author=record["author"],
                            note=record["note"], motion=ProgramMotion.from_record(record["motion"]),
                            strokes=tuple(StrokeProgram.from_record(s) for s in strokes))
