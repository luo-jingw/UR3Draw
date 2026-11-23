"""Per-stroke adjustments of a glyph's brush plan and their JSON record.

A `StrokeAdjustment` edits one stroke's samples (`StrokeSamples`, UR3 painter frame) before the press planner inverts
their widths, and may override the entry and exit kinds of the stroke-end analysis. `GlyphAdjustment` holds the
adjustments of one glyph and one refinement round; an agent or `AutoCorrection` (`draw_metrics/glyph_diagnostics.py`)
writes it, `GlyphPlanner.plan` passes it to `BrushTargetBuilder.build`, which applies the adjustment of each stroke by
the stroke's index in the glyph's stroke order (`apply`, `ends`).

Stations: K >= 1 values per stroke, at the arc-length fractions j / (K - 1) (j = 0 at the head, K - 1 at the tail; one
value applies to the whole stroke) of the samples the adjustment is applied to; between stations the values are
linear in arc length.

`StrokeAdjustment.apply(samples, spacing)`:
1. Normal offset: each sample moves by its interpolated offset along the unit normal n = (-t_y, t_x) of the samples'
   tangent t (central differences along the samples, one-sided at the ends). In the top-down view (`arrays/paper_mask`,
   view right = painter +y, view down = painter +x) n points to the left of the writing direction: up for a stroke
   written left to right, right for one written top to bottom. With every offset 0 the samples do not move.
2. Width scale: each half-width is multiplied by its interpolated scale.
3. Head and tail extension (m = mm / 1000): the samples are taken as a polyline from arc length -head to L + tail (L
   its length), continued straight along the end segments beyond the ends (half-width of the end sample there) and
   cut short inside for negative values, and resampled at N = max(2, ceil(length / spacing) + 1) points evenly
   spaced in arc length, as `StrokeProfiler.resample`. With both 0 the samples are not resampled.
`ends(stroke_ends)` replaces the analyser's entry and exit kinds by the adjustment's where those are not None; they
take effect with the stroke-end technique (technique "ends") only.

Bounds (`ValueError` outside them): width scale in [0.5, 1.5], |normal offset| <= 3 mm, head and tail extension in
[-3, 3] mm, offsets and scales with the same number of stations (>= 1). A neutral adjustment (offsets 0, scales 1,
extensions 0, no kind override) leaves the samples and the stroke ends unchanged, so a record of neutral adjustments or
one without strokes plans exactly as no record.

JSON record (`GlyphAdjustment.save` / `load`): an object with `font`, `char`, `round`, `author` ("agent" | "auto"),
`note` and `strokes`, a list of objects with `stroke`, `normal_offset_mm`, `width_scale`, `head_extend_mm`,
`tail_extend_mm`, `entry` ("exposed" | "hidden" | null) and `exit` ("tapered" | "returning" | null). A stroke absent
from `strokes` is not adjusted.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ur3_draw.brush_planning.stroke_ends import EntryKind, ExitKind, StrokeEnds
from ur3_draw.brush_planning.stroke_profile import StrokeSamples

WIDTH_SCALE_BOUNDS: tuple[float, float] = (0.5, 1.5)
OFFSET_BOUND_MM: float = 3.0
EXTEND_BOUNDS_MM: tuple[float, float] = (-3.0, 3.0)
AUTHORS: tuple[str, str] = ("agent", "auto")
DEFAULT_STATIONS: int = 5  # stations of the records that `refine_glyphs.py` writes, and of `GlyphDiagnostics`
MM: float = 1e-3  # m per mm
RECORD_KEYS: frozenset[str] = frozenset({"font", "char", "round", "author", "note", "strokes"})
STROKE_KEYS: frozenset[str] = frozenset({"stroke", "normal_offset_mm", "width_scale", "head_extend_mm",
                                         "tail_extend_mm", "entry", "exit"})


@dataclass(frozen=True)
class StrokeAdjustment:
    stroke: int  # index in the glyph's stroke order
    normal_offset_mm: tuple[float, ...]  # at the stations, + to the left of the writing direction
    width_scale: tuple[float, ...]  # at the stations, multiplies the target half-width, in [0.5, 1.5]
    head_extend_mm: float  # in [-3, 3]; + continues the stroke beyond its head, - cuts it short
    tail_extend_mm: float  # in [-3, 3]; + continues the stroke beyond its tail, - cuts it short
    entry: EntryKind | None  # technique of the head; None keeps the analyser's kind
    exit: ExitKind | None  # technique of the tail; None keeps the analyser's kind

    def __post_init__(self) -> None:
        if self.stroke < 0:
            raise ValueError(f"stroke index {self.stroke}")
        if len(self.normal_offset_mm) < 1 or len(self.normal_offset_mm) != len(self.width_scale):
            raise ValueError(f"stroke {self.stroke}: {len(self.normal_offset_mm)} offsets and "
                             f"{len(self.width_scale)} width scales, expected the same number >= 1")
        values = (*self.normal_offset_mm, *self.width_scale, self.head_extend_mm, self.tail_extend_mm)
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"stroke {self.stroke}: non-finite value")
        low, high = WIDTH_SCALE_BOUNDS
        if any(not low <= s <= high for s in self.width_scale):
            raise ValueError(f"stroke {self.stroke}: width scale {self.width_scale} outside [{low}, {high}]")
        if any(abs(o) > OFFSET_BOUND_MM for o in self.normal_offset_mm):
            raise ValueError(f"stroke {self.stroke}: normal offset {self.normal_offset_mm} outside "
                             f"[-{OFFSET_BOUND_MM}, {OFFSET_BOUND_MM}] mm")
        low, high = EXTEND_BOUNDS_MM
        for name, value in (("head", self.head_extend_mm), ("tail", self.tail_extend_mm)):
            if not low <= value <= high:
                raise ValueError(f"stroke {self.stroke}: {name} extension {value} mm outside [{low}, {high}]")

    @staticmethod
    def neutral(stroke: int, stations: int) -> "StrokeAdjustment":
        return StrokeAdjustment(stroke=stroke, normal_offset_mm=(0.0,) * stations, width_scale=(1.0,) * stations,
                                head_extend_mm=0.0, tail_extend_mm=0.0, entry=None, exit=None)

    def apply(self, samples: StrokeSamples, spacing: float) -> StrokeSamples:
        """The adjusted samples (module docstring, steps 1-3); `spacing`: m, largest sample spacing."""
        xy = np.asarray(samples.xy, dtype=float)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        fraction = arc / arc[-1] if arc[-1] > 0.0 else np.zeros(len(arc))
        stations = np.linspace(0.0, 1.0, len(self.width_scale))
        offset = MM * np.interp(fraction, stations, np.asarray(self.normal_offset_mm, dtype=float))
        scale = np.interp(fraction, stations, np.asarray(self.width_scale, dtype=float))
        if np.any(offset != 0.0):
            xy = xy + offset[:, None] * StrokeAdjustment.normals(xy)
        half_width = np.asarray(samples.half_width, dtype=float) * scale
        if self.head_extend_mm == 0.0 and self.tail_extend_mm == 0.0:
            return StrokeSamples(xy=xy, half_width=half_width)
        return self._extended(xy, half_width, spacing)

    def _extended(self, xy: np.ndarray, half_width: np.ndarray, spacing: float) -> StrokeSamples:
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        length = float(arc[-1])
        if length <= 0.0:
            raise ValueError(f"stroke {self.stroke}: cannot extend a stroke of zero length")
        start, stop = -MM * self.head_extend_mm, length + MM * self.tail_extend_mm
        if stop - start <= 0.0:
            raise ValueError(f"stroke {self.stroke}: head {self.head_extend_mm} mm and tail {self.tail_extend_mm} mm "
                             f"cut the whole stroke of {length * 1e3:.2f} mm")
        n = max(2, int(np.ceil((stop - start) / spacing - 1e-9)) + 1)
        s = np.linspace(start, stop, n)
        head_dir = StrokeAdjustment._unit(xy[0] - xy[1])
        tail_dir = StrokeAdjustment._unit(xy[-1] - xy[-2])
        out = np.stack([np.interp(s, arc, xy[:, 0]), np.interp(s, arc, xy[:, 1])], axis=1)
        before, after = s < 0.0, s > length
        out[before] = xy[0] + (-s[before])[:, None] * head_dir
        out[after] = xy[-1] + (s[after] - length)[:, None] * tail_dir
        return StrokeSamples(xy=out, half_width=np.interp(s, arc, half_width))

    @staticmethod
    def normals(xy: np.ndarray) -> np.ndarray:
        """(N, 2) unit normals (-t_y, t_x) of the (N, 2) polyline's central-difference tangents t."""
        tangent = np.gradient(np.asarray(xy, dtype=float), axis=0)
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        if np.any(norm <= 0.0):
            raise ValueError("polyline with coincident samples has no normal")
        tangent = tangent / norm
        return np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        length = float(np.linalg.norm(v))
        if length <= 0.0:
            raise ValueError("coincident end samples have no direction")
        return v / length

    def to_record(self) -> dict[str, object]:
        return dict(stroke=self.stroke, normal_offset_mm=list(self.normal_offset_mm),
                    width_scale=list(self.width_scale), head_extend_mm=self.head_extend_mm,
                    tail_extend_mm=self.tail_extend_mm, entry=None if self.entry is None else self.entry.value,
                    exit=None if self.exit is None else self.exit.value)

    @staticmethod
    def from_record(record: dict[str, object]) -> "StrokeAdjustment":
        if set(record) != STROKE_KEYS:
            raise ValueError(f"stroke record keys {sorted(record)}, expected {sorted(STROKE_KEYS)}")
        entry, exit_kind = record["entry"], record["exit"]
        return StrokeAdjustment(
            stroke=StrokeAdjustment._int(record["stroke"]),
            normal_offset_mm=StrokeAdjustment._floats(record["normal_offset_mm"]),
            width_scale=StrokeAdjustment._floats(record["width_scale"]),
            head_extend_mm=StrokeAdjustment._float(record["head_extend_mm"]),
            tail_extend_mm=StrokeAdjustment._float(record["tail_extend_mm"]),
            entry=None if entry is None else EntryKind(entry), exit=None if exit_kind is None else ExitKind(exit_kind))

    @staticmethod
    def _int(value: object) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{value!r} is not an integer")
        return value

    @staticmethod
    def _float(value: object) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{value!r} is not a number")
        return float(value)

    @staticmethod
    def _floats(value: object) -> tuple[float, ...]:
        if not isinstance(value, list):
            raise ValueError(f"{value!r} is not a list")
        return tuple(StrokeAdjustment._float(v) for v in value)


@dataclass(frozen=True)
class GlyphAdjustment:
    font: str  # source id of the glyph
    char: str
    round: int  # refinement round whose plan this record gives
    author: str  # "agent" | "auto"
    strokes: tuple[StrokeAdjustment, ...]  # at most one per stroke index
    note: str

    def __post_init__(self) -> None:
        if self.author not in AUTHORS:
            raise ValueError(f"author {self.author!r}, expected one of {AUTHORS}")
        if self.round < 0:
            raise ValueError(f"round {self.round}")
        indices = [s.stroke for s in self.strokes]
        if len(set(indices)) != len(indices):
            raise ValueError(f"repeated stroke indices {indices}")

    @staticmethod
    def neutral(font: str, char: str, round_: int, author: str, stroke_count: int,
                stations: int) -> "GlyphAdjustment":
        """A record that adjusts nothing, with a neutral adjustment for every stroke."""
        return GlyphAdjustment(font=font, char=char, round=round_, author=author,
                               strokes=tuple(StrokeAdjustment.neutral(k, stations) for k in range(stroke_count)),
                               note="")

    def stroke(self, index: int) -> StrokeAdjustment | None:
        """The adjustment of stroke `index`, None when the record has none."""
        for adjustment in self.strokes:
            if adjustment.stroke == index:
                return adjustment
        return None

    def apply(self, stroke: int, samples: StrokeSamples, spacing: float) -> StrokeSamples:
        adjustment = self.stroke(stroke)
        return samples if adjustment is None else adjustment.apply(samples, spacing)

    def ends(self, stroke: int, stroke_ends: StrokeEnds) -> StrokeEnds:
        """`stroke_ends` with the entry and exit kinds of the record's adjustment of `stroke` where they are set."""
        adjustment = self.stroke(stroke)
        if adjustment is None or (adjustment.entry is None and adjustment.exit is None):
            return stroke_ends
        return replace(stroke_ends, entry=stroke_ends.entry if adjustment.entry is None else adjustment.entry,
                       exit=stroke_ends.exit if adjustment.exit is None else adjustment.exit)

    def check_glyph(self, font: str, char: str, stroke_count: int) -> None:
        """Raises `ValueError` unless the record belongs to the glyph and its stroke indices exist."""
        if (self.font, self.char) != (font, char):
            raise ValueError(f"record of {self.font}:{self.char}, glyph {font}:{char}")
        for adjustment in self.strokes:
            if adjustment.stroke >= stroke_count:
                raise ValueError(f"stroke {adjustment.stroke} of a glyph with {stroke_count} strokes")

    def save(self, path: Path) -> None:
        """The JSON record, one line per stroke adjustment."""
        head = dict(font=self.font, char=self.char, round=self.round, author=self.author, note=self.note)
        lines = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in head.items()]
        strokes = ",\n".join(f"  {json.dumps(s.to_record(), ensure_ascii=False)}" for s in self.strokes)
        text = "{\n" + "\n".join(lines) + "\n \"strokes\": [\n" + strokes + ("\n" if strokes else "") + " ]\n}\n"
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "GlyphAdjustment":
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ValueError(f"{path}: record keys {sorted(record) if isinstance(record, dict) else record!r}, "
                             f"expected {sorted(RECORD_KEYS)}")
        strokes = record["strokes"]
        if not isinstance(strokes, list) or not all(isinstance(s, dict) for s in strokes):
            raise ValueError(f"{path}: strokes is not a list of objects")
        for key in ("font", "char", "author", "note"):
            if not isinstance(record[key], str):
                raise ValueError(f"{path}: {key} is not a string")
        return GlyphAdjustment(font=record["font"], char=record["char"],
                               round=StrokeAdjustment._int(record["round"]), author=record["author"],
                               strokes=tuple(StrokeAdjustment.from_record(s) for s in strokes), note=record["note"])
