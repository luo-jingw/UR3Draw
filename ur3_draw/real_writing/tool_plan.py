"""One glyph's canvas rows as a tool-tip path in the real workcell's world, for an arm outside this simulation.

The rows (T, 6, canvas mm: x, y, depth, twist, lean x, lean y; `GlyphRows`/`GlyphWriter` output, 70 mm em in a 100 mm
canvas) are placed as `GlyphFrame` places them on the sheet: canvas x along world +y, canvas y along world +x, so the
glyph stands upright for a reader at the table's far side (the top camera's side). `RealPlacement` puts the canvas's
centre at a world point on the table, turned by `turn` about world z, on a paper whose top is at `paper_top`.

The path is the brush tip site's pose (`ToolOrientation`: site z along the tool from handle to tip, site y the twist
reference) at every row, cut into segments a robot executes one at a time and an operator can confirm one at a time:
- `approach`: straight down from `HOVER` above the first row to it;
- `stroke k`: from the last row at the rows' air height before the k-th pressed run to the first one after it (the
  descent, the pressed rows, the lift);
- `air k`: the rows between stroke k and stroke k + 1 (moves and twist resets in the air);
- `retreat`: straight up `HOVER` from the last row.
Consecutive segments share their end and start. Each sample carries its duration from the previous sample: `row_seconds`
for the rows (the simulation's stretch 2 at 20 Hz is 0.1 s), `HOVER_SPEED` for the approach and the retreat.

`depth_scale` multiplies the pressed depths (positive), so a real brush that presses deeper or shallower for the same
width can be matched without touching the rows; depths are then clipped to `max_depth_mm`. `scale` shrinks or grows the
glyph in the paper's plane about the canvas centre (a smaller cell on the paper). `twist_limit` clips the twist (the
turns in the air between strokes make most of it): a real arm's wrist turns within its cables' range. `twist_centre`
instead shifts each stroke's twist by its own mid value (`centred_twist`): each stroke turns symmetrically about twist 0
(the pen yaw), keeping its turns within the stroke and dropping its absolute twist (a round brush). `vertical` drops the rows'
twist and lean (a brush held upright in a holder): the rows' lean changes by up to 0.09 rad from one row to the next,
which an arm follows only with fast wrist motion."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM
from ur3_draw.brush_learning.pose6 import DEPTH, TWIST
from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.runtime.paper_sheet import SheetPose

CANVAS_MM: float = 100.0
HOVER: float = 0.03  # m above the first and the last row
HOVER_SAMPLES: int = 10
HOVER_SPEED: float = 0.1  # m/s (the arm times it down to its caps)
AIR_TOL_MM: float = 0.01  # a row at the air height within this


@dataclass(frozen=True)
class RealPlacement:
    centre_xy: tuple[float, float]  # m, world: where the canvas's centre lies
    paper_top: float  # m, world z of the paper's top
    pen_yaw: float  # rad, the tool's twist reference: site y along (cos, sin) at twist 0
    turn: float = 0.0  # rad, the glyph turned about world z around its centre
    depth_scale: float = 1.0
    max_depth_mm: float = 8.0
    vertical: bool = True
    scale: float = 1.0  # the glyph's size against the rows' (x, y about the canvas centre; depths are `depth_scale`'s)
    twist_limit: float = float("inf")  # rad: the rows' twist clipped to ± this (the arm's wrist 3 range, its cables)
    twist_centre: bool = False  # each stroke's twist shifted by its own mid value (it turns from −span/2 to +span/2)
    lean_scale: float = 1.0  # the rows' lean times this (a glyph at the arm's reach)

    def frame(self) -> GlyphFrame:
        size = np.full(2, CANVAS_MM / 1000.0)
        return GlyphFrame(np.zeros(2), SheetPose(0.0, 0.0, self.turn), np.asarray(self.centre_xy, dtype=float), size,
                          self.paper_top, self.pen_yaw, self.max_depth_mm)


@dataclass(frozen=True)
class ToolSegment:
    label: str
    kind: str  # "approach", "stroke", "air" or "retreat"
    rows: tuple[int, int]  # first and last row index it holds (-1 for the hover points)
    tip: np.ndarray  # (N, 3) m, world
    rotation: np.ndarray  # (N, 3, 3): the tip site's axes as columns, world
    seconds: np.ndarray  # (N,) from the previous sample (0 at the first)
    pressed: np.ndarray  # (N,) bool: the row presses into the paper


@dataclass(frozen=True)
class ToolPlan:
    glyph: str
    source: str
    placement: RealPlacement
    row_seconds: float
    segments: tuple[ToolSegment, ...]

    def to_json(self) -> dict:
        return dict(glyph=self.glyph, source=self.source, placement=asdict(self.placement),
                    row_seconds=self.row_seconds,
                    convention="tip: brush tip, world m; rotation: tip site axes as columns (z along the tool from "
                               "handle to tip, y the twist reference), row-major 9; seconds: from the previous sample",
                    segments=[dict(label=s.label, kind=s.kind, rows=list(s.rows),
                                   tip=np.round(s.tip, 6).tolist(),
                                   rotation=np.round(s.rotation.reshape(-1, 9), 7).tolist(),
                                   seconds=np.round(s.seconds, 4).tolist(), pressed=s.pressed.tolist())
                              for s in self.segments])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1))

    def duration(self) -> float:
        return float(sum(s.seconds.sum() for s in self.segments))


def rotation_of(quat: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat, dtype=float))
    return m.reshape(3, 3)


def adapted(rows: np.ndarray, placement: RealPlacement) -> np.ndarray:
    """The rows with the pressed depths scaled, without twist and lean when `vertical`, and scaled in x, y about the
    canvas centre by `scale`."""
    out = np.asarray(rows, dtype=float).copy()
    out[:, DEPTH] = np.where(out[:, DEPTH] > 0.0, out[:, DEPTH] * placement.depth_scale, out[:, DEPTH])
    if placement.vertical:
        out[:, TWIST:] = 0.0
    if placement.twist_centre:
        out[:, TWIST] = centred_twist(out)
    out[:, TWIST + 1:] *= placement.lean_scale
    out[:, TWIST] = np.clip(out[:, TWIST], -placement.twist_limit, placement.twist_limit)
    out[:, :2] = CANVAS_MM / 2 + (out[:, :2] - CANVAS_MM / 2) * placement.scale
    return out


def centred_twist(rows: np.ndarray) -> np.ndarray:
    """(T,) twist with every stroke's rows (`stroke_spans`: descent, pressed rows, lift) shifted by the stroke's own
    mid twist ((min + max) / 2), so that each stroke turns from −span/2 to +span/2 about 0 whatever twist the rows
    reached before it; the rows between strokes (and before the first, after the last) move linearly between the
    shifted ends. The turns within a stroke are kept; its absolute twist is not (a round brush)."""
    tw = rows[:, TWIST].astype(float).copy()
    spans = stroke_spans(rows)
    out = tw.copy()
    for a, b in spans:
        out[a:b + 1] = tw[a:b + 1] - (tw[a:b + 1].min() + tw[a:b + 1].max()) / 2
    out[:spans[0][0]] = out[spans[0][0]]
    out[spans[-1][1] + 1:] = out[spans[-1][1]]
    for (_, b), (a, _) in zip(spans[:-1], spans[1:]):
        n = a - b
        out[b:a + 1] = out[b] + (out[a] - out[b]) * np.arange(n + 1) / n
    return out


def stroke_spans(rows: np.ndarray) -> list[tuple[int, int]]:
    """Per stroke: the last row at the air height before it and the first one after it. A stroke is a run of pressed
    rows, runs not parted by a row at the air height counting as one (a brief lift within a stroke)."""
    depth = rows[:, DEPTH]
    air = np.flatnonzero(depth <= -MAX_HEIGHT_MM + AIR_TOL_MM)
    pressed = depth > 0.0
    starts = list(np.flatnonzero(pressed & ~np.r_[False, pressed[:-1]]))
    ends = list(np.flatnonzero(pressed & ~np.r_[pressed[1:], False]))
    k = 1
    while k < len(starts):
        if not ((air > ends[k - 1]) & (air < starts[k])).any():
            del ends[k - 1], starts[k]
        else:
            k += 1
    spans = []
    for a, b in zip(starts, ends):
        before, after = air[air < a], air[air > b]
        if not len(before) or not len(after):
            raise ValueError(f"pressed rows {a}..{b} have no row at the air height on both sides")
        spans.append((int(before[-1]), int(after[0])))
    return spans


def plan_glyph(rows: np.ndarray, placement: RealPlacement, row_seconds: float, glyph: str, source: str) -> ToolPlan:
    rows = adapted(rows, placement)
    frame = placement.frame()
    tips = np.array([frame.tip(r) for r in rows])
    rots = np.array([rotation_of(frame.orientation(r).quat()) for r in rows])
    pressed = rows[:, DEPTH] > 0.0

    def segment(label: str, kind: str, a: int, b: int) -> ToolSegment:
        n = b - a + 1
        return ToolSegment(label, kind, (a, b), tips[a:b + 1], rots[a:b + 1],
                           np.r_[0.0, np.full(n - 1, row_seconds)], pressed[a:b + 1])

    def hover(label: str, kind: str, k: int, down: bool) -> ToolSegment:
        up = tips[k] + np.array([0.0, 0.0, HOVER])
        a, b = (up, tips[k]) if down else (tips[k], up)
        s = np.linspace(0.0, 1.0, HOVER_SAMPLES)[:, None]
        step = HOVER / (HOVER_SAMPLES - 1) / HOVER_SPEED
        return ToolSegment(label, kind, (-1, k) if down else (k, -1), a + s * (b - a),
                           np.repeat(rots[k][None], HOVER_SAMPLES, axis=0),
                           np.r_[0.0, np.full(HOVER_SAMPLES - 1, step)], np.zeros(HOVER_SAMPLES, bool))

    spans = stroke_spans(rows)
    segments = [hover("approach", "approach", spans[0][0], True)]
    for k, (a, b) in enumerate(spans):
        if k:
            segments.append(segment(f"air {k}", "air", spans[k - 1][1], a))
        segments.append(segment(f"stroke {k + 1} of {len(spans)}", "stroke", a, b))
    segments.append(hover("retreat", "retreat", spans[-1][1], False))
    return ToolPlan(glyph, source, placement, row_seconds, tuple(segments))

