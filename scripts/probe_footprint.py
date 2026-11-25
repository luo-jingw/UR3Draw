"""Canonical-motion probe of the brush footprint models. Measured values are printed and written next to the evidence
they address (`docs/brush_reference_evidence.md`); nothing is asserted.

Usage (repository root):
  .venv/bin/python scripts/probe_footprint.py --brush configs/brush.json configs/brush_dragged.json \
      --out runs/brush/model_eval/phase1/probe [--sweep]

Each brush JSON becomes its footprint model through `build_footprint_model` (kinematic without a `dragged` section,
dragged with one) and is driven through the canonical motions. A motion is a list of 20 Hz rows (`CONTROL_FREQ`) of
handle xy and press depth, expanded into `INK_SUBSTEPS` footprint updates per row as `BrushInk` does: xy linear;
depth linear while pressed at both ends of the row, otherwise the updates before the row's last are lifted and the
last has the row's depth. substep_dt = 1 / (CONTROL_FREQ * INK_SUBSTEPS) = 1 / 160 s. Rows move `SPACING` = 2 mm
(40 mm/s) and change the depth in place by `DEPTH_STEP` = 0.5 mm, as `ADOPTED_MOTION`. Footprints are stamped into a
`PaperRaster` at `PX_PER_MM` = 20 px/mm over a box shared by all cases of a motion family, so cases compare pixel by
pixel. Geometry is in the top-down view, mm: view right = world +y, view up = world -x; headings are view angles
(0 = view right). W is the steady body width of the same run, measured on the ink. Each row also carries the handle
yaw (deg, counter-clockwise in the view as in world xy; 0 unless a motion twists the handle), interpolated over the
updates and passed to `FootprintModel.set_yaw` before each `advance`.

"Primed" cases first drag `PRIME_LENGTH` = 40 mm along the stroke heading far outside the box, lift and move through
the air to the start, so a model that keeps its deflection across lifts starts trailing the stroke.

Motion families (cases in `FAMILIES` order):
- drag: 60 mm straight at constant depth (headings 0 and 270): W, W / d; lag |contact - handle|, footprint front
  behind the handle, handle-to-tip distance, footprint length / width (along / across the deflection) near 45 mm.
- press: touch-down at depth d and hold 0 / 0.15 / 0.3 / 0.6 s, lifted in one row; plunge from 0.5 mm at 0.5 mm per
  row to d with a 2-row dwell: ink length along / across the last deflection, contact offset from the handle, ink
  past the handle axis on the side away from the tip.
- release: primed, touch-down, `RELEASE_HOLD` = 1 s hold, 40 mm drag: handle travel until the footprint's extent across
  the heading stays within 5 % of its steady value (LIN20's stabilisation); first / steady extent.
- corner: leg 1 of 40 mm along heading 0 into the corner C, leg 2 of 40 mm along -theta (clockwise, 横折-like); plain
  at several depths and row spacings; at theta 45 / 90 / 135 and d 8 mm also hold (0.3 s at C), tzan (提-转-按: rise
  in place to 1 mm, 2 mm along leg 2 at 1 mm, press back to d) and back (2 mm back along leg 1 at d, return to C):
  re-alignment (angle of the deflection from trailing leg 2 against handle travel past C; travel until within 10 deg
  of its final direction), outer cut (outermost ink inside the mitre of the steady outer edges) and shoulders, ink
  area against the plain corner.
- reversal (逆锋): touch-down at H + e h, back to H, 30 mm forward, e = 0 / 1 / 2 / 4 mm, at 8 and 2 mm, from the reset
  deflection and primed: contact travel during the back-move, largest belly radius in the head / steady belly
  radius, ink beyond the steady band edges within 5 mm of H on each side (the larger: knob; their difference: the
  one-sided part, a sideways knob), head width / W, ink behind H. Also back-moves longer than the lag (the handle
  passes the held contact) returning to H or to a point 0.5 mm to the left of H.
- end_hold: 40 mm, stop, hold 0 ... 0.6 s at constant depth, rise at 0.5 mm per row: end blob / W (widest within
  1.5 W of the ink end, as the BCSS shape statistics), ink beyond the handle's end point E.
- return (回锋): 40 mm to E, then a rise in place (plain) or a back-move of 2 / 4 / 8 / 16 mm while rising at 0.5 mm
  per row (0.25-2 W at 8 mm), or a 0.3 s hold before the 8 mm back-move: end blob / W, ink beyond E, ink area against
  plain.
- taper (出锋): 30 mm, then l = 0 / 2 / 5 / 10 / 20 mm on while the depth falls linearly to 0 (l = 0: rise in place):
  ink end relative to the handle's lift point E (the handle at the last pressed update; the row that reaches depth 0
  is lifted from its start, as in `BrushInk`), taper length from the last 0.95 W chord to the ink end.
- lift: 20 mm at 8 mm, rise, through the air to a new point, touch-down, 0.1 s hold: deflection change across the lift.
- dwell: 40 mm with a 0 / 0.3 s hold at 20 mm: ink area against no hold, widest chord / W.
- arc: a contact path of two 40 mm legs (heading 0, then -theta; samples 2 mm apart, the vertex a sample) at
  theta 90 / 150 and d 4 / 8 mm; handle rows from `ContactPathPlanner` (2 mm, `DEFAULT_ARC_THRESHOLD_DEG`) for the
  dragged model (the samples for the kinematic one), primed, touch-down on the first row: W of leg 1, outer cut and
  shoulder above leg 1 (profiles restricted to each leg's band, |offset| <= 1.5 d), bend inscribed disc / W (largest
  distance-transform value within W of the vertex), largest belly during the arc / steady belly, ink outside the round
  constant-width corner (beyond W / 2 of both legs within 3 W of the vertex) on the outer side, contact off the path.
- curve: the handle on a counter-clockwise circle of radius 10 / 20 / 40 mm (rows 2 mm apart, 1.25 turns) at d 2 / 8
  mm, primed along the start tangent: mean trail angle inward of -motion over the last quarter turn, next to
  asin(r / rho) for the configuration's lag r, and the contact's radius.
- relift: 30 mm along heading 0, rise, through the air, touch-down and 30 mm along heading 90 / 180 at d 2 / 8 mm:
  deflection change across the lift, angle from trailing the second stroke after 0 ... 12 mm, and the tractrix value
  after 4 mm from the touch-down angle.
- twist: (rest) touch-down, 0.1 s hold, a yaw step of 0 / 15 / 45 / 90 deg in one row, 0.1 s hold: turn of the
  deflection and of the contact about the handle, ink outside the untwisted case; (move) 30 mm drag, the yaw step over
  one 2 mm row, 30 mm on: angle from trailing after 0 ... 12 mm (and the tractrix value after 4 mm), travel until
  within 10 deg, ink beyond the steady band; (corner) the 90 deg corner at d 8 mm plain, with a 0.2 s hold, with the
  handle twisted by -90 deg over 4 rows standing at the corner or over the first 4 rows of leg 2; (arc) the arc case
  at 90 deg, d 8 mm, with the yaw turned by -90 deg over the arc rows (handle orbit plus self-rotation); (air) a yaw of
  0 / 90 deg in the air before a touch-down: deflection turn across the lift.
- sweep (`--sweep`, configurations with a `dragged` section): the grid k_lag (0.3, 0.6, 0.9) x press_ratio (1.5, 2,
  3) x press_time (0.3, 0.6, 1.2 s), each axis with the configured value added, other parameters as configured, on
  the primed reversal (8 mm, e = 2, 4), the end hold (8 mm, 0.3, 0.6 s) and the plain 90 deg corner (8 mm); printed
  as one-at-a-time slices through the configured values.

Outputs under `--out`: `measurements.csv` (config, family, case, quantity, value), `summary.md` (the evidence table),
`sweep.csv`, and per family `<family>_<config>.png` (ink grey, contact path red, handle path blue on top, 5 px/mm)
and, with several configurations, `<family>_compare.png` (one row per configuration).

`--lean` runs, instead of the motions above, the lean families on every configuration with a `dragged` section. Each
case leans the handle's top by beta (deg) towards a view direction t over the whole motion
(`FootprintModel.set_lean` before every update); the model's anchor A (`BrushFootprint.handle_xy`) is where the
leaned axis meets the paper.
- lean_static: touch-down at d 8 and 4 mm from the reset deflection u0 (view `init_angle_deg`), lifted after 0 s (one
  footprint) or 0.3 s (d 8 mm), beta 0 / 5 / 10 / 15 / 20, the top leaning at psi 0 / 45 / 90 / 135 / 180 deg from
  -u0 (psi 0: away from the tip, WM21's static press). Of the last footprint, in the frame of its deflection u: the
  angle of u from -t, length along u and width across it, the tip's reach beyond the contact, the root (outline
  behind the contact), the half-widths left and right of the line through the contact along u and their asymmetry,
  the area centroid against the contact, the outline's extent on the lean side (+t) and the far side (-t) of the
  contact, the widest chord's station from the tip (CCD-BSM 0.69-0.79), the tip half-angle (CCD-BSM 15-33 deg); WM21
  Eq. 3 printed at h 8 and 14 mm for comparison.
- lean_stroke: primed 横 (heading 0), 竖 (270) and 撇 (225) of 60 mm from a touch-down at d 8 and 4 mm with a 0.1 s
  hold, rise in place; beta 0 / 10 / 20 along the heading (top forward), against it, and across it towards the
  heading's normal nearer to the writer's lower right (view 315: 横 down the page, 竖 to the writer's right, 撇 the
  lower right). Steady over 35-50 mm: W / d, the trail deviation delta, the band edges on the across side and the far
  side from the anchor line. Per side of the steady footprint: whether its extreme across the heading is the bristle
  tip (a corner, radius 0) or the belly (the outline's local radius, mm), and the contact-time rise (distance from
  the edge inwards until the footprint's chord along the heading, the contact time of a steady drag at that offset,
  reaches half its largest value). Per side of the ink: the head and tail corner lengths (travel from the ink's end
  until the edge stays within 0.05 W of its steady offset) and the largest excess beyond the steady edge within 3 W
  of each end; end blobs as `end_hold`.
- lean_dot: 点 to the writer's lower right (view 315): primed, touch-down at 2 mm, 4 mm on while pressing to 8 mm
  over 2 rows, 0.2 s hold, rise in place; beta 0 / 10 / 20 along, against and across (view 45): the ink's principal
  axis, length and width along and across it, area, centroid.
Outputs: `lean.csv` (as `measurements.csv`), `lean.md` (one table per family and configuration),
`<family>_<config>.png` (ink grey, contact path red, anchor path blue, the last or steady footprint orange, its tip
green; static and dots at 10 px/mm, strokes at 5 px/mm) and `<family>_compare.png`.
"""

import argparse
import csv
import math
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_planning.contact_path import DEFAULT_ARC_THRESHOLD_DEG, ContactPathPlanner
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS
from ur3_draw.runtime.episode_runner import CONTROL_FREQ

SUBSTEP_DT: float = 1.0 / (CONTROL_FREQ * INK_SUBSTEPS)  # s per footprint update
PX_PER_MM: float = 20.0
PX_MM: float = 1.0 / PX_PER_MM  # pixel size, mm
SPACING: float = 2.0  # mm per row on the paper
DEPTH_STEP: float = 0.5  # mm per row, in-place depth change
AIR_DEPTH: float = -2.0  # mm, rows in the air
MARGIN: float = 30.0  # mm around the pressed handle rows
PRIME_AT: np.ndarray = np.array([500.0, 500.0])  # view mm, outside every box
PRIME_DEPTH: float = 4.0  # mm
PRIME_LENGTH: float = 40.0  # mm
IMAGE_SCALE: int = 4  # 20 px/mm -> 5 px/mm in the images
DRAG_DEPTHS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
PRESS_DEPTHS: tuple[float, ...] = (2.0, 4.0, 8.0, 14.0)
PRESS_HOLDS: tuple[float, ...] = (0.0, 0.15, 0.3, 0.6)  # s
RELEASE_DEPTHS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 8.0)
RELEASE_HOLD: float = 1.0  # s
CORNER_DEPTHS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0)
CORNER_TURNS: tuple[float, ...] = (45.0, 90.0, 135.0)
CORNER_TECHNIQUES: tuple[str, ...] = ("plain", "hold", "tzan", "back")
CORNER_SPACINGS: tuple[float, ...] = (1.0, 4.0)  # mm per row, besides SPACING (90 deg, 8 mm, plain)
REALIGN_TRAVEL: tuple[float, ...] = (1.0, 2.0, 4.0, 7.0, 12.0)  # mm past the corner
REVERSES: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0)  # mm
REVERSAL_DEPTHS: tuple[float, ...] = (8.0, 2.0)
REVERSAL_CROSSING: tuple[tuple[float, float], ...] = ((8.0, 8.0), (2.0, 4.0))  # (depth, e) mm, e beyond the lag
CROSSING_OFFSETS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)  # mm, return point to the left of H
END_HOLDS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6)  # s
END_DEPTHS: tuple[float, ...] = (8.0, 4.0)
RETURNS: tuple[str, ...] = ("plain", "back2", "back4", "back8", "back16", "hold_back8")  # back-move, mm
TAPERS: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0)  # mm
SWEEP_K_LAG: tuple[float, ...] = (0.3, 0.6, 0.9)
SWEEP_PRESS_RATIO: tuple[float, ...] = (1.5, 2.0, 3.0)
SWEEP_PRESS_TIME: tuple[float, ...] = (0.3, 0.6, 1.2)  # s
ARC_TURNS: tuple[float, ...] = (90.0, 150.0)  # deg, contact-path corners (横折-like, hook-like)
ARC_DEPTHS: tuple[float, ...] = (4.0, 8.0)  # mm
ARC_LEG: float = 40.0  # mm per leg of the contact path
CURVE_RADII: tuple[float, ...] = (10.0, 20.0, 40.0)  # mm, handle circles
CURVE_DEPTHS: tuple[float, ...] = (2.0, 8.0)  # mm
CURVE_TURNS: float = 1.25  # turns of the handle circle; the last quarter turn is measured
RELIFT_HEADINGS: tuple[float, ...] = (90.0, 180.0)  # deg, second stroke after a stroke along heading 0
RELIFT_DEPTHS: tuple[float, ...] = (2.0, 8.0)  # mm
TWIST_STEPS: tuple[float, ...] = (15.0, 45.0, 90.0)  # deg, handle yaw steps (counter-clockwise)
TWIST_DEPTHS: tuple[float, ...] = (2.0, 8.0)  # mm
TWIST_CORNER_ROWS: int = 4  # rows of the handle twist at a 90 deg corner
FAMILIES: tuple[str, ...] = ("drag", "press", "release", "corner", "reversal", "end_hold", "return", "taper", "lift",
                             "dwell", "arc", "curve", "relift", "twist")
LEAN_FAMILIES: tuple[str, ...] = ("lean_static", "lean_stroke", "lean_dot")
LEAN_DEGS: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0)  # deg, static footprints
LEAN_RELATIVE: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0)  # deg, lean azimuth from -u0 (0: away from the tip)
LEAN_STATIC_DEPTHS: tuple[float, ...] = (8.0, 4.0)  # mm
LEAN_STATIC_HOLDS: tuple[float, ...] = (0.0, 0.3)  # s, at 8 mm
LEAN_STATIC_MARGIN: float = 15.0  # mm around the pressed handle rows of static cases and dots
ACROSS_VIEW_DEG: float = 315.0  # view angle of the writer's lower right, the side of the across leans
LEAN_STROKES: tuple[tuple[str, float], ...] = (("heng", 0.0), ("shu", 270.0), ("pie", 225.0))  # view headings
LEAN_STROKE_DEPTHS: tuple[float, ...] = (8.0, 4.0)  # mm
LEAN_RELATIONS: tuple[str, ...] = ("along", "against", "across")
LEAN_STROKE_DEGS: tuple[float, ...] = (0.0, 10.0, 20.0)  # deg, strokes and dots
LEAN_STROKE_LENGTH: float = 60.0  # mm
LEAN_STROKE_MARGIN: float = 15.0  # mm
LEAN_STEADY: tuple[float, float] = (35.0, 50.0)  # mm of handle travel, steady window of the strokes
LEAN_EDGE_TOL: float = 0.05  # of W: an edge within this of its steady offset has reached it
LEAN_END_SPAN: float = 3.0  # of W: stroke length at each end searched for ink beyond the steady edge
LEAN_DOT_HEADING: float = 315.0  # view deg, the 点 moves to the writer's lower right
LEAN_DOT_DEPTH: float = 8.0  # mm
LEAN_DOT_HOLD: float = 0.2  # s


# ------------------------------------------------------------------------------------------------------ geometry

def view_dir(angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array([math.cos(a), math.sin(a)])


def left_normal(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


def world_m(view_mm: np.ndarray) -> np.ndarray:
    """(..., 2) view mm -> world m."""
    v = np.asarray(view_mm, dtype=float)
    return np.stack([-v[..., 1], v[..., 0]], axis=-1) * 1e-3


def view_mm(world: np.ndarray) -> np.ndarray:
    """(..., 2) world m -> view mm."""
    w = np.asarray(world, dtype=float) * 1e3
    return np.stack([w[..., 1], -w[..., 0]], axis=-1)


def world_azimuth(view_deg: float) -> float:
    """World-xy azimuth (rad, from +x towards +y) of the view direction at `view_deg`."""
    a = math.radians(view_deg)
    return math.atan2(math.cos(a), -math.sin(a))


def view_angle_deg(v: np.ndarray) -> float:
    return float(math.degrees(math.atan2(v[1], v[0])) % 360.0)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle (deg, [0, 180]) between two vectors."""
    return float(math.degrees(math.atan2(abs(a[0] * b[1] - a[1] * b[0]), float(a @ b))))


# ------------------------------------------------------------------------------------------------------ motions

@dataclass(frozen=True)
class Row:
    xy: np.ndarray  # (2,) view mm, handle axis
    depth: float  # mm, <= 0 lifted
    label: str
    yaw: float = 0.0  # deg, handle yaw about world z (counter-clockwise in the view as in world xy)


@dataclass(frozen=True)
class Update:
    xy: np.ndarray  # (2,) view mm
    depth: float  # mm
    label: str
    yaw: float  # deg
    lean: float  # deg, handle lean from vertical
    lean_azimuth: float  # view deg, direction towards which the handle's top leans


class RowPath:
    """20 Hz handle rows of one motion; `updates` expands them into footprint updates as `BrushInk` does. The handle
    leans by `lean` (deg) towards the view angle `lean_azimuth` (deg) over the whole motion (0: vertical)."""

    def __init__(self, lean: float = 0.0, lean_azimuth: float = 0.0) -> None:
        self._rows: list[Row] = []
        self.lean = lean
        self.lean_azimuth = lean_azimuth

    def prime(self, heading_deg: float) -> "RowPath":
        """Drag PRIME_LENGTH along the heading at PRIME_AT (outside every box), then rise into the air."""
        self.air(PRIME_AT, "prime").touch(PRIME_AT, PRIME_DEPTH, "prime")
        self.move(PRIME_AT + PRIME_LENGTH * view_dir(heading_deg), label="prime").depth_to(0.0, "prime")
        return self.air(PRIME_AT + PRIME_LENGTH * view_dir(heading_deg), "prime")

    def _yaw(self) -> float:
        return self._rows[-1].yaw if self._rows else 0.0

    def air(self, xy: np.ndarray, label: str = "air") -> "RowPath":
        self._rows.append(Row(np.asarray(xy, dtype=float).copy(), AIR_DEPTH, label, self._yaw()))
        return self

    def touch(self, xy: np.ndarray, depth: float, label: str = "touch") -> "RowPath":
        self._rows.append(Row(np.asarray(xy, dtype=float).copy(), depth, label, self._yaw()))
        return self

    def rows_to(self, xy: np.ndarray, depth: np.ndarray, label: str) -> "RowPath":
        """One row per (K, 2) handle xy (view mm) at the (K,) depths (mm)."""
        yaw = self._yaw()
        for q, d in zip(np.asarray(xy, dtype=float), np.asarray(depth, dtype=float)):
            self._rows.append(Row(q.copy(), float(d), label, yaw))
        return self

    def twist(self, delta_deg: float, rows: int, to_xy: np.ndarray | None = None, label: str = "twist") -> "RowPath":
        """`rows` rows turning the yaw by `delta_deg` linearly, in place or moving straight to `to_xy` at the kept
        depth."""
        last = self._rows[-1]
        q = last.xy if to_xy is None else np.asarray(to_xy, dtype=float)
        for k in range(1, rows + 1):
            a = k / rows
            self._rows.append(Row((1.0 - a) * last.xy + a * q, last.depth, label, last.yaw + a * delta_deg))
        return self

    def move(self, to_xy: np.ndarray, depth: float | None = None, spacing: float = SPACING,
             label: str = "move", rows: int | None = None) -> "RowPath":
        """Straight move in rows of at most `spacing` (or exactly `rows` rows), depth linear to `depth` (default
        kept)."""
        last = self._rows[-1]
        q = np.asarray(to_xy, dtype=float)
        d1 = last.depth if depth is None else depth
        n = rows if rows is not None else max(1, math.ceil(float(np.linalg.norm(q - last.xy)) / spacing - 1e-9))
        for k in range(1, n + 1):
            a = k / n
            self._rows.append(Row((1.0 - a) * last.xy + a * q, (1.0 - a) * last.depth + a * d1, label, last.yaw))
        return self

    def hold(self, seconds: float, label: str = "hold") -> "RowPath":
        last = self._rows[-1]
        for _ in range(int(round(seconds * CONTROL_FREQ))):
            self._rows.append(Row(last.xy.copy(), last.depth, label, last.yaw))
        return self

    def depth_to(self, depth: float, label: str = "depth") -> "RowPath":
        last = self._rows[-1]
        n = max(1, math.ceil(abs(depth - last.depth) / DEPTH_STEP - 1e-9))
        for k in range(1, n + 1):
            a = k / n
            self._rows.append(Row(last.xy.copy(), (1.0 - a) * last.depth + a * depth, label, last.yaw))
        return self

    def rows(self) -> list[Row]:
        return list(self._rows)

    def updates(self) -> list[Update]:
        out: list[Update] = []
        last: Row | None = None
        for row in self._rows:
            if last is None:
                out.append(Update(row.xy, row.depth, row.label, row.yaw, self.lean, self.lean_azimuth))
            else:
                pressed = last.depth > 0.0 and row.depth > 0.0
                for k in range(1, INK_SUBSTEPS + 1):
                    a = k / INK_SUBSTEPS
                    if pressed:
                        depth = (1.0 - a) * last.depth + a * row.depth
                    else:
                        depth = row.depth if k == INK_SUBSTEPS else 0.0
                    out.append(Update((1.0 - a) * last.xy + a * row.xy, depth, row.label,
                                      (1.0 - a) * last.yaw + a * row.yaw, self.lean, self.lean_azimuth))
            last = row
        return out


@dataclass(frozen=True)
class Box:
    lo: np.ndarray  # (2,) view mm
    hi: np.ndarray  # (2,) view mm

    @staticmethod
    def around(paths: list[RowPath], margin: float = MARGIN) -> "Box":
        pts = np.array([r.xy for p in paths for r in p.rows() if r.depth > 0.0 and r.label != "prime"])
        lo = np.floor((pts.min(axis=0) - margin) * PX_PER_MM) / PX_PER_MM
        hi = np.ceil((pts.max(axis=0) + margin) * PX_PER_MM) / PX_PER_MM
        return Box(lo, hi)

    def raster(self) -> PaperRaster:
        corners = world_m(np.array([self.lo, self.hi]))
        return PaperRaster(corners.mean(axis=0), np.abs(corners[1] - corners[0]), PX_PER_MM * 1e3)

    def pixel_view(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """(N, 2) view mm of raster pixel centres (rows along world +x = view down, columns along view right)."""
        return np.stack([self.lo[0] + (j + 0.5) * PX_MM, self.hi[1] - (i + 0.5) * PX_MM], axis=1)


@dataclass(frozen=True)
class ProbeRun:
    handle: np.ndarray  # (N, 2) view mm per update
    depth: np.ndarray  # (N,) mm, commanded
    label: np.ndarray  # (N,) str
    pressed: np.ndarray  # (N,) bool
    centre: np.ndarray  # (N, 2) view mm, belly centre (NaN lifted)
    anchor: np.ndarray  # (N, 2) view mm, handle axis at the paper plane (`BrushFootprint.handle_xy`, NaN lifted)
    tip: np.ndarray  # (N, 2) view mm
    u: np.ndarray  # (N, 2) view unit, bristle direction
    radius: np.ndarray  # (N,) mm, belly radius (0 lifted)
    polygons: list[np.ndarray | None]  # per update, (K, 2) view mm
    mask: np.ndarray  # (H, W) bool
    box: Box

    def ink(self) -> np.ndarray:
        """(M, 2) view mm of the inked pixel centres."""
        i, j = np.nonzero(self.mask)
        return self.box.pixel_view(i, j)

    def area_mm2(self) -> float:
        return float(self.mask.sum()) * PX_MM * PX_MM

    def travel(self) -> np.ndarray:
        """(N,) cumulative handle travel, mm."""
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.handle, axis=0), axis=1))])


class Prober:
    def __init__(self, config: BrushConfig) -> None:
        self._config = config

    def run(self, path: RowPath, box: Box) -> ProbeRun:
        model = build_footprint_model(self._config, SUBSTEP_DT)
        model.reset()
        raster = box.raster()
        updates = path.updates()
        n = len(updates)
        centre = np.full((n, 2), np.nan)
        anchor = np.full((n, 2), np.nan)
        tip = np.full((n, 2), np.nan)
        u = np.full((n, 2), np.nan)
        radius = np.zeros(n)
        polygons: list[np.ndarray | None] = [None] * n
        for k, up in enumerate(updates):
            model.set_yaw(math.radians(up.yaw))
            model.set_lean(math.radians(up.lean), world_azimuth(up.lean_azimuth))
            fp = model.advance(world_m(up.xy), up.depth * 1e-3)
            if fp is None:
                continue
            raster.stamp(fp.polygon_xy)
            centre[k] = view_mm(fp.centre_xy)
            anchor[k] = view_mm(fp.handle_xy)
            tip[k] = view_mm(fp.tip_xy)
            u[k] = view_mm(fp.bristle_dir) * 1e-3
            radius[k] = fp.radius * 1e3
            polygons[k] = view_mm(fp.polygon_xy)
        return ProbeRun(handle=np.array([up.xy for up in updates]), depth=np.array([up.depth for up in updates]),
                        label=np.array([up.label for up in updates]), pressed=radius > 0.0, centre=centre,
                        anchor=anchor, tip=tip,
                        u=u, radius=radius, polygons=polygons, mask=raster.mask() == INK, box=box)


# ------------------------------------------------------------------------------------------------------ measures

@dataclass(frozen=True)
class WidthProfile:
    """Outer ink extent across a stroke frame (origin, heading) per station s (bins of one pixel)."""
    s: np.ndarray
    t_lo: np.ndarray
    t_hi: np.ndarray

    @staticmethod
    def of(points: np.ndarray, origin: np.ndarray, heading: np.ndarray) -> "WidthProfile":
        d = points - origin
        s = d @ heading
        t = d @ left_normal(heading)
        k = np.floor(s / PX_MM).astype(np.int64)
        bins, inverse = np.unique(k, return_inverse=True)
        lo = np.full(len(bins), np.inf)
        hi = np.full(len(bins), -np.inf)
        np.minimum.at(lo, inverse, t)
        np.maximum.at(hi, inverse, t)
        return WidthProfile((bins + 0.5) * PX_MM, lo, hi)

    def width(self) -> np.ndarray:
        return self.t_hi - self.t_lo + PX_MM

    def steady(self, s0: float, s1: float) -> tuple[float, float, float]:
        """Median width, t_lo, t_hi over s in [s0, s1)."""
        sel = (self.s >= s0) & (self.s < s1)
        return (float(np.median(self.width()[sel])), float(np.median(self.t_lo[sel])),
                float(np.median(self.t_hi[sel])))

    def widest(self, s0: float, s1: float) -> float:
        sel = (self.s >= s0) & (self.s <= s1)
        return float(self.width()[sel].max()) if sel.any() else float("nan")


@dataclass(frozen=True)
class Value:
    config: str
    family: str
    case: str
    quantity: str
    value: float


class Results:
    def __init__(self) -> None:
        self._values: list[Value] = []
        self._index: dict[tuple[str, str, str, str], float] = {}

    def add(self, config: str, family: str, case: str, quantity: str, value: float) -> None:
        self._values.append(Value(config, family, case, quantity, float(value)))
        self._index[(config, family, case, quantity)] = float(value)

    def get(self, config: str, family: str, case: str, quantity: str) -> float:
        return self._index.get((config, family, case, quantity), float("nan"))

    def values(self) -> list[Value]:
        return list(self._values)


def steady_index(run: ProbeRun, origin: np.ndarray, heading: np.ndarray, s: float) -> int:
    """Pressed update whose handle is nearest to station s of the frame."""
    d = np.where(run.pressed, np.abs((run.handle - origin) @ heading - s), np.inf)
    return int(np.argmin(d))


def realign_trace(run: ProbeRun, start: int, h2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Handle travel past update `start` and the angle (deg) of the deflection from trailing h2, pressed updates."""
    trav = run.travel() - run.travel()[start]
    sel = np.nonzero(run.pressed & (np.arange(len(trav)) > start))[0]
    ang = np.array([angle_between_deg(run.u[k], -h2) for k in sel])
    return trav[sel], ang


def tractrix_angle_deg(alpha0_deg: float, travel: float, lag: float) -> float:
    """Angle (deg) from trailing after `travel` (mm) of a pursuit at `lag` (mm) that starts `alpha0_deg` off trailing:
    tan(alpha / 2) = tan(alpha0 / 2) exp(-travel / lag) (KAR24 Theorem 1)."""
    return float(math.degrees(2.0 * math.atan(math.tan(math.radians(alpha0_deg) / 2.0) * math.exp(-travel / lag))))


def signed_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Signed angle (deg, (-180, 180]) from vector a to vector b, counter-clockwise positive."""
    return float(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))))


class Motions:
    """Canonical motions of one configuration: measured values into `results`, runs kept per family for images."""

    def __init__(self, name: str, config: BrushConfig, results: Results) -> None:
        self.name = name
        self._config = config
        self._prober = Prober(config)
        self._results = results
        self.sheets: dict[str, list[tuple[str, ProbeRun]]] = {f: [] for f in FAMILIES}

    def _add(self, family: str, case: str, quantity: str, value: float) -> None:
        self._results.add(self.name, family, case, quantity, value)

    def runs(self, family: str, cases: list[tuple[str, RowPath]], keep: bool = True) -> list[ProbeRun]:
        box = Box.around([p for _, p in cases])
        runs = [self._prober.run(p, box) for _, p in cases]
        if keep:
            self.sheets[family].extend((c, r) for (c, _), r in zip(cases, runs))
        return runs

    def drag(self) -> None:
        for heading in (0.0, 270.0):
            h = view_dir(heading)
            cases = [(f"h{heading:.0f}_d{d:g}", RowPath().touch(np.zeros(2), d).move(60.0 * h).depth_to(0.0))
                     for d in DRAG_DEPTHS]
            for (case, _), run, d in zip(cases, self.runs("drag", cases, keep=heading == 0.0), DRAG_DEPTHS):
                prof = WidthProfile.of(run.ink(), np.zeros(2), h)
                w, _, _ = prof.steady(35.0, 50.0)
                k = steady_index(run, np.zeros(2), h, 45.0)
                poly = run.polygons[k]
                u = run.u[k]
                self._add("drag", case, "W_mm", w)
                self._add("drag", case, "W_over_d", w / d)
                self._add("drag", case, "lag_mm", float(np.linalg.norm(run.centre[k] - run.handle[k])))
                self._add("drag", case, "front_behind_handle_mm", float(run.handle[k] @ h - (poly @ h).max()))
                self._add("drag", case, "handle_to_tip_mm", float(np.linalg.norm(run.tip[k] - run.handle[k])))
                self._add("drag", case, "footprint_L_over_W", float(np.ptp(poly @ u) / np.ptp(poly @ left_normal(u))))
                self._add("drag", case, "bristle_from_trailing_deg", angle_between_deg(u, -h))

    def press(self) -> None:
        cases = []
        for d in PRESS_DEPTHS:
            for t in PRESS_HOLDS:
                cases.append((f"d{d:g}_hold{t:g}", RowPath().touch(np.zeros(2), d).hold(t).air(np.zeros(2))))
            cases.append((f"d{d:g}_plunge", RowPath().touch(np.zeros(2), DEPTH_STEP).depth_to(d).hold(
                2.0 / CONTROL_FREQ).air(np.zeros(2))))
        for (case, _), run in zip(cases, self.runs("press", cases)):
            last = np.nonzero(run.pressed)[0][-1]
            u = run.u[last]
            ink = run.ink()
            length = float(np.ptp(ink @ u)) + PX_MM
            width = float(np.ptp(ink @ left_normal(u))) + PX_MM
            self._add("press", case, "length_mm", length)
            self._add("press", case, "width_mm", width)
            self._add("press", case, "L_over_W", length / width)
            self._add("press", case, "contact_offset_mm", float(np.linalg.norm(run.centre[last] - run.handle[last])))
            self._add("press", case, "front_past_handle_mm", float(((run.handle[last] - ink) @ u).max()))

    def release(self) -> None:
        h = view_dir(0.0)
        cases = [(f"d{d:g}", RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).hold(RELEASE_HOLD).move(
            40.0 * h, label="drag").depth_to(0.0)) for d in RELEASE_DEPTHS]
        for (case, _), run in zip(cases, self.runs("release", cases)):
            n = left_normal(h)
            sel = np.nonzero(run.pressed & (run.label == "drag"))[0]
            across = np.array([np.ptp(run.polygons[k] @ n) for k in sel])
            trav = run.travel()[sel] - run.travel()[sel[0] - 1]
            steady = float(np.median(across[(trav >= 25.0) & (trav <= 35.0)]))
            off = np.abs(across - steady) > 0.05 * steady
            stab = float(trav[np.nonzero(off)[0][-1]]) if off.any() else 0.0
            self._add("release", case, "stabilise_travel_mm", stab)
            self._add("release", case, "first_over_steady_width", float(across[0] / steady))

    def corner_case(self, turn: float, d: float, technique: str, spacing: float = SPACING) -> RowPath:
        h1, h2 = view_dir(0.0), view_dir(-turn)
        c = np.zeros(2)
        p = RowPath().touch(-40.0 * h1, d).move(c, spacing=spacing, label="leg1")
        if technique == "hold":
            p.hold(0.3)
        elif technique == "tzan":
            p.depth_to(1.0, "rise").move(2.0 * h2, spacing=spacing, label="turn").depth_to(d, "press")
        elif technique == "back":
            p.move(-2.0 * h1, spacing=spacing, label="back").move(c, spacing=spacing, label="return")
        return p.move(40.0 * h2, spacing=spacing, label="leg2").depth_to(0.0)

    def corner_measure(self, case: str, run: ProbeRun, turn: float, family: str = "corner") -> None:
        h1, h2 = view_dir(0.0), view_dir(-turn)
        n1, n2 = left_normal(h1), left_normal(h2)  # outer side of a clockwise turn
        ink = run.ink()
        w1, _, hi1 = WidthProfile.of(ink, np.zeros(2), h1).steady(-30.0, -20.0)
        w2, _, hi2 = WidthProfile.of(ink, np.zeros(2), h2).steady(20.0, 30.0)
        w = 0.5 * (w1 + w2)
        mitre = np.linalg.solve(np.stack([n1, n2]), np.array([hi1, hi2]))
        b_out = (h1 - h2) / np.linalg.norm(h1 - h2)
        near = ink[np.linalg.norm(ink, axis=1) <= 2.0 * w + 10.0]
        self._add(family, case, "W_mm", w)
        self._add(family, case, "outer_cut_over_W", float(mitre @ b_out - (near @ b_out).max()) / w)
        self._add(family, case, "shoulder1_over_W", float((near @ n1).max() - hi1) / w)
        self._add(family, case, "shoulder2_over_W", float((near @ n2).max() - hi2) / w)
        leg2 = np.nonzero(run.label == "leg2")[0]
        start = int(leg2[0]) - 1
        trav, ang = realign_trace(run, start, h2)
        for x in REALIGN_TRAVEL:
            self._add(family, case, f"angle_after_{x:g}mm_deg", float(np.interp(x, trav, ang)))
        final = ang[np.argmin(np.abs(trav - 30.0))]
        k_final = start + 1 + int(np.argmin(np.abs(run.travel()[start + 1:] - run.travel()[start] - 30.0)))
        off = np.array([angle_between_deg(run.u[k], run.u[k_final]) for k in np.nonzero(
            run.pressed & (np.arange(len(run.pressed)) > start))[0]]) > 10.0
        self._add(family, case, "realign10_mm", float(trav[np.nonzero(off)[0][-1]]) if off.any() else 0.0)
        self._add(family, case, "final_from_trailing_deg", float(final))

    def corner(self) -> None:
        cases = [(f"t90_d{d:g}_plain", self.corner_case(90.0, d, "plain")) for d in CORNER_DEPTHS]
        cases += [(f"t90_d8_plain_sp{s:g}", self.corner_case(90.0, 8.0, "plain", s)) for s in CORNER_SPACINGS]
        for case, run in zip([c for c, _ in cases], self.runs("corner", cases, keep=False)):
            self.corner_measure(case, run, 90.0)
        for turn in CORNER_TURNS:
            group = [(f"t{turn:g}_d8_{t}", self.corner_case(turn, 8.0, t)) for t in CORNER_TECHNIQUES]
            runs = self.runs("corner", group)
            for (case, _), run in zip(group, runs):
                self.corner_measure(case, run, turn)
                self._add("corner", case, "area_minus_plain_mm2", run.area_mm2() - runs[0].area_mm2())
                self._add("corner", case, "px_not_in_plain", float((run.mask & ~runs[0].mask).sum()))
                self._add("corner", case, "px_of_plain_missing", float((runs[0].mask & ~run.mask).sum()))

    def reversal_case(self, e: float, d: float, primed: bool, offset: float = 0.0) -> RowPath:
        h = view_dir(0.0)
        back = offset * left_normal(h)
        p = RowPath()
        if primed:
            p.prime(0.0).air(e * h)
        p.touch(e * h, d, "touch")
        if e > 0.0:
            p.move(back, label="reverse")
        return p.move(back + 30.0 * h, label="forward").depth_to(0.0)

    def reversal_measure(self, case: str, run: ProbeRun, family: str = "reversal") -> None:
        h = view_dir(0.0)
        ink = run.ink()
        prof = WidthProfile.of(ink, np.zeros(2), h)
        w, lo, hi = prof.steady(15.0, 25.0)
        st = np.stack([ink @ h, ink @ left_normal(h)], axis=1)
        head = st[st[:, 0] < 5.0]
        touch = int(np.nonzero(run.label == "touch")[0][-1])
        first_fwd = int(np.nonzero(run.label == "forward")[0][0])
        pre = np.arange(touch, first_fwd)
        k_ss = steady_index(run, np.zeros(2), h, 20.0)
        head_upd = np.nonzero(run.pressed & ((run.handle @ h) < 5.0) & (np.arange(len(run.pressed)) >= touch))[0]
        self._add(family, case, "W_mm", w)
        self._add(family, case, "contact_travel_reverse_mm",
                  float(np.linalg.norm(run.centre[pre] - run.centre[touch], axis=1).max()))
        self._add(family, case, "belly_max_over_steady", float(run.radius[head_upd].max() / run.radius[k_ss]))
        over_hi, over_lo = float((head[:, 1] - hi).max()), float((lo - head[:, 1]).max())
        self._add(family, case, "over_left_mm", over_hi)
        self._add(family, case, "over_right_mm", over_lo)
        self._add(family, case, "knob_mm", max(over_hi, over_lo))
        self._add(family, case, "knob_asymmetry_mm", abs(over_hi - over_lo))
        self._add(family, case, "head_width_over_W", prof.widest(-50.0, 5.0) / w)
        self._add(family, case, "behind_H_mm", float(-st[:, 0].min()))
        self._add(family, case, "u_after_reverse_view_deg", view_angle_deg(run.u[first_fwd - 1]))

    def reversal(self) -> None:
        for d in REVERSAL_DEPTHS:
            for primed in (False, True):
                tag = "primed" if primed else "reset"
                group = [(f"d{d:g}_{tag}_e{e:g}", self.reversal_case(e, d, primed)) for e in REVERSES]
                runs = self.runs("reversal", group, keep=d == 8.0)
                for (case, _), run in zip(group, runs):
                    self.reversal_measure(case, run)
                    self._add("reversal", case, "area_minus_e0_mm2", run.area_mm2() - runs[0].area_mm2())
        for d, e in REVERSAL_CROSSING:
            group = [(f"d{d:g}_primed_e{e:g}_off{o:g}", self.reversal_case(e, d, True, o)) for o in CROSSING_OFFSETS]
            for (case, _), run in zip(group, self.runs("reversal", group, keep=False)):
                self.reversal_measure(case, run)

    def end_case(self, d: float, t: float) -> RowPath:
        return RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).move(40.0 * view_dir(0.0)).hold(
            t).depth_to(0.0)

    def end_measure(self, case: str, run: ProbeRun, end: float, family: str = "end_hold") -> None:
        h = view_dir(0.0)
        prof = WidthProfile.of(run.ink(), np.zeros(2), h)
        w, _, _ = prof.steady(15.0, 30.0)
        s_max = float(prof.s.max())
        self._add(family, case, "W_mm", w)
        self._add(family, case, "blob_over_W", prof.widest(s_max - 1.5 * w, s_max) / w)
        self._add(family, case, "ink_beyond_E_mm", s_max + 0.5 * PX_MM - end)

    def end_hold(self) -> None:
        for d in END_DEPTHS:
            group = [(f"d{d:g}_hold{t:g}", self.end_case(d, t)) for t in END_HOLDS]
            for (case, _), run in zip(group, self.runs("end_hold", group, keep=d == 8.0)):
                self.end_measure(case, run, 40.0)

    def return_stroke(self) -> None:
        h = view_dir(0.0)
        e_pt = 40.0 * h
        for d in END_DEPTHS:
            group = []
            for kind in RETURNS:
                p = RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).move(e_pt)
                rows = int(math.ceil(d / DEPTH_STEP))
                if kind == "plain":
                    p.depth_to(0.0)
                elif kind == "hold_back8":
                    p.hold(0.3).move(e_pt - 8.0 * h, 0.0, rows=rows, label="back")
                else:
                    p.move(e_pt - float(kind[4:]) * h, 0.0, rows=rows, label="back")
                group.append((f"d{d:g}_{kind}", p))
            runs = self.runs("return", group, keep=d == 8.0)
            for (case, _), run in zip(group, runs):
                self.end_measure(case, run, 40.0, "return")
                self._add("return", case, "area_minus_plain_mm2", run.area_mm2() - runs[0].area_mm2())
                self._add("return", case, "px_not_in_plain", float((run.mask & ~runs[0].mask).sum()))
                self._add("return", case, "px_of_plain_missing", float((runs[0].mask & ~run.mask).sum()))

    def taper(self) -> None:
        h = view_dir(0.0)
        for d in END_DEPTHS:
            group = []
            for length in TAPERS:
                p = RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).move(30.0 * h)
                if length > 0.0:
                    p.move((30.0 + length) * h, 0.0, label="taper")
                else:
                    p.depth_to(0.0)
                group.append((f"d{d:g}_l{length:g}", p))
            for (case, _), run, length in zip(group, self.runs("taper", group, keep=d == 8.0), TAPERS):
                prof = WidthProfile.of(run.ink(), np.zeros(2), h)
                w, _, _ = prof.steady(10.0, 25.0)
                s_max = float(prof.s.max()) + 0.5 * PX_MM
                wide = np.nonzero((prof.width() >= 0.95 * w - 2.0 * PX_MM) & (prof.s > 10.0))[0]
                s95 = float(prof.s[wide[-1]])
                lift_s = float(run.handle[np.nonzero(run.pressed)[0][-1]] @ h)
                self._add("taper", case, "W_mm", w)
                self._add("taper", case, "lift_point_mm", lift_s)
                self._add("taper", case, "ink_end_minus_E_mm", s_max - lift_s)
                self._add("taper", case, "taper_mm", s_max - s95)
                self._add("taper", case, "taper_over_W", (s_max - s95) / w)

    def lift(self) -> None:
        h = view_dir(0.0)
        group = []
        for name, gap in (("rise_air", True), ("taper_air", False)):
            p = RowPath().touch(np.zeros(2), 8.0).move(20.0 * h)
            if gap:
                p.depth_to(0.0)
            else:
                p.move(30.0 * h, 0.0, label="taper")
            p.air(np.array([10.0, -25.0]), "air").touch(np.array([10.0, -25.0]), 8.0, "touch2").hold(0.1).air(
                np.array([10.0, -25.0]))
            group.append((name, p))
        for (case, _), run in zip(group, self.runs("lift", group)):
            t2 = int(np.nonzero(run.label == "touch2")[0][-1])
            before = int(np.nonzero(run.pressed[:t2])[0][-1])
            self._add("lift", case, "u_before_lift_view_deg", view_angle_deg(run.u[before]))
            self._add("lift", case, "u_at_touchdown_view_deg", view_angle_deg(run.u[t2]))
            self._add("lift", case, "change_deg", angle_between_deg(run.u[before], run.u[t2]))

    def dwell(self) -> None:
        h = view_dir(0.0)
        group = [(f"d8_hold{t:g}", RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), 8.0).move(
            20.0 * h).hold(t).move(40.0 * h).depth_to(0.0)) for t in (0.0, 0.3)]
        runs = self.runs("dwell", group)
        for (case, _), run in zip(group, runs):
            prof = WidthProfile.of(run.ink(), np.zeros(2), h)
            w, _, _ = prof.steady(28.0, 36.0)
            self._add("dwell", case, "widest_over_W", prof.widest(5.0, 30.0) / w)
            self._add("dwell", case, "area_minus_no_hold_mm2", run.area_mm2() - runs[0].area_mm2())

    def lag_mm(self, d: float) -> float:
        """Dragged lag (mm) at depth d (mm); 0 for the kinematic model (its belly is on the handle axis)."""
        dragged = self._config.dragged
        if dragged is None:
            return 0.0
        return (dragged.lag_touch + dragged.k_lag * min(d * 1e-3, self._config.max_depth)) * 1e3

    def arc_case(self, turn: float, d: float, twist: bool = False) -> RowPath:
        """Contact path along heading 0 for ARC_LEG into the vertex at the origin, then ARC_LEG along -turn, samples
        SPACING apart, at depth d; handle rows from `ContactPathPlanner` (2 mm, `DEFAULT_ARC_THRESHOLD_DEG`) for the
        dragged model, the samples themselves for the kinematic one. Primed along heading 0, touch-down on the first
        row (the contact lands on the first sample). `twist`: the handle yaw turns by -turn over the arc rows, as the
        handle orbits the planted contact (GUO25 折笔: self-rotation equal to the turn)."""
        h1, h2 = view_dir(0.0), view_dir(-turn)
        n = int(round(ARC_LEG / SPACING))
        contact = np.vstack([np.arange(-n, 1)[:, None] * SPACING * h1, np.arange(1, n + 1)[:, None] * SPACING * h2])
        if self._config.dragged is None:
            handle, served = contact, np.arange(len(contact))
        else:
            lag = np.full(len(contact), self.lag_mm(d) * 1e-3)
            rows = ContactPathPlanner(SPACING * 1e-3, DEFAULT_ARC_THRESHOLD_DEG).handle_rows(
                world_m(contact), np.full(len(contact), d * 1e-3), lag)
            handle, served = view_mm(rows.handle_xy), rows.sample_of_row
        arc = np.r_[False, served[1:] == served[:-1]]
        path = RowPath().prime(0.0).air(handle[0]).touch(handle[0], d, "leg1")
        arc_rows = int(arc.sum())
        for k in range(1, len(handle)):
            label = "arc" if arc[k] else ("leg1" if served[k] <= n else "leg2")
            if twist and arc[k]:
                path.twist(-turn / arc_rows, 1, handle[k], label)
            else:
                path.rows_to(handle[k:k + 1], np.array([d]), label)
        return path.depth_to(0.0)

    def arc_measure(self, case: str, run: ProbeRun, turn: float, d: float, family: str = "arc") -> None:
        """Corner shape of a contact-path corner with profiles restricted to each leg's band (|offset| <= 1.5 d), so
        the other leg does not enter at turns near 180 deg: W (leg 1), outer cut, shoulder above leg 1 before the
        vertex, bend inscribed disc, belly growth during the arc, ink outside the round constant-width corner."""
        h1, h2 = view_dir(0.0), view_dir(-turn)
        n1, n2 = left_normal(h1), left_normal(h2)  # outer side of a clockwise turn
        ink = run.ink()

        def band(heading: np.ndarray, s0: float, s1: float) -> tuple[float, float]:
            st = np.stack([ink @ heading, ink @ left_normal(heading)], axis=1)
            sel = st[(np.abs(st[:, 1]) <= 1.5 * d) & (st[:, 0] >= s0) & (st[:, 0] < s1)]
            prof = WidthProfile.of(sel @ np.stack([heading, left_normal(heading)]), np.zeros(2), heading)
            w, _, hi = prof.steady(s0, s1)
            return w, hi

        w, hi1 = band(h1, -30.0, -20.0)
        _, hi2 = band(h2, 20.0, 30.0)
        mitre = np.linalg.solve(np.stack([n1, n2]), np.array([hi1, hi2]))
        b_out = (h1 - h2) / np.linalg.norm(h1 - h2)
        near = ink[np.linalg.norm(ink, axis=1) <= 2.0 * w]
        before = ink[(ink @ h1 >= -3.0 * w) & (ink @ h1 <= 0.0) & (ink @ n1 >= 0.0)]
        self._add(family, case, "W_mm", w)
        self._add(family, case, "outer_cut_over_W", float(mitre @ b_out - (near @ b_out).max()) / w)
        self._add(family, case, "shoulder1_over_W", float((before @ n1).max() - hi1) / w)
        s1 = np.clip(ink @ h1, -ARC_LEG, 0.0)
        s2 = np.clip(ink @ h2, 0.0, ARC_LEG)
        dist = np.minimum(np.linalg.norm(ink - s1[:, None] * h1, axis=1),
                          np.linalg.norm(ink - s2[:, None] * h2, axis=1))
        excess = (np.linalg.norm(ink, axis=1) <= 3.0 * w) & (dist > 0.5 * w + PX_MM)
        self._add(family, case, "excess_mm2", float(excess.sum()) * PX_MM * PX_MM)
        self._add(family, case, "excess_outer_mm2", float((excess & (ink @ b_out > 0.0)).sum()) * PX_MM * PX_MM)
        edt = ndimage.distance_transform_edt(run.mask) * PX_MM
        i, j = np.nonzero(run.mask)
        bend = np.linalg.norm(run.box.pixel_view(i, j), axis=1) <= w
        self._add(family, case, "bend_ratio", float(2.0 * edt[i[bend], j[bend]].max() / w))
        k_ss = steady_index(run, np.zeros(2), h1, -20.0)
        at_arc = np.nonzero(run.pressed & (run.label == "arc"))[0]
        belly = float(run.radius[at_arc].max()) if len(at_arc) else float(run.radius[k_ss])
        self._add(family, case, "belly_arc_over_steady", belly / float(run.radius[k_ss]))
        self._add(family, case, "arc_rows", float(len(at_arc)) / INK_SUBSTEPS)
        k_end = steady_index(run, np.zeros(2), h2, 10.0)
        on_path = np.isin(run.label, ("leg1", "arc", "leg2")) & (np.arange(len(run.label)) <= k_end)
        sel = np.nonzero(run.pressed & on_path)[0]
        c = run.centre[sel]
        off = np.minimum(np.linalg.norm(c - np.clip(c @ h1, -ARC_LEG, 0.0)[:, None] * h1, axis=1),
                         np.linalg.norm(c - np.clip(c @ h2, 0.0, ARC_LEG)[:, None] * h2, axis=1))
        self._add(family, case, "contact_off_path_max_mm", float(off.max()))

    def arc(self) -> None:
        for turn in ARC_TURNS:
            group = [(f"t{turn:g}_d{d:g}", self.arc_case(turn, d)) for d in ARC_DEPTHS]
            for (case, _), run, d in zip(group, self.runs("arc", group), ARC_DEPTHS):
                self.arc_measure(case, run, turn, d)

    def curve_case(self, radius: float, d: float) -> RowPath:
        """Handle on a counter-clockwise circle of `radius` (mm) about the origin, rows SPACING apart along the arc,
        CURVE_TURNS turns at depth d, primed along the start tangent (view 90)."""
        step = SPACING / radius
        phi = step * np.arange(int(math.ceil(CURVE_TURNS * 2.0 * math.pi / step)) + 1)
        xy = radius * np.stack([np.cos(phi), np.sin(phi)], axis=1)
        path = RowPath().prime(90.0).air(xy[0]).touch(xy[0], d, "curve")
        return path.rows_to(xy[1:], np.full(len(xy) - 1, d), "curve").depth_to(0.0)

    def curve(self) -> None:
        for d in CURVE_DEPTHS:
            group = [(f"rho{rho:g}_d{d:g}", self.curve_case(rho, d)) for rho in CURVE_RADII]
            for (case, _), run, rho in zip(group, self.runs("curve", group, keep=d == 8.0), CURVE_RADII):
                sel = np.nonzero(run.pressed & (run.label == "curve"))[0]
                phi = np.unwrap(np.arctan2(run.handle[sel, 1], run.handle[sel, 0]))
                phi = phi - phi[0]
                last = sel[phi >= (CURVE_TURNS - 0.25) * 2.0 * math.pi]
                ang = []
                for k in last:
                    f = math.atan2(run.handle[k, 1], run.handle[k, 0])
                    back = np.array([math.sin(f), -math.cos(f)])  # -motion of a counter-clockwise circle
                    inward = np.array([-math.cos(f), -math.sin(f)])
                    ang.append(math.degrees(math.atan2(float(run.u[k] @ inward), float(run.u[k] @ back))))
                lag = self.lag_mm(d)
                self._add("curve", case, "trail_inward_deg", float(np.mean(ang)))
                self._add("curve", case, "asin_r_over_rho_deg",
                          float(math.degrees(math.asin(min(1.0, lag / rho)))))
                cr = np.linalg.norm(run.centre[last], axis=1)
                self._add("curve", case, "contact_radius_mm", float(np.mean(cr)))

    def relift(self) -> None:
        h1 = view_dir(0.0)
        start = np.array([10.0, -20.0])
        for d in RELIFT_DEPTHS:
            group = []
            for heading in RELIFT_HEADINGS:
                h2 = view_dir(heading)
                p = RowPath().touch(-30.0 * h1, d, "s1").move(np.zeros(2), label="s1").depth_to(0.0).air(start).touch(
                    start, d, "s2").move(start + 30.0 * h2, label="s2").depth_to(0.0)
                group.append((f"d{d:g}_h{heading:g}", p))
            for (case, _), run, heading in zip(group, self.runs("relift", group, keep=d == 8.0), RELIFT_HEADINGS):
                h2 = view_dir(heading)
                s2 = np.nonzero(run.pressed & (run.label == "s2"))[0]
                before = int(np.nonzero(run.pressed[:s2[0]])[0][-1])
                self._add("relift", case, "change_across_lift_deg", angle_between_deg(run.u[before], run.u[s2[0]]))
                trav, ang = realign_trace(run, int(s2[0]) - 1, h2)
                for x in (0.0,) + REALIGN_TRAVEL:
                    self._add("relift", case, f"angle_after_{x:g}mm_deg", float(np.interp(x, trav, ang)))
                lag = self.lag_mm(d)
                if lag > 0.0:
                    self._add("relift", case, "tractrix_after_4mm_deg", tractrix_angle_deg(float(ang[0]), 4.0, lag))

    def twist(self) -> None:
        h = view_dir(0.0)
        for d in TWIST_DEPTHS:
            group = [(f"rest_d{d:g}_y{y:g}", RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).hold(
                0.1, "hold1").twist(y, 1).hold(0.1, "hold2").air(np.zeros(2))) for y in (0.0,) + TWIST_STEPS]
            runs = self.runs("twist", group, keep=False)
            for (case, _), run in zip(group, runs):
                k1 = int(np.nonzero(run.label == "hold1")[0][-1])
                k2 = int(np.nonzero(run.label == "hold2")[0][-1])
                self._add("twist", case, "u_turn_deg", signed_deg(run.u[k1], run.u[k2]))
                self._add("twist", case, "contact_turn_deg", signed_deg(run.centre[k1] - run.handle[k1],
                                                                       run.centre[k2] - run.handle[k2]))
                self._add("twist", case, "px_not_in_untwisted", float((run.mask & ~runs[0].mask).sum()))
            group = [(f"move_d{d:g}_y{y:g}", RowPath().prime(0.0).air(np.zeros(2)).touch(np.zeros(2), d).move(
                30.0 * h, label="drag1").twist(y, 1, 32.0 * h).move(62.0 * h, label="drag2").depth_to(0.0))
                for y in (0.0,) + TWIST_STEPS]
            runs = self.runs("twist", group, keep=d == 8.0)
            for (case, _), run, y in zip(group, runs, (0.0,) + TWIST_STEPS):
                start = int(np.nonzero(run.label == "twist")[0][-1])
                trav, ang = realign_trace(run, start, h)
                ang = np.r_[angle_between_deg(run.u[start], -h), ang]
                trav = np.r_[0.0, trav]
                for x in (0.0,) + REALIGN_TRAVEL:
                    self._add("twist", case, f"angle_after_{x:g}mm_deg", float(np.interp(x, trav, ang)))
                self._add("twist", case, "tractrix_after_4mm_deg", tractrix_angle_deg(float(ang[0]), 4.0,
                                                                                    max(self.lag_mm(d), 1e-9)))
                off = ang > 10.0
                self._add("twist", case, "realign10_mm", float(trav[np.nonzero(off)[0][-1]]) if off.any() else 0.0)
                prof = WidthProfile.of(run.ink(), np.zeros(2), h)
                _, lo, hi = prof.steady(10.0, 25.0)
                sel = (prof.s >= 25.0) & (prof.s <= 50.0)
                self._add("twist", case, "beyond_band_mm", float(max((prof.t_hi[sel] - hi).max(),
                                                                     (lo - prof.t_lo[sel]).max())))
        turn = 90.0
        h2 = view_dir(-turn)
        group = []
        for kind in ("plain", "hold", "twist_stop", "twist_move"):
            p = RowPath().prime(0.0).air(-40.0 * h).touch(-40.0 * h, 8.0).move(np.zeros(2), label="leg1")
            if kind == "hold":
                p.hold(TWIST_CORNER_ROWS / CONTROL_FREQ)
            elif kind == "twist_stop":
                p.twist(-turn, TWIST_CORNER_ROWS)
            elif kind == "twist_move":
                p.twist(-turn, TWIST_CORNER_ROWS, TWIST_CORNER_ROWS * SPACING * h2, label="leg2")
            group.append((f"corner_t90_d8_{kind}", p.move(40.0 * h2, label="leg2").depth_to(0.0)))
        runs = self.runs("twist", group)
        for (case, _), run in zip(group, runs):
            self.corner_measure(case, run, turn, "twist")
            self._add("twist", case, "px_not_in_plain", float((run.mask & ~runs[0].mask).sum()))
            self._add("twist", case, "px_of_plain_missing", float((runs[0].mask & ~run.mask).sum()))
        group = [("arc_t90_d8_plain", self.arc_case(90.0, 8.0)), ("arc_t90_d8_twist", self.arc_case(90.0, 8.0, True))]
        for (case, _), run in zip(group, self.runs("twist", group)):
            self.arc_measure(case, run, 90.0, 8.0, "twist")
        group = [(f"air_d8_y{y:g}", RowPath().prime(0.0).air(np.zeros(2)).twist(y, 2).touch(np.zeros(2), 8.0, "touch2")
                  .hold(0.1).air(np.zeros(2))) for y in (0.0, 90.0)]
        for (case, _), run in zip(group, self.runs("twist", group, keep=False)):
            t2 = int(np.nonzero(run.label == "touch2")[0][-1])
            before = int(np.nonzero(run.pressed[:t2])[0][-1])
            self._add("twist", case, "u_turn_across_lift_deg", signed_deg(run.u[before], run.u[t2]))

    def all(self) -> None:
        self.drag()
        self.press()
        self.release()
        self.corner()
        self.reversal()
        self.end_hold()
        self.return_stroke()
        self.taper()
        self.lift()
        self.dwell()
        self.arc()
        self.curve()
        self.relift()
        self.twist()


# ------------------------------------------------------------------------------------------------------ sweep

@dataclass(frozen=True)
class SweepRow:
    k_lag: float
    press_ratio: float
    press_time: float
    reversal_e2_contact_travel_mm: float
    reversal_e2_belly_max_over_steady: float
    reversal_e2_knob_asymmetry_mm: float
    reversal_e2_head_width_over_W: float
    reversal_e4_contact_travel_mm: float
    reversal_e4_belly_max_over_steady: float
    reversal_e4_knob_asymmetry_mm: float
    reversal_e4_head_width_over_W: float
    end_hold03_blob_over_W: float
    end_hold06_blob_over_W: float
    corner90_outer_cut_over_W: float
    corner90_realign10_mm: float
    corner90_angle_after_4mm_deg: float


class Sweep:
    def __init__(self, name: str, config: BrushConfig) -> None:
        self._name = name
        self._config = config

    def run(self) -> list[SweepRow]:
        rows = []
        base = self._config.dragged
        for k_lag in Sweep.axis(SWEEP_K_LAG, base.k_lag):
            for ratio in Sweep.axis(SWEEP_PRESS_RATIO, base.press_ratio):
                for press_time in Sweep.axis(SWEEP_PRESS_TIME, base.press_time):
                    dragged = replace(self._config.dragged, k_lag=k_lag, press_ratio=ratio, press_time=press_time)
                    rows.append(self._variant(replace(self._config, dragged=dragged), k_lag, ratio, press_time))
        return rows

    @staticmethod
    def axis(values: tuple[float, ...], configured: float) -> tuple[float, ...]:
        """The sweep values with the configured value added, sorted."""
        return tuple(sorted(set(values) | {configured}))

    def _variant(self, config: BrushConfig, k_lag: float, ratio: float, press_time: float) -> SweepRow:
        results = Results()
        m = Motions("v", config, results)
        group = [(f"e{e:g}", m.reversal_case(e, 8.0, True)) for e in (2.0, 4.0)]
        for (case, _), run in zip(group, m.runs("reversal", group, keep=False)):
            m.reversal_measure(case, run)
        group = [(f"hold{t:g}", m.end_case(8.0, t)) for t in (0.3, 0.6)]
        for (case, _), run in zip(group, m.runs("end_hold", group, keep=False)):
            m.end_measure(case, run, 40.0)
        group = [("plain", m.corner_case(90.0, 8.0, "plain"))]
        for (case, _), run in zip(group, m.runs("corner", group, keep=False)):
            m.corner_measure(case, run, 90.0)
        g = results.get
        return SweepRow(
            k_lag=k_lag, press_ratio=ratio, press_time=press_time,
            reversal_e2_contact_travel_mm=g("v", "reversal", "e2", "contact_travel_reverse_mm"),
            reversal_e2_belly_max_over_steady=g("v", "reversal", "e2", "belly_max_over_steady"),
            reversal_e2_knob_asymmetry_mm=g("v", "reversal", "e2", "knob_asymmetry_mm"),
            reversal_e2_head_width_over_W=g("v", "reversal", "e2", "head_width_over_W"),
            reversal_e4_contact_travel_mm=g("v", "reversal", "e4", "contact_travel_reverse_mm"),
            reversal_e4_belly_max_over_steady=g("v", "reversal", "e4", "belly_max_over_steady"),
            reversal_e4_knob_asymmetry_mm=g("v", "reversal", "e4", "knob_asymmetry_mm"),
            reversal_e4_head_width_over_W=g("v", "reversal", "e4", "head_width_over_W"),
            end_hold03_blob_over_W=g("v", "end_hold", "hold0.3", "blob_over_W"),
            end_hold06_blob_over_W=g("v", "end_hold", "hold0.6", "blob_over_W"),
            corner90_outer_cut_over_W=g("v", "corner", "plain", "outer_cut_over_W"),
            corner90_realign10_mm=g("v", "corner", "plain", "realign10_mm"),
            corner90_angle_after_4mm_deg=g("v", "corner", "plain", "angle_after_4mm_deg"))


# ------------------------------------------------------------------------------------------------------ lean

class OutlineGeometry:
    """Measures of one convex footprint outline (view mm, counter-clockwise)."""

    @staticmethod
    def chords(poly: np.ndarray, along: np.ndarray, across: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """(M,) length along `along` of the outline's section by each line {p . across = offset}, 0 outside."""
        a = poly @ along
        b = poly @ across
        a2, b2 = np.roll(a, -1), np.roll(b, -1)
        out = np.zeros(len(offsets))
        for k, v in enumerate(offsets):
            cross = (b - v) * (b2 - v) <= 0.0
            cross &= b != b2
            if not cross.any():
                continue
            w = (v - b[cross]) / (b2[cross] - b[cross])
            hits = a[cross] + w * (a2[cross] - a[cross])
            out[k] = float(hits.max() - hits.min())
        return out

    @staticmethod
    def side(poly: np.ndarray, normal: np.ndarray, tip: np.ndarray) -> tuple[float, float]:
        """At the outline's extreme point along `normal`: 1 if it is the bristle tip (vertex 0 equal to `tip`), else 0,
        and the outline's local radius there (mm): 0 at the tip corner, otherwise the circumradius of three
        consecutive belly vertices centred on the extreme vertex, or ending at it when it is a tangent point next to
        the tip."""
        k = int(np.argmax(poly @ normal))
        hull = float(np.linalg.norm(poly[0] - tip)) < 1e-9
        if k == 0 and hull:
            return 1.0, 0.0
        m = len(poly)
        if hull and k == 1:
            k = 2
        elif hull and k == m - 1:
            k = m - 2
        p, q, r = poly[(k - 1) % m], poly[k], poly[(k + 1) % m]
        area2 = abs(float((q - p)[0] * (r - p)[1] - (q - p)[1] * (r - p)[0]))
        if area2 == 0.0:
            return 0.0, float("inf")
        return 0.0, float(np.linalg.norm(q - p) * np.linalg.norm(r - q) * np.linalg.norm(r - p) / (2.0 * area2))

    @staticmethod
    def edge_rise(poly: np.ndarray, heading: np.ndarray, normal: np.ndarray) -> float:
        """Distance (mm) from the outline's extreme along `normal` inwards to the first offset at which the chord along
        `heading`, the contact time of a steady drag along `heading` at that offset, reaches half its largest value."""
        b = poly @ normal
        offsets = np.arange(b.max(), b.min(), -0.01)
        ch = OutlineGeometry.chords(poly, heading, normal, offsets)
        return float(b.max() - offsets[int(np.argmax(ch >= 0.5 * ch.max()))])

    @staticmethod
    def centroid(poly: np.ndarray) -> np.ndarray:
        """(2,) area centroid of the polygon."""
        x, y = poly[:, 0], poly[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y2 - x2 * y
        area = 0.5 * float(cr.sum())
        return np.array([float(((x + x2) * cr).sum()), float(((y + y2) * cr).sum())]) / (6.0 * area)

    @staticmethod
    def area(poly: np.ndarray) -> float:
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))


class LeanMotions:
    """Leaned-handle cases of one dragged configuration (`--lean`): static footprints, probe strokes and dots.
    Lean relations are view directions of the handle's top; values into `results` (family `lean_static`,
    `lean_stroke`, `lean_dot`), runs kept per family for images."""

    def __init__(self, name: str, config: BrushConfig, results: Results) -> None:
        self.name = name
        self._config = config
        self._prober = Prober(config)
        self._results = results
        self.sheets: dict[str, list[tuple[str, ProbeRun]]] = {f: [] for f in LEAN_FAMILIES}

    def _add(self, family: str, case: str, quantity: str, value: float) -> None:
        self._results.add(self.name, family, case, quantity, value)

    def _runs(self, family: str, cases: list[tuple[str, RowPath]], margin: float) -> list[ProbeRun]:
        box = Box.around([p for _, p in cases], margin)
        runs = [self._prober.run(p, box) for _, p in cases]
        self.sheets[family].extend((c, r) for (c, _), r in zip(cases, runs))
        return runs

    def all(self) -> None:
        self.static()
        self.strokes()
        self.dots()

    def static(self) -> None:
        """Touch-down at depth d from the reset deflection u0 (view `init_angle_deg`), the handle's top leaning at
        psi from -u0 (psi 0: away from the tip, WM21's static press; 180: over the tip), lifted after 0 or 0.3 s."""
        u0_deg = self._config.dragged.init_angle_deg
        for d in LEAN_STATIC_DEPTHS:
            for psi in LEAN_RELATIVE:
                holds = LEAN_STATIC_HOLDS if d == 8.0 else (0.0,)
                cases = [(f"d{d:g}_psi{psi:g}_hold{t:g}_b{b:g}",
                          RowPath(b, u0_deg + 180.0 + psi).touch(np.zeros(2), d).hold(t).air(np.zeros(2)))
                         for t in holds for b in LEAN_DEGS]
                for (case, path), run in zip(cases, self._runs("lean_static", cases, LEAN_STATIC_MARGIN)):
                    self.static_measure(case, run, path)

    def static_measure(self, case: str, run: ProbeRun, path: RowPath) -> None:
        k = int(np.nonzero(run.pressed)[0][-1])
        poly, c, u, tip = run.polygons[k], run.centre[k], run.u[k], run.tip[k]
        n = left_normal(u)
        t = view_dir(path.lean_azimuth)
        rel = poly - c
        length = float(np.ptp(poly @ u))
        width = float(np.ptp(poly @ n))
        f = "lean_static"
        self._add(f, case, "tip_from_away_deg", angle_between_deg(u, -t) if path.lean > 0.0 else 0.0)
        self._add(f, case, "length_mm", length)
        self._add(f, case, "width_mm", width)
        self._add(f, case, "L_over_W", length / width)
        self._add(f, case, "reach_mm", float(np.linalg.norm(tip - c)))
        self._add(f, case, "root_mm", float((-rel @ u).max()))
        left, right = float((rel @ n).max()), float((-rel @ n).max())
        self._add(f, case, "half_left_mm", left)
        self._add(f, case, "half_right_mm", right)
        self._add(f, case, "asym_across", (left - right) / width)
        g = OutlineGeometry.centroid(poly) - c
        self._add(f, case, "centroid_along_mm", float(g @ u))
        self._add(f, case, "centroid_across_mm", float(g @ n))
        self._add(f, case, "lean_side_mm", float((rel @ t).max()))
        self._add(f, case, "far_side_mm", float((-rel @ t).max()))
        stations = np.arange((poly @ u).max(), (poly @ u).min(), -0.01)
        ch = OutlineGeometry.chords(poly, n, u, stations)
        self._add(f, case, "widest_from_tip", float((stations[0] - stations[int(np.argmax(ch))]) / length))
        hull_tip = float(np.linalg.norm(poly[0] - tip)) < 1e-9
        half = float("nan")
        if hull_tip:
            half = 0.5 * angle_between_deg(poly[1] - poly[0], poly[-1] - poly[0])
        self._add(f, case, "tip_half_angle_deg", half)
        self._add(f, case, "area_mm2", OutlineGeometry.area(poly))
        self._add(f, case, "ink_L_mm", float(np.ptp(run.ink() @ u)) + PX_MM)
        self._add(f, case, "ink_W_mm", float(np.ptp(run.ink() @ n)) + PX_MM)

    @staticmethod
    def across_dir(heading_deg: float) -> np.ndarray:
        """The normal of the heading nearer to the writer's lower right (view `ACROSS_VIEW_DEG`)."""
        n = left_normal(view_dir(heading_deg))
        return n if float(n @ view_dir(ACROSS_VIEW_DEG)) >= 0.0 else -n

    def relation_azimuth(self, heading_deg: float, relation: str) -> float:
        """View angle of the lean for a relation to the stroke heading: along (top forward), against, across (towards
        `across_dir`)."""
        if relation == "along":
            return heading_deg
        if relation == "against":
            return heading_deg + 180.0
        return view_angle_deg(LeanMotions.across_dir(heading_deg))

    def strokes(self) -> None:
        """Primed straight strokes of `LEAN_STROKE_LENGTH` from the origin: touch-down at d, 0.1 s hold, travel, rise in
        place; leans along, against and across the heading."""
        for stroke, heading in LEAN_STROKES:
            h = view_dir(heading)
            for d in LEAN_STROKE_DEPTHS:
                cases = []
                for relation in LEAN_RELATIONS:
                    for b in LEAN_STROKE_DEGS:
                        if b == 0.0 and relation != LEAN_RELATIONS[0]:
                            continue
                        path = RowPath(b, self.relation_azimuth(heading, relation)).prime(heading).air(
                            np.zeros(2)).touch(np.zeros(2), d).hold(0.1).move(LEAN_STROKE_LENGTH * h,
                                                                             label="drag").depth_to(0.0)
                        cases.append((f"{stroke}_d{d:g}_{relation if b > 0.0 else 'vertical'}_b{b:g}", path))
                runs = self._runs("lean_stroke", cases, LEAN_STROKE_MARGIN)
                for (case, path), run in zip(cases, runs):
                    self.stroke_measure(case, run, path, heading, d)

    def stroke_measure(self, case: str, run: ProbeRun, path: RowPath, heading: float, d: float) -> None:
        f = "lean_stroke"
        h = view_dir(heading)
        nl = left_normal(h)
        side_n = LeanMotions.across_dir(heading)  # the across side; positive offsets towards it
        sign = float(side_n @ nl)
        ink = run.ink()
        prof = WidthProfile.of(ink, np.zeros(2), h)
        w, lo, hi = prof.steady(*LEAN_STEADY)
        near_edge, far_edge = (hi, lo) if sign > 0.0 else (-lo, -hi)
        anchor_off = math.tan(math.radians(path.lean)) * d * float(view_dir(path.lean_azimuth) @ side_n)
        self._add(f, case, "W_mm", w)
        self._add(f, case, "W_over_d", w / d)
        self._add(f, case, "edge_across_side_mm", near_edge - anchor_off)
        self._add(f, case, "edge_far_side_mm", -far_edge + anchor_off)
        sel = np.nonzero(run.pressed & (run.label == "drag") & ((run.handle @ h) >= LEAN_STEADY[0])
                         & ((run.handle @ h) < LEAN_STEADY[1]))[0]
        self._add(f, case, "delta_deg", float(np.median([signed_deg(-h, run.u[k]) for k in sel])))
        k = steady_index(run, np.zeros(2), h, 0.5 * (LEAN_STEADY[0] + LEAN_STEADY[1]))
        poly = run.polygons[k]
        for tag, normal in (("across_side", side_n), ("far_side", -side_n)):
            is_tip, radius = OutlineGeometry.side(poly, normal, run.tip[k])
            self._add(f, case, f"{tag}_is_tip", is_tip)
            self._add(f, case, f"{tag}_radius_mm", radius)
            self._add(f, case, f"{tag}_rise_mm", OutlineGeometry.edge_rise(poly, h, normal))
        main = prof.s > -LEAN_STROKE_LENGTH
        s_head, s_tail = float(prof.s[main].min()), float(prof.s[main].max())
        for tag, edge, steady in (("across_side", prof.t_hi if sign > 0.0 else -prof.t_lo, near_edge),
                                  ("far_side", -prof.t_lo if sign > 0.0 else prof.t_hi, -far_edge)):
            ok = main & (np.abs(edge - steady) <= LEAN_EDGE_TOL * w)
            first = float(prof.s[ok].min()) if ok.any() else float("nan")
            last = float(prof.s[ok].max()) if ok.any() else float("nan")
            head = main & (prof.s <= s_head + LEAN_END_SPAN * w)
            tail = main & (prof.s >= s_tail - LEAN_END_SPAN * w)
            self._add(f, case, f"{tag}_head_corner_over_W", (first - s_head) / w)
            self._add(f, case, f"{tag}_tail_corner_over_W", (s_tail - last) / w)
            self._add(f, case, f"{tag}_head_over_W", float((edge[head] - steady).max()) / w)
            self._add(f, case, f"{tag}_tail_over_W", float((edge[tail] - steady).max()) / w)
        self._add(f, case, "head_blob_over_W", prof.widest(s_head, s_head + 1.5 * w) / w)
        self._add(f, case, "tail_blob_over_W", prof.widest(s_tail - 1.5 * w, s_tail) / w)

    def dots(self) -> None:
        """点: primed along `LEAN_DOT_HEADING`, touch-down at 2 mm, 4 mm along the heading while pressing to d over
        2 rows, `LEAN_DOT_HOLD` s held, rise in place; leans along, against and across the heading."""
        h = view_dir(LEAN_DOT_HEADING)
        d = LEAN_DOT_DEPTH
        cases = []
        for relation in LEAN_RELATIONS:
            for b in LEAN_STROKE_DEGS:
                if b == 0.0 and relation != LEAN_RELATIONS[0]:
                    continue
                path = RowPath(b, self.relation_azimuth(LEAN_DOT_HEADING, relation)).prime(LEAN_DOT_HEADING).air(
                    np.zeros(2)).touch(np.zeros(2), 2.0).move(4.0 * h, d, rows=2, label="press").hold(
                    LEAN_DOT_HOLD).depth_to(0.0)
                cases.append((f"dot_d{d:g}_{relation if b > 0.0 else 'vertical'}_b{b:g}", path))
        for (case, _), run in zip(cases, self._runs("lean_dot", cases, LEAN_STATIC_MARGIN)):
            ink = run.ink()
            g = ink.mean(axis=0)
            _, _, vt = np.linalg.svd(ink - g, full_matrices=False)
            axis = vt[0]
            length = float(np.ptp(ink @ axis)) + PX_MM
            width = float(np.ptp(ink @ left_normal(axis))) + PX_MM
            f = "lean_dot"
            self._add(f, case, "length_mm", length)
            self._add(f, case, "width_mm", width)
            self._add(f, case, "L_over_W", length / width)
            self._add(f, case, "area_mm2", run.area_mm2())
            self._add(f, case, "axis_view_deg", view_angle_deg(axis) % 180.0)
            self._add(f, case, "centroid_along_mm", float(g @ h))
            self._add(f, case, "centroid_across_mm", float(g @ LeanMotions.across_dir(LEAN_DOT_HEADING)))


class LeanSheet:
    """Tiles of the lean runs: ink grey, the contact path red, the anchor path blue, the last footprint (static,
    dots) or the steady footprint (strokes) outlined in orange, the bristle tip green."""

    @staticmethod
    def tile(case: str, run: ProbeRun, scale: int) -> Image.Image:
        img = Image.fromarray(np.where(run.mask, 70, 250).astype(np.uint8)).convert("RGB")
        img = img.resize((img.width // scale, img.height // scale), Image.Resampling.BOX)
        draw = ImageDraw.Draw(img)
        box = run.box

        def px(p: np.ndarray) -> list[tuple[float, float]]:
            return [((q[0] - box.lo[0]) * PX_PER_MM / scale, (box.hi[1] - q[1]) * PX_PER_MM / scale) for q in p]

        sel = run.pressed & (run.label != "prime")
        for seg in Sheet._segments(sel):
            if len(seg) > 1:
                draw.line(px(run.centre[seg]), fill=(220, 40, 40), width=2)
                draw.line(px(run.anchor[seg]), fill=(40, 90, 220), width=1)
        idx = np.nonzero(sel)[0]
        drag = np.nonzero(sel & (run.label == "drag"))[0]
        k = int(drag[len(drag) // 2]) if len(drag) else int(idx[-1])
        pts = px(run.polygons[k])
        draw.line(pts + pts[:1], fill=(240, 140, 0), width=1)
        (x, y), = px(run.tip[k:k + 1])
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(30, 160, 60))
        draw.text((4, 4), case, fill=(0, 0, 0))
        return img


class LeanReport:
    @staticmethod
    def table(results: Results, name: str, family: str, quantities: tuple[str, ...]) -> str:
        cases = list(dict.fromkeys(v.case for v in results.values() if v.config == name and v.family == family))
        lines = [f"\n{family}: {name}\n", "| case | " + " | ".join(quantities) + " |",
                 "|---|" + "---|" * len(quantities)]
        for case in cases:
            lines.append(f"| {case} | " + " | ".join(f"{results.get(name, family, case, q):.3f}" for q in quantities)
                         + " |")
        return "\n".join(lines) + "\n"

    @staticmethod
    def wm21(h: float) -> str:
        """WM21 Eq. 3 at depth h (mm): tip, root and half-width at alpha 0 / 5 / 10 deg and their ratios to 0 deg."""
        lt = [0.2055 * h + 0.0405 * a + 0.4814 for a in (0.0, 5.0, 10.0)]
        lh = [0.0011 * h * h + 0.0048 * a + 0.2407 for a in (0.0, 5.0, 10.0)]
        lr = [0.0575 * h + 0.0097 * a + 0.4134 for a in (0.0, 5.0, 10.0)]
        rows = [f"\nWM21 Eq. 3 at h {h:g} mm (alpha 0 / 5 / 10 deg; units of L not stated):",
                "tip Lt " + " / ".join(f"{v:.4f} ({v / lt[0]:.3f})" for v in lt),
                "root Lh " + " / ".join(f"{v:.4f} ({v / lh[0]:.3f})" for v in lh),
                "half-width Lr " + " / ".join(f"{v:.4f} ({v / lr[0]:.3f})" for v in lr),
                "(Lt + Lh) / (2 Lr) " + " / ".join(f"{(a + b) / (2.0 * c):.3f}" for a, b, c in zip(lt, lh, lr))]
        return "\n".join(rows) + "\n"


LEAN_STATIC_QUANTITIES: tuple[str, ...] = (
    "tip_from_away_deg", "length_mm", "width_mm", "L_over_W", "reach_mm", "root_mm", "half_left_mm", "half_right_mm",
    "asym_across", "centroid_along_mm", "centroid_across_mm", "lean_side_mm", "far_side_mm", "widest_from_tip",
    "tip_half_angle_deg", "area_mm2")
LEAN_STROKE_QUANTITIES: tuple[str, ...] = (
    "W_over_d", "delta_deg", "edge_across_side_mm", "edge_far_side_mm", "across_side_is_tip", "across_side_radius_mm",
    "across_side_rise_mm", "far_side_is_tip", "far_side_radius_mm", "far_side_rise_mm",
    "across_side_head_corner_over_W", "far_side_head_corner_over_W", "across_side_tail_corner_over_W",
    "far_side_tail_corner_over_W", "across_side_head_over_W", "far_side_head_over_W", "across_side_tail_over_W",
    "far_side_tail_over_W", "head_blob_over_W", "tail_blob_over_W")
LEAN_DOT_QUANTITIES: tuple[str, ...] = (
    "length_mm", "width_mm", "L_over_W", "area_mm2", "axis_view_deg", "centroid_along_mm", "centroid_across_mm")


def lean_main(configs: dict[str, BrushConfig], out: Path) -> None:
    """`--lean`: the lean families of every dragged configuration; `lean.csv`, `lean.md` and per family
    `<family>_<config>.png` and `<family>_compare.png`."""
    results = Results()
    sheets: dict[str, dict[str, list[tuple[str, ProbeRun]]]] = {}
    for name, config in configs.items():
        if config.dragged is None:
            print(f"{name}: kinematic model, no lean")
            continue
        t0 = time.perf_counter()
        motions = LeanMotions(name, config, results)
        motions.all()
        sheets[name] = motions.sheets
        print(f"{name}: lean families, {time.perf_counter() - t0:.1f} s")
    Report.write_values(results, out / "lean.csv")
    text = LeanReport.wm21(8.0) + LeanReport.wm21(14.0)
    text += ("\nCCD-BSM pressed footprints (10 photos, tilt not given): length / width 1.4-1.7 (median 1.56), widest "
             "at 0.69-0.79 of the length from the tip, tip half-angle 15-33 deg\n")
    for name in sheets:
        text += LeanReport.table(results, name, "lean_static", LEAN_STATIC_QUANTITIES)
        text += LeanReport.table(results, name, "lean_stroke", LEAN_STROKE_QUANTITIES)
        text += LeanReport.table(results, name, "lean_dot", LEAN_DOT_QUANTITIES)
    (out / "lean.md").write_text(text)
    for family, scale, columns in (("lean_static", 2, len(LEAN_DEGS)), ("lean_stroke", IMAGE_SCALE, 7),
                                   ("lean_dot", 2, 7)):
        grids = []
        for name in sheets:
            tiles = [LeanSheet.tile(case, run, scale) for case, run in sheets[name][family]]
            rows = [tiles[i:i + columns] for i in range(0, len(tiles), columns)]
            grid = Sheet.grid(rows, [f"{family}: {name}"] * len(rows))
            grid.save(out / f"{family}_{name}.png")
            grids.append(grid)
        if len(grids) > 1:
            width = max(g.width for g in grids)
            sheet = Image.new("RGB", (width, sum(g.height for g in grids)), (255, 255, 255))
            y = 0
            for g in grids:
                sheet.paste(g, (0, y))
                y += g.height
            sheet.save(out / f"{family}_compare.png")
    print(text)


# ------------------------------------------------------------------------------------------------------ images

class Sheet:
    """Tiles of a family's runs: ink grey, contact path red, handle path blue on top, at PX_PER_MM / IMAGE_SCALE."""

    @staticmethod
    def tile(case: str, run: ProbeRun) -> Image.Image:
        img = Image.fromarray(np.where(run.mask, 70, 250).astype(np.uint8)).convert("RGB")
        img = img.resize((img.width // IMAGE_SCALE, img.height // IMAGE_SCALE), Image.Resampling.BOX)
        draw = ImageDraw.Draw(img)
        box = run.box

        def px(p: np.ndarray) -> list[tuple[float, float]]:
            return [((q[0] - box.lo[0]) * PX_PER_MM / IMAGE_SCALE, (box.hi[1] - q[1]) * PX_PER_MM / IMAGE_SCALE)
                    for q in p]

        for seg in Sheet._segments(run.pressed & (run.label != "prime")):
            if len(seg) > 1:
                draw.line(px(run.centre[seg]), fill=(220, 40, 40), width=3)
                draw.line(px(run.handle[seg]), fill=(40, 90, 220), width=1)
        draw.text((4, 4), case, fill=(0, 0, 0))
        return img

    @staticmethod
    def _segments(sel: np.ndarray) -> list[np.ndarray]:
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            return []
        return np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)

    @staticmethod
    def grid(rows: list[list[Image.Image]], titles: list[str]) -> Image.Image:
        cw = max(t.width for r in rows for t in r)
        ch = max(t.height for r in rows for t in r)
        head = 16
        cols = max(len(r) for r in rows)
        out = Image.new("RGB", (cols * (cw + 4), len(rows) * (ch + head + 4)), (255, 255, 255))
        draw = ImageDraw.Draw(out)
        for i, (r, title) in enumerate(zip(rows, titles)):
            y = i * (ch + head + 4)
            draw.text((4, y + 2), title, fill=(0, 0, 0))
            for j, t in enumerate(r):
                out.paste(t, (j * (cw + 4), y + head))
        return out


# ------------------------------------------------------------------------------------------------------ report

@dataclass(frozen=True)
class Cell:
    label: str
    case: str
    quantity: str


@dataclass(frozen=True)
class SummaryItem:
    behaviour: str
    evidence: str  # "fig." marks values read from a published figure
    family: str
    cells: tuple[Cell, ...]


def cells(quantity: str, pairs: tuple[tuple[str, str], ...]) -> tuple[Cell, ...]:
    """Cells of one quantity from (label, case) pairs."""
    return tuple(Cell(label, case, quantity) for label, case in pairs)


SUMMARY: tuple[SummaryItem, ...] = (
    SummaryItem("Width per depth, W / d (heading 0)", "slopes 0.28-2; most 0.75-1.17 (WANG20 fig., LIN20, ZIN23, "
                "ARTS18 fig.)", "drag", cells("W_over_d", tuple((f"d{d:g}", f"h0_d{d:g}") for d in (1, 2, 4, 8, 14)))),
    SummaryItem("Width per depth, W / d (heading 270)", "isotropic for a vertical, non-rotating handle", "drag",
                cells("W_over_d", tuple((f"d{d:g}", f"h270_d{d:g}") for d in (1, 4, 14)))),
    SummaryItem("Dragged footprint length / width", "LO06 steady ellipse 1.5-2.3 (derived)", "drag",
                cells("footprint_L_over_W", (("d2", "h0_d2"), ("d8", "h0_d8")))),
    SummaryItem("Static footprint length / width (d 8)", "CCD-BSM pressed 1.56 [1.4, 1.7]", "press",
                cells("L_over_W", (("touch", "d8_hold0"), ("0.15 s", "d8_hold0.15"), ("0.3 s", "d8_hold0.3"),
                                   ("0.6 s", "d8_hold0.6"), ("plunge", "d8_plunge")))),
    SummaryItem("Static footprint width (d 8), mm", "pressed 1.4-2.9 x dragged width (LIN20 derived); ZIN23 blob",
                "press", cells("width_mm", (("touch", "d8_hold0"), ("0.3 s", "d8_hold0.3"), ("0.6 s", "d8_hold0.6"),
                                            ("plunge", "d8_plunge")))),
    SummaryItem("Static footprint: ink past the handle axis away from the tip, mm", "LIN20: front 0.3-2.0 mm ahead "
                "of the handle right after pressing (z 1-3 mm)", "press",
                cells("front_past_handle_mm", (("d2 touch", "d2_hold0"), ("d2 0.6 s", "d2_hold0.6"),
                                               ("d8 touch", "d8_hold0"), ("d8 0.6 s", "d8_hold0.6")))),
    SummaryItem("Contact lag |contact - handle|, mm", "KAR24 force centre ~3 -> 13 mm over z 0-10 (fig.); LIN20 "
                "tractrix ~1-3 mm at z 1 (fig.)", "drag",
                cells("lag_mm", tuple((f"d{d:g}", f"h0_d{d:g}") for d in (1, 2, 4, 8, 14)))),
    SummaryItem("Footprint front behind the handle, mm", "LIN20 1.2-2.2 mm at z 1-3", "drag",
                cells("front_behind_handle_mm", (("d1", "h0_d1"), ("d2", "h0_d2"), ("d3", "h0_d3")))),
    SummaryItem("Handle to bristle tip, mm", "KAR24 ~1 -> 18 mm over z 0-10 (fig.)", "drag",
                cells("handle_to_tip_mm", (("d2", "h0_d2"), ("d4", "h0_d4"), ("d10", "h0_d10")))),
    SummaryItem("Width stabilises after a 1 s press, handle travel mm", "LIN20 3 / 5 / 6 mm at z 1 / 2 / 3",
                "release", cells("stabilise_travel_mm", tuple((f"d{d:g}", f"d{d:g}") for d in RELEASE_DEPTHS))),
    SummaryItem("First / steady footprint width after the press", "LIN20 initial / steady 1.4-2.9 (derived)",
                "release", cells("first_over_steady_width", tuple((f"d{d:g}", f"d{d:g}") for d in RELEASE_DEPTHS))),
    SummaryItem("90 deg turn at d 1: angle from trailing after 1 / 2 / 4 / 7 / 12 mm, deg", "LIN20 Fig. 18 (fig.) "
                "pen 1 ~75 / 52 / 29 / 12 / 0; pen 2 37 / 22 / ~0 / 0 / 0", "corner",
                tuple(Cell(f"{x:g}", "t90_d1_plain", f"angle_after_{x:g}mm_deg") for x in REALIGN_TRAVEL)),
    SummaryItem("90 deg turn at d 8: angle from trailing after 1 / 2 / 4 / 7 / 12 mm, deg", "-", "corner",
                tuple(Cell(f"{x:g}", "t90_d8_plain", f"angle_after_{x:g}mm_deg") for x in REALIGN_TRAVEL)),
    SummaryItem("90 deg re-alignment to within 10 deg of final, mm", "grows with the lag r(z) (KAR24 tractrix: "
                "2.43 r)", "corner", cells("realign10_mm", tuple((f"d{d:g}", f"t90_d{d:g}_plain")
                                                                 for d in CORNER_DEPTHS))),
    SummaryItem("Final bristle angle from trailing on leg 2, deg", "0 for a vertical non-rotating handle (LIN20, "
                "KAR24)", "corner", cells("final_from_trailing_deg", (("d4", "t90_d4_plain"), ("d8", "t90_d8_plain")))),
    SummaryItem("Pursuit step dependence: re-alignment (d 8), mm", "-", "corner",
                cells("realign10_mm", (("1 mm rows", "t90_d8_plain_sp1"), ("2 mm", "t90_d8_plain"),
                                       ("4 mm", "t90_d8_plain_sp4")))),
    SummaryItem("90 deg corner outer cut / W (d 8)", "BCSS 横折 0.58 [0.36, 0.86] W inside the mitre", "corner",
                cells("outer_cut_over_W", tuple((t, f"t90_d8_{t}") for t in CORNER_TECHNIQUES))),
    SummaryItem("90 deg corner shoulder beyond the 横 top edge / W (d 8)", "BCSS 0.06 W", "corner",
                cells("shoulder1_over_W", tuple((t, f"t90_d8_{t}") for t in CORNER_TECHNIQUES))),
    SummaryItem("Corner ink not in the plain corner, px (d 8, 400 px = 1 mm2)", "顿 / 提-转-按 / back-move change the "
                "corner; kinematic ink is a subset of plain (evidence doc)", "corner",
                cells("px_not_in_plain", tuple((f"{a:g} {t}", f"t{a:g}_d8_{t}") for a in CORNER_TURNS
                                               for t in CORNER_TECHNIQUES[1:]))),
    SummaryItem("Reversal (d 8, primed): contact travel during the back-move, mm", "KAR24: contact holds under "
                "compression", "reversal", cells("contact_travel_reverse_mm",
                                                 tuple((f"e{e:g}", f"d8_primed_e{e:g}") for e in REVERSES[1:]))),
    SummaryItem("Reversal (d 8, primed): head belly max / steady", "KAR24: blends toward the pressed footprint",
                "reversal", cells("belly_max_over_steady", tuple((f"e{e:g}", f"d8_primed_e{e:g}") for e in REVERSES))),
    SummaryItem("Reversal (d 8, primed): ink beyond the band, larger side / one-sided part, mm", "no sideways knob "
                "(KAR24: the tip still points away from the root)", "reversal",
                tuple(Cell(f"e{e:g}", f"d8_primed_e{e:g}", q) for e in REVERSES
                      for q in ("knob_mm", "knob_asymmetry_mm"))),
    SummaryItem("Reversal (d 8, reset deflection): larger side / one-sided part, mm", "kinematic in the evidence "
                "doc: knob 2.1 / 3.3 / 4.4 mm at e 1 / 2 / 4", "reversal",
                tuple(Cell(f"e{e:g}", f"d8_reset_e{e:g}", q) for e in REVERSES
                      for q in ("knob_mm", "knob_asymmetry_mm"))),
    SummaryItem("Reversal (d 8, primed): head width / W", "BCSS 横 head widest 1.04 [0.92, 1.16] W", "reversal",
                cells("head_width_over_W", tuple((f"e{e:g}", f"d8_primed_e{e:g}") for e in REVERSES))),
    SummaryItem("Reversal (d 2, primed): contact travel / one-sided part, mm", "-", "reversal",
                (Cell("e2 travel", "d2_primed_e2", "contact_travel_reverse_mm"),
                 Cell("e4 travel", "d2_primed_e4", "contact_travel_reverse_mm"),
                 Cell("e2", "d2_primed_e2", "knob_asymmetry_mm"), Cell("e4", "d2_primed_e4", "knob_asymmetry_mm"))),
    SummaryItem("Back-move past the held contact (primed): one-sided part, mm", "no sideways knob", "reversal",
                tuple(Cell(f"d{d:g} e{e:g} off{o:g}", f"d{d:g}_primed_e{e:g}_off{o:g}", "knob_asymmetry_mm")
                      for d, e in REVERSAL_CROSSING for o in CROSSING_OFFSETS)),
    SummaryItem("Held press at a stroke end (d 8): end blob / W", "IJCAI18 0.3-0.6 s hold -> 1.3-1.95 W; BCSS 横 "
                "tail 1.27 [1.10, 1.46]", "end_hold", cells("blob_over_W", tuple((f"{t:g} s", f"d8_hold{t:g}")
                                                                               for t in END_HOLDS))),
    SummaryItem("Held press at a stroke end (d 4): end blob / W", "as above", "end_hold",
                cells("blob_over_W", (("0 s", "d4_hold0"), ("0.3 s", "d4_hold0.3"), ("0.6 s", "d4_hold0.6")))),
    SummaryItem("Deflection change across a lift, deg", "KAR24: deflection persists (hysteresis)", "lift",
                cells("change_deg", (("rise", "rise_air"), ("出锋", "taper_air")))),
    SummaryItem("出锋 (d 8): ink end minus the handle lift point E, mm", "the tip trails: ink continues behind the "
                "lifting handle", "taper", cells("ink_end_minus_E_mm", tuple((f"l{x:g}", f"d8_l{x:g}")
                                                                              for x in TAPERS))),
    SummaryItem("出锋 (d 8): taper length / W", "BCSS 撇 tail 1.89 [1.63, 2.27] W; 悬针 1.5-2 W (IJCAI18)", "taper",
                cells("taper_over_W", tuple((f"l{x:g}", f"d8_l{x:g}") for x in TAPERS))),
    SummaryItem("回锋 (d 8): ink not in the plain lift, px", "back-moves of 0.15-2 W at 横 ends (IJCAI18); kinematic: "
                "tail unchanged (evidence doc)", "return",
                cells("px_not_in_plain", tuple((k, f"d8_{k}") for k in RETURNS[1:]))),
    SummaryItem("回锋 (d 8): end blob / W", "BCSS 横 tail 1.27 [1.10, 1.46]", "return",
                cells("blob_over_W", tuple((k, f"d8_{k}") for k in RETURNS))),
    SummaryItem("Dwell 0.3 s mid-stroke (d 8)", "pressed footprints are wider (ZIN23, LIN20); kinematic: identical "
                "ink (evidence doc)", "dwell",
                (Cell("widest/W", "d8_hold0.3", "widest_over_W"), Cell("area mm2", "d8_hold0.3",
                                                                        "area_minus_no_hold_mm2"))),
    SummaryItem("Contact-path corner arc (35 deg): shoulder before the corner / W", "BCSS 横折 0.06 W; Phase 4 glyph "
                "ink 0.32 W (target 0.08)", "arc", cells("shoulder1_over_W", tuple(
                    (f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS for d in ARC_DEPTHS))),
    SummaryItem("Contact-path corner arc: outer cut / W", "BCSS 横折 0.58 [0.36, 0.86]", "arc",
                cells("outer_cut_over_W", tuple((f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS
                                                for d in ARC_DEPTHS))),
    SummaryItem("Contact-path corner arc: bend inscribed disc / W", "BCSS hooks 1.13 [1.04, 1.20]; constant width "
                "1.17 (90 deg), 1.59 (150 deg)", "arc", cells("bend_ratio", tuple(
                    (f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS for d in ARC_DEPTHS))),
    SummaryItem("Contact-path corner arc: largest belly during the arc / steady belly", "no swelling at bends "
                "(BCSS hook bends below constant width)", "arc", cells("belly_arc_over_steady", tuple(
                    (f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS for d in ARC_DEPTHS))),
    SummaryItem("Contact-path corner arc: ink outside the round constant-width corner, outer side, mm2", "-", "arc",
                cells("excess_outer_mm2", tuple((f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS
                                                for d in ARC_DEPTHS))),
    SummaryItem("Contact-path corner arc: contact off the path before 10 mm of leg 2, max, mm", "0 (contact path)",
                "arc", cells("contact_off_path_max_mm", tuple((f"{t:g} d{d:g}", f"t{t:g}_d{d:g}") for t in ARC_TURNS
                                                              for d in ARC_DEPTHS))),
    SummaryItem("Trail inward of -motion on a handle circle, deg (measured, asin(r / rho))", "pursuit: asin(r / rho) "
                "(KAR24 tractrix, derived)", "curve", tuple(
                    Cell(f"rho{rho:g} d{d:g} {q[:4]}", f"rho{rho:g}_d{d:g}", q) for d in CURVE_DEPTHS
                    for rho in CURVE_RADII for q in ("trail_inward_deg", "asin_r_over_rho_deg"))),
    SummaryItem("Trail after a lift (stroke 2 at 90 deg to stroke 1): angle from trailing stroke 2 after 0 / 2 / 4 / "
                "7 / 12 mm, deg", "deflection persists (KAR24); then the pursuit", "relift", tuple(
                    Cell(f"d{d:g} {x:g}", f"d{d:g}_h90", f"angle_after_{x:g}mm_deg") for d in RELIFT_DEPTHS
                    for x in (0.0, 2.0, 4.0, 7.0, 12.0))),
    SummaryItem("Trail after a lift: change across the lift, deg", "0 (deflection kept)", "relift",
                cells("change_across_lift_deg", tuple((f"d{d:g} h{h:g}", f"d{d:g}_h{h:g}") for d in RELIFT_DEPTHS
                                                      for h in RELIFT_HEADINGS))),
    SummaryItem("Twist at rest: deflection turn for a yaw step of 15 / 45 / 90 deg, deg", "LO06: a 30 deg twist "
                "rotated the footprint by 30 deg (g ~ 1)", "twist", tuple(
                    Cell(f"d{d:g} {y:g}", f"rest_d{d:g}_y{y:g}", "u_turn_deg") for d in TWIST_DEPTHS
                    for y in TWIST_STEPS)),
    SummaryItem("Twist during travel: angle from trailing after 0 / 2 / 4 / 7 / 12 mm (yaw step 45 deg), deg",
                "unmeasured; pursuit relaxes it over about the lag", "twist", tuple(
                    Cell(f"d{d:g} {x:g}", f"move_d{d:g}_y45", f"angle_after_{x:g}mm_deg") for d in TWIST_DEPTHS
                    for x in (0.0, 2.0, 4.0, 7.0, 12.0))),
    SummaryItem("Twist during travel: travel until within 10 deg of trailing (15 / 45 / 90 deg), mm", "tractrix "
                "of the lag", "twist", tuple(Cell(f"d{d:g} {y:g}", f"move_d{d:g}_y{y:g}", "realign10_mm")
                                             for d in TWIST_DEPTHS for y in TWIST_STEPS)),
    SummaryItem("Twist during travel: ink beyond the band (15 / 45 / 90 deg), mm", "-", "twist", tuple(
        Cell(f"d{d:g} {y:g}", f"move_d{d:g}_y{y:g}", "beyond_band_mm") for d in TWIST_DEPTHS for y in TWIST_STEPS)),
    SummaryItem("90 deg corner, d 8, handle twisted by the turn: outer cut / W (plain, 0.2 s hold, twist at the "
                "corner, twist over leg 2's first rows)", "GUO25 折笔: self-rotation = turn angle (assumption); "
                "BCSS 0.58", "twist", cells("outer_cut_over_W", tuple(
                    (k, f"corner_t90_d8_{k}") for k in ("plain", "hold", "twist_stop", "twist_move")))),
    SummaryItem("Same: shoulder above the 横 / W", "BCSS 0.06", "twist", cells("shoulder1_over_W", tuple(
        (k, f"corner_t90_d8_{k}") for k in ("plain", "hold", "twist_stop", "twist_move")))),
    SummaryItem("Same: re-alignment to within 10 deg, mm; ink not in the plain corner, px", "-", "twist", tuple(
        Cell(f"{k} {q[:7]}", f"corner_t90_d8_{k}", q) for k in ("plain", "hold", "twist_stop", "twist_move")
        for q in ("realign10_mm", "px_not_in_plain"))),
    SummaryItem("Contact-path 90 deg arc (d 8) with the yaw turned by the turn over the arc rows (GUO25 折笔 "
                "self-rotation): shoulder / W, outer cut / W, contact off the path max (mm), without and with the "
                "twist",
                "GUO25 (assumption): the tip stays planted", "twist", tuple(
                    Cell(f"{k} {q[:8]}", f"arc_t90_d8_{k}", q) for k in ("plain", "twist")
                    for q in ("shoulder1_over_W", "outer_cut_over_W", "contact_off_path_max_mm"))),
    SummaryItem("Yaw of 90 deg in the air: deflection turn across the lift, deg", "the bunch turns with the handle",
                "twist", cells("u_turn_across_lift_deg", (("0", "air_d8_y0"), ("90", "air_d8_y90")))),
)


class Report:
    @staticmethod
    def summary(results: Results, names: list[str]) -> str:
        lines = ["| Behaviour | Evidence | " + " | ".join(names) + " |",
                 "|---|---|" + "---|" * len(names)]
        for item in SUMMARY:
            row = [", ".join(f"{c.label} {results.get(name, item.family, c.case, c.quantity):.2f}" for c in item.cells)
                   for name in names]
            lines.append(f"| {item.behaviour} | {item.evidence} | " + " | ".join(row) + " |")
        return "\n".join(lines) + "\n"

    @staticmethod
    def write_values(results: Results, path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([fld.name for fld in fields(Value)])
            for v in results.values():
                writer.writerow([v.config, v.family, v.case, v.quantity, f"{v.value:.6g}"])

    @staticmethod
    def write_sweep(rows: list[tuple[str, SweepRow]], path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["config"] + [fld.name for fld in fields(SweepRow)])
            for name, row in rows:
                writer.writerow([name] + [f"{v:.6g}" for v in asdict(row).values()])

    @staticmethod
    def sweep_slices(rows: list[SweepRow], config: BrushConfig) -> str:
        """One-at-a-time slices through the configured values."""
        base = config.dragged
        cols = [fld.name for fld in fields(SweepRow)][3:]
        lines = []
        for name, axis in (("k_lag", Sweep.axis(SWEEP_K_LAG, base.k_lag)),
                           ("press_ratio", Sweep.axis(SWEEP_PRESS_RATIO, base.press_ratio)),
                           ("press_time", Sweep.axis(SWEEP_PRESS_TIME, base.press_time))):
            lines.append(f"\n{name} (others at the configured values)")
            lines.append("| " + name + " | " + " | ".join(cols) + " |")
            lines.append("|---|" + "---|" * len(cols))
            for v in axis:
                key = {"k_lag": base.k_lag, "press_ratio": base.press_ratio, "press_time": base.press_time, name: v}
                match = [r for r in rows if math.isclose(r.k_lag, key["k_lag"]) and
                         math.isclose(r.press_ratio, key["press_ratio"]) and
                         math.isclose(r.press_time, key["press_time"])]
                if match:
                    vals = asdict(match[0])
                    lines.append(f"| {v:g} | " + " | ".join(f"{vals[c]:.2f}" for c in cols) + " |")
        return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brush", type=Path, nargs="+", required=True, help="brush JSON files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true", help="k_lag x press_ratio x press_time on dragged configs")
    parser.add_argument("--lean", action="store_true", help="the lean families instead of the canonical motions")
    args = parser.parse_args()
    if args.lean and args.sweep:
        parser.error("--lean runs the lean families only; --sweep belongs to the canonical motions")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configs = {path.stem: BrushConfig.load(path) for path in args.brush}
    if args.lean:
        lean_main(configs, out)
        return
    results = Results()
    sheets: dict[str, dict[str, list[tuple[str, ProbeRun]]]] = {}
    for name, config in configs.items():
        t0 = time.perf_counter()
        motions = Motions(name, config, results)
        motions.all()
        sheets[name] = motions.sheets
        print(f"{name}: {'dragged' if config.dragged is not None else 'kinematic'} model, "
              f"{time.perf_counter() - t0:.1f} s")
    Report.write_values(results, out / "measurements.csv")
    summary = Report.summary(results, list(configs))
    for family in FAMILIES:
        rows = []
        for name in configs:
            tiles = [Sheet.tile(case, run) for case, run in sheets[name][family]]
            if tiles:
                Sheet.grid([tiles], [f"{family}: {name}"]).save(out / f"{family}_{name}.png")
                rows.append(tiles)
        if len(rows) > 1:
            Sheet.grid(rows, [f"{family}: {n}" for n in configs]).save(out / f"{family}_compare.png")
    sweep_rows: list[tuple[str, SweepRow]] = []
    sweep_text = ""
    if args.sweep:
        for name, config in configs.items():
            if config.dragged is None:
                continue
            t0 = time.perf_counter()
            rows = Sweep(name, config).run()
            sweep_rows.extend((name, r) for r in rows)
            sweep_text += f"\nsweep of {name} ({len(rows)} variants, {time.perf_counter() - t0:.1f} s)\n"
            sweep_text += Report.sweep_slices(rows, config)
        Report.write_sweep(sweep_rows, out / "sweep.csv")
    (out / "summary.md").write_text(summary + sweep_text)
    print(summary + sweep_text)


if __name__ == "__main__":
    main()
