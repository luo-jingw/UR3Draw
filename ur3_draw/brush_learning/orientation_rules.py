"""Rule-based handle orientation of the planner's rows (scheme A): a lean, its direction and a twist per row.

`OrientationRules(brush, settings).apply(planned)` returns the plan with twist and lean written into its 6-axis rows
(`pose6.py`). The planner's rows are the vertical handle's tip positions, which for a vertical handle are the lean
anchors of the dragged-contact model (`DraggedFootprintModel`: the handle axis at the paper plane). Canvas mm, x right,
y down (the glyph frame of `LeanDepthRule`).

Pressed rows (depth > 0), per pressed run:
- heading m: the direction from row i - `heading_window` to row i + `heading_window` (clamped to the run); a row
  without movement over its window takes the previous row's heading (the run's first moving heading before it);
- lean direction t (canvas unit vector; program azimuth phi is t = (sin phi, cos phi)): `azimuth_mode` "heading"
  turns m clockwise in the view by `relative_deg` (`TiltMacros.azimuth`: 0 leans the top forward along the motion,
  +90 to its right), "fixed" is the constant program azimuth `azimuth_deg`; the lean vector is `lean_deg` along t;
- depth: with `compensate`, `LeanDepthRule.depth_mm` (the depth at which the leaned steady band is the vertical
  handle's band at the planned depth); with `centre` the anchor moves by minus the band's shift
  (`LeanDepthRule.band_shift_mm`) along the heading's left normal;
- tip: the anchor minus d tan(beta) t (d the depth clipped to the brush's max depth), so the leaned handle's anchor
  lies where the vertical handle's tip was;
- twist: `twist_mode` "plan" keeps the planner's; "heading" adds the turn of the heading since the run's first row as
  a world yaw change (the canvas frame is the world's mirror, so a canvas turn by +a is a world yaw change of -a),
  which turns the bristles with the stroke while pressed.
Air rows keep their positions and depths; their lean vector and added twist are linear in the row index between the
neighbouring pressed rows (held before the first and after the last run).

`lead_rows(planned)` counts the pressed rows whose anchor lead (`LeanDepthRule.anchor_lead`) is at least half the lag,
where the tip starts to flip (ISSUE-061).
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.pose6 import DEPTH, LEAN_X, LEAN_Y, TWIST
from ur3_draw.brush_planning.lean_depth import LeanDepthRule
from ur3_draw.brush_planning.tilt_macros import TiltMacros
from ur3_draw.config.brush_config import BrushConfig

STILL_MM: float = 1e-6  # a heading window shorter than this has no direction
LEAD_LIMIT: float = 0.5  # anchor lead as a share of the lag counted by `lead_rows`


@dataclass(frozen=True)
class OrientationSettings:
    lean_deg: float = 0.0
    azimuth_mode: str = "heading"  # "heading" | "fixed"
    relative_deg: float = 0.0  # "heading": lean direction turned clockwise in the view from the heading
    azimuth_deg: float = 45.0  # "fixed": program azimuth
    compensate: bool = True
    centre: bool = False
    twist_mode: str = "plan"  # "plan" | "heading"
    heading_window: int = 2


@dataclass(frozen=True)
class RowOrientation:
    pressed: np.ndarray  # (T,) bool
    heading: np.ndarray  # (T, 2) unit heading of pressed rows, 0 in the air
    azimuth_deg: np.ndarray  # (T,) program azimuth of pressed rows
    turn: np.ndarray  # (T,) canvas heading turn since the run's first row (rad), pressed rows


class OrientationRules:
    def __init__(self, brush: BrushConfig, settings: OrientationSettings) -> None:
        if settings.azimuth_mode not in ("heading", "fixed"):
            raise ValueError(f"azimuth mode {settings.azimuth_mode}, expected heading or fixed")
        if settings.twist_mode not in ("plan", "heading"):
            raise ValueError(f"twist mode {settings.twist_mode}, expected plan or heading")
        self.rule = LeanDepthRule(brush)
        self.settings = settings
        self.max_depth_mm = 1e3 * brush.max_depth

    def apply(self, planned: PlannedGlyph) -> PlannedGlyph:
        s = self.settings
        rows = planned.rows.copy()
        o = self.orientation(planned)
        beta = math.radians(s.lean_deg)
        lean = np.zeros((len(rows), 2))
        twist_add = np.zeros(len(rows))
        for i in np.flatnonzero(o.pressed):
            m = o.heading[i]
            phi = float(o.azimuth_deg[i])
            t = LeanDepthRule.lean_dir(phi)
            depth = float(rows[i, DEPTH])
            anchor = rows[i, :2].copy()
            if s.lean_deg > 0.0:
                if s.compensate:
                    depth = self.rule.depth_mm(depth, s.lean_deg, phi, m)
                if s.centre:
                    left = np.array([m[1], -m[0]])
                    anchor = anchor - self.rule.band_shift_mm(depth, s.lean_deg, phi, m) * left
            rows[i, :2] = anchor - min(depth, self.max_depth_mm) * math.tan(beta) * t
            rows[i, DEPTH] = depth
            lean[i] = beta * t
            if s.twist_mode == "heading":
                twist_add[i] = -float(o.turn[i])
        pressed = np.flatnonzero(o.pressed)
        if len(pressed):
            idx = np.arange(len(rows))
            for j in range(2):
                lean[:, j] = np.interp(idx, pressed, lean[pressed, j])
            twist_add = np.interp(idx, pressed, twist_add[pressed])
        rows[:, LEAN_X:LEAN_Y + 1] = lean
        rows[:, TWIST] = rows[:, TWIST] + twist_add
        return replace(planned, rows=rows)

    def orientation(self, planned: PlannedGlyph) -> RowOrientation:
        s = self.settings
        xy = planned.rows[:, :2]
        pressed = planned.rows[:, DEPTH] > 0.0
        heading = np.zeros((len(xy), 2))
        azimuth = np.zeros(len(xy))
        turn = np.zeros(len(xy))
        for start, stop in self._runs(pressed):
            raw = []
            for i in range(start, stop):
                d = xy[min(i + s.heading_window, stop - 1)] - xy[max(i - s.heading_window, start)]
                n = float(np.linalg.norm(d))
                raw.append(d / n if n > STILL_MM else None)
            first = next((h for h in raw if h is not None), np.array([1.0, 0.0]))
            previous = first
            angle0 = math.atan2(float(first[1]), float(first[0]))
            unwrapped = angle0
            for k, h in enumerate(raw):
                m = previous if h is None else h
                a = math.atan2(float(m[1]), float(m[0]))
                unwrapped += math.remainder(a - unwrapped, 2.0 * math.pi)
                i = start + k
                heading[i] = m
                turn[i] = unwrapped - angle0
                azimuth[i] = (TiltMacros.azimuth(m, s.relative_deg) if s.azimuth_mode == "heading"
                              else s.azimuth_deg)
                previous = m
        return RowOrientation(pressed=pressed, heading=heading, azimuth_deg=azimuth, turn=turn)

    def lead_rows(self, planned: PlannedGlyph) -> int:
        """Pressed rows of the oriented plan of `planned` whose anchor lead reaches `LEAD_LIMIT` of the lag."""
        if self.settings.lean_deg == 0.0:
            return 0
        o = self.orientation(planned)
        count = 0
        for i in np.flatnonzero(o.pressed):
            depth = float(planned.rows[i, DEPTH])
            if self.settings.compensate:
                depth = self.rule.depth_mm(depth, self.settings.lean_deg, float(o.azimuth_deg[i]), o.heading[i])
            lead = self.rule.anchor_lead(depth, self.settings.lean_deg, float(o.azimuth_deg[i]), o.heading[i])
            count += int(lead >= LEAD_LIMIT)
        return count

    @staticmethod
    def _runs(pressed: np.ndarray) -> list[tuple[int, int]]:
        runs = []
        i = 0
        while i < len(pressed):
            if pressed[i]:
                j = i
                while j < len(pressed) and pressed[j]:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        return runs
