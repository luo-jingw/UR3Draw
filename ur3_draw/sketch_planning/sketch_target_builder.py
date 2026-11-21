"""Pencil target rows for one sketch: `SketchStrokes` -> tool-tip targets in BURGER's painter frame.

`SketchTargetBuilder(canvas, pencil, motion, force).build(strokes)` lays out the strokes in order, each stroke as (UR3
painter frame, z = paper top - press depth, one row per control step), with the press depth d = `pencil.depth_for
(F)` (the holder's depth of the force, constant along the stroke), F the stroke's own force `SketchStroke.force` when
it has one and the builder's `force` when it is None:
1. travel at `lift_height` above the paper to above the stroke's first point, `travel_step` per row (the plan starts
   there);
2. descend to `approach_height`, `travel_step` per row; then to the paper top, `approach_step` per row;
3. plunge from the paper top to depth d, `plunge_step` per row;
4. hold the first point `dwell_steps` rows;
5. along each segment of the stroke's polyline, ceil(segment length / `spacing`) rows equally spaced, the last on the
   segment's end point (segments shorter than `SAME_POINT` add no row);
6. rise from depth d to `approach_height`, `rise_step` per row, then to `lift_height`, `travel_step` per row.
Steps 1-3 and 6 split each move into the fewest equal rows of at most the given step; a move to where the last row
already is adds no row.

Planned depth of a row = max(0, paper top - row z); its stroke index is the index of the stroke being drawn (into
`SketchPlan.strokes.strokes`) when the depth is positive, otherwise -1 (`AIR`). `depth_lead_steps` > 0 shifts the
commanded z (not xy) earlier by that many rows: row t is commanded the z of planned row t + lead (the last row's
beyond the end), the lag-aware target of `BrushTargetBuilder`; `SketchPlan.depth` stays the planned depth. The tool
yaw offset `SketchPlan.yaw` is 0 on every row (the pencil is round). The rows are converted with
`CanvasMap.to_burger`, so `EpisodeRunner` maps them back to the UR3 painter frame. `SketchPlan` is a `RowPlan`
(`ur3_draw/brush_planning/plan_replay.py`).
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.sketch_planner import SketchStrokes

AIR: int = -1
SAME_POINT: float = 1e-12  # m, a move shorter than this adds no row
ROW_EPS: float = 1e-9  # rounding tolerance of row counts


@dataclass(frozen=True)
class SketchPlan:
    targets_burger: np.ndarray  # (T, 3) BURGER painter frame, commanded (with the depth lead)
    depth: np.ndarray  # (T,) m, planned press depth, 0 in the air
    stroke_index: np.ndarray  # (T,) int, index into `strokes.strokes` while pressed, -1 in the air
    yaw: np.ndarray  # (T,) rad, tool yaw offset from `CanvasConfig.pen_yaw`, zeros
    strokes: SketchStrokes  # the strokes in drawing order


class SketchTargetBuilder:
    def __init__(self, canvas: CanvasConfig, pencil: PencilConfig, motion: MotionSettings, force: float) -> None:
        self.canvas = canvas
        self.pencil = pencil
        self.motion = motion
        self.force = force
        self.press_depth = pencil.depth_for(force)  # m, of strokes without their own force

    def build(self, strokes: SketchStrokes) -> SketchPlan:
        if not strokes.strokes:
            raise ValueError("no strokes to plan")
        m = self.motion
        top = self.canvas.canvas_map.paper_top_z
        first = strokes.strokes[0].points[0]
        rows: list[np.ndarray] = [np.array([first[0], first[1], top + m.lift_height])]
        owner: list[int] = [AIR]
        for n, stroke in enumerate(strokes.strokes):
            xy = np.asarray(stroke.points, dtype=float)
            start, end = xy[0], xy[-1]
            press = self.press_depth if stroke.force is None else self.pencil.depth_for(stroke.force)
            self._go(rows, owner, n, np.array([start[0], start[1], top + m.lift_height]), m.travel_step)
            self._go(rows, owner, n, np.array([start[0], start[1], top + m.approach_height]), m.travel_step)
            self._go(rows, owner, n, np.array([start[0], start[1], top]), m.approach_step)
            self._go(rows, owner, n, np.array([start[0], start[1], top - press]), m.plunge_step)
            for _ in range(m.dwell_steps):
                rows.append(rows[-1].copy())
                owner.append(n)
            for point in xy[1:]:
                self._go(rows, owner, n, np.array([point[0], point[1], top - press]), m.spacing)
            self._go(rows, owner, n, np.array([end[0], end[1], top + m.approach_height]), m.rise_step)
            self._go(rows, owner, n, np.array([end[0], end[1], top + m.lift_height]), m.travel_step)
        painter = np.array(rows)
        depth = np.maximum(0.0, top - painter[:, 2])
        stroke_index = np.where(depth > 0.0, np.array(owner, dtype=np.int64), AIR)
        commanded = painter.copy()
        if m.depth_lead_steps > 0:
            lead = np.minimum(np.arange(len(painter)) + m.depth_lead_steps, len(painter) - 1)
            commanded[:, 2] = painter[lead, 2]
        return SketchPlan(targets_burger=self.canvas.canvas_map.to_burger(commanded), depth=depth,
                          stroke_index=stroke_index, yaw=np.zeros(len(painter)), strokes=strokes)

    @staticmethod
    def _go(rows: list[np.ndarray], owner: list[int], stroke: int, point: np.ndarray, step: float) -> None:
        """Rows towards `point` (3,), the last one at it, each at most `step` from the one before; none when the last
        row is already there."""
        start = rows[-1]
        distance = float(np.linalg.norm(point - start))
        if distance <= SAME_POINT:
            return
        n = max(1, int(np.ceil(distance / step - ROW_EPS)))
        for k in range(1, n + 1):
            rows.append(start + (point - start) * k / n)
            owner.append(stroke)
