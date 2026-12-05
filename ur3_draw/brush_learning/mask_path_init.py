"""Start rows of a glyph from its mask's strokes alone (`MaskStrokes`): each centreline followed at a depth set by the
ink's half-width, with straight moves in the air between strokes. No plan, font or policy is used.

`MaskPathInit(settings, k_width, lag_touch_mm, k_lag, max_depth_mm).plan(strokes, mask, px_per_mm)` -> `MaskPlan`:
- per stroke, in order:
  - air: from the current point at `air_mm` above the paper to above the stroke's start, `air_step_mm` per row;
  - descent: `descend_rows` rows at the first handle point, from `air_mm` to the first depth;
  - pressed: the centreline resampled every `row_mm`; the depth at a sample is the stroke's own half-width there (the
    distance transform of its region) / `k_width` (the dragged footprint is 2 `k_width` d wide), clipped to
    [`min_depth_mm`, max depth]; the handle leads the sample along the centreline's tangent by the contact's lag
    `lag_touch_mm` + `k_lag` d, so the dragged contact, which trails the handle by that lag, follows the centreline;
  - lift: `lift_rows` rows at the end, back to `air_mm`;
- the first row is above the first stroke's start; twist and lean are 0;
- stroke index: the stroke's descent, pressed and lift rows; -1 in the air;
- outlines: the strokes' regions; target: the mask.
Rows are (T, 6) canvas mm: x, y, depth (positive below the paper), twist, lean x, lean y.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ur3_draw.brush_learning.mask_strokes import MaskStroke


@dataclass(frozen=True)
class MaskPathSettings:
    row_mm: float = 1.4
    air_mm: float = 5.0
    air_step_mm: float = 3.0
    descend_rows: int = 6
    lift_rows: int = 4
    min_depth_mm: float = 0.5


@dataclass(frozen=True)
class MaskPlan:
    rows: np.ndarray  # (T, 6) canvas mm
    stroke_index: np.ndarray  # (T,) int, -1 in the air
    outlines: np.ndarray  # (S, H, W) bool
    target: np.ndarray  # (H, W) bool


class MaskPathInit:
    def __init__(self, settings: MaskPathSettings, k_width: float, lag_touch_mm: float, k_lag: float,
                 max_depth_mm: float) -> None:
        self.s = settings
        self.k_width = k_width
        self.lag_touch_mm = lag_touch_mm
        self.k_lag = k_lag
        self.max_depth_mm = max_depth_mm

    def _resample(self, line: np.ndarray) -> np.ndarray:
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        n = max(int(np.ceil(arc[-1] / self.s.row_mm)), 1)
        at = np.linspace(0.0, arc[-1], n + 1)
        return np.stack([np.interp(at, arc, line[:, 0]), np.interp(at, arc, line[:, 1])], axis=1)

    def plan(self, strokes: list[MaskStroke], mask: np.ndarray, px_per_mm: float) -> MaskPlan:
        s = self.s
        rows: list[np.ndarray] = []
        index: list[int] = []

        def add(xy: np.ndarray, depth: float, k: int) -> None:
            rows.append(np.array([xy[0], xy[1], depth, 0.0, 0.0, 0.0]))
            index.append(k)

        for k, stroke in enumerate(strokes):
            path = self._resample(stroke.centreline_mm)
            half_mm = distance_transform_edt(stroke.region) / px_per_mm
            pix = (path * px_per_mm - 0.5).T[::-1]
            depth = np.clip(map_coordinates(half_mm, pix, order=1) / self.k_width, s.min_depth_mm, self.max_depth_mm)
            tangent = np.gradient(path, axis=0) if len(path) > 1 else np.zeros_like(path)
            norm = np.linalg.norm(tangent, axis=1, keepdims=True)
            tangent = np.where(norm > 0, tangent / np.where(norm > 0, norm, 1.0), 0.0)
            handle = path + (self.lag_touch_mm + self.k_lag * depth)[:, None] * tangent
            if not rows:
                add(handle[0], -s.air_mm, -1)
            else:
                here = rows[-1][:2]
                n = max(int(np.ceil(np.linalg.norm(handle[0] - here) / s.air_step_mm)), 1)
                for f in np.linspace(0.0, 1.0, n + 1)[1:]:
                    add(here + f * (handle[0] - here), -s.air_mm, -1)
            for f in np.linspace(0.0, 1.0, s.descend_rows + 1)[1:]:
                add(handle[0], -s.air_mm + f * (depth[0] + s.air_mm), k)
            for p, d in zip(handle[1:], depth[1:]):
                add(p, float(d), k)
            for f in np.linspace(0.0, 1.0, s.lift_rows + 1)[1:]:
                add(handle[-1], float(depth[-1]) + f * (-s.air_mm - depth[-1]), k)
        outlines = np.stack([st.region for st in strokes]) if strokes else np.zeros((0,) + mask.shape, dtype=bool)
        return MaskPlan(rows=np.array(rows), stroke_index=np.array(index, dtype=np.int64), outlines=outlines,
                        target=mask.copy())
