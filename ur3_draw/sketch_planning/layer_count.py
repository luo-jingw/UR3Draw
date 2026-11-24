"""Hatch layers over each target pixel of a loop plan: how many steps put lines over it (an observation of a plan;
the loop planner's stop rule takes the area one group hatched from it, `LoopSettings.min_gain`).

`LayerCount.counts(strokes, spacings, shape, placement)` -> (H, W) int32 on the target grid: for each step s (hatch
strokes with `layer` = s < len(spacings)), the pixels whose centre lies within half the step's spacing `spacings[s]`
of one of the step's lines (the strip a line represents in a uniform hatch) count one layer. The lines are sampled
every `SAMPLE_PX` target pixels; the distance is `scipy.ndimage.distance_transform_edt` of the sampled pixels.
Strokes of other layers (contours, the backdrop) are not counted.

`LayerCount.scores(counts, goal, subject, dark_pct)` -> `LayerScores` over the subject: mean and largest count over
its pixels whose goal is at or above the subject's `dark_pct` percentile of the goal, and the largest count anywhere.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchStrokes

SAMPLE_PX: float = 0.5  # target px between samples along a line


@dataclass(frozen=True)
class LayerScores:
    dark_mean: float  # mean layers over the subject's darkest goal pixels
    dark_max: int  # largest layers there
    max: int  # largest layers anywhere


class LayerCount:
    @staticmethod
    def counts(strokes: SketchStrokes, spacings: tuple[float, ...], shape: tuple[int, int],
               placement: GlyphPlacement) -> np.ndarray:
        px_per_m = max(shape) / placement.size
        count = np.zeros(shape, dtype=np.int32)
        for step, spacing in enumerate(spacings):
            lines = np.zeros(shape, dtype=bool)
            for stroke in strokes.strokes:
                if stroke.kind != HATCH or stroke.layer != step:
                    continue
                for a, b in zip(stroke.points[:-1], stroke.points[1:]):
                    n = max(2, int(np.ceil(np.linalg.norm(b - a) * px_per_m / SAMPLE_PX)) + 1)
                    p = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
                    rows = np.floor((p[:, 0] - placement.top_left_xy[0]) * px_per_m).astype(np.int64)
                    cols = np.floor((p[:, 1] - placement.top_left_xy[1]) * px_per_m).astype(np.int64)
                    keep = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
                    lines[rows[keep], cols[keep]] = True
            if lines.any():
                count += distance_transform_edt(~lines) <= 0.5 * spacing * px_per_m
        return count

    @staticmethod
    def scores(counts: np.ndarray, goal: np.ndarray, subject: np.ndarray, dark_pct: float) -> LayerScores:
        inside = goal[subject]
        dark = subject & (goal >= np.percentile(inside, dark_pct))
        return LayerScores(dark_mean=float(counts[dark].mean()), dark_max=int(counts[dark].max()),
                           max=int(counts.max()))
