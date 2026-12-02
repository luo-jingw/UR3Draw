"""Per-stroke targets that keep every stroke at its own width through the crossings.

The registered stroke outlines (`stroke_targets`) widen where a stroke meets another: the glyph's ink at a junction
goes to the nearest stroke, and the tube built from the ink's distance transform follows the junction's width. Scored
or optimised against them, a stroke is pressed wider at every crossing.

`OwnWidthTargets(near_px).build(glyph, tasks)`: per glyph stroke k, T_k its registered outline, O_k the union of the
other strokes' outlines. Pixels of T_k farther than `near_px` from O_k are kept. Near O_k, T_k keeps only the tube of
its own median: discs at the median samples (one per pixel of arc length) whose radius is the distance to the edge of
T_k, where the radii of the samples near O_k are replaced by the linear interpolation, along the median, of the radii
of the samples away from O_k. A stroke that comes nowhere near another keeps T_k. The junction fillets of the glyph
(ink in the corners where strokes meet, outside every stroke's tube) belong to no target.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from glyph_sources.glyph import Glyph
from ur3_draw.brush_learning.glyph_strokes import GlyphTaskBuilder
from ur3_draw.brush_learning.stroke_score import stroke_targets


@dataclass(frozen=True)
class OwnWidthTargets:
    near_px: int = 4

    def build(self, glyph: Glyph, tasks: GlyphTaskBuilder) -> list[np.ndarray]:
        """Per glyph stroke a canvas raster (bool, tasks.side square)."""
        targets = stroke_targets(glyph, tasks)
        out = []
        for k, (stroke, t) in enumerate(zip(glyph.strokes, targets)):
            others = [targets[j] for j in range(len(targets)) if j != k]
            if not others:
                out.append(t)
                continue
            near = distance_transform_edt(~np.any(np.stack(others), 0)) <= self.near_px
            if not (t & near).any():
                out.append(t)
                continue
            out.append(t & (~near | self._tube(self._median_px(stroke.median, tasks), t, near)))
        return out

    @staticmethod
    def _median_px(median_em: np.ndarray, tasks: GlyphTaskBuilder) -> np.ndarray:
        """(K, 2) row, col canvas px of the median, resampled every pixel of arc length."""
        pts = tasks.origin_px + np.asarray(median_em, dtype=float)[:, ::-1] * tasks.em_px
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        q = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1])), 2))
        return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], axis=1)

    @staticmethod
    def _tube(median: np.ndarray, target: np.ndarray, near: np.ndarray) -> np.ndarray:
        side = target.shape[0]
        idx = np.clip(np.round(median).astype(int), 0, side - 1)
        radius = distance_transform_edt(target)[idx[:, 0], idx[:, 1]]
        crossing = near[idx[:, 0], idx[:, 1]]
        free = ~crossing & (radius > 0)
        if free.any():
            a = np.arange(len(median))
            radius = np.where(crossing, np.interp(a, a[free], radius[free]), radius)
        tube = np.zeros_like(target)
        for (r0, c0), rad in zip(median, radius):
            if rad <= 0:
                continue
            lo_r, hi_r = int(max(r0 - rad - 1, 0)), int(min(r0 + rad + 2, side))
            lo_c, hi_c = int(max(c0 - rad - 1, 0)), int(min(c0 + rad + 2, side))
            rr, cc = np.mgrid[lo_r:hi_r, lo_c:hi_c]
            tube[lo_r:hi_r, lo_c:hi_c] |= (rr - r0) ** 2 + (cc - c0) ** 2 <= rad ** 2
        return tube
