"""Width of an inked band across given lines, on a `PaperRaster` grid.

`StrokeWidthProbe(raster, step, reach).runs(mask, points_xy, normals)`: for each world point p and unit normal n, the
mask is sampled at p + s n for s in [-reach, reach] every `step` (nearest pixel; outside the raster is paper). The
inked runs along the line are the maximal intervals of inked samples; the probe returns the run nearest to p (the
run containing p when p is inked), as its length (number of samples x `step`) and the offset of its centre from p
along n. Points with no inked sample within `reach` get NaN for both.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.paper_raster import INK, PaperRaster


@dataclass(frozen=True)
class BandRuns:
    width: np.ndarray  # (N,) m, length of the nearest inked run, NaN without ink within reach
    offset: np.ndarray  # (N,) m, centre of that run minus the point, along the normal


class StrokeWidthProbe:
    def __init__(self, raster: PaperRaster, step: float, reach: float) -> None:
        self.raster = raster
        self.step = step
        self.offsets = np.arange(-int(round(reach / step)), int(round(reach / step)) + 1) * step

    def runs(self, mask: np.ndarray, points_xy: np.ndarray, normals: np.ndarray) -> BandRuns:
        """`mask` (H, W) on the raster's grid (ink == `INK`), `points_xy`, `normals` (N, 2) world."""
        p = np.asarray(points_xy, dtype=float)
        n = np.asarray(normals, dtype=float)
        line = p[:, None, :] + self.offsets[None, :, None] * n[:, None, :]
        px = np.floor(self.raster.world_to_px(line.reshape(-1, 2))).astype(np.int64)
        rows, cols = mask.shape
        inside = (px[:, 0] >= 0) & (px[:, 0] < rows) & (px[:, 1] >= 0) & (px[:, 1] < cols)
        inked = np.zeros(len(px), dtype=bool)
        inked[inside] = np.asarray(mask)[px[inside, 0], px[inside, 1]] == INK
        inked = inked.reshape(len(p), len(self.offsets))
        width = np.full(len(p), np.nan)
        offset = np.full(len(p), np.nan)
        centre = len(self.offsets) // 2
        for k in range(len(p)):
            edges = np.diff(np.r_[0, inked[k].astype(np.int8), 0])
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)  # exclusive
            if len(starts) == 0:
                continue
            gap = np.maximum(0, np.maximum(starts - centre, centre - (ends - 1)))
            nearest = int(np.argmin(gap))
            width[k] = (ends[nearest] - starts[nearest]) * self.step
            offset[k] = 0.5 * (self.offsets[starts[nearest]] + self.offsets[ends[nearest] - 1])
        return BandRuns(width=width, offset=offset)
