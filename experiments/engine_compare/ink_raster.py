"""Swept ink of a run as a top-down raster: the union of per-frame footprint polygons (Pillow, project venv only).

Raster rows run along world −y (image down), columns along world +x (image right), `px_per_m` pixels per metre,
origin at the world point `origin_xy` (image top-left).
"""

import numpy as np
from PIL import Image, ImageDraw


class InkRaster:
    def __init__(self, origin_xy: np.ndarray, size_px: tuple[int, int], px_per_m: float) -> None:
        self.origin_xy = np.asarray(origin_xy, dtype=np.float64)   # world (x, y) of the top-left pixel corner
        self.size_px = size_px                                     # (width, height)
        self.px_per_m = px_per_m
        self.image = Image.new("L", size_px, 0)
        self.draw = ImageDraw.Draw(self.image)

    @staticmethod
    def around_path(path_xy: np.ndarray, margin: float, px_per_m: float) -> "InkRaster":
        lo = path_xy.min(axis=0) - margin
        hi = path_xy.max(axis=0) + margin
        size = (int(np.ceil((hi[0] - lo[0]) * px_per_m)), int(np.ceil((hi[1] - lo[1]) * px_per_m)))
        return InkRaster(np.array([lo[0], hi[1]]), size, px_per_m)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) image (column, row) coordinates of world points."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.stack([(xy[:, 0] - self.origin_xy[0]) * self.px_per_m,
                         (self.origin_xy[1] - xy[:, 1]) * self.px_per_m], axis=1)

    def to_world(self, px: np.ndarray) -> np.ndarray:
        """(N, 2) world points of image (column, row) pixel centres."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2) + 0.5
        return np.stack([self.origin_xy[0] + px[:, 0] / self.px_per_m,
                         self.origin_xy[1] - px[:, 1] / self.px_per_m], axis=1)

    def stamp_polygon(self, polygon_xy: np.ndarray) -> None:
        if len(polygon_xy) == 0:
            return
        pts = [tuple(p) for p in self.to_px(polygon_xy)]
        if len(pts) >= 3:
            self.draw.polygon(pts, fill=255)
        else:
            self.draw.line(pts + pts[:1], fill=255, width=1)

    def stamp_discs(self, centres_xy: np.ndarray, radius: float) -> None:
        r = radius * self.px_per_m
        for c in self.to_px(centres_xy):
            self.draw.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=255)

    def mask(self) -> np.ndarray:
        return np.asarray(self.image) > 0

    def swept_width(self, start_xy: np.ndarray, direction: np.ndarray, s_from: float, s_to: float,
                    bin_size: float) -> float:
        """Median over bins along a straight stroke of the ink extent across it, m; nan without ink."""
        rows, cols = np.nonzero(self.mask())
        if len(rows) == 0:
            return float("nan")
        world = self.to_world(np.stack([cols, rows], axis=1))
        rel = world - start_xy
        normal = np.array([-direction[1], direction[0]])
        s = rel @ direction
        n = rel @ normal
        widths: list[float] = []
        for lo in np.arange(s_from, s_to, bin_size):
            sel = (s >= lo) & (s < lo + bin_size)
            if sel.any():
                widths.append(float(n[sel].max() - n[sel].min() + 1.0 / self.px_per_m))
        return float(np.median(widths)) if widths else float("nan")


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")
