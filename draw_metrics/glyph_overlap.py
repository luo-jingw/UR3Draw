"""Overlap between the brush ink on the paper and the font glyph placed on it.

`GlyphRasterizer(frame).mask(glyph, placement, raster)` rasterises the glyph's stroke outlines, placed on the paper
by `GlyphPlacement` (UR3 painter frame) and moved to world coordinates by `PainterFrame`, onto the grid of `raster`
(a `PaperRaster`; the grid of `arrays/paper_mask`): a pixel is glyph ink (`INK`) when its centre lies inside at least
one stroke outline (nonzero winding of that outline). `stroke_masks` returns the per-stroke boolean masks.

`glyph_overlap(ink_mask, glyph_mask)`, with I the ink pixels and G the glyph pixels (value `INK`):
- iou = |I and G| / |I or G|;
- precision = |I and G| / |I|, the share of the ink that lies on the glyph;
- recall = |I and G| / |G|, the share of the glyph that is inked.
Each is 0 when its denominator is 0.
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.kinematics.painter_frame import PainterFrame


@dataclass(frozen=True)
class GlyphOverlap:
    iou: float
    precision: float
    recall: float


def glyph_overlap(ink_mask: np.ndarray, glyph_mask: np.ndarray) -> GlyphOverlap:
    ink = np.asarray(ink_mask) == INK
    glyph = np.asarray(glyph_mask) == INK
    if ink.shape != glyph.shape:
        raise ValueError(f"ink mask {ink.shape}, glyph mask {glyph.shape}")
    both = int(np.count_nonzero(ink & glyph))
    union = int(np.count_nonzero(ink | glyph))
    inked = int(np.count_nonzero(ink))
    covered = int(np.count_nonzero(glyph))
    return GlyphOverlap(iou=both / union if union else 0.0, precision=both / inked if inked else 0.0,
                        recall=both / covered if covered else 0.0)


class GlyphRasterizer:
    def __init__(self, frame: PainterFrame) -> None:
        self.frame = frame

    def mask(self, glyph: Glyph, placement: GlyphPlacement, raster: PaperRaster) -> np.ndarray:
        """(H, W) uint8 on the raster's grid: `INK` inside any stroke outline, 0 elsewhere."""
        union = np.zeros(raster.mask().shape, dtype=bool)
        for stroke in self.stroke_masks(glyph, placement, raster):
            union |= stroke
        return np.where(union, INK, 0).astype(np.uint8)

    def stroke_masks(self, glyph: Glyph, placement: GlyphPlacement, raster: PaperRaster) -> list[np.ndarray]:
        """One (H, W) bool mask per stroke, writing order."""
        shape = raster.mask().shape
        masks = []
        for stroke in glyph.strokes:
            painter = placement.to_painter(stroke.outline)
            world = painter + self.frame.origin_world[None, :2]
            masks.append(GlyphRasterizer.ring_mask(raster.world_to_px(world), shape))
        return masks

    @staticmethod
    def ring_mask(ring_px: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """(H, W) bool: pixels whose centre (i + 0.5, j + 0.5) has a nonzero winding number about the closed ring
        `ring_px` (K, 2) of continuous (row, column) coordinates."""
        rows, cols = shape
        out = np.zeros(shape, dtype=bool)
        a = np.asarray(ring_px, dtype=float)
        b = np.roll(a, -1, axis=0)
        moving = a[:, 0] != b[:, 0]
        a, b = a[moving], b[moving]
        if len(a) == 0:
            return out
        direction = np.where(b[:, 0] > a[:, 0], 1.0, -1.0)
        low, high = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
        row_start = np.clip(np.ceil(low - 0.5), 0, rows).astype(np.int64)  # centres i + 0.5 in [low, high)
        row_end = np.clip(np.ceil(high - 0.5), 0, rows).astype(np.int64)
        counts = row_end - row_start
        total = int(counts.sum())
        if total == 0:
            return out
        edge = np.repeat(np.arange(len(counts)), counts)
        offsets = np.cumsum(counts) - counts
        row = row_start[edge] + (np.arange(total) - offsets[edge])
        t = (row + 0.5 - a[edge, 0]) / (b[edge, 0] - a[edge, 0])
        crossing = a[edge, 1] + t * (b[edge, 1] - a[edge, 1])
        col = np.clip(np.ceil(crossing - 0.5), 0, cols).astype(np.int64)  # counts for every centre j + 0.5 >= x
        r0, r1 = int(row.min()), int(row.max()) + 1
        winding = np.bincount((row - r0) * (cols + 1) + col, weights=direction[edge],
                              minlength=(r1 - r0) * (cols + 1))
        winding = np.cumsum(winding.reshape(r1 - r0, cols + 1), axis=1)[:, :cols]
        out[r0:r1] = np.abs(winding) > 0.5
        return out
