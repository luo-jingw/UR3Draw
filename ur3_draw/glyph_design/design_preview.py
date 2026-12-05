"""Preview images of a glyph design for an agent to look at.

`DesignPreview(size).render(design, reference)` -> RGB image: on the left the strokes filled in turn colours, each
median drawn with an arrowhead at its end and the stroke's index at its start; on the right, when a reference mask is
given, the design's union over it (grey reference, black both, red design only) with their IoU, both normalised by
`MaskNormaliser`. `union(design)` is the design's filled union on a `size` raster of the em box: each stroke
filled on its own and the masks joined, so overlapping strokes count whatever their outlines' orientation.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.norm_mask import MaskNormaliser
from ur3_draw.glyph_design.glyph_design import GlyphDesign

COLOURS: tuple[tuple[int, int, int], ...] = ((220, 60, 50), (40, 110, 210), (30, 150, 80), (200, 120, 0),
                                             (140, 60, 190), (0, 140, 150), (150, 130, 0), (210, 0, 140))
FONT: str = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


class DesignPreview:
    def __init__(self, size: int) -> None:
        self.size = size
        self.raster = RingRasterizer(size)

    def union(self, design: GlyphDesign) -> np.ndarray:
        return np.any([self.raster.mask([s.outline]) for s in design.strokes], axis=0)

    def render(self, design: GlyphDesign, reference: np.ndarray | None) -> tuple[Image.Image, float | None]:
        n = self.size
        left = np.full((n, n, 3), 255, np.uint8)
        for k, s in enumerate(design.strokes):
            m = self.raster.mask([s.outline])
            c = np.array(COLOURS[k % len(COLOURS)])
            left[m] = (0.45 * left[m] + 0.55 * c).astype(np.uint8)
        img = Image.fromarray(left)
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(FONT, max(12, n // 28))
        for k, s in enumerate(design.strokes):
            pts = s.median * n
            d.line([tuple(p) for p in pts], fill=(0, 0, 0), width=max(2, n // 250))
            tip, back = pts[-1], pts[-2]
            v = tip - back
            v = v / max(np.linalg.norm(v), 1e-9) * n / 40
            w = np.array([-v[1], v[0]]) * 0.5
            d.polygon([tuple(tip), tuple(tip - v + w), tuple(tip - v - w)], fill=(0, 0, 0))
            d.text((pts[0, 0] + 4, pts[0, 1] - n // 25), str(k), fill=(0, 0, 0), font=font)
        if reference is None:
            return img, None
        norm = MaskNormaliser()
        a = norm.normalise(self.union(design)).mask
        b = norm.normalise(reference).mask
        iou = float((a & b).sum() / max((a | b).sum(), 1))
        right = np.full(a.shape + (3,), 255, np.uint8)
        right[b] = (200, 200, 200)
        right[a & b] = (25, 25, 25)
        right[a & ~b] = (215, 60, 45)
        both = Image.new("RGB", (n + n, n), "white")
        both.paste(img, (0, 0))
        both.paste(Image.fromarray(right).resize((n, n), Image.NEAREST), (n, 0))
        ImageDraw.Draw(both).text((n + 8, 6), f"IoU {iou:.3f}", fill=(0, 0, 0), font=font)
        return both, iou
