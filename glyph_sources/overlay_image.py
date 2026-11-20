"""Inspection image of a stroke registration: three panels of one character.

1. Template strokes (in the template's em box), filled in a colour per stroke, numbered at their median start.
2. Registered strokes over the target ink (light grey), filled per stroke, with their medians and numbers.
3. Registered strokes filled per stroke, with the mapped template stroke outlines drawn over them as lines of the
   same colour; for a failed registration, the mapped template outlines over the target ink.
Stroke k uses colour k of a 10-colour cycle in all panels.
"""

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyph_sources.font_outline import FontOutline
from glyph_sources.glyph import Glyph
from glyph_sources.ring_raster import RingRasterizer

PALETTE: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (90, 90, 90))
FILL_ALPHA: int = 120
INK_GREY: int = 215
GAP_PX: int = 8
TITLE_PX: int = 18


class GlyphOverlayRenderer:
    def __init__(self, panel_px: int) -> None:
        self.panel_px = panel_px
        self._raster = RingRasterizer(panel_px)
        self._font = ImageFont.load_default(size=max(10, panel_px // 22))

    def render(self, template: Glyph, mapped_template: Glyph | None, registered: Glyph | None, target: FontOutline,
               title: str) -> Image.Image:
        n = self.panel_px
        image = Image.new("RGB", (3 * n + 2 * GAP_PX, n + TITLE_PX), (255, 255, 255))
        ImageDraw.Draw(image).text((2, 2), title, fill=(0, 0, 0), font=self._font)
        image.paste(self._strokes_panel(template, None, None), (0, TITLE_PX))
        image.paste(self._strokes_panel(registered, target, None), (n + GAP_PX, TITLE_PX))
        third = self._strokes_panel(registered, None, mapped_template) if registered is not None else \
            self._lines_panel(mapped_template, target)
        image.paste(third, (2 * (n + GAP_PX), TITLE_PX))
        return image

    def _strokes_panel(self, glyph: Glyph | None, ink: FontOutline | None, lines: Glyph | None) -> Image.Image:
        n = self.panel_px
        base = Image.new("RGBA", (n, n), (255, 255, 255, 255))
        if ink is not None:
            grey = self._raster.mask(ink.rings)
            pixels = np.where(grey[:, :, None], INK_GREY, 255).astype(np.uint8)
            base = Image.fromarray(np.concatenate([np.repeat(pixels, 3, axis=2),
                                                   np.full((n, n, 1), 255, np.uint8)], axis=2), "RGBA")
        draw = ImageDraw.Draw(base)
        draw.rectangle((0, 0, n - 1, n - 1), outline=(200, 200, 200, 255))
        if glyph is None:
            draw.text((n // 3, n // 2), "failed", fill=(200, 0, 0, 255), font=self._font)
            return base.convert("RGB")
        for k, stroke in enumerate(glyph.strokes):
            layer = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            colour = PALETTE[k % len(PALETTE)]
            ImageDraw.Draw(layer).polygon(self._px(stroke.outline), fill=colour + (FILL_ALPHA,))
            base = Image.alpha_composite(base, layer)
        draw = ImageDraw.Draw(base)
        if lines is not None:
            for k, stroke in enumerate(lines.strokes):
                outline = self._px(stroke.outline)
                draw.line(outline + outline[:1], fill=PALETTE[k % len(PALETTE)] + (255,), width=1)
        for k, stroke in enumerate(glyph.strokes):
            colour = tuple(int(c * 0.6) for c in PALETTE[k % len(PALETTE)]) + (255,)
            median = self._px(stroke.median)
            draw.line(median, fill=colour, width=2)
            x, y = median[0]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=colour)
            draw.text((x + 3, y - 3), str(k + 1), fill=(0, 0, 0, 255), font=self._font)
        return base.convert("RGB")

    def _lines_panel(self, lines: Glyph | None, ink: FontOutline) -> Image.Image:
        n = self.panel_px
        grey = self._raster.mask(ink.rings)
        base = Image.fromarray(np.where(grey, INK_GREY, 255).astype(np.uint8), "L").convert("RGB")
        draw = ImageDraw.Draw(base)
        draw.rectangle((0, 0, n - 1, n - 1), outline=(200, 200, 200))
        if lines is not None:
            for k, stroke in enumerate(lines.strokes):
                outline = self._px(stroke.outline)
                draw.line(outline + outline[:1], fill=PALETTE[k % len(PALETTE)], width=1)
                x, y = self._px(stroke.median)[0]
                draw.text((x + 3, y - 3), str(k + 1), fill=(0, 0, 0), font=self._font)
        return base

    def _px(self, points: np.ndarray) -> list[tuple[float, float]]:
        scaled = np.asarray(points, dtype=float) * self.panel_px
        return [(float(x), float(y)) for x, y in scaled]

    @staticmethod
    def stack(images: Sequence[Image.Image]) -> Image.Image:
        """Images stacked vertically on a white background."""
        width = max(im.width for im in images)
        height = sum(im.height for im in images) + GAP_PX * (len(images) - 1)
        sheet = Image.new("RGB", (width, height), (255, 255, 255))
        y = 0
        for im in images:
            sheet.paste(im, (0, y))
            y += im.height + GAP_PX
        return sheet
