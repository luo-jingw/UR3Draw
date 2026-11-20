"""Top-down contact maps of a run (Pillow, project venv only): swept hull ink in grey, contact points in black,
the handle path in red and footprint hulls at a few drag positions in blue."""

import numpy as np
from PIL import Image, ImageDraw

from experiments.engine_compare.footprint_metrics import FrameFootprint
from experiments.engine_compare.ink_raster import InkRaster


class ContactMapRenderer:
    def __init__(self, px_per_m: float, margin: float) -> None:
        self.px_per_m = px_per_m
        self.margin = margin

    def render(self, title: str, frames: list[FrameFootprint], snapshot_travel: tuple[float, ...]) -> Image.Image:
        path_xy = np.array([f.handle_xy for f in frames])
        raster = InkRaster.around_path(path_xy, self.margin, self.px_per_m)
        for f in frames:
            raster.stamp_polygon(f.hull)
        ink = raster.mask()
        rgb = np.full(ink.shape + (3,), 250, dtype=np.uint8)
        rgb[ink] = (200, 200, 200)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for f in frames:
            for c in raster.to_px(f.contacts_xy):
                draw.point((float(c[0]), float(c[1])), fill=(0, 0, 0))
        line = [tuple(p) for p in raster.to_px(path_xy)]
        draw.line(line, fill=(220, 30, 30), width=1)
        for target in snapshot_travel:
            moving = [f for f in frames if len(f.hull) and f.travel >= target]
            if not moving:
                continue
            f = moving[0]
            hull = [tuple(p) for p in raster.to_px(f.hull)]
            if len(hull) >= 3:
                draw.polygon(hull, outline=(30, 60, 220))
            c = raster.to_px(f.handle_xy)[0]
            draw.ellipse((c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3), outline=(220, 30, 30))
        draw.text((4, 4), title, fill=(0, 0, 0))
        return image


def tile(images: list[Image.Image], columns: int) -> Image.Image:
    width = max(i.width for i in images)
    height = max(i.height for i in images)
    rows = (len(images) + columns - 1) // columns
    out = Image.new("RGB", (columns * width, rows * height), (255, 255, 255))
    for k, image in enumerate(images):
        out.paste(image, ((k % columns) * width, (k // columns) * height))
    return out
