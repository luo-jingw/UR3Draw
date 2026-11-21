"""Targets from local image files.

`ImageFileTarget.load(path, size_px)` reads the file with Pillow, composites an alpha channel (modes RGBA, LA, PA)
over white paper, converts to Pillow's "L" luminance (ITU-R 601-2: L = 0.299 R + 0.587 G + 0.114 B), crops the centred
square of side min(W, H) (left and top offsets floor((W - side) / 2), floor((H - side) / 2)), resizes it to
`size_px` with Lanczos filtering, and returns darkness = 1 - L / 255. The EXIF orientation tag is not applied. The
target's name is the file name without its suffix.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from sketch_targets.target_image import TargetImage

ALPHA_MODES: tuple[str, ...] = ("RGBA", "LA", "PA")


@dataclass(frozen=True)
class ImageFileSource:
    path: str                                 # absolute path of the file when it was loaded
    sha256: str                               # of the file bytes
    file_size_px: tuple[int, int]             # (W, H) of the file
    crop_box: tuple[int, int, int, int]       # (left, top, right, bottom) px of the centred square in the file
    size_px: int                              # side of the target

    @property
    def kind(self) -> str:
        return "image_file"


class ImageFileTarget:
    @staticmethod
    def load(path: Path, size_px: int) -> TargetImage:
        """Darkness of the centred square of the image at `path`, `size_px` square."""
        path = Path(path).resolve()
        data = path.read_bytes()
        with Image.open(path) as image:
            image.load()
            if image.mode in ALPHA_MODES:
                rgba = image.convert("RGBA")
                paper = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(paper, rgba)
            grey = image.convert("L")
        width, height = grey.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        box = (left, top, left + side, top + side)
        square = grey.crop(box)
        if side != size_px:
            square = square.resize((size_px, size_px), Image.Resampling.LANCZOS)
        luminance = np.asarray(square, dtype=np.float32) / np.float32(255.0)
        source = ImageFileSource(path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                                 file_size_px=(width, height), crop_box=box, size_px=size_px)
        return TargetImage(name=path.stem, darkness=np.float32(1.0) - luminance, source=source)
