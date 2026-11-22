"""Targets from local image files.

`ImageFileTarget.load(path, size_px, crop)` reads the file with Pillow, composites an alpha channel (modes RGBA, LA,
PA) over white paper, converts to Pillow's "L" luminance (ITU-R 601-2: L = 0.299 R + 0.587 G + 0.114 B), takes
- `crop` "square" (`SQUARE`): the centred square of side min(W, H) (left and top offsets floor((W - side) / 2),
  floor((H - side) / 2)), resized to `size_px` x `size_px`;
- `crop` "full" (`FULL`): the whole image, resized so that its longer side is `size_px` (the shorter side
  round(size_px x shorter / longer)), keeping the aspect ratio;
with Lanczos filtering, and returns darkness = 1 - L / 255. The EXIF orientation tag is not applied. The target's name
is the file name without its suffix. `ImageFileSource.crop_box` is the part of the file used, `size_px` the target's
longer side.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from sketch_targets.target_image import TargetImage

ALPHA_MODES: tuple[str, ...] = ("RGBA", "LA", "PA")
SQUARE: str = "square"
FULL: str = "full"


@dataclass(frozen=True)
class ImageFileSource:
    path: str                                 # absolute path of the file when it was loaded
    sha256: str                               # of the file bytes
    file_size_px: tuple[int, int]             # (W, H) of the file
    crop_box: tuple[int, int, int, int]       # (left, top, right, bottom) px of the part of the file used
    size_px: int                              # longer side of the target

    @property
    def kind(self) -> str:
        return "image_file"


class ImageFileTarget:
    @staticmethod
    def load(path: Path, size_px: int, crop: str) -> TargetImage:
        """Darkness of the image at `path`: its centred square at `size_px` square (`SQUARE`) or the whole image with
        the longer side `size_px` (`FULL`)."""
        if crop not in (SQUARE, FULL):
            raise ValueError(f"crop {crop!r}, expected {SQUARE!r} or {FULL!r}")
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
        if crop == SQUARE:
            side = min(width, height)
            left, top = (width - side) // 2, (height - side) // 2
            box = (left, top, left + side, top + side)
            out_size = (size_px, size_px)
        else:
            box = (0, 0, width, height)
            longer = max(width, height)
            out_size = (max(1, round(size_px * width / longer)), max(1, round(size_px * height / longer)))
        part = grey.crop(box)
        if part.size != out_size:
            part = part.resize(out_size, Image.Resampling.LANCZOS)
        luminance = np.asarray(part, dtype=np.float32) / np.float32(255.0)
        source = ImageFileSource(path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                                 file_size_px=(width, height), crop_box=box, size_px=size_px)
        return TargetImage(name=path.stem, darkness=np.float32(1.0) - luminance, source=source)
