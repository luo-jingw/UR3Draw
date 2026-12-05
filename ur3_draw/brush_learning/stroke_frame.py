"""The stroke network's normalised frame: one stroke's box, its input image and the map of its output knots to rows.

`StrokeFrame.of_outline(outline_mm)`: the square box of side `size_mm` = the outline's longer bounding-box side times
(1 + 2 `MARGIN`), centred on the bounding box, in canvas mm (`norm_mask.py`).
- `image(outline_mm, supersample)`: the outline filled (nonzero rule) on `INPUT_PX` x `INPUT_PX` pixels over the box,
  float32; with `supersample` s > 1, filled on s `INPUT_PX` pixels a side and averaged over s x s blocks (each
  pixel's covered fraction, in steps of 1 / s^2);
- `direction_image(median_mm)`: the writing direction the design gives: the median drawn on the same pixels as line
  segments `DIRECTION_WIDTH_PX` wide (`PIL.ImageDraw`, float image), in order, each segment holding the arc parameter
  of its end, from `DIRECTION_START` at the stroke's start to 1 at its end (0 off the median), float32;
- `size_input()`: log(`size_mm` / `SIZE_REF_MM`), the network's scalar input;
- `to_norm(rows)` / `to_mm(knots)` (numpy or torch): x, y as (p - centre) / (`size_mm` / 2); depth / `size_mm`;
  twist and lean in radians unchanged.

`StrokeRows(row_mm, air_mm, descend_rows, lift_rows)`: knots in canvas mm (K, 6) to one stroke's rows (torch,
differentiable in the knots): the pressed rows are the knots interpolated linearly in their index at
n = clamp(ceil(xy length / `row_mm`), `MIN_PRESSED`, `MAX_PRESSED`) evenly spaced parameters (n counted without
gradient); before them `descend_rows` rows at the first knot from `air_mm` above the paper to its depth, after them
`lift_rows` rows at the last knot back to `air_mm` (as `MaskPathInit`).
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw

from glyph_sources.ring_raster import RingRasterizer

INPUT_PX: int = 96
MARGIN: float = 0.1
SIZE_REF_MM: float = 30.0
MIN_PRESSED: int = 3
MAX_PRESSED: int = 96
DIRECTION_WIDTH_PX: int = 3
DIRECTION_START: float = 0.2


@dataclass(frozen=True)
class StrokeFrame:
    centre_mm: np.ndarray  # (2,)
    size_mm: float

    @staticmethod
    def of_outline(outline_mm: np.ndarray) -> "StrokeFrame":
        low, high = outline_mm.min(axis=0), outline_mm.max(axis=0)
        side = float((high - low).max()) * (1.0 + 2.0 * MARGIN)
        return StrokeFrame(centre_mm=(low + high) / 2.0, size_mm=side)

    def image(self, outline_mm: np.ndarray, supersample: int) -> np.ndarray:
        corner = self.centre_mm - self.size_mm / 2.0
        fine = RingRasterizer(INPUT_PX * supersample).mask([(outline_mm - corner) / self.size_mm]).astype(np.float32)
        return fine.reshape(INPUT_PX, supersample, INPUT_PX, supersample).mean(axis=(1, 3))

    def direction_image(self, median_mm: np.ndarray) -> np.ndarray:
        corner = self.centre_mm - self.size_mm / 2.0
        p = (median_mm - corner) / self.size_mm * INPUT_PX
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        value = DIRECTION_START + (1.0 - DIRECTION_START) * arc / max(arc[-1], 1e-9)
        image = Image.new("F", (INPUT_PX, INPUT_PX), 0.0)
        draw = ImageDraw.Draw(image)
        for a, b, v in zip(p[:-1], p[1:], value[1:]):
            draw.line([tuple(a), tuple(b)], fill=float(v), width=DIRECTION_WIDTH_PX)
        return np.asarray(image, dtype=np.float32).copy()

    def size_input(self) -> float:
        return math.log(self.size_mm / SIZE_REF_MM)

    def to_norm(self, rows: np.ndarray) -> np.ndarray:
        out = rows.astype(np.float64).copy()
        out[:, :2] = (rows[:, :2] - self.centre_mm) / (self.size_mm / 2.0)
        out[:, 2] = rows[:, 2] / self.size_mm
        return out

    def to_mm(self, knots: torch.Tensor) -> torch.Tensor:
        centre = torch.as_tensor(self.centre_mm, dtype=knots.dtype, device=knots.device)
        xy = knots[..., :2] * (self.size_mm / 2.0) + centre
        return torch.cat([xy, knots[..., 2:3] * self.size_mm, knots[..., 3:]], dim=-1)


class StrokeRows:
    def __init__(self, row_mm: float, air_mm: float, descend_rows: int, lift_rows: int) -> None:
        self.row_mm = row_mm
        self.air_mm = air_mm
        self.descend_rows = descend_rows
        self.lift_rows = lift_rows

    def pressed_count(self, knots_mm: torch.Tensor) -> int:
        with torch.no_grad():
            length = float(torch.linalg.norm(knots_mm[1:, :2] - knots_mm[:-1, :2], dim=-1).sum())
        return int(min(max(math.ceil(length / self.row_mm), MIN_PRESSED), MAX_PRESSED))

    def rows(self, knots_mm: torch.Tensor) -> torch.Tensor:
        k = knots_mm.shape[0]
        n = self.pressed_count(knots_mm)
        at = torch.linspace(0.0, k - 1.0, n, dtype=knots_mm.dtype, device=knots_mm.device)
        lo = torch.clamp(at.floor().long(), max=k - 2)
        w = (at - lo.to(at.dtype))[:, None]
        pressed = (1.0 - w) * knots_mm[lo] + w * knots_mm[lo + 1]
        f = torch.linspace(0.0, 1.0, self.descend_rows + 1, dtype=knots_mm.dtype, device=knots_mm.device)[1:, None]
        first, last = pressed[0], pressed[-1]
        air = torch.zeros_like(first)
        air[2] = -self.air_mm
        descend = first * f + torch.cat([first[:2], air[2:3], first[3:]]) * (1.0 - f)
        g = torch.linspace(0.0, 1.0, self.lift_rows + 1, dtype=knots_mm.dtype, device=knots_mm.device)[1:, None]
        lift = torch.cat([last[:2], air[2:3], last[3:]]) * g + last * (1.0 - g)
        start = torch.cat([first[:2], air[2:3], first[3:]])[None]
        return torch.cat([start, descend, pressed[1:], lift], dim=0)
