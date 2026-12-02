"""Where each character goes on the paper: cells along a writing direction in the paper's frame.

Paper frame (u, v) mm: u along the raster's columns (world +y at the nominal pose), v along its rows (world +x),
origin at the raster's corner (0, 0); the glyph canvas (x right, y down) lies in it as (u, v) = cell + (x, y), so a
glyph stands upright as seen from `cam_high`.

`LayoutSpec(direction, canvas_mm, glyph_mm, glyph_offset_mm, pitch_mm, line_pitch_mm, per_line, margin_mm)`: the
glyph's em box of `glyph_mm` lies `glyph_offset_mm` inside its canvas of `canvas_mm` (both axes);
- `VERTICAL_RL`: columns from the right edge leftwards, each written top to bottom (along +v);
- `HORIZONTAL_LR`: rows from the top edge downwards, each written left to right (along +u).
`SheetLayout(spec, paper_size_uv_mm).cell(k)` -> (2,) (u, v) mm of the canvas origin of character k: in line
k // per_line at position k % per_line, `pitch_mm` apart along the line and `line_pitch_mm` across, `margin_mm`
(u, v) from the start edges. `fits(n)` says whether n characters' em boxes lie inside the paper.
"""

from dataclasses import dataclass

import numpy as np

VERTICAL_RL: str = "vertical_rl"
HORIZONTAL_LR: str = "horizontal_lr"
DIRECTIONS: tuple[str, str] = (VERTICAL_RL, HORIZONTAL_LR)


@dataclass(frozen=True)
class LayoutSpec:
    direction: str
    canvas_mm: float  # side of a glyph's canvas
    glyph_mm: float  # side of the glyph's em box
    glyph_offset_mm: float  # the em box's corner inside the canvas
    pitch_mm: float  # between characters along a line
    line_pitch_mm: float  # between lines
    per_line: int
    margin_mm: tuple[float, float]  # (u, v) from the start edges

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction {self.direction!r}, expected one of {DIRECTIONS}")
        if self.per_line < 1:
            raise ValueError("per_line must be at least 1")


class SheetLayout:
    def __init__(self, spec: LayoutSpec, paper_size_uv_mm: tuple[float, float]) -> None:
        self.spec = spec
        self.size = np.asarray(paper_size_uv_mm, dtype=float)

    def cell(self, k: int) -> np.ndarray:
        s = self.spec
        line, position = divmod(k, s.per_line)
        if s.direction == VERTICAL_RL:
            u = self.size[0] - s.margin_mm[0] - s.canvas_mm - line * s.line_pitch_mm
            v = s.margin_mm[1] + position * s.pitch_mm
        else:
            u = s.margin_mm[0] + position * s.pitch_mm
            v = s.margin_mm[1] + line * s.line_pitch_mm
        return np.array([u, v])

    def fits(self, n: int) -> bool:
        boxes = np.array([self.cell(k) for k in range(n)]) + self.spec.glyph_offset_mm
        return bool(np.all(boxes >= 0.0) and np.all(boxes + self.spec.glyph_mm <= self.size))
