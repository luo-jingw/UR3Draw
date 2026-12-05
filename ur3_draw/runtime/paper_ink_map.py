"""The wrist camera's readings of rendered images accumulated on a canvas grid: the arm-side counterpart of
`CameraInkMap` (`ur3_draw/brush_learning/camera_ink_map.py`).

`PaperInkMap(shape, px_per_mm, view, to_world)` keeps a map M (H, W) of 0 / 1 on the canvas grid (canvas mm at
`px_per_mm`, pixel (r, c) centred at ((c + 0.5), (r + 0.5)) / px_per_mm) and the cells seen so far S; `to_world` maps
canvas mm (..., 2) to world xy on the paper as the controller believes it lies.
`update(image, data, handle_mm)`: the cells of the `WINDOW_MM` square around the canvas handle (placed as
`CameraInkMap.step_read` places them) are read from the rendered wrist image (`WristView.read`: calibrated coverage,
validity); where valid, M = coverage >= `THRESHOLD` and the cell is marked seen; elsewhere M keeps its value.
"""

from typing import Callable

import mujoco
import numpy as np

from ur3_draw.runtime.wrist_view import WristView

WINDOW_MM: float = 48.0  # side of the square read around the handle at each step
THRESHOLD: float = 0.5  # ink coverage above which a read cell is ink


class PaperInkMap:
    def __init__(self, shape: tuple[int, int], px_per_mm: float, view: WristView,
                 to_world: Callable[[np.ndarray], np.ndarray]) -> None:
        self.shape = shape
        self.px_per_mm = px_per_mm
        self.view = view
        self.to_world = to_world
        self.n = int(round(WINDOW_MM * px_per_mm))
        self.map = np.zeros(shape, dtype=bool)
        self.seen = np.zeros(shape, dtype=bool)

    def update(self, image: np.ndarray, data: mujoco.MjData, handle_mm: np.ndarray) -> None:
        h, w = self.shape
        r0, c0 = (np.floor(np.asarray(handle_mm, dtype=float)[::-1] * self.px_per_mm).astype(np.int64) - self.n // 2)
        rr = np.arange(r0, r0 + self.n)
        cc = np.arange(c0, c0 + self.n)
        rr, cc = rr[(rr >= 0) & (rr < h)], cc[(cc >= 0) & (cc < w)]
        if len(rr) == 0 or len(cc) == 0:
            return
        c_grid, r_grid = np.meshgrid(cc, rr)
        cells = np.stack([(c_grid + 0.5) / self.px_per_mm, (r_grid + 0.5) / self.px_per_mm], -1)
        patch = self.view.read(image, data, self.to_world(cells))
        window = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
        self.map[window] = np.where(patch.valid, patch.ink >= THRESHOLD, self.map[window])
        self.seen[window] |= patch.valid
