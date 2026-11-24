"""Where the loop planner sees the drawing so far: the boundary between planning and drawing.

`DrawingSource` (protocol): the loop planner (`LoopPlanner`) hands each new group of strokes to its source as rows
(`SketchPlan`, built by the planner's own row builder) and reads the drawing back on the target's grid before it
plans the next group:
- `reset()`: blank paper;
- `add(plan)`: draw the rows of `plan` on top of what is there;
- `drawn(box, shape)` -> (H, W) float64 darkness on the target's grid, 0 paper: the drawing on the target's window
  of the paper raster (`SketchBox`), blurred with `SAMPLE_SIGMA` (m) against aliasing and sampled bilinearly at the
  target's pixel centres; in [0, 1] for `ReplaySource`, while a camera's reading may leave [0, 1] by its noise
  (`ArmCameraSource`, `camera_source.py`);
- `held()` / `tray()`: `TipState` of the held pencil and of the pencils in the tray (None for an empty slot), as the
  drawing's pencil ink has them after the rows added so far.

`ReplaySource(cell)`: ideal tracking. It owns a `PencilInk` of its own pencil scene and feeds it the planned tips
and yaws of each plan (`PlanInkReplay.tips_world` / `yaws`); the pencil deposits only while pressed, so feeding the
groups one after the other gives the graphite of replaying them together. `drawn` reads the ink's `paper_tone`.
"""

from typing import Protocol

import numpy as np
from scipy.ndimage import map_coordinates

from draw_metrics.blurred_tone import BlurredTone
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.pencil.pencil_tip import TipState
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.sketch_planning.sketch_episode import TONE_SCALE, SketchBox
from ur3_draw.sketch_planning.sketch_target_builder import SketchPlan

SAMPLE_SIGMA: float = 0.00025  # m, blur of the drawing before it is sampled on the target grid


class DrawingSource(Protocol):
    def reset(self) -> None: ...

    def add(self, plan: SketchPlan) -> None: ...

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray: ...

    def held(self) -> TipState: ...

    def tray(self) -> tuple[TipState | None, ...]: ...


class ReplaySource:
    def __init__(self, cell: Workcell) -> None:
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "pencil"), "pencil")

    def reset(self) -> None:
        self.ink.reset()

    def add(self, plan: SketchPlan) -> None:
        for tip, yaw in zip(self.replay.tips_world(plan), self.replay.yaws(plan)):
            self.ink.update(tip, float(yaw))

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        tone = self.ink.record().paper_tone
        if tone is None:
            raise TypeError("the replay ink records no paper tone")
        window = box.crop(tone).astype(np.float64) / TONE_SCALE
        return sample_on_grid(window, box.px_per_m, shape)

    def held(self) -> TipState:
        return self.ink.held()

    def tray(self) -> tuple[TipState | None, ...]:
        return self.ink.tray()


def sample_on_grid(window: np.ndarray, px_per_m: float, shape: tuple[int, int]) -> np.ndarray:
    """`window` (darkness on the box's raster grid, or a camera's reading of it, which may leave [0, 1]) blurred with
    `SAMPLE_SIGMA` and sampled bilinearly at the pixel centres of a grid of `shape` spanning the same window."""
    blurred = BlurredTone.blur_values(window, SAMPLE_SIGMA, px_per_m)
    rows = (np.arange(shape[0]) + 0.5) * window.shape[0] / shape[0] - 0.5
    cols = (np.arange(shape[1]) + 0.5) * window.shape[1] / shape[1] - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return map_coordinates(blurred, [rr, cc], order=1, mode="nearest")
