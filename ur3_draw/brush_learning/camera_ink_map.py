"""The paper's ink as the wrist camera has seen it: readings accumulated per canvas cell over the glyph, for a batch of
brushes on the GPU (an `InputSource` of `TwinRollout`).

`CameraInkMap(geometry, pen_yaw, canvas_px_per_mm, noise, device, state_from, imaging, hover)` keeps per brush a map
M (B, H, W) of 0 / 1 at the canvas resolution and the cells seen so far S (B, H, W):
- `reset`: M = 0 (blank paper), S = none.
- `read(world, twin, rows, lengths, t)`, before step t's action:
  1. Hover reading (with `hover`): when the plan rises out of the paper's reach before a pressed run (row t at least
     `LIFT_MM` above the paper, row t + 1 below that), the camera reads every canvas cell from `HOVER_MM` above the
     next pressed row of the plan, the tool vertical: the pipeline locates the paper from there before each segment
     (`docs/brush_pipeline.md` → Hover localization).
  2. Step reading: the cells of a `WINDOW_MM` square around the commanded handle, on the canvas grid, read by the
     camera at the commanded pose.
  Both through `GpuWristView` (`noise` per image pixel; `imaging` the mount that forms the images, `geometry` the one
  the cells are projected with) from the world's exact ink. Where a reading is valid (in view, outside the self
  mask), the cell becomes the reading thresholded at `THRESHOLD` and is marked seen; elsewhere the map keeps its
  value.
  Returns the state of `state_from` ("twin" or "world") and M.
`start(batch, shape)` and `step_read(ink, pose)` are the same map and step reading on any canvases and poses (the
arm check, `scripts/check_ink_map.py`). `predict(world, twin)`, called before the readings, changes nothing here;
`FusedInkMap` (`fused_ink_map.py`) adds the twin's new ink there.

The camera stands at the commanded pose: the depth offset of a paper top off the assumed one is not in its pose
(0.5 mm at a camera about 24 cm from the paper).
"""

import torch

from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.gpu_wrist_view import GpuWristView, patch_px_for
from ur3_draw.runtime.paper_ink_map import THRESHOLD, WINDOW_MM
from ur3_draw.runtime.wrist_geometry import WristGeometry

STEP_PX_PER_MM: float = 2.6  # the wrist camera's highest resolution on the paper while writing
HOVER_MM: float = 120.0  # the hover height above the paper (`SheetWriter.HOVER_HEIGHT`)
HOVER_PX_PER_MM: float = 1.6
HOVER_CHUNK: int = 8  # brushes per hover reading call (a full-canvas reading needs about 150 MB per brush)
LIFT_MM: float = 1.0  # a rise this far above the paper ends a segment (`brush_sheet_run.LIFT_MM`)
STATE_FROM: tuple[str, str] = ("twin", "world")


class CameraInkMap:
    def __init__(self, geometry: WristGeometry, pen_yaw: float, canvas_px_per_mm: float, noise: float,
                 device: torch.device, state_from: str, imaging: WristGeometry | None = None,
                 hover: bool = True) -> None:
        if state_from not in STATE_FROM:
            raise ValueError(f"state from {state_from!r}, expected one of {STATE_FROM}")
        self.px_per_mm = canvas_px_per_mm
        self.n = int(round(WINDOW_MM * canvas_px_per_mm))
        self.step_view = GpuWristView(geometry, pen_yaw, canvas_px_per_mm, patch_px_for(WINDOW_MM, STEP_PX_PER_MM),
                                      noise, device, imaging)
        self.geometry, self.pen_yaw, self.noise, self.imaging = geometry, pen_yaw, noise, imaging
        self.hover_view: GpuWristView | None = None
        self.state_from = state_from
        self.hover = hover
        self.device = device
        self.map: torch.Tensor | None = None
        self.seen: torch.Tensor | None = None
        self.hover_reads = 0

    def reset(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        self.start(world.batch, world.shape)

    def start(self, batch: int, shape: tuple[int, int]) -> None:
        """Blank maps of `batch` canvases of `shape`."""
        b, (h, w) = batch, shape
        self.map = torch.zeros(b, h, w, dtype=torch.float32, device=self.device)
        self.seen = torch.zeros(b, h, w, dtype=torch.bool, device=self.device)
        self.hover_reads = 0
        if self.hover and self.hover_view is None:
            canvas_mm = w / self.px_per_mm
            self.hover_view = GpuWristView(self.geometry, self.pen_yaw, self.px_per_mm,
                                           patch_px_for(2.0 * canvas_mm, HOVER_PX_PER_MM), self.noise, self.device,
                                           self.imaging)

    def predict(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        """The map's change before the readings of a step: none (the camera alone; `FusedInkMap` adds the twin's
        new ink)."""

    def _read(self, view: GpuWristView, ink: torch.Tensor, pose: torch.Tensor, r0: torch.Tensor,
              c0: torch.Tensor, n: int, index: torch.Tensor) -> None:
        """Read the n x n canvas cells from (r0, c0) of the canvases `index` of `ink` (B, H, W) with the camera at
        `pose` (both of those canvases) into the map: the thresholded reading where valid, the map's value
        elsewhere."""
        h, w = ink.shape[1], ink.shape[2]
        k = torch.arange(n, device=self.device)
        rr = r0[:, None] + k[None]  # (b, n) canvas rows
        cc = c0[:, None] + k[None]
        inside = (((rr >= 0) & (rr < h))[:, :, None] & ((cc >= 0) & (cc < w))[:, None, :]).reshape(len(pose), -1)
        flat = (rr.clamp(0, h - 1)[:, :, None] * w + cc.clamp(0, w - 1)[:, None, :]).reshape(len(pose), -1)
        cells = torch.stack([((cc.to(torch.float64) + 0.5) / self.px_per_mm)[:, None, :].expand(-1, n, -1),
                             ((rr.to(torch.float64) + 0.5) / self.px_per_mm)[:, :, None].expand(-1, -1, n)], -1)
        reading, valid = view.read(ink[index], pose, cells)
        use = valid.reshape(len(pose), -1) & inside
        m = self.map.view(self.map.shape[0], -1)[index]
        s = self.seen.view(self.seen.shape[0], -1)[index]
        value = (reading.reshape(len(pose), -1) >= THRESHOLD).to(m.dtype)
        m.scatter_(1, flat, torch.where(use, value, torch.gather(m, 1, flat)))
        s.scatter_(1, flat, torch.gather(s, 1, flat) | use)
        self.map.view(self.map.shape[0], -1)[index] = m
        self.seen.view(self.seen.shape[0], -1)[index] = s

    def step_read(self, ink: torch.Tensor, pose: torch.Tensor) -> None:
        """The step reading: the `WINDOW_MM` window around each pose's handle, of the canvases `ink` (B, H, W)."""
        origin = torch.floor(pose[:, 0:2].flip(-1) * self.px_per_mm).long() - self.n // 2
        everyone = torch.arange(len(pose), device=self.device)
        self._read(self.step_view, ink, pose, origin[:, 0], origin[:, 1], self.n, everyone)

    def read(self, world: GpuBrushStepper, twin: GpuBrushStepper, rows: torch.Tensor, lengths: torch.Tensor,
             t: int) -> tuple[torch.Tensor, torch.Tensor]:
        pose = twin.pose()
        b = len(pose)
        everyone = torch.arange(b, device=self.device)
        ink = world.mask().to(torch.float32)
        self.predict(world, twin)
        if self.hover and t + 1 < rows.shape[1]:
            rise = (rows[:, t, 2] <= -LIFT_MM) & (rows[:, t + 1, 2] > -LIFT_MM) & (t + 1 < lengths)
            if bool(rise.any()):
                index = everyone[rise]
                pressed = rows[index, t + 1:, 2] > 0.0
                first = (torch.argmax(pressed.to(torch.int64), dim=1) + t + 1).clamp(max=rows.shape[1] - 1)
                hover = torch.zeros(len(index), 6, dtype=pose.dtype, device=self.device)
                hover[:, 0:2] = rows[index, first, 0:2].to(pose.dtype)
                hover[:, 2] = -HOVER_MM
                zero = torch.zeros(len(index), dtype=torch.long, device=self.device)
                for c in range(0, len(index), HOVER_CHUNK):
                    part = slice(c, c + HOVER_CHUNK)
                    self._read(self.hover_view, ink, hover[part], zero[part], zero[part], world.shape[0],
                               index[part])
                self.hover_reads += len(index)
        self.step_read(ink, pose)
        state = twin.state_vector() if self.state_from == "twin" else world.state_vector()
        return state, self.map
