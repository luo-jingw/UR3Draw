"""Pencil ink of the drawing scene (`InkModel`): graphite deposited along the tip path into a `GraphiteCanvas` and
shown in the paper texture.

Press depth d = paper-top height - tip-site z (world m); the pencil is pressed when d > 0. The holder turns the depth
into the normal force F = `PencilConfig.force(d)` = `holder_stiffness` * clip(d, 0, `max_depth`). Each `update` with
the post-step tip (the yaw is not used: the pencil is round and vertical):
1. Sub-steps from the previous step's tip to this one, as `BrushInk` (`INK_SUBSTEPS`; the first update after `reset`
   has one): the tip xy is interpolated linearly; the depth is interpolated while the pencil is pressed at both ends,
   otherwise the sub-steps before the last have depth 0 and the last has this step's depth (touch-down and lift happen
   at a step boundary).
2. Each pressed sub-step deposits at its tip xy (`GraphiteCanvas.deposit`) with F = `force(sub-step depth)` and
   slide = |xy - xy_prev| / `INK_SUBSTEPS`, the xy length of each sub-step (0 for the first update after `reset`,
   so its deposit counts `min_slide`).
3. The texels over the touched pixels' bounding box are written into the paper texture, `model.tex_data` of
   `texture_id`: each texel shows the raster pixel under its centre (texel columns along world +x, rows along world
   -y, `SheetSpecBuilder.add_textured_paper`, the mapping of `BrushInk`), with T = `GraphiteCanvas.tone_uint8` of that
   pixel and a = T / 255: texel = round(paper * (1 - a) + 255 * `graphite_rgb` * a) per channel (float64, half to
   even), paper the texture as compiled. The texture therefore shows the recorded `paper_tone` exactly.
   `InkChange.texture_id` is set when a deposit touched the raster.
4. The pencil geom moves back along its axis (from the tip towards the gripper) by the step's depth clipped to
   [0, `max_depth`], so its visible tip stays at the paper top while the tip site lies below it, as the pencil sliding
   into its compliant holder. `InkChange.kinematics` is set when it moved.
5. Recorded: d after the step (0 in the air).

`PencilInk` owns the sub-step state, the graphite canvas, the paper texture pixels, the pencil geom's
`model.geom_pos`, the step records and the inking count (updates with at least one pressed sub-step). Coverage is the
share of target points on raster pixels holding graphite; points off the paper are not covered.
"""

import mujoco
import numpy as np

from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS, RGB_CHANNELS
from ur3_draw.runtime.ink_model import InkChange, InkRecord

TONE_SCALE: float = 255.0  # uint8 tone of darkness 1


class PencilInk:
    def __init__(self, model: mujoco.MjModel, texture_id: int, pencil_geom_id: int, canvas: CanvasConfig,
                 frame: PainterFrame, config: PencilConfig) -> None:
        self._model = model
        self._config = config
        self._texture_id = texture_id
        self._geom = pencil_geom_id
        origin = np.asarray(frame.origin_world, dtype=float)
        self._paper_top = float(origin[2]) + canvas.canvas_map.paper_top_z
        self._canvas = GraphiteCanvas(origin[:2] + np.asarray(canvas.paper.centre_xy),
                                      np.asarray(canvas.paper.size_xy), config.paper_px_per_m, config)
        rows, cols = self._canvas.shape
        height, width = int(model.tex_height[texture_id]), int(model.tex_width[texture_id])
        if int(model.tex_nchannel[texture_id]) != RGB_CHANNELS:
            raise ValueError(f"texture {texture_id} has {model.tex_nchannel[texture_id]} channels, expected "
                             f"{RGB_CHANNELS}")
        # raster row (along +x) under each texel column's centre, raster column (along +y) under each texel row's
        self._px_of_texel_col = np.floor((np.arange(width) + 0.5) * rows / width).astype(np.int64)
        self._px_of_texel_row = np.floor((1.0 - (np.arange(height) + 0.5) / height) * cols).astype(np.int64)
        start = int(model.tex_adr[texture_id])
        self._texels = model.tex_data[start:start + height * width * RGB_CHANNELS].reshape(height, width, RGB_CHANNELS)
        self._paper_texels = self._texels.copy()
        self._graphite_rgb = TONE_SCALE * np.asarray(config.graphite_rgb, dtype=float)
        self._geom_pos = model.geom_pos[pencil_geom_id].copy()
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[pencil_geom_id])
        self._axis = rotation.reshape(3, 3)[:, 2]  # body frame, along the pencil towards the tip
        self._geom_depth = 0.0
        self._last_xy: np.ndarray | None = None
        self._last_depth = 0.0
        self._count = 0
        self._depth: list[float] = []

    def reset(self) -> InkChange:
        self._canvas.reset()
        self._texels[:] = self._paper_texels
        self._set_pencil(0.0)
        self._last_xy = None
        self._last_depth = 0.0
        self._count = 0
        self._depth.clear()
        return InkChange(kinematics=True, texture_id=self._texture_id)

    def update(self, tip_world: np.ndarray, tip_yaw: float) -> InkChange:
        """Deposits along the path from the previous tip to `tip_world` (3,) m; `tip_yaw` is not used."""
        xy = np.array(tip_world[:2], dtype=float)
        depth = self._paper_top - float(tip_world[2])
        slide = 0.0 if self._last_xy is None else float(np.linalg.norm(xy - self._last_xy)) / INK_SUBSTEPS
        box_lo = [np.iinfo(np.int64).max, np.iinfo(np.int64).max]
        box_hi = [-1, -1]
        pressed = False
        for sub_xy, sub_depth in self._substeps(xy, depth):
            if sub_depth <= 0.0:
                continue
            pressed = True
            rows, cols = self._canvas.deposit(sub_xy, self._config.force(sub_depth), slide)
            if rows.stop > rows.start and cols.stop > cols.start:
                box_lo = [min(box_lo[0], rows.start), min(box_lo[1], cols.start)]
                box_hi = [max(box_hi[0], rows.stop), max(box_hi[1], cols.stop)]
        self._last_xy = xy
        self._last_depth = depth
        self._count += int(pressed)
        touched = box_hi[0] > box_lo[0] and box_hi[1] > box_lo[1]
        if touched:
            self._write_texels(slice(box_lo[0], box_hi[0]), slice(box_lo[1], box_hi[1]))
        self._depth.append(max(0.0, depth))
        moved = self._set_pencil(min(max(depth, 0.0), self._config.max_depth))
        return InkChange(kinematics=moved, texture_id=self._texture_id if touched else None)

    def count(self) -> int:
        """Updates with at least one pressed sub-step."""
        return self._count

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        targets = np.asarray(pressed_targets_xy, dtype=float).reshape(-1, 2)
        if len(targets) == 0:
            return 0.0
        tone = self._canvas.tone()
        px = np.floor(self._canvas.world_to_px(targets)).astype(np.int64)
        on_paper = (px[:, 0] >= 0) & (px[:, 0] < tone.shape[0]) & (px[:, 1] >= 0) & (px[:, 1] < tone.shape[1])
        marked = np.zeros(len(targets), dtype=bool)
        marked[on_paper] = tone[px[on_paper, 0], px[on_paper, 1]] > 0.0
        return float(marked.mean())

    def record(self) -> InkRecord:
        return InkRecord(dots_xyz=None, press_depth=np.array(self._depth, dtype=float), bristle_dir=None,
                         footprint_radius=None, paper_mask=None, yaw=None, paper_tone=self._canvas.tone_uint8())

    def _substeps(self, xy: np.ndarray, depth: float) -> list[tuple[np.ndarray, float]]:
        """(tip xy, depth) of each sub-step from the previous update to this one (module docstring, step 1)."""
        if self._last_xy is None:
            return [(xy, depth)]
        pressed = self._last_depth > 0.0 and depth > 0.0
        steps = []
        for k in range(1, INK_SUBSTEPS + 1):
            a = k / INK_SUBSTEPS
            sub_xy = (1.0 - a) * self._last_xy + a * xy
            if pressed:
                sub_depth = (1.0 - a) * self._last_depth + a * depth
            else:
                sub_depth = depth if k == INK_SUBSTEPS else 0.0
            steps.append((sub_xy, sub_depth))
        return steps

    def _write_texels(self, rows: slice, cols: slice) -> None:
        """Texels whose centres lie over raster rows `rows` and columns `cols` (module docstring, step 3)."""
        c0 = int(np.searchsorted(self._px_of_texel_col, rows.start, side="left"))
        c1 = int(np.searchsorted(self._px_of_texel_col, rows.stop - 1, side="right"))
        increasing = self._px_of_texel_row[::-1]
        height = len(increasing)
        r0 = height - int(np.searchsorted(increasing, cols.stop - 1, side="right"))
        r1 = height - int(np.searchsorted(increasing, cols.start, side="left"))
        if c1 <= c0 or r1 <= r0:
            return
        tone = self._canvas.tone_uint8(rows, cols)
        # [texel row, texel column] -> tone[raster row under the column, raster column under the row]
        a = tone[self._px_of_texel_col[None, c0:c1] - rows.start,
                 self._px_of_texel_row[r0:r1, None] - cols.start].astype(np.float64)[:, :, None] / TONE_SCALE
        paper = self._paper_texels[r0:r1, c0:c1].astype(np.float64)
        self._texels[r0:r1, c0:c1] = np.rint(paper * (1.0 - a) + self._graphite_rgb * a).astype(np.uint8)

    def _set_pencil(self, depth: float) -> bool:
        """Pencil geom moved back along its axis by `depth` in [0, max_depth]; True when it moved."""
        if depth == self._geom_depth:
            return False
        self._model.geom_pos[self._geom] = self._geom_pos - depth * self._axis
        self._geom_depth = depth
        return True
