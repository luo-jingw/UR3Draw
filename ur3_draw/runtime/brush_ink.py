"""Brush ink of the drawing scene (`InkModel`): the selected footprint model's footprints stamped into the paper
texture.

The footprint model is `build_footprint_model(config, INK_SUBSTEP_DT)` (`ur3_draw/brush/footprint_factory.py`): the
kinematic `BrushFootprintModel` when `BrushConfig.dragged` is None, otherwise the dragged-contact
`DraggedFootprintModel`. `INK_SUBSTEP_DT` is the time of one footprint update, the control step 1 / `CONTROL_FREQ`
(`ur3_draw/runtime/episode_runner.py`) divided into `INK_SUBSTEPS` updates.

Press depth d = paper-top height - tip-site z (world m); the brush is pressed when d > 0. Each `update` with the
post-step tip, its yaw psi (rad about world z) and its lean beta (rad from vertical) towards the azimuth phi (rad,
world xy; `InkModel`, `ToolOrientation`):
1. Sub-steps from the previous step's tip to this one (`InkSubsteps` of `INK_SUBSTEPS`, `ink_substeps.py`; the
   first update after `reset` has one): the tip xy is interpolated linearly; the depth is interpolated while the brush
   is pressed at both ends, otherwise the sub-steps before the last have depth 0 and the last has this step's depth
   (touch-down and lift happen at a step boundary); the yaw is interpolated linearly over the yaw change wrapped to
   [-pi, pi], psi_prev + a * remainder(psi - psi_prev, 2 pi) at a = k / `INK_SUBSTEPS`; the lean as the vector beta
   (cos phi, sin phi), linearly, so a lean passing through vertical has no azimuth jump (a vertical tool at both ends
   stays exactly vertical).
2. Each sub-step sets the footprint model's yaw (`FootprintModel.set_yaw`, the first call after `reset` sets the
   model's reference) and lean (`FootprintModel.set_lean`) and advances it (`FootprintModel.advance`); each footprint
   (world xy) is stamped into `PaperRaster` where it lies on the paper (`PaperSheet.to_nominal`): the raster is in the
   paper's frame and the ink moves with the paper when the sheet moves.
3. The texels over the stamped footprints' bounding box are written into the paper texture, `model.tex_data` of
   `texture_id`: each texel shows the raster pixel under its centre (texel columns along world +x, rows along world
   -y, `SheetSpecBuilder.add_textured_paper`), in `BrushConfig.ink_rgb` where that pixel is inked and in the paper
   colour, the texture as compiled, where it is clear. `InkChange.texture_id` is set when a footprint was stamped.
4. The tuft geom is set from the step's depth, clipped to [0, `max_depth`], along the brush axis: a = d / cos beta
   (a = d for a vertical tool). Rest length L shortens to L - a, its radius grows by sqrt(L / (L - a)) (constant
   ellipsoid volume), and its centre moves a / 2 back along the brush axis, so the visible tuft ends at the paper top
   while its ferrule end stays fixed. `InkChange.kinematics` is set when the tuft changed.
5. Recorded: d after the step (0 in the air), the bristle direction of the step's last footprint ((0, 0) in the air),
   its belly radius (0 in the air) and psi as given. `footprint()` returns that last footprint (None in the air).

Read-outs (no change of state): `bristle_state()`, the dragged-contact model's bristle state (`DraggedBrushState`;
None for the kinematic model), and `last_pose()`, the tip pose of the latest update (`SubstepPose`, None after
`reset`).

`BrushInk` owns the footprint model, the paper texture pixels, the tuft's `model.geom_size` and `model.geom_pos`,
the step records and the inking count (updates that stamped at least one footprint). Coverage is the share of target
points on inked raster pixels (world points taken onto the paper by the sheet); points off the paper are not covered.
`sheet` is the `PaperSheet` the ink reads the paper's pose from (`DrawingRig` builds it with the brush scene).
`reset_bristles()` sets the footprint model back to a brush that has not touched the paper (an ink station's
grooming), keeping the ink on the paper.
"""

import math

import mujoco
import numpy as np

from ur3_draw.brush.dragged_brush_state import DraggedBrushState
from ur3_draw.brush.dragged_footprint import DraggedFootprintModel
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush.footprint_protocol import BrushFootprint, FootprintModel
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.runtime.episode_runner import CONTROL_FREQ
from ur3_draw.runtime.ink_model import InkChange, InkRecord
from ur3_draw.runtime.ink_substeps import InkSubsteps, SubstepPose
from ur3_draw.runtime.paper_sheet import PaperSheet

INK_SUBSTEPS: int = 8  # footprint updates per control step
INK_SUBSTEP_DT: float = 1.0 / (CONTROL_FREQ * INK_SUBSTEPS)  # s per footprint update
RGB_CHANNELS: int = 3


class BrushInk:
    def __init__(self, model: mujoco.MjModel, texture_id: int, tuft_geom_id: int, canvas: CanvasConfig,
                 frame: PainterFrame, config: BrushConfig, sheet: PaperSheet) -> None:
        self._model = model
        self.sheet = sheet
        self._config = config
        self._texture_id = texture_id
        self._tuft = tuft_geom_id
        origin = np.asarray(frame.origin_world, dtype=float)
        self._paper_top = float(origin[2]) + canvas.canvas_map.paper_top_z
        self._raster = PaperRaster(origin[:2] + np.asarray(canvas.paper.centre_xy), np.asarray(canvas.paper.size_xy),
                                   config.paper_px_per_m)
        self._footprints: FootprintModel = build_footprint_model(config, INK_SUBSTEP_DT)
        self._footprint: BrushFootprint | None = None
        rows, cols = self._raster.mask().shape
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
        self._ink_rgb = np.round(255.0 * np.asarray(config.ink_rgb)).astype(np.uint8)
        self._tuft_size = model.geom_size[tuft_geom_id].copy()
        self._tuft_pos = model.geom_pos[tuft_geom_id].copy()
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[tuft_geom_id])
        self._tuft_axis = rotation.reshape(3, 3)[:, 2]  # body frame, from the ferrule towards the tip
        self._tuft_depth = 0.0
        self._substeps = InkSubsteps(INK_SUBSTEPS)
        self._last: SubstepPose | None = None  # pose of the previous update
        self._count = 0
        self._depth: list[float] = []
        self._dir: list[np.ndarray] = []
        self._radius: list[float] = []
        self._yaw: list[float] = []

    def reset(self) -> InkChange:
        self._raster.reset()
        self._texels[:] = self._paper_texels
        self._footprints.reset()
        self._footprint = None
        self._set_tuft(0.0)
        self._last = None
        self._count = 0
        self._depth.clear()
        self._dir.clear()
        self._radius.clear()
        self._yaw.clear()
        return InkChange(kinematics=True, texture_id=self._texture_id)

    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange:
        xy = np.array(tip_world[:2], dtype=float)
        depth = self._paper_top - float(tip_world[2])
        yaw = float(tip_yaw)
        if not (math.isfinite(tip_lean) and math.isfinite(tip_lean_azimuth)) or not 0.0 <= tip_lean < 0.5 * math.pi:
            raise ValueError(f"tip lean {tip_lean}, azimuth {tip_lean_azimuth}: expected a finite lean in [0, pi / 2)")
        lean = float(tip_lean) * np.array([math.cos(tip_lean_azimuth), math.sin(tip_lean_azimuth)])
        box_lo = np.array([np.inf, np.inf])
        box_hi = np.array([-np.inf, -np.inf])
        last = None
        current = SubstepPose(xy=xy, depth=depth, yaw=yaw, lean=lean)
        for sub in self._substeps.split(self._last, current):
            self._footprints.set_yaw(sub.yaw)
            self._footprints.set_lean(math.hypot(float(sub.lean[0]), float(sub.lean[1])),
                                      math.atan2(float(sub.lean[1]), float(sub.lean[0])))
            footprint = self._footprints.advance(sub.xy, sub.depth)
            last = footprint
            if footprint is None:
                continue
            on_paper = self.sheet.to_nominal(footprint.polygon_xy)
            self._raster.stamp(on_paper)
            px = self._raster.world_to_px(on_paper)
            box_lo = np.minimum(box_lo, px.min(axis=0))
            box_hi = np.maximum(box_hi, px.max(axis=0))
        self._last = current
        self._footprint = last
        stamped = bool(np.all(np.isfinite(box_lo)))
        if stamped:
            self._count += 1
            self._write_texels(box_lo, box_hi)
        self._depth.append(max(0.0, depth))
        self._dir.append(last.bristle_dir if last is not None else np.zeros(2))
        self._radius.append(last.radius if last is not None else 0.0)
        self._yaw.append(yaw)
        tuft_changed = self._set_tuft(min(max(depth, 0.0), self._config.max_depth) / math.cos(tip_lean))
        return InkChange(kinematics=tuft_changed, texture_id=self._texture_id if stamped else None)

    @property
    def raster(self) -> PaperRaster:
        """The paper raster (in the paper's frame), for reading; the ink writes it."""
        return self._raster

    def reset_bristles(self) -> None:
        """The footprint model as after `reset` (bristles straight, no contact), the ink kept."""
        self._footprints.reset()
        self._footprint = None
        self._last = None

    def bristle_state(self) -> DraggedBrushState | None:
        if isinstance(self._footprints, DraggedFootprintModel):
            return self._footprints.state()
        return None

    def last_pose(self) -> SubstepPose | None:
        return self._last

    def count(self) -> int:
        """Updates that stamped at least one footprint."""
        return self._count

    def footprint(self) -> BrushFootprint | None:
        """The footprint of the last sub-step of the latest `update`; None after `reset` and while lifted."""
        return self._footprint

    def coverage(self, pressed_targets_xy: np.ndarray) -> float:
        targets = np.asarray(pressed_targets_xy, dtype=float).reshape(-1, 2)
        if len(targets) == 0:
            return 0.0
        mask = self._raster.mask()
        px = np.floor(self._raster.world_to_px(self.sheet.to_nominal(targets))).astype(np.int64)
        on_paper = (px[:, 0] >= 0) & (px[:, 0] < mask.shape[0]) & (px[:, 1] >= 0) & (px[:, 1] < mask.shape[1])
        inked = np.zeros(len(targets), dtype=bool)
        inked[on_paper] = mask[px[on_paper, 0], px[on_paper, 1]] == INK
        return float(inked.mean())

    def record(self) -> InkRecord:
        return InkRecord(dots_xyz=None, press_depth=np.array(self._depth, dtype=float),
                         bristle_dir=np.array(self._dir, dtype=float).reshape(-1, 2),
                         footprint_radius=np.array(self._radius, dtype=float),
                         paper_mask=self._raster.mask().copy(), yaw=np.array(self._yaw, dtype=float),
                         paper_tone=None)

    def _write_texels(self, box_lo: np.ndarray, box_hi: np.ndarray) -> None:
        """Texels over raster rows i0..i1 and columns j0..j1 (continuous bounds `box_lo`, `box_hi`)."""
        mask = self._raster.mask()
        rows, cols = mask.shape
        i0, j0 = np.maximum(np.floor(box_lo).astype(np.int64), 0)
        i1, j1 = np.minimum(np.ceil(box_hi).astype(np.int64), [rows - 1, cols - 1])
        if i1 < i0 or j1 < j0:
            return
        c0 = int(np.searchsorted(self._px_of_texel_col, i0, side="left"))
        c1 = int(np.searchsorted(self._px_of_texel_col, i1, side="right"))
        increasing = self._px_of_texel_row[::-1]
        height = len(increasing)
        r0 = height - int(np.searchsorted(increasing, j1, side="right"))
        r1 = height - int(np.searchsorted(increasing, j0, side="left"))
        if c1 <= c0 or r1 <= r0:
            return
        # [texel row, texel column] -> mask[raster row under the column, raster column under the row]
        inked = mask[self._px_of_texel_col[None, c0:c1], self._px_of_texel_row[r0:r1, None]] == INK
        self._texels[r0:r1, c0:c1] = np.where(inked[:, :, None], self._ink_rgb, self._paper_texels[r0:r1, c0:c1])

    def _set_tuft(self, depth: float) -> bool:
        """Tuft visual at the press depth `depth` along the brush axis (module docstring, step 4); True when it
        changed."""
        if depth == self._tuft_depth:
            return False
        half_length = self._tuft_size[2]
        shortened = half_length - depth / 2.0
        size = self._tuft_size.copy()
        size[:2] *= np.sqrt(half_length / shortened)
        size[2] = shortened
        self._model.geom_size[self._tuft] = size
        self._model.geom_pos[self._tuft] = self._tuft_pos - (depth / 2.0) * self._tuft_axis
        self._tuft_depth = depth
        return True
