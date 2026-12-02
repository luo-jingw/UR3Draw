"""Pencil ink of the drawing scene (`InkModel`): graphite deposited along the tip path into a `GraphiteCanvas` and
shown in the paper texture.

Press depth d = paper-top height - tip-site z (world m); the pencil is pressed when d > 0. The holder turns the depth
into the normal force F = `PencilConfig.force(d)` = `holder_stiffness` * clip(d, 0, `max_depth`). Each `update` with
the post-step tip (the yaw and the lean are not used: the pencil is round and vertical):
1. Sub-steps from the previous step's tip to this one, as `BrushInk` (`INK_SUBSTEPS`; the first update after `reset`
   has one): the tip xy is interpolated linearly; the depth is interpolated while the pencil is pressed at both ends,
   otherwise the sub-steps before the last have depth 0 and the last has this step's depth (touch-down and lift happen
   at a step boundary).
2. Each pressed sub-step deposits at its tip xy (`GraphiteCanvas.deposit`) with F = `force(sub-step depth)` and
   slide = |xy - xy_prev| / `INK_SUBSTEPS`, the xy length of each sub-step (0 for the first update after `reset`,
   so its deposit counts `min_slide`), with the held tip's grade and contact radius (`PencilTip`); with
   `setup.wear` the held tip then wears by the graphite that left it (`PencilTip.wear`, by the pencil's
   `wear_model`).
3. The texels over the touched pixels' bounding box are written into the paper texture, `model.tex_data` of
   `texture_id`: each texel shows the raster pixel under its centre (texel columns along world +x, rows along world
   -y, `SheetSpecBuilder.add_textured_paper`, the mapping of `BrushInk`), with T = `GraphiteCanvas.tone_uint8` of that
   pixel and a = T / 255: texel = round(paper * (1 - a) + 255 * `graphite_rgb` * a) per channel (float64, half to
   even), paper the texture as compiled. The texture therefore shows the recorded `paper_tone` exactly.
   `InkChange.texture_id` is set when a deposit touched the raster.
4. The pencil geom moves back along its axis (from the tip towards the gripper) by the step's depth clipped to
   [0, `max_depth`], so its visible tip stays at the paper top while the tip site lies below it, as the pencil sliding
   into its compliant holder. `InkChange.kinematics` is set when it moved.
5. Stations (`setup.stations`, `StationLayout`, painter frame): the tip touches the sharpening area or a tray slot
   when its xy lies within the station's radius and its height within `z_tolerance` of the station's top. After
   `dwell_rows` consecutive updates touching the sharpening area the held tip is sharpened (`PencilTip.sharpen`);
   after `dwell_rows` touching a slot that holds a pencil, the held pencil and the slot's change places (tip state
   and body colour). A station acts once per visit: the tip must leave it before it acts again.
6. Pencil length: the pencil is held at the same place, so a tip shortened by s (from `config.length`) lies s closer
   to the gripper. The pencil geom keeps its gripper end (half-length tip length / 2, centre moved back by s / 2).
   With `setup.length_known` the tip site `model.site_pos` moves back along the pencil axis by s, and IK follows the
   moved site. Without it the site stays at the configured length, and the real tip is `physical_tip(site)`: the site
   moved up by s (the pencil is vertical). The ink deposits, the stations and the depth use the real tip.
7. Recorded: d after the step (0 in the air).

`PencilInk(model, texture_id, pencil_geom_id, tip_site_id, slot_geom_ids, canvas, frame, config, setup)`
(`PencilSetup`; `PencilSetup.plain()` draws as before tip state existed) owns the sub-step state, the graphite canvas,
the paper texture pixels, the held tip and the tray's tips, the pencil geom's `model.geom_pos` / `geom_size`, the
tip site's `model.site_pos`, the slot geoms' `model.geom_rgba`, the step records and the inking count (updates with at
least one pressed sub-step). `tip()` is the held tip; `held()` and `tray()` are read-only `TipState` copies of the
held tip and of the tips lying in the tray (None for an empty slot). `reset` restores the setup's tips. Coverage is the share of
target points on raster pixels holding graphite; points off the paper are not covered.
"""

import mujoco
import numpy as np

from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.station_config import StationLayout
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.pencil.pencil_tip import PencilTip, TipState
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS, RGB_CHANNELS
from ur3_draw.runtime.ink_model import InkChange, InkRecord
from ur3_draw.runtime.pencil_setup import PencilSetup

TONE_SCALE: float = 255.0  # uint8 tone of darkness 1


class PencilInk:
    def __init__(self, model: mujoco.MjModel, texture_id: int, pencil_geom_id: int, tip_site_id: int,
                 slot_geom_ids: tuple[int, ...], canvas: CanvasConfig, frame: PainterFrame, config: PencilConfig,
                 setup: PencilSetup) -> None:
        stations = setup.stations
        if len(slot_geom_ids) != (0 if stations is None else len(stations.slots)):
            raise ValueError(f"{len(slot_geom_ids)} slot geoms for the stations' slots")
        self._model = model
        self._config = config
        self._setup = setup
        self._frame = frame
        self._site = tip_site_id
        self._slot_geoms = tuple(slot_geom_ids)
        self._site_pos = model.site_pos[tip_site_id].copy()
        self._geom_half = float(model.geom_size[pencil_geom_id][1])
        self._held_rgba = model.geom_rgba[pencil_geom_id].copy()
        self._slot_rgba = [model.geom_rgba[g].copy() for g in self._slot_geoms]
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
        self._geom_pos0 = model.geom_pos[pencil_geom_id].copy()
        self._geom_pos = self._geom_pos0.copy()
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[pencil_geom_id])
        self._axis = rotation.reshape(3, 3)[:, 2]  # body frame, along the pencil towards the tip
        self._geom_depth = 0.0
        self._last_xy: np.ndarray | None = None
        self._last_depth = 0.0
        self._count = 0
        self._depth: list[float] = []
        self._tip = setup.held_tip(config)
        self._tray: list[PencilTip | None] = list(setup.tray_tips(config))
        self._tray_rgba = [g.copy() for g in self._slot_rgba]
        self._body_rgba = self._held_rgba.copy()
        self._dwell = 0
        self._at: int | None = None  # station touched: -1 the sharpening area, i >= 0 slot i
        self._acted = False

    def tip(self) -> PencilTip:
        return self._tip

    def held(self) -> TipState:
        return self._tip.state()

    def raster_shape(self) -> tuple[int, int]:
        """(rows, columns) of the graphite raster over the paper (`GraphiteCanvas.shape`)."""
        return self._canvas.shape

    def tray(self) -> tuple[TipState | None, ...]:
        return tuple(None if t is None else t.state() for t in self._tray)

    def reset(self) -> InkChange:
        self._canvas.reset()
        self._texels[:] = self._paper_texels
        self._tip = self._setup.held_tip(self._config)
        self._tray = list(self._setup.tray_tips(self._config))
        self._body_rgba = self._held_rgba.copy()
        self._tray_rgba = [g.copy() for g in self._slot_rgba]
        self._dwell, self._at, self._acted = 0, None, False
        self._show()
        self._set_pencil(0.0, force=True)
        self._last_xy = None
        self._last_depth = 0.0
        self._count = 0
        self._depth.clear()
        return InkChange(kinematics=True, texture_id=self._texture_id)

    def physical_tip(self, site_world: np.ndarray) -> np.ndarray:
        """(3,) world m: the held pencil's real tip for the tool-tip site at `site_world` (module docstring step 6)."""
        tip = np.array(site_world, dtype=float)
        if not self._setup.length_known:
            tip[2] += self._config.length - self._tip.length
        return tip

    def update(self, tip_world: np.ndarray, tip_yaw: float, tip_lean: float = 0.0,
               tip_lean_azimuth: float = 0.0) -> InkChange:
        """Deposits along the path from the previous tip to the real tip of the site at `tip_world` (3,) m; the yaw
        and lean are not used."""
        tip_world = self.physical_tip(tip_world)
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
            deposit = self._canvas.deposit(sub_xy, self._config.force(sub_depth), slide, self._tip.grade,
                                           self._tip.radius)
            if self._setup.wear:
                self._tip.wear(deposit.graphite)
            rows, cols = deposit.rows, deposit.cols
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
        changed = self._stations(np.asarray(tip_world, dtype=float))
        moved = self._set_pencil(min(max(depth, 0.0), self._config.max_depth), force=changed)
        return InkChange(kinematics=moved or changed, texture_id=self._texture_id if touched else None)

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

    def _set_pencil(self, depth: float, force: bool = False) -> bool:
        """Pencil geom moved back along its axis by `depth` in [0, max_depth] from its place for the held pencil's
        length, and the tip site to that length (module docstring, steps 4 and 6); True when it moved."""
        if depth == self._geom_depth and not force:
            return False
        shortened = self._config.length - self._tip.length
        self._geom_pos = self._geom_pos0 - 0.5 * shortened * self._axis
        self._model.geom_pos[self._geom] = self._geom_pos - depth * self._axis
        self._model.geom_size[self._geom][1] = self._geom_half - 0.5 * shortened
        if self._setup.length_known:
            self._model.site_pos[self._site] = self._site_pos - shortened * self._axis
        self._geom_depth = depth
        return True

    def _stations(self, tip_world: np.ndarray) -> bool:
        """Dwell at a station and its action (module docstring, step 5); True when the held pencil changed."""
        stations = self._setup.stations
        if stations is None:
            return False
        at = self._touched(self._frame.to_painter(tip_world), stations)
        if at != self._at:
            self._at, self._dwell, self._acted = at, 0, False
        if at is None or self._acted:
            return False
        self._dwell += 1
        if self._dwell < stations.dwell_rows:
            return False
        self._acted = True
        if at < 0:
            self._tip.sharpen()
            return True
        lying = self._tray[at]
        if lying is None:
            return False
        self._tray[at], self._tip = self._tip, lying
        self._tray_rgba[at], self._body_rgba = self._body_rgba, self._tray_rgba[at]
        self._show()
        return True

    @staticmethod
    def _touched(p: np.ndarray, stations: StationLayout) -> int | None:
        """-1 for the sharpening area, the slot index for a tray slot, None for no station."""
        sharpener = np.asarray(stations.sharpener_xy, dtype=float)
        if (np.linalg.norm(p[:2] - sharpener) <= stations.sharpener_radius and
                abs(p[2] - stations.sharpener_top_z) <= stations.z_tolerance):
            return -1
        if abs(p[2] - stations.tray_top_z) <= stations.z_tolerance:
            for i, slot in enumerate(stations.slots):
                if np.linalg.norm(p[:2] - np.asarray(slot.centre_xy, dtype=float)) <= stations.slot_radius:
                    return i
        return None

    def _show(self) -> None:
        """Body colours of the held pencil and of the pencils lying in the tray (empty slots transparent)."""
        self._model.geom_rgba[self._geom] = self._body_rgba
        for i, geom in enumerate(self._slot_geoms):
            rgba = self._tray_rgba[i].copy()
            rgba[3] = rgba[3] if self._tray[i] is not None else 0.0
            self._model.geom_rgba[geom] = rgba
