"""Per-row state of the brush ink of a run, rebuilt by feeding the run's tips to the brush's own ink model.

`InkTracer(ink, frame, canvas, brush).trace(tips_world, yaw, lean, azimuth, rows)` -> `InkTrace`. `ink` is a
`BrushInk` of the brush scene (`DrawingRig.tool_ink`); it is reset, then updated once per traced row t with
`tips_world[t]`, `yaw[t]` and, when given, `lean[t]` and `azimuth[t]` (otherwise the vertical tool,
`InkModel.update(tip, yaw)`), and after each update the footprint of the update's last sub-step
(`BrushInk.footprint`) is read. This is the rebuild of `scripts/brush_episode_video.py` and `PlanInkReplay`:
- a stored episode: row t is updated with `obs/pen_tip_world[t + 1]` (the tool tip after step t), `arrays/yaw[t]`,
  `arrays/lean[t]` and `arrays/lean_azimuth[t]` (zeros when the episode is not leaned), t = 0 ... T - 2; the tip after
  the last step is not stored, so its row is not traced (`ProgramEpisode.ink_inputs`);
- the ideal replay of a row plan: every row with `PlanInkReplay.tips_world` and `PlanInkReplay.yaws`, and the planned
  leans when any row leans.

Per traced row, in the UR3 painter frame (world xy minus the painter origin; painter axes are the world axes):
- `tip_xyz`: the tip given to the ink; `depth`: the press depth after the row, max(0, paper top - tip z) with the
  arithmetic of `BrushInk` (its `arrays/press_depth`);
- the footprint of the row's last sub-step (NaN while lifted): `contact_xy` its belly centre (the dragged model's
  contact c), `anchor_xy` its handle axis at the paper plane (`BrushFootprint.handle_xy`), `bristle_dir` the unit
  deflection u, `radius` the belly radius rho, `reach` |bristle tip - centre|;
- `press_level`: the dragged model's press level p, from the belly radius rho = k_width d (1 + (press_ratio - 1) p)
  with d = min(depth, max_depth) the depth of the row's last sub-step: p = (rho / (k_width d) - 1) /
  (press_ratio - 1); NaN while lifted and for the kinematic model (no press level);
- `twist`, `lean`, `azimuth`: the pose given to the ink, the twist as the yaw minus `CanvasConfig.pen_yaw` (rad).
Rows beyond the traced ones hold NaN. `paper_mask` is the ink raster after the traced rows.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.runtime.brush_ink import BrushInk


@dataclass(frozen=True)
class InkTrace:
    rows: int  # T, rows of the run
    traced: int  # rows rebuilt, from row 0
    tip_xyz: np.ndarray  # (T, 3) painter m, the tip given to the ink
    depth: np.ndarray  # (T,) m, press depth after the row, 0 in the air
    contact_xy: np.ndarray  # (T, 2) painter m, belly centre of the last sub-step's footprint; NaN lifted
    anchor_xy: np.ndarray  # (T, 2) painter m, handle axis at the paper plane; NaN lifted
    bristle_dir: np.ndarray  # (T, 2) unit, painter (= world) axes; NaN lifted
    radius: np.ndarray  # (T,) m, belly radius; NaN lifted
    reach: np.ndarray  # (T,) m, belly centre to bristle tip; NaN lifted
    press_level: np.ndarray  # (T,) in [0, 1]; NaN lifted or kinematic
    twist: np.ndarray  # (T,) rad, yaw given to the ink - pen_yaw
    lean: np.ndarray  # (T,) rad
    azimuth: np.ndarray  # (T,) rad
    paper_mask: np.ndarray  # (H, W) uint8, the ink after the traced rows


class InkTracer:
    def __init__(self, ink: BrushInk, frame: PainterFrame, canvas: CanvasConfig, brush: BrushConfig) -> None:
        self.ink = ink
        self.frame = frame
        self.brush = brush
        self.pen_yaw = canvas.pen_yaw
        self.paper_top = float(frame.origin_world[2]) + canvas.canvas_map.paper_top_z  # world z, as `BrushInk`

    def trace(self, tips_world: np.ndarray, yaw: np.ndarray, lean: np.ndarray | None, azimuth: np.ndarray | None,
              rows: int) -> InkTrace:
        """`tips_world` (N, 3) world m, `yaw` (N,) rad absolute, `lean`, `azimuth` (N,) rad or both None; N <= `rows`
        traced rows (module docstring)."""
        tips = np.asarray(tips_world, dtype=float).reshape(-1, 3)
        n = len(tips)
        if (lean is None) != (azimuth is None):
            raise ValueError("lean and azimuth go together")
        if np.shape(yaw) != (n,) or (lean is not None and (np.shape(lean) != (n,) or np.shape(azimuth) != (n,))):
            raise ValueError(f"{n} tips, yaw {np.shape(yaw)}, lean {np.shape(lean)}, azimuth {np.shape(azimuth)}")
        if n > rows:
            raise ValueError(f"{n} tips for {rows} rows")
        dragged = self.brush.dragged
        out_tip = np.full((rows, 3), np.nan)
        depth = np.full(rows, np.nan)
        contact, anchor, bristle = np.full((rows, 2), np.nan), np.full((rows, 2), np.nan), np.full((rows, 2), np.nan)
        radius, reach, press = np.full(rows, np.nan), np.full(rows, np.nan), np.full(rows, np.nan)
        twist, leans, azimuths = np.full(rows, np.nan), np.full(rows, np.nan), np.full(rows, np.nan)
        origin = self.frame.origin_world
        self.ink.reset()
        for t in range(n):
            if lean is None or azimuth is None:
                self.ink.update(tips[t], float(yaw[t]))
                leans[t], azimuths[t] = 0.0, 0.0
            else:
                self.ink.update(tips[t], float(yaw[t]), float(lean[t]), float(azimuth[t]))
                leans[t], azimuths[t] = float(lean[t]), float(azimuth[t])
            out_tip[t] = tips[t] - origin
            twist[t] = float(yaw[t]) - self.pen_yaw
            footprint = self.ink.footprint()
            d = max(0.0, self.paper_top - float(tips[t, 2]))
            depth[t] = d
            if footprint is None:
                continue
            contact[t] = footprint.centre_xy - origin[:2]
            anchor[t] = footprint.handle_xy - origin[:2]
            bristle[t] = footprint.bristle_dir
            radius[t] = footprint.radius
            reach[t] = float(np.linalg.norm(footprint.tip_xy - footprint.centre_xy))
            if dragged is not None and dragged.press_ratio != 1.0:
                belly = dragged.k_width * min(d, self.brush.max_depth)
                press[t] = (footprint.radius / belly - 1.0) / (dragged.press_ratio - 1.0)
        record = self.ink.record()
        if record.paper_mask is None:
            raise ValueError("the brush ink record has no paper mask")
        return InkTrace(rows=rows, traced=n, tip_xyz=out_tip, depth=depth, contact_xy=contact, anchor_xy=anchor,
                        bristle_dir=bristle, radius=radius, reach=reach, press_level=press, twist=twist, lean=leans,
                        azimuth=azimuths, paper_mask=record.paper_mask)
