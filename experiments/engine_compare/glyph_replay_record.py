"""Recording of a glyph written on the MuJoCo sheet, for replaying the brush's motion in another engine.

`GlyphReplayRecorder(session, cell_px, side, every)` is fed every row of the run (`row(row)`) and keeps the rows run
while `active` is set (the glyph's writing):
- per row: the tool-tip site (the rest tuft tip) and the handle frame (z up the handle; x the site's x, y minus its
  y) in the cell frame;
- every `every`-th row: a close-up render of a free camera tracking the tip (`CLOSE_UP` px, the model's free-camera
  field of view), its eye, look-at point and up vector in the cell frame, and the glyph cell of the paper raster.

Cell frame: millimetres; origin at the glyph cell's centre on the physical paper top; x, y the paper's nominal axes
(world x, y with the paper at its nominal pose: raster rows along x, columns along y); z up. The ink raster of the
paper is in this frame up to the shift: raster pixel (i, j) of the cell crop has its centre at
x = (i + 0.5 - side / 2) / px_per_mm, y = (j + 0.5 - side / 2) / px_per_mm.

`save(out)` writes `replay.npz` and the close-ups as `mujoco_closeup/%06d.png`.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ur3_draw.brush_pipeline.sheet_session import SheetSession

CLOSE_UP: tuple[int, int] = (720, 960)  # px, height and width
DISTANCE: float = 0.11  # m, eye to look-at point
AZIMUTH_DEG: float = 200.0  # in the cell frame
ELEVATION_DEG: float = -22.0
LOOK_HEIGHT: float = 0.004  # m, look-at point above the paper top
FOLLOW: float = 0.25  # share of the tip's move the look-at point follows per close-up
HANDLE_FROM_SITE: np.ndarray = np.diag([1.0, -1.0, -1.0])


class FreeCamera:
    """Offscreen render of a free camera (`mjCAMERA_FREE`) with the paper texture uploaded before each frame."""

    def __init__(self, model: mujoco.MjModel, size: tuple[int, int]) -> None:
        self.model = model
        self.height, self.width = size
        self.gl = mujoco.GLContext(self.width, self.height)
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self.context)
        self.scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 100)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.option = mujoco.MjvOption()
        self.rect = mujoco.MjrRect(0, 0, self.width, self.height)

    def render(self, data: mujoco.MjData, lookat: np.ndarray, azimuth_deg: float, texture_id: int) -> np.ndarray:
        self.camera.lookat[:] = lookat
        self.camera.distance = DISTANCE
        self.camera.azimuth = azimuth_deg
        self.camera.elevation = ELEVATION_DEG
        self.gl.make_current()
        mujoco.mjr_uploadTexture(self.model, self.context, texture_id)
        mujoco.mjv_updateScene(self.model, data, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL.value,
                               self.scene)
        image = np.empty((self.height, self.width, 3), dtype=np.uint8)
        mujoco.mjr_render(self.rect, self.scene, self.context)
        mujoco.mjr_readPixels(image, None, self.rect, self.context)
        return np.flipud(image).copy()

    @staticmethod
    def eye_up(lookat: np.ndarray, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """MuJoCo's free-camera pose: eye = lookat - distance * forward, up orthogonal to forward."""
        az, el = math.radians(azimuth_deg), math.radians(ELEVATION_DEG)
        forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
        return np.asarray(lookat, dtype=float) - DISTANCE * forward, up


class GlyphReplayRecorder:
    def __init__(self, session: SheetSession, cell_px: tuple[int, int], side: int, every: int) -> None:
        self.session = session
        self.u0, self.v0 = cell_px
        self.side = side
        self.every = every
        self.px_per_mm = session.brush.paper_px_per_m / 1000.0
        raster = session.rig.ink.raster
        self.centre = raster.px_to_world(np.array([self.v0 + side / 2.0, self.u0 + side / 2.0]))
        self.paper_top = session.cell.physical_paper_top
        self.camera = FreeCamera(session.model, CLOSE_UP)
        self.rows: list[int] = []
        self.tips: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []
        self.frame_rows: list[int] = []
        self.eyes: list[np.ndarray] = []
        self.lookats: list[np.ndarray] = []
        self.ups: list[np.ndarray] = []
        self.inks: list[np.ndarray] = []
        self.images: list[np.ndarray] = []
        self._look: np.ndarray | None = None
        self.active = False

    def _theta(self) -> float:
        return self.session.sheet.pose.theta

    def to_cell(self, point: np.ndarray) -> np.ndarray:
        """World point (3,) m -> cell frame mm."""
        xy = self.session.sheet.to_nominal(np.asarray(point[:2], dtype=float)) - self.centre
        return np.array([xy[0], xy[1], float(point[2]) - self.paper_top]) * 1000.0

    def to_cell_rotation(self, rotation: np.ndarray) -> np.ndarray:
        c, s = math.cos(-self._theta()), math.sin(-self._theta())
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return turn @ rotation

    def cell_ink(self) -> np.ndarray:
        mask = self.session.rig.ink.raster.mask()
        return mask[self.v0:self.v0 + self.side, self.u0:self.u0 + self.side] > 0

    def row(self, row: int) -> None:
        writer, data = self.session.writer, self.session.data
        if not self.active:
            return
        tip = writer.tip()
        site = data.site_xmat[writer.rig.scene.arm_scene.right.pen_tip_site_id].reshape(3, 3)
        self.rows.append(row)
        self.tips.append(self.to_cell(tip))
        self.frames.append(self.to_cell_rotation(site @ HANDLE_FROM_SITE))
        if row % self.every:
            return
        target = np.array([tip[0], tip[1], self.paper_top + LOOK_HEIGHT])
        self._look = target if self._look is None else self._look + FOLLOW * (target - self._look)
        azimuth_world = AZIMUTH_DEG + math.degrees(self._theta())
        image = self.camera.render(data, self._look, azimuth_world, self.session.rig.scene.paper_texture_id)
        eye, up = FreeCamera.eye_up(self._look, azimuth_world)
        self.frame_rows.append(row)
        self.eyes.append(self.to_cell(eye))
        self.lookats.append(self.to_cell(self._look))
        self.ups.append(self.to_cell_rotation(np.diag([1.0, 1.0, 1.0])) @ up)
        self.inks.append(np.packbits(self.cell_ink()))
        self.images.append(image)

    def save(self, out: Path, target: np.ndarray) -> None:
        frames_dir = out / "mujoco_closeup"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for k, image in enumerate(self.images):
            Image.fromarray(image).save(frames_dir / f"{k:06d}.png")
        np.savez_compressed(
            out / "replay.npz", rows=np.array(self.rows), tips_mm=np.array(self.tips),
            handle_frames=np.array(self.frames), frame_rows=np.array(self.frame_rows), eyes_mm=np.array(self.eyes),
            lookats_mm=np.array(self.lookats), ups=np.array(self.ups), inks_packed=np.array(self.inks),
            side=self.side, px_per_mm=self.px_per_mm, target=target,
            fovy_deg=float(self.session.model.vis.global_.fovy), close_up=np.array(CLOSE_UP),
            row_hz=20.0, final_ink=self.cell_ink(),
            tuft_length_mm=self.session.brush.tuft_length * 1000.0,
            tuft_diameter_mm=self.session.brush.tuft_diameter * 1000.0,
            handle_diameter_mm=self.session.brush.handle_diameter * 1000.0)
