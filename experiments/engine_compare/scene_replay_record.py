"""Recording of a whole sheet run for re-rendering it in another engine: the scene's visible geoms once, and per video
frame their poses, the paper's ink, the brush footprint and MuJoCo's own renders of the same views.

`SceneReplayRecorder(session, every)`:
- static (`save`): every geom of visual groups 0-2 (`geom_group` < 3): type, size, rgba (the material's when it has
  one), mesh vertices and faces for mesh geoms (geom frame), a label per geom (`geom_label`: geom, body and material
  names); the paper geom and the brush tuft geom; the paper raster's shape; the true `cam_high` pose and field of
  view; the wrist camera's field of view and video size;
- `frame(caption, high, wrist)`, called every `every` rows of the run with the run's video images of `cam_high` and
  the wrist camera: the simulation time, the geoms' world poses (`geom_xpos`,
  `geom_xmat`), the
  paper raster (packed bits, the paper's own frame: rows along its x, columns along its y), the footprint of the last
  sub-step (`BrushInk.footprint`: belly centre, radius, tip, world; NaN while lifted), the tool-tip site pose, the
  tracking close-up's eye and look-at point (`FreeCamera` of `glyph_replay_record.py`, world), the wrist camera's
  true world pose (mount offset included) and MuJoCo's renders of `cam_high` and the wrist camera (the video sizes)
  and of that close-up.
`save(out)` writes `<out>/scene_static.npz`, `<out>/scene_frames.npz` and the MuJoCo renders as
`<out>/mujoco_high/%06d.png`, `<out>/mujoco_close/%06d.png`, `<out>/mujoco_wrist/%06d.png`.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from experiments.engine_compare.glyph_replay_record import (AZIMUTH_DEG, CLOSE_UP, FOLLOW, LOOK_HEIGHT,
                                                              FreeCamera)
from ur3_draw.brush_pipeline.sheet_session import SheetSession
from ur3_draw.isaac_render.geom_label import geom_label
from ur3_draw.runtime.camera_offset import camera_world_pose
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA

VISIBLE_GROUPS: int = 3
PAPER_GEOM: str = "paper"
TUFT_GEOM: str = "right/brush_tuft"


class SceneReplayRecorder:
    def __init__(self, session: SheetSession, every: int) -> None:
        self.session = session
        self.every = every
        m = session.model
        self.geoms = np.array([i for i in range(m.ngeom) if m.geom_group[i] < VISIBLE_GROUPS])
        self.camera = FreeCamera(m, CLOSE_UP)
        self.site = m.site("right/pen_tip").id
        self.poses_xpos: list[np.ndarray] = []
        self.poses_xmat: list[np.ndarray] = []
        self.inks: list[np.ndarray] = []
        self.footprints: list[np.ndarray] = []
        self.tips: list[np.ndarray] = []
        self.eyes: list[np.ndarray] = []
        self.lookats: list[np.ndarray] = []
        self.captions: list[str] = []
        self.times: list[float] = []
        self.high: list[np.ndarray] = []
        self.close: list[np.ndarray] = []
        self.wrist: list[np.ndarray] = []
        self.wrist_xpos: list[np.ndarray] = []
        self.wrist_xmat: list[np.ndarray] = []
        self._look: np.ndarray | None = None

    def frame(self, caption: str, high: np.ndarray, wrist: np.ndarray) -> None:
        s, d = self.session, self.session.data
        self.times.append(float(d.time))
        self.poses_xpos.append(d.geom_xpos[self.geoms].astype(np.float32))
        self.poses_xmat.append(d.geom_xmat[self.geoms].astype(np.float32))
        self.inks.append(np.packbits(s.rig.ink.raster.mask() > 0))
        fp = s.rig.ink.footprint()
        self.footprints.append(np.full(7, np.nan) if fp is None else np.concatenate(
            [fp.centre_xy, [fp.radius], fp.tip_xy, fp.bristle_dir]))
        tip = d.site_xpos[self.site].copy()
        self.tips.append(np.concatenate([tip, d.site_xmat[self.site]]))
        target = np.array([tip[0], tip[1], s.cell.physical_paper_top + LOOK_HEIGHT])
        if tip[2] > s.cell.physical_paper_top + 0.06:
            target[:2] = s.cell.paper_centre
        self._look = target if self._look is None else self._look + FOLLOW * (target - self._look)
        eye, _ = FreeCamera.eye_up(self._look, AZIMUTH_DEG)
        self.eyes.append(eye)
        self.lookats.append(self._look.copy())
        self.captions.append(caption)
        self.high.append(high)
        self.wrist.append(wrist)
        wrist_rot, wrist_pos = camera_world_pose(s.model, d, WRIST_CAMERA)
        self.wrist_xmat.append(wrist_rot)
        self.wrist_xpos.append(wrist_pos)
        self.close.append(self.camera.render(d, self._look, AZIMUTH_DEG, s.rig.scene.paper_texture_id))

    def save(self, out: Path) -> None:
        s, m = self.session, self.session.model
        out.mkdir(parents=True, exist_ok=True)
        meshes_v, meshes_f, mesh_of = [], [], []
        for g in self.geoms:
            mid = int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
            if mid < 0:
                mesh_of.append((-1, 0, -1, 0))
                continue
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            mesh_of.append((sum(len(v) for v in meshes_v), vn, sum(len(f) for f in meshes_f), fn))
            meshes_v.append(m.mesh_vert[va:va + vn].astype(np.float32))
            meshes_f.append(m.mesh_face[fa:fa + fn].astype(np.int32))
        rgba = []
        for g in self.geoms:
            mat = int(m.geom_matid[g])
            rgba.append(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g])
        mujoco.mj_kinematics(m, s.data)
        mujoco.mj_camlight(m, s.data)
        rot, pos = camera_world_pose(m, s.data, CAM_HIGH)
        np.savez_compressed(
            out / "scene_static.npz", geoms=self.geoms, types=m.geom_type[self.geoms], sizes=m.geom_size[self.geoms],
            rgba=np.array(rgba), names=np.array([m.geom(int(g)).name for g in self.geoms]),
            labels=np.array([geom_label(m, int(g)) for g in self.geoms]),
            mesh_of=np.array(mesh_of), mesh_vert=np.concatenate(meshes_v), mesh_face=np.concatenate(meshes_f),
            paper=int(m.geom(PAPER_GEOM).id), tuft=int(m.geom(TUFT_GEOM).id),
            raster_shape=np.array(s.rig.ink.raster.mask().shape),
            cam_high_rotation=rot, cam_high_position=pos,
            cam_high_fovy=float(m.cam_fovy[m.camera(CAM_HIGH).id]), close_fovy=float(m.vis.global_.fovy),
            close_size=np.array(CLOSE_UP), high_size=np.array(self.high[0].shape[:2]),
            wrist_fovy=float(m.cam_fovy[m.camera(WRIST_CAMERA).id]), wrist_size=np.array(self.wrist[0].shape[:2]),
            tuft_length=s.brush.tuft_length, tuft_diameter=s.brush.tuft_diameter,
            paper_top=s.cell.physical_paper_top, every=self.every)
        np.savez_compressed(
            out / "scene_frames.npz", xpos=np.array(self.poses_xpos), xmat=np.array(self.poses_xmat),
            inks=np.array(self.inks), footprints=np.array(self.footprints), tips=np.array(self.tips),
            eyes=np.array(self.eyes), lookats=np.array(self.lookats), captions=np.array(self.captions),
            times=np.array(self.times), wrist_xpos=np.array(self.wrist_xpos), wrist_xmat=np.array(self.wrist_xmat))
        for folder, images in (("mujoco_high", self.high), ("mujoco_close", self.close), ("mujoco_wrist", self.wrist)):
            (out / folder).mkdir(exist_ok=True)
            for k, image in enumerate(images):
                Image.fromarray(image).save(out / folder / f"{k:06d}.png")
        print(f"{out}: {len(self.captions)} frames, {len(self.geoms)} geoms, "
              f"{sum(len(v) for v in meshes_v)} mesh vertices, {math.ceil(len(self.captions) / 30)} s at 30 fps")
