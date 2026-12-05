"""The pipeline's side of the Isaac Sim render server (`render_server.py`): it starts the server, mirrors the MuJoCo
brush scene into it and asks it for camera images of MuJoCo states.

`IsaacRenderServer(model, brush, ink, texture_id, tuft_geom_id, root, log, steps)`:
- starts `python -m ur3_draw.isaac_render.render_server` in the Isaac Sim venv (`ISAAC_PYTHON` under `root`, the
  repository root on PYTHONPATH, the look of `RENDER_CONFIG` under `root`, its output to `log`), waits for its socket
  and connects;
- sends the `SceneSetup`: the visible geoms (`geom_group` < `VISIBLE_GROUPS`, as MuJoCo's default `MjvOption` shows
  them; rgba of the material when the geom has one; `geom_label`), the paper geom `PAPER_GEOM`, the tuft geom, the
  brush's tuft size and the paper texture `texture_id`;
- `sync_texture(texture_id)`: sends the rectangle of the paper texture that changed since the last one sent;
- `render(data, camera, size, depth)`: one `RenderRequest` of the state `data` (its time, geom poses, the tip site
  `TIP_SITE`, the ink's last footprint, the paper geom's top) and the camera's world pose and field of view;
  `last_render_s` is the server's time for it;
- `pid`; `close()` asks the server to stop and waits for it.

`IsaacCameraRenderer(server, sizes)` (`ImageRenderer`): `render(data, camera)` at `sizes[camera]` (height, width);
`upload_texture(texture_id)` is `sync_texture`; `close()` releases nothing (the server's owner closes it).

`IsaacDepthSource(server, camera, size)` (`DepthSource`): the server's depth image of `camera`, `far` = `CLIP_FAR`
where nothing was hit.
"""

import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.isaac_render.geom_label import geom_label
from ur3_draw.isaac_render.render_messages import (CLIP_FAR, CLOSE, Message, MessageCodec, RenderReply,
                                                   RenderRequest, SceneSetup, TexturePatch)
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.camera_offset import camera_world_pose
from ur3_draw.scene.scene_factory import DRAWING_ARM

ISAAC_PYTHON: str = "third_party/engines/isaacsim/.venv/bin/python"
SERVER_MODULE: str = "ur3_draw.isaac_render.render_server"
RENDER_CONFIG: str = "configs/isaac_render.json"
START_TIMEOUT_S: float = 600.0
STOP_TIMEOUT_S: float = 120.0
POLL_S: float = 0.5
VISIBLE_GROUPS: int = 3
PAPER_GEOM: str = "paper"
TIP_SITE: str = f"{DRAWING_ARM}/pen_tip"


class IsaacRenderServer:
    def __init__(self, model: mujoco.MjModel, brush: BrushConfig, ink: BrushInk, texture_id: int, tuft_geom_id: int,
                 root: Path, log: Path, steps: int) -> None:
        self.model = model
        self.ink = ink
        self.texture_id = texture_id
        self.geoms = np.array([g for g in range(model.ngeom) if model.geom_group[g] < VISIBLE_GROUPS])
        self.paper = model.geom(PAPER_GEOM).id
        self.site = model.site(TIP_SITE).id
        self.last_render_s = 0.0
        self._sent = self._texture().copy()
        self._dir = Path(tempfile.mkdtemp(prefix="isaac_render_"))
        socket = self._dir / "server.sock"
        env = dict(os.environ, PYTHONPATH=str(root), OMNI_KIT_ACCEPT_EULA="YES")
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log, "w")
        self._process = subprocess.Popen([str(root / ISAAC_PYTHON), "-m", SERVER_MODULE, "--socket", str(socket),
                                          "--steps", str(steps), "--config", str(root / RENDER_CONFIG)],
                                         cwd=root, env=env, stdout=self._log,
                                         stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while not socket.exists():
            if self._process.poll() is not None:
                raise RuntimeError(f"the render server exited with {self._process.returncode}; log {log}")
            if time.perf_counter() - t0 > START_TIMEOUT_S:
                self._process.kill()
                raise RuntimeError(f"the render server did not start within {START_TIMEOUT_S} s; log {log}")
            time.sleep(POLL_S)
        self.start_s = time.perf_counter() - t0
        self._conn = Client(str(socket), family="AF_UNIX")
        self._send(self._setup(brush, tuft_geom_id).message())

    @property
    def pid(self) -> int:
        return self._process.pid

    def _texture(self) -> np.ndarray:
        m, t = self.model, self.texture_id
        start, h, w = int(m.tex_adr[t]), int(m.tex_height[t]), int(m.tex_width[t])
        return m.tex_data[start:start + h * w * 3].reshape(h, w, 3)

    def _setup(self, brush: BrushConfig, tuft_geom_id: int) -> SceneSetup:
        m = self.model
        verts, faces, mesh_of, nv, nf = [], [], [], 0, 0
        for g in self.geoms:
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                mesh_of.append((-1, 0, -1, 0))
                continue
            mid = int(m.geom_dataid[g])
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            mesh_of.append((nv, vn, nf, fn))
            verts.append(m.mesh_vert[va:va + vn].astype(np.float32))
            faces.append(m.mesh_face[fa:fa + fn].astype(np.int32))
            nv, nf = nv + vn, nf + fn
        rgba = np.array([m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g] for g in self.geoms],
                        dtype=np.float32)
        index = {int(g): k for k, g in enumerate(self.geoms)}
        return SceneSetup(types=m.geom_type[self.geoms].astype(np.int32), sizes=m.geom_size[self.geoms].copy(),
                          rgba=rgba, mesh_of=np.array(mesh_of, dtype=np.int64),
                          mesh_vert=np.concatenate(verts) if verts else np.zeros((0, 3), np.float32),
                          mesh_face=np.concatenate(faces) if faces else np.zeros((0, 3), np.int32),
                          paper_index=index[self.paper], tuft_index=index[tuft_geom_id],
                          tuft_length=float(brush.tuft_length), tuft_diameter=float(brush.tuft_diameter),
                          texture=self._sent.copy(), labels=tuple(geom_label(m, int(g)) for g in self.geoms))

    def _send(self, message: Message) -> None:
        self._conn.send_bytes(MessageCodec.encode(message))

    def sync_texture(self, texture_id: int) -> None:
        if texture_id != self.texture_id:
            raise ValueError(f"texture {texture_id}: the server mirrors only the paper texture {self.texture_id}")
        now = self._texture()
        changed = np.any(now != self._sent, axis=2)
        rows, cols = np.nonzero(changed.any(axis=1))[0], np.nonzero(changed.any(axis=0))[0]
        if len(rows) == 0:
            return
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        self._send(TexturePatch(row=int(r0), col=int(c0), rgb=now[r0:r1, c0:c1].copy()).message())
        self._sent[r0:r1, c0:c1] = now[r0:r1, c0:c1]

    def render(self, data: mujoco.MjData, camera: str, size: tuple[int, int], depth: bool) -> RenderReply:
        m = self.model
        rotation, position = camera_world_pose(m, data, camera)
        fp = self.ink.footprint()
        footprint = np.full(7, np.nan) if fp is None else np.concatenate(
            [fp.centre_xy, [fp.radius], fp.tip_xy, fp.bristle_dir])
        request = RenderRequest(
            camera=camera, height=int(size[0]), width=int(size[1]), fovy=float(m.cam_fovy[m.camera(camera).id]),
            rotation=rotation, position=position, depth=depth, xpos=data.geom_xpos[self.geoms].copy(),
            xmat=data.geom_xmat[self.geoms].copy(),
            tip=np.concatenate([data.site_xpos[self.site], data.site_xmat[self.site]]), footprint=footprint,
            paper_top=float(data.geom_xpos[self.paper][2] + m.geom_size[self.paper][2]), time=float(data.time))
        self._send(request.message())
        reply = RenderReply.of(MessageCodec.decode(self._conn.recv_bytes()))
        self.last_render_s = reply.render_s
        return reply

    def close(self) -> None:
        try:
            self._send(Message(CLOSE, {}, {}))
            self._conn.close()
        except OSError:
            pass
        try:
            self._process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log.close()
        shutil.rmtree(self._dir, ignore_errors=True)


class IsaacCameraRenderer:
    def __init__(self, server: IsaacRenderServer, sizes: dict[str, tuple[int, int]]) -> None:
        for name in sizes:
            if mujoco.mj_name2id(server.model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
                raise ValueError(f"model has no camera {name!r}")
        self.server = server
        self.sizes = dict(sizes)

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return self.server.render(data, camera, self.sizes[camera], False).rgb.copy()

    def upload_texture(self, texture_id: int) -> None:
        self.server.sync_texture(texture_id)

    def close(self) -> None:
        pass


class IsaacDepthSource:
    def __init__(self, server: IsaacRenderServer, camera: str, size: tuple[int, int]) -> None:
        self.server = server
        self.camera = camera
        self.size = size
        self.far = CLIP_FAR

    def true_depth(self, data: mujoco.MjData) -> np.ndarray:
        depth = self.server.render(data, self.camera, self.size, True).depth.astype(np.float64)
        depth[~np.isfinite(depth)] = self.far
        return depth

    def close(self) -> None:
        pass
