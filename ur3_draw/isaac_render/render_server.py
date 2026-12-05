"""The Isaac Sim render server: one client, one MuJoCo brush scene mirrored in USD, camera images on request.

Usage (Isaac Sim venv `third_party/engines/isaacsim/.venv`, PYTHONPATH = repository root, OMNI_KIT_ACCEPT_EULA=YES;
`IsaacRenderServer` starts it):
    python -m ur3_draw.isaac_render.render_server --socket PATH --config configs/isaac_render.json [--steps 2]

1. Starts the headless Kit app, a new stage (metres, z up).
2. Listens on the Unix socket `PATH` (`multiprocessing.connection`, no authentication; the socket file appears once
   the app is up) and accepts one connection.
3. The first message is the `SceneSetup`: `SceneMirror` builds the scene with the look of `--config`
   (`RenderConfig`; the repository root is the config file's grandparent; procedural textures in a "textures" folder
   beside the socket), `RenderViews` holds the cameras, `CameraEffects` adds the sensor noise.
4. Then, until `CLOSE` or the connection closes:
   - `TexturePatch`: `SceneMirror.set_texture_patch`;
   - `RenderRequest`: the new ink settled (`SceneMirror.settle_ink`), the geom poses, the tuft, then
     `RenderViews.render` with `--steps` steps and `CameraEffects.apply`; answers with a `RenderReply` (`render_s`
     from the request's decoding to the images' readback).
"""

from isaacsim import SimulationApp

APP = SimulationApp({"headless": True})

import argparse  # noqa: E402
import time  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402
from pathlib import Path  # noqa: E402

import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

from ur3_draw.isaac_render.camera_effects import CameraEffects  # noqa: E402
from ur3_draw.isaac_render.render_config import RenderConfig  # noqa: E402
from ur3_draw.isaac_render.render_messages import (CLOSE, RENDER, TEXTURE, MessageCodec, RenderReply,  # noqa: E402
                                                   RenderRequest, SceneSetup, TexturePatch)
from ur3_draw.isaac_render.render_views import RenderViews  # noqa: E402
from ur3_draw.isaac_render.scene_mirror import SceneMirror  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--socket", required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = RenderConfig.load(args.config)
    root = args.config.resolve().parents[1]
    context = omni.usd.get_context()
    context.new_stage()
    APP.update()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    with Listener(args.socket, family="AF_UNIX") as listener, listener.accept() as conn:
        setup = SceneSetup.of(MessageCodec.decode(conn.recv_bytes()))
        mirror = SceneMirror(stage, setup, config, root, Path(args.socket).parent / "textures")
        views = RenderViews(stage, args.steps, config)
        effects = CameraEffects(config, seed=0)
        while True:
            try:
                data = conn.recv_bytes()
            except EOFError:
                break
            t0 = time.perf_counter()
            message = MessageCodec.decode(data)
            if message.kind == CLOSE:
                break
            if message.kind == TEXTURE:
                patch = TexturePatch.of(message)
                mirror.set_texture_patch(patch.row, patch.col, patch.rgb)
                continue
            if message.kind != RENDER:
                raise ValueError(f"message kind {message.kind!r}")
            r = RenderRequest.of(message)
            mirror.settle_ink(r.footprint, r.time, r.xmat[setup.paper_index])
            mirror.set_poses(r.xpos, r.xmat)
            mirror.set_tuft(r.tip, r.footprint, r.paper_top)
            rgb, depth = views.render(r.camera, r.height, r.width, r.fovy, r.rotation, r.position, r.depth)
            rgb = effects.apply(r.camera, rgb)
            conn.send_bytes(MessageCodec.encode(RenderReply(rgb=rgb, depth=depth,
                                                            render_s=time.perf_counter() - t0).message()))
    APP.close()


if __name__ == "__main__":
    main()
