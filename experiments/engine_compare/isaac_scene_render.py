"""Isaac Sim 6.2 RTX re-render of a recorded sheet run (`SceneReplayRecorder`): the same geoms at the same poses, the
same ink, the brush tuft bent to the recorded footprint.

Usage (Isaac Sim venv, PYTHONPATH = repository root, OMNI_KIT_ACCEPT_EULA=YES):
    python experiments/engine_compare/isaac_scene_render.py --scene runs/.../scene [--tag isaac]
        [--config configs/isaac_render.json] [--views high close wrist]
Reads `<scene>/scene_static.npz`, `<scene>/scene_frames.npz`; writes, for each of `--views`, `<scene>/<tag>_high/%06d.png`
(`cam_high`, the recorded video size), `<scene>/<tag>_close/%06d.png` (the tracking close-up) and
`<scene>/<tag>_wrist/%06d.png` (the wrist camera, the recorded video size; recordings with the wrist camera's poses
only). No physics runs.

- Scene: `SceneMirror` (`ur3_draw/isaac_render/scene_mirror.py`) of the recorded geoms with the look of `--config`
  (`RenderConfig`; the recorded geom labels, or the geom names in recordings without labels), the paper raster as the
  paper texture (`PAPER_RGB` / `INK_RGB`, rows along the paper's -y, columns along its x), the new ink settled at the
  recorded footprint and time (recordings without times: frame k at k `every` / 20 s), the tuft bent to the recorded
  footprint.
- Cameras (`RenderViews`, `--steps` steps per image): `cam_high` (the true pose and field of view of the recording,
  `--high-scale` times the video size, then downsized; `CameraEffects` noise after the downsizing) and the close-up
  (recorded eye and look-at, the model's free-camera field of view, z up; no noise) and the wrist camera (its recorded
  true pose and field of view, `--high-scale` times the video size, then downsized; its `CameraEffects` noise after
  the downsizing).
"""

from experiments.engine_compare.isaac_bench import APP

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdGeom  # noqa: E402

from ur3_draw.isaac_render.camera_effects import CameraEffects  # noqa: E402
from ur3_draw.isaac_render.render_config import RenderConfig  # noqa: E402
from ur3_draw.isaac_render.render_messages import SceneSetup  # noqa: E402
from ur3_draw.isaac_render.render_views import RenderViews  # noqa: E402
from ur3_draw.isaac_render.scene_mirror import SceneMirror  # noqa: E402

PAPER_RGB = (232, 230, 222)
INK_RGB = (24, 22, 20)
HIGH = "cam_high"
CLOSE = "close_up"
WRIST = "right/wrist_cam"
VIEWS = ("high", "close", "wrist")
REPO = Path(__file__).resolve().parents[2]
ROWS_PER_S = 20.0


def paper_texture(raster: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 texture of the paper raster (rows along the paper's x, columns along its y): texture rows along
    the paper's -y from its +y edge, columns along its x."""
    ink = raster.T[::-1, :]
    out = np.empty(ink.shape + (3,), dtype=np.uint8)
    out[...] = PAPER_RGB
    out[ink] = INK_RGB
    return out


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World rotation (columns: camera x, y, z) of a camera at `eye` looking at `target`, z up."""
    z = (eye - target) / np.linalg.norm(eye - target)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--high-scale", type=int, default=2, help="cam_high rendered at this multiple, then downsized")
    p.add_argument("--frames", type=int, nargs="*", default=None, help="only these frame indices")
    p.add_argument("--steps", type=int, default=2, help="Replicator steps per image")
    p.add_argument("--tag", default="isaac", help="output folders <tag>_high, <tag>_close")
    p.add_argument("--config", type=Path, default=REPO / "configs/isaac_render.json")
    p.add_argument("--views", nargs="+", choices=VIEWS, default=["high", "close"], help="images rendered per frame")
    args = p.parse_args()
    config = RenderConfig.load(args.config)
    static = np.load(args.scene / "scene_static.npz")
    frames = np.load(args.scene / "scene_frames.npz")
    t0 = time.perf_counter()
    context = omni.usd.get_context()
    context.new_stage()
    APP.update()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    shape = tuple(int(v) for v in static["raster_shape"])

    def raster(k: int) -> np.ndarray:
        return np.unpackbits(frames["inks"][k])[:shape[0] * shape[1]].reshape(shape).astype(bool)

    geoms = static["geoms"]
    setup = SceneSetup(types=static["types"].astype(np.int32), sizes=static["sizes"], rgba=static["rgba"],
                       mesh_of=static["mesh_of"].astype(np.int64), mesh_vert=static["mesh_vert"],
                       mesh_face=static["mesh_face"].astype(np.int32),
                       paper_index=int(np.nonzero(geoms == int(static["paper"]))[0][0]),
                       tuft_index=int(np.nonzero(geoms == int(static["tuft"]))[0][0]),
                       tuft_length=float(static["tuft_length"]), tuft_diameter=float(static["tuft_diameter"]),
                       texture=paper_texture(raster(0)),
                       labels=tuple(str(v) for v in static["labels" if "labels" in static.files else "names"]))
    mirror = SceneMirror(stage, setup, config, REPO, args.scene / f"{args.tag}_textures")
    views = RenderViews(stage, args.steps, config)
    effects = CameraEffects(config, seed=0)
    times = frames["times"] if "times" in frames.files else np.arange(len(frames["captions"])) * float(
        static["every"]) / ROWS_PER_S
    high_size = tuple(int(v) for v in static["high_size"])
    close_size = tuple(int(v) for v in static["close_size"])
    out = {view: args.scene / f"{args.tag}_{view}" for view in args.views}
    for folder in out.values():
        folder.mkdir(exist_ok=True)
    n = len(frames["captions"])
    paper_top = float(static["paper_top"])
    for k in (range(n) if args.frames is None else args.frames):
        mirror.set_texture_patch(0, 0, paper_texture(raster(k)))
        mirror.settle_ink(frames["footprints"][k].astype(float), float(times[k]),
                          frames["xmat"][k][setup.paper_index].astype(float))
        mirror.set_poses(frames["xpos"][k], frames["xmat"][k])
        mirror.set_tuft(frames["tips"][k].astype(float), frames["footprints"][k].astype(float), paper_top)
        if "high" in out:
            high, _ = views.render(HIGH, high_size[0] * args.high_scale, high_size[1] * args.high_scale,
                                   float(static["cam_high_fovy"]), static["cam_high_rotation"],
                                   static["cam_high_position"], False)
            high = np.asarray(Image.fromarray(high).resize((high_size[1], high_size[0]), Image.LANCZOS))
            Image.fromarray(effects.apply(HIGH, high)).save(out["high"] / f"{k:06d}.png")
        if "close" in out:
            close, _ = views.render(CLOSE, close_size[0], close_size[1], float(static["close_fovy"]),
                                    look_at(frames["eyes"][k], frames["lookats"][k]), frames["eyes"][k], False)
            Image.fromarray(close).save(out["close"] / f"{k:06d}.png")
        if "wrist" in out:
            wrist_size = tuple(int(v) for v in static["wrist_size"])
            wrist, _ = views.render(WRIST, wrist_size[0] * args.high_scale, wrist_size[1] * args.high_scale,
                                    float(static["wrist_fovy"]), frames["wrist_xmat"][k], frames["wrist_xpos"][k],
                                    False)
            wrist = np.asarray(Image.fromarray(wrist).resize((wrist_size[1], wrist_size[0]), Image.LANCZOS))
            Image.fromarray(effects.apply(WRIST, wrist)).save(out["wrist"] / f"{k:06d}.png")
        if k % 50 == 0:
            print(json.dumps({"frame": k, "of": n, "s": round(time.perf_counter() - t0, 1)}), flush=True)
    print(json.dumps({"frames": n, "wall_s": time.perf_counter() - t0}), flush=True)
    APP.close()


if __name__ == "__main__":
    main()
