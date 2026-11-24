"""Whole-pipeline fit of PyBullet for the UR3 drawing scene: MJCF loading, camera rendering, run-time texture update.

Usage (pybullet venv, PYTHONPATH = repository root):
    python experiments/engine_compare/pybullet_pipeline_check.py --out runs/engines/comparison/pybullet/pipeline
Writes pipeline.json (measured values and error messages) and the rendered frames as PPM images. The paper texture
is written as an uncompressed TGA (PyBullet's `loadTexture` rejects PPM).
"""

import argparse
import json
import pkgutil
import time
from pathlib import Path

import numpy as np
import pybullet as pb

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
UR3_MJCF = REPOSITORY_ROOT / "assets" / "ur3" / "ur3_ag105.xml"
WIDTH = 640
HEIGHT = 360


def write_ppm(path: Path, rgb: np.ndarray) -> None:
    path.write_bytes(f"P6 {rgb.shape[1]} {rgb.shape[0]} 255\n".encode() + rgb.astype(np.uint8).tobytes())


def write_tga(path: Path, rgb: np.ndarray) -> None:
    """Uncompressed 24-bit TGA with a top-left origin."""
    h, w = rgb.shape[:2]
    header = bytes([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, w & 255, w >> 8, h & 255, h >> 8, 24, 0x20])
    path.write_bytes(header + rgb[:, :, ::-1].astype(np.uint8).tobytes())


def load_mjcf(client: int) -> dict[str, str | int | float]:
    t0 = time.perf_counter()
    try:
        ids = pb.loadMJCF(str(UR3_MJCF), physicsClientId=client)
        joints = sum(pb.getNumJoints(i, physicsClientId=client) for i in ids)
        return {"returned": 1, "bodies": len(ids), "joints": joints, "expected_joints": 10,
                "seconds": time.perf_counter() - t0}
    except pb.error as err:
        return {"returned": 0, "error": str(err), "seconds": time.perf_counter() - t0}


def render(client: int, renderer: int) -> tuple[np.ndarray, float]:
    view = pb.computeViewMatrix([0.0, -0.001, 0.4], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], physicsClientId=client)
    proj = pb.computeProjectionMatrixFOV(42.57, WIDTH / HEIGHT, 0.01, 2.0, physicsClientId=client)
    t0 = time.perf_counter()
    _, _, rgba, _, _ = pb.getCameraImage(WIDTH, HEIGHT, view, proj, renderer=renderer, physicsClientId=client)
    seconds = time.perf_counter() - t0
    return np.reshape(np.array(rgba, dtype=np.uint8), (HEIGHT, WIDTH, 4))[:, :, :3], seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {"pybullet_api": pb.getAPIVersion()}
    client = pb.connect(pb.DIRECT)
    result["load_ur3_mjcf"] = load_mjcf(client)
    pb.resetSimulation(physicsClientId=client)

    # Paper: a plane visual with a texture loaded from a TGA file.
    size = 256
    paper = np.full((size, size, 3), 240, dtype=np.uint8)
    paper[:, : size // 8] = (20, 20, 160)                 # blue band on the left edge
    texture_file = args.out / "paper_texture.tga"
    write_tga(texture_file, paper)
    # A box visual shows no texture in TinyRenderer (measured); the plane visual does (its UVs tile the texture).
    visual = pb.createVisualShape(pb.GEOM_PLANE, planeNormal=[0.0, 0.0, 1.0], physicsClientId=client)
    box = pb.createMultiBody(0.0, -1, visual, [0.0, 0.0, 0.0], physicsClientId=client)
    texture = pb.loadTexture(str(texture_file), physicsClientId=client)
    pb.changeVisualShape(box, -1, textureUniqueId=texture, rgbaColor=[1, 1, 1, 1], physicsClientId=client)

    frames: dict[str, float] = {}
    before, frames["tiny_first_s"] = render(client, pb.ER_TINY_RENDERER)
    times = [render(client, pb.ER_TINY_RENDERER)[1] for _ in range(10)]
    frames["tiny_mean_s"] = float(np.mean(times))
    write_ppm(args.out / "tiny_before.ppm", before)

    # Run-time texture update with an all-black texture (the plane visual tiles the texture, so a local mark may
    # fall outside the view): (a) changeTexture on the loaded texture, (b) a new texture file through loadTexture
    # and changeVisualShape. A pixel counts as changed when a channel differs by more than 30.
    inked = np.zeros_like(paper)
    pixels = inked.reshape(-1).tolist()
    t0 = time.perf_counter()
    pb.changeTexture(texture, pixels, size, size, physicsClientId=client)
    update_s = time.perf_counter() - t0
    after, _ = render(client, pb.ER_TINY_RENDERER)
    write_ppm(args.out / "tiny_after_change_texture.ppm", after)
    changed = int(np.any(np.abs(after.astype(int) - before.astype(int)) > 30, axis=2).sum())
    big = np.zeros((1024, 1024, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    pb.changeTexture(texture, big.reshape(-1).tolist(), 1024, 1024, physicsClientId=client)
    update_1024_s = time.perf_counter() - t0
    reload: dict[str, float | int] = {}
    for label, image in (("256", inked), ("1024", big)):
        reload_file = args.out / f"paper_reload_{label}.tga"
        t0 = time.perf_counter()
        write_tga(reload_file, image)
        new_texture = pb.loadTexture(str(reload_file), physicsClientId=client)
        pb.changeVisualShape(box, -1, textureUniqueId=new_texture, physicsClientId=client)
        reload[f"reload_{label}_s"] = time.perf_counter() - t0
    reloaded, _ = render(client, pb.ER_TINY_RENDERER)
    write_ppm(args.out / "tiny_after_reload.ppm", reloaded)
    reload["pixels_changed_in_render"] = int(np.any(np.abs(reloaded.astype(int) - before.astype(int)) > 30,
                                                    axis=2).sum())
    pb.changeVisualShape(box, -1, textureUniqueId=texture, physicsClientId=client)
    result["texture_update"] = {"change_texture_256_s": update_s, "change_texture_1024_s": update_1024_s,
                                "change_texture_pixels_changed_in_render": changed, "render_pixels": WIDTH * HEIGHT,
                                "reload_and_change_visual_shape": reload}
    result["tiny_renderer"] = frames

    egl = pkgutil.get_loader("eglRenderer")
    if egl is None:
        result["egl"] = {"ok": 0, "error": "eglRenderer module not found"}
    else:
        plugin = pb.loadPlugin(egl.get_filename(), "_eglRendererPlugin", physicsClientId=client)
        if plugin < 0:
            result["egl"] = {"ok": 0, "error": f"loadPlugin returned {plugin}"}
        else:
            first, first_s = render(client, pb.ER_BULLET_HARDWARE_OPENGL)
            times = [render(client, pb.ER_BULLET_HARDWARE_OPENGL)[1] for _ in range(10)]
            white = np.full_like(paper, 255).reshape(-1).tolist()
            pb.changeTexture(texture, white, size, size, physicsClientId=client)
            inked_frame, _ = render(client, pb.ER_BULLET_HARDWARE_OPENGL)
            write_ppm(args.out / "egl_before.ppm", first)
            write_ppm(args.out / "egl_after.ppm", inked_frame)
            egl_changed = int(np.any(np.abs(inked_frame.astype(int) - first.astype(int)) > 30, axis=2).sum())
            result["egl"] = {"ok": 1, "first_s": first_s, "mean_s": float(np.mean(times)),
                             "pixels_changed_after_change_texture": egl_changed}
    pb.disconnect(physicsClientId=client)
    (args.out / "pipeline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
