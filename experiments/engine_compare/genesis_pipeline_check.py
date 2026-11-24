"""Whole-pipeline fit of Genesis: load the UR3 + AG-105 MJCF, render one camera image headless, try a texture change.

Usage (Genesis venv, PYTHONPATH = repository root, PYOPENGL_PLATFORM=egl):
    python experiments/engine_compare/genesis_pipeline_check.py --backend gpu --out runs/engines/comparison/genesis/pipeline
Writes `pipeline.json` with every step's outcome (error text where a step fails) and the rendered images.
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import genesis as gs
import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ARM_MJCF = REPOSITORY_ROOT / "assets" / "ur3" / "ur3_ag105.xml"


def save_rgb(rgb: object, path: Path) -> list[int]:
    array = rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)
    if array.ndim == 4:
        array = array[0]
    Image.fromarray(array.astype(np.uint8)).save(path)
    return list(array.shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"genesis_version": gs.__version__, "arm_mjcf": str(ARM_MJCF.relative_to(REPOSITORY_ROOT))}
    gs.init(backend=gs.cpu if args.backend == "cpu" else gs.gpu, precision="32", logging_level="warning")

    paper = np.full((256, 256, 3), 240, dtype=np.uint8)
    paper[96:160, 64:192] = (20, 20, 20)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1.0 / 600.0), show_viewer=False,
                     renderer=gs.renderers.Rasterizer())
    # The sheet is a plane with one texture tile (a Box morph has no UVs, so its image texture is dropped).
    sheet = scene.add_entity(
        gs.morphs.Plane(pos=(0.25, 0.0, 0.0), plane_size=(0.2, 0.2), tile_size=(0.2, 0.2)),
        surface=gs.surfaces.Default(diffuse_texture=gs.textures.ImageTexture(image_array=paper)),
    )
    arm = None
    # Genesis inlines only root-level <include>; the arm MJCF includes ../dh_ag105/ag105.xml inside a body, which
    # MuJoCo then resolves against the working directory, so the arm is added from the MJCF's own directory.
    cwd = os.getcwd()
    os.chdir(ARM_MJCF.parent)
    t0 = time.perf_counter()
    try:
        arm = scene.add_entity(gs.morphs.MJCF(file=str(ARM_MJCF), pos=(-0.3, -0.36, 0.0)))
        report["arm_add_seconds"] = time.perf_counter() - t0
    except Exception as error:   # the outcome is the measurement
        report["arm_add_error"] = f"{type(error).__name__}: {error}"
        report["arm_add_traceback"] = traceback.format_exc()[-2000:]
    finally:
        os.chdir(cwd)
    camera = scene.add_camera(res=(640, 360), pos=(0.9, 0.0, 0.6), lookat=(0.2, 0.0, 0.1), fov=42.57, GUI=False)
    t0 = time.perf_counter()
    try:
        scene.build()
        report["build_seconds"] = time.perf_counter() - t0
    except Exception as error:
        report["build_error"] = f"{type(error).__name__}: {error}"
        report["build_traceback"] = traceback.format_exc()[-2000:]
        (args.out / "pipeline.json").write_text(json.dumps(report, indent=2))
        return
    if arm is not None:
        report["arm_n_links"] = arm.n_links
        report["arm_n_dofs"] = arm.n_dofs
        report["arm_n_geoms"] = arm.n_geoms
        report["arm_joint_names"] = [j.name for j in arm.joints]
        report["n_equalities"] = int(scene.sim.rigid_solver.n_equalities)
        t0 = time.perf_counter()
        for _ in range(600):
            scene.step()
        report["arm_600_steps_seconds"] = time.perf_counter() - t0
        report["arm_qpos_finite"] = bool(np.isfinite(arm.get_qpos().cpu().numpy()).all())
    t0 = time.perf_counter()
    rgb, _, _, _ = camera.render(rgb=True)
    report["render_seconds"] = time.perf_counter() - t0
    report["render_shape"] = save_rgb(rgb, args.out / "camera_before.png")

    # Texture change at run time: replace the sheet's image texture after build and render again.
    paper[96:160, 64:192] = (200, 30, 30)
    try:
        surface = sheet.vgeoms[0].vmesh.surface
        surface.update_texture(color_texture=gs.textures.ImageTexture(image_array=paper), force=True)
        sheet.vgeoms[0].vmesh.update_trimesh_visual()
        scene.visualizer.update(force=True)
        rgb2, _, _, _ = camera.render(rgb=True)
        save_rgb(rgb2, args.out / "camera_after_texture_change.png")
        a = rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)
        b = rgb2.cpu().numpy() if hasattr(rgb2, "cpu") else np.asarray(rgb2)
        report["texture_change_pixels_changed"] = int((np.abs(a.astype(int) - b.astype(int)).sum(axis=-1) > 30).sum())
    except Exception as error:
        report["texture_change_error"] = f"{type(error).__name__}: {error}"
    # Debug geometry drawn at run time is the documented way to add markers after build.
    try:
        t0 = time.perf_counter()
        scene.draw_debug_spheres(poss=np.array([[0.25, 0.05, 0.003], [0.25, -0.05, 0.003]]), radius=0.01,
                                 color=(0.0, 0.0, 1.0, 1.0))
        rgb3, _, _, _ = camera.render(rgb=True)
        report["debug_spheres_seconds"] = time.perf_counter() - t0
        save_rgb(rgb3, args.out / "camera_debug_spheres.png")
    except Exception as error:
        report["debug_spheres_error"] = f"{type(error).__name__}: {error}"
    (args.out / "pipeline.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if "traceback" not in k}, indent=2))


if __name__ == "__main__":
    main()
