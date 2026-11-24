"""Whole-pipeline check of Newton 1.8: UR3 + AG-105 MJCF import, headless camera rendering, run-time paper colour and
texture change, deterministic replay of a tuft case.

Usage (newton venv, PYTHONPATH = repository root):
    python experiments/engine_compare/newton_pipeline_check.py --out runs/engines/newton/pipeline
Writes `pipeline.json` (one entry per step: `ok`, wall seconds, measured values or the error text) and the images.

Steps:
- `mjcf_direct`: `ModelBuilder.add_mjcf` of `assets/ur3/ur3_ag105.xml`, compared with MuJoCo's compiled model;
- `mjcf_flattened`: the same model written back by MuJoCo (`MjSpec.to_xml`, which resolves `<attach>`) and imported
  with a mesh path resolver over `assets/ur3/meshes` and `assets/dh_ag105/meshes`;
- `render`: arm (from the flattened import when it loads, else the direct one), ground plane and a textured paper
  quad under the tool, rendered by `newton.sensors.SensorCamera` (Warp ray tracer, no window or GL context);
- `colour_change`: `Model.shape_color` of the paper changed, rendered again;
- `texture_change`: the paper's texture rewritten in place (`wp.Texture2D.copy_from`), rendered again;
- `replay`: one tuft case run twice in one process (default and run-to-run deterministic settings).
"""

import argparse
import json
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
wp.config.kernel_cache_dir = str(REPOSITORY_ROOT / "third_party" / "engines" / "newton" / "warp_cache")

import newton  # noqa: E402  (after the kernel cache directory is set)
from newton.sensors import SensorCamera  # noqa: E402

from experiments.engine_compare.newton_bench import default_options, run_case  # noqa: E402
from experiments.engine_compare.scenario import ScenarioCase  # noqa: E402

ARM_MJCF = REPOSITORY_ROOT / "assets" / "ur3" / "ur3_ag105.xml"
MESH_DIRS = (REPOSITORY_ROOT / "assets" / "ur3" / "meshes", REPOSITORY_ROOT / "assets" / "dh_ag105" / "meshes")
ARM_POSE = (0.0, -1.2, 1.5, -1.87, -1.5708, 0.0)       # rad, UR3 joints shoulder_pan .. wrist_3
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CAMERA_FOV = np.deg2rad(50.0)
PAPER_SIZE = 0.20                                    # m, side of the square sheet
TEXTURE_SIDE = 256                                   # px
RENDER_REPEATS = 20
REPLAY_CASE = ScenarioCase("turn_d10.0_h000", "turn", 0.010, 0.0)


@dataclass
class StepOutcome:
    ok: bool
    seconds: float
    values: dict[str, object] = field(default_factory=dict)
    error: str = ""


def mesh_resolver(base_dir: str | None, file_path: str) -> str:
    """Absolute mesh path of a file name in the arm or gripper mesh directory."""
    name = Path(file_path).name
    for directory in MESH_DIRS:
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    return str(Path(base_dir or ".") / file_path)


def mujoco_reference() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(ARM_MJCF))


def body_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]


def import_counts(builder: newton.ModelBuilder, reference: mujoco.MjModel) -> dict[str, object]:
    labels = [label.rsplit("/", 1)[-1] for label in builder.body_label]
    missing = [n for n in body_names(reference) if n.rsplit("/", 1)[-1] not in labels]
    return {
        "bodies": builder.body_count, "joints": builder.joint_count, "joint_dofs": builder.joint_dof_count,
        "joint_coords": builder.joint_coord_count, "shapes": builder.shape_count,
        "body_names": labels, "joint_names": [label.rsplit("/", 1)[-1] for label in builder.joint_label],
        "mujoco_bodies_without_world": reference.nbody - 1, "mujoco_nq": reference.nq,
        "mujoco_ncam": reference.ncam, "mujoco_neq": reference.neq, "mujoco_bodies_missing": missing,
    }


def load_arm(source: str, resolver: bool) -> tuple[newton.ModelBuilder, list[str], float]:
    builder = newton.ModelBuilder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        if resolver:
            builder.add_mjcf(source, path_resolver=mesh_resolver)
        else:
            builder.add_mjcf(source)
        seconds = time.perf_counter() - t0
    return builder, [f"{w.category.__name__}: {w.message}"[:400] for w in caught], seconds


def step_mjcf_direct(reference: mujoco.MjModel) -> tuple[StepOutcome, newton.ModelBuilder | None]:
    t0 = time.perf_counter()
    try:
        builder, caught, seconds = load_arm(str(ARM_MJCF), False)
        values = import_counts(builder, reference)
        values.update({"load_seconds": seconds, "warnings": caught})
        return StepOutcome(True, time.perf_counter() - t0, values), builder
    except Exception as error:   # the outcome is the measurement
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}"), None


def step_mjcf_flattened(reference: mujoco.MjModel, out: Path) -> tuple[StepOutcome, newton.ModelBuilder | None]:
    t0 = time.perf_counter()
    try:
        spec = mujoco.MjSpec.from_file(str(ARM_MJCF))
        spec.compile()
        flat = out / "ur3_ag105_flattened.xml"
        flat.write_text(spec.to_xml())
        builder, caught, seconds = load_arm(str(flat), True)
        values = import_counts(builder, reference)
        values.update({"load_seconds": seconds, "warnings": caught, "flattened_xml": str(flat)})
        model = builder.finalize()
        mimic = model.joint_mimic_joint.numpy() if model.joint_mimic_joint is not None else np.zeros(0)
        values.update({"finalize_ok": True, "joint_mimic_count": int((mimic >= 0).sum()),
                       "constraint_mimic_count": int(model.constraint_mimic_count)})
        return StepOutcome(True, time.perf_counter() - t0, values), builder
    except Exception as error:
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}"), None


def paper_texture(ink: bool) -> np.ndarray:
    """(side, side, 3) uint8 paper; `ink` adds a dark stroke band."""
    pixels = np.full((TEXTURE_SIDE, TEXTURE_SIDE, 3), (242, 237, 224), dtype=np.uint8)
    if ink:
        pixels[96:160, 32:224] = (20, 20, 20)
    return pixels


def paper_mesh(center: np.ndarray) -> newton.Mesh:
    h = 0.5 * PAPER_SIZE
    cx, cy = float(center[0]), float(center[1])
    verts = np.array([[cx - h, cy - h, 0.0005], [cx + h, cy - h, 0.0005], [cx + h, cy + h, 0.0005],
                      [cx - h, cy + h, 0.0005]], dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    return newton.Mesh(verts, np.array([0, 1, 2, 0, 2, 3], dtype=np.int32), normals=normals, uvs=uvs,
                       compute_inertia=False, texture=paper_texture(False))


@dataclass
class RenderScene:
    model: newton.Model
    state: newton.State
    camera: SensorCamera
    rays: wp.array
    transforms: wp.array
    color: wp.array
    shape_index: wp.array
    paper_shape: int
    arm_shapes: np.ndarray

    def render(self) -> np.ndarray:
        self.camera.update(self.state, self.transforms, self.rays, color_image=self.color,
                           shape_index_image=self.shape_index)
        wp.synchronize()
        return SensorCamera.Utils.to_rgba_from_color(self.color).numpy()[0, :, :, :3].copy()


def look_at(eye: np.ndarray, target: np.ndarray) -> wp.transformf:
    """Camera transform with local -z towards `target` and +y as close to world +z as possible."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    rot = np.stack([right, up, -forward], axis=1)            # columns: camera x, y, z in world
    q = wp.quat_from_matrix(wp.mat33(*rot.reshape(-1)))
    return wp.transformf(wp.vec3f(*eye), q)


def build_scene(arm: newton.ModelBuilder) -> RenderScene:
    builder = newton.ModelBuilder()
    builder.add_builder(arm)
    arm_shape_count = builder.shape_count
    builder.add_ground_plane(color=(0.35, 0.33, 0.30))
    joint_q = np.array(builder.joint_q, dtype=np.float64)
    joint_q[:len(ARM_POSE)] = ARM_POSE
    builder.joint_q = joint_q.tolist()
    probe = builder.finalize()
    state = probe.state()
    newton.eval_fk(probe, probe.joint_q, probe.joint_qd, state)
    tool = [i for i, label in enumerate(probe.body_label) if label.endswith("/tool0")][0]
    tool_xy = state.body_q.numpy()[tool, :2]
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
    paper = builder.add_shape_mesh(-1, mesh=paper_mesh(tool_xy), cfg=cfg, color=(1.0, 1.0, 1.0), label="paper")
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    camera = SensorCamera(model)
    camera.create_default_light(enable_shadows=True)
    camera.default_render_config.enable_textures = True
    rays = SensorCamera.compute_camera_rays_pinhole(IMAGE_WIDTH, IMAGE_HEIGHT, camera_fov=float(CAMERA_FOV),
                                                    device=model.device)
    target = np.array([0.5 * tool_xy[0], 0.5 * tool_xy[1], 0.15])
    eye = target + np.array([0.55, -0.75, 0.45])
    transforms = wp.array([look_at(eye, target)], dtype=wp.transformf, device=model.device)
    model.bvh_refit_shapes(state)
    return RenderScene(model=model, state=state, camera=camera, rays=rays, transforms=transforms,
                       color=camera.allocate_image_color(1, IMAGE_WIDTH, IMAGE_HEIGHT),
                       shape_index=camera.allocate_image_shape_index(1, IMAGE_WIDTH, IMAGE_HEIGHT),
                       paper_shape=paper, arm_shapes=np.arange(arm_shape_count))


def pixel_change(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    return {"mean_abs_rgb_change": float(diff.mean()), "pixels_changed_over_30": int((diff.sum(axis=-1) > 30).sum())}


def step_render(scene: RenderScene, out: Path) -> tuple[StepOutcome, np.ndarray | None]:
    t0 = time.perf_counter()
    try:
        first_t = time.perf_counter()
        image = scene.render()
        first_s = time.perf_counter() - first_t
        t1 = time.perf_counter()
        for _ in range(RENDER_REPEATS):
            scene.render()
        per_frame = (time.perf_counter() - t1) / RENDER_REPEATS
        index = scene.shape_index.numpy()[0]
        Image.fromarray(image).save(out / "camera_before.png")
        values = {"renderer": "newton.sensors.SensorCamera (Warp ray tracer)", "image_shape": list(image.shape),
                  "first_render_seconds": first_s, "render_seconds_per_frame": per_frame,
                  "arm_pixels": int(np.isin(index, scene.arm_shapes).sum()),
                  "paper_pixels": int((index == scene.paper_shape).sum()),
                  "paper_texture_id": int(scene.camera._render_context._shape_texture_ids.numpy()[scene.paper_shape])}
        return StepOutcome(True, time.perf_counter() - t0, values), image
    except Exception as error:
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}"), None


def step_colour_change(scene: RenderScene, before: np.ndarray, out: Path) -> StepOutcome:
    t0 = time.perf_counter()
    try:
        colors = scene.model.shape_color.numpy()
        colors[scene.paper_shape] = (0.2, 0.45, 0.85)
        t1 = time.perf_counter()
        scene.model.shape_color.assign(colors)
        wp.synchronize()
        update_s = time.perf_counter() - t1
        after = scene.render()
        Image.fromarray(np.hstack([before, after])).save(out / "colour_change.png")
        values: dict[str, object] = {"update_seconds": update_s, "api": "Model.shape_color (public, read per render)"}
        values.update(pixel_change(before, after))
        colors[scene.paper_shape] = (1.0, 1.0, 1.0)
        scene.model.shape_color.assign(colors)
        return StepOutcome(True, time.perf_counter() - t0, values)
    except Exception as error:
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}")


def step_texture_change(scene: RenderScene, out: Path) -> StepOutcome:
    t0 = time.perf_counter()
    try:
        before = scene.render()
        context = scene.camera._render_context
        texture_id = int(context._shape_texture_ids.numpy()[scene.paper_shape])
        texture = context._texture_data_source[texture_id].texture
        pixels = paper_texture(True)
        rgba = np.concatenate([pixels, np.full(pixels.shape[:2] + (1,), 255, np.uint8)], axis=2)
        rgba = np.ascontiguousarray(rgba)
        t1 = time.perf_counter()
        texture.copy_from(rgba)
        wp.synchronize()
        upload_s = time.perf_counter() - t1
        after = scene.render()
        Image.fromarray(np.hstack([before, after])).save(out / "texture_change.png")
        values: dict[str, object] = {
            "upload_seconds": upload_s, "texture_side_px": TEXTURE_SIDE,
            "api": "SensorCamera._render_context._texture_data_source[id].texture.copy_from (private; no public "
                   "texture-update method)"}
        values.update(pixel_change(before, after))
        return StepOutcome(True, time.perf_counter() - t0, values)
    except Exception as error:
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}")


def step_replay(variant: str) -> StepOutcome:
    t0 = time.perf_counter()
    try:
        options = default_options(variant)
        values: dict[str, object] = {"variant": variant, "case": REPLAY_CASE.name, "options": asdict(options)}
        for label, deterministic in (("default", False), ("deterministic", True)):
            runs = []
            seconds = []
            for _ in range(2):
                t1 = time.perf_counter()
                _, nodes = run_case(variant, REPLAY_CASE, options, deterministic, None)
                seconds.append(time.perf_counter() - t1)
                runs.append(nodes)
            values[label] = {"max_abs_node_diff_m": float(np.abs(runs[0] - runs[1]).max()),
                             "bitwise_equal": bool(np.array_equal(runs[0], runs[1])),
                             "run_seconds": seconds}
        return StepOutcome(True, time.perf_counter() - t0, values)
    except Exception as error:
        return StepOutcome(False, time.perf_counter() - t0, error=f"{type(error).__name__}: {error}\n"
                           f"{traceback.format_exc()[-1500:]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-variant", default="rods")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wp.init()
    report: dict[str, object] = {"newton": newton.__version__, "warp": wp.config.version,
                                 "mujoco": mujoco.__version__, "arm_mjcf": str(ARM_MJCF.relative_to(REPOSITORY_ROOT))}
    reference = mujoco_reference()
    direct, direct_builder = step_mjcf_direct(reference)
    report["mjcf_direct"] = asdict(direct)
    flattened, flat_builder = step_mjcf_flattened(reference, args.out)
    report["mjcf_flattened"] = asdict(flattened)
    arm = flat_builder if flat_builder is not None else direct_builder
    report["render_arm_source"] = "mjcf_flattened" if flat_builder is not None else "mjcf_direct"
    if arm is not None:
        t0 = time.perf_counter()
        try:
            scene = build_scene(arm)
            report["scene_build_seconds"] = time.perf_counter() - t0
            render, before = step_render(scene, args.out)
            report["render"] = asdict(render)
            if before is not None:
                report["colour_change"] = asdict(step_colour_change(scene, before, args.out))
                report["texture_change"] = asdict(step_texture_change(scene, args.out))
        except Exception as error:
            report["scene_error"] = f"{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}"
    report["replay"] = asdict(step_replay(args.replay_variant))
    (args.out / "pipeline.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
