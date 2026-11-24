"""Whole-pipeline checks for Isaac Sim 6.2: UR3 + AG-105 MJCF import, headless camera rendering with the arm in view,
run-time paper texture change, arm physics, and deterministic replay of tuft cases.

Usage (Isaac Sim venv, PYTHONPATH = repository root, OMNI_KIT_ACCEPT_EULA=YES):
    python experiments/engine_compare/isaac_pipeline_check.py --out runs/engines/isaac/pipeline
Writes `pipeline.json` (per step: `ok` plus measured values, or the error text) and the rendered images.

Steps:
- `mjcf_import`: `isaacsim.asset.importer.mjcf.MJCFImporter` converts `assets/ur3/ur3_ag105.xml` to USD; the result is
  referenced into a metre stage; rigid bodies, joints and articulation roots are counted.
- `mjcf_import_flattened` (only when `mjcf_import` fails): the same import of a copy written by MuJoCo's `MjSpec`
  (the converter's own parser) with every mesh file made absolute. The converter resolves mesh files as
  model directory / meshdir / file of the top-level MJCF, which misplaces the meshes of the gripper MJCF attached
  from `assets/dh_ag105/` (`<model>` asset + `<attach>`).
- `render`: a 640 x 480 RGB image (Replicator render product, "rgb" annotator) of the arm above a textured paper
  quad; "arm pixels" counts pixels that change when the arm is hidden.
- `texture_file_swap`: the paper's `UsdUVTexture` file is switched to a second image with an ink bar; frames are
  rendered until the image changes (at most `MAX_TEXTURE_FRAMES`).
- `texture_dynamic`: the paper texture is an `omni.ui.DynamicTextureProvider` ("dynamic://" asset); its pixels are
  rewritten in memory (`set_data_array`) and the scene is rendered again.
- `arm_physics`: 600 PhysX GPU steps (1/600 s) of the imported arm at rest under gravity; joint positions finite.
- `replay_<variant>`: one tuft case run twice through `isaac_bench.run_case`; maximum node difference.
"""

from experiments.engine_compare.isaac_bench import APP, DEFAULT_OPTIONS, process_gpu_mib, run_case

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

import carb  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import omni.physics.core  # noqa: E402
import omni.physics.tensors  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.ui  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402

from experiments.engine_compare.scenario import ScenarioCase  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ARM_MJCF = REPOSITORY_ROOT / "assets" / "ur3" / "ur3_ag105.xml"
GRIPPER_MJCF = REPOSITORY_ROOT / "assets" / "dh_ag105" / "ag105.xml"
GRIPPER_PREFIX = "gripper/"            # prefix of the <attach> element in ur3_ag105.xml
PHYSICS_VARIANT_SET = "Physics"        # variant set authored by the MuJoCo USD converter
PHYSICS_VARIANT = "physx"
FLUSH_FRAMES = 3                       # the rgb annotator returns the frame before the latest scene change
ARM_PATH = "/World/ur3"
PAPER_PATH = "/World/Paper"
CAMERA_PATH = "/World/Camera"
RESOLUTION = (640, 480)
TEXTURE_SIDE = 512
MAX_TEXTURE_FRAMES = 30
DYNAMIC_TEXTURE_NAME = "paper_dynamic"
REPLAY_CASE = ScenarioCase("turn_d10.0_h000", "turn", 0.010, 0.0)


def paper_image(ink: bool) -> np.ndarray:
    """(side, side, 4) uint8 RGBA paper, optionally with a dark vertical ink bar."""
    img = np.full((TEXTURE_SIDE, TEXTURE_SIDE, 4), (242, 237, 224, 255), dtype=np.uint8)
    if ink:
        s = TEXTURE_SIDE
        img[s // 4: 3 * s // 4, s // 2 - 24: s // 2 + 24, :3] = 20
    return img


def flattened_mjcf(out: Path) -> Path:
    """Copy of the arm MJCF written by MjSpec with absolute mesh files (gripper meshes from the gripper MJCF's dir)."""
    spec = mujoco.MjSpec.from_file(str(ARM_MJCF))
    for mesh in spec.meshes:
        source = GRIPPER_MJCF.parent if mesh.name.startswith(GRIPPER_PREFIX) else ARM_MJCF.parent
        mesh.file = str((source / mesh.compiler.meshdir / mesh.file).resolve())
    path = out / "ur3_ag105_flat.xml"
    path.write_text(spec.to_xml())
    return path


def image_change(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    diff = np.abs(a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64))
    return {"mean_abs_rgb_change": float(diff.mean()),
            "pixels_changed_over_30": int((diff.sum(axis=-1) > 30).sum())}


class Step:
    """Runs one check and records `ok` with its measured values, or the error text."""

    def __init__(self, report: dict[str, object]) -> None:
        self.report = report

    def run(self, name: str, fn: Callable[[], dict[str, object]]) -> bool:
        t0 = time.perf_counter()
        try:
            values = fn()
            self.report[name] = {"ok": True, "seconds": time.perf_counter() - t0, **values}
            ok = True
        except Exception as error:   # the outcome is the measurement
            self.report[name] = {"ok": False, "seconds": time.perf_counter() - t0,
                                 "error": f"{type(error).__name__}: {error}",
                                 "traceback": traceback.format_exc()[-3000:]}
            ok = False
        print(json.dumps({name: {k: v for k, v in self.report[name].items() if k != "traceback"}}), flush=True)
        return ok


class RobotScene:
    """Metre stage: imported arm, textured paper quad, lights and a camera with a Replicator RGB annotator."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.stage: Usd.Stage | None = None
        self.arm_usd = ""
        self.texture_shader: UsdShade.Shader | None = None
        self.annotator = None
        self.provider = None
        self.articulation_roots: list[str] = []

    def import_arm(self, mjcf: Path, usd_dir: str) -> dict[str, object]:
        config = MJCFImporterConfig(mjcf_path=str(mjcf), usd_path=str(self.out / usd_dir), fix_base=True)
        t0 = time.perf_counter()
        self.arm_usd = MJCFImporter(config).import_mjcf()
        convert_s = time.perf_counter() - t0
        context = omni.usd.get_context()
        context.new_stage()
        APP.update()
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        t0 = time.perf_counter()
        arm = stage.DefinePrim(ARM_PATH, "Xform")
        arm.GetReferences().AddReference(self.arm_usd)
        physics_variants = arm.GetVariantSets().GetVariantSet(PHYSICS_VARIANT_SET)
        variant_names = physics_variants.GetVariantNames()
        physics_variants.SetVariantSelection(PHYSICS_VARIANT)
        APP.update()
        reference_s = time.perf_counter() - t0
        self.stage = stage
        prims = list(Usd.PrimRange(arm, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)))
        joints = [p for p in prims if p.IsA(UsdPhysics.Joint)]
        self.articulation_roots = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        return {
            "usd_file": Path(self.arm_usd).name, "physics_variants": list(variant_names),
            "physics_variant_selected": PHYSICS_VARIANT,
            "convert_seconds": convert_s, "reference_seconds": reference_s,
            "rigid_bodies": sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims),
            "articulation_roots": self.articulation_roots,
            "joints": len(joints),
            "revolute_joints": sum(p.IsA(UsdPhysics.RevoluteJoint) for p in joints),
            "prismatic_joints": sum(p.IsA(UsdPhysics.PrismaticJoint) for p in joints),
            "fixed_joints": sum(p.IsA(UsdPhysics.FixedJoint) for p in joints),
            "mimic_joint_schemas": sum(any("Mimic" in a for a in p.GetAppliedSchemas()) for p in joints),
            "meshes": sum(p.IsA(UsdGeom.Mesh) for p in prims),
            "revolute_joint_names": [p.GetName() for p in joints if p.IsA(UsdPhysics.RevoluteJoint)],
        }

    def _paper(self, texture_asset: str) -> None:
        stage = self.stage
        mesh = UsdGeom.Mesh.Define(stage, PAPER_PATH)
        half = 0.15                                      # m, 0.3 m square sheet centred at (0.3, 0), 1 mm up
        corners = ((-half, -half), (half, -half), (half, half), (-half, half))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(0.3 + x, y, 0.001) for x, y in corners]))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * 4))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                    UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
        material = UsdShade.Material.Define(stage, "/World/PaperLook")
        surface = UsdShade.Shader.Define(stage, "/World/PaperLook/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        reader = UsdShade.Shader.Define(stage, "/World/PaperLook/StReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, "/World/PaperLook/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),
                                                                                         "rgb")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        self.texture_shader = texture

    def build_view(self, texture_asset: str) -> None:
        stage = self.stage
        self._paper(texture_asset)
        UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(800.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2500.0)
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(30.0, 20.0, 0.0))
        camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        eye = Gf.Vec3d(1.0, -0.9, 0.75)
        target = Gf.Vec3d(0.15, 0.0, 0.15)
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0))
        UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(view.GetInverse())
        render_product = rep.create.render_product(CAMERA_PATH, RESOLUTION)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([render_product])

    def render(self) -> np.ndarray:
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        return np.array(self.annotator.get_data())

    def settled_render(self) -> np.ndarray:
        """Render after a scene change: the first `FLUSH_FRAMES` frames are discarded."""
        for _ in range(FLUSH_FRAMES):
            self.render()
        return self.render()

    def set_texture(self, asset: str) -> None:
        self.texture_shader.GetInput("file").Set(Sdf.AssetPath(asset))

    def set_arm_visible(self, visible: bool) -> None:
        imageable = UsdGeom.Imageable(self.stage.GetPrimAtPath(ARM_PATH))
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"engine": "isaacsim", "arm_mjcf": str(ARM_MJCF.relative_to(REPOSITORY_ROOT)),
                                 "resolution": list(RESOLUTION)}
    steps = Step(report)
    scene = RobotScene(out)
    paper_a = out / "paper_plain.png"
    paper_b = out / "paper_ink.png"
    Image.fromarray(paper_image(False)).save(paper_a)
    Image.fromarray(paper_image(True)).save(paper_b)
    def flattened_import_step() -> dict[str, object]:
        mjcf = flattened_mjcf(out)
        return {"mjcf": str(mjcf.relative_to(out)), "mujoco_version": mujoco.__version__,
                **scene.import_arm(mjcf, "ur3_flat_usd")}

    imported = steps.run("mjcf_import", lambda: scene.import_arm(ARM_MJCF, "ur3_usd"))
    if not imported:
        imported = steps.run("mjcf_import_flattened", flattened_import_step)
    images: dict[str, np.ndarray] = {}

    def render_step() -> dict[str, object]:
        scene.build_view(str(paper_a))
        t0 = time.perf_counter()
        first = scene.render()
        first_s = time.perf_counter() - t0
        for _ in range(5):                       # let materials and textures finish loading
            first = scene.render()
        t0 = time.perf_counter()
        for _ in range(10):
            images["before"] = scene.render()
        per_frame = (time.perf_counter() - t0) / 10
        Image.fromarray(images["before"][..., :3]).save(out / "camera_before.png")
        scene.set_arm_visible(False)
        no_arm = scene.settled_render()
        scene.set_arm_visible(True)
        scene.settled_render()
        Image.fromarray(no_arm[..., :3]).save(out / "camera_arm_hidden.png")
        arm = image_change(images["before"], no_arm)
        return {"shape": list(images["before"].shape), "dtype": str(images["before"].dtype),
                "first_render_seconds": first_s, "seconds_per_frame": per_frame,
                "mean_rgb": float(images["before"][..., :3].mean()),
                "arm_pixels_changed_over_30": arm["pixels_changed_over_30"], "gpu_mib": process_gpu_mib()}

    rendered = imported and steps.run("render", render_step)

    def file_swap_step() -> dict[str, object]:
        reference = scene.settled_render()
        t0 = time.perf_counter()
        scene.set_texture(str(paper_b))
        set_s = time.perf_counter() - t0
        frames = 0
        after = reference
        t0 = time.perf_counter()
        while frames < MAX_TEXTURE_FRAMES:
            after = scene.render()
            frames += 1
            if image_change(reference, after)["pixels_changed_over_30"] > 0:
                break
        until_visible_s = time.perf_counter() - t0
        after = scene.settled_render()
        Image.fromarray(np.hstack([reference[..., :3], after[..., :3]])).save(out / "texture_file_swap.png")
        return {"set_seconds": set_s, "frames_until_change": frames, "seconds_until_change": until_visible_s,
                **image_change(reference, after)}

    def dynamic_step() -> dict[str, object]:
        provider = omni.ui.DynamicTextureProvider(DYNAMIC_TEXTURE_NAME)
        scene.provider = provider
        plain = paper_image(False)
        provider.set_data_array(plain, [TEXTURE_SIDE, TEXTURE_SIDE])
        scene.set_texture(f"dynamic://{DYNAMIC_TEXTURE_NAME}")
        scene.settled_render()
        reference = scene.settled_render()
        inked = paper_image(True)
        t0 = time.perf_counter()
        for _ in range(20):
            provider.set_data_array(inked, [TEXTURE_SIDE, TEXTURE_SIDE])
        upload_s = (time.perf_counter() - t0) / 20
        frames = 0
        after = reference
        while frames < MAX_TEXTURE_FRAMES:
            after = scene.render()
            frames += 1
            if image_change(reference, after)["pixels_changed_over_30"] > 0:
                break
        after = scene.settled_render()
        Image.fromarray(np.hstack([reference[..., :3], after[..., :3]])).save(out / "texture_dynamic.png")
        return {"upload_seconds_512x512_rgba": upload_s, "frames_until_change": frames,
                **image_change(reference, after)}

    if rendered:
        steps.run("texture_file_swap", file_swap_step)
        steps.run("texture_dynamic", dynamic_step)

    def arm_physics_step() -> dict[str, object]:
        scene_prim = UsdPhysics.Scene.Define(scene.stage, "/World/physicsScene")
        scene_prim.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene_prim.CreateGravityMagnitudeAttr(9.81)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim.GetPrim())    # the GPU pipeline of the tuft runs
        physx_scene.CreateEnableGPUDynamicsAttr(True)
        physx_scene.CreateBroadphaseTypeAttr("GPU")
        physx_scene.CreateSolverTypeAttr("TGS")
        settings = carb.settings.get_settings()
        settings.set_int("/physics/cudaDevice", 0)
        settings.set_bool("/physics/suppressReadback", True)
        sim = omni.physics.core.get_physics_simulation_interface()
        stage_update = omni.physics.core.get_physics_stage_update_interface()
        t0 = time.perf_counter()
        stage_update.force_load_physics_from_usd()
        stage_update.start_simulation()
        view = omni.physics.tensors.create_simulation_view("torch", stage_id=omni.usd.get_context().get_stage_id())
        sim.simulate(1.0 / 600.0, 0.0)
        sim.fetch_results()
        load_s = time.perf_counter() - t0
        articulation = view.create_articulation_view(scene.articulation_roots)
        q0 = articulation.get_dof_positions().cpu().numpy().copy()
        t0 = time.perf_counter()
        for k in range(600):
            sim.simulate(1.0 / 600.0, (k + 1) / 600.0)
            sim.fetch_results()
        steps_s = time.perf_counter() - t0
        q = articulation.get_dof_positions().cpu().numpy()
        values = {"load_seconds": load_s, "articulations": int(articulation.count),
                  "dofs": int(articulation.max_dofs), "links": int(articulation.max_links),
                  "dof_names": [p.rsplit("/", 1)[-1] for p in articulation.dof_paths[0]] if articulation.count else [],
                  "steps_600_seconds": steps_s, "dof_positions_finite": bool(np.isfinite(q).all()),
                  "max_dof_change_rad_or_m": float(np.abs(q - q0).max()) if q.size else float("nan")}
        view.invalidate()
        stage_update.reset_simulation()
        return values

    if imported:
        steps.run("arm_physics", arm_physics_step)

    for variant in ("chains", "fem"):
        def replay_step(variant: str = variant) -> dict[str, object]:
            options = DEFAULT_OPTIONS[variant]
            a = run_case(variant, options, REPLAY_CASE).trace
            b = run_case(variant, options, REPLAY_CASE).trace
            return {"case": REPLAY_CASE.name, "max_abs_node_diff_m": float(np.abs(a.node_xyz - b.node_xyz).max()),
                    "nodes_bitwise_equal": bool(np.array_equal(a.node_xyz, b.node_xyz)),
                    "contacts_bitwise_equal": bool(np.array_equal(a.contact_xyz, b.contact_xyz)
                                                   and np.array_equal(a.contact_offsets, b.contact_offsets))}
        steps.run(f"replay_{variant}", replay_step)
    report["gpu_mib_end"] = process_gpu_mib()
    (out / "pipeline.json").write_text(json.dumps(report, indent=1))
    APP.close()


if __name__ == "__main__":
    main()
