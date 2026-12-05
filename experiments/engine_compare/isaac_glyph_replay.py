"""Replay of a glyph recorded on the MuJoCo sheet (`GlyphReplayRecorder`) with a PhysX FEM tuft in Isaac Sim 6.2.

Usage (Isaac Sim venv, PYTHONPATH = repository root, OMNI_KIT_ACCEPT_EULA=YES):
    python experiments/engine_compare/isaac_glyph_replay.py --replay runs/engines/isaac_glyph/<char>
Reads `<replay>/replay.npz`; writes `<replay>/isaac_closeup/%06d.png`, `<replay>/isaac.npz` (the cell ink at every
close-up, packed, and at the end) and `<replay>/isaac_summary.json`.

- Stage: millimetres, the recording's cell frame (origin at the glyph cell's centre on the paper top, z up); the paper
  is the static plane of `isaac_tuft_model.author_scene` (friction 0.3).
- Tuft: `FemTuft` (PhysX volume deformable, `FEM_OPTIONS` of `isaac_bench`: E 5e4 Pa, nu 0.3, 1 ms steps,
  16 iterations, contact offset 0.5 mm, rest offset 0.4 mm) on the converging tuft of the engine comparison scaled to
  the recorded brush: length `tuft_length_mm`, ferrule diameter `tuft_diameter_mm`; `--layers` cross-sections of 3
  vertex rings; the total mass of the comparison's tuft scaled by the volume.
- Drive: the recorded rows (20 Hz) are interpolated to every 1 ms step, the tip linearly and the handle frame by
  slerp; the ferrule section's nodes are kinematic targets at the rest offsets turned by the handle frame, the
  ferrule `tuft_length` up the handle from the rest tip. The arm is not simulated.
- Ink: every `INK_EVERY` steps, the simulation nodes within the contact offset of the plane; their convex hull (discs
  of `NODE_RADIUS` for fewer than 3 nodes) is stamped into the cell raster (`side` px at `px_per_mm`, rows along x,
  columns along y, as the recording's crop).
- Close-ups: at every recorded close-up row, an RTX render at the recording's close-up size (Replicator "rgb") from
  the recorded eye, look-at point and up vector with the recorded vertical field of view; the tuft is drawn as the
  boundary of its simulated tetrahedra, the handle as a cylinder, the cell's ink as a dynamic texture on the paper.
"""

from experiments.engine_compare.isaac_bench import APP, FEM_OPTIONS, process_gpu_mib

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.physics.core  # noqa: E402
import omni.physics.tensors  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.ui  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

from experiments.engine_compare.isaac_tuft_model import FemTuft, author_scene  # noqa: E402
from experiments.engine_compare.scenario import DEFAULT_DYNAMICS, DEFAULT_TUFT, TuftGeometry  # noqa: E402

INK_EVERY = 2  # physics steps between ink readings
NODE_RADIUS = 0.4  # mm, disc of a contact node (the rest offset)
FLUSH_FRAMES = 3  # the rgb annotator returns the frame before the latest scene change
TEXTURE_NAME = "glyph_cell"
PAPER_RGB = (232, 230, 222)  # sRGB as displayed; the renderer reads textures and colours as linear
INK_RGB = (24, 22, 20)
TUFT_RGB = (20, 18, 16)
HANDLE_RGB = (150, 98, 46)
HANDLE_LENGTH = 60.0  # mm, drawn above the ferrule
CAMERA_PATH = "/World/CloseUp"
TUFT_VISUAL_PATH = "/World/TuftVisual"
HANDLE_PATH = "/World/Handle"


def linear(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """sRGB 0-255 -> linear 0-1, so the rendered colour shows the sRGB value."""
    c = np.asarray(rgb, dtype=float) / 255.0
    return tuple(float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def scaled_tuft(length_mm: float, diameter_mm: float) -> TuftGeometry:
    """The comparison's converging tuft with its length and ferrule diameter set to the recorded brush's."""
    t = DEFAULT_TUFT
    ferrule = max(t.ring_radii) + t.bristle_radius
    scale = (diameter_mm / 2000.0 - t.bristle_radius) / (ferrule - t.bristle_radius)
    return replace(t, length=length_mm / 1000.0, ring_radii=tuple(r * scale for r in t.ring_radii))


def boundary_faces(tets: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(F, 3) faces belonging to one tetrahedron only, wound outwards."""
    faces: dict[tuple[int, ...], tuple[int, int, int, int]] = {}
    for tet in tets:
        for k in range(4):
            face = [int(tet[i]) for i in range(4) if i != k]
            key = tuple(sorted(face))
            if key in faces:
                del faces[key]
            else:
                faces[key] = (face[0], face[1], face[2], int(tet[k]))
    out = []
    for a, b, c, opposite in faces.values():
        normal = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        out.append((a, b, c) if np.dot(normal, verts[opposite] - verts[a]) < 0 else (a, c, b))
    return np.array(out)


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (monotone chain) of (N, 2) points, counter-clockwise."""
    pts = sorted(set(map(tuple, np.round(points, 6))))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


class CellInk:
    """The glyph cell's ink: `side` px at `px_per_mm`, pixel (i, j) centred at x = (i + 0.5 - side / 2) / px_per_mm,
    y = (j + 0.5 - side / 2) / px_per_mm."""

    def __init__(self, side: int, px_per_mm: float) -> None:
        self.side = side
        self.px_per_mm = px_per_mm
        self.image = Image.new("L", (side, side), 0)
        self.draw = ImageDraw.Draw(self.image)

    def _pil(self, xy_mm: np.ndarray) -> list[tuple[float, float]]:
        row = xy_mm[:, 0] * self.px_per_mm + self.side / 2.0 - 0.5
        col = xy_mm[:, 1] * self.px_per_mm + self.side / 2.0 - 0.5
        return list(zip(col.tolist(), row.tolist()))

    def stamp(self, contacts_mm: np.ndarray) -> None:
        if len(contacts_mm) == 0:
            return
        polygon = hull(contacts_mm)
        if len(polygon) >= 3:
            self.draw.polygon(self._pil(polygon), fill=255)
            return
        r = NODE_RADIUS * self.px_per_mm
        for c, rr in self._pil(polygon):
            self.draw.ellipse((c - r, rr - r, c + r, rr + r), fill=255)

    def mask(self) -> np.ndarray:
        return np.asarray(self.image) > 0

    def rgba(self) -> np.ndarray:
        ink = self.mask()
        out = np.empty((self.side, self.side, 4), dtype=np.uint8)
        out[...] = (*(round(255 * v) for v in linear(PAPER_RGB)), 255)
        out[ink] = (*(round(255 * v) for v in linear(INK_RGB)), 255)
        return out


class CloseUpScene:
    """Paper quads (the cell's dynamic texture over a plain sheet), the tuft's surface mesh, the handle, lights and the
    camera with its RGB annotator."""

    def __init__(self, stage: object, side_mm: float, faces: np.ndarray, rest_world: np.ndarray, fovy_deg: float,
                 size: tuple[int, int], handle_radius: float) -> None:
        self.stage = stage
        height, width = size
        self._quad("/World/Sheet", 300.0, -0.05, None)
        self.provider = omni.ui.DynamicTextureProvider(TEXTURE_NAME)
        self._quad("/World/Cell", side_mm, 0.0, f"dynamic://{TEXTURE_NAME}")
        mesh = UsdGeom.Mesh.Define(stage, TUFT_VISUAL_PATH)
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
        mesh.CreateSubdivisionSchemeAttr("none")
        self.tuft_points = mesh.CreatePointsAttr(self._vec3(rest_world))
        self._colour(mesh.GetPrim(), "/World/TuftLook", linear(TUFT_RGB), 0.6)
        handle = UsdGeom.Cylinder.Define(stage, HANDLE_PATH)
        handle.CreateRadiusAttr(handle_radius)
        handle.CreateHeightAttr(HANDLE_LENGTH)
        handle.CreateAxisAttr("Z")
        self.handle_xform = UsdGeom.Xformable(handle.GetPrim()).AddTransformOp()
        self._colour(handle.GetPrim(), "/World/HandleLook", linear(HANDLE_RGB), 0.5)
        UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(600.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(1500.0)
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(25.0, 15.0, 0.0))
        camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
        focal = 18.0
        vertical = 2.0 * focal * math.tan(math.radians(fovy_deg) / 2.0)
        camera.CreateFocalLengthAttr(focal)
        camera.CreateVerticalApertureAttr(vertical)
        camera.CreateHorizontalApertureAttr(vertical * width / height)
        camera.CreateClippingRangeAttr(Gf.Vec2f(1.0, 10000.0))
        self.camera_xform = UsdGeom.Xformable(camera.GetPrim()).AddTransformOp()
        render_product = rep.create.render_product(CAMERA_PATH, (width, height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([render_product])

    @staticmethod
    def _vec3(points: np.ndarray) -> Vt.Vec3fArray:
        return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))

    def _colour(self, prim: object, path: str, rgb: tuple[float, float, float], roughness: float) -> None:
        material = UsdShade.Material.Define(self.stage, path)
        surface = UsdShade.Shader.Define(self.stage, path + "/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def _quad(self, path: str, side: float, z: float, texture: str | None) -> None:
        """Square centred at the origin; texture row 0 at x = -side / 2, column 0 at y = -side / 2."""
        h = side / 2.0
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        corners = ((-h, -h), (-h, h), (h, h), (h, -h))      # (x, y): image top-left, top-right, bottom-right, ...
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(x, y, z) for x, y in corners]))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])      # counter-clockwise seen from +z
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * 4))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if texture is None:
            self._colour(mesh.GetPrim(), path + "Look", linear(PAPER_RGB), 0.9)
            return
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 1), Gf.Vec2f(1, 1), Gf.Vec2f(1, 0), Gf.Vec2f(0, 0)]))
        material = UsdShade.Material.Define(self.stage, path + "Look")
        surface = UsdShade.Shader.Define(self.stage, path + "Look/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        reader = UsdShade.Shader.Define(self.stage, path + "Look/StReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(self.stage, path + "Look/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def update(self, tuft_world: np.ndarray, ferrule: np.ndarray, frame: np.ndarray, eye: np.ndarray,
               lookat: np.ndarray, up: np.ndarray, ink_rgba: np.ndarray) -> None:
        self.tuft_points.Set(self._vec3(tuft_world))
        centre = ferrule + frame[:, 2] * HANDLE_LENGTH / 2.0
        m = Gf.Matrix4d(1.0)
        m.SetRotateOnly(Gf.Matrix3d(*frame.T.reshape(-1).tolist()))
        m.SetTranslateOnly(Gf.Vec3d(*centre.tolist()))
        self.handle_xform.Set(m)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*lookat.tolist()), Gf.Vec3d(*up.tolist()))
        self.camera_xform.Set(view.GetInverse())
        self.provider.set_data_array(ink_rgba, [ink_rgba.shape[1], ink_rgba.shape[0]])

    def render(self) -> np.ndarray:
        image = None
        for _ in range(FLUSH_FRAMES):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
            image = np.array(self.annotator.get_data())
        return image[..., :3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--layers", type=int, default=21)
    args = p.parse_args()
    rec = np.load(args.replay / "replay.npz")
    frames_dir = args.replay / "isaac_closeup"
    frames_dir.mkdir(exist_ok=True)
    t_start = time.perf_counter()

    tuft_geometry = scaled_tuft(float(rec["tuft_length_mm"]), float(rec["tuft_diameter_mm"]))
    default_volume = DEFAULT_TUFT.length * (max(DEFAULT_TUFT.ring_radii) + DEFAULT_TUFT.bristle_radius) ** 2
    volume = tuft_geometry.length * (max(tuft_geometry.ring_radii) + tuft_geometry.bristle_radius) ** 2
    options = replace(FEM_OPTIONS, fem_layers=args.layers, fem_total_mass=FEM_OPTIONS.fem_total_mass * volume
                      / default_volume)
    settings = carb.settings.get_settings()
    settings.set_int("/physics/cudaDevice", 0)
    settings.set_bool("/physics/suppressReadback", True)
    context = omni.usd.get_context()
    context.new_stage()
    APP.update()
    stage = context.get_stage()
    author_scene(stage, options, DEFAULT_DYNAMICS, gravity=False)

    rows = rec["rows"]
    tips = rec["tips_mm"]
    rot = Rotation.from_matrix(rec["handle_frames"])
    length = float(rec["tuft_length_mm"])
    ferrules = tips + length * rec["handle_frames"][:, :, 2]
    tuft = FemTuft(stage, tuft_geometry, DEFAULT_DYNAMICS, options, np.zeros(3))
    rest_mm = tuft.rest_vertices * 1000.0
    start = rest_mm @ rec["handle_frames"][0].T + ferrules[0]
    tetmesh = UsdGeom.TetMesh(stage.GetPrimAtPath("/World/Tuft"))
    tetmesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(start.astype(np.float32)))
    UsdGeom.Imageable(tetmesh.GetPrim()).MakeInvisible()
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Paper")).MakeInvisible()
    faces = boundary_faces(tuft.tets, tuft.rest_vertices)
    side = int(rec["side"])
    px_per_mm = float(rec["px_per_mm"])
    size = tuple(int(v) for v in rec["close_up"])
    scene = CloseUpScene(stage, side / px_per_mm, faces, start, float(rec["fovy_deg"]), size,
                         float(rec["handle_diameter_mm"]) / 2.0)

    sim = omni.physics.core.get_physics_simulation_interface()
    stage_update = omni.physics.core.get_physics_stage_update_interface()
    stage_update.force_load_physics_from_usd()
    stage_update.start_simulation()
    view = omni.physics.tensors.create_simulation_view("torch", stage_id=context.get_stage_id())
    dt = options.timestep
    sim.simulate(dt, 0.0)
    sim.fetch_results()
    tuft.bind(view)
    pinned = torch.as_tensor(rest_mm[:tuft.columns], dtype=torch.float32, device=tuft.targets.device)

    ink = CellInk(side, px_per_mm)
    row_dt = 1.0 / float(rec["row_hz"])
    substeps = int(round(row_dt / dt))
    frame_rows = {int(r): k for k, r in enumerate(rec["frame_rows"])}
    packed: list[np.ndarray] = []
    lowest = math.inf
    physics_s = render_s = 0.0
    t = 0.0
    step = 0
    for k in range(len(rows)):
        if k > 0:
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([rot[k - 1], rot[k]]))
            t0 = time.perf_counter()
            for s in range(1, substeps + 1):
                a = s / substeps
                frame = slerp(a).as_matrix()
                ferrule = (1.0 - a) * ferrules[k - 1] + a * ferrules[k]
                target = pinned @ torch.as_tensor(frame.T, dtype=torch.float32, device=pinned.device) \
                    + torch.as_tensor(ferrule, dtype=torch.float32, device=pinned.device)
                tuft.targets[0, :tuft.columns, :3] = target
                tuft.view.set_simulation_nodal_kinematic_targets(tuft.targets, tuft.indices)
                sim.simulate(dt, t)
                sim.fetch_results()
                t += dt
                step += 1
                if step % INK_EVERY == 0:
                    verts = tuft.vertex_positions() * 1000.0
                    lowest = min(lowest, float(verts[:, 2].min()))
                    ink.stamp(verts[verts[:, 2] <= options.contact_offset * 1000.0][:, :2])
            physics_s += time.perf_counter() - t0
        if int(rows[k]) in frame_rows:
            f = frame_rows[int(rows[k])]
            t0 = time.perf_counter()
            scene.update(tuft.vertex_positions() * 1000.0, ferrules[k], rec["handle_frames"][k], rec["eyes_mm"][f],
                         rec["lookats_mm"][f], rec["ups"][f], ink.rgba())
            before = tuft.vertex_positions()
            Image.fromarray(scene.render()).save(frames_dir / f"{f:06d}.png")
            moved = float(np.abs(tuft.vertex_positions() - before).max()) * 1000.0
            if moved > 0.0:
                print(json.dumps({"render_moved_nodes_mm": moved, "row": k}), flush=True)
            packed.append(np.packbits(ink.mask()))
            render_s += time.perf_counter() - t0
        if k % 50 == 0:
            print(json.dumps({"row": k, "of": len(rows), "physics_s": round(physics_s, 1),
                              "render_s": round(render_s, 1)}), flush=True)

    final = ink.mask()
    target = rec["target"].astype(bool)
    mujoco_ink = rec["final_ink"].astype(bool)

    def iou(a: np.ndarray, b: np.ndarray) -> float:
        return float((a & b).sum() / max((a | b).sum(), 1))

    summary = {
        "iou_isaac": iou(final, target), "precision_isaac": float((final & target).sum() / max(final.sum(), 1)),
        "recall_isaac": float((final & target).sum() / max(target.sum(), 1)),
        "area_ratio_isaac": float(final.sum() / max(target.sum(), 1)),
        "iou_mujoco": iou(mujoco_ink, target), "area_ratio_mujoco": float(mujoco_ink.sum() / max(target.sum(), 1)),
        "iou_isaac_vs_mujoco": iou(final, mujoco_ink),
        "rows": int(len(rows)), "physics_steps": step, "physics_s": physics_s, "render_s": render_s,
        "steps_per_s": step / max(physics_s, 1e-9), "wall_s": time.perf_counter() - t_start,
        "lowest_node_mm": lowest, "gpu_mib": process_gpu_mib(),
        "tuft": {"length_mm": tuft_geometry.length * 1000.0,
                 "ferrule_diameter_mm": 2000.0 * (max(tuft_geometry.ring_radii) + tuft_geometry.bristle_radius),
                 "layers": args.layers, "rings": options.fem_section_rings, "mass_kg": options.fem_total_mass,
                 "young_pa": options.fem_young, "poisson": options.fem_poisson,
                 "mesh_vertices": int(len(rest_mm)), "mesh_tetrahedra": int(len(tuft.tets))},
    }
    np.savez_compressed(args.replay / "isaac.npz", inks_packed=np.array(packed), final_ink=final)
    (args.replay / "isaac_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    view.invalidate()
    stage_update.reset_simulation()
    APP.close()


if __name__ == "__main__":
    main()
