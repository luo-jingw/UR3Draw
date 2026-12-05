"""A USD mirror of the MuJoCo brush scene for Isaac Sim's RTX renderer: the same visible geoms at the poses it is given,
the paper with its ink, and the brush tuft bent to the footprint. No physics.

Import after the Kit app has started (`SimulationApp`): this module imports `omni` and `pxr`.

`SceneMirror(stage, setup, config, root, texture_dir)` (`SceneSetup`, `RenderConfig`; `root` the repository root,
`texture_dir` where the procedural textures are written), stage in metres, z up:
- Geoms: each becomes a prim with the material `MaterialLibrary.for_geom` gives its label:
  - mesh geoms a `UsdGeom.Mesh` of their vertices and faces;
  - geoms whose material has a texture as meshes with texture coordinates (`UvMeshes`: boxes, cylinders; the plane a
    20 m square);
  - other boxes, cylinders and ellipsoids scaled unit primitives.
  `set_poses(xpos, xmat)`: each geom's world transform.
- Brush handle (the cylinder geom matching `BrushLook.handle_match`): a cylinder mesh with the handle texture once
  around and along its length, and a metal ferrule ring (`ferrule_height_mm` tall, `ferrule_thickness_mm` proud of
  the handle) at its tuft end (the handle's local +z end).
- Paper: a quad 0.05 mm above the paper geom's top face carries the display texture of `InkAppearance` as a dynamic
  texture (`omni.ui`). Texture row r, column c (the `model.tex_data` layout) lies at x = -hx + (c + 0.5) 2 hx / W,
  y = hy - (r + 0.5) 2 hy / H in the paper geom's frame. `set_texture_patch(row, col, rgb)` passes a changed
  rectangle to `InkAppearance.patch`; `settle_ink(footprint, time, paper_rotation)` settles the new ink and hands the
  display texture to the renderer when it changed.
- Brush tuft: the tuft geom (MuJoCo's ellipsoid) is hidden. In its place, along `TuftShape.frames`, a core tube of
  `core_ratio` of the tuft's section in the wet hair's colour and `HairTuft`'s strands as linear `BasisCurves`
  (per-vertex colour). `set_tuft(tip, footprint, paper_top)` moves both.
- Lights: a dome light with the environment map (`EnvironmentLook.map_glob` under `root`, the first match) and one
  rectangular light per `AreaLight`, emitting straight down.
"""

import glob
import re
from pathlib import Path

import numpy as np
import omni.ui
from pxr import Gf, Sdf, UsdGeom, UsdLux, Vt

from ur3_draw.isaac_render.brush_hair import HairTuft
from ur3_draw.isaac_render.ink_appearance import InkAppearance
from ur3_draw.isaac_render.materials import MaterialLibrary
from ur3_draw.isaac_render.procedural_textures import ProceduralTextures
from ur3_draw.isaac_render.render_config import RenderConfig
from ur3_draw.isaac_render.render_messages import SceneSetup
from ur3_draw.isaac_render.tuft_shape import TuftShape
from ur3_draw.isaac_render.uv_meshes import UvMeshes

PLANE, ELLIPSOID, CYLINDER, BOX, MESH = 0, 4, 5, 6, 7  # mjtGeom
TEXTURE_NAME: str = "paper_ink"
PLANE_HALF: float = 10.0  # m
PAPER_LIFT: float = 0.00005  # m, the textured quad above the paper's top face
SEGMENTS: int = 48  # around a textured cylinder
HANDLE_RGB: tuple[int, int, int] = (214, 182, 122)  # sRGB tint of the handle texture


class UsdPose:
    @staticmethod
    def matrix(rotation: np.ndarray, position: np.ndarray, scale: np.ndarray | None = None) -> Gf.Matrix4d:
        """World transform of a prim whose axes are the columns of `rotation` (scaled by `scale`)."""
        r = np.asarray(rotation, dtype=float).reshape(3, 3)
        if scale is not None:
            r = r * np.asarray(scale, dtype=float)[None, :]
        m = np.eye(4)
        m[:3, :3] = r.T  # USD row vectors: rows are the images of the axes
        m[3, :3] = position
        return Gf.Matrix4d(*m.ravel().tolist())


class SceneMirror:
    def __init__(self, stage: object, setup: SceneSetup, config: RenderConfig, root: Path,
                 texture_dir: Path) -> None:
        self.stage = stage
        self.setup = setup
        self.config = config
        brush = config.brush
        rng = np.random.default_rng(brush.seed)
        textures = ProceduralTextures(rng)
        self.materials = MaterialLibrary(stage, config.materials, config.default_roughness, textures, texture_dir)
        uv = UvMeshes(stage)
        self.ops: list[tuple[int, object, np.ndarray | None]] = []
        UsdGeom.Xform.Define(stage, "/World")
        handle = re.compile(brush.handle_match)
        for k in range(len(setup.types)):
            path = f"/World/g{k:03d}"
            t, size, label = int(setup.types[k]), setup.sizes[k], setup.labels[k]
            rule = self.materials.rule(label)
            textured = rule is not None and rule.texture is not None
            scale = None
            if t == CYLINDER and handle.search(label):
                prim = self._handle(uv, path, float(size[0]), float(size[1]))
            elif t == MESH:
                va, vn, fa, fn = (int(v) for v in setup.mesh_of[k])
                mesh = UsdGeom.Mesh.Define(stage, path)
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(setup.mesh_vert[va:va + vn],
                                                                                   dtype=np.float32)))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * fn))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(setup.mesh_face[fa:fa + fn].ravel().tolist()))
                mesh.CreateSubdivisionSchemeAttr("none")
                prim = mesh.GetPrim()
            elif t == BOX and textured:
                prim = uv.box(path, size[:3], rule.texture_size_m).GetPrim()
            elif t == BOX:
                prim = UsdGeom.Cube.Define(stage, path).GetPrim()
                prim.GetAttribute("size").Set(2.0)
                scale = size[:3]
            elif t == CYLINDER and textured:
                prim = uv.cylinder(path, float(size[0]), -float(size[1]), float(size[1]), SEGMENTS).GetPrim()
            elif t == CYLINDER:
                cyl = UsdGeom.Cylinder.Define(stage, path)
                cyl.CreateAxisAttr("Z")
                cyl.CreateRadiusAttr(1.0)
                cyl.CreateHeightAttr(2.0)
                prim = cyl.GetPrim()
                scale = np.array([size[0], size[0], size[1]])
            elif t == ELLIPSOID:
                prim = UsdGeom.Sphere.Define(stage, path).GetPrim()
                prim.GetAttribute("radius").Set(1.0)
                scale = size[:3]
            elif t == PLANE:
                prim = uv.quad(path, PLANE_HALF, rule.texture_size_m if textured else 1.0).GetPrim()
            else:
                continue
            if not (t == CYLINDER and handle.search(label)):
                MaterialLibrary.bind(prim, self.materials.for_geom(label, setup.rgba[k]))
            if k == setup.tuft_index:
                UsdGeom.Imageable(prim).MakeInvisible()
            self.ops.append((k, UsdGeom.Xformable(prim).AddTransformOp(), scale))
        paper_size = setup.sizes[setup.paper_index]
        px_per_mm = setup.texture.shape[1] / (2000.0 * float(paper_size[0]))
        self.ink = InkAppearance(setup.texture, px_per_mm, config.paper, config.ink, textures)
        self.provider = omni.ui.DynamicTextureProvider(TEXTURE_NAME)
        self._push_texture()
        self.ink.take_dirty()
        self._paper_quad(paper_size)
        self.shape = TuftShape(setup.tuft_length, setup.tuft_diameter / 2.0)
        core = UsdGeom.Mesh.Define(stage, "/World/TuftCore")
        core.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(self.shape.faces)))
        core.CreateFaceVertexIndicesAttr(Vt.IntArray(self.shape.faces.ravel().tolist()))
        core.CreateSubdivisionSchemeAttr("none")
        self.core_points = core.CreatePointsAttr()
        MaterialLibrary.bind(core.GetPrim(), self.materials.plain(brush.wet_rgb, brush.hair_roughness, 0.0))
        self.hair = HairTuft(brush, rng)
        curves = UsdGeom.BasisCurves.Define(stage, "/World/TuftHair")
        curves.CreateTypeAttr("linear")
        curves.CreateCurveVertexCountsAttr(Vt.IntArray([self.hair.index.shape[1]] * self.hair.count))
        curves.CreateWidthsAttr(Vt.FloatArray.FromNumpy(self.hair.widths))
        curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        curves.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(self.hair.colours))
        self.hair_points = curves.CreatePointsAttr()
        MaterialLibrary.bind(curves.GetPrim(), self.materials.vertex_coloured(brush.hair_roughness))
        self._lights(root)

    def _handle(self, uv: UvMeshes, path: str, radius: float, half: float) -> object:
        b = self.config.brush
        UsdGeom.Xform.Define(self.stage, path)
        stalk = uv.cylinder(path + "/Stalk", radius, -half, half, SEGMENTS)
        MaterialLibrary.bind(stalk.GetPrim(), self.materials.textured(b.handle_texture, HANDLE_RGB,
                                                                      b.handle_roughness, 0.0))
        ring = uv.cylinder(path + "/Ferrule", radius + b.ferrule_thickness_mm / 1000.0,
                           half - b.ferrule_height_mm / 1000.0, half, SEGMENTS)
        MaterialLibrary.bind(ring.GetPrim(), self.materials.plain(b.ferrule_rgb, b.ferrule_roughness,
                                                                  b.ferrule_metallic))
        return self.stage.GetPrimAtPath(path)

    def _lights(self, root: Path) -> None:
        env = self.config.environment
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        dome.CreateIntensityAttr(env.dome_intensity)
        maps = sorted(glob.glob(str(root / env.map_glob)))
        if maps:
            dome.CreateTextureFileAttr(maps[0])
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        for i, light in enumerate(env.area_lights):
            rect = UsdLux.RectLight.Define(self.stage, f"/World/Area{i}")
            rect.CreateWidthAttr(light.size[0])
            rect.CreateHeightAttr(light.size[1])
            rect.CreateIntensityAttr(light.intensity)
            UsdGeom.Xformable(rect.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*light.centre))

    def _paper_quad(self, size: np.ndarray) -> None:
        hx, hy, hz = (float(v) for v in size[:3])
        mesh = UsdGeom.Mesh.Define(self.stage, "/World/PaperInk")
        z = hz + PAPER_LIFT
        corners = ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(x, y, z) for x, y in corners]))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
        MaterialLibrary.bind(mesh.GetPrim(), self.materials.dynamic(TEXTURE_NAME, self.config.paper.roughness))
        self.paper_op = UsdGeom.Xformable(mesh.GetPrim()).AddTransformOp()

    def _push_texture(self) -> None:
        d = self.ink.display
        self.provider.set_data_array(d, [d.shape[1], d.shape[0]])

    def set_poses(self, xpos: np.ndarray, xmat: np.ndarray) -> None:
        for k, op, scale in self.ops:
            op.Set(UsdPose.matrix(xmat[k], xpos[k], scale))
        paper = self.setup.paper_index
        self.paper_op.Set(UsdPose.matrix(xmat[paper], xpos[paper]))

    def set_texture_patch(self, row: int, col: int, rgb: np.ndarray) -> None:
        self.ink.patch(row, col, rgb)

    def settle_ink(self, footprint: np.ndarray, time: float, paper_rotation: np.ndarray) -> None:
        self.ink.settle(footprint, time, paper_rotation)
        if self.ink.take_dirty():
            self._push_texture()

    def set_tuft(self, tip: np.ndarray, footprint: np.ndarray, paper_top: float) -> None:
        axis = -tip[3:].reshape(3, 3)[:, 2]
        frames = self.shape.frames(tip[:3], axis, footprint, paper_top)
        self.core_points.Set(Vt.Vec3fArray.FromNumpy(
            self.shape.tube(frames, self.config.brush.core_ratio).astype(np.float32)))
        self.hair_points.Set(Vt.Vec3fArray.FromNumpy(self.hair.points(frames).astype(np.float32)))
