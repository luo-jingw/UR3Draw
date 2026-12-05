"""The materials of the Isaac Sim mirror (`UsdPreviewSurface`, colours given as the renderer's linear values). Import
after the Kit app has started: this module imports `pxr`.

`MaterialLibrary(stage, rules, default_roughness, textures, texture_dir)`:
- `rule(label)`: the first `MaterialRule` whose pattern is found in the geom label, or None;
- `for_geom(label, rgba)`: the geom's material: the rule's colour (or the geom's rgba), roughness and metallic, and the
  rule's procedural texture (`ProceduralTextures.pattern`, written once per kind and colour as a PNG under
  `texture_dir`, read as sRGB, repeating) when it has one; without a rule, the geom's rgba at `default_roughness`;
- `plain(rgb, roughness, metallic)`: a colour (sRGB 0-255);
- `textured(kind, rgb, roughness, metallic)`: the procedural texture of `kind` tinted by `rgb`, through the mesh's
  "st";
- `vertex_coloured(roughness)`: the colour of the prim's "displayColor" primvar (linear values);
- `dynamic(name, roughness)`: the dynamic texture `name` (`omni.ui.DynamicTextureProvider`) through "st", read as
  linear;
- `bind(prim, material)`.
Materials of the same parameters are made once, under /World/Looks.
"""

import re
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdShade

from ur3_draw.isaac_render.procedural_textures import ProceduralTextures
from ur3_draw.isaac_render.render_config import MaterialRule
from ur3_draw.isaac_render.srgb import Srgb


class MaterialLibrary:
    def __init__(self, stage: object, rules: tuple[MaterialRule, ...], default_roughness: float,
                 textures: ProceduralTextures, texture_dir: Path) -> None:
        self.stage = stage
        self.rules = [(re.compile(r.match), r) for r in rules]
        self.default_roughness = default_roughness
        self.textures = textures
        self.texture_dir = texture_dir
        self.texture_dir.mkdir(parents=True, exist_ok=True)
        self._made: dict[tuple, UsdShade.Material] = {}

    def rule(self, label: str) -> MaterialRule | None:
        for pattern, r in self.rules:
            if pattern.search(label):
                return r
        return None

    def _surface(self, key: tuple, roughness: float, metallic: float) -> tuple[UsdShade.Material, UsdShade.Shader]:
        path = f"/World/Looks/m{len(self._made):03d}"
        material = UsdShade.Material.Define(self.stage, path)
        surface = UsdShade.Shader.Define(self.stage, path + "/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        self._made[key] = material
        return material, surface

    def _st_texture(self, material: UsdShade.Material, surface: UsdShade.Shader, asset: str, srgb: bool) -> None:
        path = str(material.GetPath())
        reader = UsdShade.Shader.Define(self.stage, path + "/StReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(self.stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset))
        if srgb:
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")

    def plain(self, rgb: tuple[int, int, int], roughness: float, metallic: float) -> UsdShade.Material:
        key = ("plain", tuple(int(c) for c in rgb), roughness, metallic)
        if key not in self._made:
            _, surface = self._surface(key, roughness, metallic)
            linear = Srgb.to_linear(np.asarray(rgb, dtype=float) / 255.0)
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(float(c) for c in linear)))
        return self._made[key]

    def textured(self, kind: str, rgb: tuple[int, int, int], roughness: float, metallic: float) -> UsdShade.Material:
        key = ("textured", kind, tuple(int(c) for c in rgb), roughness, metallic)
        if key not in self._made:
            png = self.texture_dir / f"{kind}_{rgb[0]}_{rgb[1]}_{rgb[2]}.png"
            Image.fromarray(self.textures.pattern(kind, rgb)).save(png)
            material, surface = self._surface(key, roughness, metallic)
            self._st_texture(material, surface, str(png), srgb=True)
        return self._made[key]

    def vertex_coloured(self, roughness: float) -> UsdShade.Material:
        key = ("vertex", roughness)
        if key not in self._made:
            material, surface = self._surface(key, roughness, 0.0)
            reader = UsdShade.Shader.Define(self.stage, str(material.GetPath()) + "/Colour")
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),
                                                                                           "result")
        return self._made[key]

    def dynamic(self, name: str, roughness: float) -> UsdShade.Material:
        key = ("dynamic", name, roughness)
        if key not in self._made:
            material, surface = self._surface(key, roughness, 0.0)
            self._st_texture(material, surface, f"dynamic://{name}", srgb=False)
        return self._made[key]

    def for_geom(self, label: str, rgba: np.ndarray) -> UsdShade.Material:
        r = self.rule(label)
        own = tuple(int(round(255.0 * float(c))) for c in rgba[:3])
        if r is None:
            return self.plain(own, self.default_roughness, 0.0)
        rgb = r.rgb if r.rgb is not None else own
        if r.texture is not None:
            return self.textured(r.texture, rgb, r.roughness, r.metallic)
        return self.plain(rgb, r.roughness, r.metallic)

    @staticmethod
    def bind(prim: object, material: UsdShade.Material) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
