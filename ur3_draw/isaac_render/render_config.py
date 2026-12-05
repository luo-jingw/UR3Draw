"""The look of the Isaac Sim mirror, read from `configs/isaac_render.json` (`RenderConfig.load`). Numpy and the standard
library only: the server (Isaac Sim venv) and the client (`.venv`) both read it.

- `EnvironmentLook`: the dome light's environment map (a glob under the repository root, the first match) and its
  intensity; the rectangular area lights (`AreaLight`: centre, width and height in m, intensity), each emitting
  straight down.
- `MaterialRule`: a regular expression over the geom label (`geom_label`: "<geom>|<body>|<material>"), the first rule
  that matches gives the look: the colour (sRGB 0-255, or the geom's own rgba when absent), roughness, metallic, and
  optionally a procedural texture (`ProceduralTextures`) tiled every `texture_size_m` metres.
- `PaperLook`: the paper's colour and fibre texture, the display texture's scale over the paper texture.
- `InkLook`: the display ink (`InkAppearance`): colour, edge softness, the halo into the fibres, the density against
  speed and press, the dry-brush streaks.
- `BrushLook`: the hair tuft (`HairTuft`), the core tube, the handle's texture and the ferrule ring.
- `CameraLook`: per camera name, the exposure time and the sensor noise (`CameraEffects`).
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AreaLight:
    centre: tuple[float, float, float]  # m, world
    size: tuple[float, float]  # m, width along x, height along y
    intensity: float


@dataclass(frozen=True)
class EnvironmentLook:
    map_glob: str  # relative to the repository root
    dome_intensity: float
    area_lights: tuple[AreaLight, ...]


@dataclass(frozen=True)
class MaterialRule:
    match: str  # regular expression, searched in the geom label
    rgb: tuple[int, int, int] | None  # sRGB; None keeps the geom's rgba
    roughness: float
    metallic: float
    texture: str | None  # a `ProceduralTextures` kind
    texture_size_m: float  # one tile of the texture


@dataclass(frozen=True)
class PaperLook:
    rgb: tuple[int, int, int]  # sRGB
    scale: int  # display texture pixels per paper texture pixel, per axis
    mottle: float  # relative brightness change of the low-frequency mottling
    fibres_per_cm2: float
    fibre_length_mm: tuple[float, float]
    fibre_contrast: float  # relative brightness change along a fibre
    grain: float  # relative brightness change per pixel
    roughness: float


@dataclass(frozen=True)
class InkLook:
    rgb: tuple[int, int, int]  # sRGB of full-density ink
    edge_sigma_px: float  # display pixels, the softness of the stroke edge
    halo_sigma_px: float  # display pixels, the ink that bleeds into the fibres
    halo_strength: float  # the halo's opacity at the stroke edge
    speed_free_mm_s: float  # up to this speed the density stays full
    speed_span_mm_s: float  # from free to free + span the speed fade grows to `speed_fade`
    speed_fade: float
    press_ref_mm: float  # belly radius at or above which the press fade is 0
    press_fade: float
    streak_lane_mm: float  # width of one dry-brush lane across the stroke
    streak_strength: float  # share of the lost density that comes from lanes
    density_blur_mm: float  # Gaussian σ of the density's average over the ink


@dataclass(frozen=True)
class BrushLook:
    strands: int
    strand_width_mm: float
    core_ratio: float  # the core tube's radius over the tuft's
    root_rgb: tuple[int, int, int]  # sRGB of the dry hair at the ferrule
    wet_rgb: tuple[int, int, int]  # sRGB of the inked hair
    dry_share: float  # share of the length from the ferrule that stays dry
    hair_roughness: float
    seed: int
    handle_match: str  # regular expression for the handle geom's label
    handle_texture: str
    handle_roughness: float
    ferrule_height_mm: float
    ferrule_thickness_mm: float
    ferrule_rgb: tuple[int, int, int]
    ferrule_metallic: float
    ferrule_roughness: float


@dataclass(frozen=True)
class CameraLook:
    exposure_time_s: float | None  # None keeps Replicator's
    read_noise: float  # standard deviation in linear intensity (0-1)
    shot_noise: float  # variance per unit linear intensity


@dataclass(frozen=True)
class RenderConfig:
    environment: EnvironmentLook
    materials: tuple[MaterialRule, ...]
    default_roughness: float
    paper: PaperLook
    ink: InkLook
    brush: BrushLook
    cameras: dict[str, CameraLook]
    default_camera: CameraLook

    def camera(self, name: str) -> CameraLook:
        return self.cameras.get(name, self.default_camera)

    @staticmethod
    def load(path: Path) -> "RenderConfig":
        raw = json.loads(Path(path).read_text())
        env = raw["environment"]
        lights = tuple(AreaLight(centre=tuple(a["centre"]), size=tuple(a["size"]), intensity=float(a["intensity"]))
                       for a in env["area_lights"])
        rules = tuple(MaterialRule(match=r["match"], rgb=None if r.get("rgb") is None else tuple(r["rgb"]),
                                   roughness=float(r["roughness"]), metallic=float(r["metallic"]),
                                   texture=r.get("texture"), texture_size_m=float(r.get("texture_size_m", 1.0)))
                      for r in raw["materials"])
        p, i, b = raw["paper"], raw["ink"], raw["brush"]
        cams = {name: CameraLook(exposure_time_s=c.get("exposure_time_s"), read_noise=float(c["read_noise"]),
                                 shot_noise=float(c["shot_noise"])) for name, c in raw["cameras"].items()}
        default = cams.pop("default")
        return RenderConfig(
            environment=EnvironmentLook(map_glob=env["map_glob"], dome_intensity=float(env["dome_intensity"]),
                                        area_lights=lights),
            materials=rules, default_roughness=float(raw["default_roughness"]),
            paper=PaperLook(rgb=tuple(p["rgb"]), scale=int(p["scale"]), mottle=float(p["mottle"]),
                            fibres_per_cm2=float(p["fibres_per_cm2"]), fibre_length_mm=tuple(p["fibre_length_mm"]),
                            fibre_contrast=float(p["fibre_contrast"]), grain=float(p["grain"]),
                            roughness=float(p["roughness"])),
            ink=InkLook(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in i.items()}),
            brush=BrushLook(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in b.items()}),
            cameras=cams, default_camera=default)
