"""Seeded grey-level still lifes of simple primitives, rendered offscreen with MuJoCo.

`StillLifeRenderer(settings).compose(seed)` draws a `StillLifeScene` from `numpy.random.default_rng(seed)`: the
number of objects, each object's primitive, dimensions (`DIMENSIONS_M`), pose and grey, the backdrop grey and the
light direction. `render(seed)` builds the scene as an `MjSpec`, renders it with `mujoco.Renderer` (the backend of
`MUJOCO_GL`, EGL for headless use) and returns its darkness as a `TargetImage`.

Scene (metres, z up):
- the table is a plane at z = 0, the backdrop a vertical plane at y = `backdrop_y_m` facing -y, both matte grey;
- objects stand on the table without touching each other: each object's footprint circle (the circle around its
  vertical projection) lies inside `region_x_m` x `region_y_m`, and footprint circles keep `min_gap_m` apart. Each
  object's centre is drawn up to `PLACEMENT_ATTEMPTS` times; when an object finds no place, the whole object list is
  drawn again from the same generator, up to `SCENE_ATTEMPTS` times. Boxes and ellipsoids turn about z; cylinders
  and capsules stand upright with probability `upright_probability` and otherwise lie on the table at a random yaw;
- one directional light with shadows shines from the front and one side: the horizontal direction towards the
  light makes an azimuth in `light_azimuth_deg` with -y (the direction from the scene towards the camera), on the
  +x or -x side (drawn per seed), and the light stands `light_elevation_deg` above the table. The light has no
  ambient term, because MuJoCo removes a shadow-casting light's ambient inside its shadows; the fill is the
  headlight's ambient term `ambient` (headlight diffuse and specular zero), which also reaches the shadows;
- the camera looks along +y at `camera_target_m` from `camera_distance_m`, `camera_elevation_deg` above the table,
  image right towards +x.

Tone: luminance L = (0.299 R + 0.587 G + 0.114 B) / 255 of the rendered pixels (the ITU-R 601 weights of PIL's "L"
mode), darkness = clip((`tone_white` - L) / (`tone_white` - `tone_black`), 0, 1) ** `tone_gamma`. The curve is the
same for every seed, so darkness is comparable across a set. The image is `size_px` square with row 0 at the top.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sketch_targets.target_image import TargetImage

PRIMITIVES: tuple[str, ...] = ("sphere", "box", "cylinder", "capsule", "ellipsoid")
# MuJoCo geom size ranges per primitive, m: sphere radius; box half extents (x, y, z); cylinder and capsule radius
# and half length; ellipsoid semi-axes (x, y, z)
DIMENSIONS_M: dict[str, tuple[tuple[float, float], ...]] = {
    "sphere": ((0.045, 0.085),),
    "box": ((0.035, 0.075), (0.035, 0.075), (0.03, 0.09)),
    "cylinder": ((0.03, 0.06), (0.04, 0.11)),
    "capsule": ((0.025, 0.045), (0.03, 0.08)),
    "ellipsoid": ((0.04, 0.085), (0.035, 0.07), (0.03, 0.075)),
}
GEOM_TYPES: dict[str, mujoco.mjtGeom] = dict(sphere=mujoco.mjtGeom.mjGEOM_SPHERE, box=mujoco.mjtGeom.mjGEOM_BOX,
                                             cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                             capsule=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                             ellipsoid=mujoco.mjtGeom.mjGEOM_ELLIPSOID)
LUMA_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)
PLACEMENT_ATTEMPTS: int = 200
SCENE_ATTEMPTS: int = 100
PLANE_HALF_M: float = 3.0
PLANE_GRID_M: float = 0.05
CAMERA_NAME: str = "view"


@dataclass(frozen=True)
class StillLifeSettings:
    size_px: int = 512
    object_count: tuple[int, int] = (2, 4)            # inclusive range
    primitives: tuple[str, ...] = PRIMITIVES
    object_grey: tuple[float, float] = (0.92, 1.00)   # material grey range
    upright_probability: float = 0.6                 # cylinders and capsules standing on an end
    region_x_m: tuple[float, float] = (-0.22, 0.22)   # footprint bounds across the view
    region_y_m: tuple[float, float] = (-0.14, 0.20)   # footprint bounds in depth
    min_gap_m: float = 0.01                           # between footprint circles
    table_grey: float = 0.75
    backdrop_grey: tuple[float, float] = (0.55, 0.95)
    backdrop_y_m: float = 0.45
    camera_target_m: tuple[float, float, float] = (0.0, 0.02, 0.07)
    camera_distance_m: float = 1.25
    camera_elevation_deg: float = 35.0
    camera_fovy_deg: float = 24.0
    light_azimuth_deg: tuple[float, float] = (35.0, 70.0)  # from -y, side drawn per seed
    light_elevation_deg: tuple[float, float] = (40.0, 60.0)
    light_diffuse: float = 0.9
    light_specular: float = 0.15
    ambient: float = 0.15                             # headlight ambient, the only fill
    material_specular: float = 0.2
    material_shininess: float = 0.3
    shadow_size: int = 4096
    mesh_slices: int = 96
    mesh_stacks: int = 64
    tone_white: float = 0.85
    tone_black: float = 0.12
    tone_gamma: float = 1.0


@dataclass(frozen=True)
class StillLifeSource:
    seed: int
    settings: StillLifeSettings

    @property
    def kind(self) -> str:
        return "still_life"


@dataclass(frozen=True)
class StillLifeObject:
    primitive: str
    size: tuple[float, ...]                  # MuJoCo geom size, m (DIMENSIONS_M)
    pos: tuple[float, float, float]          # m, geom centre
    quat: tuple[float, float, float, float]  # wxyz
    grey: float


@dataclass(frozen=True)
class StillLifeScene:
    objects: tuple[StillLifeObject, ...]
    backdrop_grey: float
    light_dir: tuple[float, float, float]    # unit vector the light travels along


class StillLifeRenderer:
    def __init__(self, settings: StillLifeSettings) -> None:
        for primitive in settings.primitives:
            if primitive not in DIMENSIONS_M:
                raise ValueError(f"unknown primitive {primitive!r}")
        self.settings = settings

    def compose(self, seed: int) -> StillLifeScene:
        """The scene of `seed`; the same seed and settings give the same scene."""
        s = self.settings
        rng = np.random.default_rng(seed)
        objects: tuple[StillLifeObject, ...] | None = None
        for _ in range(SCENE_ATTEMPTS):
            objects = self._objects(rng)
            if objects is not None:
                break
        if objects is None:
            raise RuntimeError(f"seed {seed}: no object list fits the region in {SCENE_ATTEMPTS} draws")
        backdrop_grey = float(rng.uniform(*s.backdrop_grey))
        azimuth = np.deg2rad(rng.uniform(*s.light_azimuth_deg)) * (1.0 if rng.uniform() < 0.5 else -1.0)
        elevation = np.deg2rad(rng.uniform(*s.light_elevation_deg))
        towards_light = np.array([np.cos(elevation) * np.sin(azimuth), -np.cos(elevation) * np.cos(azimuth),
                                  np.sin(elevation)])
        light_dir = tuple(float(v) for v in -towards_light)
        return StillLifeScene(objects=objects, backdrop_grey=backdrop_grey, light_dir=light_dir)

    def _objects(self, rng: np.random.Generator) -> tuple[StillLifeObject, ...] | None:
        """One draw of the object list; None when an object finds no place."""
        s = self.settings
        count = int(rng.integers(s.object_count[0], s.object_count[1] + 1))
        objects: list[StillLifeObject] = []
        footprints: list[tuple[np.ndarray, float]] = []
        for _ in range(count):
            primitive = s.primitives[int(rng.integers(len(s.primitives)))]
            size = tuple(float(rng.uniform(lo, hi)) for lo, hi in DIMENSIONS_M[primitive])
            yaw = float(rng.uniform(0.0, np.pi))
            upright = bool(rng.uniform() < s.upright_probability)
            grey = float(rng.uniform(*s.object_grey))
            height, radius, quat = self._pose(primitive, size, yaw, upright)
            xy = self._place(rng, radius, footprints)
            if xy is None:
                return None
            footprints.append((xy, radius))
            objects.append(StillLifeObject(primitive=primitive, size=size, pos=(float(xy[0]), float(xy[1]), height),
                                           quat=quat, grey=grey))
        return tuple(objects)

    def render(self, seed: int) -> TargetImage:
        """Darkness of the scene of `seed`, `size_px` square."""
        s = self.settings
        luminance = self.luminance(self.compose(seed))
        span = s.tone_white - s.tone_black
        darkness = np.clip((s.tone_white - luminance) / span, 0.0, 1.0) ** s.tone_gamma
        return TargetImage(name=f"still_life_{seed:03d}", darkness=darkness.astype(np.float32),
                           source=StillLifeSource(seed=seed, settings=s))

    def luminance(self, scene: StillLifeScene) -> np.ndarray:
        """(H, W) float64 luminance in [0, 1] of the rendered scene, row 0 at the top."""
        model = self.spec(scene).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=self.settings.size_px, width=self.settings.size_px) as renderer:
            renderer.update_scene(data, camera=CAMERA_NAME)
            rgb = renderer.render()
        return rgb.astype(np.float64) @ np.asarray(LUMA_WEIGHTS) / 255.0

    def spec(self, scene: StillLifeScene) -> mujoco.MjSpec:
        """The MuJoCo spec of `scene`: planes, objects, light and camera, offscreen buffer of `size_px`."""
        s = self.settings
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth = s.size_px
        spec.visual.global_.offheight = s.size_px
        spec.visual.quality.shadowsize = s.shadow_size
        spec.visual.quality.numslices = s.mesh_slices
        spec.visual.quality.numstacks = s.mesh_stacks
        spec.visual.headlight.active = 1
        spec.visual.headlight.ambient = [s.ambient] * 3
        spec.visual.headlight.diffuse = [0.0, 0.0, 0.0]
        spec.visual.headlight.specular = [0.0, 0.0, 0.0]
        spec.stat.center = list(s.camera_target_m)
        spec.stat.extent = 1.0
        self._plane(spec, "table", s.table_grey, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        half = np.sqrt(0.5)
        self._plane(spec, "backdrop", scene.backdrop_grey, [0.0, s.backdrop_y_m, 0.0], [half, half, 0.0, 0.0])
        for k, obj in enumerate(scene.objects):
            material = self._material(spec, f"object_{k}", obj.grey, s.material_specular, s.material_shininess)
            size = list(obj.size) + [0.0] * (3 - len(obj.size))
            spec.worldbody.add_geom(name=f"object_{k}", type=GEOM_TYPES[obj.primitive], size=size, pos=list(obj.pos),
                                    quat=list(obj.quat), material=material, contype=0, conaffinity=0)
        light_dir = np.asarray(scene.light_dir)
        spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 pos=list(np.asarray(s.camera_target_m) - 2.0 * light_dir), dir=list(light_dir),
                                 castshadow=True, diffuse=[s.light_diffuse] * 3, ambient=[0.0, 0.0, 0.0],
                                 specular=[s.light_specular] * 3)
        pos, quat = self._camera_pose()
        spec.worldbody.add_camera(name=CAMERA_NAME, pos=list(pos), quat=list(quat), fovy=s.camera_fovy_deg)
        return spec

    def _camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Camera position and wxyz quaternion: view axis along +y, tilted down by `camera_elevation_deg`."""
        s = self.settings
        elevation = np.deg2rad(s.camera_elevation_deg)
        forward = np.array([0.0, np.cos(elevation), -np.sin(elevation)])
        pos = np.asarray(s.camera_target_m) - s.camera_distance_m * forward
        right = np.array([1.0, 0.0, 0.0])
        back = -forward
        up = np.cross(back, right)
        rotation = np.stack([right, up, back], axis=1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
        return pos, quat

    @staticmethod
    def _pose(primitive: str, size: tuple[float, ...], yaw: float,
              upright: bool) -> tuple[float, float, tuple[float, float, float, float]]:
        """Centre height on the table, footprint radius and wxyz quaternion of a primitive resting on the table."""
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        if primitive == "sphere":
            return size[0], size[0], (1.0, 0.0, 0.0, 0.0)
        if primitive == "box":
            return size[2], float(np.hypot(size[0], size[1])), tuple(float(v) for v in turn)
        if primitive == "ellipsoid":
            return size[2], max(size[0], size[1]), tuple(float(v) for v in turn)
        radius, half_length = size[0], size[1]
        cap = radius if primitive == "capsule" else 0.0
        if upright:
            return half_length + cap, radius, tuple(float(v) for v in turn)
        lie = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # axis z -> -y, then yaw about z
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, turn, lie)
        footprint = half_length + cap if primitive == "capsule" else float(np.hypot(half_length, radius))
        return radius, footprint, tuple(float(v) for v in quat)

    def _place(self, rng: np.random.Generator, radius: float,
               placed: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
        """Centre xy of a footprint of `radius` inside the region, `min_gap_m` from every placed footprint; None when
        `PLACEMENT_ATTEMPTS` draws find no place."""
        s = self.settings
        x_range = (s.region_x_m[0] + radius, s.region_x_m[1] - radius)
        y_range = (s.region_y_m[0] + radius, s.region_y_m[1] - radius)
        if x_range[0] > x_range[1] or y_range[0] > y_range[1]:
            return None
        for _ in range(PLACEMENT_ATTEMPTS):
            xy = np.array([rng.uniform(*x_range), rng.uniform(*y_range)])
            if all(np.linalg.norm(xy - other) >= radius + r + s.min_gap_m for other, r in placed):
                return xy
        return None

    @staticmethod
    def _material(spec: mujoco.MjSpec, name: str, grey: float, specular: float, shininess: float) -> str:
        spec.add_material(name=name, rgba=[grey, grey, grey, 1.0], specular=specular, shininess=shininess,
                          reflectance=0.0)
        return name

    def _plane(self, spec: mujoco.MjSpec, name: str, grey: float, pos: list[float], quat: list[float]) -> None:
        material = self._material(spec, name, grey, 0.0, 0.0)
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[PLANE_HALF_M, PLANE_HALF_M,
                                PLANE_GRID_M], pos=pos, quat=quat, material=material, contype=0, conaffinity=0)
