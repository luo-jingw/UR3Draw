"""Add the paper and the pen's ink-dot pool of the drawing scene to a MuJoCo spec.

- Paper: geom "paper", a box of `PaperPlacement` lying on the table top, in the world body. Its top is at the
  canvas map's `paper_top_z` (UR3 painter frame). It has no collision (contype 0, conaffinity 0) and no mass, so the
  arm dynamics are those of the arm scene.
  - `add_paper` (pen tool): white, no material.
  - `add_textured_paper` (brush tool): material "paper_ink" with the 2D texture "paper_ink", flat
    `PAPER_TEXTURE_RGB` when compiled. MuJoCo stretches the texture once over each box face (`texuniform` false,
    `texrepeat` 1 x 1); on the top face texture columns run along world +x and texture rows along world -y (MuJoCo
    3.17, measured in `docs/ur3_brush.md`). Texel (r, c) covers x0 + [c, c + 1) * size_x / width and
    y1 - [r + 1, r) * size_y / height, (x0, y1) the paper corner with the smallest x and the largest y.
    `paper_texture_size` gives each side the power of two nearest to the paper raster's pixel count along it:
    mipmaps of a texture with an odd side at some level shift the minified ink (0.5-0.7 px in `cam_high`,
    `docs/ur3_brush.md`). `BrushInk` writes the texels at run time.
- Ink pool (pen tool): `capacity` cylinder geoms "ink_<i>" in the static body "ink" at the world origin. Radius and
  half height are BURGER's dot radius (4 mm) and half its dot thickness (3 mm), scaled by the canvas map's scale. They
  have no collision and no mass, are fully transparent (alpha 0) and are parked at `HIDDEN_Z` under the paper
  centre, below the table. `InkPool` moves them by `model.geom_pos` and shows them by `model.geom_rgba`; a parked
  position away from the body origin keeps each geom's own position in use by MuJoCo's kinematics (geom_sameframe 0).

`base_world` is the drawing arm's base position, the origin of the UR3 painter frame.
"""

import mujoco
import numpy as np
from burger.pipeline.svg_trajectory import BRUSH_RADIUS, DOT_THICKNESS

from ur3_draw.config.canvas_config import CanvasConfig

PAPER_GEOM: str = "paper"
PAPER_RGBA: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
PAPER_TEXTURE: str = "paper_ink"  # texture and material of the brush tool's paper
PAPER_TEXTURE_RGB: tuple[float, float, float] = (247 / 255, 243 / 255, 232 / 255)  # rice paper
INK_RGB: tuple[float, float, float] = (0.8, 0.2, 0.2)  # BURGER LIBERO ink colour
INK_BODY: str = "ink"
HIDDEN_Z: float = -0.1  # m, world: parked dots, below the floor and the table
VISUAL_GROUP: int = 1


def paper_texture_size(raster_shape: tuple[int, int]) -> tuple[int, int]:
    """(width along world +x, height along world y) texels of the paper texture for a paper raster of shape (rows
    along +x, columns along +y): the power of two nearest to each side's pixel count on a log scale."""
    rows, cols = raster_shape
    return int(2 ** round(np.log2(rows))), int(2 ** round(np.log2(cols)))


class SheetSpecBuilder:
    def __init__(self, canvas: CanvasConfig, base_world: np.ndarray) -> None:
        self._canvas = canvas
        base = np.asarray(base_world, dtype=float)
        paper = canvas.paper
        self._top_z = float(base[2]) + canvas.canvas_map.paper_top_z
        self._centre_xy = (float(base[0]) + paper.centre_xy[0], float(base[1]) + paper.centre_xy[1])

    def add_paper(self, spec: mujoco.MjSpec) -> None:
        """White paper without material (pen tool)."""
        self._paper_geom(spec)

    def add_textured_paper(self, spec: mujoco.MjSpec, texture_size: tuple[int, int]) -> None:
        """Paper with an RGB texture of `texture_size` (width along world +x, height along world y) texels."""
        width, height = texture_size
        spec.add_texture(name=PAPER_TEXTURE, type=mujoco.mjtTexture.mjTEXTURE_2D, width=width, height=height,
                         nchannel=3, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=list(PAPER_TEXTURE_RGB))
        material = spec.add_material(name=PAPER_TEXTURE, rgba=list(PAPER_RGBA))
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = PAPER_TEXTURE
        material.texuniform = False
        material.texrepeat = [1.0, 1.0]
        self._paper_geom(spec).material = PAPER_TEXTURE

    def add_ink_pool(self, spec: mujoco.MjSpec, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"ink capacity {capacity}, expected at least 1")
        scale = self._canvas.canvas_map.scale
        cx, cy = self._centre_xy
        ink = spec.worldbody.add_body(name=INK_BODY, pos=[0.0, 0.0, 0.0])
        for i in range(capacity):
            ink.add_geom(name=f"ink_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                         size=[scale * BRUSH_RADIUS, scale * DOT_THICKNESS / 2, 0.0], pos=[cx, cy, HIDDEN_Z],
                         rgba=[*INK_RGB, 0.0], contype=0, conaffinity=0, density=0.0, group=VISUAL_GROUP)

    def _paper_geom(self, spec: mujoco.MjSpec) -> mujoco.MjsGeom:
        paper = self._canvas.paper
        cx, cy = self._centre_xy
        return spec.worldbody.add_geom(name=PAPER_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX,
                                       size=[paper.size_xy[0] / 2, paper.size_xy[1] / 2, paper.thickness / 2],
                                       pos=[cx, cy, self._top_z - paper.thickness / 2], rgba=list(PAPER_RGBA),
                                       contype=0, conaffinity=0, density=0.0, group=VISUAL_GROUP)
