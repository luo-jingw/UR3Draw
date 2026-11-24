"""The repository's workcell and the drawing rig built from it, shared by the generator and the brush scripts.

- `Workcell(root, brush, pencil, pencil_setup)`: the workcell layout, pen config, canvas config, painter frame and
  scene factory read from the repository at `root` (`LAYOUT`, `PEN`, `CANVAS`, `BASE_SCENE`, relative to `root`), the
  brush config of the brush tool and the pencil config of the pencil tool (None: the workcell has no pencil), and the
  pencil setup (`PencilSetup`: held grade, wear, stations; `PencilSetup.plain()` by default, today's pencil): the
  pencil scene adds the stations, and each `PencilInk` starts from the setup. `paper_top` is the
  world z of the paper top, `paper_centre` the world xy of the paper centre.
  `backend_config(cam_high, wrist, command_delay)` is the `UR3BackendConfig` of canonical files written with this
  workcell; `command_delay` (control steps, 0 by default: the command takes effect at once) is recorded in it.
- `DrawingRig(cell, scene, renderer, ink, command_delay)`: `UR3DrawingEnv` (with the command delay), `PenIK`,
  `LimitMonitor` and `EpisodeRunner` on a drawing scene with its camera renderer and ink model.
  `DrawingRig.build(cell, capacity, backend, tool)` makes the tool's scene (`tool_scene`), a `CameraRenderer` of
  `cam_high` and the wrist camera at the backend's image sizes and the tool's ink model (`tool_ink`: `InkPool` for the
  pen, `BrushInk` for the brush, `PencilInk` for the pencil), in that order, and runs the arm with the backend's
  `command_delay`. The pencil tool needs a workcell with a pencil config.

`capacity` is the pen's ink-dot pool; the brush and pencil scenes have none and ignore it.
"""

import hashlib
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, RigLimits
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.canonical_output import UR3BackendConfig
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA, UR3DrawingEnv
from ur3_draw.runtime.episode_runner import CONTROL_FREQ, EpisodeRunner
from ur3_draw.runtime.ink_model import InkModel
from ur3_draw.runtime.ink_pool import InkPool
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.scene.scene_factory import DrawingScene, SceneFactory
from ur3_draw.scene.workcell_layout import WorkcellLayout

LAYOUT: str = "assets/workcell/real_20261103.json"  # relative to the repository root
PEN: str = "configs/pen.json"
BRUSH: str = "configs/brush.json"
PENCIL: str = "configs/pencil.json"
PENCIL_REFERENCE: str = "configs/pencil_reference.json"  # the plain pencil of the reference grade set (its HB)
PENCIL_LAYERS: str = "configs/pencil_layers.json"  # per-grade layer tables (`scripts/probe_pencil.py`)
PENCIL_GRADES: str = "configs/pencil_grades.json"
PENCIL_GRADES_REFERENCE: str = "configs/pencil_grades_reference.json"  # grades refitted to the references
PENCIL_LAYERS_REFERENCE: str = "configs/pencil_layers_reference.json"  # their layer tables
STATIONS: str = "configs/stations.json"
CANVAS: str = "configs/canvas.json"
BASE_SCENE: str = "scenes/drawing_base.xml"
TOOLS: tuple[str, str, str] = ("pen", "brush", "pencil")
SUBSTEPS: int = 30  # physics steps of 1/600 s per 20 Hz control step
IK_ITERATIONS: int = 200  # ur3_cloth_sim/ur3_cloth/arm_ik.py defaults
IK_TOL_POS: float = 1e-4  # m
IK_TOL_ROT: float = 1e-3  # rad
IK_DAMPING: float = 1e-4
IK_MAX_STEP: float = 0.2  # rad


class Workcell:
    """Layout, configs, painter frame and the scene factory of the repository at `root`."""

    def __init__(self, root: Path, brush: BrushConfig, pencil: PencilConfig | None = None,
                 pencil_setup: PencilSetup = PencilSetup.plain()) -> None:
        self.root = root
        self.pencil_setup = pencil_setup
        self.layout = WorkcellLayout.load(root / LAYOUT)
        self.pen = PenConfig.load(root / PEN)
        self.brush = brush
        self.pencil = pencil
        self.canvas = CanvasConfig.load(root / CANVAS)
        self.frame = PainterFrame(origin_world=np.asarray(self.layout.right.pos, dtype=float))
        self.factory = SceneFactory(self.layout, self.pen, root / BASE_SCENE)
        self.paper_top = float(self.frame.origin_world[2]) + self.canvas.canvas_map.paper_top_z
        self.paper_centre = self.frame.origin_world[:2] + np.asarray(self.canvas.paper.centre_xy)

    def backend_config(self, cam_high: tuple[int, int], wrist: tuple[int, int],
                       command_delay: int = 0) -> UR3BackendConfig:
        """`command_delay`: control steps from a right-arm joint command to its servo setpoint."""
        return UR3BackendConfig(
            layout_path=LAYOUT, layout_sha256=hashlib.sha256((self.root / LAYOUT).read_bytes()).hexdigest(),
            pen=self.pen, canvas=self.canvas, mujoco_version=mujoco.__version__, substeps=SUBSTEPS,
            command_delay=command_delay, cam_high_size=cam_high, wrist_size=wrist, ik_iterations=IK_ITERATIONS,
            ik_tol_pos=IK_TOL_POS, ik_tol_rot=IK_TOL_ROT, ik_damping=IK_DAMPING, ik_max_step=IK_MAX_STEP)


class DrawingRig:
    """Drawing scene of one tool with its renderer, ink model, environment, IK, monitor and episode runner."""

    def __init__(self, cell: Workcell, scene: DrawingScene, renderer: CameraRenderer, ink: InkModel,
                 command_delay: int) -> None:
        model = scene.arm_scene.model
        if abs(SUBSTEPS * model.opt.timestep - 1.0 / CONTROL_FREQ) > 1e-12:
            raise ValueError(f"{SUBSTEPS} substeps of {model.opt.timestep} s do not make 1 / {CONTROL_FREQ} s")
        self.scene = scene
        self.renderer = renderer
        self.ink = ink
        self.env = UR3DrawingEnv(scene, renderer, ink, SUBSTEPS, cell.layout.home_left, command_delay)
        self.ik = PenIK(scene.arm_scene, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.monitor = LimitMonitor(scene.arm_scene, RigLimits())
        self.runner = EpisodeRunner(self.env, self.ik, self.monitor, cell.canvas, cell.frame, ink)

    @staticmethod
    def build(cell: Workcell, capacity: int, backend: UR3BackendConfig, tool: str) -> "DrawingRig":
        scene = DrawingRig.tool_scene(cell, capacity, tool)
        renderer = CameraRenderer(scene.arm_scene.model,
                                  {CAM_HIGH: backend.cam_high_size, WRIST_CAMERA: backend.wrist_size})
        return DrawingRig(cell, scene, renderer, DrawingRig.tool_ink(cell, scene, tool), backend.command_delay)

    @staticmethod
    def tool_scene(cell: Workcell, capacity: int, tool: str) -> DrawingScene:
        if tool not in TOOLS:
            raise ValueError(f"tool {tool!r}, expected one of {TOOLS}")
        if tool == "pen":
            return cell.factory.drawing_scene(cell.canvas, capacity)
        if tool == "brush":
            return cell.factory.brush_scene(cell.canvas, cell.brush)
        return cell.factory.pencil_scene(cell.canvas, DrawingRig._pencil(cell), cell.pencil_setup.stations)

    @staticmethod
    def tool_ink(cell: Workcell, scene: DrawingScene, tool: str) -> InkModel:
        model = scene.arm_scene.model
        if tool == "pen":
            return InkPool(model, scene.ink_geom_ids, cell.canvas, cell.frame)
        if tool == "brush":
            return BrushInk(model, scene.paper_texture_id, scene.tuft_geom_id, cell.canvas, cell.frame, cell.brush)
        if tool != "pencil":
            raise ValueError(f"tool {tool!r}, expected one of {TOOLS}")
        return PencilInk(model, scene.paper_texture_id, scene.pencil_geom_id, scene.arm_scene.right.pen_tip_site_id,
                         scene.slot_geom_ids, cell.canvas, cell.frame, DrawingRig._pencil(cell), cell.pencil_setup)

    @staticmethod
    def _pencil(cell: Workcell) -> PencilConfig:
        if cell.pencil is None:
            raise ValueError("the pencil tool needs a Workcell built with a pencil config")
        return cell.pencil

    def close(self) -> None:
        self.renderer.close()
