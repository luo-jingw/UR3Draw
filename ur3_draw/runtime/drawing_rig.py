"""The repository's workcell and the drawing rig built from it, shared by the generator and the brush scripts.

- `Workcell(root, brush, pencil, pencil_setup)`: the workcell layout, pen config, canvas config, painter frame and
  scene factory read from the repository at `root` (`LAYOUT`, `PEN`, `CANVAS`, `BASE_SCENE`, relative to `root`), the
  brush config of the brush tool and the pencil config of the pencil tool (None: the workcell has no pencil), and the
  pencil setup (`PencilSetup`: held grade, wear, stations; `PencilSetup.plain()` by default, today's pencil): the
  pencil scene adds the stations, and each `PencilInk` starts from the setup. `paper_top` is the
  world z of the paper top the controller assumes, `paper_centre` the world xy of the paper centre.
  `paper_offset` (m, 0 by default) makes the paper in the scene that much thicker than the controller assumes:
  `physical_canvas` (the canvas with the paper top `paper_offset` higher and the paper `paper_offset` thicker, the
  table where it was) and `physical_paper_top` are what the scene, the ink and the contact models are built from;
  the planners, the episode runner and IK keep `canvas` and `paper_top`. `ink_station` (None by default) adds the
  brush's ink station to the brush scene. `canvas` (relative to `root`, `CANVAS` by default) is the canvas config:
  where the paper lies.
  `backend_config(cam_high, wrist, command_delay)` is the `UR3BackendConfig` of canonical files written with this
  workcell; `command_delay` (control steps, 0 by default: the command takes effect at once) is recorded in it.
- `DrawingRig(cell, scene, renderer, ink, command_delay)`: `UR3DrawingEnv` (with the command delay), `PenIK`,
  `LimitMonitor` and `EpisodeRunner` on a drawing scene with its camera renderer and ink model (the scene and the ink
  on `physical_canvas`, the runner on `canvas`). The brush ink comes with the scene's `PaperSheet` (the paper's pose
  on the table, nominal at first), `BrushInk.sheet`. The environment's
  wrist force sensor uses `FORCE_SENSOR` (seed `FORCE_SEED`) and the tool's contact model (`tool_contact`:
  `ZeroContact` for the pen's `InkPool`, `BrushContact` with `BRUSH_CONTACT` for `BrushInk`, `PencilContact` for
  `PencilInk`). With `force_loop` settings (pencil only) the episode runner closes the press depth on that sensor
  (`ForceLoop`, the pencil's holder stiffness).
  `DrawingRig.build(cell, capacity, backend, tool)` makes the tool's scene (`tool_scene`), a `CameraRenderer` of
  `cam_high` and the wrist camera at the backend's image sizes and the tool's ink model (`tool_ink`: `InkPool` for the
  pen, `BrushInk` for the brush, `PencilInk` for the pencil), in that order, and runs the arm with the backend's
  `command_delay`. The pencil tool needs a workcell with a pencil config.

`capacity` is the pen's ink-dot pool; the brush and pencil scenes have none and ignore it.
"""

import hashlib
from dataclasses import replace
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
from ur3_draw.config.brush_contact_config import BrushContactConfig
from ur3_draw.config.force_sensor_config import ForceSensorConfig
from ur3_draw.config.ink_station_config import InkStationConfig
from ur3_draw.runtime.brush_contact import BrushContact
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.canonical_output import UR3BackendConfig
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA, UR3DrawingEnv
from ur3_draw.runtime.episode_runner import CONTROL_FREQ, EpisodeRunner
from ur3_draw.runtime.force_loop import ForceLoop, ForceLoopSettings
from ur3_draw.runtime.force_sensor import WristForceSensor
from ur3_draw.runtime.ink_model import InkModel
from ur3_draw.runtime.ink_pool import InkPool
from ur3_draw.runtime.paper_sheet import PaperSheet
from ur3_draw.runtime.pencil_contact import PencilContact
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.runtime.pencil_setup import PencilSetup
from ur3_draw.runtime.tool_contact import ToolContactModel, ZeroContact
from ur3_draw.scene.scene_factory import DRAWING_ARM, DrawingScene, SceneFactory
from ur3_draw.scene.sheet_spec import PAPER_GEOM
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
FORCE_SENSOR: str = "configs/force_sensor.json"  # wrist force/torque sensor errors
BRUSH_CONTACT: str = "configs/brush_contact.json"  # brush normal stiffness
FORCE_SEED: int = 5  # noise seed of the wrist force sensor (camera feedback uses 1 to 4)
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
                 pencil_setup: PencilSetup = PencilSetup.plain(), paper_offset: float = 0.0,
                 ink_station: InkStationConfig | None = None, canvas: str = CANVAS) -> None:
        self.root = root
        self.ink_station = ink_station
        self.pencil_setup = pencil_setup
        self.paper_offset = float(paper_offset)
        self.layout = WorkcellLayout.load(root / LAYOUT)
        self.pen = PenConfig.load(root / PEN)
        self.brush = brush
        self.pencil = pencil
        self.canvas = CanvasConfig.load(root / canvas)
        self.frame = PainterFrame(origin_world=np.asarray(self.layout.right.pos, dtype=float))
        self.factory = SceneFactory(self.layout, self.pen, root / BASE_SCENE)
        self.paper_top = float(self.frame.origin_world[2]) + self.canvas.canvas_map.paper_top_z
        self.paper_centre = self.frame.origin_world[:2] + np.asarray(self.canvas.paper.centre_xy)
        c = self.canvas
        self.physical_canvas = replace(
            c, canvas_map=replace(c.canvas_map, paper_top_z=c.canvas_map.paper_top_z + self.paper_offset),
            paper=replace(c.paper, thickness=c.paper.thickness + self.paper_offset))
        self.physical_paper_top = self.paper_top + self.paper_offset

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
                 command_delay: int, force_loop: ForceLoopSettings | None = None) -> None:
        model = scene.arm_scene.model
        if abs(SUBSTEPS * model.opt.timestep - 1.0 / CONTROL_FREQ) > 1e-12:
            raise ValueError(f"{SUBSTEPS} substeps of {model.opt.timestep} s do not make 1 / {CONTROL_FREQ} s")
        self.scene = scene
        self.renderer = renderer
        self.ink = ink
        sensor = WristForceSensor(model, DRAWING_ARM, ForceSensorConfig.load(cell.root / FORCE_SENSOR), FORCE_SEED,
                                  1.0 / CONTROL_FREQ)
        self.env = UR3DrawingEnv(scene, renderer, ink, SUBSTEPS, cell.layout.home_left, command_delay, sensor,
                                 DrawingRig.tool_contact(cell, scene, ink))
        self.ik = PenIK(scene.arm_scene, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.monitor = LimitMonitor(scene.arm_scene, RigLimits())
        loop = None
        if force_loop is not None:
            if not isinstance(ink, PencilInk):
                raise ValueError("the force loop needs the pencil")
            loop = ForceLoop(force_loop, DrawingRig._pencil(cell).holder_stiffness, sensor,
                             scene.arm_scene.right.pen_tip_site_id, cell.paper_top)
        self.runner = EpisodeRunner(self.env, self.ik, self.monitor, cell.canvas, cell.frame, ink, loop)

    @staticmethod
    def build(cell: Workcell, capacity: int, backend: UR3BackendConfig, tool: str,
              force_loop: ForceLoopSettings | None = None) -> "DrawingRig":
        scene = DrawingRig.tool_scene(cell, capacity, tool)
        renderer = CameraRenderer(scene.arm_scene.model,
                                  {CAM_HIGH: backend.cam_high_size, WRIST_CAMERA: backend.wrist_size})
        return DrawingRig(cell, scene, renderer, DrawingRig.tool_ink(cell, scene, tool), backend.command_delay,
                          force_loop)

    @staticmethod
    def tool_scene(cell: Workcell, capacity: int, tool: str) -> DrawingScene:
        if tool not in TOOLS:
            raise ValueError(f"tool {tool!r}, expected one of {TOOLS}")
        if tool == "pen":
            return cell.factory.drawing_scene(cell.physical_canvas, capacity)
        if tool == "brush":
            return cell.factory.brush_scene(cell.physical_canvas, cell.brush, cell.ink_station)
        return cell.factory.pencil_scene(cell.physical_canvas, DrawingRig._pencil(cell), cell.pencil_setup.stations)

    @staticmethod
    def tool_contact(cell: Workcell, scene: DrawingScene, ink: InkModel) -> ToolContactModel:
        site = scene.arm_scene.right.pen_tip_site_id
        if isinstance(ink, PencilInk):
            return PencilContact(site, cell.physical_paper_top, DrawingRig._pencil(cell), ink)
        if isinstance(ink, BrushInk):
            return BrushContact(site, cell.physical_paper_top, ink, BrushContactConfig.load(cell.root / BRUSH_CONTACT))
        if isinstance(ink, InkPool):
            return ZeroContact()
        raise ValueError(f"ink {type(ink).__name__}: no contact model")

    @staticmethod
    def tool_ink(cell: Workcell, scene: DrawingScene, tool: str) -> InkModel:
        model = scene.arm_scene.model
        if tool == "pen":
            return InkPool(model, scene.ink_geom_ids, cell.physical_canvas, cell.frame)
        if tool == "brush":
            sheet = PaperSheet(model, model.geom(PAPER_GEOM).id, cell.paper_centre)
            return BrushInk(model, scene.paper_texture_id, scene.tuft_geom_id, cell.physical_canvas, cell.frame,
                            cell.brush, sheet)
        if tool != "pencil":
            raise ValueError(f"tool {tool!r}, expected one of {TOOLS}")
        return PencilInk(model, scene.paper_texture_id, scene.pencil_geom_id, scene.arm_scene.right.pen_tip_site_id,
                         scene.slot_geom_ids, cell.physical_canvas, cell.frame, DrawingRig._pencil(cell),
                         cell.pencil_setup)

    @staticmethod
    def _pencil(cell: Workcell) -> PencilConfig:
        if cell.pencil is None:
            raise ValueError("the pencil tool needs a Workcell built with a pencil config")
        return cell.pencil

    def close(self) -> None:
        self.renderer.close()
