"""Compose the MuJoCo models of the UR3 drawing simulation from the base scene, the workcell layout and the tools.

- Workcell scene: base scene + workcell (`WorkcellSpecBuilder`), the model `ur3_cloth_sim` builds from the same
  inputs.
- Arm scene: workcell scene + the pen on the drawing arm (`PenSpecBuilder`), with the model ids of both arms and the
  gripper closure that holds the pen. Gravity compensation is the workcell's: `gravcomp` 1 on the arm bodies, none on
  the gripper bodies.
- Drawing scene, one tool on the drawing arm, with `gravcomp` 1 on every body of both arms, grippers included, as
  `ur3_cloth_sim/pick_place_sim/sim_scene.py` sets it:
  - pen tool (`drawing_scene`): workcell + pen + white paper + the ink-dot pool (`SheetSpecBuilder`);
  - brush tool (`brush_scene`): workcell + brush (`BrushSpecBuilder`) + the paper with the ink texture, sized by
    `paper_texture_size` from the `PaperRaster` over the paper at `BrushConfig.paper_px_per_m`; no ink-dot pool;
    with an `InkStationConfig`, the ink station's dish beside the paper;
  - pencil tool (`pencil_scene`): workcell + the pencil as a pen (`PenSpecBuilder` with a `PenConfig` of the
    pencil's `tip_offset`, `diameter`, `length` and `rgba`: geom "<arm>/pen" and site "<arm>/pen_tip") + the paper
    with the texture, sized by `paper_texture_size` from the `GraphiteCanvas` over the paper at
    `PencilConfig.paper_px_per_m`; no ink-dot pool.

The gripper closure is read from the finger lookup: for each lookup command c (0 = open, 1 = closed) the finger joints
are set to the lookup row and the gap between the two finger pads is measured (`mj_geomDistance` between the pad
collision geoms). The closure whose pad gap equals the held diameter (pen diameter, the brush handle diameter in
the brush scene, the pencil diameter in the pencil scene) is interpolated and converted to the `fingers_actuator`
control, c times the actuator's upper control limit.

`DrawingScene` ids that a tool does not have are -1: `paper_texture_id` in the pen scene, `tuft_geom_id` outside the
brush scene, `pencil_geom_id` outside the pencil scene.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.ink_station_config import InkStationConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.station_config import StationLayout
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.scene.arm_index import ArmIndex, build_arm_index
from ur3_draw.scene.brush_spec import BrushSpecBuilder, tuft_geom_name
from ur3_draw.scene.ink_station_spec import InkStationSpecBuilder
from ur3_draw.scene.pen_spec import PenSpecBuilder
from ur3_draw.scene.sheet_spec import PAPER_TEXTURE, SheetSpecBuilder, paper_texture_size
from ur3_draw.scene.station_spec import StationSpecBuilder
from ur3_draw.scene.workcell_layout import WorkcellLayout
from ur3_draw.scene.workcell_spec import WorkcellSpecBuilder

DRAWING_ARM: str = "right"
PAD_GEOMS: tuple[str, str] = ("left_tip_part_001", "right_tip_part_024")  # AG-105 finger pads, class "pad"
PAD_DISTANCE_MAX: float = 0.3  # m, distance cap of mj_geomDistance, above the 0.145 m stroke
ARM_PREFIXES: tuple[str, str] = ("left/", "right/")
PENCIL_GEOM: str = f"{DRAWING_ARM}/pen"  # the cylinder PenSpecBuilder adds on the drawing arm


@dataclass(frozen=True)
class ArmScene:
    model: mujoco.MjModel
    left: ArmIndex
    right: ArmIndex
    gripper_pen_ctrl: float  # fingers_actuator control whose finger-pad gap equals the held tool's diameter


@dataclass(frozen=True)
class DrawingScene:
    arm_scene: ArmScene  # the drawing scene's model with the ids of both arms
    ink_geom_ids: np.ndarray  # (capacity,) int, geoms "ink_0" ... "ink_<capacity-1>"; (0,) for brush and pencil
    canvas: CanvasConfig
    paper_texture_id: int  # texture "paper_ink"; -1 in the pen scene
    tuft_geom_id: int  # geom "<arm>/brush_tuft"; -1 in the pen and pencil scenes
    pencil_geom_id: int  # geom "<arm>/pen" of the pencil scene; -1 in the pen and brush scenes
    slot_geom_ids: tuple[int, ...] = ()  # pencil scene with stations: geoms "station_slot_<i>" in slot order


class SceneFactory:
    def __init__(self, layout: WorkcellLayout, pen: PenConfig, base_scene: Path) -> None:
        self._layout = layout
        self._pen = pen
        self._base_scene = base_scene

    def workcell_scene(self) -> mujoco.MjModel:
        return self._workcell_spec().compile()

    def arm_scene(self) -> ArmScene:
        spec = self._workcell_spec()
        PenSpecBuilder(DRAWING_ARM, self._pen).apply(spec)
        return self._index(spec.compile(), self._pen.diameter)

    def drawing_scene(self, canvas: CanvasConfig, ink_capacity: int) -> DrawingScene:
        """Pen tool."""
        self._check_arm(canvas)
        spec = self._workcell_spec()
        PenSpecBuilder(DRAWING_ARM, self._pen).apply(spec)
        sheet = SheetSpecBuilder(canvas, np.asarray(self._layout.right.pos, dtype=float))
        sheet.add_paper(spec)
        sheet.add_ink_pool(spec, ink_capacity)
        model = self._compile_drawing(spec)
        ink = np.array([model.geom(f"ink_{i}").id for i in range(ink_capacity)], dtype=np.int64)
        return DrawingScene(arm_scene=self._index(model, self._pen.diameter), ink_geom_ids=ink, canvas=canvas,
                            paper_texture_id=-1, tuft_geom_id=-1, pencil_geom_id=-1)

    def brush_scene(self, canvas: CanvasConfig, brush: BrushConfig,
                    station: InkStationConfig | None = None) -> DrawingScene:
        """Brush tool; the paper texture size follows the `PaperRaster` over the paper; with `station`, the ink
        station beside the paper (`InkStationSpecBuilder`)."""
        self._check_arm(canvas)
        spec = self._workcell_spec()
        BrushSpecBuilder(DRAWING_ARM, brush).apply(spec)
        base = np.asarray(self._layout.right.pos, dtype=float)
        raster = PaperRaster(base[:2] + np.asarray(canvas.paper.centre_xy), np.asarray(canvas.paper.size_xy),
                             brush.paper_px_per_m)
        rows, cols = raster.mask().shape
        SheetSpecBuilder(canvas, base).add_textured_paper(spec, paper_texture_size((rows, cols)))
        if station is not None:
            paper_top = float(base[2]) + canvas.canvas_map.paper_top_z
            InkStationSpecBuilder(station, base, paper_top, paper_top - canvas.paper.thickness).apply(spec)
        model = self._compile_drawing(spec)
        return DrawingScene(arm_scene=self._index(model, brush.handle_diameter),
                            ink_geom_ids=np.zeros(0, dtype=np.int64), canvas=canvas,
                            paper_texture_id=model.texture(PAPER_TEXTURE).id,
                            tuft_geom_id=model.geom(tuft_geom_name(DRAWING_ARM)).id, pencil_geom_id=-1)

    def pencil_scene(self, canvas: CanvasConfig, pencil: PencilConfig, stations: StationLayout | None) -> DrawingScene:
        """Pencil tool; the paper texture size follows the `GraphiteCanvas` over the paper; with `stations`, the tray
        and the sharpening area beside the paper (`StationSpecBuilder`)."""
        self._check_arm(canvas)
        spec = self._workcell_spec()
        PenSpecBuilder(DRAWING_ARM, PenConfig(tip_offset=pencil.tip_offset, diameter=pencil.diameter,
                                              length=pencil.length, rgba=pencil.rgba)).apply(spec)
        base = np.asarray(self._layout.right.pos, dtype=float)
        graphite = GraphiteCanvas(base[:2] + np.asarray(canvas.paper.centre_xy), np.asarray(canvas.paper.size_xy),
                                  pencil.paper_px_per_m, pencil)
        SheetSpecBuilder(canvas, base).add_textured_paper(spec, paper_texture_size(graphite.shape))
        slot_names: tuple[str, ...] = ()
        if stations is not None:
            table_top = float(base[2]) + canvas.canvas_map.paper_top_z - canvas.paper.thickness
            slot_names = StationSpecBuilder(stations, base, table_top, pencil).apply(spec)
        model = self._compile_drawing(spec)
        return DrawingScene(arm_scene=self._index(model, pencil.diameter), ink_geom_ids=np.zeros(0, dtype=np.int64),
                            canvas=canvas, paper_texture_id=model.texture(PAPER_TEXTURE).id, tuft_geom_id=-1,
                            pencil_geom_id=model.geom(PENCIL_GEOM).id,
                            slot_geom_ids=tuple(model.geom(name).id for name in slot_names))

    @staticmethod
    def _check_arm(canvas: CanvasConfig) -> None:
        if canvas.arm != DRAWING_ARM:
            raise ValueError(f"canvas arm {canvas.arm!r}, the tool is on {DRAWING_ARM!r}")

    @staticmethod
    def _compile_drawing(spec: mujoco.MjSpec) -> mujoco.MjModel:
        for body in spec.bodies:
            if body.name.startswith(ARM_PREFIXES):
                body.gravcomp = 1.0
        return spec.compile()

    def _index(self, model: mujoco.MjModel, held_diameter: float) -> ArmScene:
        right = build_arm_index(model, "right")
        return ArmScene(model=model, left=build_arm_index(model, "left"), right=right,
                        gripper_pen_ctrl=self._pen_ctrl(model, right, held_diameter))

    def _workcell_spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(self._base_scene))
        WorkcellSpecBuilder(self._layout).apply(spec)
        return spec

    def _pen_ctrl(self, model: mujoco.MjModel, arm: ArmIndex, held_diameter: float) -> float:
        lookup = np.load(self._layout.finger_lookup)
        command = np.asarray(lookup["command"], dtype=float)
        table = np.asarray(lookup["table"], dtype=float)
        finger_adr = [int(model.joint(f"{DRAWING_ARM}/gripper/{name}").qposadr[0]) for name in lookup["names"]]
        pads = [model.geom(f"{DRAWING_ARM}/gripper/{name}").id for name in PAD_GEOMS]
        data = mujoco.MjData(model)
        fromto = np.zeros(6)
        gap = np.zeros(len(command))
        for k, row in enumerate(table):
            data.qpos[finger_adr] = row
            mujoco.mj_kinematics(model, data)
            gap[k] = mujoco.mj_geomDistance(model, data, pads[0], pads[1], PAD_DISTANCE_MAX, fromto)
        if np.any(np.diff(gap) >= 0.0):
            raise ValueError(f"{self._layout.finger_lookup}: finger-pad gap does not decrease with the command")
        closure = float(np.interp(held_diameter, gap[::-1], command[::-1]))
        return closure * float(model.actuator_ctrlrange[arm.gripper_actuator_id, 1])
