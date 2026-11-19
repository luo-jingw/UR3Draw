"""Compose the MuJoCo models of the UR3 drawing simulation from the base scene, the workcell layout and the pen.

- Workcell scene: base scene + workcell (`WorkcellSpecBuilder`), the model `ur3_cloth_sim` builds from the same
  inputs.
- Arm scene: workcell scene + the pen on the drawing arm (`PenSpecBuilder`), with the model ids of both arms and the
  gripper closure that holds the pen. Gravity compensation is the workcell's: `gravcomp` 1 on the arm bodies, none on
  the gripper bodies.
- Drawing scene: arm scene + the paper and the ink-dot pool (`SheetSpecBuilder`), with `gravcomp` 1 on every body of
  both arms, grippers included, as `ur3_cloth_sim/pick_place_sim/sim_scene.py` sets it.

The gripper closure is read from the finger lookup: for each lookup command c (0 = open, 1 = closed) the finger joints
are set to the lookup row and the gap between the two finger pads is measured (`mj_geomDistance` between the pad
collision geoms). The closure whose pad gap equals the pen diameter is interpolated and converted to the
`fingers_actuator` control, c times the actuator's upper control limit.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.scene.arm_index import ArmIndex, build_arm_index
from ur3_draw.scene.pen_spec import PenSpecBuilder
from ur3_draw.scene.sheet_spec import SheetSpecBuilder
from ur3_draw.scene.workcell_layout import WorkcellLayout
from ur3_draw.scene.workcell_spec import WorkcellSpecBuilder

DRAWING_ARM: str = "right"
PAD_GEOMS: tuple[str, str] = ("left_tip_part_001", "right_tip_part_024")  # AG-105 finger pads, class "pad"
PAD_DISTANCE_MAX: float = 0.3  # m, distance cap of mj_geomDistance, above the 0.145 m stroke
ARM_PREFIXES: tuple[str, str] = ("left/", "right/")


@dataclass(frozen=True)
class ArmScene:
    model: mujoco.MjModel
    left: ArmIndex
    right: ArmIndex
    gripper_pen_ctrl: float  # fingers_actuator control whose finger-pad gap equals the pen diameter


@dataclass(frozen=True)
class DrawingScene:
    arm_scene: ArmScene  # the drawing scene's model with the ids of both arms
    ink_geom_ids: np.ndarray  # (capacity,) int, geoms "ink_0" ... "ink_<capacity-1>"
    canvas: CanvasConfig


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
        return self._index(spec.compile())

    def drawing_scene(self, canvas: CanvasConfig, ink_capacity: int) -> DrawingScene:
        if canvas.arm != DRAWING_ARM:
            raise ValueError(f"canvas arm {canvas.arm!r}, the pen is on {DRAWING_ARM!r}")
        spec = self._workcell_spec()
        PenSpecBuilder(DRAWING_ARM, self._pen).apply(spec)
        SheetSpecBuilder(canvas, np.asarray(self._layout.right.pos, dtype=float), ink_capacity).apply(spec)
        for body in spec.bodies:
            if body.name.startswith(ARM_PREFIXES):
                body.gravcomp = 1.0
        model = spec.compile()
        ink = np.array([model.geom(f"ink_{i}").id for i in range(ink_capacity)], dtype=np.int64)
        return DrawingScene(arm_scene=self._index(model), ink_geom_ids=ink, canvas=canvas)

    def _index(self, model: mujoco.MjModel) -> ArmScene:
        right = build_arm_index(model, "right")
        return ArmScene(model=model, left=build_arm_index(model, "left"), right=right,
                        gripper_pen_ctrl=self._pen_ctrl(model, right))

    def _workcell_spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(self._base_scene))
        WorkcellSpecBuilder(self._layout).apply(spec)
        return spec

    def _pen_ctrl(self, model: mujoco.MjModel, arm: ArmIndex) -> float:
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
        closure = float(np.interp(self._pen.diameter, gap[::-1], command[::-1]))
        return closure * float(model.actuator_ctrlrange[arm.gripper_actuator_id, 1])
