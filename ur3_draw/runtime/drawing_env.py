"""Physics stepping and observation of the UR3 drawing scene.

`UR3DrawingEnv` owns the `MjData` of the drawing scene. The right arm draws with the scene's tool (pen or brush); the
left arm holds `left_home` (the teleoperation home); both grippers hold the tool closure (`ArmScene.gripper_pen_ctrl`).

- `reset(q_right)`: right-arm joints at `q_right`, left arm at `left_home`, zero velocities; both grippers' finger
  joints at the pen closure (`left_main_joint` at `gripper_pen_ctrl`, the other finger joints from the model's joint
  equalities on it); the servo controls equal these joints; the command queue holds `command_delay` copies of
  `q_right`; ink cleared (`InkModel.reset`); `mj_forward`; the ink's texture uploaded when the reset returns one.
- `step(q_target_right, leaned)`: the command joins the end of the queue and the queue's oldest entry becomes the
  right arm's six servo controls, so the command of step t takes effect at step t + `command_delay` and the first
  `command_delay` steps keep the reset's setpoints (0: the command itself, at once); then `substeps` physics steps,
  `mj_forward` so that sites, cameras and contacts belong to the post-step state, `InkModel.update` with the post-step
  tool tip and its orientation, then `mj_kinematics` when the ink changed geom poses and
  `CameraRenderer.upload_texture` when it changed a texture, so the next observation shows the ink. The orientation
  given to the ink: with `leaned` False (the default; an episode without a commanded lean) the yaw `tool_yaw` and lean
  0, the vertical-tool reading; with `leaned` True the yaw, lean and lean azimuth of `tool_orientation`.
- `tool_yaw()`: the yaw of the tool-tip site about world z in the current state, atan2 of its y axis's world y and x
  components, in (-pi, pi]: the convention of `PenIK.pen_down_quat` (site y along (cos yaw, sin yaw, 0)).
- `tool_orientation()`: `ToolOrientation.from_rotation` of the tool-tip site in the current state: the twist about
  the tool axis, the lean of the axis from vertical and the lean's azimuth (`ur3_draw/kinematics/tool_orientation.py`).
- `observe()`: both camera images and the drawing arm's pinch site, tool tip (site `<arm>/pen_tip`) and the 14-D joint
  state.
- `command(q_target_right)`: the 14-D command `step` receives (the joint targets as commanded, before the delay).
- `arm_contacts()`: contacts of the right arm's collision geoms with the table top or the left arm's collision geoms in
  the post-step state.
- Wrist force sensor (`force_sensor.py`): `reset` starts the sensor's episode (`WristForceSensor.reset` with the
  count of resets so far) and takes a first reading; every `step` takes one reading after the ink update, of the
  post-step payload and the tool's contact (`ToolContactModel.contact`). `force_sensor` is the sensor, for tares and
  readings; `contact_model` the contact model it reads.

14-D layout of the real dataset: left arm joints (6), left gripper closure, right arm joints (6), right gripper
closure. A gripper closure is a finger-lookup command c (0 = open, 1 = closed): the `fingers_actuator` control divided
by its upper control limit. The lookup's `left_main_joint` column is c times that limit, so the observed closure is the
measured `left_main_joint` angle divided by the limit and the commanded closure is `gripper_pen_ctrl` divided by it.
"""

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.force_sensor import WristForceSensor
from ur3_draw.runtime.ink_model import InkModel
from ur3_draw.runtime.tool_contact import ToolContactModel
from ur3_draw.scene.arm_index import ArmIndex
from ur3_draw.scene.scene_factory import DrawingScene

CAM_HIGH: str = "cam_high"
WRIST_CAMERA: str = "right/wrist_cam"
TABLE_GEOM: str = "table_top"
JOINT_STATE_DIM: int = 14


@dataclass(frozen=True)
class StepObservation:
    cam_high: np.ndarray  # (H, W, 3) uint8, top-down
    wrist: np.ndarray  # (h, w, 3) uint8, top-down
    eef_pos: np.ndarray  # (3,) m, world, right pinch site
    eef_quat_wxyz: np.ndarray  # (4,) world, right pinch site
    pen_tip_world: np.ndarray  # (3,) m
    joint_state: np.ndarray  # (14,) real dataset layout, gripper closures as lookup commands
    ink_count: int


class UR3DrawingEnv:
    def __init__(self, scene: DrawingScene, renderer: CameraRenderer, ink: InkModel, substeps: int,
                 left_home: np.ndarray, command_delay: int, sensor: WristForceSensor,
                 contact: ToolContactModel) -> None:
        """`command_delay`: control steps from a right-arm joint command to its servo setpoint (>= 0)."""
        if command_delay < 0:
            raise ValueError(f"command_delay {command_delay}, expected >= 0")
        arm_scene = scene.arm_scene
        self._model = arm_scene.model
        self._data = mujoco.MjData(self._model)
        self._renderer = renderer
        self._ink = ink
        self._substeps = substeps
        self._command_delay = command_delay
        self._queue: deque[np.ndarray] = deque()
        self._left_home = np.array(left_home, dtype=float)
        self._left = arm_scene.left
        self._right = arm_scene.right
        self._gripper_ctrl = arm_scene.gripper_pen_ctrl
        m = self._model
        self._closure_scale = {arm.gripper_actuator_id: float(m.actuator_ctrlrange[arm.gripper_actuator_id, 1])
                               for arm in (self._left, self._right)}
        self._right_geoms = np.asarray(self._right.geom_ids, dtype=np.int64)
        self._obstacles = np.concatenate([[m.geom(TABLE_GEOM).id], self._left.geom_ids]).astype(np.int64)
        self._quat = np.zeros(4)
        self._sensor = sensor
        self._contact = contact
        self._resets = 0

    def reset(self, q_right: np.ndarray) -> None:
        m, d = self._model, self._data
        mujoco.mj_resetData(m, d)
        d.qpos[self._left.qpos_adr] = self._left_home
        d.qpos[self._right.qpos_adr] = q_right
        d.ctrl[self._left.actuator_ids] = self._left_home
        d.ctrl[self._right.actuator_ids] = q_right
        self._queue = deque(np.array(q_right, dtype=float) for _ in range(self._command_delay))
        for arm in (self._left, self._right):
            self._close_gripper(arm)
            d.ctrl[arm.gripper_actuator_id] = self._gripper_ctrl
        change = self._ink.reset()
        mujoco.mj_forward(m, d)
        if change.texture_id is not None:
            self._renderer.upload_texture(change.texture_id)
        self._sensor.reset(self._resets)
        self._resets += 1
        self._sensor.read(d, self._contact.contact(d))

    def step(self, q_target_right: np.ndarray, leaned: bool = False) -> None:
        """`leaned`: the ink is given the tool's simulated lean (`tool_orientation`), otherwise the vertical-tool
        reading (`tool_yaw`, lean 0)."""
        m, d = self._model, self._data
        self._queue.append(np.array(q_target_right, dtype=float))
        d.ctrl[self._right.actuator_ids] = self._queue.popleft()
        mujoco.mj_step(m, d, nstep=self._substeps)
        mujoco.mj_forward(m, d)
        tip = d.site_xpos[self._right.pen_tip_site_id]
        if leaned:
            pose = self.tool_orientation()
            change = self._ink.update(tip, pose.yaw, pose.lean, pose.lean_azimuth)
        else:
            change = self._ink.update(tip, self.tool_yaw(), 0.0, 0.0)
        if change.kinematics:
            mujoco.mj_kinematics(m, d)
        if change.texture_id is not None:
            self._renderer.upload_texture(change.texture_id)
        self._sensor.read(d, self._contact.contact(d))

    @property
    def force_sensor(self) -> WristForceSensor:
        return self._sensor

    @property
    def contact_model(self) -> ToolContactModel:
        """The tool's contact model the sensor reads (for measuring the sensor against the true contact)."""
        return self._contact

    def tool_yaw(self) -> float:
        """rad about world z, (-pi, pi]: the angle of the tool-tip site's y axis in world xy."""
        y_axis = self._data.site_xmat[self._right.pen_tip_site_id].reshape(3, 3)[:, 1]
        return float(np.arctan2(y_axis[1], y_axis[0]))

    def tool_orientation(self) -> ToolOrientation:
        """The tool-tip site's twist, lean and lean azimuth in the current state (`ToolOrientation.from_rotation`)."""
        return ToolOrientation.from_rotation(self._data.site_xmat[self._right.pen_tip_site_id])

    def command(self, q_target_right: np.ndarray) -> np.ndarray:
        """(14,) the joint targets and gripper commands `step(q_target_right)` receives, real dataset layout."""
        c_left = self._gripper_ctrl / self._closure_scale[self._left.gripper_actuator_id]
        c_right = self._gripper_ctrl / self._closure_scale[self._right.gripper_actuator_id]
        return np.concatenate([self._left_home, [c_left], np.asarray(q_target_right, dtype=float), [c_right]])

    @property
    def data(self) -> mujoco.MjData:
        """The simulation state, for rendering it from another camera; callers do not write it."""
        return self._data

    def observe(self) -> StepObservation:
        d = self._data
        pinch = self._right.pinch_site_id
        mujoco.mju_mat2Quat(self._quat, d.site_xmat[pinch])
        return StepObservation(
            cam_high=self._renderer.render(d, CAM_HIGH),
            wrist=self._renderer.render(d, WRIST_CAMERA),
            eef_pos=d.site_xpos[pinch].copy(),
            eef_quat_wxyz=self._quat.copy(),
            pen_tip_world=d.site_xpos[self._right.pen_tip_site_id].copy(),
            joint_state=np.concatenate([d.qpos[self._left.qpos_adr], [self._closure(self._left)],
                                        d.qpos[self._right.qpos_adr], [self._closure(self._right)]]),
            ink_count=self._ink.count(),
        )

    def arm_contacts(self) -> int:
        d = self._data
        pairs = d.contact.geom[:d.ncon]
        right_first = np.isin(pairs[:, 0], self._right_geoms) & np.isin(pairs[:, 1], self._obstacles)
        right_second = np.isin(pairs[:, 1], self._right_geoms) & np.isin(pairs[:, 0], self._obstacles)
        return int(np.sum(right_first | right_second))

    def _closure(self, arm: ArmIndex) -> float:
        return float(self._data.qpos[arm.gripper_qpos_adr]) / self._closure_scale[arm.gripper_actuator_id]

    def _close_gripper(self, arm: ArmIndex) -> None:
        """Finger joints at the pen closure: the driver joint at `gripper_pen_ctrl`, followers from the equalities."""
        m, d = self._model, self._data
        driver = int(m.actuator_trnid[arm.gripper_actuator_id, 0])
        d.qpos[arm.gripper_qpos_adr] = self._gripper_ctrl
        for e in range(m.neq):
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and int(m.eq_obj2id[e]) == driver:
                coef = m.eq_data[e, :5]
                follower = int(m.jnt_qposadr[m.eq_obj1id[e]])
                d.qpos[follower] = float(np.polyval(coef[::-1], self._gripper_ctrl))
