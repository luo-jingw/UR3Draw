"""One UR3 drawing episode from a pen-tip target sequence in BURGER's painter frame.

Flow of `EpisodeRunner.run(sequence, index, yaw_offset)` for T targets and T yaw offsets (rad):
1. `CanvasMap.to_ur3` -> UR3 painter frame (`arrays/waypoints_painter`) -> `PainterFrame.to_world`
   (`arrays/targets_world`). Orientation target of step t: `PenIK.pen_down_quat(pen_yaw + yaw_offset[t])`, the tool
   vertical and turned about its own axis by the offset from `CanvasConfig.pen_yaw`.
2. `PenIK.solve_from_seeds(targets_world[0])` at the orientation of step 0; `UR3DrawingEnv.reset` at its q.
   The IK warm start, owned here, begins at that solution.
3. For t = 0 ... T-1, BURGER's LIBERO order: `observe()` is row t (the state before step t); `PenIK.solve(targets_world[t],
   quat of step t, warm start)`, whose q becomes the warm start and the right arm's joint target; `step(q)`. After the
   step: arm contacts, and (from the next observation) the tracking error against `targets_world[t]`. One observation
   after the last step gives the error of step T-1 and is not recorded.
4. `LimitMonitor.measure` on the commanded joints (the IK solutions sent to the arm) with the targets as tip positions
   and dt = 1 / `CONTROL_FREQ`: the command the real rig would receive.
5. Ink: `InkModel.coverage` of the pen-down targets, BURGER z < `TOUCH_Z_THRESHOLD` (0.035 m), in world xy (pen:
   BURGER's definition, a dot within 2 * `BRUSH_RADIUS` * s, 8 mm in BURGER; brush: on an inked paper-raster pixel;
   pencil: on a raster pixel holding graphite), and `InkModel.record`, whose non-None fields become the episode
   arrays `ink_dots_xyz`, `press_depth`, `bristle_dir`, `footprint_radius`, `paper_mask`, `yaw` (brush: the tool yaw
   after each step, as given to the ink) and `paper_tone` (pencil: the final darkness raster).

Tracking errors are Euclidean pen-tip distances in metres; the pen-down mean is over the pen-down targets (0 when there
are none, as in BURGER). `ik_nonconverged` counts warm-started solves that do not converge.
"""

from dataclasses import asdict, dataclass

import numpy as np
from burger.data.canonical import Episode
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD

from burger_repro.target_sequence import TargetSequence
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, LimitReport
from ur3_draw.runtime.drawing_env import JOINT_STATE_DIM, StepObservation, UR3DrawingEnv
from ur3_draw.runtime.ink_model import InkModel, InkRecord

CONTROL_FREQ: int = 20  # Hz, BURGER's control frequency


@dataclass(frozen=True)
class EpisodeMetrics:
    tip_error_mean: float  # m, after-step pen-tip error against the step's target
    tip_error_p95: float
    tip_error_max: float
    tip_error_pen_down_mean: float
    ik_nonconverged: int  # warm-started IK solves not converged
    contact_steps: int  # steps whose post-step state has right-arm contacts with the table or the left arm
    limits: LimitReport  # commanded joints, targets as tip positions
    ink_count: int  # InkModel.count: pen dots, brush steps that stamped a footprint, pencil steps that deposited
    ink_coverage: float  # InkModel.coverage of the pen-down targets


class EpisodeRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig,
                 frame: PainterFrame, ink: InkModel) -> None:
        self._env = env
        self._ik = ik
        self._monitor = monitor
        self._canvas = canvas
        self._frame = frame
        self._ink = ink

    def run(self, sequence: TargetSequence, index: int, yaw_offset: np.ndarray) -> tuple[Episode, EpisodeMetrics]:
        """`yaw_offset` (T,) rad: the tool yaw of each step relative to `CanvasConfig.pen_yaw`."""
        env = self._env
        painter = self._canvas.canvas_map.to_ur3(sequence.targets)
        world = self._frame.to_world(painter)
        steps = len(world)
        offsets = np.asarray(yaw_offset, dtype=float)
        if offsets.shape != (steps,):
            raise ValueError(f"yaw offsets of shape {offsets.shape}, expected ({steps},)")
        quats = [PenIK.pen_down_quat(self._canvas.pen_yaw + float(offset)) for offset in offsets]
        first = self._ik.solve_from_seeds(world[0], quats[0])
        env.reset(first.q)
        warm = first.q
        record = EpisodeRecord(steps, env.observe())
        q_cmd = np.zeros((steps, 6))
        actions = np.zeros((steps, JOINT_STATE_DIM))
        nonconverged = 0
        contact_steps = 0
        tip_after = np.zeros((steps, 3))
        for t in range(steps):
            if t > 0:
                observation = env.observe()
                record.add(t, observation)
                tip_after[t - 1] = observation.pen_tip_world
            result = self._ik.solve(world[t], quats[t], warm)
            warm = result.q
            nonconverged += int(not result.converged)
            q_cmd[t] = result.q
            actions[t] = env.command(result.q)
            env.step(result.q)
            contact_steps += int(env.arm_contacts() > 0)
        tip_after[steps - 1] = env.observe().pen_tip_world
        error = np.linalg.norm(tip_after - world, axis=1)
        pen_down = sequence.targets[:, 2] < TOUCH_Z_THRESHOLD
        metrics = EpisodeMetrics(
            tip_error_mean=float(error.mean()),
            tip_error_p95=float(np.percentile(error, 95)),
            tip_error_max=float(error.max()),
            tip_error_pen_down_mean=float(error[pen_down].mean()) if pen_down.any() else 0.0,
            ik_nonconverged=nonconverged,
            contact_steps=contact_steps,
            limits=self._monitor.measure(q_cmd, world, 1.0 / CONTROL_FREQ),
            ink_count=self._ink.count(),
            ink_coverage=self._ink.coverage(world[pen_down, :2]),
        )
        meta = dict(source=asdict(sequence.source), svg_index=int(index), canvas_map=asdict(self._canvas.canvas_map),
                    pen_yaw=float(self._canvas.pen_yaw), **asdict(metrics))
        obs = record.obs(self._frame)
        arrays = dict(targets_world=world, waypoints_painter=painter,
                      burger_targets_painter=np.asarray(sequence.targets, dtype=float),
                      **EpisodeRunner._ink_arrays(self._ink.record()))
        return Episode(obs=obs, actions=actions, meta=meta, arrays=arrays), metrics

    @staticmethod
    def _ink_arrays(ink: InkRecord) -> dict[str, np.ndarray]:
        """The non-None ink record fields under their episode array names."""
        named = (("ink_dots_xyz", ink.dots_xyz), ("press_depth", ink.press_depth), ("bristle_dir", ink.bristle_dir),
                 ("footprint_radius", ink.footprint_radius), ("paper_mask", ink.paper_mask), ("yaw", ink.yaw),
                 ("paper_tone", ink.paper_tone))
        return {name: value for name, value in named if value is not None}


class EpisodeRecord:
    """Observation rows of one episode, preallocated for T steps from the first observation's image sizes."""

    def __init__(self, steps: int, first: StepObservation) -> None:
        self._cam_high = np.zeros((steps, *first.cam_high.shape), dtype=np.uint8)
        self._wrist = np.zeros((steps, *first.wrist.shape), dtype=np.uint8)
        self._eef_pos = np.zeros((steps, 3))
        self._eef_quat = np.zeros((steps, 4))
        self._tip = np.zeros((steps, 3))
        self._joints = np.zeros((steps, JOINT_STATE_DIM))
        self._ink = np.zeros(steps, dtype=np.int32)
        self.add(0, first)

    def add(self, t: int, o: StepObservation) -> None:
        self._cam_high[t] = o.cam_high
        self._wrist[t] = o.wrist
        self._eef_pos[t] = o.eef_pos
        self._eef_quat[t] = o.eef_quat_wxyz
        self._tip[t] = o.pen_tip_world
        self._joints[t] = o.joint_state
        self._ink[t] = o.ink_count

    def obs(self, frame: PainterFrame) -> dict[str, np.ndarray]:
        """Canonical observation keys."""
        return dict(agentview_rgb=self._cam_high, eye_in_hand_rgb=self._wrist, eef_pos=self._eef_pos,
                    eef_quat_wxyz=self._eef_quat, pen_tip_world=self._tip, pen_tip_painter=frame.to_painter(self._tip),
                    ink_count=self._ink, ur3_joint_state=self._joints)
