"""One UR3 drawing episode from a pen-tip target sequence in BURGER's painter frame, run at once or in segments.

`SegmentRunner(env, ik, monitor, canvas, frame, ink, capacity, force_loop)` runs an episode in segments: `run(targets,
yaw_offset, lean, lean_azimuth, press_force)` executes the next segment's targets (BURGER painter frame, (n, 3)), yaw
offsets ((n,) rad) and tool leans and lean azimuths ((n,) rad each, zeros when None) on the state the previous segment
left, so a caller can look at the scene between segments (and add rows of its own, e.g. moves that clear a camera's
view); `rows()` is the number of rows run so far; `finish(source, index)` takes the observation after the last step and
returns the episode of all rows and its metrics. The observation rows are kept in buffers of `capacity` rows that double
when full. Running the rows in one segment or split into several gives the same episode, row for row.
`EpisodeRunner.run(sequence, index, yaw_offset, lean, lean_azimuth, press_force)` is one segment of all T targets
(capacity T).

With a `ForceLoop` (`force_loop.py`; None by default) each row near the paper has its IK target moved down by the loop's
depth offset (`ForceLoop.commanded_z`) and after the step the loop reads the wrist sensor with the row's planned normal
force (`press_force`, (n,) N, required with a loop) and its planned height above the paper top (`ForceLoop.after_step`).
The recorded targets (`targets_world`, `waypoints_painter`) stay the planned ones; the loop resets with the episode.

The episode is leaned from the first segment that has a row with a non-zero lean on: from its first row the
environment gives the ink the tool's simulated lean (`UR3DrawingEnv.step(q, leaned=True)`), and `finish` adds the lean
arrays. An episode without a commanded lean is run, and recorded, as before leans existed.

Flow over the T rows of all segments (T yaw offsets, T leans and lean azimuths):
1. `CanvasMap.to_ur3` -> UR3 painter frame (`arrays/waypoints_painter`) -> `PainterFrame.to_world`
   (`arrays/targets_world`). Orientation target of step t: `ToolOrientation(pen_yaw + yaw_offset[t], lean[t],
   lean_azimuth[t]).quat()` (`ur3_draw/kinematics/tool_orientation.py`), the tool turned about its own axis by the
   offset from `CanvasConfig.pen_yaw` and its top leaned by lean[t] towards the painter-xy azimuth lean_azimuth[t];
   with lean 0 it is `PenIK.pen_down_quat(pen_yaw + yaw_offset[t])`, the vertical tool.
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
6. Leaned episodes only: `lean_planned`, `lean_azimuth_planned` (T,) rad, the commanded rows; `lean`, `lean_azimuth`
   (T,) rad, the lean given to the ink after each step: the tool's simulated lean and azimuth
   (`UR3DrawingEnv.tool_orientation`) from the first leaned segment on, 0 on the rows of earlier segments.

Tracking errors are Euclidean pen-tip distances in metres; the pen-down mean is over the pen-down targets (0 when there
are none, as in BURGER). `ik_nonconverged` counts warm-started solves that do not converge.
"""

from dataclasses import asdict, dataclass

import numpy as np
from burger.data.canonical import Episode
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD

from burger_repro.target_sequence import TargetSequence, TargetSource
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.runtime.force_loop import ForceLoop
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.rig_limits import LimitMonitor, LimitReport
from ur3_draw.kinematics.tool_orientation import ToolOrientation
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


class SegmentRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig,
                 frame: PainterFrame, ink: InkModel, capacity: int, force_loop: ForceLoop | None = None) -> None:
        self._env = env
        self._loop = force_loop
        self._ik = ik
        self._monitor = monitor
        self._canvas = canvas
        self._frame = frame
        self._ink = ink
        self._capacity = capacity
        self._record: EpisodeRecord | None = None
        self._warm = np.zeros(6)
        self._burger: list[np.ndarray] = []
        self._painter: list[np.ndarray] = []
        self._world: list[np.ndarray] = []
        self._q_cmd: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._tip_after: list[np.ndarray] = []
        self._nonconverged = 0
        self._contact_steps = 0
        self._leaned = False
        self._lean: list[np.ndarray] = []
        self._lean_azimuth: list[np.ndarray] = []
        self._given_lean: list[float] = []  # tool lean given to the ink after each step
        self._given_azimuth: list[float] = []

    def rows(self) -> int:
        return len(self._q_cmd)

    def run(self, targets: np.ndarray, yaw_offset: np.ndarray, lean: np.ndarray | None = None,
            lean_azimuth: np.ndarray | None = None, press_force: np.ndarray | None = None) -> None:
        """Runs the next segment: `targets` (n, 3) in BURGER's painter frame, `yaw_offset` (n,) rad, `lean` (n,) rad
        from vertical in [0, pi / 2) and `lean_azimuth` (n,) rad (`ToolOrientation`), zeros when None; `press_force`
        (n,) N, the planned normal force of each row, read by the force loop (required with one)."""
        env = self._env
        burger = np.asarray(targets, dtype=float)
        painter = self._canvas.canvas_map.to_ur3(burger)
        world = self._frame.to_world(painter)
        offsets = np.asarray(yaw_offset, dtype=float)
        if offsets.shape != (len(world),):
            raise ValueError(f"yaw offsets of shape {offsets.shape}, expected ({len(world)},)")
        leans = self._row_angles(lean, len(world), "lean")
        azimuths = self._row_angles(lean_azimuth, len(world), "lean azimuth")
        orientations = [ToolOrientation(self._canvas.pen_yaw + float(offset), float(b), float(a))
                        for offset, b, a in zip(offsets, leans, azimuths)]
        quats = [orientation.quat() for orientation in orientations]
        self._leaned = self._leaned or bool(np.any(leans > 0.0))
        forces = None
        if self._loop is not None:
            if press_force is None or np.shape(press_force) != (len(world),):
                raise ValueError(f"press force {None if press_force is None else np.shape(press_force)}, expected "
                                 f"({len(world)},) with a force loop")
            forces = np.asarray(press_force, dtype=float)
        if self._record is None:
            first = self._ik.solve_from_seeds(world[0], quats[0])
            env.reset(first.q)
            self._warm = first.q
            self._record = EpisodeRecord(self._capacity, env.observe())
            if self._loop is not None:
                self._loop.reset()
        for i in range(len(world)):
            t = self.rows()
            if t > 0:
                observation = env.observe()
                self._record.add(t, observation)
                self._tip_after.append(observation.pen_tip_world)
            target = world[i]
            height = float(painter[i, 2]) - self._canvas.canvas_map.paper_top_z
            if self._loop is not None:
                z = self._loop.commanded_z(float(world[i, 2]), float(forces[i]), height)
                target = np.array([world[i, 0], world[i, 1], z])
            result = self._ik.solve(target, quats[i], self._warm)
            self._warm = result.q
            self._nonconverged += int(not result.converged)
            self._q_cmd.append(result.q)
            self._actions.append(env.command(result.q))
            env.step(result.q, self._leaned)
            if self._loop is not None:
                self._loop.after_step(env.data, float(forces[i]), height)
            self._contact_steps += int(env.arm_contacts() > 0)
            given = env.tool_orientation() if self._leaned else ToolOrientation(0.0, 0.0, 0.0)
            self._given_lean.append(given.lean)
            self._given_azimuth.append(given.lean_azimuth)
        self._burger.append(burger)
        self._painter.append(painter)
        self._world.append(world)
        self._lean.append(leans)
        self._lean_azimuth.append(azimuths)

    @staticmethod
    def _row_angles(angles: np.ndarray | None, n: int, name: str) -> np.ndarray:
        """(n,) float rad, zeros when None; `ToolOrientation` checks the values."""
        if angles is None:
            return np.zeros(n)
        values = np.asarray(angles, dtype=float)
        if values.shape != (n,):
            raise ValueError(f"{name} of shape {values.shape}, expected ({n},)")
        return values

    def finish(self, source: TargetSource, index: int) -> tuple[Episode, EpisodeMetrics]:
        """The episode of all rows run and its metrics; the last observation gives the error of the last step."""
        if self._record is None:
            raise ValueError("no segment has run")
        self._tip_after.append(self._env.observe().pen_tip_world)
        burger = np.concatenate(self._burger)
        painter = np.concatenate(self._painter)
        world = np.concatenate(self._world)
        q_cmd = np.array(self._q_cmd)
        tip_after = np.array(self._tip_after)
        error = np.linalg.norm(tip_after - world, axis=1)
        pen_down = burger[:, 2] < TOUCH_Z_THRESHOLD
        metrics = EpisodeMetrics(
            tip_error_mean=float(error.mean()),
            tip_error_p95=float(np.percentile(error, 95)),
            tip_error_max=float(error.max()),
            tip_error_pen_down_mean=float(error[pen_down].mean()) if pen_down.any() else 0.0,
            ik_nonconverged=self._nonconverged,
            contact_steps=self._contact_steps,
            limits=self._monitor.measure(q_cmd, world, 1.0 / CONTROL_FREQ),
            ink_count=self._ink.count(),
            ink_coverage=self._ink.coverage(world[pen_down, :2]),
        )
        meta = dict(source=asdict(source), svg_index=int(index), canvas_map=asdict(self._canvas.canvas_map),
                    pen_yaw=float(self._canvas.pen_yaw), **asdict(metrics))
        obs = self._record.obs(self._frame)
        arrays = dict(targets_world=world, waypoints_painter=painter, burger_targets_painter=burger,
                      **EpisodeRunner._ink_arrays(self._ink.record()))
        if self._leaned:
            arrays.update(lean_planned=np.concatenate(self._lean),
                          lean_azimuth_planned=np.concatenate(self._lean_azimuth),
                          lean=np.array(self._given_lean), lean_azimuth=np.array(self._given_azimuth))
        return Episode(obs=obs, actions=np.array(self._actions), meta=meta, arrays=arrays), metrics


class EpisodeRunner:
    def __init__(self, env: UR3DrawingEnv, ik: PenIK, monitor: LimitMonitor, canvas: CanvasConfig,
                 frame: PainterFrame, ink: InkModel, force_loop: ForceLoop | None = None) -> None:
        self._env = env
        self._ik = ik
        self._monitor = monitor
        self._canvas = canvas
        self._frame = frame
        self._ink = ink
        self.force_loop = force_loop

    def run(self, sequence: TargetSequence, index: int, yaw_offset: np.ndarray, lean: np.ndarray | None = None,
            lean_azimuth: np.ndarray | None = None,
            press_force: np.ndarray | None = None) -> tuple[Episode, EpisodeMetrics]:
        """`yaw_offset` (T,) rad: the tool yaw of each step relative to `CanvasConfig.pen_yaw`; `lean` and
        `lean_azimuth` (T,) rad: the tool's lean from vertical and its azimuth per step (`ToolOrientation`), zeros
        when None."""
        runner = self.segments(len(sequence.targets))
        runner.run(sequence.targets, yaw_offset, lean, lean_azimuth, press_force)
        return runner.finish(sequence.source, index)

    def segments(self, capacity: int) -> SegmentRunner:
        """A segment runner on this runner's environment, IK, monitor, canvas, frame, ink and force loop."""
        return SegmentRunner(self._env, self._ik, self._monitor, self._canvas, self._frame, self._ink, capacity,
                             self.force_loop)

    @staticmethod
    def _ink_arrays(ink: InkRecord) -> dict[str, np.ndarray]:
        """The non-None ink record fields under their episode array names."""
        named = (("ink_dots_xyz", ink.dots_xyz), ("press_depth", ink.press_depth), ("bristle_dir", ink.bristle_dir),
                 ("footprint_radius", ink.footprint_radius), ("paper_mask", ink.paper_mask), ("yaw", ink.yaw),
                 ("paper_tone", ink.paper_tone))
        return {name: value for name, value in named if value is not None}


class EpisodeRecord:
    """Observation rows of one episode in buffers of `capacity` rows (from the first observation's image sizes) that
    double when a row beyond them is added."""

    def __init__(self, capacity: int, first: StepObservation) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._cam_high = np.zeros((capacity, *first.cam_high.shape), dtype=np.uint8)
        self._wrist = np.zeros((capacity, *first.wrist.shape), dtype=np.uint8)
        self._eef_pos = np.zeros((capacity, 3))
        self._eef_quat = np.zeros((capacity, 4))
        self._tip = np.zeros((capacity, 3))
        self._joints = np.zeros((capacity, JOINT_STATE_DIM))
        self._ink = np.zeros(capacity, dtype=np.int32)
        self._rows = 0
        self.add(0, first)

    def add(self, t: int, o: StepObservation) -> None:
        if t >= len(self._tip):
            self._grow(max(t + 1, 2 * len(self._tip)))
        self._rows = max(self._rows, t + 1)
        self._cam_high[t] = o.cam_high
        self._wrist[t] = o.wrist
        self._eef_pos[t] = o.eef_pos
        self._eef_quat[t] = o.eef_quat_wxyz
        self._tip[t] = o.pen_tip_world
        self._joints[t] = o.joint_state
        self._ink[t] = o.ink_count

    def obs(self, frame: PainterFrame) -> dict[str, np.ndarray]:
        """Canonical observation keys, the rows added so far."""
        n = self._rows
        return dict(agentview_rgb=self._cam_high[:n], eye_in_hand_rgb=self._wrist[:n], eef_pos=self._eef_pos[:n],
                    eef_quat_wxyz=self._eef_quat[:n], pen_tip_world=self._tip[:n],
                    pen_tip_painter=frame.to_painter(self._tip[:n]), ink_count=self._ink[:n],
                    ur3_joint_state=self._joints[:n])

    def _grow(self, capacity: int) -> None:
        def grown(a: np.ndarray) -> np.ndarray:
            out = np.zeros((capacity, *a.shape[1:]), dtype=a.dtype)
            out[:len(a)] = a
            return out
        self._cam_high, self._wrist = grown(self._cam_high), grown(self._wrist)
        self._eef_pos, self._eef_quat, self._tip = grown(self._eef_pos), grown(self._eef_quat), grown(self._tip)
        self._joints, self._ink = grown(self._joints), grown(self._ink)
