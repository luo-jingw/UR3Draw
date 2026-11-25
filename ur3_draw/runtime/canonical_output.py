"""Canonical HDF5 output of the UR3 drawing generator, written through BURGER's `CanonicalWriter`.

One file holds one language and one tool. Dataset attributes (`DatasetInfo`): backend `ur3_mujoco`, control
frequency `CONTROL_FREQ`, cameras `agentview_rgb` (`cam_high`) and `eye_in_hand_rgb` (`right/wrist_cam`), action
space `ur3_bimanual_joint_position` of dimension 14, and `UR3BackendConfig` as `backend_config`. The tool sets the
robot and the generation record:
- pen: robot `ur3_ag105145_pen`, generation `{}` (the pen is `backend_config.pen`);
- brush: robot `ur3_ag105145_brush`, generation `{"tool": "brush", "brush": <brush record>}`. The brush record
  (`UR3CanonicalOutput.brush_record`, `BrushConfig.record`) holds the `BrushConfig` fields, with the optional
  `dragged` key only when `BrushConfig.dragged` is set and its `lean_footprint` key only when that is set, so a
  kinematic brush is recorded as before the dragged model existed and a dragged brush as before the leaned footprint;
- pencil: robot `ur3_ag105145_pencil`, generation `{"tool": "pencil", "pencil": <PencilConfig fields>}`.
Episodes are stored as `ep_<svg_index>`. `close` completes the file and returns the result of
`validate_file(require_painter=True)`.

The UR3 joints are stored under `obs/ur3_joint_state`, because the canonical contract requires `obs/joint_pos` to be
(T, 7).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from burger.data.canonical import CanonicalWriter, DatasetInfo, Episode, validate_file

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.canvas_config import CanvasConfig
from ur3_draw.config.pen_config import PenConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.runtime.episode_runner import CONTROL_FREQ

BACKEND: str = "ur3_mujoco"
ROBOT: str = "ur3_ag105145_pen"
BRUSH_ROBOT: str = "ur3_ag105145_brush"
BRUSH_TOOL: str = "brush"
PENCIL_ROBOT: str = "ur3_ag105145_pencil"
PENCIL_TOOL: str = "pencil"
CAMERAS: tuple[str, str] = ("agentview_rgb", "eye_in_hand_rgb")
ACTION_TYPE: str = "ur3_bimanual_joint_position"
ACTION_DIM: int = 14
ACTION_DESCRIPTION: str = (
    "joint position targets of both UR3 arms and gripper commands, real dataset layout: left arm joints shoulder_pan "
    ".. wrist_3 (6, rad), left gripper finger-lookup command (0 open, 1 closed), right arm joints (6, rad), right "
    "gripper command; the right arm draws, the left arm holds the teleoperation home")


@dataclass(frozen=True)
class UR3BackendConfig:
    layout_path: str  # workcell layout JSON, relative to the repository root
    layout_sha256: str
    pen: PenConfig
    canvas: CanvasConfig
    mujoco_version: str
    substeps: int  # physics steps per control step
    command_delay: int  # control steps from a right-arm joint command to its servo setpoint (UR3DrawingEnv)
    cam_high_size: tuple[int, int]  # px: height, width
    wrist_size: tuple[int, int]  # px: height, width
    ik_iterations: int
    ik_tol_pos: float  # m
    ik_tol_rot: float  # rad
    ik_damping: float
    ik_max_step: float  # rad


class UR3CanonicalOutput:
    def __init__(self, path: Path, language: str, backend_config: UR3BackendConfig, brush: BrushConfig | None,
                 pencil: PencilConfig | None = None) -> None:
        """`brush`: the brush of a brush-tool file; `pencil`: the pencil of a pencil-tool file; both None for the pen
        tool."""
        if brush is not None and pencil is not None:
            raise ValueError("one tool per canonical file: brush and pencil both given")
        robot = ROBOT
        generation: dict[str, object] = {}
        if brush is not None:
            robot, generation = BRUSH_ROBOT, dict(tool=BRUSH_TOOL, brush=UR3CanonicalOutput.brush_record(brush))
        if pencil is not None:
            robot, generation = PENCIL_ROBOT, dict(tool=PENCIL_TOOL, pencil=asdict(pencil))
        info = DatasetInfo(backend=BACKEND, language=language, control_freq=CONTROL_FREQ, robot=robot,
                           cameras=list(CAMERAS),
                           action_space=dict(type=ACTION_TYPE, dim=ACTION_DIM, description=ACTION_DESCRIPTION),
                           backend_config=asdict(backend_config), generation=generation)
        self._path = path
        self._writer = CanonicalWriter(path, info)

    @staticmethod
    def brush_record(brush: BrushConfig) -> dict[str, object]:
        """The recorded form of a brush, `BrushConfig.record`: the fields without `dragged` when it is None and
        without `dragged.lean_footprint` when that is None (as `BrushConfig.save`)."""
        return brush.record()

    def add(self, episode: Episode) -> None:
        self._writer.add_episode(episode, index=int(episode.meta["svg_index"]))

    def close(self) -> dict[str, int]:
        """num_episodes and total_steps of `validate_file(require_painter=True)`."""
        self._writer.close(complete=True)
        result = validate_file(self._path, require_painter=True)
        return dict(num_episodes=int(result["num_episodes"]), total_steps=int(result["total_steps"]))
