"""A plan-residual student writing one glyph closed loop on the sheet, observed only by the workcell's sensors.

`SheetStudent(writer, renderer, view, actor, px_per_mm, max_depth_mm, device)`:
- `writer` (`SheetWriter`) runs each commanded row: IK, the scene's servos, the run's video frames;
- `renderer` (`ImageRenderer`) renders the wrist camera at the image size of `view`, the paper texture uploaded
  before each render;
- `view` (`WristView`: the ink calibration, the calibrated paper top) reads the image on canvas cells;
- `actor` (`FoveaActor`): the sensed student, its observation `SensedSettings` with the force reading for the state and
  the wrist camera for the ink.

`write(frame, rows, target)`: the glyph's plan `rows` (T, 6, canvas mm) and `target` (H, W bool canvas raster at
`px_per_mm`), on the paper as `frame` (`GlyphFrame`: the estimated paper pose and the calibrated paper top) places it:
1. transit to the first row, `SETTLE` rows held there, the force sensor tared;
2. per step t:
   - pose: the tool-tip site and its orientation (the joints' forward kinematics) mapped to the canvas row by
     `frame.row`;
   - state vector: entry 0 the world z of the tared force reading; entries 1-5 zero; the depth (clipped to
     [`MIN_DEPTH_MM`, max depth]) and the lean of the pose;
   - context and fovea: the wrist render read by `view` on the windows' cells (`cell_grid`, mapped to world by
     `frame.world_xy`): the ink, the target cropped by `GpuPlanObserver`, the validity;
   - the action is added to the pose (the anchor "actual" of `ArmBrushStepper`) and the row mapped by `frame` is run.
Returns the poses (T, 6) the controller read. Nothing is read from the simulated brush, the ink raster or the true
paper pose; the brush in the scene is the one the student was trained on.
"""

import mujoco
import numpy as np
import torch

from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX, GpuPlanObserver
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.brush_learning.sensed_observation import FORCE, FOVEA_PX_PER_MM, HIDDEN, cell_grid
from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.sheet_writer import SheetWriter
from ur3_draw.runtime.image_renderer import ImageRenderer
from ur3_draw.runtime.drawing_env import WRIST_CAMERA
from ur3_draw.runtime.wrist_view import WristView

SETTLE: int = 10  # rows held at the first row before the tare
MIN_DEPTH_MM: float = -5.0


class SheetStudent:
    def __init__(self, writer: SheetWriter, renderer: ImageRenderer, view: WristView, actor: FoveaActor,
                 px_per_mm: float, max_depth_mm: float, device: torch.device) -> None:
        self.writer = writer
        self.renderer = renderer
        self.view = view
        self.actor = actor
        self.px_per_mm = px_per_mm
        self.max_depth_mm = max_depth_mm
        self.device = device

    def _pose(self, frame: GlyphFrame) -> np.ndarray:
        return frame.row(self.writer.tip(), self.writer.rig.env.tool_orientation())

    def _observe(self, frame: GlyphFrame, obs: GpuPlanObserver,
                 pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """State (1, 9), context (1, 3, P, P), fovea (1, 3, F, F) from the force sensor and the wrist render."""
        rig, dev = self.writer.rig, self.device
        env, data, model = rig.env, rig.env.data, rig.scene.arm_scene.model
        state = torch.zeros(1, 9, dtype=torch.float64, device=dev)
        rotation, _ = env.force_sensor.pose(data)
        state[0, FORCE] = float((rotation @ env.force_sensor.reading().force)[2])
        state[0, HIDDEN] = 0.0
        state[0, 6] = pose[0, 2].clamp(MIN_DEPTH_MM, self.max_depth_mm)
        state[0, 7:9] = pose[0, 4:6]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        self.renderer.upload_texture(rig.scene.paper_texture_id)
        image = self.renderer.render(data, WRIST_CAMERA)
        targets = obs.patches(torch.zeros(1, *obs.targets_full.shape[1:], device=dev), pose)
        out = []
        for (n, res), target in zip(((PATCH_PX, PATCH_PX_PER_MM), (FOVEA_PX, FOVEA_PX_PER_MM)), targets):
            cells = cell_grid(pose, n, res)[0].cpu().numpy()
            patch = self.view.read(image, data, frame.world_xy(cells))
            out.append(torch.stack([torch.as_tensor(patch.ink, dtype=torch.float32, device=dev), target[0, 1],
                                    torch.as_tensor(patch.valid, dtype=torch.float32, device=dev)])[None])
        return state, out[0], out[1]

    def write(self, frame: GlyphFrame, rows: np.ndarray, target: np.ndarray) -> np.ndarray:
        dev = self.device
        obs = GpuPlanObserver(target.shape[0], self.px_per_mm, self.max_depth_mm, dev)
        obs.set_targets(torch.as_tensor(target, device=dev)[None])
        rows_t = torch.as_tensor(rows, device=dev)[None]
        lengths = torch.tensor([len(rows)], device=dev)
        first_tip, first_orientation = frame.tip(rows[0]), frame.orientation(rows[0])
        self.writer.transit(first_tip, first_orientation)
        self.writer.run(np.repeat(first_tip[None], SETTLE, axis=0), [first_orientation] * SETTLE)
        self.writer.rig.env.force_sensor.tare()
        previous = torch.zeros(1, 6, dtype=torch.float64, device=dev)
        poses = [self._pose(frame)]
        for t in range(len(rows) - 1):
            pose = torch.as_tensor(poses[-1], device=dev)[None]
            state, context, fovea = self._observe(frame, obs, pose)
            vector = obs.vector(state, previous, rows_t, lengths, t, pose)
            with torch.no_grad():
                action = self.actor(vector, context, fovea).to(torch.float64)
            command = poses[-1] + action[0].cpu().numpy()
            self.writer.run(frame.tip(command)[None], [frame.orientation(command)])
            previous = action
            poses.append(self._pose(frame))
        return np.array(poses)
