"""A plan-residual policy writing with a world brush that differs from the controller's model of it, the model run
beside it as a twin.

`TwinRollout(world_brush, twin_brush, canvas_mm, device)`: per batch two `GpuBrushStepper`s in lockstep, the world
(`world_brush`: its ink is scored) and the twin (`twin_brush`, the controller's model).
- `run(policy, rows, lengths, targets, observer, source, depth_offset_mm)`: both reset at the plan's first row, the
  world `depth_offset_mm` deeper (a paper top that much higher than the controller assumes). For each step t while
  t + 1 < the glyph's length: the state and ink from `source` (`InputSource`), the observation from `observer`
  (`PlanObserver`) at the twin's pose (the commanded pose: joints and the assumed paper top), the policy's action
  (no noise); the twin moves by the action and the world to the twin's new commanded pose plus the depth offset
  (by the same action when the offset is 0, so that a world equal to the twin writes exactly the twin's ink).
- `replay(rows, lengths, targets, depth_offset_mm)`: open-loop rows written by the world brush.
Returns `TwinRecord`: the IoU of the world's ink and of the twin's ink against the targets, and the commanded rows.

With `world_brush` equal to `twin_brush`, offset 0, `WorldSource` or `TwinSource` and the policy's own observer, `run`
is `GpuPlanRollout.run` without noise (its IoU).
"""

from dataclasses import dataclass

import torch

from ur3_draw.brush_learning.gpu_plan_rollout import GpuPlanPolicy
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.input_source import InputSource
from ur3_draw.brush_learning.plan_observer import PlanObserver
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.config.brush_config import BrushConfig

DEPTH: int = 2


@dataclass(frozen=True)
class TwinRecord:
    iou: torch.Tensor  # (B,) world ink against the targets
    twin_iou: torch.Tensor  # (B,) twin ink against the targets
    commanded: torch.Tensor  # (B, T, 6)


def _iou(mask: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    inter = (mask & targets).flatten(1).sum(-1).to(torch.float64)
    union = (mask | targets).flatten(1).sum(-1).to(torch.float64)
    return inter / union.clamp_min(1.0)


class TwinRollout:
    def __init__(self, world_brush: BrushConfig, twin_brush: BrushConfig, canvas_mm: float,
                 device: torch.device) -> None:
        self.world_brush = world_brush
        self.twin_brush = twin_brush
        self.canvas_mm = canvas_mm
        self.device = device

    def _shift(self, depth_offset_mm: float) -> torch.Tensor:
        shift = torch.zeros(POSE6_DIM, dtype=torch.float64, device=self.device)
        shift[DEPTH] = depth_offset_mm
        return shift

    @torch.no_grad()
    def run(self, policy: GpuPlanPolicy, rows: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor,
            observer: PlanObserver, source: InputSource, depth_offset_mm: float = 0.0) -> TwinRecord:
        b, t_max = rows.shape[0], rows.shape[1]
        dev = self.device
        world = GpuBrushStepper(self.world_brush, self.canvas_mm, b, dev)
        twin = GpuBrushStepper(self.twin_brush, self.canvas_mm, b, dev)
        observer.set_targets(targets)
        rows = rows.to(torch.float64)
        shift = self._shift(depth_offset_mm)
        twin.reset(rows[:, 0])
        world.reset(rows[:, 0] + shift)
        source.reset(world, twin)
        previous = torch.zeros(b, POSE6_DIM, dtype=torch.float64, device=dev)
        commanded = [twin.pose()]
        for t in range(t_max - 1):
            active = (t + 1) < lengths
            if not bool(active.any()):
                commanded.append(twin.pose())
                continue
            pose = twin.pose()
            state, ink = source.read(world, twin, rows, lengths, t)
            vector, context, fovea = observer.observe(state, previous, rows, lengths, t, pose, ink)
            action = policy(vector, context, fovea).to(torch.float64)
            twin.step(action, active)
            if depth_offset_mm == 0.0:
                world.step(action, active)
            else:
                world.step(twin.pose() + shift - world.pose(), active)
            previous = torch.where(active[:, None], action, previous)
            commanded.append(twin.pose())
        return TwinRecord(iou=_iou(world.mask(), targets), twin_iou=_iou(twin.mask(), targets),
                          commanded=torch.stack(commanded, dim=1))

    @torch.no_grad()
    def replay(self, rows: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor,
               depth_offset_mm: float = 0.0) -> torch.Tensor:
        world = GpuBrushStepper(self.world_brush, self.canvas_mm, rows.shape[0], self.device)
        return world.replay_iou(rows.to(torch.float64) + self._shift(depth_offset_mm), lengths, targets)
