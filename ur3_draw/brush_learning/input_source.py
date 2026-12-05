"""Where a plan-residual policy's bristle state and ink come from in the alignment rollout (`TwinRollout`): the world
brush (the one that writes the scored ink), the controller's twin of it, or a reconstruction from the sensors.

`InputSource.reset(world, twin)` is called once both steppers are reset; `read(world, twin, rows, lengths, t)` before
the policy's action at step t returns the state (B, `STATE_DIM`, the `state_vector` layout) and the canvas ink (B, H,
W, float32 in [0, 1]) the observer turns into the policy's input.
- `WorldSource`: the world brush's state and exact ink: the oracle, a privileged reading of the real brush; also the
  input of `SensedPlanObserver`, which takes only the depth from the state (the force) and reads the ink through its
  camera model.
- `TwinSource`: the twin's state and exact ink: the model's prediction, driven by the commanded poses alone.
"""

from typing import Protocol

import torch

from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper


class InputSource(Protocol):
    def reset(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None: ...

    def read(self, world: GpuBrushStepper, twin: GpuBrushStepper, rows: torch.Tensor, lengths: torch.Tensor,
             t: int) -> tuple[torch.Tensor, torch.Tensor]: ...


class WorldSource:
    def reset(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        pass

    def read(self, world: GpuBrushStepper, twin: GpuBrushStepper, rows: torch.Tensor, lengths: torch.Tensor,
             t: int) -> tuple[torch.Tensor, torch.Tensor]:
        return world.state_vector(), world.mask().to(torch.float32)


class TwinSource:
    def reset(self, world: GpuBrushStepper, twin: GpuBrushStepper) -> None:
        pass

    def read(self, world: GpuBrushStepper, twin: GpuBrushStepper, rows: torch.Tensor, lengths: torch.Tensor,
             t: int) -> tuple[torch.Tensor, torch.Tensor]:
        return twin.state_vector(), twin.mask().to(torch.float32)
