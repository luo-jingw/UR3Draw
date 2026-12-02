"""Observation interface of the plan-residual rollouts and training (`GpuPlanRollout`, `PlanScaleTrainer`).

`PlanObserver.observe(state, previous, rows, lengths, t, pose, ink)` -> (vector (B, PLAN_VECTOR_DIM), context
(B, C, PATCH_PX, PATCH_PX), fovea (B, C, FOVEA_PX, FOVEA_PX)) from the stepper's state vector, the previous action,
the padded plan rows, their lengths, the step, the 6-axis pose and the canvas ink (exact or soft); `set_targets` sets
the glyph targets first. `channels` is C. An `ObserverFactory(canvas_px, canvas_px_per_mm, max_depth_mm, device)`
makes one observer per rollout or BPTT batch.

Implementations: `GpuPlanObserver` (`gpu_plan_observation.py`: the simulator's bristle state and exact ink patches,
C = 2) and `SensedPlanObserver` (`sensed_observation.py`: force reading, camera patches and their validity, C = 3).
"""

from typing import Callable, Protocol

import torch


class PlanObserver(Protocol):
    channels: int

    def set_targets(self, targets: torch.Tensor) -> None: ...

    def observe(self, state: torch.Tensor, previous: torch.Tensor, rows: torch.Tensor, lengths: torch.Tensor,
                t: int | torch.Tensor, pose: torch.Tensor,
                ink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


ObserverFactory = Callable[[int, float, float, torch.device], PlanObserver]
