"""Start states of imagined plan rollouts: snapshots of real plan rollouts (Dyna), on the GPU.

A snapshot holds, before row t's step: the stepper's state vector, the 6-axis pose, the previous 6-axis action, the
row index t, the glyph's index in the `PlanPool`, and the ink as a padded patch-resolution grid (`CanvasGrid`, uint8 =
value * 255). `PlanSnapshotObserver` takes snapshots at chosen rows of a rollout (`PlanRolloutObserver`). First in,
first out, `capacity` entries.
"""

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.policy_observation import pooled
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.stroke_stepper import StrokeStepper


class PlanSnapshotBuffer:
    def __init__(self, capacity: int, grid: CanvasGrid) -> None:
        dev = grid.device
        self.capacity = capacity
        self.grid = grid
        self.state = torch.zeros(capacity, STATE_DIM, device=dev)
        self.pose = torch.zeros(capacity, POSE6_DIM, device=dev)
        self.previous = torch.zeros(capacity, POSE6_DIM, device=dev)
        self.row = torch.zeros(capacity, dtype=torch.long, device=dev)
        self.glyph = torch.zeros(capacity, dtype=torch.long, device=dev)
        self.ink = torch.zeros(capacity, grid.side * grid.side, dtype=torch.uint8, device=dev)
        self.size = 0
        self.head = 0

    def add(self, state: np.ndarray, pose: np.ndarray, previous: np.ndarray, row: int, glyph: int,
            ink: np.ndarray) -> None:
        i = self.head
        dev = self.grid.device
        self.state[i] = torch.as_tensor(state, dtype=torch.float32, device=dev)
        self.pose[i] = torch.as_tensor(pose, dtype=torch.float32, device=dev)
        self.previous[i] = torch.as_tensor(previous, dtype=torch.float32, device=dev)
        self.row[i] = int(row)
        self.glyph[i] = int(glyph)
        self.ink[i] = torch.as_tensor(np.round(ink * 255.0).astype(np.uint8).reshape(-1), device=dev)
        self.head = (self.head + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count: int, generator: torch.Generator) -> torch.Tensor:
        return torch.randint(self.size, (count,), generator=generator, device=self.grid.device)


class PlanSnapshotObserver:
    def __init__(self, buffer: PlanSnapshotBuffer, glyph: int, rows: set[int]) -> None:
        self.buffer = buffer
        self.glyph = glyph
        self.rows = rows

    def before_step(self, step: int, stepper: StrokeStepper, previous_action: np.ndarray) -> None:
        if step not in self.rows:
            return
        ink = self.buffer.grid.pad(pooled(stepper.mask() > 0, stepper.px_per_mm))
        self.buffer.add(stepper.state_vector(), stepper.pose(), previous_action, step, self.glyph, ink)
