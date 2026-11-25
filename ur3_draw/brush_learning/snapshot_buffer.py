"""Start states of imagined rollouts: snapshots of real rollouts in the brush stepper (Dyna), kept on the GPU.

A snapshot holds, before a control step: the stepper's state vector, the commanded pose, the previous action, the
progress s, the ink and the target as padded patch-resolution grids (`CanvasGrid`, uint8 = value * 255), the
reward weight of each cell (float16: +1 on the stroke's target, 0 on the rest of the glyph's target, -overdraw
outside the glyph, from the pooled fractions: T_stroke - overdraw * (1 - T_glyph)), the stroke target's area (patch
cells, sum of values), the stroke's target width (`stroke_width_mm`) and the task's reference padded to
`MAX_REFERENCE` points with its arc lengths. `SnapshotObserver` takes a snapshot at chosen steps of a rollout (`RolloutObserver`). The buffer is
first-in first-out with `capacity` entries.
"""

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import STATE_DIM
from ur3_draw.brush_learning.stroke_stepper import StrokeStepper
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.policy_observation import pooled
from ur3_draw.brush_learning.stroke_task import ProgressTracker, StrokeTask, stroke_width_mm

MAX_REFERENCE: int = 320


class SnapshotBuffer:
    def __init__(self, capacity: int, grid: CanvasGrid) -> None:
        dev = grid.device
        n = grid.side * grid.side
        self.capacity = capacity
        self.grid = grid
        self.state = torch.zeros(capacity, STATE_DIM, device=dev)
        self.pose = torch.zeros(capacity, 3, device=dev)
        self.previous = torch.zeros(capacity, 3, device=dev)
        self.progress = torch.zeros(capacity, device=dev)
        self.ink = torch.zeros(capacity, n, dtype=torch.uint8, device=dev)
        self.target = torch.zeros(capacity, n, dtype=torch.uint8, device=dev)
        self.weight = torch.zeros(capacity, n, dtype=torch.float16, device=dev)
        self.area = torch.ones(capacity, device=dev)
        self.width = torch.ones(capacity, device=dev)
        self.reference = torch.zeros(capacity, MAX_REFERENCE, 2, device=dev)
        self.arc = torch.zeros(capacity, MAX_REFERENCE, device=dev)
        self.size = 0
        self.head = 0

    def add(self, state: np.ndarray, pose: np.ndarray, previous: np.ndarray, progress: float, ink: np.ndarray,
            target: np.ndarray, weight: np.ndarray, width: float, reference: np.ndarray, arc: np.ndarray) -> None:
        i = self.head
        dev = self.grid.device
        self.state[i] = torch.as_tensor(state, dtype=torch.float32, device=dev)
        self.pose[i] = torch.as_tensor(pose, dtype=torch.float32, device=dev)
        self.previous[i] = torch.as_tensor(previous, dtype=torch.float32, device=dev)
        self.progress[i] = float(progress)
        self.ink[i] = torch.as_tensor(np.round(ink * 255.0).astype(np.uint8).reshape(-1), device=dev)
        self.target[i] = torch.as_tensor(np.round(target * 255.0).astype(np.uint8).reshape(-1), device=dev)
        self.weight[i] = torch.as_tensor(weight.reshape(-1), dtype=torch.float16, device=dev)
        self.area[i] = max(float(target.sum()), 1.0)
        self.width[i] = float(width)
        m = min(len(reference), MAX_REFERENCE)
        ref = np.repeat(reference[m - 1:m], MAX_REFERENCE, axis=0)
        ref[:m] = reference[:m]
        arcs = np.full(MAX_REFERENCE, arc[m - 1])
        arcs[:m] = arc[:m]
        self.reference[i] = torch.as_tensor(ref, dtype=torch.float32, device=dev)
        self.arc[i] = torch.as_tensor(arcs, dtype=torch.float32, device=dev)
        self.head = (self.head + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count: int, generator: torch.Generator) -> torch.Tensor:
        return torch.randint(self.size, (count,), generator=generator, device=self.grid.device)


class SnapshotObserver:
    def __init__(self, buffer: SnapshotBuffer, task: StrokeTask, glyph_target: np.ndarray, overdraw: float,
                 steps: set[int]) -> None:
        self.buffer = buffer
        self.steps = steps
        self.task = task
        self.glyph_target = glyph_target
        self.overdraw = overdraw
        self.target: np.ndarray | None = None
        self.weight: np.ndarray | None = None
        self.width = 0.0

    def before_step(self, step: int, stepper: StrokeStepper, tracker: ProgressTracker,
                    previous_action: np.ndarray) -> None:
        if step not in self.steps:
            return
        if self.target is None or self.weight is None:
            canvas = self.task.target_canvas(stepper.mask().shape)
            self.target = self.buffer.grid.pad(pooled(canvas, stepper.px_per_mm))
            glyph = self.buffer.grid.pad(pooled(self.glyph_target, stepper.px_per_mm))
            self.weight = self.target - self.overdraw * (1.0 - glyph)
            self.width = stroke_width_mm(self.task, stepper.px_per_mm)
        ink = self.buffer.grid.pad(pooled(stepper.mask() > 0, stepper.px_per_mm))
        self.buffer.add(stepper.state_vector(), stepper.pose(), previous_action, tracker.s, ink, self.target,
                        self.weight, self.width, tracker.reference, tracker.arc)
