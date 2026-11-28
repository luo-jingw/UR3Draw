"""Exact one-step values and Jacobians (`StepJacobian`) of recorded transitions, the extra supervision of the world
model fit (`world_model_fit.py`).

`JacobianSet.build(step, data, count, batch, seed)` draws `count` transitions of `TransitionTensors` uniformly and
computes their values and Jacobians `batch` at a time; `save(path)` / `load(path, device)` keep them as an npz:
`states` (N, STATE_DIM), `actions` (N, 6), `outputs` (N, OUTPUT_DIM), `jac` (N, OUTPUT_DIM, INPUT_DIM), `valid`
(N, INK_SUBSTEPS), float32 except `valid` (bool).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.step_jacobian import StepJacobian
from ur3_draw.brush_learning.transition_tensors import TransitionTensors


@dataclass(frozen=True)
class JacobianSet:
    states: torch.Tensor
    actions: torch.Tensor
    outputs: torch.Tensor
    jac: torch.Tensor
    valid: torch.Tensor

    @staticmethod
    def build(step: StepJacobian, data: TransitionTensors, count: int, batch: int, seed: int) -> "JacobianSet":
        g = torch.Generator(device=data.states.device).manual_seed(seed)
        pick = torch.randint(len(data.actions), (count,), generator=g, device=data.states.device)
        parts = []
        for c in range(0, count, batch):
            i = pick[c:c + batch]
            res = step.jacobian(data.states[i], data.actions[i])
            parts.append((res.outputs.float(), res.jac.float(), res.valid))
        return JacobianSet(states=data.states[pick], actions=data.actions[pick],
                           outputs=torch.cat([p[0] for p in parts]), jac=torch.cat([p[1] for p in parts]),
                           valid=torch.cat([p[2] for p in parts]))

    def save(self, path: Path) -> None:
        np.savez(path, **{k: getattr(self, k).cpu().numpy() for k in ("states", "actions", "outputs", "jac", "valid")})

    @staticmethod
    def load(path: Path, device: torch.device) -> "JacobianSet":
        with np.load(path) as z:
            return JacobianSet(**{k: torch.as_tensor(z[k], device=device)
                                  for k in ("states", "actions", "outputs", "jac", "valid")})

    def __len__(self) -> int:
        return len(self.states)
