"""Recorded transitions on the GPU for world-model fitting and evaluation, with windows of k consecutive steps.

`TransitionTensors.load(paths, device)` concatenates the shards' per-step arrays: `states` (N, STATE_DIM) the state
before each step, `next_states` (N, STATE_DIM), `actions` (N, 6), `footprints` (N, INK_SUBSTEPS, FOOTPRINT_DIM)
relative to the handle before the step, `valid` (N, INK_SUBSTEPS) bool, and `episode` (N,) and `step` (N,) indices.
`window_starts(k)` lists the steps t whose episode has the steps t ... t + k - 1. `windows(starts, k)` returns (B, k)
step indices.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.transition_shard import TransitionShard


@dataclass(frozen=True)
class TransitionTensors:
    states: torch.Tensor
    next_states: torch.Tensor
    actions: torch.Tensor
    footprints: torch.Tensor
    valid: torch.Tensor
    episode: torch.Tensor
    step: torch.Tensor
    episode_length: torch.Tensor  # (E,)

    @staticmethod
    def load(paths: list[Path], device: torch.device) -> "TransitionTensors":
        states, nexts, actions, fps, valid, ep, st, lengths = [], [], [], [], [], [], [], []
        e0 = 0
        for path in paths:
            for e in TransitionShard.load(path):
                t = len(e.actions)
                states.append(e.states[:-1])
                nexts.append(e.states[1:])
                actions.append(e.actions)
                fps.append(e.footprints)
                valid.append(e.valid)
                ep.append(np.full(t, e0))
                st.append(np.arange(t))
                lengths.append(t)
                e0 += 1

        def put(arrays: list[np.ndarray], dtype: torch.dtype) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(arrays), dtype=dtype, device=device)

        return TransitionTensors(states=put(states, torch.float32), next_states=put(nexts, torch.float32),
                                 actions=put(actions, torch.float32), footprints=put(fps, torch.float32),
                                 valid=put(valid, torch.bool), episode=put(ep, torch.long), step=put(st, torch.long),
                                 episode_length=torch.as_tensor(lengths, dtype=torch.long, device=device))

    def window_starts(self, k: int) -> torch.Tensor:
        remaining = self.episode_length[self.episode] - self.step
        return torch.nonzero(remaining >= k)[:, 0]

    @staticmethod
    def windows(starts: torch.Tensor, k: int) -> torch.Tensor:
        return starts[:, None] + torch.arange(k, device=starts.device)[None, :]
