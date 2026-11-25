"""Behaviour cloning of the stroke actor on hindsight programs: the observations of each random program replayed in
the brush stepper from its own start (`ProgramController`) are paired with the program's actions.

`BehaviourCloningData`: `vectors` (N, VECTOR_DIM) float32, `patches` (N, 2, PATCH_PX, PATCH_PX) uint8 (value * 255),
`actions` (N, 3); `save` / `load` as one `.npz`. `BehaviourCloningTrainer` fits the actor by mean squared error of
the action divided by `ACTION_LIMIT`, on the GPU, and reports the held-out loss.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ur3_draw.brush_learning.stroke_policy import ACTION_LIMIT, StrokeActor


@dataclass(frozen=True)
class BehaviourCloningData:
    vectors: np.ndarray
    patches: np.ndarray
    actions: np.ndarray

    def save(self, path: Path) -> None:
        np.savez(path, vectors=self.vectors, patches=self.patches, actions=self.actions)

    @staticmethod
    def load(path: Path) -> "BehaviourCloningData":
        with np.load(path) as z:
            return BehaviourCloningData(vectors=z["vectors"], patches=z["patches"], actions=z["actions"])

    @staticmethod
    def concat(parts: list["BehaviourCloningData"]) -> "BehaviourCloningData":
        return BehaviourCloningData(vectors=np.concatenate([p.vectors for p in parts]),
                                    patches=np.concatenate([p.patches for p in parts]),
                                    actions=np.concatenate([p.actions for p in parts]))


@dataclass(frozen=True)
class BehaviourCloningSettings:
    iterations: int = 20000
    batch: int = 512
    lr: float = 3e-4
    seed: int = 0


class BehaviourCloningTrainer:
    def __init__(self, actor: StrokeActor, train: BehaviourCloningData, test: BehaviourCloningData,
                 settings: BehaviourCloningSettings, device: torch.device) -> None:
        self.actor = actor
        self.settings = settings
        self.device = device
        self.train = self._put(train)
        self.test = self._put(test)
        self.limit = torch.tensor(ACTION_LIMIT, device=device)
        self.opt = torch.optim.Adam(actor.parameters(), lr=settings.lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, settings.iterations)
        self.g = torch.Generator(device=device).manual_seed(settings.seed)

    def _put(self, data: BehaviourCloningData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.as_tensor(data.vectors, device=self.device), torch.as_tensor(data.patches, device=self.device),
                torch.as_tensor(data.actions, dtype=torch.float32, device=self.device))

    def _loss(self, part: tuple[torch.Tensor, torch.Tensor, torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        v, p, a = part
        pred = self.actor(v[idx], p[idx].float() / 255.0)
        return (((pred - a[idx]) / self.limit) ** 2).mean()

    def fit(self, log_every: int = 1000) -> list[dict[str, float]]:
        log = []
        n = len(self.train[0])
        start = time.time()
        for it in range(self.settings.iterations):
            idx = torch.randint(n, (self.settings.batch,), generator=self.g, device=self.device)
            loss = self._loss(self.train, idx)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.sched.step()
            if it % log_every == 0 or it == self.settings.iterations - 1:
                row = {"iteration": it, "seconds": time.time() - start, "train_loss": float(loss.detach()),
                       "test_loss": self.test_loss()}
                log.append(row)
                print(row, flush=True)
        return log

    @torch.no_grad()
    def test_loss(self) -> float:
        n = len(self.test[0])
        total = 0.0
        for c0 in range(0, n, 4096):
            idx = torch.arange(c0, min(n, c0 + 4096), device=self.device)
            total += float(self._loss(self.test, idx)) * len(idx)
        return total / max(n, 1)
