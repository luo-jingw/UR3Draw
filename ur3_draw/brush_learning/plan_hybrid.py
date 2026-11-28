"""Scheme C's per-step residual trained by three signals at once: teacher labels, the world-model gradient and PPO.

Per iteration (`HybridTrainer.step`), one optimiser on the actor:
- labels: MSE between tanh(head) and the label of a minibatch of the supervised data (`TeacherArrays`: teacher
  rows replayed, `teacher_dataset.py`; DAgger rounds add the actor's own visited states labelled by the teachers),
  times `bc_weight`;
- world model (SuperMimic): the negative 16-row imagined return of a batch of Dyna snapshots (`PlanBpttTrainer.imagine`)
  times `bptt_weight`; the snapshots are refreshed by the actor's own rollouts every `collect_every` iterations.
Every `ppo_every` iterations (0: never) one PPO update in the true batched stepper (`PlanPpoTrainer.update`, its own
optimiser on the same actor and its exploration std); every `dagger_every` iterations (0: never) the actor writes
`dagger_glyphs` teacher glyphs and their visited states enter the supervised data with the teachers' labels
(`PlanDistiller.collect` with beta 0). Every `eval_every` iterations the deterministic actor writes the validation
glyphs in a stepper and the best actor is kept.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.plan_bptt import PlanBpttTrainer
from ur3_draw.brush_learning.plan_distill import PlanDistiller
from ur3_draw.brush_learning.plan_ppo import PlanPpoTrainer
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.teacher_dataset import TeacherArrays


@dataclass(frozen=True)
class HybridSettings:
    iterations: int = 6000
    lr: float = 1e-4
    bc_batch: int = 512
    bc_weight: float = 1.0
    bptt_weight: float = 0.0
    collect_every: int = 50
    collect_glyphs: int = 4
    ppo_every: int = 0
    dagger_every: int = 0
    dagger_glyphs: int = 32
    eval_every: int = 250
    seed: int = 0


class HybridTrainer:
    def __init__(self, actor: StrokeActor, data: TeacherArrays, val_glyphs: list[PlannedGlyph],
                 rollout: PlanRollout, settings: HybridSettings, device: torch.device,
                 bptt: PlanBpttTrainer | None = None, ppo: PlanPpoTrainer | None = None,
                 dagger: PlanDistiller | None = None) -> None:
        self.actor = actor
        self.s = settings
        self.device = device
        self.vec = torch.as_tensor(data.vector, device=device)
        self.pat = torch.as_tensor(data.patches, device=device)
        self.lab = torch.as_tensor(data.label, device=device)
        self.val_glyphs = val_glyphs
        self.rollout = rollout
        self.bptt = bptt
        self.ppo = ppo
        self.dagger = dagger
        self.opt = torch.optim.Adam(actor.parameters(), lr=settings.lr)
        self.g = torch.Generator(device=device).manual_seed(settings.seed)
        self.best_iou = -1.0
        self.best_actor = copy.deepcopy(actor.state_dict())

    def _bc_loss(self) -> torch.Tensor:
        idx = torch.randint(len(self.lab), (self.s.bc_batch,), generator=self.g, device=self.device)
        pred = torch.tanh(self.actor.head(self.vec[idx], self.pat[idx].float() / 255.0))
        return ((pred - self.lab[idx]) ** 2).mean()

    def _bptt_loss(self) -> torch.Tensor:
        b = self.bptt
        assert b is not None
        rewards = b.imagine(b.buffer.sample(b.s.batch, b.g))
        disc = b.s.gamma ** torch.arange(b.s.horizon, device=self.device, dtype=rewards.dtype)
        return -(disc[:, None] * rewards).sum(0).mean() / b.s.horizon

    def _add_dagger(self) -> int:
        d = self.dagger
        assert d is not None
        d.data = {"vector": [], "patches": [], "label": []}
        order = np.random.default_rng(len(self.lab)).permutation(len(d.teachers))[:self.s.dagger_glyphs]
        everything = d.teachers
        d.teachers = [everything[int(i)] for i in order]
        d.collect(0.0)
        d.teachers = everything
        dev = self.device
        self.vec = torch.cat([self.vec, torch.as_tensor(np.concatenate(d.data["vector"]), device=dev)])
        self.pat = torch.cat([self.pat, torch.as_tensor(np.concatenate(d.data["patches"]), device=dev)])
        self.lab = torch.cat([self.lab, torch.as_tensor(np.concatenate(d.data["label"]), device=dev)])
        return len(self.lab)

    def evaluate(self) -> dict[str, float]:
        controller = PlanActorController(self.actor, self.device)
        scores = [self.rollout.run(g, controller).score for g in self.val_glyphs]
        iou = float(np.mean([x.iou for x in scores]))
        if iou > self.best_iou:
            self.best_iou = iou
            self.best_actor = copy.deepcopy(self.actor.state_dict())
        return {"val_iou": iou, "val_precision": float(np.mean([x.precision for x in scores])),
                "val_recall": float(np.mean([x.recall for x in scores]))}

    def train(self) -> list[dict[str, float]]:
        s = self.s
        log = [{"iteration": 0, **self.evaluate()}]
        print(log[-1], flush=True)
        start = time.time()
        if self.bptt is not None:
            self.bptt.collect(40)
        acc = {"bc": 0.0, "bptt": 0.0, "n": 0}
        for it in range(1, s.iterations + 1):
            self.actor.train()
            loss = torch.zeros((), device=self.device)
            if s.bc_weight > 0.0:
                lb = self._bc_loss()
                loss = loss + s.bc_weight * lb
                acc["bc"] += float(lb.detach())
            if self.bptt is not None and s.bptt_weight > 0.0:
                lw = self._bptt_loss()
                loss = loss + s.bptt_weight * lw
                acc["bptt"] += float(lw.detach())
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.opt.step()
            acc["n"] += 1
            self.actor.eval()
            if self.bptt is not None and it % s.collect_every == 0:
                self.bptt.collect(s.collect_glyphs)
            row: dict[str, float] = {}
            if self.ppo is not None and s.ppo_every and it % s.ppo_every == 0:
                stats = self.ppo.update()
                row.update({f"ppo_{k}": float(v) for k, v in stats.items() if isinstance(v, (int, float))})
            if self.dagger is not None and s.dagger_every and it % s.dagger_every == 0:
                row["samples"] = float(self._add_dagger())
            if it % s.eval_every == 0 or it == s.iterations:
                n = max(acc["n"], 1)
                row.update({"iteration": it, "seconds": time.time() - start, "bc_loss": acc["bc"] / n,
                            "bptt_loss": acc["bptt"] / n, **self.evaluate()})
                acc = {"bc": 0.0, "bptt": 0.0, "n": 0}
                log.append(row)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return log
