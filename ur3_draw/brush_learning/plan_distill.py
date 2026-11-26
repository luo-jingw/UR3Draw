"""Distilling per-glyph teacher rows into the per-step plan residual (scheme C): behaviour cloning with DAgger in the
true brush stepper.

A teacher glyph is a planned glyph with corrected rows of the same length (e.g. the evolution-strategies search of
`scripts/brush_learning_ceiling.py`). The residual label of the step towards row t + 1 is r* = teacher row t + 1 - plan
row t + 1: the plan base moves the commanded pose to plan row t + 1 (`plan_follower.py`), so base + r* commands the
teacher's row. The label is the same whatever pose the brush has reached, which makes DAgger labels exact.

`collect(glyphs, actor, beta)`: one rollout per teacher glyph in a stepper (`PlanRollout`), each step the teacher's
action with probability `beta`, else the actor's (deterministic); every visited step's observation (plan vector,
patches as uint8) and its label r* / `PLAN_RESIDUAL_LIMIT` (clipped to ±`LABEL_CLIP`) enter the dataset.
`fit(dataset, epochs)`: minibatch MSE between tanh(head) and the label (Adam). `PlanDistiller.run(rounds)` alternates
collection (beta 1 in round 0, then `beta`) and fitting on the aggregated data, and measures the validation IoU of the
deterministic actor after each round.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanObservation, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.stroke_policy import PLAN_RESIDUAL_LIMIT, StrokeActor

LABEL_CLIP: float = 0.98


@dataclass(frozen=True)
class TeacherGlyph:
    planned: PlannedGlyph
    rows: np.ndarray  # (T, 6) the teacher's rows


@dataclass(frozen=True)
class DistillSettings:
    rounds: int = 4
    epochs: int = 3
    batch: int = 512
    lr: float = 3e-4
    beta: float = 0.5
    seed: int = 0


class _Recorder:
    """A plan controller that records observations and labels, acting as teacher or actor."""

    def __init__(self, teacher: TeacherGlyph, actor: StrokeActor, beta: float, rng: np.random.Generator,
                 device: torch.device) -> None:
        self.teacher = teacher
        self.actor = actor
        self.beta = beta
        self.rng = rng
        self.device = device
        self.limit = np.asarray(PLAN_RESIDUAL_LIMIT)
        self.vectors: list[np.ndarray] = []
        self.patches: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []

    @torch.no_grad()
    def act(self, observation: PlanObservation, planned: PlannedGlyph) -> np.ndarray:
        nxt = min(observation.step + 1, len(planned.rows) - 1)
        residual = self.teacher.rows[nxt] - planned.rows[nxt]
        label = np.clip(residual / self.limit, -LABEL_CLIP, LABEL_CLIP)
        self.vectors.append(observation.vector)
        self.patches.append(np.round(observation.patches * 255.0).astype(np.uint8))
        self.labels.append(label.astype(np.float32))
        v = torch.as_tensor(observation.vector, device=self.device)[None]
        base = plan_base_action(v)[0].cpu().numpy().astype(float)
        if self.rng.random() < self.beta:
            return base + label * self.limit
        p = torch.as_tensor(observation.patches, device=self.device)[None]
        return self.actor(v, p)[0].cpu().numpy().astype(float)


class PlanDistiller:
    def __init__(self, actor: StrokeActor, stepper: BrushStepper, teachers: list[TeacherGlyph],
                 val_glyphs: list[PlannedGlyph], settings: DistillSettings, device: torch.device) -> None:
        self.actor = actor
        self.rollout = PlanRollout(stepper)
        self.teachers = teachers
        self.val_glyphs = val_glyphs
        self.s = settings
        self.device = device
        self.rng = np.random.default_rng(settings.seed)
        self.opt = torch.optim.Adam(actor.parameters(), lr=settings.lr)
        self.data: dict[str, list[np.ndarray]] = {"vector": [], "patches": [], "label": []}
        self.best_iou = -1.0
        self.best_actor = copy.deepcopy(actor.state_dict())

    def collect(self, beta: float) -> float:
        self.actor.eval()
        ious = []
        for teacher in self.teachers:
            rec = _Recorder(teacher, self.actor, beta, self.rng, self.device)
            ious.append(self.rollout.run(teacher.planned, rec).score.iou)
            self.data["vector"].append(np.stack(rec.vectors))
            self.data["patches"].append(np.stack(rec.patches))
            self.data["label"].append(np.stack(rec.labels))
        return float(np.mean(ious))

    def fit(self) -> float:
        self.actor.train()
        d = self.device
        vec = torch.as_tensor(np.concatenate(self.data["vector"]), device=d)
        pat = torch.as_tensor(np.concatenate(self.data["patches"]), device=d)
        lab = torch.as_tensor(np.concatenate(self.data["label"]), device=d)
        n = len(lab)
        g = torch.Generator(device=d).manual_seed(int(self.rng.integers(1 << 30)))
        losses = []
        for _ in range(self.s.epochs):
            perm = torch.randperm(n, generator=g, device=d)
            for i in range(0, n, self.s.batch):
                idx = perm[i:i + self.s.batch]
                pred = torch.tanh(self.actor.head(vec[idx], pat[idx].float() / 255.0))
                loss = ((pred - lab[idx]) ** 2).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                self.opt.step()
                losses.append(float(loss.detach()))
        self.actor.eval()
        return float(np.mean(losses[-max(1, len(losses) // self.s.epochs):]))

    def evaluate(self) -> dict[str, float]:
        controller = PlanActorController(self.actor, self.device)
        scores = [self.rollout.run(g, controller).score for g in self.val_glyphs]
        iou = float(np.mean([x.iou for x in scores]))
        if iou > self.best_iou:
            self.best_iou = iou
            self.best_actor = copy.deepcopy(self.actor.state_dict())
        return {"val_iou": iou, "val_precision": float(np.mean([x.precision for x in scores])),
                "val_recall": float(np.mean([x.recall for x in scores]))}

    def run(self) -> list[dict[str, float]]:
        log = [{"round": -1, **self.evaluate()}]
        print(log[-1], flush=True)
        for r in range(self.s.rounds):
            start = time.time()
            collect_iou = self.collect(1.0 if r == 0 else self.s.beta)
            loss = self.fit()
            row = {"round": r, "collect_iou": collect_iou, "samples": int(sum(len(x) for x in self.data["label"])),
                   "loss": loss, "seconds": time.time() - start, **self.evaluate()}
            log.append(row)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return log
