"""Writing a planned glyph (`PlannedGlyph`) with a plan controller in a stroke stepper (`stroke_stepper.py`).

`PlanRollout.run(planned, controller, observer)`: reset the stepper at the plan's first row, then for each row t (to
the last but one) build the observation (`plan_observation.py`: the state, the previous action, the plan lookahead
from row t + 1, the ink and glyph-target patches around the handle), ask the controller for an action and step. The
commanded poses after each step are the corrected plan (`PlanRecord.commanded`). Scored against the glyph target.

Controllers (`PlanController`): `PlanReplayController` moves to row t + 1 (the planner itself); `PlanActorController`
is a `StrokeActor` with the plan base on the GPU (optionally with Gaussian action noise).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from ur3_draw.brush_learning.plan_observation import plan_lookahead, plan_vector
from ur3_draw.brush_learning.pose6 import POSE6_DIM, vertical
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.policy_observation import crop, pooled, window_origin
from ur3_draw.brush_learning.policy_rollout import InkScore, ink_score
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.stroke_stepper import StrokeStepper


@dataclass(frozen=True)
class PlanObservation:
    vector: np.ndarray  # (PLAN_VECTOR_DIM,)
    patches: np.ndarray  # (2, PATCH_PX, PATCH_PX)
    step: int
    pose: np.ndarray  # (3,) the observed pose


class PlanController(Protocol):
    def act(self, observation: PlanObservation, planned: PlannedGlyph) -> np.ndarray: ...


class PlanRolloutObserver(Protocol):
    def before_step(self, step: int, stepper: StrokeStepper, previous_action: np.ndarray) -> None: ...


@dataclass(frozen=True)
class PlanRecord:
    mask: np.ndarray
    score: InkScore
    commanded: np.ndarray  # (T, 6) commanded poses, row 0 the start
    steps: int


class PlanRollout:
    def __init__(self, stepper: StrokeStepper) -> None:
        self.stepper = stepper

    def run(self, planned: PlannedGlyph, controller: PlanController,
            observer: PlanRolloutObserver | None = None) -> PlanRecord:
        st = self.stepper
        target_grid = pooled(planned.target, st.px_per_mm)
        st.reset(planned.rows[0])
        previous = np.zeros(POSE6_DIM)
        commanded = [st.commanded()]
        for t in range(len(planned.rows) - 1):
            if observer is not None:
                observer.before_step(t, st, previous)
            pose = st.pose()
            origin = window_origin(pose[:2])
            patches = np.stack([crop(pooled(st.mask() > 0, st.px_per_mm), origin), crop(target_grid, origin)])
            vector = plan_vector(st.state_vector(), previous[:3],
                                 plan_lookahead(planned.rows, t, pose, st.max_depth_mm))
            action = np.asarray(controller.act(PlanObservation(vector, patches, t, pose), planned), dtype=float)
            st.step(action)
            previous = action
            commanded.append(st.commanded())
        mask = st.mask() > 0
        return PlanRecord(mask=mask.copy(), score=ink_score(mask, planned.target), commanded=np.array(commanded),
                          steps=len(planned.rows) - 1)


class PlanReplayController:
    def __init__(self, max_depth_mm: float) -> None:
        self.max_depth_mm = max_depth_mm

    def act(self, observation: PlanObservation, planned: PlannedGlyph) -> np.ndarray:
        nxt = planned.rows[observation.step + 1].copy()
        return nxt - observation.pose


class PlanActorController:
    def __init__(self, actor: StrokeActor, device: torch.device, noise_mm: np.ndarray | None = None,
                 rng: np.random.Generator | None = None) -> None:
        if actor.base != "plan":
            raise ValueError("the plan controller needs an actor with the plan base")
        self.actor = actor
        self.device = device
        self.noise = noise_mm
        self.rng = rng

    @torch.no_grad()
    def act(self, observation: PlanObservation, planned: PlannedGlyph) -> np.ndarray:
        v = torch.as_tensor(observation.vector, device=self.device)[None]
        p = torch.as_tensor(observation.patches, device=self.device)[None]
        a = self.actor(v, p)[0].cpu().numpy().astype(float)
        if self.noise is not None and self.rng is not None:
            a = a + self.rng.normal(0.0, 1.0, 3) * self.noise
        return vertical(a)  # the actor moves position and depth only
