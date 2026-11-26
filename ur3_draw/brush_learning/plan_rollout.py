"""Writing a planned glyph (`PlannedGlyph`) with a plan controller in a stroke stepper (`stroke_stepper.py`).

`PlanRollout.run(planned, controller, observer)`: reset the stepper at the plan's first row, then for each row t (to
the last but one) build the observation (`plan_observation.py`: the state, the previous action, the plan lookahead
from row t + 1, the ink and glyph-target patches around the handle), ask the controller for an action and step. The
commanded poses after each step are the corrected plan (`PlanRecord.commanded`). Scored against the glyph target.

Controllers (`PlanController`): `PlanReplayController` moves to row t + 1 (the planner itself); `PlanActorController`
is a `StrokeActor` on the GPU (the per-step residual); `PlanFieldController` is the plan base plus
a `VelocityFieldResidual` (the field residual) evaluated at the handle's position, the glyph encoded once per glyph;
both optionally with Gaussian action noise (6-axis, `pose6.py`). `load_plan_controller(path, ...)` makes the
controller of a policy saved by `scripts/brush_learning_plan_train.py` ({"policy": state dict, "residual": "step" |
"field", "vector_dim": int, "width": int, absent for 256}).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.plan_observation import plan_lookahead, plan_vector
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.patch_window import crop, pooled, window_origin
from ur3_draw.brush_learning.ink_score import InkScore, ink_score
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.stroke_stepper import StrokeStepper
from ur3_draw.brush_learning.velocity_field import VelocityFieldResidual, em_grid, field_query, plan_headings


@dataclass(frozen=True)
class PlanObservation:
    vector: np.ndarray  # (PLAN_VECTOR_DIM,)
    patches: np.ndarray  # (2, PATCH_PX, PATCH_PX)
    step: int
    pose: np.ndarray  # (6,) the observed pose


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
            vector = plan_vector(st.state_vector(), previous, plan_lookahead(planned.rows, t, pose, st.max_depth_mm))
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
            a = a + self.rng.normal(0.0, 1.0, POSE6_DIM) * self.noise
        return a


class PlanFieldController:
    def __init__(self, field: VelocityFieldResidual, device: torch.device, px_per_mm: float, origin_mm: float,
                 em_mm: float, noise: np.ndarray | None = None, rng: np.random.Generator | None = None) -> None:
        self.field = field
        self.device = device
        self.px_per_mm = px_per_mm
        self.origin_mm = origin_mm
        self.em_mm = em_mm
        self.noise = noise
        self.rng = rng
        self._glyph: str | None = None
        self._encoded: tuple[torch.Tensor, torch.Tensor] | None = None
        self._headings: np.ndarray | None = None

    @torch.no_grad()
    def act(self, observation: PlanObservation, planned: PlannedGlyph) -> np.ndarray:
        if self._glyph != planned.name or self._encoded is None or self._headings is None:
            grid = em_grid(planned.target, self.px_per_mm, self.origin_mm, self.em_mm)
            self._encoded = self.field.encode(torch.as_tensor(grid, device=self.device)[None])
            self._headings = plan_headings(planned.rows)
            self._glyph = planned.name
        nxt = min(observation.step + 1, len(planned.rows) - 1)
        v = torch.as_tensor(observation.vector, device=self.device)[None]
        row = torch.as_tensor(planned.rows[nxt], dtype=torch.float32, device=self.device)[None]
        heading = torch.as_tensor(self._headings[nxt], device=self.device)[None]
        handle = torch.as_tensor(observation.pose[:2], dtype=torch.float32, device=self.device)[None]
        query = field_query(handle, row, heading, self.origin_mm, self.em_mm)
        a = (plan_base_action(v) + self.field.residual(*self._encoded, query))[0].cpu().numpy().astype(float)
        if self.noise is not None and self.rng is not None:
            a = a + self.rng.normal(0.0, 1.0, POSE6_DIM) * self.noise
        return a


def load_plan_controller(path: Path, device: torch.device, px_per_mm: float, origin_mm: float,
                         em_mm: float) -> PlanController:
    """The noise-free controller of a saved plan-residual policy (module docstring)."""
    saved = torch.load(path, map_location=device)
    if saved["residual"] == "step":
        actor = StrokeActor(int(saved["vector_dim"]), int(saved.get("width", 256))).to(device)
        # "limit" is a constant buffer that actors saved before the plan-only `StrokeActor` carried
        actor.load_state_dict({k: v for k, v in saved["policy"].items() if k != "limit"})
        return PlanActorController(actor.eval(), device)
    if saved["residual"] == "field":
        field = VelocityFieldResidual().to(device)
        field.load_state_dict(saved["policy"])
        return PlanFieldController(field.eval(), device, px_per_mm, origin_mm, em_mm)
    raise ValueError(f"residual {saved['residual']!r}, expected 'step' or 'field'")
