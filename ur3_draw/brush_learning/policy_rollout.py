"""Running a stroke controller in the brush stepper and scoring the ink against the task's target.

`StrokeRollout.run(task, controller, max_steps)`: reset the stepper at the task's start pose, then per control step
build the observation (`policy_observation.py`) from the stepper, the task and the progress tracker, ask the
controller for an action, step, and update the progress with the contact (pressed) or the handle (lifted).
`keep_ink` continues on the stepper's paper (the next stroke of a glyph): the brush lifts 2 mm above the paper where
it is and moves to the start in the air, instead of a reset. The episode ends when the progress is done and the
brush is lifted (unless `stop_when_done` is False), or after `max_steps` (default: 2 * length + 40 steps). The
recorded per-step data (observations, actions, poses, progress) serve behaviour cloning; a `RolloutObserver` sees the
stepper and the progress before every step (the Dyna loop's snapshots).

Controllers (`StrokeController` protocol):
- `ProgramController`: replays a fixed action list (the hindsight program, the oracle);
- `CentrelineFollower`: the naive baseline. It descends at the reference start to a depth equal to the target's
  width (`stroke_width_mm`; the dragged footprint's belly is k_width * d = d / 2 in radius), follows the
  lookahead point `aim` (2 * aim mm ahead of the progress, which follows the contact trailing the handle) at
  `speed_mm` per step and lifts when the progress is done;
- `ActorController`: a `StrokeActor` on the GPU.

`ink_score(mask, task)`: IoU, precision, recall of the stepper's final ink (canvas raster) against the target.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from ur3_draw.brush_learning.stroke_stepper import StrokeStepper
from ur3_draw.brush_learning.policy_observation import (LOOKAHEAD, LOOKAHEAD_SPACING_MM, VECTOR_DIM, PolicyObservation,
                                                        crop, pooled, reference_features, vector_of, window_origin)
from ur3_draw.brush_learning.pose6 import vertical
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.brush_learning.stroke_task import ProgressTracker, StrokeTask, stroke_width_mm


class RolloutObserver(Protocol):
    def before_step(self, step: int, stepper: StrokeStepper, tracker: ProgressTracker,
                    previous_action: np.ndarray) -> None: ...


class StrokeController(Protocol):
    def reset(self, task: StrokeTask) -> None: ...

    def act(self, observation: PolicyObservation, step: int) -> np.ndarray: ...


@dataclass(frozen=True)
class InkScore:
    iou: float
    precision: float
    recall: float


@dataclass(frozen=True)
class RolloutRecord:
    vectors: np.ndarray  # (T, VECTOR_DIM)
    patches: np.ndarray  # (T, 2, PATCH_PX, PATCH_PX) uint8, value * 255
    actions: np.ndarray  # (T, 3)
    states: np.ndarray  # (T + 1, STATE_DIM)
    poses: np.ndarray  # (T + 1, 6)
    progress: np.ndarray  # (T + 1,)
    score: InkScore
    mask: np.ndarray  # final canvas raster, bool


def ink_score(mask: np.ndarray, target: np.ndarray) -> InkScore:
    inter = float((mask & target).sum())
    return InkScore(iou=inter / max(float((mask | target).sum()), 1.0), precision=inter / max(float(mask.sum()), 1.0),
                    recall=inter / max(float(target.sum()), 1.0))


class StrokeRollout:
    def __init__(self, stepper: StrokeStepper) -> None:
        self.stepper = stepper

    def observe(self, task: StrokeTask, tracker: ProgressTracker, target_grid: np.ndarray,
                previous_action: np.ndarray, width_mm: float) -> PolicyObservation:
        st = self.stepper
        pose = st.pose()
        origin = window_origin(pose[:2])
        ink = crop(pooled(st.mask() > 0, st.px_per_mm), origin)
        tgt = crop(target_grid, origin)
        ref = reference_features(tracker.lookahead(LOOKAHEAD, LOOKAHEAD_SPACING_MM), pose[:2],
                                 tracker.length - tracker.s, width_mm)
        return PolicyObservation(state=st.state_vector(), previous_action=previous_action, reference=ref,
                                 patches=np.stack([ink, tgt]))

    def run(self, task: StrokeTask, controller: StrokeController, max_steps: int | None = None,
            record: bool = False, stop_when_done: bool = True,
            observer: RolloutObserver | None = None, keep_ink: bool = False) -> RolloutRecord:
        st = self.stepper
        steps = max_steps if max_steps is not None else int(2 * task.length_mm + 40)
        target_canvas = task.target_canvas(st.mask().shape)
        target_grid = pooled(target_canvas, st.px_per_mm)
        tracker = ProgressTracker(task.reference)
        width = stroke_width_mm(task, st.px_per_mm)
        if keep_ink:  # lift where the brush is, then move in the air to the start
            lifted = st.commanded()
            lifted[2] = -2.0
            st.goto(lifted)
            st.goto(task.start)
        else:
            st.reset(task.start)
        controller.reset(task)
        previous = np.zeros(3)
        vectors, patches, actions, states, poses, progress = [], [], [], [st.state_vector()], [st.pose()], [0.0]
        for t in range(steps):
            if observer is not None:
                observer.before_step(t, st, tracker, previous)
            obs = self.observe(task, tracker, target_grid, previous, width)
            action = np.asarray(controller.act(obs, t), dtype=float)
            if record:
                vectors.append(obs.vector())
                patches.append(np.round(obs.patches * 255.0).astype(np.uint8))
            st.step(vertical(action))  # these controllers move position and depth only
            contact = st.contact_mm()
            tracker.update(contact if contact is not None else st.pose()[:2])
            previous = action
            actions.append(action)
            states.append(st.state_vector())
            poses.append(st.pose())
            progress.append(tracker.s)
            if stop_when_done and tracker.done() and contact is None:
                break
        mask = st.mask() > 0
        return RolloutRecord(vectors=np.array(vectors, np.float32).reshape(len(vectors), VECTOR_DIM),
                             patches=np.array(patches, np.uint8), actions=np.array(actions),
                             states=np.array(states), poses=np.array(poses), progress=np.array(progress),
                             score=ink_score(mask, target_canvas), mask=mask)


class ProgramController:
    def __init__(self, actions: np.ndarray) -> None:
        self.actions = actions

    def reset(self, task: StrokeTask) -> None:
        pass

    def act(self, observation: PolicyObservation, step: int) -> np.ndarray:
        return self.actions[step] if step < len(self.actions) else np.array([0.0, 0.0, -1.0])


class CentrelineFollower:
    def __init__(self, px_per_mm: float, speed_mm: float = 1.5, aim: int = 4) -> None:
        self.px_per_mm = px_per_mm
        self.speed_mm = speed_mm
        self.aim = aim
        self.depth = 1.0

    def reset(self, task: StrokeTask) -> None:
        self.depth = stroke_width_mm(task, self.px_per_mm)

    def act(self, observation: PolicyObservation, step: int) -> np.ndarray:
        depth = float(observation.state[6])
        remaining = float(observation.reference[-2])
        if remaining < 0.5:
            return np.array([0.0, 0.0, -2.0 - depth])
        ahead = observation.reference[2 * self.aim:2 * self.aim + 2]  # relative to the handle
        dist = float(np.linalg.norm(ahead))
        move = ahead / dist * min(self.speed_mm, dist) if dist > 1e-9 else np.zeros(2)
        if depth < self.depth - 1e-9 and step < 6:
            move = np.zeros(2)
        return np.array([move[0], move[1], np.clip(self.depth - depth, -1.5, 1.5)])


class ActorController:
    def __init__(self, actor: StrokeActor, device: torch.device, noise_mm: np.ndarray | None = None,
                 rng: np.random.Generator | None = None) -> None:
        self.actor = actor
        self.device = device
        self.noise = noise_mm
        self.rng = rng

    def reset(self, task: StrokeTask) -> None:
        pass

    @torch.no_grad()
    def act(self, observation: PolicyObservation, step: int) -> np.ndarray:
        v = torch.as_tensor(vector_of(observation.state, observation.previous_action, observation.reference),
                            device=self.device)[None]
        p = torch.as_tensor(observation.patches, device=self.device)[None]
        a = self.actor(v, p)[0].cpu().numpy().astype(float)
        if self.noise is not None and self.rng is not None:
            a = a + self.rng.normal(0.0, 1.0, 3) * self.noise
        return a
