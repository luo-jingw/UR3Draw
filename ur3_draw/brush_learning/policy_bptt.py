"""Stroke-policy improvement through the brush world model (SuperMimic / SHAC style): imagined rollouts of H steps
from snapshots of real rollouts, the return differentiated through the world model and the policy, a critic
bootstrapping beyond H, and a Dyna loop that refreshes the snapshots with the current policy.

Imagined step from a snapshot (state, handle pose, previous action, progress, ink and target grids):
1. observation: the vector (`vector_of` in torch: state, previous action, the reference lookahead relative to the
   handle, the remaining length and the target width, divided by `VECTOR_SCALE`) and the patches cropped from the
   ink (detached) and target grids (`CanvasGrid.patches`);
2. action a = actor(observation);
3. ink: the world model's occupancy of the step at the cells of the ink window around the handle, with the
   footprints' validity softened (`soft_validity`, `pressed_temperature_mm`); new = 1 - (1 - old)(1 - occupancy);
4. reward r = clip(sum((new - old) * w) / max(stroke target area, `min_area`), +-`reward_clip`)
   - smooth * |(a - a_prev) / limit|^2, with the snapshot's
   cell weights w (+1 on the stroke's target, 0 on the rest of the glyph, -overdraw outside the glyph), so that over
   a stroke the ink terms add up to its recall - overdraw * (ink outside the glyph) / stroke target area;
5. state' = transition(state, a, soft pressed'), handle' = handle + a_xy; the progress follows the contact (pressed)
   or the handle, without gradient.
Actor loss: -(sum_j gamma^j r_j + gamma^H V(o_H)) / H, averaged over the batch (without the critic term when
`critic_bootstrap` is False: the H-step return alone), plus `bc_weight` times the
behaviour-cloning loss on a batch of the cloning data (an anchor against giving up the ink: lifting everywhere earns
0, more than a poor stroke). Critic: TD(lambda) targets on the
imagined trajectory from a target critic (exponential moving average of the critic, rate `target_rate`), squared
error. The world model is frozen. The actor with the best validation IoU is kept (`best_actor`).

Dyna loop (`BpttTrainer.train`): every `collect_every` iterations the actor (with Gaussian action noise) writes
`collect_tasks` glyphs from the task pool (`TaskPool`; strokes in order on one paper) in the brush stepper, and
`snapshots_per_rollout` random steps of each stroke (plus its step 0) enter the snapshot buffer; the mean glyph IoU of
those rollouts is logged, and every `eval_every` iterations the noise-free glyph IoU of the validation glyphs.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.glyph_rollout import GlyphRollout
from ur3_draw.brush_learning.glyph_strokes import GlyphTask
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.imagined_progress import ImaginedProgress
from ur3_draw.brush_learning.policy_bc import BehaviourCloningData
from ur3_draw.brush_learning.policy_observation import LOOKAHEAD, LOOKAHEAD_SPACING_MM, VECTOR_SCALE
from ur3_draw.brush_learning.policy_rollout import ActorController, StrokeRollout
from ur3_draw.brush_learning.snapshot_buffer import SnapshotBuffer, SnapshotObserver
from ur3_draw.brush_learning.stroke_policy import ACTION_LIMIT, StrokeActor, StrokeCritic
from ur3_draw.brush_learning.task_pool import TaskPool
from ur3_draw.brush_learning.world_model import BrushWorldModel, next_depth, soft_pressed, soft_validity


@dataclass(frozen=True)
class BpttSettings:
    horizon: int = 16
    batch: int = 64
    gamma: float = 0.99
    lam: float = 0.95
    overdraw: float = 0.5
    smooth: float = 0.002
    temperature_mm: float = 0.1
    pressed_temperature_mm: float = 0.3
    actor_lr: float = 5e-5
    critic_lr: float = 3e-4
    iterations: int = 3000
    critic_warmup: int = 300
    collect_every: int = 50
    collect_tasks: int = 24
    snapshots_per_rollout: int = 6
    buffer: int = 4000
    noise: tuple[float, float, float] = (0.3, 0.3, 0.15)
    eval_every: int = 250
    min_area: float = 200.0  # patch cells (50 mm^2 at 2 px/mm)
    reward_clip: float = 1.0
    target_rate: float = 0.01
    bc_weight: float = 0.05
    critic_bootstrap: bool = True
    bc_batch: int = 256
    seed: int = 0


class BpttTrainer:
    def __init__(self, actor: StrokeActor, critic: StrokeCritic, model: BrushWorldModel, stepper: BrushStepper,
                 pool: TaskPool, val_glyphs: list[GlyphTask], settings: BpttSettings, device: torch.device,
                 cloning: BehaviourCloningData | None = None) -> None:
        self.actor = actor
        self.critic = critic
        self.model = model
        for p in model.parameters():
            p.requires_grad_(False)
        self.stepper = stepper
        self.rollout = StrokeRollout(stepper)
        self.glyph_rollout = GlyphRollout(stepper)
        self.pool = pool
        self.val_glyphs = val_glyphs
        self.s = settings
        self.device = device
        self.grid = CanvasGrid(stepper.canvas_mm, device)
        self.buffer = SnapshotBuffer(settings.buffer, self.grid)
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=settings.actor_lr)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=settings.critic_lr)
        self.target_critic = copy.deepcopy(critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.best_iou = -1.0
        self.best_actor = copy.deepcopy(actor.state_dict())
        self.g = torch.Generator(device=device).manual_seed(settings.seed)
        self.rng = np.random.default_rng(settings.seed)
        self.scale = torch.as_tensor(VECTOR_SCALE, device=device)
        self.limit = torch.tensor(ACTION_LIMIT, device=device)
        self.cloning = None if cloning is None else (
            torch.as_tensor(cloning.vectors, device=device), torch.as_tensor(cloning.patches, device=device),
            torch.as_tensor(cloning.actions, dtype=torch.float32, device=device))

    def collect(self, count: int) -> float:
        controller = ActorController(self.actor, self.device, np.array(self.s.noise), self.rng)
        ious = []
        for _ in range(count):
            glyph = self.pool.sample(self.rng)
            for k, task in enumerate(glyph.strokes):
                steps = int(2 * task.length_mm + 40)
                chosen = {0} | {int(x) for x in self.rng.integers(0, max(steps // 2, 1), self.s.snapshots_per_rollout)}
                observer = SnapshotObserver(self.buffer, task, glyph.target, self.s.overdraw, chosen)
                self.rollout.run(task, controller, observer=observer, keep_ink=k > 0)
            mask = self.stepper.mask() > 0
            union = float((mask | glyph.target).sum())
            ious.append(float((mask & glyph.target).sum()) / max(union, 1.0))
        return float(np.mean(ious))

    def evaluate(self) -> dict[str, float]:
        controller = ActorController(self.actor, self.device)
        scores = [self.glyph_rollout.run(g, controller).score for g in self.val_glyphs]
        return {"val_iou": float(np.mean([x.iou for x in scores])),
                "val_precision": float(np.mean([x.precision for x in scores])),
                "val_recall": float(np.mean([x.recall for x in scores]))}

    def _vector(self, state: torch.Tensor, previous: torch.Tensor, handle: torch.Tensor,
                progress: ImaginedProgress, width: torch.Tensor) -> torch.Tensor:
        look = progress.lookahead(LOOKAHEAD, LOOKAHEAD_SPACING_MM) - handle[:, None, :]
        remaining = (progress.length - progress.s)[:, None]
        raw = torch.cat([state, previous, look.flatten(1), remaining, width[:, None]], dim=-1)
        return raw / self.scale

    def imagine(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]],
                                                  torch.Tensor]:
        """Rewards (H, B), observations o_0 ... o_H (detached vectors and patches; o_H also with gradient as the
        last element of the returned tuple's vector)."""
        b = self.buffer
        s = self.s
        state = b.state[idx]
        handle = b.pose[idx, :2].clone()
        previous = b.previous[idx]
        ink = b.ink[idx].float() / 255.0
        target = b.target[idx].float() / 255.0
        weight = b.weight[idx].float()
        area = b.area[idx].clamp_min(s.min_area)
        width = b.width[idx]
        progress = ImaginedProgress(b.reference[idx], b.arc[idx], b.progress[idx])
        rewards, observations = [], []
        dec = self.model.decoder
        for _ in range(s.horizon):
            vec = self._vector(state, previous, handle, progress, width)
            patches = self.grid.patches(ink.detach(), target, handle)
            observations.append((vec, patches))
            a = self.actor(vec, patches)
            d1 = next_depth(state, a, self.model.max_depth_mm)
            validity = soft_validity(state[:, 6], d1, s.pressed_temperature_mm)
            cells, queries = self.grid.ink_window(handle)
            occ = dec.occupancy(state, a, queries, validity, s.temperature_mm)
            old = torch.gather(ink, 1, cells)
            new = 1.0 - (1.0 - old) * (1.0 - occ)
            w = torch.gather(weight, 1, cells)
            gain = (((new - old) * w).sum(-1) / area).clamp(-s.reward_clip, s.reward_clip)
            jerk = (((a - previous) / self.limit) ** 2).sum(-1)
            rewards.append(gain - s.smooth * jerk)
            ink = CanvasGrid.write(ink, cells, new)
            state = self.model.transition(state, a, soft_pressed(d1, s.pressed_temperature_mm))
            handle = handle + a[:, :2]
            previous = a
            pressed = (state[:, 0:1] > 0.5).float()
            progress.update((handle + state[:, 1:3] * pressed).detach())
        vec = self._vector(state, previous, handle, progress, width)
        observations.append((vec, self.grid.patches(ink.detach(), target, handle)))
        return torch.stack(rewards), observations, vec

    def update(self, train_actor: bool) -> dict[str, float]:
        s = self.s
        idx = self.buffer.sample(s.batch, self.g)
        rewards, observations, _ = self.imagine(idx)
        h = s.horizon
        disc = s.gamma ** torch.arange(h, device=self.device, dtype=rewards.dtype)
        last_vec, last_patch = observations[-1]
        ret = (disc[:, None] * rewards).sum(0)
        if s.critic_bootstrap:
            ret = ret + s.gamma ** h * self.critic(last_vec, last_patch)
        actor_loss = -ret.mean() / h
        bc_loss = torch.zeros((), device=self.device)
        if train_actor and self.cloning is not None and s.bc_weight > 0:
            v, p, a = self.cloning
            j = torch.randint(len(a), (s.bc_batch,), generator=self.g, device=self.device)
            bc_loss = (((self.actor(v[j], p[j].float() / 255.0) - a[j]) / self.limit) ** 2).mean()
            actor_loss = actor_loss + s.bc_weight * bc_loss
        grad_norm = torch.zeros((), device=self.device)
        if train_actor:
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
        with torch.no_grad():
            vecs = torch.stack([o[0].detach() for o in observations])  # (H + 1, B, D)
            pats = torch.stack([o[1].detach() for o in observations])
            values = self.target_critic(vecs.flatten(0, 1), pats.flatten(0, 1)).reshape(h + 1, -1)
            r = rewards.detach()
            targets = torch.zeros_like(r)
            nxt = values[h]
            for j in range(h - 1, -1, -1):
                nxt = r[j] + s.gamma * ((1.0 - s.lam) * values[j + 1] + s.lam * nxt)
                targets[j] = nxt
        pred = self.critic(vecs[:h].flatten(0, 1), pats[:h].flatten(0, 1)).reshape(h, -1)
        critic_loss = ((pred - targets) ** 2).mean()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()
        with torch.no_grad():
            for p, q in zip(self.critic.parameters(), self.target_critic.parameters()):
                q.lerp_(p, s.target_rate)
        return {"imagined_return": float(rewards.detach().sum(0).mean()), "actor_loss": float(actor_loss.detach()),
                "bc_loss": float(bc_loss.detach()), "actor_grad_norm": float(grad_norm),
                "critic_loss": float(critic_loss.detach())}

    def train(self, initial_tasks: int) -> list[dict[str, float]]:
        s = self.s
        log = []
        start = time.time()
        collect_iou = self.collect(initial_tasks)
        row = {"iteration": 0, "seconds": time.time() - start, "collect_iou": collect_iou, **self.evaluate()}
        self.best_iou = row["val_iou"]
        log.append(row)
        print(row, flush=True)
        for it in range(1, s.iterations + 1):
            stats = self.update(train_actor=it > s.critic_warmup)
            if it % s.collect_every == 0:
                collect_iou = self.collect(s.collect_tasks)
                row = {"iteration": it, "seconds": time.time() - start, "collect_iou": collect_iou, **stats}
                if it % s.eval_every == 0:
                    row.update(self.evaluate())
                    if row["val_iou"] > self.best_iou:
                        self.best_iou = row["val_iou"]
                        self.best_actor = copy.deepcopy(self.actor.state_dict())
                        row["best"] = True
                log.append(row)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return log
