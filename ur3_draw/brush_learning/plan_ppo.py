"""PPO on the per-step plan residual in the true brush stepper (`StepperPool`), scheme C's RL stage.

Policy (`GaussianResidual`): the per-step actor (`StrokeActor`) gives the plan base and the pre-tanh residual mean m;
the residual is sampled as u ~ N(m, exp(log_std)) per axis and executed as base + tanh(u) * `PLAN_RESIDUAL_LIMIT`, so
the deterministic policy (u = m) is the actor itself. Ratios are taken on u (the tanh map is fixed, its Jacobian
cancels).

Value (`PlanValue`): the patches around the handle (`PatchEncoder`), the ink and the target over the whole em box
(`EmEncoder`, `FIELD_GRID` cells), the plan vector and the progress, so it sees the target still uncovered anywhere.

Update (`PlanPpoTrainer.update`): `rollout` steps of every env with the current policy, rewards times `reward_scale`,
generalised advantages (`gamma`, `lam`; no bootstrap across an episode's end), then `epochs` passes of clipped PPO over
minibatches (advantages normalised), value loss MSE; the first `value_warmup` updates train the value only. The
evaluation runs the deterministic actor on the validation glyphs in a stepper (`PlanRollout`) and keeps the best actor.
"""

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.plan_observation import PLAN_VECTOR_DIM
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.stepper_pool import PoolObservation, StepperPool
from ur3_draw.brush_learning.stroke_policy import CODE_DIM, PatchEncoder, StrokeActor
from ur3_draw.brush_learning.velocity_field import FIELD_GRID


@dataclass(frozen=True)
class PlanPpoSettings:
    updates: int = 200
    rollout: int = 64
    epochs: int = 4
    minibatch: int = 2048
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    actor_lr: float = 3e-5
    value_lr: float = 3e-4
    init_std: float = 0.2
    value_warmup: int = 5
    target_kl: float = 0.03
    reward_scale: float = 100.0
    eval_every: int = 10
    seed: int = 0


class GaussianResidual(nn.Module):
    def __init__(self, actor: StrokeActor, init_std: float) -> None:
        super().__init__()
        self.actor = actor
        self.log_std = nn.Parameter(torch.full((POSE6_DIM,), math.log(init_std)))

    def mean(self, vector: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-tanh residual mean (B, 6) and the plan base action (B, 6)."""
        return self.actor.head(vector, patches), plan_base_action(vector)

    def action(self, base: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return base + torch.tanh(u) * self.actor.plan_limit

    def log_prob(self, mean: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        std = self.log_std.exp()
        return (-0.5 * ((u - mean) / std) ** 2 - self.log_std - 0.5 * math.log(2.0 * math.pi)).sum(-1)


class EmEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU())
        self.out = nn.Linear(128 * (FIELD_GRID // 16) ** 2, CODE_DIM)

    def forward(self, em: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.out(self.conv(em).flatten(1)))


class PlanValue(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.patches = PatchEncoder()
        self.em = EmEncoder()
        self.mlp = nn.Sequential(nn.Linear(2 * CODE_DIM + PLAN_VECTOR_DIM + 1, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, vector: torch.Tensor, patches: torch.Tensor, em: torch.Tensor,
                progress: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.patches(patches), self.em(em), vector, progress[:, None]], dim=-1)
        return self.mlp(z)[:, 0]


class PlanPpoTrainer:
    def __init__(self, policy: GaussianResidual, value: PlanValue, pool: StepperPool, stepper: BrushStepper,
                 val_glyphs: list[PlannedGlyph], settings: PlanPpoSettings, device: torch.device) -> None:
        self.policy = policy
        self.value = value
        self.pool = pool
        self.rollout_stepper = PlanRollout(stepper)
        self.val_glyphs = val_glyphs
        self.s = settings
        self.device = device
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=settings.actor_lr)
        self.opt_v = torch.optim.Adam(value.parameters(), lr=settings.value_lr)
        self.g = torch.Generator(device=device).manual_seed(settings.seed)
        self.best_iou = -1.0
        self.best_actor = copy.deepcopy(policy.actor.state_dict())
        self.updates_done = 0

    def _tensors(self, o: PoolObservation) -> tuple[torch.Tensor, ...]:
        d = self.device
        return (torch.as_tensor(o.vector, device=d), torch.as_tensor(o.patches, device=d),
                torch.as_tensor(o.em, device=d), torch.as_tensor(o.progress, device=d))

    @staticmethod
    def _float(patches: torch.Tensor, em: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return patches.float() / 255.0, em.float() / 255.0

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor | list[float]]:
        s, e = self.s, self.pool.envs
        buf: dict[str, list[torch.Tensor]] = {k: [] for k in ("vector", "patches", "em", "progress", "u", "logp",
                                                              "value", "reward", "done")}
        ious: list[float] = []
        for _ in range(s.rollout):
            vector, patches8, em8, progress = self._tensors(self.pool.observation())
            patches, em = self._float(patches8, em8)
            mean, base = self.policy.mean(vector, patches)
            u = mean + self.policy.log_std.exp() * torch.randn(mean.shape, generator=self.g, device=self.device)
            action = self.policy.action(base, u)
            step = self.pool.step(action.cpu().numpy())
            buf["vector"].append(vector)
            buf["patches"].append(patches8)
            buf["em"].append(em8)
            buf["progress"].append(progress)
            buf["u"].append(u)
            buf["logp"].append(self.policy.log_prob(mean, u))
            buf["value"].append(self.value(vector, patches, em, progress))
            buf["reward"].append(torch.as_tensor(step.reward, device=self.device) * s.reward_scale)
            buf["done"].append(torch.as_tensor(step.done, device=self.device, dtype=torch.float32))
            ious.extend(float(x) for x in step.iou[step.done])
        vector, patches8, em8, progress = self._tensors(self.pool.observation())
        patches, em = self._float(patches8, em8)
        last = self.value(vector, patches, em, progress)
        out: dict[str, torch.Tensor | list[float]] = {k: torch.stack(v) for k, v in buf.items()}
        reward, done, value = out["reward"], out["done"], out["value"]
        adv = torch.zeros_like(reward)
        gae = torch.zeros(e, device=self.device)
        for t in reversed(range(s.rollout)):
            nxt = last if t == s.rollout - 1 else value[t + 1]
            delta = reward[t] + s.gamma * nxt * (1.0 - done[t]) - value[t]
            gae = delta + s.gamma * s.lam * (1.0 - done[t]) * gae
            adv[t] = gae
        out["advantage"] = adv
        out["return"] = adv + value
        out["episode_iou"] = ious
        return out

    def update(self) -> dict[str, float]:
        s = self.s
        start = time.time()
        data = self.collect()
        collect_s = time.time() - start
        n = s.rollout * self.pool.envs
        flat = {k: v.reshape(n, *v.shape[2:]) for k, v in data.items() if isinstance(v, torch.Tensor)}
        adv = flat["advantage"]
        adv = (adv - adv.mean()) / adv.std().clamp_min(1e-8)
        train_policy = self.updates_done >= s.value_warmup
        kls, clipfrac, vloss = [], [], []
        stop = False
        for _ in range(s.epochs):
            perm = torch.randperm(n, generator=self.g, device=self.device)
            for i in range(0, n, s.minibatch):
                idx = perm[i:i + s.minibatch]
                patches, em = self._float(flat["patches"][idx], flat["em"][idx])
                vector, progress = flat["vector"][idx], flat["progress"][idx]
                v = self.value(vector, patches, em, progress)
                lv = ((v - flat["return"][idx]) ** 2).mean()
                self.opt_v.zero_grad(set_to_none=True)
                lv.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                self.opt_v.step()
                vloss.append(float(lv.detach()))
                if not train_policy or stop:
                    continue
                mean, _ = self.policy.mean(vector, patches)
                logp = self.policy.log_prob(mean, flat["u"][idx])
                ratio = (logp - flat["logp"][idx]).exp()
                a = adv[idx]
                lp = -torch.min(ratio * a, ratio.clamp(1.0 - s.clip, 1.0 + s.clip) * a).mean()
                self.opt_pi.zero_grad(set_to_none=True)
                lp.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.opt_pi.step()
                with torch.no_grad():
                    kl = float((flat["logp"][idx] - logp).mean())
                    kls.append(kl)
                    clipfrac.append(float(((ratio - 1.0).abs() > s.clip).float().mean()))
                if kl > s.target_kl:
                    stop = True
        self.updates_done += 1
        ious = data["episode_iou"]
        return {"update": self.updates_done, "steps": self.updates_done * n, "collect_s": collect_s,
                "seconds": time.time() - start, "episodes": len(ious),
                "episode_iou": float(np.mean(ious)) if ious else float("nan"),
                "reward_per_step": float(data["reward"].mean()) / s.reward_scale, "value_loss": float(np.mean(vloss)),
                "kl": float(np.mean(kls)) if kls else 0.0, "clip_frac": float(np.mean(clipfrac)) if clipfrac else 0.0,
                "std": float(self.policy.log_std.detach().exp().mean()), "policy_trained": train_policy}

    def evaluate(self) -> dict[str, float]:
        controller = PlanActorController(self.policy.actor, self.device)
        scores = [self.rollout_stepper.run(g, controller).score for g in self.val_glyphs]
        iou = float(np.mean([x.iou for x in scores]))
        if iou > self.best_iou:
            self.best_iou = iou
            self.best_actor = copy.deepcopy(self.policy.actor.state_dict())
        return {"val_iou": iou, "val_precision": float(np.mean([x.precision for x in scores])),
                "val_recall": float(np.mean([x.recall for x in scores]))}
