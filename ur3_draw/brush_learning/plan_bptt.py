"""Plan-residual policy improvement through the brush world model: imagined rollouts of H rows from snapshots of real
plan rollouts, the H-step return differentiated through the world model and the policy (no critic,
`docs/brush_learning.md` → What made BPTT stable), with Dyna snapshots refreshed by the current policy. The policy is
the per-step residual (`StrokeActor` with the plan base) or the velocity-field residual (`VelocityFieldResidual`).

Imagined row from a snapshot (state, 6-axis pose, previous action, row t, glyph g, ink grid):
1. observation: the plan vector (state, previous action, rows t + 1 ... t + `PLAN_LOOKAHEAD` of plan g clamped to its
   last row, relative to the handle in xy and twist, depths clipped; divided by `PLAN_VECTOR_SCALE`); for the
   per-step residual also the patches of the ink (detached) and of glyph g's target (`CanvasGrid.patches`), for the
   field the query at the handle (`field_query`) and glyph g's encoded em grid;
2. action a = plan base + residual (`StrokeActor` or `VelocityFieldResidual.residual`);
3. ink: the world model's occupancy of the step on the ink window, footprint validity softened; new = 1 - (1 - old)
   (1 - occupancy);
4. reward r = clip(sum((new - old) * w) / max(glyph target area, `min_area`), +-`reward_clip`) - smooth *
   |residual / PLAN_RESIDUAL_LIMIT|^2, with w = T - overdraw * (1 - T) of the glyph target T, so that over a glyph the
   ink terms add up to its recall - overdraw * (ink outside) / target area;
5. state' = transition(state, a, soft pressed'), handle' = handle + a_xy, twist' = twist + a_twist,
   t' = min(t + 1, last row).
Policy loss -sum_j gamma^j r_j / H; Adam, gradient norm 1. Every `collect_every` iterations the policy with Gaussian
action noise writes `collect_glyphs` glyphs of the training pool in the stepper, `snapshots_per_glyph` random rows of
each enter the buffer; every `eval_every` iterations the noise-free IoU of the validation glyphs is measured and the
best policy kept.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, BrushStepper
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.plan_observation import PLAN_LOOKAHEAD, PLAN_VECTOR_SCALE
from ur3_draw.brush_learning.plan_pool import PlanPool
from ur3_draw.brush_learning.plan_rollout import PlanActorController, PlanController, PlanFieldController, PlanRollout
from ur3_draw.brush_learning.plan_snapshots import PlanSnapshotBuffer, PlanSnapshotObserver
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.pose6 import POSE6_DIM, TWIST
from ur3_draw.brush_learning.stroke_policy import PLAN_RESIDUAL_LIMIT, StrokeActor
from ur3_draw.brush_learning.velocity_field import VelocityFieldResidual, field_query
from ur3_draw.brush_learning.world_model import BrushWorldModel, next_depth, soft_pressed, soft_validity


@dataclass(frozen=True)
class PlanBpttSettings:
    horizon: int = 16
    batch: int = 64
    gamma: float = 0.99
    overdraw: float = 1.0
    smooth: float = 0.002
    temperature_mm: float = 0.1
    pressed_temperature_mm: float = 0.3
    actor_lr: float = 5e-5
    iterations: int = 4000
    collect_every: int = 50
    collect_glyphs: int = 4
    snapshots_per_glyph: int = 12
    buffer: int = 4000
    noise: tuple[float, ...] = (0.3, 0.3, 0.15, 0.02, 0.02, 0.02)
    eval_every: int = 250
    min_area: float = 200.0
    reward_clip: float = 5.0
    seed: int = 0


class PlanBpttTrainer:
    def __init__(self, policy: StrokeActor | VelocityFieldResidual, model: BrushWorldModel, stepper: BrushStepper,
                 pool: PlanPool, val_glyphs: list[PlannedGlyph], settings: PlanBpttSettings, device: torch.device,
                 origin_mm: float, em_mm: float) -> None:
        if isinstance(policy, StrokeActor) and policy.base != "plan":
            raise ValueError("the plan trainer needs an actor with the plan base")
        self.policy = policy
        self.origin_mm = origin_mm
        self.em_mm = em_mm
        self.model = model
        for p in model.parameters():
            p.requires_grad_(False)
        self.stepper = stepper
        self.rollout = PlanRollout(stepper)
        self.pool = pool
        self.val_glyphs = val_glyphs
        self.s = settings
        self.device = device
        self.grid = CanvasGrid(stepper.canvas_mm, device)
        self.buffer = PlanSnapshotBuffer(settings.buffer, self.grid)
        self.opt = torch.optim.Adam(policy.parameters(), lr=settings.actor_lr)
        self.g = torch.Generator(device=device).manual_seed(settings.seed)
        self.rng = np.random.default_rng(settings.seed)
        self.scale = torch.as_tensor(PLAN_VECTOR_SCALE, device=device)
        self.res_limit = torch.tensor(PLAN_RESIDUAL_LIMIT, device=device)
        self.best_iou = -1.0
        self.best_policy = copy.deepcopy(policy.state_dict())

    def controller(self, noisy: bool) -> PlanController:
        noise = np.array(self.s.noise) if noisy else None
        rng = self.rng if noisy else None
        if isinstance(self.policy, StrokeActor):
            return PlanActorController(self.policy, self.device, noise, rng)
        return PlanFieldController(self.policy, self.device, self.stepper.px_per_mm, self.origin_mm, self.em_mm,
                                   noise, rng)

    def collect(self, count: int) -> float:
        controller = self.controller(noisy=True)
        ious = []
        for _ in range(count):
            g = int(self.rng.integers(len(self.pool.glyphs)))
            planned = self.pool.glyphs[g]
            rows = {int(x) for x in self.rng.integers(0, len(planned.rows) - 1, self.s.snapshots_per_glyph)}
            rec = self.rollout.run(planned, controller, PlanSnapshotObserver(self.buffer, g, rows))
            ious.append(rec.score.iou)
        return float(np.mean(ious))

    def evaluate(self) -> dict[str, float]:
        controller = self.controller(noisy=False)
        scores = [self.rollout.run(g, controller).score for g in self.val_glyphs]
        return {"val_iou": float(np.mean([x.iou for x in scores])),
                "val_precision": float(np.mean([x.precision for x in scores])),
                "val_recall": float(np.mean([x.recall for x in scores]))}

    def _vector(self, state: torch.Tensor, previous: torch.Tensor, handle: torch.Tensor, twist: torch.Tensor,
                rows: torch.Tensor, row: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        ar = torch.arange(1, PLAN_LOOKAHEAD + 1, device=self.device)
        idx = torch.minimum(row[:, None] + ar[None, :], (length - 1)[:, None])
        ahead = torch.gather(rows, 1, idx[..., None].expand(-1, -1, POSE6_DIM))
        rel = torch.cat([ahead[..., :2] - handle[:, None, :],
                         ahead[..., 2:3].clamp(-MAX_HEIGHT_MM, self.model.max_depth_mm),
                         ahead[..., TWIST:TWIST + 1] - twist[:, None, None], ahead[..., 4:6]], dim=-1)
        raw = torch.cat([state, previous, rel.flatten(1)], dim=-1)
        return raw / self.scale

    def imagine(self, idx: torch.Tensor) -> torch.Tensor:
        """(H, B) rewards of the imagined rows from the snapshots `idx`."""
        b, s, pool = self.buffer, self.s, self.pool
        g = b.glyph[idx]
        state = b.state[idx]
        handle = b.pose[idx, :2].clone()
        twist = b.pose[idx, TWIST].clone()
        previous = b.previous[idx]
        row = b.row[idx].clone()
        rows = pool.rows[g]
        length = pool.length[g]
        ink = b.ink[idx].float() / 255.0
        target = pool.target[g].float() / 255.0
        weight = target - s.overdraw * (1.0 - target)
        area = pool.area[g].clamp_min(s.min_area)
        field = self.policy if isinstance(self.policy, VelocityFieldResidual) else None
        encoded = field.encode(pool.em[g]) if field is not None else None
        rewards = []
        for _ in range(s.horizon):
            vec = self._vector(state, previous, handle, twist, rows, row, length)
            base = plan_base_action(vec)
            if field is not None and encoded is not None:
                nxt = torch.minimum(row + 1, length - 1)
                ar = torch.arange(len(g), device=self.device)
                query = field_query(handle, rows[ar, nxt], pool.headings[g][ar, nxt], self.origin_mm, self.em_mm)
                residual = field.residual(*encoded, query)
                a = base + residual
            else:
                a = self.policy(vec, self.grid.patches(ink.detach(), target, handle))
                residual = a - base
            d1 = next_depth(state, a, self.model.max_depth_mm)
            validity = soft_validity(state[:, 6], d1, s.pressed_temperature_mm)
            cells, queries = self.grid.ink_window(handle)
            occ = self.model.decoder.occupancy(state, a, queries, validity, s.temperature_mm)
            old = torch.gather(ink, 1, cells)
            new = 1.0 - (1.0 - old) * (1.0 - occ)
            gain = (((new - old) * torch.gather(weight, 1, cells)).sum(-1) / area).clamp(-s.reward_clip,
                                                                                         s.reward_clip)
            rewards.append(gain - s.smooth * ((residual / self.res_limit) ** 2).sum(-1))
            ink = CanvasGrid.write(ink, cells, new)
            state = self.model.transition(state, a, soft_pressed(d1, s.pressed_temperature_mm))
            handle = handle + a[:, :2]
            twist = twist + a[:, TWIST]
            previous = a
            row = torch.minimum(row + 1, length - 1)
        return torch.stack(rewards)

    def update(self) -> dict[str, float]:
        s = self.s
        rewards = self.imagine(self.buffer.sample(s.batch, self.g))
        disc = s.gamma ** torch.arange(s.horizon, device=self.device, dtype=rewards.dtype)
        loss = -(disc[:, None] * rewards).sum(0).mean() / s.horizon
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.opt.step()
        return {"imagined_return": float(rewards.detach().sum(0).mean()), "actor_loss": float(loss.detach()),
                "actor_grad_norm": float(grad)}

    def train(self, initial_glyphs: int) -> list[dict[str, float]]:
        s = self.s
        log = []
        start = time.time()
        row = {"iteration": 0, "seconds": 0.0, "collect_iou": self.collect(initial_glyphs), **self.evaluate()}
        row["seconds"] = time.time() - start
        self.best_iou = row["val_iou"]
        log.append(row)
        print(row, flush=True)
        for it in range(1, s.iterations + 1):
            stats = self.update()
            if it % s.collect_every == 0:
                row = {"iteration": it, "seconds": time.time() - start,
                       "collect_iou": self.collect(s.collect_glyphs), **stats}
                if it % s.eval_every == 0:
                    row.update(self.evaluate())
                    if row["val_iou"] > self.best_iou:
                        self.best_iou = row["val_iou"]
                        self.best_policy = copy.deepcopy(self.policy.state_dict())
                        row["best"] = True
                log.append(row)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return log
