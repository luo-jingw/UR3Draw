"""Fitting the brush world model on k-step windows of recorded transitions (as SuperMimic fits its model on k = 8
step windows): from the recorded state at the window's first step, the transition is rolled out with the recorded
actions, and each step's predicted state is scored against the recorded one and its ink against the recorded
footprints, at query points around the handle.

Losses per step (`WorldModelFitSettings`): smooth-L1 of the contact offset (mm, pressed' steps), of the deflection
and of the press level; binary cross-entropy of the occupancy at `queries` points (a third uniform in the ink window,
two thirds near a random valid footprint), the labels from the model's `FootprintGeometry.inside`; for the
parametric decoder also smooth-L1 of the learned footprint parameters (centre, radius, tip, mm) on valid sub-steps,
for the first step of the window, where the input state is the recorded one.
"""

import time
from dataclasses import dataclass

import torch
from torch import nn

from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import (LEARNED_FOOTPRINT_DIM, WINDOW_MM, BrushWorldModel,
                                                  ParametricInkDecoder, hard_validity, next_depth)


@dataclass(frozen=True)
class WorldModelFitSettings:
    k: int = 8
    batch: int = 256
    queries: int = 256
    iterations: int = 15000
    lr: float = 1e-3
    temperature_mm: float = 0.1
    param_weight: float = 0.1
    seed: int = 0


class QuerySampler:
    def __init__(self, generator: torch.Generator) -> None:
        self.g = generator

    def sample(self, footprints: torch.Tensor, valid: torch.Tensor, count: int) -> torch.Tensor:
        """(B, S, FOOTPRINT_DIM), (B, S) -> (B, count, 2) query points relative to the handle (mm)."""
        b, s, dim = footprints.shape
        dev = footprints.device
        n_uniform = count // 3
        uniform = (torch.rand(b, n_uniform, 2, generator=self.g, device=dev) * 2.0 - 1.0) * WINDOW_MM
        n_near = count - n_uniform
        weights = valid.float() + 1e-6
        pick = torch.multinomial(weights, n_near, replacement=True, generator=self.g)  # (B, n_near)
        fp = torch.gather(footprints, 1, pick[..., None].expand(b, n_near, dim))
        use_tip = torch.rand(b, n_near, 1, generator=self.g, device=dev) < 0.3
        centre = torch.where(use_tip, fp[..., 3:5], fp[..., 0:2])
        spread = fp[..., 2:3] + 1.0
        near = centre + torch.randn(b, n_near, 2, generator=self.g, device=dev) * spread
        near = torch.where(valid.any(-1)[:, None, None], near, uniform[:, :1].expand_as(near))
        return torch.cat([uniform, near], dim=1).clamp(-WINDOW_MM, WINDOW_MM)


class WorldModelFitter:
    def __init__(self, model: BrushWorldModel, data: TransitionTensors, settings: WorldModelFitSettings) -> None:
        self.model = model
        self.data = data
        self.settings = settings
        self.g = torch.Generator(device=data.states.device).manual_seed(settings.seed)
        self.queries = QuerySampler(self.g)
        self.starts = data.window_starts(settings.k)
        self.opt = torch.optim.Adam(model.parameters(), lr=settings.lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, settings.iterations)
        self.bce = nn.BCELoss()

    def fit(self, log_every: int = 500) -> list[dict[str, float]]:
        log = []
        start = time.time()
        for it in range(self.settings.iterations):
            losses = self.step()
            if it % log_every == 0 or it == self.settings.iterations - 1:
                row = {"iteration": it, "seconds": time.time() - start, **losses}
                log.append(row)
                print({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        return log

    def step(self) -> dict[str, float]:
        s = self.settings
        d = self.data
        pick = torch.randint(len(self.starts), (s.batch,), generator=self.g, device=d.states.device)
        idx = TransitionTensors.windows(self.starts[pick], s.k)  # (B, k)
        state = d.states[idx[:, 0]]
        zero = torch.zeros((), device=state.device)
        total = {"contact": zero, "deflection": zero, "press": zero, "occupancy": zero, "params": zero}
        loss = torch.zeros((), device=state.device)
        dec = self.model.decoder
        for j in range(s.k):
            i = idx[:, j]
            action = d.actions[i]
            target = d.next_states[i]
            fp, valid = d.footprints[i], d.valid[i]
            q = self.queries.sample(fp, valid, s.queries)
            labels = self.model.geometry.inside(fp, valid, q).float()
            d1 = next_depth(state, action, self.model.max_depth_mm)
            validity = hard_validity(state[:, 6], d1)
            occ = dec.occupancy(state, action, q, validity, s.temperature_mm).clamp(1e-6, 1 - 1e-6)
            l_occ = self.bce(occ, labels)
            nxt = self.model.transition(state, action)
            pressed = target[:, 0] > 0.5
            weight = pressed.float()[:, None]
            l_contact = (nn.functional.smooth_l1_loss(nxt[:, 1:3], target[:, 1:3], reduction="none") * weight).sum() \
                / (2.0 * weight.sum()).clamp_min(1.0)
            l_defl = nn.functional.smooth_l1_loss(nxt[:, 3:5], target[:, 3:5]) * 10.0
            l_press = nn.functional.smooth_l1_loss(nxt[:, 5], target[:, 5]) * 10.0
            l = l_occ + l_contact + l_defl + l_press
            if j == 0 and isinstance(dec, ParametricInkDecoder):
                pred = dec.footprints(state, action)[..., :LEARNED_FOOTPRINT_DIM]
                vw = valid.float()[..., None]
                l_par = (nn.functional.smooth_l1_loss(pred, fp[..., :LEARNED_FOOTPRINT_DIM], reduction="none")
                         * vw).sum() / (LEARNED_FOOTPRINT_DIM * vw.sum()).clamp_min(1.0)
                l = l + s.param_weight * l_par
                total["params"] = total["params"] + l_par.detach()
            loss = loss + l / s.k
            total["contact"] = total["contact"] + l_contact.detach() / s.k
            total["deflection"] = total["deflection"] + l_defl.detach() / s.k
            total["press"] = total["press"] + l_press.detach() / s.k
            total["occupancy"] = total["occupancy"] + l_occ.detach() / s.k
            state = nxt
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.opt.step()
        self.sched.step()
        return {**{k: float(v) for k, v in total.items()}, "loss": float(loss.detach())}
