"""Fitting the brush world model on k-step windows of recorded transitions (as SuperMimic fits its model on k = 8
step windows): from the recorded state at the window's first step, the transition is rolled out with the recorded
actions, and each step's predicted state is scored against the recorded one and its ink against the recorded
footprints, at query points around the handle.

Losses per step (`WorldModelFitSettings`): smooth-L1 of the contact offset (mm, pressed' steps), of the deflection
and of the press level; binary cross-entropy of the occupancy at `queries` points (a third uniform in the ink window,
two thirds near a random valid footprint), the labels from the model's `FootprintGeometry.inside`; for the
parametric decoder also smooth-L1 of the learned footprint parameters (centre, radius, tip, mm) on valid sub-steps,
for the first step of the window, where the input state is the recorded one.

Extra supervision from exact one-step values and Jacobians (`JacobianSet`, given to the fitter), on `jacobian_batch`
of its transitions per iteration, in the scaled units of `step_jacobian` (`INPUT_SCALE`, `OUTPUT_SCALE`): a value loss
(`value_weight`, smooth-L1 with `VALUE_BETA` of the outputs, `step_jacobian.world_model_outputs`, footprints on
pressing sub-steps) and a Jacobian loss (`sobolev_weight`, Sobolev training): for random output weights u (standard
normal, 0 on sub-steps that do not press) the vector-Jacobian product u^T J of the model against the exact one,
smooth-L1 with `SOBOLEV_BETA`; its expectation over u is the squared Frobenius error of the Jacobian.
"""

import time
from dataclasses import dataclass

import torch
from torch import nn

from ur3_draw.brush_learning.jacobian_set import JacobianSet
from ur3_draw.brush_learning.step_jacobian import (FOOTPRINT_OUTPUTS, INPUT_SCALE, NEXT_STATE_OUTPUTS, OUTPUT_SCALE,
                                                    world_model_outputs)
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import (LEARNED_FOOTPRINT_DIM, WINDOW_MM, BrushWorldModel,
                                                  ParametricInkDecoder, hard_validity, next_depth)

VALUE_BETA: float = 0.02
SOBOLEV_BETA: float = 0.02


@dataclass(frozen=True)
class WorldModelFitSettings:
    k: int = 8
    batch: int = 256
    queries: int = 256
    iterations: int = 15000
    lr: float = 1e-3
    temperature_mm: float = 0.1
    param_weight: float = 0.1
    value_weight: float = 0.0
    sobolev_weight: float = 0.0
    jacobian_batch: int = 256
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
    def __init__(self, model: BrushWorldModel, data: TransitionTensors, settings: WorldModelFitSettings,
                 jacobians: JacobianSet | None = None) -> None:
        self.model = model
        self.data = data
        self.settings = settings
        self.jacobians = jacobians
        dev = data.states.device
        self.in_scale = torch.tensor(INPUT_SCALE, dtype=torch.float32, device=dev)
        self.out_scale = torch.tensor(OUTPUT_SCALE, dtype=torch.float32, device=dev)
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
        total = {"contact": zero, "deflection": zero, "press": zero, "occupancy": zero, "params": zero, "value": zero,
                 "sobolev": zero}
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
        if self.jacobians is not None and (s.value_weight > 0.0 or s.sobolev_weight > 0.0):
            l_value, l_sobolev = self._exact_losses()
            loss = loss + s.value_weight * l_value + s.sobolev_weight * l_sobolev
            total["value"], total["sobolev"] = l_value.detach(), l_sobolev.detach()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.opt.step()
        self.sched.step()
        return {**{k: float(v) for k, v in total.items()}, "loss": float(loss.detach())}

    def _exact_losses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Value and Sobolev losses on a batch of the Jacobian set (module docstring)."""
        js = self.jacobians
        dev = js.states.device
        pick = torch.randint(len(js), (self.settings.jacobian_batch,), generator=self.g, device=dev)
        states, valid = js.states[pick], js.valid[pick]
        x = torch.cat([states[:, 1:9], js.actions[pick]], dim=1).requires_grad_(True)
        out = world_model_outputs(self.model, states, x) / self.out_scale
        mask = torch.cat([torch.ones(len(pick), NEXT_STATE_OUTPUTS, device=dev),
                          valid.float().repeat_interleave(FOOTPRINT_OUTPUTS, dim=1)], dim=1)
        target = js.outputs[pick] / self.out_scale
        l_value = (nn.functional.smooth_l1_loss(out, target, beta=VALUE_BETA, reduction="none") * mask).sum() \
            / mask.sum().clamp_min(1.0)
        u = torch.randn(out.shape, generator=self.g, device=dev) * mask
        (vjp,) = torch.autograd.grad((u * out).sum(), x, create_graph=True)
        exact = torch.einsum("bo,boi->bi", u / self.out_scale, js.jac[pick])
        l_sobolev = nn.functional.smooth_l1_loss(vjp * self.in_scale, exact * self.in_scale, beta=SOBOLEV_BETA)
        return l_value, l_sobolev
