"""Per-glyph optimisation of a plan through the brush world model, each step checked in the brush stepper.

Variables: an offset per plan row after the first, o_t = tanh(z_t) * `limit` (x, y, depth mm); the commanded rows are
the plan's rows plus the offsets (depth clipped as in the stepper). One iteration:
1. imagination of the whole glyph, open loop, from the stepper's state at the first row: the action of row t is the
   change of commanded pose to row t + 1; the world model's ink of each step on the ink window around the commanded
   pose (`CanvasGrid`), footprint validity softened; rows whose plan depth is at most `air_mm` at both ends are air
   rows, their ink is not evaluated (their offsets cannot bring the tip within `air_mm` - limit of the paper);
2. return R = sum of the new ink weighted +1 on the glyph target and -overdraw outside, divided by the target area;
   loss -R + `regularisation` * mean((o / limit)^2); one Adam step on z with learning rate eta;
3. the candidate rows replayed in the judge (`PlanReplayController`; the brush stepper, or another stroke stepper such
   as the arm, `judge`); the step is kept when the judge's IoU beats the best so far (eta *= `lr_up`, at most the initial `lr`), otherwise z and the Adam state are restored and eta *=
   `lr_down`.
Stops after `iterations` or when eta falls below `min_lr`. The whole-glyph imagination alone drifts from the stepper
after about ten steps (`docs/brush_learning.md`), hence the check.
"""

import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, BrushStepper
from ur3_draw.brush_learning.imagined_canvas import CanvasGrid
from ur3_draw.brush_learning.plan_rollout import PlanReplayController, PlanRollout
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.policy_observation import pooled
from ur3_draw.brush_learning.policy_rollout import InkScore
from ur3_draw.brush_learning.stroke_stepper import StrokeStepper
from ur3_draw.brush_learning.world_model import BrushWorldModel, next_depth, soft_pressed, soft_validity


@dataclass(frozen=True)
class OptimiserSettings:
    iterations: int = 40
    lr: float = 0.05
    lr_up: float = 1.2
    lr_down: float = 0.5
    min_lr: float = 1e-3
    limit: tuple[float, float, float] = (2.0, 2.0, 1.0)
    regularisation: float = 1e-3
    overdraw: float = 1.0
    temperature_mm: float = 0.1
    pressed_temperature_mm: float = 0.3
    air_mm: float = -3.5


@dataclass(frozen=True)
class OptimisedPlan:
    planned: PlannedGlyph  # rows corrected
    initial: InkScore
    final: InkScore
    iterations: int
    accepted: int
    seconds: float
    history: list[tuple[int, float, float]]  # (iteration, imagined return, best stepper IoU)


class PlanOptimiser:
    def __init__(self, model: BrushWorldModel, stepper: BrushStepper, settings: OptimiserSettings,
                 device: torch.device, judge: StrokeStepper | None = None) -> None:
        self.model = model
        self.judge = PlanRollout(judge if judge is not None else stepper)
        for p in model.parameters():
            p.requires_grad_(False)
        self.stepper = stepper
        self.rollout = PlanRollout(stepper)
        self.settings = settings
        self.device = device
        self.grid = CanvasGrid(stepper.canvas_mm, device)
        self.limit = torch.tensor(settings.limit, device=device)

    def _candidate(self, planned: PlannedGlyph, rows: torch.Tensor, z: torch.Tensor) -> PlannedGlyph:
        corrected = planned.rows.copy()
        corrected[1:] = (rows[1:] + torch.tanh(z) * self.limit).cpu().numpy()
        return replace(planned, rows=corrected)

    def _score(self, planned: PlannedGlyph) -> InkScore:
        return self.judge.run(planned, PlanReplayController(self.stepper.max_depth_mm)).score

    def _imagined_return(self, rows: torch.Tensor, offsets: torch.Tensor, state0: torch.Tensor, air: np.ndarray,
                         target: torch.Tensor, weight: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
        s = self.settings
        cmd = torch.cat([rows[:1], rows[1:] + offsets], 0)
        cmd = torch.cat([cmd[:, :2], cmd[:, 2:3].clamp(-MAX_HEIGHT_MM, self.model.max_depth_mm)], 1)
        state = state0
        ink = torch.zeros_like(target)
        total = torch.zeros((), device=self.device)
        for t in range(len(rows) - 1):
            a = (cmd[t + 1] - cmd[t])[None]
            d1 = next_depth(state, a, self.model.max_depth_mm)
            if not air[t]:
                validity = soft_validity(state[:, 6], d1, s.pressed_temperature_mm)
                cells, queries = self.grid.ink_window(cmd[t:t + 1, :2])
                occ = self.model.decoder.occupancy(state, a, queries, validity, s.temperature_mm)
                old = torch.gather(ink, 1, cells)
                new = 1.0 - (1.0 - old) * (1.0 - occ)
                total = total + ((new - old) * torch.gather(weight, 1, cells)).sum() / area
                ink = CanvasGrid.write(ink, cells, new)
            state = self.model.transition(state, a, soft_pressed(d1, s.pressed_temperature_mm))
        return total

    def optimise(self, planned: PlannedGlyph) -> OptimisedPlan:
        s = self.settings
        start = time.time()
        rows = torch.as_tensor(planned.rows, dtype=torch.float32, device=self.device)
        depth = planned.rows[:, 2]
        air = (depth[:-1] <= s.air_mm) & (depth[1:] <= s.air_mm)
        grid_target = self.grid.pad(pooled(planned.target, self.stepper.px_per_mm))
        target = torch.as_tensor(grid_target.reshape(1, -1), dtype=torch.float32, device=self.device)
        weight = target - s.overdraw * (1.0 - target)
        area = target.sum().clamp_min(1.0)
        self.stepper.reset(planned.rows[0])
        state0 = torch.as_tensor(self.stepper.state_vector(), dtype=torch.float32, device=self.device)[None]
        z = torch.zeros(len(rows) - 1, 3, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=s.lr)
        initial = self._score(planned)
        best, best_plan = initial, planned
        lr, accepted, history = s.lr, 0, []
        it = 0
        for it in range(s.iterations):
            offsets = torch.tanh(z) * self.limit
            ret = self._imagined_return(rows, offsets, state0, air, target, weight, area)
            loss = -ret + s.regularisation * (offsets / self.limit).pow(2).mean()
            z_backup = z.detach().clone()
            opt_backup = {k: v.clone() for k, v in opt.state[z].items()} if z in opt.state else None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            candidate = self._candidate(planned, rows, z.detach())
            score = self._score(candidate)
            if score.iou > best.iou:
                best, best_plan = score, candidate
                accepted += 1
                lr = min(s.lr, lr * s.lr_up)
            else:
                with torch.no_grad():
                    z.copy_(z_backup)
                if opt_backup is not None:
                    opt.state[z] = opt_backup
                lr *= s.lr_down
            for group in opt.param_groups:
                group["lr"] = lr
            history.append((it, float(ret.detach()), best.iou))
            if lr < s.min_lr:
                break
        return OptimisedPlan(planned=best_plan, initial=initial, final=best, iterations=it + 1, accepted=accepted,
                             seconds=time.time() - start, history=history)
