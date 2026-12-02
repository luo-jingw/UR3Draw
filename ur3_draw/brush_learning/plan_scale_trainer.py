"""Training the fovea plan residual (`FoveaActor`) at scale on the GPU: expert labels with DAgger, and BPTT through the
exact differentiable stepper (scheme C with SuperMimic-style imagination in the true dynamics).

Glyphs (`GlyphTensors`): plan rows padded (G, T, 6), lengths, targets; training glyphs also have teacher rows of the
same length. Label of step t of glyph g: (teacher row t + 1 - plan row t + 1) / `PLAN_RESIDUAL_LIMIT`, clipped to
±`LABEL_CLIP` (`plan_distill.py`), independent of the visited state since the base action moves to the plan's row.

- `collect(follow_teacher)`: `collect_glyphs` random training glyphs written in the GPU stepper
  (`GpuPlanRollout`), by the teachers' rows or by the actor; every `record_stride`-th step's observation goes into a
  ring buffer of `buffer` samples with its label; the actor's rollouts keep brush snapshots every `snapshot_every`
  steps (BPTT starts), at most `snapshot_keep` of them drawn at random. Teacher replays execute each teacher step
  with Gaussian noise of `teacher_noise` times `PLAN_RESIDUAL_LIMIT` per axis (the next step returns to the teacher's
  row), so that their samples include perturbed previous poses and ink.
- BC: mean squared error of the actor's residual against the label on `bc_batch` buffer samples.
- BPTT (`bptt_every` > 0): `bptt_windows` snapshots of the latest actor rollouts, set into a `DiffBrushStepper`
  (`load_state`, `load_ink`; soft raster `tau_mm`, tension switch relaxed by `relax_mm`), the actor run `bptt_k` steps
  with observations from the soft ink; loss -(soft IoU after - soft IoU before) * 1000 / k (per-mille IoU per step),
  weighted by `bptt_weight`, added to the BC loss of that iteration. With `smooth_weight` > 0 the window's residuals
  (units of `PLAN_RESIDUAL_LIMIT`) add `smooth_weight` times their mean squared second difference over the window's
  steps (summed over the axes), a penalty on the residual changing direction from step to step.
- `evaluate()`: the actor's rollouts of the validation glyphs, IoU per glyph.
Observations come from the trainer's `ObserverFactory` (`plan_observer.py`; `GpuPlanObserver` by default), in the
rollouts and in the BPTT windows alike.
"""

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_plan_observation import GpuPlanObserver
from ur3_draw.brush_learning.gpu_plan_rollout import GpuPlanRollout, PlanSnapshots
from ur3_draw.brush_learning.plan_distill import LABEL_CLIP
from ur3_draw.brush_learning.plan_observer import ObserverFactory
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph
from ur3_draw.brush_learning.stroke_policy import PLAN_RESIDUAL_LIMIT
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class ScaleSettings:
    iterations: int = 20000
    lr: float = 3e-4
    bc_batch: int = 256
    buffer: int = 150000
    collect_every: int = 2000
    collect_glyphs: int = 64
    record_stride: int = 4
    snapshot_every: int = 16
    snapshot_keep: int = 1024
    bptt_every: int = 0
    bptt_windows: int = 64
    bptt_k: int = 16
    bptt_weight: float = 1.0
    tau_mm: float = 0.05
    relax_mm: float = 0.02
    eval_every: int = 2000
    seed: int = 0
    teacher_noise: float = 0.0
    smooth_weight: float = 0.0


@dataclass(frozen=True)
class GlyphTensors:
    names: list[str]
    rows: torch.Tensor  # (G, T, 6) float64
    lengths: torch.Tensor  # (G,) long
    targets: torch.Tensor  # (G, H, W) bool

    @staticmethod
    def of(glyphs: list[PlannedGlyph], device: torch.device, rows: list[np.ndarray] | None = None) -> "GlyphTensors":
        src = [g.rows for g in glyphs] if rows is None else rows
        t = max(len(r) for r in src)
        padded = np.stack([np.concatenate([r, np.repeat(r[-1:], t - len(r), 0)]) for r in src])
        return GlyphTensors(names=[g.name for g in glyphs], rows=torch.as_tensor(padded, device=device),
                            lengths=torch.as_tensor([len(r) for r in src], device=device),
                            targets=torch.as_tensor(np.stack([g.target for g in glyphs]), device=device))


class SampleBuffer:
    """Ring buffer of observations and labels on the GPU."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.vector: torch.Tensor | None = None
        self.context: torch.Tensor | None = None
        self.fovea: torch.Tensor | None = None
        self.label: torch.Tensor | None = None
        self.count = 0
        self.head = 0

    def add(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor, label: torch.Tensor) -> None:
        if self.vector is None:
            dev = vector.device
            self.vector = torch.zeros(self.size, *vector.shape[1:], dtype=vector.dtype, device=dev)
            self.context = torch.zeros(self.size, *context.shape[1:], dtype=context.dtype, device=dev)
            self.fovea = torch.zeros(self.size, *fovea.shape[1:], dtype=fovea.dtype, device=dev)
            self.label = torch.zeros(self.size, *label.shape[1:], dtype=label.dtype, device=dev)
        n = min(len(vector), self.size)
        idx = (self.head + torch.arange(n, device=vector.device)) % self.size
        self.vector[idx], self.context[idx], self.fovea[idx], self.label[idx] = \
            vector[-n:], context[-n:], fovea[-n:], label[-n:]
        self.head = (self.head + n) % self.size
        self.count = min(self.count + n, self.size)

    def sample(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
        i = torch.randint(self.count, (count,), generator=generator, device=self.vector.device)
        return self.vector[i], self.context[i].float() / 255.0, self.fovea[i].float() / 255.0, self.label[i]


class EvalHook(Protocol):
    def __call__(self, iteration: int, ious: torch.Tensor) -> None: ...


class PlanScaleTrainer:
    def __init__(self, actor: FoveaActor, train: GlyphTensors, teacher_rows: torch.Tensor, val: GlyphTensors,
                 brush: BrushConfig, canvas_mm: float, settings: ScaleSettings, device: torch.device,
                 observer: ObserverFactory = GpuPlanObserver) -> None:
        self.actor = actor
        self.train_set = train
        self.teacher_rows = teacher_rows
        self.val = val
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.s = settings
        self.device = device
        self.g = torch.Generator(device=device).manual_seed(settings.seed)
        self.observer = observer
        self.rollout = GpuPlanRollout(brush, canvas_mm, device, observer)
        self.buffer = SampleBuffer(settings.buffer)
        self.snapshots: PlanSnapshots | None = None
        self.snapshot_glyphs: torch.Tensor | None = None
        self.limit = torch.tensor(PLAN_RESIDUAL_LIMIT, dtype=torch.float64, device=device)
        self.opt = torch.optim.Adam(actor.parameters(), lr=settings.lr)

    def _policy(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor) -> torch.Tensor:
        return self.actor(vector, context, fovea)

    def _labels(self, glyph: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        rows = self.train_set.rows
        r = (self.teacher_rows[glyph, step + 1] - rows[glyph, step + 1]) / self.limit
        return r.clamp(-LABEL_CLIP, LABEL_CLIP).to(torch.float32)

    def collect(self, follow_teacher: bool, glyphs: torch.Tensor | None = None) -> float:
        """One collection round (module docstring); returns the mean IoU of its rollouts."""
        s = self.s
        tr = self.train_set
        if glyphs is None:
            glyphs = torch.randperm(len(tr.names), generator=self.g, device=self.device)[:s.collect_glyphs]
        glyphs = glyphs[torch.argsort(tr.lengths[glyphs])]
        t_max = int(tr.lengths[glyphs].max())
        self.actor.eval()
        rec = self.rollout.run(self._policy, tr.rows[glyphs, :t_max], tr.lengths[glyphs], tr.targets[glyphs],
                               record_stride=s.record_stride,
                               snapshot_every=0 if follow_teacher else s.snapshot_every,
                               follow=self.teacher_rows[glyphs, :t_max] if follow_teacher else None,
                               noise=self.limit * s.teacher_noise if follow_teacher and s.teacher_noise > 0 else None,
                               generator=self.g)
        self.actor.train()
        sm = rec.samples
        g_ids = glyphs[sm.glyph]
        self.buffer.add(sm.vector, sm.context, sm.fovea, self._labels(g_ids, sm.step))
        if rec.snapshots is not None:
            sn = rec.snapshots
            keep = torch.randperm(len(sn.glyph), generator=self.g, device=self.device)[:s.snapshot_keep]
            self.snapshots = PlanSnapshots(glyph=sn.glyph[keep], step=sn.step[keep], state=sn.state[keep],
                                           pose=sn.pose[keep], previous=sn.previous[keep], raster=sn.raster[keep])
            self.snapshot_glyphs = glyphs[self.snapshots.glyph]
        iou = float(rec.iou.mean())
        del rec, sm
        torch.cuda.empty_cache()
        return iou

    def bc_loss(self) -> torch.Tensor:
        v, c, f, y = self.buffer.sample(self.s.bc_batch, self.g)
        return torch.nn.functional.mse_loss(self.actor.residual(v, c, f), y)

    def bptt_loss(self) -> tuple[torch.Tensor, float, torch.Tensor]:
        """BPTT loss of `bptt_windows` snapshot windows, their mean soft IoU gain and the residuals' roughness (mean
        squared second difference, summed over the axes)."""
        s, dev, snap = self.s, self.device, self.snapshots
        pick = torch.randint(len(snap.glyph), (s.bptt_windows,), generator=self.g, device=dev)
        glyph = self.snapshot_glyphs[pick]
        tr = self.train_set
        rows, lengths, targets = tr.rows[glyph], tr.lengths[glyph], tr.targets[glyph]
        st = DiffBrushStepper(self.brush, self.canvas_mm, len(pick), dev, s.tau_mm, s.relax_mm)
        st.load_state(snap.state[pick], snap.pose[pick])
        st.load_ink(snap.raster[pick])
        obs = self.observer(st.shape[0], st.px_per_mm, st.max_depth_mm, dev)
        obs.set_targets(targets)
        before = st.soft_iou(targets).detach()
        previous = snap.previous[pick]
        step = snap.step[pick]
        residuals: list[torch.Tensor] = []
        live: list[torch.Tensor] = []
        for k in range(s.bptt_k):
            t = step + k
            active = (t + 1) < lengths
            if not bool(active.any()):
                break
            pose = st.pose6
            vector, context, fovea = obs.observe(st.state_vector(), previous, rows, lengths, t, pose,
                                                 st.soft_ink().to(torch.float32))
            action = self.actor(vector, context, fovea).to(torch.float64)
            residuals.append((action - plan_base_action(vector).to(torch.float64)) / self.limit)
            live.append(active)
            st.step(action, active)
            previous = torch.where(active[:, None], action, previous)
        gain = st.soft_iou(targets) - before
        rough = torch.zeros((), dtype=torch.float64, device=dev)
        if len(residuals) >= 3:
            r = torch.stack(residuals, 1)
            d2 = r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]
            mask = torch.stack(live, 1)[:, 2:].to(torch.float64)
            rough = ((d2 ** 2).sum(-1) * mask).sum() / mask.sum().clamp_min(1.0)
        return -gain.mean() * 1000.0 / s.bptt_k, float(gain.detach().mean()), rough

    @torch.no_grad()
    def evaluate(self) -> torch.Tensor:
        self.actor.eval()
        v = self.val
        rec = self.rollout.run(self._policy, v.rows, v.lengths, v.targets)
        self.actor.train()
        return rec.iou

    def train(self, on_eval: EvalHook | None = None) -> list[dict[str, float]]:
        s = self.s
        log: list[dict[str, float]] = []
        start = time.time()
        bc_acc, bptt_acc, gain_acc, rough_acc, n_bc, n_bptt = 0.0, 0.0, 0.0, 0.0, 0, 0
        for it in range(1, s.iterations + 1):
            if it % s.collect_every == 0:
                iou = self.collect(follow_teacher=False)
                log.append({"iteration": it, "seconds": time.time() - start, "collect_iou": iou,
                            "buffer": self.buffer.count})
                print(log[-1], flush=True)
            loss = self.bc_loss()
            bc_acc += float(loss.detach())
            n_bc += 1
            if s.bptt_every > 0 and it % s.bptt_every == 0 and self.snapshots is not None:
                l_bptt, gain, rough = self.bptt_loss()
                loss = loss + s.bptt_weight * l_bptt + s.smooth_weight * rough
                bptt_acc += float(l_bptt.detach())
                gain_acc += gain
                rough_acc += float(rough.detach())
                n_bptt += 1
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.opt.step()
            if it % s.eval_every == 0 or it == s.iterations:
                ious = self.evaluate()
                row = {"iteration": it, "seconds": time.time() - start, "bc": bc_acc / max(n_bc, 1),
                       "bptt": bptt_acc / max(n_bptt, 1), "bptt_gain": gain_acc / max(n_bptt, 1),
                       "roughness": rough_acc / max(n_bptt, 1), "val_iou": float(ious.mean())}
                bc_acc, bptt_acc, gain_acc, rough_acc, n_bc, n_bptt = 0.0, 0.0, 0.0, 0.0, 0, 0
                log.append(row)
                print(row, flush=True)
                if on_eval is not None:
                    on_eval(it, ious)
        return log
