"""Writing a batch of planned glyphs with a plan-residual policy in the GPU stepper (`GpuBrushStepper`, exact), all
glyphs in lockstep: `PlanRollout` batched in torch.

`GpuPlanRollout.run(policy, rows, lengths, targets, noise, generator, record_stride, snapshot_every, follow)`: reset
every brush at its plan's first row (or `follow`'s); for each step t, while t + 1 < the glyph's length, build the
observation (the rollout's `ObserverFactory`, `plan_observer.py`: by default `GpuPlanObserver`, vector, context and
fovea patches from the exact raster), ask the policy
(`GpuPlanPolicy`, no gradient) for the action, add Gaussian noise of std `noise` (6-axis) if given, and step. With
`follow` (B, T, 6) the brushes move to its row t + 1 instead (a teacher's replay; the policy is not asked).
Returns `GpuPlanRecord`: the commanded poses (B, T, 6; padded with the last), the IoU of the final ink against the
targets, with `record_stride` > 0 the observations of every `record_stride`-th step (`PlanSamples`: glyph index, step,
vector, patches as uint8), and with `snapshot_every` > 0 the brush state at every `snapshot_every`-th step
(`PlanSnapshots`: glyph, step, state vector, pose, previous action, raster), the starts of BPTT windows.

`ContextPolicy(actor)` runs a `StrokeActor` (context patches only) under the `GpuPlanPolicy` call.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from ur3_draw.brush_learning.gpu_plan_observation import GpuPlanObserver
from ur3_draw.brush_learning.plan_observer import ObserverFactory
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.stroke_policy import StrokeActor
from ur3_draw.config.brush_config import BrushConfig


class GpuPlanPolicy(Protocol):
    def __call__(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor) -> torch.Tensor: ...


class ContextPolicy:
    def __init__(self, actor: StrokeActor) -> None:
        self.actor = actor

    def __call__(self, vector: torch.Tensor, context: torch.Tensor, fovea: torch.Tensor) -> torch.Tensor:
        return self.actor(vector, context)


@dataclass(frozen=True)
class PlanSamples:
    glyph: torch.Tensor  # (N,) long
    step: torch.Tensor  # (N,) long
    vector: torch.Tensor  # (N, PLAN_VECTOR_DIM) float32
    context: torch.Tensor  # (N, 2, PATCH_PX, PATCH_PX) uint8
    fovea: torch.Tensor  # (N, 2, FOVEA_PX, FOVEA_PX) uint8


@dataclass(frozen=True)
class PlanSnapshots:
    glyph: torch.Tensor  # (N,) long
    step: torch.Tensor  # (N,) long
    state: torch.Tensor  # (N, STATE_DIM) float64
    pose: torch.Tensor  # (N, 6) float64
    previous: torch.Tensor  # (N, 6) float64
    raster: torch.Tensor  # (N, H, W) bool


@dataclass(frozen=True)
class GpuPlanRecord:
    commanded: torch.Tensor  # (B, T, 6)
    iou: torch.Tensor  # (B,)
    mask: torch.Tensor  # (B, H, W) bool
    samples: PlanSamples | None
    snapshots: PlanSnapshots | None


def _to_u8(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.clamp(0.0, 1.0) * 255.0).to(torch.uint8)


class GpuPlanRollout:
    def __init__(self, brush: BrushConfig, canvas_mm: float, device: torch.device,
                 observer: ObserverFactory = GpuPlanObserver) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.device = device
        self.observer = observer

    @torch.no_grad()
    def run(self, policy: GpuPlanPolicy, rows: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor,
            noise: torch.Tensor | None = None, generator: torch.Generator | None = None, record_stride: int = 0,
            snapshot_every: int = 0, follow: torch.Tensor | None = None) -> GpuPlanRecord:
        b, t_max = rows.shape[0], rows.shape[1]
        dev = self.device
        st = GpuBrushStepper(self.brush, self.canvas_mm, b, dev)
        obs = self.observer(st.shape[0], st.px_per_mm, st.max_depth_mm, dev)
        obs.set_targets(targets)
        rows = rows.to(torch.float64)
        follow = None if follow is None else follow.to(torch.float64)
        st.reset(rows[:, 0] if follow is None else follow[:, 0])
        previous = torch.zeros(b, POSE6_DIM, dtype=torch.float64, device=dev)
        commanded = [st.pose()]
        rec: dict[str, list[torch.Tensor]] = {k: [] for k in ("glyph", "step", "vector", "context", "fovea")}
        snap: dict[str, list[torch.Tensor]] = {k: [] for k in ("glyph", "step", "state", "pose", "previous",
                                                                 "raster")}
        everyone = torch.arange(b, device=dev)
        for t in range(t_max - 1):
            active = (t + 1) < lengths
            if not bool(active.any()):
                commanded.append(st.pose())
                continue
            pose = st.pose()
            state = st.state_vector()
            if snapshot_every > 0 and t % snapshot_every == 0:
                snap["glyph"].append(everyone[active])
                snap["step"].append(torch.full((int(active.sum()),), t, device=dev))
                snap["state"].append(state[active])
                snap["pose"].append(pose[active])
                snap["previous"].append(previous[active])
                snap["raster"].append(st.mask()[active])
            vector, context, fovea = obs.observe(state, previous, rows, lengths, t, pose, st.mask().to(torch.float32))
            if follow is None:
                action = policy(vector, context, fovea).to(torch.float64)
            else:
                action = follow[:, t + 1] - pose
            if noise is not None:
                action = action + torch.randn(b, POSE6_DIM, generator=generator, device=dev,
                                              dtype=torch.float64) * noise
            if record_stride > 0 and t % record_stride == 0:
                rec["glyph"].append(everyone[active])
                rec["step"].append(torch.full((int(active.sum()),), t, device=dev))
                rec["vector"].append(vector[active])
                rec["context"].append(_to_u8(context[active]))
                rec["fovea"].append(_to_u8(fovea[active]))
            st.step(action, active)
            previous = torch.where(active[:, None], action, previous)
            commanded.append(st.pose())
        mask = st.mask()
        inter = (mask & targets).flatten(1).sum(-1).to(torch.float64)
        union = (mask | targets).flatten(1).sum(-1).to(torch.float64)
        samples = PlanSamples(**{k: torch.cat(v) for k, v in rec.items()}) if rec["glyph"] else None
        snapshots = PlanSnapshots(**{k: torch.cat(v) for k, v in snap.items()}) if snap["glyph"] else None
        return GpuPlanRecord(commanded=torch.stack(commanded, dim=1), iou=inter / union.clamp_min(1.0), mask=mask,
                             samples=samples, snapshots=snapshots)
