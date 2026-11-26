"""Exact values and Jacobians of one brush step in the world model's terms, from the differentiable stepper.

For transitions (state `STATE_DIM`, action 6) the stepper is set to the state (`GpuBrushStepper.load_state`, the
handle at `HANDLE_MM`, twist 0) and runs one step with the safe maths and, with `relax_mm` > 0, the relaxed tension
switch of `DiffBrushStepper`; instead of inking, every sub-step's footprint is recorded (`FootprintTraceStepper`).

Inputs (`INPUT_DIM` = 14): the state's contact offset (x, y mm), deflection (x, y), press level, depth (mm), lean
vector (x, y rad), then the action (dx, dy, dd mm, twist rad, lean change x, y rad). Outputs (`OUTPUT_DIM` = 45):
the next state's contact offset (x, y mm, from the new handle), deflection (x, y) and press level, then per sub-step
(`INK_SUBSTEPS`) the footprint's belly centre (x, y), radius and tip (x, y), mm relative to the handle before the step
(`world_model.ParametricInkDecoder.footprints` without the lean). `valid` (B, INK_SUBSTEPS) marks the sub-steps that
press; the outputs of the others are 0.

`StepJacobian.values(states, actions)` -> `StepValues` (outputs, valid); `jacobian(states, actions)` ->
`StepValues` with `jac` (B, OUTPUT_DIM, INPUT_DIM) (`batched_jacobian`: one backward pass per output, the transitions
of a batch being independent). `world_model_outputs(model, states, inputs)` gives the world model's outputs in the
same layout (footprints of the sub-steps that do not press, by `hard_validity`, are 0), so that its Jacobian compares
entry by entry. `INPUT_SCALE` and `OUTPUT_SCALE` are typical magnitudes of the inputs and outputs (mm, rad, unit
deflection, press level) that make the Jacobian's entries comparable: J * INPUT_SCALE / OUTPUT_SCALE.
"""

from dataclasses import dataclass

import torch

from ur3_draw.brush_learning.canvas_frame import MM_PER_M
from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.world_model import LEARNED_FOOTPRINT_DIM, BrushWorldModel, hard_validity, next_depth
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS

INPUT_DIM: int = 14
NEXT_STATE_OUTPUTS: int = 5
FOOTPRINT_OUTPUTS: int = 5
OUTPUT_DIM: int = NEXT_STATE_OUTPUTS + INK_SUBSTEPS * FOOTPRINT_OUTPUTS
HANDLE_MM: float = 50.0  # handle position of the loaded state (canvas mm, x and y)
UNUSED_TAU_MM: float = 0.05  # the trace records footprints and never rasterises
INPUT_SCALE: tuple[float, ...] = (1.0, 1.0, 0.1, 0.1, 0.1, 0.3, 0.03, 0.03, 0.5, 0.5, 0.3, 0.05, 0.03, 0.03)
OUTPUT_SCALE: tuple[float, ...] = (1.0, 1.0, 0.1, 0.1, 0.1) + (1.0,) * (INK_SUBSTEPS * FOOTPRINT_OUTPUTS)


@dataclass(frozen=True)
class StepValues:
    outputs: torch.Tensor  # (B, OUTPUT_DIM)
    valid: torch.Tensor  # (B, INK_SUBSTEPS) bool
    jac: torch.Tensor | None = None  # (B, OUTPUT_DIM, INPUT_DIM)


class FootprintTraceStepper(DiffBrushStepper):
    """The differentiable stepper recording each sub-step's footprint (canvas mm: centre x, y, radius, tip x, y) and
    whether it pressed, in `trace`, instead of inking."""

    def __init__(self, config: BrushConfig, canvas_mm: float, batch: int, device: torch.device,
                 relax_mm: float) -> None:
        super().__init__(config, canvas_mm, batch, device, UNUSED_TAU_MM, relax_mm)
        self.trace: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _ink(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
             lean_dir: torch.Tensor, leaned: torch.Tensor, lean_vec: torch.Tensor, go: torch.Tensor) -> None:
        centre, rho, reach, rho_l, tip_l = self._footprint_params(handle, d, lag, lean, lean_dir)
        if self.lean_cfg is not None:
            radius = torch.where(leaned, rho_l, rho)
            tip = torch.where(leaned[:, None], tip_l, centre + reach[:, None] * self.dir)
        else:
            radius, tip = rho, tip_l
        to_mm = lambda w: torch.stack([w[:, 1], w[:, 0]], dim=-1) * MM_PER_M  # noqa: E731  world m -> canvas mm
        fp = torch.cat([to_mm(centre), radius[:, None] * MM_PER_M, to_mm(tip)], dim=-1)
        self.trace.append((fp, go.clone()))


class StepJacobian:
    def __init__(self, brush: BrushConfig, canvas_mm: float, device: torch.device, relax_mm: float) -> None:
        self.brush = brush
        self.canvas_mm = canvas_mm
        self.device = device
        self.relax_mm = relax_mm

    def _forward(self, inputs: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = len(inputs)
        st = torch.cat([states[:, 0:1].to(torch.float64), inputs[:, 0:8]], dim=1)
        pose = torch.zeros(b, 6, dtype=torch.float64, device=self.device)
        pose[:, 0:2] = HANDLE_MM
        stepper = FootprintTraceStepper(self.brush, self.canvas_mm, b, self.device, self.relax_mm)
        stepper.load_state(st, pose)
        stepper.trace = []
        stepper.step(inputs[:, 8:14])
        if len(stepper.trace) != INK_SUBSTEPS:  # a sub-step with no pressing brush records nothing
            raise RuntimeError(f"{len(stepper.trace)} sub-steps traced, expected {INK_SUBSTEPS}")
        nxt = stepper.state_vector()
        valid = torch.stack([go for _, go in stepper.trace], dim=1)  # (B, S)
        fps = torch.stack([fp for fp, _ in stepper.trace], dim=1)  # (B, S, 5)
        rel = torch.cat([fps[..., 0:2] - HANDLE_MM, fps[..., 2:3], fps[..., 3:5] - HANDLE_MM], dim=-1)
        rel = rel * valid[..., None]
        out = torch.cat([nxt[:, 1:6], rel.flatten(1)], dim=1)
        return out, valid

    def _inputs(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.cat([states[:, 1:9], actions], dim=1).to(torch.float64)

    def values(self, states: torch.Tensor, actions: torch.Tensor) -> StepValues:
        with torch.no_grad():
            out, valid = self._forward_padded(self._inputs(states, actions), states)
        return StepValues(outputs=out, valid=valid)

    def jacobian(self, states: torch.Tensor, actions: torch.Tensor) -> StepValues:
        x = self._inputs(states, actions).requires_grad_(True)
        out, valid = self._forward_padded(x, states)
        return StepValues(outputs=out.detach(), valid=valid, jac=batched_jacobian(out, x))

    def _forward_padded(self, inputs: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`_forward` with one pressing sentinel brush appended, so that every sub-step records a footprint."""
        sentinel_state = torch.zeros(1, states.shape[1], dtype=states.dtype, device=states.device)
        sentinel_state[0, 3] = 1.0  # unit deflection
        sentinel_in = torch.zeros(1, INPUT_DIM, dtype=torch.float64, device=self.device)
        sentinel_in[0, 2] = 1.0  # deflection x
        sentinel_in[0, 5] = 1.0  # depth 1 mm, pressed before and after the step
        sentinel_state[0, 0] = 1.0
        out, valid = self._forward(torch.cat([inputs, sentinel_in]), torch.cat([states, sentinel_state]))
        return out[:-1], valid[:-1]


def batched_jacobian(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """(B, O) outputs of (B, I) inputs, row b depending only on input row b -> (B, O, I) Jacobians."""
    rows = []
    for k in range(out.shape[1]):
        (g,) = torch.autograd.grad(out[:, k].sum(), x, retain_graph=k < out.shape[1] - 1, allow_unused=True)
        rows.append(torch.zeros_like(x) if g is None else g)
    return torch.stack(rows, dim=1)


def world_model_outputs(model: BrushWorldModel, states: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """The world model's (B, OUTPUT_DIM) outputs for (B, INPUT_DIM) `inputs` (the pressed flag from `states`)."""
    st = torch.cat([states[:, 0:1].to(inputs.dtype), inputs[:, 0:8]], dim=1)
    action = inputs[:, 8:14]
    nxt = model.transition(st, action)
    fps = model.decoder.footprints(st, action)[..., :LEARNED_FOOTPRINT_DIM]
    valid = hard_validity(st[:, 6], next_depth(st, action, model.max_depth_mm))
    return torch.cat([nxt[:, 1:6], (fps * valid[..., None]).flatten(1)], dim=1)
