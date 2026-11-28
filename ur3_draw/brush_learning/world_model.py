"""Learned world model of the brush (torch): the brush-state transition of one control step and the ink the step
lays down around the handle.

State vector (`brush_stepper.STATE_DIM` = 9): pressed, contact - handle (x, y mm), deflection (x, y), press level,
depth (mm), lean vector (x, y rad, canvas frame). Action: the 6-axis pose change (`pose6.py`: dx, dy, dd mm, twist
rad, lean vector change rad). Parts of the next state are not learned, because the stepper sets them from the
command: the depth d' = clamp(d + dd, -`MAX_HEIGHT_MM`, max_depth), pressed' = d' > 0 and the lean vector l' = l + dl
scaled down to `MAX_LEAN` (`next_lean`).

`BrushTransition` predicts the rest: the contact offset from the new handle (0 when not pressed'), the deflection
(unit) and the press level (0 when not pressed'). `soft_pressed` gives a differentiable pressed' for imagination.

Ink of a step, in coordinates relative to the handle before the step (mm); queries are points in that frame. Two
decoders:
- `ParametricInkDecoder`: the `INK_SUBSTEPS` footprints of the step (belly centre, radius, tip) from (state, action),
  with the sub-steps' lean vectors linear from l to l' as `InkSubsteps` moves them, rendered with the footprint
  signed distance of the brush's geometry (`footprint_occupancy.FootprintGeometry`: the leaned belly ellipse); the
  footprints' validity follows from the depths as in `InkSubsteps` (all sub-steps when pressed before and after,
  only the last when touching down, none otherwise), hard for fitting, soft (`soft_validity`) for imagination;
- `ImplicitInkDecoder`: occupancy logits of query points from Fourier features of the query and (state, action), with
  no footprint shape assumed.
"""

import math
from pathlib import Path

import torch
from torch import nn

from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, STATE_DIM
from ur3_draw.brush_learning.footprint_occupancy import FootprintGeometry
from ur3_draw.brush_learning.pose6 import MAX_LEAN, POSE6_DIM
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS

ACTION_DIM: int = POSE6_DIM
POS_SCALE: float = 10.0  # mm per unit of the networks' position inputs
LEAN_SCALE: float = 0.3  # rad per unit of the networks' lean inputs
TWIST_STEP_SCALE: float = 0.1  # rad per unit of the networks' twist action input
LEAN_STEP_SCALE: float = 0.05  # rad per unit of the networks' lean action inputs
WINDOW_MM: float = 24.0  # half side of the ink window around the handle
LEARNED_FOOTPRINT_DIM: int = 5  # centre x, y, radius, tip x, y; the lean vector is known


def next_depth(state: torch.Tensor, action: torch.Tensor, max_depth_mm: float) -> torch.Tensor:
    """(B,) commanded depth after the step."""
    return (state[..., 6] + action[..., 2]).clamp(-MAX_HEIGHT_MM, max_depth_mm)


def next_lean(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """(B, 2) commanded lean vector after the step, scaled down to `MAX_LEAN`."""
    lean = state[..., 7:9] + action[..., 4:6]
    norm = torch.linalg.norm(lean, dim=-1, keepdim=True)
    return lean * torch.clamp(MAX_LEAN / norm.clamp_min(1e-9), max=1.0)


def soft_pressed(depth: torch.Tensor, temperature_mm: float) -> torch.Tensor:
    return torch.sigmoid(depth / temperature_mm)


def hard_validity(depth_before: torch.Tensor, depth_after: torch.Tensor) -> torch.Tensor:
    """(B,), (B,) -> (B, INK_SUBSTEPS) float: footprints made by the step (module docstring)."""
    both = ((depth_before > 0) & (depth_after > 0)).float()
    last = (depth_after > 0).float()
    out = both[..., None].expand(*both.shape, INK_SUBSTEPS).clone()
    out[..., -1] = last
    return out


def soft_validity(depth_before: torch.Tensor, depth_after: torch.Tensor, temperature_mm: float) -> torch.Tensor:
    a = soft_pressed(depth_before, temperature_mm)
    b = soft_pressed(depth_after, temperature_mm)
    out = (a * b)[..., None].expand(*a.shape, INK_SUBSTEPS).clone()
    out[..., -1] = b
    return out


def _mlp(inputs: int, width: int, depth: int, outputs: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(inputs, width), nn.SiLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.SiLU()]
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)


def condition(state: torch.Tensor, action: torch.Tensor, depth_after: torch.Tensor) -> torch.Tensor:
    """Normalised network input of a step: (B, STATE_DIM + ACTION_DIM + 2)."""
    s = state
    return torch.cat([s[..., 0:1], s[..., 1:3] / POS_SCALE, s[..., 3:5], s[..., 5:6], s[..., 6:7] / POS_SCALE,
                      s[..., 7:9] / LEAN_SCALE, action[..., 0:2] / 3.0, action[..., 2:3],
                      action[..., 3:4] / TWIST_STEP_SCALE, action[..., 4:6] / LEAN_STEP_SCALE,
                      depth_after[..., None] / POS_SCALE, (depth_after[..., None] > 0).float()], dim=-1)


CONDITION_DIM: int = STATE_DIM + ACTION_DIM + 2


class BrushTransition(nn.Module):
    def __init__(self, max_depth_mm: float, width: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.max_depth_mm = max_depth_mm
        self.net = _mlp(CONDITION_DIM, width, depth, 5)

    def forward(self, state: torch.Tensor, action: torch.Tensor, pressed_after: torch.Tensor | None = None
                ) -> torch.Tensor:
        """(B, STATE_DIM), (B, ACTION_DIM) -> (B, STATE_DIM) next state. `pressed_after` (B,) in [0, 1] replaces the
        hard pressed' (soft imagination); it also scales the contact offset and the press level."""
        d1 = next_depth(state, action, self.max_depth_mm)
        p1 = (d1 > 0).float() if pressed_after is None else pressed_after
        out = self.net(condition(state, action, d1))
        contact = (state[..., 1:3] - action[..., 0:2] + POS_SCALE * out[..., 0:2]) * p1[..., None]
        deflection = state[..., 3:5] + out[..., 2:4]
        deflection = deflection / torch.linalg.norm(deflection, dim=-1, keepdim=True).clamp_min(1e-6)
        press = torch.sigmoid(out[..., 4]) * p1
        return torch.cat([p1[..., None], contact, deflection, press[..., None], d1[..., None],
                          next_lean(state, action)], dim=-1)


class ParametricInkDecoder(nn.Module):
    def __init__(self, max_depth_mm: float, geometry: FootprintGeometry, width: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.max_depth_mm = max_depth_mm
        self.geometry = geometry
        self.net = _mlp(CONDITION_DIM, width, depth, INK_SUBSTEPS * LEARNED_FOOTPRINT_DIM)

    def footprints(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """(B, INK_SUBSTEPS, FOOTPRINT_DIM) centre x, y, radius, tip x, y relative to the handle before the step (mm),
        lean vector (rad)."""
        d1 = next_depth(state, action, self.max_depth_mm)
        raw = self.net(condition(state, action, d1)).reshape(*state.shape[:-1], INK_SUBSTEPS, LEARNED_FOOTPRINT_DIM)
        k = torch.arange(1, INK_SUBSTEPS + 1, device=state.device, dtype=state.dtype) / INK_SUBSTEPS
        handle = k[:, None] * action[..., None, 0:2]  # sub-step handle positions
        base = handle + state[..., None, 1:3]  # contact carried with the handle
        centre = base + POS_SCALE * raw[..., 0:2]
        radius = nn.functional.softplus(raw[..., 2] + 1.0) * d1.clamp_min(0.0)[..., None] / 2.0 + 1e-3
        tip = centre + POS_SCALE * raw[..., 3:5]
        lean0 = state[..., None, 7:9]
        lean = lean0 + k[:, None] * (next_lean(state, action)[..., None, :] - lean0)
        return torch.cat([centre, radius[..., None], tip, lean], dim=-1)

    def occupancy(self, state: torch.Tensor, action: torch.Tensor, queries: torch.Tensor, validity: torch.Tensor,
                  temperature_mm: float) -> torch.Tensor:
        """Soft occupancy (B, Q) of queries (B, Q, 2) given validity (B, INK_SUBSTEPS) in [0, 1]."""
        sdf = self.geometry.sdf(self.footprints(state, action), queries)  # (B, Q, S)
        p = torch.sigmoid(-sdf / temperature_mm) * validity[..., None, :]
        return 1.0 - torch.prod(1.0 - p, dim=-1)


class ImplicitInkDecoder(nn.Module):
    def __init__(self, max_depth_mm: float, width: int = 256, depth: int = 4, octaves: int = 9) -> None:
        super().__init__()
        self.max_depth_mm = max_depth_mm
        self.register_buffer("freq", (2.0 ** torch.arange(octaves)) * math.pi / WINDOW_MM)
        self.cond = _mlp(CONDITION_DIM, width, 2, width)
        self.net = _mlp(width + 4 * octaves + 2, width, depth, 1)

    def logits(self, state: torch.Tensor, action: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """(B, STATE_DIM), (B, ACTION_DIM), (B, Q, 2) -> (B, Q) occupancy logits."""
        d1 = next_depth(state, action, self.max_depth_mm)
        z = self.cond(condition(state, action, d1))
        x = queries[..., None] * self.freq  # (B, Q, 2, F)
        feats = torch.cat([torch.sin(x).flatten(-2), torch.cos(x).flatten(-2), queries / WINDOW_MM], dim=-1)
        zq = z[..., None, :].expand(*queries.shape[:-1], z.shape[-1])
        return self.net(torch.cat([zq, feats], dim=-1))[..., 0]

    def occupancy(self, state: torch.Tensor, action: torch.Tensor, queries: torch.Tensor, validity: torch.Tensor,
                  temperature_mm: float) -> torch.Tensor:
        """Soft occupancy (B, Q); `validity` scales it by whether the step presses at all (its last sub-step)."""
        return torch.sigmoid(self.logits(state, action, queries)) * validity[..., -1:]


class BrushWorldModel(nn.Module):
    def __init__(self, max_depth_mm: float, decoder: str, geometry: FootprintGeometry, width: int = 256) -> None:
        super().__init__()
        if decoder not in ("parametric", "implicit"):
            raise ValueError(f"decoder {decoder!r}, expected 'parametric' or 'implicit'")
        self.max_depth_mm = max_depth_mm
        self.decoder_kind = decoder
        self.geometry = geometry
        self.width = width
        self.transition = BrushTransition(max_depth_mm, width)
        self.decoder: ParametricInkDecoder | ImplicitInkDecoder = (
            ParametricInkDecoder(max_depth_mm, geometry, width) if decoder == "parametric"
            else ImplicitInkDecoder(max_depth_mm, width))

    def checkpoint(self) -> dict[str, object]:
        """What `load` needs besides the training record: the state dict, decoder, max depth and geometry."""
        return {"state_dict": self.state_dict(), "decoder": self.decoder_kind, "max_depth_mm": self.max_depth_mm,
                "geometry": {"k_width": self.geometry.k_width, "section": self.geometry.section}, "width": self.width}

    @staticmethod
    def load(path: Path, device: torch.device) -> "BrushWorldModel":
        """A saved model (`checkpoint` keys) in eval mode on `device`."""
        saved = torch.load(path, map_location=device)
        model = BrushWorldModel(saved["max_depth_mm"], saved["decoder"], FootprintGeometry(**saved["geometry"]),
                                int(saved.get("width", 256)))
        model.load_state_dict(saved["state_dict"])
        return model.to(device).eval()
