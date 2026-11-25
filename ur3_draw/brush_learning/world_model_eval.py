"""Held-out evaluation of the brush world model.

- `window_errors(k)`: open-loop rollouts over k-step windows from the recorded state with the recorded actions; per
  horizon step: contact-offset error (mm, mean and 95th percentile over pressed steps), deflection angle error
  (degrees), press-level error, and the occupancy IoU of the step's ink on the 4 px/mm grid of pixel centres over
  the window (predicted occupancy > 0.5 against the model geometry's `inside` of the recorded footprints), pooled
  (sum of intersections / sum of unions) over steps with ink; with `lean_bins` (deg edges) also per bin of the
  window's largest lean.
- `episode_ink(episodes)`: whole episodes rolled out open-loop from the first recorded state; the predicted ink of
  every step is OR-ed into a canvas crop around the recorded ink and compared with the recorded final ink (IoU,
  precision, recall).
"""

from dataclasses import dataclass

import numpy as np
import torch

from ur3_draw.brush_learning.transition_recorder import EpisodeTransitions
from ur3_draw.brush_learning.transition_tensors import TransitionTensors
from ur3_draw.brush_learning.world_model import WINDOW_MM, BrushWorldModel, hard_validity, next_depth

GRID_PX_PER_MM: float = 4.0


@dataclass(frozen=True)
class EpisodeInkScore:
    iou: float
    precision: float
    recall: float
    steps: int


def window_grid(device: torch.device) -> torch.Tensor:
    n = int(2 * WINDOW_MM * GRID_PX_PER_MM)
    c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / GRID_PX_PER_MM - WINDOW_MM
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


class WorldModelEvaluator:
    def __init__(self, model: BrushWorldModel, temperature_mm: float) -> None:
        self.model = model
        self.temperature_mm = temperature_mm

    @torch.no_grad()
    def window_errors(self, data: TransitionTensors, k: int, windows: int, seed: int,
                      lean_bins: list[float] | None = None) -> list[dict[str, float]]:
        g = torch.Generator(device=data.states.device).manual_seed(seed)
        starts = data.window_starts(k)
        pick = torch.randint(len(starts), (windows,), generator=g, device=starts.device)
        idx = TransitionTensors.windows(starts[pick], k)
        grid = window_grid(data.states.device)
        state = data.states[idx[:, 0]]
        lean_deg = torch.rad2deg(torch.linalg.norm(data.next_states[idx][..., 7:9], dim=-1).amax(-1))  # (windows,)
        edges = lean_bins or []
        bins = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
        inter_bin = {b: 0.0 for b in bins}
        union_bin = {b: 0.0 for b in bins}
        rows = []
        for j in range(k):
            i = idx[:, j]
            action = data.actions[i]
            target = data.next_states[i]
            inter = union = 0.0
            for c0 in range(0, windows, 64):
                c1 = min(windows, c0 + 64)
                q = grid[None].expand(c1 - c0, -1, -1)
                truth = self.model.geometry.inside(data.footprints[i[c0:c1]], data.valid[i[c0:c1]], q)
                d1 = next_depth(state[c0:c1], action[c0:c1], self.model.max_depth_mm)
                validity = hard_validity(state[c0:c1, 6], d1)
                pred = self.model.decoder.occupancy(state[c0:c1], action[c0:c1], q, validity,
                                                    self.temperature_mm) > 0.5
                inter += float((truth & pred).sum())
                union += float((truth | pred).sum())
                per_inter = (truth & pred).sum(-1).float()
                per_union = (truth | pred).sum(-1).float()
                for lo, hi in bins:
                    sel = (lean_deg[c0:c1] >= lo) & (lean_deg[c0:c1] < hi)
                    inter_bin[(lo, hi)] += float(per_inter[sel].sum())
                    union_bin[(lo, hi)] += float(per_union[sel].sum())
            nxt = self.model.transition(state, action)
            pressed = target[:, 0] > 0.5
            err = torch.linalg.norm(nxt[pressed, 1:3] - target[pressed, 1:3], dim=-1)
            cos = (nxt[:, 3:5] * target[:, 3:5]).sum(-1).clamp(-1, 1)
            ang = torch.rad2deg(torch.acos(cos))
            rows.append({"horizon": j + 1, "contact_err_mm_mean": float(err.mean()),
                         "contact_err_mm_p95": float(torch.quantile(err, 0.95)),
                         "deflection_err_deg_mean": float(ang.mean()),
                         "press_err_mean": float((nxt[:, 5] - target[:, 5]).abs().mean()),
                         "occupancy_iou": inter / max(union, 1.0),
                         **{f"occupancy_iou_lean_{lo:g}_{hi:g}": inter_bin[(lo, hi)] / max(union_bin[(lo, hi)], 1.0)
                            for lo, hi in bins}})
            for b in bins:
                inter_bin[b] = union_bin[b] = 0.0
            state = nxt
        return rows

    @torch.no_grad()
    def episode_ink(self, episode: EpisodeTransitions, device: torch.device) -> tuple[EpisodeInkScore, np.ndarray]:
        box = episode.mask_box
        pad = 8
        r0, c0 = int(box[0]) - pad, int(box[1]) - pad
        h, w = int(box[2] - box[0]) + 2 * pad, int(box[3] - box[1]) + 2 * pad
        rows = torch.arange(h, device=device, dtype=torch.float32) + r0 + 0.5
        cols = torch.arange(w, device=device, dtype=torch.float32) + c0 + 0.5
        yy, xx = torch.meshgrid(rows / GRID_PX_PER_MM, cols / GRID_PX_PER_MM, indexing="ij")
        pix = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        canvas = torch.zeros(h * w, dtype=torch.bool, device=device)
        state = torch.as_tensor(episode.states[0], dtype=torch.float32, device=device)[None]
        poses = torch.as_tensor(episode.poses, dtype=torch.float32, device=device)
        actions = torch.as_tensor(episode.actions, dtype=torch.float32, device=device)
        for t in range(len(actions)):
            a = actions[t][None]
            q = (pix - poses[t, :2])[None]
            near = (q.abs() <= WINDOW_MM).all(-1)
            d1 = next_depth(state, a, self.model.max_depth_mm)
            validity = hard_validity(state[:, 6], d1)
            if float(validity[0, -1]) > 0:
                occ = self.model.decoder.occupancy(state, a, q, validity, self.temperature_mm)[0] > 0.5
                canvas |= occ & near[0]
            state = self.model.transition(state, a)
        truth = np.zeros((h, w), dtype=bool)
        truth[pad:pad + episode.mask.shape[0], pad:pad + episode.mask.shape[1]] = episode.mask
        pred = canvas.reshape(h, w).cpu().numpy()
        inter = float((pred & truth).sum())
        score = EpisodeInkScore(iou=inter / max(float((pred | truth).sum()), 1.0),
                                precision=inter / max(float(pred.sum()), 1.0),
                                recall=inter / max(float(truth.sum()), 1.0), steps=len(actions))
        return score, np.stack([truth, pred])
