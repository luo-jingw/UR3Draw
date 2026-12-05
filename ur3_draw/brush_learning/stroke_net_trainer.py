"""Training of `StrokeNet` on `StrokeSample`s, and its rows for a stroke.

`StrokeNetTrainer(net, brush, rows, device)`, `net` a `StrokeNet` or a `SampledStrokeNet`:
- `inputs(samples)`: the image batch (B, 2, P, P): mask and writing direction (the sample's median), and the size
  batch (B, 1);
- `predict(samples)`: the network's knots (B, K, 6), with the samples' base knots for a residual network;
- `cache(samples)`: their input images, sizes, labels and bases kept on the device (images in float16), read by
  `inputs` and `imitate_augmented` for samples of the cache;
- `imitate_augmented(names, rng, turn_deg, scale)`: one imitation step on cached samples, each rotated by a uniform
  angle within ±`turn_deg` and scaled by a uniform factor in [1 - `scale`, 1 + `scale`] about its frame's centre on
  the device: the images by `affine_grid` / `grid_sample`, the labels' and bases' x, y and lean rotated and scaled,
  their depth scaled (the frame and the size input stay);
- `stroke_rows(samples, knots)`: each sample's knots (normalised, (B, K, 6)) mapped to canvas mm by its frame and to
  rows by `StrokeRows`, padded with the last row to the longest (B, T, 6) float64, and the lengths (B,);
- `imitate(samples, batch, lr)`: one step of mean squared error against the samples' knots;
- `soft_batches(samples, size)`: the samples sorted by their median's length and cut into runs of `size`, each a
  `SoftBatch`: its cropped canvas, side the run's largest outline extent + 2 `CROP_MARGIN_MM`, rounded up to
  `CROP_STEP_MM` (at most the full canvas), each stroke shifted so its bounding box starts `CROP_MARGIN_MM` from the
  corner; the strokes' masks on it (on the device); its footprint window, the largest window the current network's
  rows need (a pass without gradient through `PROBE_WINDOW_PX` windows) + `WINDOW_SLACK_PX`;
- `finetune(batch, tau_mm, relax_mm, smooth, anchor)`: one step of 1 - soft IoU of each stroke's own ink, written
  from a fresh brush (`DiffBrushStepper`, float32 raster, the batch's fixed windows: no host sync), against its mask,
  plus `smooth` × the mean squared second difference of the knots and `anchor` × the imitation error; ink beyond the
  cropped canvas is not counted (the exact IoU of `exact_iou` uses the full canvas). A step whose footprints needed
  more than the batch's window (cut to it) widens the window for the batch's next step. Returns `SoftStep`;
- `exact_iou(rows, lengths, masks)`: the exact stepper's IoU of each stroke written alone.
The optimiser is AdamW on the network's parameters (weight decay `WEIGHT_DECAY`, `set_lr`).
"""

from dataclasses import dataclass

import numpy as np
import torch

from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.diff_stepper import DiffBrushStepper
from ur3_draw.brush_learning.gpu_stepper import GpuBrushStepper
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, PX_PER_MM
from ur3_draw.brush_learning.sampled_stroke_net import SampledStrokeNet
from ur3_draw.brush_learning.stroke_frame import INPUT_PX, StrokeRows
from ur3_draw.brush_learning.stroke_net import StrokeNet
from ur3_draw.brush_learning.stroke_net_data import StrokeSample
from ur3_draw.config.brush_config import BrushConfig

WEIGHT_DECAY: float = 1e-3
CROP_MARGIN_MM: float = 12.0
CROP_STEP_MM: float = 10.0
PROBE_WINDOW_PX: int = 200
WINDOW_SLACK_PX: int = 6


@dataclass
class SoftBatch:
    """A fixed soft-IoU batch: the samples, the cropped canvas side (mm), each stroke's shift onto it (B, 2) mm, the
    masks on it (B, H, W) bool on the device and the footprint window (pixels) of its steps, which `finetune` owns."""
    samples: list[StrokeSample]
    side_mm: float
    shift_mm: np.ndarray
    masks: torch.Tensor
    window_px: int


@dataclass(frozen=True)
class SoftStep:
    """One soft-IoU step: the loss, the mean soft IoU, the window used and the largest window a footprint needed."""
    loss: float
    soft_iou: float
    window_px: int
    need_px: int


class StrokeNetTrainer:
    def __init__(self, net: StrokeNet | SampledStrokeNet, brush: BrushConfig, rows: StrokeRows,
                 device: torch.device) -> None:
        self.net = net
        self.brush = brush
        self.rows = rows
        self.device = device
        self.opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
        self.raster = RingRasterizer(int(round(CANVAS_MM * PX_PER_MM)))
        self.index: dict[str, int] = {}
        self.images = torch.zeros(0)
        self.sizes = torch.zeros(0)
        self.labels = torch.zeros(0)
        self.bases = torch.zeros(0)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def cache(self, samples: list[StrokeSample]) -> None:
        self.index = {s.name: i for i, s in enumerate(samples)}
        ss = self.net.supersample
        self.images = torch.as_tensor(np.stack([np.stack([s.frame.image(s.outline_mm, ss), s.frame.direction_image(
            s.median_mm)]) for s in samples]), dtype=torch.float16, device=self.device)
        self.sizes = torch.tensor([[s.frame.size_input()] for s in samples], dtype=torch.float32, device=self.device)
        self.labels = torch.as_tensor(np.stack([s.knots for s in samples]), dtype=torch.float32, device=self.device)
        if all(s.base is not None for s in samples):
            self.bases = torch.as_tensor(np.stack([s.base for s in samples]), dtype=torch.float32, device=self.device)

    def inputs(self, samples: list[StrokeSample]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.index and all(s.name in self.index for s in samples):
            idx = torch.tensor([self.index[s.name] for s in samples], device=self.device)
            return self.images[idx].float(), self.sizes[idx]
        ss = self.net.supersample
        image = torch.as_tensor(np.stack([np.stack([s.frame.image(s.outline_mm, ss), s.frame.direction_image(
            s.median_mm)]) for s in samples]), device=self.device)
        size = torch.tensor([[s.frame.size_input()] for s in samples], dtype=torch.float32, device=self.device)
        return image, size

    def predict(self, samples: list[StrokeSample]) -> torch.Tensor:
        image, size = self.inputs(samples)
        if not self.net.residual:
            return self.net(image, size)
        base = torch.as_tensor(np.stack([s.base for s in samples]), dtype=torch.float32, device=self.device)
        return self.net(image, size, base)

    def imitate_augmented(self, names: list[str], rng: np.random.Generator, turn_deg: float, scale: float) -> float:
        idx = torch.tensor([self.index[n] for n in names], device=self.device)
        b = len(names)
        a = torch.as_tensor(np.radians(rng.uniform(-turn_deg, turn_deg, b)), dtype=torch.float32, device=self.device)
        f = torch.as_tensor(rng.uniform(1.0 - scale, 1.0 + scale, b), dtype=torch.float32, device=self.device)
        cos, sin = torch.cos(a), torch.sin(a)
        rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)  # (B, 2, 2)
        theta = torch.cat([rot.transpose(1, 2) / f[:, None, None], torch.zeros(b, 2, 1, device=self.device)], -1)
        grid = torch.nn.functional.affine_grid(theta, (b, 2, INPUT_PX, INPUT_PX), align_corners=False)
        image = torch.nn.functional.grid_sample(self.images[idx].float(), grid, align_corners=False)

        def move(k: torch.Tensor) -> torch.Tensor:
            xy = torch.einsum("bij,bkj->bki", rot, k[..., :2]) * f[:, None, None]
            lean = torch.einsum("bij,bkj->bki", rot, k[..., 4:6])
            return torch.cat([xy, k[..., 2:3] * f[:, None, None], k[..., 3:4], lean], -1)

        target = move(self.labels[idx])
        knots = self.net(image, self.sizes[idx], move(self.bases[idx]) if self.net.residual else None)
        loss = torch.mean((knots - target) ** 2)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    def masks(self, samples: list[StrokeSample]) -> torch.Tensor:
        return torch.as_tensor(np.stack([self.raster.mask([s.outline_mm / CANVAS_MM]) for s in samples]),
                               device=self.device)

    def stroke_rows(self, samples: list[StrokeSample], knots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.rows.rows(s.frame.to_mm(k.to(torch.float64))) for s, k in zip(samples, knots)]
        t = max(len(r) for r in rows)
        padded = torch.stack([torch.cat([r, r[-1:].expand(t - len(r), -1)]) for r in rows])
        return padded, torch.tensor([len(r) for r in rows], device=self.device)

    def imitate(self, samples: list[StrokeSample]) -> float:
        target = torch.as_tensor(np.stack([s.knots for s in samples]), dtype=torch.float32, device=self.device)
        loss = torch.mean((self.predict(samples) - target) ** 2)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    def soft_batches(self, samples: list[StrokeSample], size: int) -> list[SoftBatch]:
        length = np.array([np.linalg.norm(np.diff(s.median_mm, axis=0), axis=1).sum() for s in samples])
        order = np.argsort(length)
        batches = []
        for i in range(0, len(order), size):
            run = [samples[j] for j in order[i:i + size]]
            extent = max(float((s.outline_mm.max(axis=0) - s.outline_mm.min(axis=0)).max()) for s in run)
            side = min(float(np.ceil((extent + 2 * CROP_MARGIN_MM) / CROP_STEP_MM) * CROP_STEP_MM), CANVAS_MM)
            shift = (np.zeros((len(run), 2)) if side >= CANVAS_MM
                     else np.stack([CROP_MARGIN_MM - s.outline_mm.min(axis=0) for s in run]))
            raster = RingRasterizer(int(round(side * PX_PER_MM)))
            masks = torch.as_tensor(np.stack([raster.mask([(s.outline_mm + d) / side]) for s, d in zip(run, shift)]),
                                    device=self.device)
            batch = SoftBatch(samples=run, side_mm=side, shift_mm=shift, masks=masks, window_px=PROBE_WINDOW_PX)
            with torch.no_grad():
                stepper = self._soft_replay(batch, self.predict(run), 0.05, 0.0)
            batch.window_px = int(stepper.need_px) + WINDOW_SLACK_PX
            batches.append(batch)
        return batches

    def _soft_replay(self, batch: SoftBatch, knots: torch.Tensor, tau_mm: float, relax_mm: float) -> DiffBrushStepper:
        rows, lengths = self.stroke_rows(batch.samples, knots)
        shift = torch.as_tensor(batch.shift_mm, dtype=rows.dtype, device=self.device)
        rows = torch.cat([rows[..., :2] + shift[:, None], rows[..., 2:]], dim=-1)
        stepper = DiffBrushStepper(self.brush, batch.side_mm, len(batch.samples), self.device, tau_mm, relax_mm,
                                   window_px=batch.window_px, fp32_raster=True)
        stepper.replay(rows, lengths)
        return stepper

    def finetune(self, batch: SoftBatch, tau_mm: float, relax_mm: float, smooth: float, anchor: float) -> SoftStep:
        knots = self.predict(batch.samples)
        stepper = self._soft_replay(batch, knots, tau_mm, relax_mm)
        iou = stepper.soft_iou(batch.masks)
        target = torch.as_tensor(np.stack([s.knots for s in batch.samples]), dtype=torch.float32, device=self.device)
        rough = torch.mean((knots[:, 2:] - 2 * knots[:, 1:-1] + knots[:, :-2]) ** 2)
        loss = (1.0 - iou).mean() + smooth * rough + anchor * torch.mean((knots - target) ** 2)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        used, need = batch.window_px, int(stepper.need_px)
        batch.window_px = max(used, need + WINDOW_SLACK_PX)
        return SoftStep(loss=float(loss.detach()), soft_iou=float(iou.detach().mean()), window_px=used, need_px=need)

    def exact_iou(self, rows: torch.Tensor, lengths: torch.Tensor, masks: torch.Tensor) -> np.ndarray:
        stepper = GpuBrushStepper(self.brush, CANVAS_MM, rows.shape[0], self.device)
        return stepper.replay_iou(rows.detach(), lengths, masks).cpu().numpy()
