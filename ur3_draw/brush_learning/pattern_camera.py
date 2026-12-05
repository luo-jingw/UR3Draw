"""The wrist camera's reading of a calibration pattern (`calibration_pattern.py`), stroke by stroke from inspection
poses, on the GPU (`GpuWristView`).

`PatternCamera(geometry, pen_yaw, px_per_mm, shape, boxes, noise, device)`:
- per stroke box (x0, y0, x1, y1 canvas mm) the canvas cells inside it (canvas grid of `px_per_mm`, `shape`), and an
  inspection pose: the tool vertical, twist 0, at one of `HEIGHTS_MM` above the paper, its xy the box centre plus
  one of the offsets of a grid of `OFFSET_STEP_MM` up to `OFFSET_MAX_MM`, the one that leaves the most of the box's
  cells valid (in front of the camera, inside the image, outside the self mask);
- `read(masks, noise)`: (N, H, W) bool inks -> (N, K) bool, every stroke's valid cells read through
  `GpuWristView` (Gaussian noise `noise` per image pixel, 0: none) and thresholded at `THRESHOLD`, in stroke order;
- `valid_share`: per stroke the share of its box's cells read; `poses`: the inspection poses (S, 6).
"""

import numpy as np
import torch

from ur3_draw.brush_learning.gpu_wrist_view import MARGIN_PX, GpuWristView, patch_px_for
from ur3_draw.runtime.paper_ink_map import THRESHOLD
from ur3_draw.runtime.wrist_geometry import WristGeometry

HEIGHTS_MM: tuple[float, ...] = (10.0, 20.0, 40.0)
OFFSET_STEP_MM: float = 5.0
OFFSET_MAX_MM: float = 80.0
PATCH_MM: float = 48.0  # the largest box side the image patch covers
PATCH_PX_PER_MM: float = 4.0


class PatternCamera:
    def __init__(self, geometry: WristGeometry, pen_yaw: float, px_per_mm: float, shape: tuple[int, int],
                 boxes: list[tuple[float, float, float, float]], noise: float, device: torch.device) -> None:
        self.device = device
        self.noise = noise
        h, w = shape
        self.views = {n: GpuWristView(geometry, pen_yaw, px_per_mm, patch_px_for(PATCH_MM, PATCH_PX_PER_MM), n,
                                      device) for n in {0.0, noise}}
        view = self.views[0.0]
        grid = np.arange(-OFFSET_MAX_MM, OFFSET_MAX_MM + 1e-9, OFFSET_STEP_MM)
        self.cells: list[torch.Tensor] = []
        self.index: list[tuple[slice, slice]] = []
        self.valid: list[torch.Tensor] = []
        poses = []
        shares = []
        for x0, y0, x1, y1 in boxes:
            c0, c1 = max(int(np.floor(x0 * px_per_mm)), 0), min(int(np.ceil(x1 * px_per_mm)), w)
            r0, r1 = max(int(np.floor(y0 * px_per_mm)), 0), min(int(np.ceil(y1 * px_per_mm)), h)
            cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            cells = torch.as_tensor(np.stack([(cc + 0.5) / px_per_mm, (rr + 0.5) / px_per_mm], -1),
                                    dtype=torch.float64, device=device)
            centre = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
            ox, oy, hh = np.meshgrid(grid, grid, np.asarray(HEIGHTS_MM))
            cand = np.zeros((ox.size, 6))
            cand[:, 0] = centre[0] + ox.ravel()
            cand[:, 1] = centre[1] + oy.ravel()
            cand[:, 2] = -hh.ravel()
            pose = torch.as_tensor(cand, dtype=torch.float64, device=device)
            r_cam, p_cam = view.camera(pose)
            batch_cells = cells[None].expand(len(pose), -1, -1, -1)
            uv, front = view.project(r_cam, p_cam, batch_cells)
            u, v = uv[..., 0], uv[..., 1]
            inside = front & (u >= 1.0) & (u <= view.width - 1.0) & (v >= 1.0) & (v <= view.height - 1.0)
            rows = torch.clamp(torch.floor(v).long(), 0, view.height - 1)
            cols = torch.clamp(torch.floor(u).long(), 0, view.width - 1)
            valid = inside & ~view.mask[rows, cols]
            limit = view.patch_px - 2 * MARGIN_PX - 2
            span_u = u.flatten(1).amax(1) - u.flatten(1).amin(1)
            span_v = v.flatten(1).amax(1) - v.flatten(1).amin(1)
            usable = inside.flatten(1).all(1) & (span_u < limit) & (span_v < limit)
            count = torch.where(usable, valid.flatten(1).sum(1), torch.zeros_like(valid.flatten(1).sum(1)))
            best = int(torch.argmax(count))
            poses.append(cand[best])
            self.cells.append(cells)
            self.index.append((slice(r0, r1), slice(c0, c1)))
            self.valid.append(valid[best])
            shares.append(float(valid[best].float().mean()))
        self.poses = np.asarray(poses)
        self.valid_share = shares

    @torch.no_grad()
    def read(self, masks: np.ndarray, noise: float) -> np.ndarray:
        view = self.views[noise]
        ink = torch.as_tensor(masks, device=self.device).to(torch.float32)
        n = len(ink)
        out = []
        for pose, cells, valid in zip(self.poses, self.cells, self.valid):
            p = torch.as_tensor(pose, dtype=torch.float64, device=self.device)[None].expand(n, -1)
            reading, _ = view.read(ink, p, cells[None].expand(n, -1, -1, -1))
            out.append((reading[:, valid] >= THRESHOLD).cpu().numpy())
        return np.concatenate(out, axis=1)
