"""The wrist camera's reading of the brush's ink for a batch of brushes in torch (`WristView` on the GPU).

Frames: the canvas (mm, x right, y down, `canvas_frame.py`) and a metric frame W aligned with the world axes, origin
at the canvas origin on the paper top, metres: W = (canvas y, canvas x, height above the paper) / 1000 (world x =
canvas y, world y = canvas x, world z up).

Per brush, from the 6-axis canvas pose (x, y, depth mm, twist rad, canvas lean x, y rad):
1. Tip site: at (y, x, -depth) / 1000 in W, rotation R_site = R_lean(beta, phi) R_z(pen_yaw + twist) R_down
   (`ToolOrientation.quat`): R_down takes site x to world y, site y to world x, site z to world -z; the world lean
   vector is (canvas lean y, canvas lean x) (`pose6.world_lean_vector`), beta its norm, phi its angle; R_lean turns by
   beta about (-sin phi, cos phi, 0).
2. Camera: R_cam = R_site R_tc, p_cam = p_tip + R_site t_tc, with (R_tc, t_tc) the camera's fixed pose relative to the
   tip site (`WristGeometry`, from `WristView.tip_to_camera` of the scene).
3. The cells (canvas mm, on the paper) project through the pinhole of `WristView` (focal length `focal`, image
   `size`, image y down): (u, v) px. `valid`: in front of the camera, at least one pixel inside the image, outside the
   self mask at the nearest pixel.
4. The image the camera would take of the paper, over a square of `patch_px` pixels from (floor(min u) - 2,
   floor(min v) - 2) per brush: every pixel's `SUPERSAMPLE` x `SUPERSAMPLE` sub-pixel centres are back-projected onto
   the paper plane, the canvas ink is read there bilinearly (`grid_sample`, zeros outside the canvas) and averaged
   (the pixel's box filter), and Gaussian noise of `noise` (ink units) is added per pixel when `noise` > 0, the
   result clipped to [0, 1] as `WristCalibration.ink` clips.
5. Each cell reads that image bilinearly at (u, v), as `WristView.read` reads the render; 0 where not valid.
The reading is linear in the ink, so gradients reach soft ink.

`imaging` (a `WristGeometry`, None: `geometry`) is the camera mount that forms the image (step 4); the cells are
projected (steps 2-3, 5) with `geometry`, the mount the controller believes: with a hand-eye calibration error the
two differ. The self mask is `geometry`'s, fixed in the image.
"""

import math

import torch
import torch.nn.functional as F

from ur3_draw.runtime.wrist_geometry import WristGeometry

SUPERSAMPLE: int = 3
MARGIN_PX: int = 2


class GpuWristView:
    def __init__(self, geometry: WristGeometry, pen_yaw: float, canvas_px_per_mm: float, patch_px: int,
                 noise: float, device: torch.device, imaging: WristGeometry | None = None) -> None:
        self.height, self.width = geometry.size
        self.focal = float(geometry.focal)
        self.r_tc = torch.as_tensor(geometry.tip_rotation, dtype=torch.float64, device=device)
        self.t_tc = torch.as_tensor(geometry.tip_position, dtype=torch.float64, device=device)
        mount = geometry if imaging is None else imaging
        self.r_image = torch.as_tensor(mount.tip_rotation, dtype=torch.float64, device=device)
        self.t_image = torch.as_tensor(mount.tip_position, dtype=torch.float64, device=device)
        self.exact = imaging is None
        self.mask = torch.as_tensor(geometry.self_mask, dtype=torch.bool, device=device)
        self.pen_yaw = float(pen_yaw)
        self.px_per_mm = float(canvas_px_per_mm)
        self.patch_px = int(patch_px)
        self.noise = float(noise)
        self.device = device
        down = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
        self.r_down = down.to(device)

    def camera(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 6) canvas poses -> camera rotation (B, 3, 3) and position (B, 3) in W (module docstring 1-2)."""
        r_site, tip = self._site(pose)
        return r_site @ self.r_tc, tip + (r_site @ self.t_tc[:, None])[..., 0]

    def imaging_camera(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The camera of the mount that forms the image (`imaging`)."""
        r_site, tip = self._site(pose)
        return r_site @ self.r_image, tip + (r_site @ self.t_image[:, None])[..., 0]

    def _site(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 6) canvas poses -> tip-site rotation (B, 3, 3) and position (B, 3) in W."""
        p = pose.to(torch.float64)
        b = len(p)
        yaw = self.pen_yaw + p[:, 3]
        c, s = torch.cos(yaw), torch.sin(yaw)
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        r_z = torch.stack([torch.stack([c, -s, zero], -1), torch.stack([s, c, zero], -1),
                           torch.stack([zero, zero, one], -1)], 1)
        lean = torch.stack([p[:, 5], p[:, 4]], -1)  # world lean vector
        beta = torch.sqrt(lean[:, 0] ** 2 + lean[:, 1] ** 2)
        phi = torch.atan2(lean[:, 1], lean[:, 0])
        axis = torch.stack([-torch.sin(phi), torch.cos(phi), zero], -1)
        k = torch.zeros(b, 3, 3, dtype=torch.float64, device=p.device)
        k[:, 0, 2], k[:, 1, 2] = axis[:, 1], -axis[:, 0]
        k[:, 2, 0], k[:, 2, 1] = -axis[:, 1], axis[:, 0]
        eye = torch.eye(3, dtype=torch.float64, device=p.device).expand(b, 3, 3)
        r_lean = eye + torch.sin(beta)[:, None, None] * k + (1.0 - torch.cos(beta))[:, None, None] * (k @ k)
        r_site = r_lean @ r_z @ self.r_down
        tip = torch.stack([p[:, 1], p[:, 0], -p[:, 2]], -1) / 1000.0
        return r_site, tip

    def project(self, r_cam: torch.Tensor, p_cam: torch.Tensor, cells_mm: torch.Tensor) -> tuple[torch.Tensor,
                                                                                                    torch.Tensor]:
        """(B, ..., 2) canvas mm on the paper -> (B, ..., 2) image (u, v) px, (B, ...) in front."""
        b = len(cells_mm)
        flat = cells_mm.reshape(b, -1, 2).to(torch.float64)
        points = torch.stack([flat[..., 1], flat[..., 0], torch.zeros_like(flat[..., 0])], -1) / 1000.0
        local = (points - p_cam[:, None]) @ r_cam  # camera frame
        depth = -local[..., 2]
        front = depth > 1e-6
        safe = torch.where(front, depth, torch.ones_like(depth))
        u = 0.5 * self.width + self.focal * local[..., 0] / safe
        v = 0.5 * self.height - self.focal * local[..., 1] / safe
        shape = cells_mm.shape[:-1]
        return torch.stack([u, v], -1).reshape(*shape, 2), front.reshape(shape)

    def _image(self, ink: torch.Tensor, r_cam: torch.Tensor, p_cam: torch.Tensor, u0: torch.Tensor,
               v0: torch.Tensor) -> torch.Tensor:
        """(B, P, P) the paper's ink as imaged by pixels u0 + i, v0 + j (module docstring 4)."""
        n = self.patch_px
        sub = (torch.arange(SUPERSAMPLE, dtype=torch.float64, device=ink.device) + 0.5) / SUPERSAMPLE
        grid = torch.arange(n, dtype=torch.float64, device=ink.device)
        fine = (grid[:, None] + sub[None, :]).reshape(-1)  # (n * S,) pixel-relative offsets
        u = u0[:, None, None] + fine[None, None, :]
        v = v0[:, None, None] + fine[None, :, None]
        ray = torch.stack([(u - 0.5 * self.width) / self.focal + 0.0 * v,
                           -(v - 0.5 * self.height) / self.focal + 0.0 * u,
                           -torch.ones_like(u + v)], -1)  # (B, nS, nS, 3) camera frame
        world = ray @ r_cam.transpose(1, 2)[:, None]  # rows: ray in W
        t = -p_cam[:, None, None, 2] / world[..., 2]
        hit = p_cam[:, None, None] + t[..., None] * world
        canvas_x, canvas_y = hit[..., 1] * 1000.0, hit[..., 0] * 1000.0
        h, w = ink.shape[1], ink.shape[2]
        gx = canvas_x * self.px_per_mm / w * 2.0 - 1.0
        gy = canvas_y * self.px_per_mm / h * 2.0 - 1.0
        sample = F.grid_sample(ink[:, None].to(torch.float32), torch.stack([gx, gy], -1).to(torch.float32),
                               mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        image = F.avg_pool2d(sample[:, None], SUPERSAMPLE)[:, 0]
        if self.noise > 0.0:
            image = (image + self.noise * torch.randn_like(image)).clamp(0.0, 1.0)
        return image

    def read(self, ink: torch.Tensor, pose: torch.Tensor, cells_mm: torch.Tensor) -> tuple[torch.Tensor,
                                                                                            torch.Tensor]:
        """(B, H, W) canvas ink in [0, 1], (B, 6) poses, (B, n, n, 2) cell centres in canvas mm -> ink (B, n, n)
        float32, valid (B, n, n) bool."""
        r_cam, p_cam = self.camera(pose.detach())
        uv, front = self.project(r_cam, p_cam, cells_mm)
        u, v = uv[..., 0], uv[..., 1]
        inside = front & (u >= 1.0) & (u <= self.width - 1.0) & (v >= 1.0) & (v <= self.height - 1.0)
        rows = torch.clamp(torch.floor(v).long(), 0, self.height - 1)
        cols = torch.clamp(torch.floor(u).long(), 0, self.width - 1)
        valid = inside & ~self.mask[rows, cols]
        flat_u = u.reshape(len(u), -1)
        flat_v = v.reshape(len(v), -1)
        u0 = torch.floor(flat_u.min(1).values) - MARGIN_PX
        v0 = torch.floor(flat_v.min(1).values) - MARGIN_PX
        if bool(((flat_u.max(1).values - u0) > self.patch_px - 1).any()
                or ((flat_v.max(1).values - v0) > self.patch_px - 1).any()):
            raise ValueError(f"cells span more than patch_px {self.patch_px} image pixels")
        r_img, p_img = (r_cam, p_cam) if self.exact else self.imaging_camera(pose.detach())
        image = self._image(ink, r_img, p_img, u0, v0)
        gx = (u - u0[:, None, None]) / self.patch_px * 2.0 - 1.0
        gy = (v - v0[:, None, None]) / self.patch_px * 2.0 - 1.0
        cells = F.grid_sample(image[:, None], torch.stack([gx, gy], -1).to(torch.float32), mode="bilinear",
                              padding_mode="border", align_corners=False)[:, 0]
        return torch.where(valid, cells, torch.zeros_like(cells)), valid


def patch_px_for(window_mm: float, px_per_mm_max: float) -> int:
    """Image pixels a square image patch needs for a window of `window_mm` at most `px_per_mm_max` px/mm."""
    return int(math.ceil(window_mm * px_per_mm_max)) + 2 * MARGIN_PX + 2
