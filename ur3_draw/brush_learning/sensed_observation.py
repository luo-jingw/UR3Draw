"""The plan-residual policy's observation from what the real workcell measures (`PlanObserver`, C = 3 channels).

`SensedPlanObserver(canvas_px, canvas_px_per_mm, max_depth_mm, device, settings, geometry, pen_yaw, imaging)`:
- vector: the layout of `GpuPlanObserver.vector` (`plan_observation.py`), so that `plan_base_action` reads it as it
  does, with the 9-entry state replaced by what the sensors give:
  entry 0, the pressed flag, is the wrist sensor's normal force reading instead (N): stiffness x max(depth, 0)
  (`SensedSettings.stiffness`, N/mm, the brush contact model of `configs/brush_contact.json`) plus Gaussian noise of
  `force_noise` N per reading, the depth the state's (the brush's true depth: below a paper top higher than assumed
  it presses deeper than commanded); entries 1-5 (contact offset, bend direction, press level: the bristles' internal
  state, which no sensor gives) are 0; entries 6-8, the depth and the lean, are the pose's (joint encoders and the
  assumed paper height);
- context (B, 3, PATCH_PX, PATCH_PX) and fovea (B, 3, FOVEA_PX, FOVEA_PX): the wrist camera's ink reading
  (`GpuWristView`: `camera_noise` per image pixel), the glyph target (the task, cropped as `GpuPlanObserver` crops it)
  and the reading's validity (1 where the camera sees the paper and the self mask does not cover it), on the cells of
  the windows `GpuPlanObserver` uses (context 40 mm at 2 px/mm, fovea 16 mm at 4 px/mm, placed by the pose's xy).
The force noise draws from the observer's own generator (`SensedSettings.seed`). `imaging` (None: `geometry`) is the
camera mount that forms the images (`GpuWristView`'s `imaging`): a hand-eye calibration error when it differs from
`geometry`, the mount the cells are projected with.

For ablations `SensedSettings.sense_state` False keeps the simulator's 9-entry state, and `sense_camera` False keeps
the exact ink patches of `GpuPlanObserver` (2 channels); both True is the sensed observation.
"""

from dataclasses import asdict, dataclass

import torch

from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX, GpuPlanObserver
from ur3_draw.brush_learning.gpu_wrist_view import GpuWristView
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.runtime.wrist_geometry import WristGeometry

FOVEA_PX_PER_MM: float = 4.0
CONTEXT_IMAGE_PX: int = 112  # image pixels of the context's camera patch (40 mm at up to 2.6 px/mm)
FOVEA_IMAGE_PX: int = 48  # image pixels of the fovea's camera patch
FORCE: int = 0  # vector entry of the force reading
HIDDEN: slice = slice(1, 6)  # vector entries without a sensor
DEPTH: int = 6  # state entry of the depth
LEAN: slice = slice(7, 9)  # state entries of the lean


@dataclass(frozen=True)
class SensedSettings:
    stiffness: float = 0.203  # N/mm, the brush's normal stiffness
    force_noise: float = 0.08  # N per reading
    camera_noise: float = 0.05  # ink units per image pixel
    seed: int = 0
    sense_state: bool = True  # the force reading for the bristle state
    sense_camera: bool = True  # the wrist camera's patches for the exact ink

    def record(self) -> dict[str, float | bool]:
        return asdict(self)

    @property
    def channels(self) -> int:
        return 3 if self.sense_camera else 2


def cell_grid(pose: torch.Tensor, n: int, px_per_mm: float) -> torch.Tensor:
    """(B, 6) poses -> (B, n, n, 2) canvas mm (x, y) of the window's cell centres, placed as
    `GpuPlanObserver.patches` places its crops."""
    origin = torch.floor(pose[:, 0:2].detach().flip(-1) * px_per_mm).long() - n // 2  # (row, col)
    k = torch.arange(n, device=pose.device, dtype=torch.float64) + 0.5
    rows = (origin[:, 0:1].to(torch.float64) + k[None]) / px_per_mm  # (B, n) canvas y
    cols = (origin[:, 1:2].to(torch.float64) + k[None]) / px_per_mm  # (B, n) canvas x
    return torch.stack([cols[:, None, :].expand(-1, n, -1), rows[:, :, None].expand(-1, -1, n)], -1)


class SensedPlanObserver:
    def __init__(self, canvas_px: int, canvas_px_per_mm: float, max_depth_mm: float, device: torch.device,
                 settings: SensedSettings, geometry: WristGeometry, pen_yaw: float,
                 imaging: WristGeometry | None = None) -> None:
        self.base = GpuPlanObserver(canvas_px, canvas_px_per_mm, max_depth_mm, device)
        self.settings = settings
        self.channels = settings.channels
        self.context_view = GpuWristView(geometry, pen_yaw, canvas_px_per_mm, CONTEXT_IMAGE_PX,
                                         settings.camera_noise, device, imaging)
        self.fovea_view = GpuWristView(geometry, pen_yaw, canvas_px_per_mm, FOVEA_IMAGE_PX, settings.camera_noise,
                                       device, imaging)
        self.generator = torch.Generator(device=device).manual_seed(settings.seed)
        self.device = device

    def set_targets(self, targets: torch.Tensor) -> None:
        self.base.set_targets(targets)

    def sensed_state(self, state: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """(B, STATE_DIM) state with the force reading in entry 0 and the entries without a sensor zeroed."""
        out = state.clone()
        depth = state[:, DEPTH].to(pose.dtype).clamp_min(0.0)
        noise = torch.randn(len(pose), generator=self.generator, device=pose.device, dtype=pose.dtype)
        out[:, FORCE] = self.settings.stiffness * depth + self.settings.force_noise * noise
        out[:, HIDDEN] = 0.0
        out[:, DEPTH] = pose[:, 2]
        out[:, LEAN] = pose[:, 4:6]
        return out

    def observe(self, state: torch.Tensor, previous: torch.Tensor, rows: torch.Tensor, lengths: torch.Tensor,
                t: int | torch.Tensor, pose: torch.Tensor,
                ink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observed = self.sensed_state(state, pose) if self.settings.sense_state else state
        vector = self.base.vector(observed, previous, rows, lengths, t, pose)
        if not self.settings.sense_camera:
            context, fovea = self.base.patches(ink, pose)
            return vector, context, fovea
        targets_context, targets_fovea = self.base.patches(torch.zeros_like(ink), pose)
        c_ink, c_valid = self.context_view.read(ink, pose, cell_grid(pose, PATCH_PX, PATCH_PX_PER_MM))
        f_ink, f_valid = self.fovea_view.read(ink, pose, cell_grid(pose, FOVEA_PX, FOVEA_PX_PER_MM))
        context = torch.stack([c_ink, targets_context[:, 1], c_valid.to(c_ink.dtype)], 1)
        fovea = torch.stack([f_ink, targets_fovea[:, 1], f_valid.to(f_ink.dtype)], 1)
        return vector, context, fovea


def sensed_factory(settings: SensedSettings, geometry: WristGeometry, pen_yaw: float,
                   imaging: WristGeometry | None = None):
    """An `ObserverFactory` of `SensedPlanObserver`s."""
    def make(canvas_px: int, canvas_px_per_mm: float, max_depth_mm: float,
             device: torch.device) -> SensedPlanObserver:
        return SensedPlanObserver(canvas_px, canvas_px_per_mm, max_depth_mm, device, settings, geometry, pen_yaw,
                                  imaging)
    return make
