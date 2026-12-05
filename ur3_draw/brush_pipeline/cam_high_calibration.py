"""`cam_high`'s world pose fitted to known world points and their pixels (PnP), from the controller's pose as a guess.

`CamHighCalibrator(size, fovy_deg)` (image size, the model's vertical field of view; principal point at the centre):
- `project(pose, points)`: (N, 3) world points -> (N, 2) image (x, y) px through a pose (rotation (3, 3), position);
- `fit(pixels, points, guess)`: least squares of the reprojection (px) over a rotation vector applied to the guess's
  rotation and a position change. Weak priors (`PRIOR_ROT` rad and `PRIOR_POS` m per px of residual) hold the
  directions that a few coplanar points leave nearly free. Returns `CamHighFit`: the pose and the RMS reprojection
  error (px).
The points are the paper's four corners on its top (`PaperView.corners` order), from the wrist camera's hand-eye fit.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PRIOR_ROT: float = math.radians(5.0)
PRIOR_POS: float = 0.05


@dataclass(frozen=True)
class CamHighFit:
    pose: tuple[np.ndarray, np.ndarray]  # world rotation (3, 3), position (3,)
    rms_px: float


class CamHighCalibrator:
    def __init__(self, size: tuple[int, int], fovy_deg: float) -> None:
        self.height, self.width = size
        self.focal = 0.5 * self.height / math.tan(math.radians(fovy_deg) / 2.0)

    def project(self, pose: tuple[np.ndarray, np.ndarray], points: np.ndarray) -> np.ndarray:
        rotation, position = pose
        local = (np.asarray(points, dtype=float) - position) @ rotation
        depth = -local[:, 2]
        return np.stack([0.5 * self.width + self.focal * local[:, 0] / depth,
                         0.5 * self.height - self.focal * local[:, 1] / depth], -1)

    def fit(self, pixels: np.ndarray, points: np.ndarray, guess: tuple[np.ndarray, np.ndarray]) -> CamHighFit:
        r0, p0 = guess

        def pose_of(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return r0 @ Rotation.from_rotvec(x[:3]).as_matrix(), p0 + x[3:]

        def residuals(x: np.ndarray) -> np.ndarray:
            err = (self.project(pose_of(x), points) - pixels).ravel()
            return np.concatenate([err, x[:3] / PRIOR_ROT, x[3:] / PRIOR_POS])

        fit = least_squares(residuals, np.zeros(6), x_scale="jac")
        pose = pose_of(fit.x)
        err = self.project(pose, points) - pixels
        return CamHighFit(pose=pose, rms_px=float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))))
