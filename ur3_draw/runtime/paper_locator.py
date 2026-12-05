"""The paper's in-plane pose on the table from one `cam_high` image (`PaperSheet`'s pose, estimated).

`PaperLocator(model, view, paper_top, centre_xy, size_xy, camera_pose)`:
- `PaperView.corners(image)` detects the paper's four corners in the image, in the order of the raster corners
  (`PaperView.paper_corners`: raster (0, 0), (0, C), (R, C), (R, 0); rows along world +x, columns along world +y);
- each corner's ray from the camera meets the paper-top plane z = `paper_top`. The camera's pose is `camera_pose`
  (world rotation (3, 3), position (3,): the controller's estimate), or with None the fixed camera's pose in the state
  (`cam_xpos` / `cam_xmat`); its pinhole: the model's vertical field of view, principal point at the centre;
- the pose (x, y, theta) that takes the nominal corners (the paper of `size_xy` centred on `centre_xy`, axes along
  world x and y) onto the four points in the least-squares sense (2-D Procrustes without scale).
`locate(image, data)` returns the pose and the corners' residual (m, RMS).
"""

import math

import mujoco
import numpy as np

from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.paper_view import CAMERA, PaperView


class PaperLocator:
    def __init__(self, model: mujoco.MjModel, view: PaperView, paper_top: float, centre_xy: np.ndarray,
                 size_xy: np.ndarray, camera_pose: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        self._model = model
        self._camera_pose = camera_pose
        self._view = view
        self._camera = model.camera(CAMERA).id
        self._paper_top = paper_top
        self._centre = np.asarray(centre_xy, dtype=float)
        half = np.asarray(size_xy, dtype=float) / 2.0
        c = self._centre
        self.nominal = np.array([[c[0] - half[0], c[1] - half[1]], [c[0] - half[0], c[1] + half[1]],
                                 [c[0] + half[0], c[1] + half[1]], [c[0] + half[0], c[1] - half[1]]])

    def on_table(self, data: mujoco.MjData, corners_px: np.ndarray) -> np.ndarray:
        """(4, 2) image (x, y) px -> (4, 2) world xy on the paper-top plane."""
        height, width = self._view.size
        focal = 0.5 * height / math.tan(math.radians(float(self._model.cam_fovy[self._camera])) / 2.0)
        if self._camera_pose is None:
            rotation, origin = data.cam_xmat[self._camera].reshape(3, 3), data.cam_xpos[self._camera]
        else:
            rotation, origin = self._camera_pose
        local = np.stack([(corners_px[:, 0] - 0.5 * width) / focal, -(corners_px[:, 1] - 0.5 * height) / focal,
                          -np.ones(len(corners_px))], -1)
        rays = local @ rotation.T
        t = (self._paper_top - origin[2]) / rays[:, 2]
        return (origin[None, :] + t[:, None] * rays)[:, :2]

    def fit(self, points: np.ndarray) -> tuple[SheetPose, float]:
        """The pose taking the nominal corners onto (4, 2) world points, and the RMS residual (m)."""
        q = self.nominal - self.nominal.mean(0)
        p = points - points.mean(0)
        theta = math.atan2(float(np.sum(q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0])), float(np.sum(q * p)))
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        shift = points.mean(0) - self._centre - (self.nominal.mean(0) - self._centre) @ rot.T
        fitted = self._centre + shift + (self.nominal - self._centre) @ rot.T
        residual = float(np.sqrt(np.mean(np.sum((fitted - points) ** 2, axis=1))))
        return SheetPose(float(shift[0]), float(shift[1]), theta), residual

    def locate(self, image: np.ndarray, data: mujoco.MjData) -> tuple[SheetPose, float]:
        return self.fit(self.on_table(data, self._view.corners(image)))
