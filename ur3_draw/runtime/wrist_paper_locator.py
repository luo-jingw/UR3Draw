"""The paper's in-plane pose from one wrist-camera image: the visible paper edges fitted to the paper's rectangle.

`WristPaperLocator(model, view, paper_top, centre_xy, size_xy)`, with the wrist view (`WristView`: camera pose from
the joints and the hand-eye transform, its self mask):
1. Paper pixels: grey (`rgb2gray`) above the Otsu threshold of the pixels outside the self mask; the largest
   4-connected component, its holes filled (the written ink inside the paper is not an edge of the paper).
2. Edge pixels: the component's boundary pixels at least `MARGIN_PX` away from the self mask and from the image
   border (those boundaries are where the view is cut off, not the paper's edges).
3. Each edge pixel's ray meets the paper-top plane (`WristView.camera_pose`, the pinhole of `WristView.project`).
4. The pose (x, y, theta) of the nominal rectangle (`size_xy` centred on `centre_xy`) whose edges pass nearest those
   points: robust least squares (`scipy.optimize.least_squares`, soft L1 of scale `LOSS_SCALE`) of each point's
   distance to the rectangle's outline, from the `guess` pose.
`locate(image, data, guess)` -> (pose, RMS distance of the inlier points (m), the number of edge points, and
whether the points span two edges: the pose is determined only when edge points lie on two non-parallel sides).
"""

import math

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, label
from scipy.optimize import least_squares
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import WristView

MARGIN_PX: int = 6
LOSS_SCALE: float = 0.0005  # m
STEP_PX: int = 2  # every second edge pixel
MIN_SIDE_POINTS: int = 30  # edge points near a side for it to count
SIDE_BAND: float = 0.003  # m: a point within this distance of a side belongs to it


class WristPaperLocator:
    def __init__(self, model: mujoco.MjModel, view: WristView, paper_top: float, centre_xy: np.ndarray,
                 size_xy: np.ndarray) -> None:
        self._model = model
        self._view = view
        self._paper_top = paper_top
        self._centre = np.asarray(centre_xy, dtype=float)
        self._half = np.asarray(size_xy, dtype=float) / 2.0
        self._valid = binary_erosion(~view.self_mask, np.ones((3, 3), bool), iterations=MARGIN_PX)
        self._valid[:MARGIN_PX] = False
        self._valid[-MARGIN_PX:] = False
        self._valid[:, :MARGIN_PX] = False
        self._valid[:, -MARGIN_PX:] = False

    def edge_points(self, image: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """(N, 2) world xy on the paper-top plane of the paper's visible edge pixels."""
        grey = rgb2gray(image)
        outside = ~self._view.self_mask
        bright = (grey > threshold_otsu(grey[outside])) & outside
        labels, n = label(bright)
        if n == 0:
            return np.zeros((0, 2))
        sizes = np.bincount(labels.ravel())[1:]
        paper = binary_fill_holes(labels == (int(np.argmax(sizes)) + 1))
        edge = paper & binary_dilation(~paper, np.ones((3, 3), bool)) & self._valid
        rows, cols = np.nonzero(edge)
        rows, cols = rows[::STEP_PX], cols[::STEP_PX]
        rotation, position = self._view.camera_pose(data)
        f = self._view.focal
        local = np.stack([(cols + 0.5 - 0.5 * self._view.width) / f, -(rows + 0.5 - 0.5 * self._view.height) / f,
                          -np.ones(len(rows))], -1)
        rays = local @ rotation.T
        t = (self._paper_top - position[2]) / rays[:, 2]
        return (position[None, :] + t[:, None] * rays)[:, :2]

    def _local(self, points: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """World points in the frame of the paper at `pose` (x, y, theta), centred."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        p = points - self._centre - pose[:2]
        return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], -1)

    def _distance(self, pose: np.ndarray, points: np.ndarray) -> np.ndarray:
        q = np.abs(self._local(points, pose))
        hx, hy = self._half
        outside = np.hypot(np.maximum(q[:, 0] - hx, 0.0), np.maximum(q[:, 1] - hy, 0.0))
        inside = np.minimum(hx - q[:, 0], hy - q[:, 1])
        return np.where((q[:, 0] <= hx) & (q[:, 1] <= hy), inside, outside)

    def locate(self, image: np.ndarray, data: mujoco.MjData,
               guess: SheetPose) -> tuple[SheetPose, float, int, bool]:
        points = self.edge_points(image, data)
        if len(points) < MIN_SIDE_POINTS:
            return guess, float("inf"), len(points), False
        fit = least_squares(self._distance, np.array([guess.x, guess.y, guess.theta]), args=(points,),
                            loss="soft_l1", f_scale=LOSS_SCALE)
        d = np.abs(self._distance(fit.x, points))
        inliers = d < 3.0 * LOSS_SCALE
        q = self._local(points[inliers], fit.x)
        hx, hy = self._half
        near_x = np.sum(np.abs(np.abs(q[:, 0]) - hx) < SIDE_BAND)  # on the sides across x
        near_y = np.sum(np.abs(np.abs(q[:, 1]) - hy) < SIDE_BAND)  # on the sides across y
        spans = bool(near_x >= MIN_SIDE_POINTS and near_y >= MIN_SIDE_POINTS)
        rms = float(np.sqrt(np.mean(d[inliers] ** 2))) if inliers.any() else float("inf")
        return SheetPose(float(fit.x[0]), float(fit.x[1]), float(fit.x[2])), rms, int(len(points)), spans
