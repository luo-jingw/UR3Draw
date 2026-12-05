"""The wrist camera's hand-eye transform fitted from depth and colour images of the paper at several arm poses.

`WristShot(flange_rotation, flange_position, image, depth)`: one pose, the flange pose from the joints' forward
kinematics, the colour image and the measured depth (m along the optical axis, NaN invalid; `DepthRenderer`).

`HandEyeCalibrator(size, focal, centre_xy, size_xy)` (image size, focal length px, the paper's nominal centre and
size, world m):
- `plane(shot, prior)`: the table-and-paper plane in the camera frame, n · P = h (|n| = 1, h > 0), RANSAC
  (`RANSAC_TOL`) over the valid depth pixels within `PLANE_WINDOW` of the `prior` plane (the controller's hand-eye
  and paper top: the floor and the objects on the table drop out), refined by least squares on the inliers;
- `robot_mask(shots)`: the pixels nearer than the plane by more than `ROBOT_GAP` (or without valid depth) in every
  shot, dilated by `MASK_DILATION` px: the robot itself, which rides with the camera;
- `edges(shot, plane, robot)`: the paper's edge pixels as `WristPaperLocator` finds them (Otsu bright component of
  the pixels outside the robot and within `ON_PLANE` of the plane, holes filled; boundary at least `MARGIN_PX` from
  the robot and the image border), each pixel's ray met with the measured plane: (N, 3) points in the camera frame,
  in measured depth units;
- `fit(shots, hand_eye, paper_top, guess)`: robust least squares (soft L1, scale `LOSS_SCALE`) over
  - the hand-eye rotation (a rotation vector applied to the given one) and position;
  - the paper's pose (x, y, theta from the nominal centre) and top height;
  - the depth scale s (measured / true).
  Each change is bounded (`BOUND_*`). Residuals:
  - each edge point taken to the world (P / s through the hand-eye and the flange pose): its distance to the paper's
    outline and its height above the paper top;
  - each shot's plane normal in the world: its horizontal components, times `NORMAL_WEIGHT` m.
  Returns `HandEyeFit`.
Camera frame: MuJoCo's (x right, y up, looking along -z); pixel (r, c) has the ray ((c + 0.5 - W / 2) / f,
-(r + 0.5 - H / 2) / f, -1), and depth z gives the point z times that ray.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

from ur3_draw.runtime.paper_sheet import SheetPose

RANSAC_TOL: float = 0.003  # m
PLANE_WINDOW: float = 0.02  # m around the prior plane
ON_PLANE: float = 0.004  # m
RANSAC_ITERATIONS: int = 300
ROBOT_GAP: float = 0.010  # m in front of the plane
MASK_DILATION: int = 2  # px
MARGIN_PX: int = 6
STEP_PX: int = 3  # every third edge pixel
LOSS_SCALE: float = 0.0005  # m
NORMAL_WEIGHT: float = 0.3  # m per unit of normal tilt
BOUND_ROT: float = 0.1  # rad, the hand-eye rotation change
BOUND_POS: float = 0.02  # m, the hand-eye position change
BOUND_SHIFT: float = 0.03  # m, the paper's shift from the guess
BOUND_TURN: float = 0.1  # rad, the paper's turn from the guess
BOUND_TOP: float = 0.005  # m, the paper top from the assumed one
BOUND_SCALE: float = 0.1  # log of the depth scale


@dataclass(frozen=True)
class WristShot:
    flange_rotation: np.ndarray
    flange_position: np.ndarray
    image: np.ndarray
    depth: np.ndarray


@dataclass(frozen=True)
class HandEyeFit:
    hand_eye: tuple[np.ndarray, np.ndarray]  # camera rotation (3, 3), position (3,) in the flange frame
    paper: SheetPose  # from the nominal centre
    paper_top: float  # m
    depth_scale: float  # measured / true
    rms: float  # m, inlier edge points' distance to the outline
    points: int
    self_mask: np.ndarray  # (H, W) bool


class HandEyeCalibrator:
    def __init__(self, size: tuple[int, int], focal: float, centre_xy: np.ndarray, size_xy: np.ndarray) -> None:
        self.height, self.width = size
        self.focal = focal
        self.centre = np.asarray(centre_xy, dtype=float)
        self.half = np.asarray(size_xy, dtype=float) / 2.0
        cols, rows = np.meshgrid(np.arange(self.width), np.arange(self.height))
        self.rays = np.stack([(cols + 0.5 - 0.5 * self.width) / focal, -(rows + 0.5 - 0.5 * self.height) / focal,
                              -np.ones(cols.shape)], -1)

    def prior_plane(self, shot: WristShot, hand_eye: tuple[np.ndarray, np.ndarray],
                    paper_top: float) -> tuple[np.ndarray, float]:
        r_c = shot.flange_rotation @ hand_eye[0]
        p_c = shot.flange_position + shot.flange_rotation @ hand_eye[1]
        n = -r_c.T @ np.array([0.0, 0.0, 1.0])
        return n, float(p_c[2] - paper_top)

    def plane(self, shot: WristShot, prior: tuple[np.ndarray, float], seed: int = 0) -> tuple[np.ndarray, float]:
        valid = np.isfinite(shot.depth) & (np.abs(shot.depth - self.plane_depth(prior)) < PLANE_WINDOW)
        points = (shot.depth[valid][:, None] * self.rays[valid])
        rng = np.random.default_rng(seed)
        sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
        best, best_count = None, -1
        for _ in range(RANSAC_ITERATIONS):
            a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            count = int(np.sum(np.abs(sample @ n - n @ a) < RANSAC_TOL))
            if count > best_count:
                best, best_count = (n, float(n @ a)), count
        n, h = best
        inliers = sample[np.abs(sample @ n - h) < RANSAC_TOL]
        centroid = inliers.mean(0)
        n = np.linalg.svd(inliers - centroid)[2][-1]
        h = float(n @ centroid)
        if h < 0.0:
            n, h = -n, -h
        return n, h

    def plane_depth(self, plane: tuple[np.ndarray, float]) -> np.ndarray:
        n, h = plane
        return h / (self.rays @ n)

    def robot_mask(self, shots: list[WristShot], planes: list[tuple[np.ndarray, float]]) -> np.ndarray:
        robot = np.ones((self.height, self.width), bool)
        for shot, plane in zip(shots, planes):
            near = ~np.isfinite(shot.depth) | (shot.depth < self.plane_depth(plane) - ROBOT_GAP)
            robot &= near
        return binary_dilation(robot, np.ones((3, 3), bool), iterations=MASK_DILATION)

    def edges(self, shot: WristShot, plane: tuple[np.ndarray, float], robot: np.ndarray) -> np.ndarray:
        grey = rgb2gray(shot.image)
        outside = ~robot & (np.abs(shot.depth - self.plane_depth(plane)) < ON_PLANE)
        bright = (grey > threshold_otsu(grey[outside])) & outside
        labels, n = label(bright)
        if n == 0:
            return np.zeros((0, 3))
        sizes = np.bincount(labels.ravel())[1:]
        paper = binary_fill_holes(labels == (int(np.argmax(sizes)) + 1))
        valid = binary_erosion(~robot, np.ones((3, 3), bool), iterations=MARGIN_PX)
        valid[:MARGIN_PX] = valid[-MARGIN_PX:] = False
        valid[:, :MARGIN_PX] = valid[:, -MARGIN_PX:] = False
        edge = paper & binary_dilation(~paper, np.ones((3, 3), bool)) & valid
        rows, cols = np.nonzero(edge)
        rows, cols = rows[::STEP_PX], cols[::STEP_PX]
        rays = self.rays[rows, cols]
        nrm, h = plane
        return rays * (h / (rays @ nrm))[:, None]

    def _outline(self, xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
        c, s = math.cos(pose[2]), math.sin(pose[2])
        p = xy - self.centre - pose[:2]
        q = np.abs(np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], -1))
        hx, hy = self.half
        outside = np.hypot(np.maximum(q[:, 0] - hx, 0.0), np.maximum(q[:, 1] - hy, 0.0))
        inside = np.minimum(hx - q[:, 0], hy - q[:, 1])
        return np.where((q[:, 0] <= hx) & (q[:, 1] <= hy), inside, outside)

    def fit(self, shots: list[WristShot], hand_eye: tuple[np.ndarray, np.ndarray], paper_top: float,
            guess: SheetPose) -> HandEyeFit:
        planes = [self.plane(s, self.prior_plane(s, hand_eye, paper_top), seed=k) for k, s in enumerate(shots)]
        robot = self.robot_mask(shots, planes)
        points = [self.edges(s, p, robot) for s, p in zip(shots, planes)]
        r0, t0 = hand_eye

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
            return r0 @ Rotation.from_rotvec(x[0:3]).as_matrix(), t0 + x[3:6], x[6:9], float(x[9]), math.exp(x[10])

        def residuals(x: np.ndarray) -> np.ndarray:
            r_x, t_x, pose, top, scale = unpack(x)
            out = []
            for shot, pts, (n, _) in zip(shots, points, planes):
                world = (pts / scale) @ (shot.flange_rotation @ r_x).T + shot.flange_rotation @ t_x \
                    + shot.flange_position
                out.append(self._outline(world[:, :2], pose))
                out.append(world[:, 2] - top)
                n_w = shot.flange_rotation @ r_x @ n
                out.append(NORMAL_WEIGHT * n_w[:2])
            return np.concatenate(out)

        x0 = np.zeros(11)
        x0[6:9] = [guess.x, guess.y, guess.theta]
        x0[9] = paper_top
        span = np.array([BOUND_ROT] * 3 + [BOUND_POS] * 3 + [BOUND_SHIFT] * 2 + [BOUND_TURN, BOUND_TOP, BOUND_SCALE])
        fit = least_squares(residuals, x0, bounds=(x0 - span, x0 + span), loss="soft_l1", f_scale=LOSS_SCALE,
                            x_scale="jac")
        r_x, t_x, pose, top, scale = unpack(fit.x)
        distances = []
        for shot, pts in zip(shots, points):
            world = (pts / scale) @ (shot.flange_rotation @ r_x).T + shot.flange_rotation @ t_x + shot.flange_position
            distances.append(np.abs(self._outline(world[:, :2], pose)))
        d = np.concatenate(distances)
        inliers = d < 3.0 * LOSS_SCALE
        rms = float(np.sqrt(np.mean(d[inliers] ** 2))) if inliers.any() else float("inf")
        return HandEyeFit(hand_eye=(r_x, t_x), paper=SheetPose(float(pose[0]), float(pose[1]), float(pose[2])),
                          paper_top=top, depth_scale=scale, rms=rms, points=int(len(d)), self_mask=robot)
