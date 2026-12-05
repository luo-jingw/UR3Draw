"""The wrist D405's view of the paper, read onto a grid of paper points (the brush's ink around the handle).

`WristView(model, arm, size, paper_top, calibration, self_mask, hand_eye)` reads one rendered `<arm>/wrist_cam`
image:
- Camera pose: the flange body `<arm>/tool0` in the state (forward kinematics of the joints) times the hand-eye
  transform, the camera's fixed pose relative to the flange (`hand_eye`): the given estimate (rotation (3, 3),
  position (3,) in the flange frame), or with None the model's. The camera looks along
  its -z axis, image right is its +x, image up its +y (MuJoCo's convention).
- Pinhole: focal length f = (H / 2) / tan(fovy / 2) px, square pixels, principal point at the image centre; image
  coordinates (x right, y down) have their origin at the top-left corner, pixel (row r, column c) centred at
  (c + 0.5, r + 0.5).
- `read(image, data, points)`: each paper point (world xy on the paper top `paper_top`) is projected and its grey
  (`WristCalibration.grey`) read bilinearly; `inside` is a point in front of the camera whose projection lies at least
  one pixel inside the image; `valid` is `inside` and outside the self mask (the nearest pixel).
  Ink coverage = clip((paper_grey - grey) / (paper_grey - ink_grey), 0, 1) with the grey of blank paper and of full
  ink (`WristCalibration`).
- `WristCalibration.grey(image)`: the luminance (0.2125 R + 0.7154 G + 0.0721 B, as `skimage.color.rgb2gray`) of the
  image's values, or with `linear_light` of the values decoded from sRGB to linear intensity. A camera that integrates
  light linearly and encodes the result in sRGB (a real camera, Isaac Sim's renderer) mixes ink and paper linearly in
  the decoded intensity: within a pixel that a stroke's edge crosses, coverage is linear there, not in the encoded
  value. MuJoCo's renderer mixes the encoded texture values, so its calibration keeps them.
- `tip_to_camera(model, data, arm)`: the camera's pose relative to the tool-tip site, for models that place the
  camera from the tool pose (`GpuWristView`).
- Self mask (`wrist_mask.py`): the image pixels that show the robot itself (gripper, D405 bracket, handle, tuft at
  rest). The camera is fixed to the flange, so these pixels do not change with the arm's pose.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.ndimage import map_coordinates
from skimage.color import rgb2gray

FLANGE: str = "tool0"
WRIST_CAMERA: str = "wrist_cam"
LUMA: np.ndarray = np.array([0.2125, 0.7154, 0.0721])
_CODES = np.arange(256) / 255.0
SRGB_TO_LINEAR: np.ndarray = np.where(_CODES <= 0.04045, _CODES / 12.92, ((_CODES + 0.055) / 1.055) ** 2.4)


@dataclass(frozen=True)
class WristCalibration:
    paper_grey: float  # grey of blank paper in the wrist image
    ink_grey: float  # grey of full ink
    linear_light: bool = False  # grey of the sRGB-decoded linear intensity

    def __post_init__(self) -> None:
        if not 0.0 <= self.ink_grey < self.paper_grey <= 1.0:
            raise ValueError(f"ink grey {self.ink_grey}, paper grey {self.paper_grey}: expected 0 <= ink < paper <= 1")

    def ink(self, grey: np.ndarray) -> np.ndarray:
        return np.clip((self.paper_grey - grey) / (self.paper_grey - self.ink_grey), 0.0, 1.0)

    def grey(self, image: np.ndarray) -> np.ndarray:
        """(H, W) float64 grey of an (H, W, 3) uint8 image."""
        if self.linear_light:
            return SRGB_TO_LINEAR[image] @ LUMA
        return rgb2gray(image)


@dataclass(frozen=True)
class WristPatch:
    ink: np.ndarray  # (...) ink coverage in [0, 1] at the points (0 where not inside)
    inside: np.ndarray  # (...) bool: in front of the camera, projected inside the image
    valid: np.ndarray  # (...) bool: inside and outside the self mask


class WristView:
    def __init__(self, model: mujoco.MjModel, arm: str, size: tuple[int, int], paper_top: float,
                 calibration: WristCalibration, self_mask: np.ndarray,
                 hand_eye: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        height, width = size
        if self_mask.shape != (height, width):
            raise ValueError(f"self mask {self_mask.shape}, expected {(height, width)}")
        self.height, self.width = height, width
        self._flange = model.body(f"{arm}/{FLANGE}").id
        self._camera = model.camera(f"{arm}/{WRIST_CAMERA}").id
        self.focal = 0.5 * height / np.tan(np.radians(float(model.cam_fovy[self._camera])) / 2.0)
        self._paper_top = paper_top
        self.calibration = calibration
        self._self_mask = self_mask
        self.hand_eye = WristView.hand_eye_of(model, arm) if hand_eye is None else hand_eye

    @property
    def self_mask(self) -> np.ndarray:
        """(H, W) bool: the pixels that show the robot itself."""
        return self._self_mask

    @staticmethod
    def hand_eye_of(model: mujoco.MjModel, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """Camera rotation (3, 3) and position (3,) in the flange frame, from the model at `qpos0`."""
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        flange = model.body(f"{arm}/{FLANGE}").id
        camera = model.camera(f"{arm}/{WRIST_CAMERA}").id
        r_f = data.xmat[flange].reshape(3, 3)
        r_c = data.cam_xmat[camera].reshape(3, 3)
        return r_f.T @ r_c, r_f.T @ (data.cam_xpos[camera] - data.xpos[flange])

    @staticmethod
    def tip_to_camera(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """Camera rotation (3, 3) and position (3,) in the frame of the tool-tip site `<arm>/pen_tip`, in the state
        (the gripper holding the tool)."""
        site = model.site(f"{arm}/pen_tip").id
        camera = model.camera(f"{arm}/{WRIST_CAMERA}").id
        r_s = data.site_xmat[site].reshape(3, 3)
        return r_s.T @ data.cam_xmat[camera].reshape(3, 3), r_s.T @ (data.cam_xpos[camera] - data.site_xpos[site])

    def camera_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """World rotation (3, 3) and position (3,) of the camera from the flange pose and the hand-eye transform."""
        r_f = data.xmat[self._flange].reshape(3, 3)
        rotation, position = self.hand_eye
        return r_f @ rotation, data.xpos[self._flange] + r_f @ position

    def project(self, data: mujoco.MjData, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) world points -> (..., 2) image (x, y) px, (...) in front of the camera."""
        rotation, position = self.camera_pose(data)
        local = (np.asarray(points, dtype=float) - position) @ rotation  # camera frame
        depth = -local[..., 2]
        front = depth > 1e-6
        safe = np.where(front, depth, 1.0)
        x = 0.5 * self.width + self.focal * local[..., 0] / safe
        y = 0.5 * self.height - self.focal * local[..., 1] / safe
        return np.stack([x, y], axis=-1), front

    def paper_points(self, xy_world: np.ndarray) -> np.ndarray:
        """(..., 2) world xy -> (..., 3) points on the paper top."""
        xy = np.asarray(xy_world, dtype=float)
        return np.concatenate([xy, np.full(xy.shape[:-1] + (1,), self._paper_top)], axis=-1)

    def read(self, image: np.ndarray, data: mujoco.MjData, xy_world: np.ndarray) -> WristPatch:
        """(H, W, 3) uint8 wrist image, the state it was rendered in, (..., 2) world xy on the paper -> patch."""
        if image.shape != (self.height, self.width, 3) or image.dtype != np.uint8:
            raise ValueError(f"image {image.shape} {image.dtype}, expected {(self.height, self.width, 3)} uint8")
        px, front = self.project(data, self.paper_points(xy_world))
        x, y = px[..., 0], px[..., 1]
        inside = front & (x >= 1.0) & (x <= self.width - 1.0) & (y >= 1.0) & (y <= self.height - 1.0)
        grey = map_coordinates(self.calibration.grey(image), [y.reshape(-1) - 0.5, x.reshape(-1) - 0.5], order=1,
                               mode="nearest").reshape(x.shape)
        rows = np.clip(np.floor(y).astype(np.int64), 0, self.height - 1)
        cols = np.clip(np.floor(x).astype(np.int64), 0, self.width - 1)
        valid = inside & ~self._self_mask[rows, cols]
        ink = np.where(inside, self.calibration.ink(grey), 0.0)
        return WristPatch(ink=ink, inside=inside, valid=valid)
