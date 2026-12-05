"""The camera calibration at the start of a sheet run: the wrist camera's hand-eye transform, then `cam_high`'s pose.

`SheetCameraCalibration(session, depth)` (`SheetSession`; `DepthRenderer` of the wrist camera) and `run()`:
1. Hand-eye shots: over the four points `SHOT_SPREAD` from the paper's centre along both axes, twice each, in turn:
   - the tool tip at the heights of `SHOT_HEIGHTS` above the assumed paper top;
   - the yaw at the offsets of `YAW_OFFSETS` from the pen yaw;
   - the handle leaned `LEAN` towards the azimuths of `LEAN_TURNS` from the paper's centre.
   The rotations about different axes make the hand-eye position observable apart from the paper's pose. At each,
   after `SETTLE_ROWS` rows: the wrist camera's colour image and measured depth, and the flange pose from the joints
   (`WristShot`).
2. `HandEyeCalibrator.fit` from the controller's hand-eye (`session.hand_eye`), the assumed paper top and the nominal
   paper pose.
3. `cam_high` image with the tip `HOVER_HEIGHT` above the paper's centre; `PaperView.corners`; the corners' world
   points from the fitted paper pose and top; `CamHighCalibrator.fit` from the controller's `cam_high` pose.
4. The wrist geometry of the fitted hand-eye: the camera in the tool-tip frame (the brush held as now), the self mask
   from the depth (`HandEyeFit.self_mask`); `session.set_cameras` with the fitted poses.
Returns `CameraCalibrationResult`. Nothing is written on the paper.
`refit_cam_high(result, paper_top)`: the PnP again with the corners on another paper top (a calibrated one), handed
to the session with the fitted hand-eye and wrist geometry.
"""

import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from ur3_draw.brush_pipeline.cam_high_calibration import CamHighCalibrator, CamHighFit
from ur3_draw.brush_pipeline.hand_eye_calibration import HandEyeCalibrator, HandEyeFit, WristShot
from ur3_draw.brush_pipeline.sheet_session import SheetSession
from ur3_draw.brush_pipeline.sheet_writer import HOVER_HEIGHT, SETTLE_ROWS, SURVEY
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.depth_renderer import DepthRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_view import FLANGE
from ur3_draw.scene.scene_factory import DRAWING_ARM

SHOT_HEIGHTS: tuple[float, ...] = (0.12, 0.18)  # m above the assumed paper top
SHOT_SPREAD: tuple[float, float] = (0.04, 0.03)  # m from the paper's centre
YAW_OFFSETS: tuple[float, ...] = tuple(math.radians(v) for v in (-60.0, -20.0, 20.0, 60.0))
LEAN: float = math.radians(20.0)
LEAN_TURNS: tuple[float, ...] = tuple(math.radians(v) for v in (180.0, 90.0, 0.0, -90.0))


@dataclass(frozen=True)
class CameraCalibrationResult:
    hand_eye: HandEyeFit
    cam_high: CamHighFit
    shots: list[WristShot]
    cam_high_image: np.ndarray
    corners_px: np.ndarray
    corners_world: np.ndarray


class SheetCameraCalibration:
    def __init__(self, session: SheetSession, depth: DepthRenderer) -> None:
        self.session = session
        self.depth = depth

    def shot_poses(self) -> list[tuple[np.ndarray, ToolOrientation]]:
        cell = self.session.cell
        centre = np.asarray(cell.paper_centre, dtype=float)
        half = np.asarray(SHOT_SPREAD)
        poses = []
        k = 0
        for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
            xy = centre + np.array([sx * half[0], sy * half[1]])
            towards = math.atan2(centre[1] - xy[1], centre[0] - xy[0])
            for _ in range(2):
                height = SHOT_HEIGHTS[k % len(SHOT_HEIGHTS)]
                yaw = cell.canvas.pen_yaw + YAW_OFFSETS[k % len(YAW_OFFSETS)]
                azimuth = towards + LEAN_TURNS[(k // 2) % len(LEAN_TURNS)]
                poses.append((np.array([xy[0], xy[1], cell.paper_top + height]), ToolOrientation(yaw, LEAN, azimuth)))
                k += 1
        return poses

    def _settle(self, tip: np.ndarray, orientation: ToolOrientation) -> None:
        writer = self.session.writer
        writer.transit(tip, orientation)
        writer.run(np.repeat(tip[None], SETTLE_ROWS, axis=0), [orientation] * SETTLE_ROWS)
        model, data = self.session.model, self.session.data
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        self.session.survey_renderer.upload_texture(self.session.rig.scene.paper_texture_id)

    def shoot(self) -> list[WristShot]:
        s = self.session
        flange = s.model.body(f"{DRAWING_ARM}/{FLANGE}").id
        shots = []
        for tip, orientation in self.shot_poses():
            self._settle(tip, orientation)
            shots.append(WristShot(flange_rotation=s.data.xmat[flange].reshape(3, 3).copy(),
                                   flange_position=s.data.xpos[flange].copy(),
                                   image=s.survey_renderer.render(s.data, WRIST_CAMERA),
                                   depth=self.depth.measure(s.data)))
        return shots

    def corners_world(self, fit: HandEyeFit, paper_top: float | None = None) -> np.ndarray:
        centre = np.asarray(self.session.cell.paper_centre, dtype=float)
        nominal = self.session.locator.nominal
        c, sn = math.cos(fit.paper.theta), math.sin(fit.paper.theta)
        xy = centre + np.array([fit.paper.x, fit.paper.y]) + (nominal - centre) @ np.array([[c, -sn], [sn, c]]).T
        top = fit.paper_top if paper_top is None else paper_top
        return np.concatenate([xy, np.full((4, 1), top)], axis=1)

    def run(self) -> CameraCalibrationResult:
        s = self.session
        s.writer.phase = SURVEY
        shots = self.shoot()
        geometry = s.geometry
        calibrator = HandEyeCalibrator(geometry.size, geometry.focal, s.cell.paper_centre, s.size_xy)
        hand_eye = calibrator.fit(shots, s.hand_eye, s.cell.paper_top, SheetPose(0.0, 0.0, 0.0))
        centre = np.asarray(s.cell.paper_centre, dtype=float)
        self._settle(np.array([centre[0], centre[1], s.cell.paper_top + HOVER_HEIGHT]), s.writer.vertical)
        image = s.survey_renderer.render(s.data, CAM_HIGH)
        pixels = s.view.corners(image)
        points = self.corners_world(hand_eye)
        cam_high = CamHighCalibrator(s.view.size, float(s.model.cam_fovy[s.model.camera(CAM_HIGH).id])).fit(
            pixels, points, s.cam_high_pose)
        site = s.model.site(f"{DRAWING_ARM}/pen_tip").id
        flange = s.model.body(f"{DRAWING_ARM}/{FLANGE}").id
        r_s, p_s = s.data.site_xmat[site].reshape(3, 3), s.data.site_xpos[site]
        r_f, p_f = s.data.xmat[flange].reshape(3, 3), s.data.xpos[flange]
        r_x, t_x = hand_eye.hand_eye
        fitted = replace(geometry, tip_rotation=r_s.T @ r_f @ r_x, tip_position=r_s.T @ (p_f + r_f @ t_x - p_s),
                         self_mask=hand_eye.self_mask)
        s.set_cameras(cam_high.pose, hand_eye.hand_eye, fitted)
        return CameraCalibrationResult(hand_eye=hand_eye, cam_high=cam_high, shots=shots, cam_high_image=image,
                                       corners_px=pixels, corners_world=points)

    def refit_cam_high(self, result: CameraCalibrationResult, paper_top: float) -> CamHighFit:
        s = self.session
        points = self.corners_world(result.hand_eye, paper_top)
        cam_high = CamHighCalibrator(s.view.size, float(s.model.cam_fovy[s.model.camera(CAM_HIGH).id])).fit(
            result.corners_px, points, result.cam_high.pose)
        s.set_cameras(cam_high.pose, s.hand_eye, s.geometry)
        return cam_high
