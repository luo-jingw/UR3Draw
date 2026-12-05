"""The UR3 writing strokes on a sheet it locates by camera from hover points, with moves to the ink station.

`SheetWriter(rig, cell, locator, wrist_locator, survey_renderer, frame_every, on_frame)` drives the right arm of a brush
rig through `PenIK` and `UR3DrawingEnv.step` (the scene's servos), one world tool-tip target and `ToolOrientation` per
row; the IK warm start is the previous row's solution. Every `frame_every`-th row `on_frame(row)` is called (the run's
video).

- `start(target, orientation)`: reset the environment at the IK solution of a first target (from seeds);
- `run(targets, orientations)`: rows of targets and orientations (a tool lean in any row lets the ink read the lean
  from then on, as `ArmBrushStepper` does);
- `transit(target, orientation)`: from the current tip straight up to `CLEARANCE` above the paper top, across, and
  down to `target`, at most `STEP_XY` across and `STEP_Z` up or down per row, the orientation of the target;
- `survey(at_xy, guess, max_residual)`: the hover points of `survey_points` in order, until one locates the paper:
  transit there (tool vertical at the canvas yaw), `SETTLE_ROWS` rows held, then `cam_high` (1920 x 1080) and the wrist
  camera (1280 x 720) rendered by `survey_renderer` (the paper texture uploaded first). The paper is located by
  `cam_high` (`PaperLocator`) when its corners are found with a residual below `max_residual`
  (`MAX_CORNER_RESIDUAL` by default; a paper top off the assumed one adds to the residual, so a survey before the
  paper height is calibrated takes a looser bound); otherwise by the wrist camera
  (`WristPaperLocator`, from `guess`) when its edge points span two sides of the paper and its pose lies within
  `MAX_JUMP` and `MAX_TURN` of `guess` (the last estimate: the paper moves little between strokes); otherwise the next
  point, and after the last a `ValueError`. Returns a `SurveyResult`: the pose used, its source, both readings, the
  points tried and the `cam_high` image.
- `survey_points(at_xy)`: `HOVER_HEIGHT` above `at_xy` (the next stroke's start), `HIGH_HOVER` above it, and
  `HOVER_HEIGHT` above the paper's side towards the arm's base (painter x `BASE_SIDE_X`, the y of `at_xy`), where
  the arm stays out of `cam_high`'s view of the paper's outline.
  Over the paper the arm hides part of the paper from `cam_high`, and the wrist camera, looking ahead of the
  gripper, sees the paper's edges there (`docs/brush_pipeline.md` → Hover localization);
- `visit_ink(station)`: the rows of `visit_targets` from the current tip (tool vertical at the canvas yaw), then
  `BrushInk.reset_bristles()`: the dip and wipe leave the bristles straight.
`rows` counts the rows run since `start`; `tip()` is the simulated tool-tip site. `phase` names what the arm is
doing (`SURVEY`, `INK`, or what the caller sets, e.g. `WRITE`), for the run's video.
"""

import math
from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from ur3_draw.brush_pipeline.ink_visit import visit_targets
from ur3_draw.config.ink_station_config import InkStationConfig
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.image_renderer import ImageRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.paper_locator import PaperLocator
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.runtime.wrist_paper_locator import WristPaperLocator

HOVER_HEIGHT: float = 0.12  # m above the paper top, where the paper is located before a stroke
HIGH_HOVER: float = 0.18  # m above the paper top, the second point tried
BASE_SIDE_X: float = 0.17  # m, painter x of the third point: over the paper's side towards the arm's base
SETTLE_ROWS: int = 10
CLEARANCE: float = 0.02  # m above the paper top for transits
STEP_XY: float = 0.008  # m per row across
STEP_Z: float = 0.005  # m per row up or down
MAX_CORNER_RESIDUAL: float = 0.001  # m, cam_high corners trusted below it
COARSE_RESIDUAL: float = 0.004  # m, the bound before the paper height is calibrated, or for a run's first survey
MAX_JUMP: float = 0.003  # m, a wrist estimate is trusted within this of the last estimate
MAX_TURN: float = math.radians(1.0)  # rad, and within this turn
CAM_HIGH_SOURCE: str = "cam_high"
WRIST_SOURCE: str = "wrist"
WRITE: str = "write"
SURVEY: str = "survey"
INK: str = "ink"


@dataclass(frozen=True)
class SurveyResult:
    pose: SheetPose  # the pose used
    source: str  # CAM_HIGH_SOURCE or WRIST_SOURCE
    cam_high: SheetPose | None  # None when the corners were not found
    cam_high_residual: float  # m, inf when not found
    wrist: SheetPose
    wrist_rms: float  # m
    wrist_two_sides: bool
    tried: int  # hover points tried
    image: np.ndarray  # the cam_high image


class SheetWriter:
    def __init__(self, rig: DrawingRig, cell: Workcell, locator: PaperLocator, wrist_locator: WristPaperLocator,
                 survey_renderer: ImageRenderer, frame_every: int, on_frame: Callable[[int], None]) -> None:
        if not isinstance(rig.ink, BrushInk):
            raise TypeError("the sheet writer needs the brush rig")
        self.rig = rig
        self.cell = cell
        self.ink: BrushInk = rig.ink
        self.locator = locator
        self.wrist_locator = wrist_locator
        self.renderer = survey_renderer
        self.frame_every = frame_every
        self.on_frame = on_frame
        self._warm = np.zeros(6)
        self._leaned = False
        self.rows = 0
        self.unconverged = 0
        self.unconverged_by_phase: dict[str, int] = {}
        self._tip_site = rig.scene.arm_scene.right.pen_tip_site_id
        self.vertical = ToolOrientation(cell.canvas.pen_yaw, 0.0, 0.0)
        self.phase = WRITE

    def tip(self) -> np.ndarray:
        return self.rig.env.data.site_xpos[self._tip_site].copy()

    def start(self, target: np.ndarray, orientation: ToolOrientation) -> None:
        first = self.rig.ik.solve_from_seeds(target, orientation.quat())
        self.rig.env.reset(first.q)
        self._warm = first.q
        self._leaned = orientation.lean > 0.0
        self.rows = 0

    def run(self, targets: np.ndarray, orientations: list[ToolOrientation]) -> None:
        for target, orientation in zip(targets, orientations):
            self._leaned = self._leaned or orientation.lean > 0.0
            result = self.rig.ik.solve(np.asarray(target, dtype=float), orientation.quat(), self._warm)
            if not result.converged:
                self.unconverged += 1
                self.unconverged_by_phase[self.phase] = self.unconverged_by_phase.get(self.phase, 0) + 1
            self._warm = result.q
            self.rig.env.step(result.q, self._leaned)
            self.rows += 1
            if self.rows % self.frame_every == 0:
                self.on_frame(self.rows)

    def _line(self, a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        n = max(1, int(np.ceil(max(np.linalg.norm(b[:2] - a[:2]) / STEP_XY, abs(b[2] - a[2]) / STEP_Z))))
        return [a + (b - a) * k / n for k in range(1, n + 1)]

    def transit(self, target: np.ndarray, orientation: ToolOrientation) -> None:
        here = self.tip()
        top = self.cell.paper_top + CLEARANCE
        points = self._line(here, np.array([here[0], here[1], max(top, here[2])]))
        points += self._line(points[-1], np.array([target[0], target[1], max(top, points[-1][2])]))
        points += self._line(points[-1], np.asarray(target, dtype=float))
        self.run(np.array(points), [orientation] * len(points))

    def survey_points(self, at_xy: np.ndarray) -> list[np.ndarray]:
        base_side = self.cell.frame.to_world(np.array([[BASE_SIDE_X, 0.0, 0.0]]))[0][0]
        top = self.cell.paper_top
        return [np.array([at_xy[0], at_xy[1], top + HOVER_HEIGHT]), np.array([at_xy[0], at_xy[1], top + HIGH_HOVER]),
                np.array([base_side, at_xy[1], top + HOVER_HEIGHT])]

    @staticmethod
    def _near(pose: SheetPose, guess: SheetPose) -> bool:
        """Within `MAX_JUMP` and `MAX_TURN` of the last estimate: the paper moves little between strokes."""
        return math.hypot(pose.x - guess.x, pose.y - guess.y) <= MAX_JUMP and abs(pose.theta - guess.theta) <= MAX_TURN

    def survey(self, at_xy: np.ndarray, guess: SheetPose,
               max_residual: float = MAX_CORNER_RESIDUAL) -> SurveyResult:
        self.phase = SURVEY
        model, data = self.rig.scene.arm_scene.model, self.rig.env.data
        residual, two_sides = float("inf"), False
        for tried, point in enumerate(self.survey_points(at_xy), start=1):
            self.transit(point, self.vertical)
            self.run(np.repeat(point[None], SETTLE_ROWS, axis=0), [self.vertical] * SETTLE_ROWS)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            self.renderer.upload_texture(self.rig.scene.paper_texture_id)
            image = self.renderer.render(data, CAM_HIGH)
            wrist_image = self.renderer.render(data, WRIST_CAMERA)
            try:
                high, residual = self.locator.locate(image, data)
            except ValueError:
                high, residual = None, float("inf")
            wrist, rms, _, two_sides = self.wrist_locator.locate(wrist_image, data, guess)
            if high is not None and residual < max_residual:
                pose, source = high, CAM_HIGH_SOURCE
            elif two_sides and self._near(wrist, guess):
                pose, source = wrist, WRIST_SOURCE
            else:
                continue
            return SurveyResult(pose=pose, source=source, cam_high=high, cam_high_residual=residual, wrist=wrist,
                                wrist_rms=rms, wrist_two_sides=two_sides, tried=tried, image=image)
        raise ValueError(f"survey near {at_xy}: cam_high residual {residual}, wrist two sides {two_sides}")

    def visit_ink(self, station: InkStationConfig) -> None:
        self.phase = INK
        targets = visit_targets(self.tip(), station, self.cell.frame.origin_world, self.cell.paper_top,
                                CLEARANCE, STEP_XY, STEP_Z)
        self.run(targets, [self.vertical] * len(targets))
        self.ink.reset_bristles()
