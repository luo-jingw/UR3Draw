"""Drawing source that draws on the arm and reads the drawing back from the top camera (`DrawingSource`).

`ArmCameraSource(rig, cell, builder, view, capacity, sensor=None, sensor_seed=0, reading=SIGNED)`:
- `reset()`: a new episode on the rig (`EpisodeRunner.segments(capacity)`); no rows yet; with `sensor` settings a new
  `SensorModel(sensor, sensor_seed)`, so the noise of an episode's images does not depend on the episodes before.
- `add(plan)`: the arm runs, as one more segment of the episode (`SegmentRunner.run`): the transit from where the
  tip is to the plan's first row (after the first plan), the plan's rows, the transit to the survey pose (the tip
  `SURVEY_HEIGHT` above the paper top at painter `SURVEY_XY`, where the arm leaves the camera's view of the paper,
  `docs/paper_view.md`) and `SETTLE_ROWS` rows held there. Transits are `GlideTargetBuilder.transit` rows with its
  yaw (`yaw_of`). Then `cam_high` is rendered at `FEEDBACK_SIZE` (1080 x 1920, a mode of the real D435i) by a
  renderer of its own after uploading the paper texture (the model's offscreen buffer is enlarged to that size), and
  passed through the sensor model when `sensor` is given (`ur3_draw/runtime/sensor_model.py`; its settings must be of
  `FEEDBACK_SIZE` and of the model's `cam_high` field of view). `view` reads the image: with the sensor, a view
  calibrated through the same sensor (and its flat field, `docs/paper_view.md` → Sensor model).
- `drawn(box, shape)`: `on_grid(PaperView.darkness of the last image on the box grid, ..., reading)`; zeros before
  the first image. `on_grid(darkness, px_per_m, shape, reading)` blurs and samples the darkness on the target's grid
  like `ReplaySource` (`sample_on_grid`); `reading` (`READINGS`) is what the planner is handed: `SIGNED` that
  sample as it is, which leaves [0, 1] by the sensor's noise (the photometric map is linear past its end knots, so
  noise about blank paper keeps a zero mean, `docs/paper_view.md` → Sensor model), or `CLIP` that sample clipped to
  [0, 1], which turns the noise of blank and lightly drawn paper into a positive offset. The loop planner's
  consumers of the reading take any value (`docs/sketch_planning.md` → Camera-fed loop → Reading). Each call after
  an image also samples the rig's ink (`paper_tone` of the box, the graphite actually on the paper) the same way and
  keeps both as a `FeedbackReading` (`readings()`, reset with the episode): the means, MAE and correlation of the
  reading handed to the planner against the ink, the mean reading - ink over the ink's dark pixels (>= `DARK_INK`),
  and both as images of round(255 x darkness): the reading as int16 (negative where a signed reading is), the ink as
  uint8.
- `held()` / `tray()`: the rig's pencil ink (`PencilInk`).
- `finish(source, index, strokes)` -> (`Episode`, `EpisodeMetrics`, `SketchPlan`): the episode of every row run and
  those rows as a plan of `strokes` (the planner's strokes): BURGER-frame targets, planned depth, stroke index (the
  plans' indices offset by the strokes of the plans before; -1 in the air and on transits) and yaw.
- `images()`: the number of images taken; `transit_rows()`: rows of transits and settling.
"""

from dataclasses import dataclass

import numpy as np
from burger.data.canonical import Episode

from burger_repro.target_sequence import TargetSource
from ur3_draw.pencil.pencil_tip import TipState
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.drawing_env import CAM_HIGH
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics, SegmentRunner
from ur3_draw.sketch_planning.press_force import press_force
from ur3_draw.runtime.paper_view import PaperView
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.runtime.sensor_model import SensorModel, SensorSettings
from ur3_draw.sketch_planning.drawing_source import sample_on_grid
from ur3_draw.sketch_planning.glide_target_builder import GlideTargetBuilder
from ur3_draw.sketch_planning.sketch_episode import TONE_SCALE, SketchBox
from ur3_draw.sketch_planning.sketch_planner import SketchStrokes
from ur3_draw.sketch_planning.sketch_target_builder import AIR, SketchPlan

SURVEY_XY: tuple[float, float] = (0.25, -0.19)  # m, painter frame (`docs/paper_view.md` → Survey pose)
SURVEY_HEIGHT: float = 0.10  # m above the paper top
SETTLE_ROWS: int = 10  # rows held at the survey pose before the image
FEEDBACK_SIZE: tuple[int, int] = (1080, 1920)  # height, width
DARK_INK: float = 0.4  # darkness of the ink above which `FeedbackReading.dark_bias` is taken
SIGNED: str = "signed"  # the reading on the target's grid as sampled (`ArmCameraSource.on_grid`)
CLIP: str = "clip"  # the same clipped to [0, 1]
READINGS: tuple[str, str] = (SIGNED, CLIP)


@dataclass(frozen=True)
class FeedbackReading:
    image: int  # images taken before this reading
    camera_mean: float
    ink_mean: float
    mae: float
    correlation: float
    dark_bias: float  # mean camera - ink where the ink is at least DARK_INK; nan without such pixels
    camera: np.ndarray  # (H, W) int16, round(255 * the reading handed to the planner) on the target's grid
    ink: np.ndarray  # (H, W) uint8, the same of the ink


@dataclass(frozen=True)
class _Rows:
    targets_burger: np.ndarray  # (T, 3)
    depth: np.ndarray  # (T,) m, planned
    stroke_index: np.ndarray  # (T,) int, -1 in the air
    yaw: np.ndarray  # (T,) rad


class ArmCameraSource:
    def __init__(self, rig: DrawingRig, cell: Workcell, builder: GlideTargetBuilder, view: PaperView,
                 capacity: int, sensor: SensorSettings | None = None, sensor_seed: int = 0,
                 reading: str = SIGNED) -> None:
        if not isinstance(rig.ink, PencilInk):
            raise TypeError("the camera source needs a pencil rig")
        if reading not in READINGS:
            raise ValueError(f"reading {reading!r}, expected one of {READINGS}")
        self.reading = reading
        self.ink: PencilInk = rig.ink
        self.rig = rig
        self.cell = cell
        self.builder = builder
        self.view = view
        self.capacity = capacity
        model = rig.scene.arm_scene.model
        if sensor is not None:
            fovy = float(model.cam_fovy[model.camera(CAM_HIGH).id])
            if sensor.size != FEEDBACK_SIZE or not np.isclose(sensor.fovy_deg, fovy, rtol=0.0, atol=1e-9):
                raise ValueError(f"sensor of {sensor.size} at fovy {sensor.fovy_deg}, feedback camera "
                                 f"{FEEDBACK_SIZE} at {fovy}")
        self.sensor_settings = sensor
        self.sensor_seed = sensor_seed
        self._sensor: SensorModel | None = None
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), FEEDBACK_SIZE[1])
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), FEEDBACK_SIZE[0])
        self.renderer = CameraRenderer(model, {CAM_HIGH: FEEDBACK_SIZE})
        self.survey = np.array([*SURVEY_XY, cell.canvas.canvas_map.paper_top_z + SURVEY_HEIGHT])
        self._runner: SegmentRunner | None = None
        self._image: np.ndarray | None = None
        self._tip: np.ndarray | None = None
        self._parts: list[_Rows] = []
        self._strokes = 0
        self._images = 0
        self._transit = 0
        self._readings: list[FeedbackReading] = []

    def reset(self) -> None:
        self._runner = self.rig.runner.segments(self.capacity)
        self._sensor = None if self.sensor_settings is None else SensorModel(self.sensor_settings, self.sensor_seed)
        self._image = None
        self._tip = None
        self._parts = []
        self._strokes = 0
        self._images = 0
        self._transit = 0
        self._readings = []

    def add(self, plan: SketchPlan) -> None:
        if self._runner is None:
            raise ValueError("reset the source first")
        canvas_map = self.cell.canvas.canvas_map
        rows = canvas_map.to_ur3(plan.targets_burger)
        if self._tip is not None:
            self._run_air(self.builder.transit(self._tip, rows[0]))
        index = np.where(plan.stroke_index >= 0, plan.stroke_index + self._strokes, AIR)
        self._runner.run(plan.targets_burger, plan.yaw, press_force=press_force(self.cell, plan.depth))
        self._parts.append(_Rows(targets_burger=plan.targets_burger, depth=plan.depth, stroke_index=index,
                                        yaw=plan.yaw))
        self._strokes += len(plan.strokes.strokes)
        to_survey = self.builder.transit(rows[-1], self.survey)
        self._run_air(np.vstack([to_survey, np.repeat(self.survey[None, :], SETTLE_ROWS, axis=0)]))
        self._tip = self.survey
        self.renderer.upload_texture(self.rig.scene.paper_texture_id)
        image = self.renderer.render(self.rig.env.data, CAM_HIGH)
        self._image = image if self._sensor is None else self._sensor.apply(image)
        self._images += 1

    def drawn(self, box: SketchBox, shape: tuple[int, int]) -> np.ndarray:
        if self._image is None:
            return np.zeros(shape)
        camera = ArmCameraSource.on_grid(self.view.darkness(self._image, box), box.px_per_m, shape, self.reading)
        tone = self.ink.record().paper_tone
        if tone is None:
            raise TypeError("the rig's ink records no paper tone")
        ink = sample_on_grid(box.crop(tone).astype(np.float64) / TONE_SCALE, box.px_per_m, shape)
        dark = ink >= DARK_INK
        self._readings.append(FeedbackReading(
            image=self._images, camera_mean=float(camera.mean()), ink_mean=float(ink.mean()),
            mae=float(np.abs(camera - ink).mean()), correlation=float(np.corrcoef(camera.ravel(), ink.ravel())[0, 1]),
            dark_bias=float((camera - ink)[dark].mean()) if dark.any() else float("nan"),
            camera=np.rint(255 * camera).astype(np.int16),
            ink=np.rint(255 * np.clip(ink, 0, 1)).astype(np.uint8)))
        return camera

    @staticmethod
    def on_grid(darkness: np.ndarray, px_per_m: float, shape: tuple[int, int], reading: str) -> np.ndarray:
        """(H, W) float64: a camera's darkness on the box grid sampled on the target's grid, signed or clipped to
        [0, 1] (`reading`, module docstring)."""
        if reading not in READINGS:
            raise ValueError(f"reading {reading!r}, expected one of {READINGS}")
        sampled = sample_on_grid(darkness, px_per_m, shape)
        return sampled if reading == SIGNED else np.clip(sampled, 0.0, 1.0)

    def held(self) -> TipState:
        return self.ink.held()

    def tray(self) -> tuple[TipState | None, ...]:
        return self.ink.tray()

    def readings(self) -> list[FeedbackReading]:
        return list(self._readings)

    def images(self) -> int:
        return self._images

    def transit_rows(self) -> int:
        return self._transit

    def finish(self, source: TargetSource, index: int,
               strokes: SketchStrokes) -> tuple[Episode, EpisodeMetrics, SketchPlan]:
        if self._runner is None:
            raise ValueError("no episode has run")
        episode, metrics = self._runner.finish(source, index)
        plan = SketchPlan(targets_burger=np.concatenate([p.targets_burger for p in self._parts]),
                          depth=np.concatenate([p.depth for p in self._parts]),
                          stroke_index=np.concatenate([p.stroke_index for p in self._parts]),
                          yaw=np.concatenate([p.yaw for p in self._parts]), strokes=strokes)
        return episode, metrics, plan

    def _run_air(self, painter: np.ndarray) -> None:
        """Runs rows in the air (transits and settling) and records them."""
        if len(painter) == 0 or self._runner is None:
            return
        targets = self.cell.canvas.canvas_map.to_burger(painter)
        yaw = self.builder.yaw_of(painter)
        self._runner.run(targets, yaw, press_force=np.zeros(len(painter)))
        self._parts.append(_Rows(targets_burger=targets, depth=np.zeros(len(painter)),
                                        stroke_index=np.full(len(painter), AIR, dtype=np.int64), yaw=yaw))
        self._transit += len(painter)
        self._tip = np.asarray(painter[-1], dtype=float)
