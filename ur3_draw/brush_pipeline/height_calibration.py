"""Paper-height calibration before writing: short lines at a ladder of commanded press depths on a free strip of the
paper, read by the wrist camera (line width) and the wrist force sensor (normal force).

The table's height is fixed and the paper's thickness is not: the paper top may lie above or below the height the
controller assumes. A line pressed d below the true paper top is 2 k_width d wide once its press has settled
(`DraggedFootprintConfig.k_width`), and the paper pushes the brush up with stiffness x d (`BrushContact`); both are 0
at the paper top. Lines at commanded depths c_k below the assumed paper top press c_k + e deep, e the paper's offset
(positive: the paper is higher than assumed). A straight line fitted to the readings of the lines that press reaches 0
at c = -e, so e = -(the fit's intercept).

`CalibrationSpec`: the commanded depths `levels_mm`; each line `length_mm` long, drawn at `step_mm` per row after a
descent of `descent_rows` from `approach_mm` above the paper, lifted over `lift_rows`; lines `spacing_mm` apart. The
reading window is the part of the line from `window_mm[0]` to `window_mm[1]` along it (past the press growth at the
start and its release, `release_length` + `k_release` d: 9.7 mm at 5 mm deep), `half_band_mm` to each side.

`HeightCalibration(spec, start_uv, along, across)`, paper frame (u, v) mm (`SheetLayout`): line k starts at
`start_uv + k * spacing_mm * along` and runs along `across`.
- `place(boxes, paper_size_uv, spec)`: the first strip, of the strips along the paper's bottom, left, top and right
  edges, whose lines keep `CLEARANCE_MM` from the em boxes `boxes` ((n, 4) u0, v0, u1, v1 mm) and `EDGE_MM` from the
  paper's edges; None if none does.
- `rows(k)`: (n, 6) rows of line k in paper (u, v) mm (glyph canvas rows on a cell at the paper's origin) and the
  (n,) mask of the rows whose handle lies in the reading window.
- `ink_cells(k)`: paper (u, v) mm of the cells of the window (`CELL_MM` apart); `paper_cells(k)`: those of the bands
  `PAPER_BAND_MM` to each side, blank paper, whose median grey is the local paper grey.
- `width(coverage)`: mm, the window's ink area over its length.
- `fit(levels, values, floor)`: `LadderFit` of the readings at or above `floor`.

`look_offset(geometry, yaw, height, pixel)`: world xy from the tool tip to the paper point imaged at `pixel` (x right,
y down, px), the tool vertical at `yaw` and its tip `height` above the paper (`WristGeometry`, the frames and pinhole
of `GpuWristView`). The inspection pose of a line puts its window's centre at `INSPECT_PIXEL`: on the image's middle
column below the self mask, which covers the image down to row 391 there (the gripper and the brush; the camera's
axis meets the paper next to the tip).

`HeightCalibrator(calibration, writer, frame, wrist_view, geometry, ink_ratio)` runs it on the arm (`SheetWriter`),
`frame` the `GlyphFrame` of the paper's origin (cell (0, 0)) and the paper's estimated pose, on the assumed paper top.
`run()` per line:
1. transit to `approach_mm` above its start, `SETTLE_ROWS` rows held there, the force sensor tared;
2. its rows, one at a time; after each the tared reading's world z (N, positive: the paper pushes up), the force;
3. transit to the inspection pose (`INSPECT_HEIGHT` above the paper), `SETTLE_ROWS` rows held, the wrist image
   rendered (`writer.renderer`, the paper texture uploaded) and read at the window's cells (`WristView.read`, unit
   calibration: grey = 1 - reading, in the view's grey space). Coverage = clip((p - g) / (p (1 - `ink_ratio`)), 0, 1),
   p the local paper grey, `ink_ratio` the ink grey over the paper grey of the wrist calibration in that grey space;
   the width is that of the seen cells, scaled by the share of the window seen.
The force of a line is the mean over its window rows. Returns `HeightEstimate`: per line the width and the force,
the fits, the offsets they give (mm) and the rows the calibration took.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.sheet_writer import SheetWriter
from ur3_draw.runtime.drawing_env import WRIST_CAMERA
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.runtime.wrist_view import WristView

CLEARANCE_MM: float = 4.0  # from the em boxes
EDGE_MM: float = 5.0  # from the paper's edges
CELL_MM: float = 0.25
PAPER_BAND_MM: tuple[float, float] = (4.0, 5.0)  # across the line, the blank paper beside it
INSPECT_HEIGHT: float = 0.01  # m above the paper top: the tip's height at the inspection pose
INSPECT_PIXEL: tuple[float, float] = (640.0, 520.0)  # px (x, y) of the window's centre at the inspection pose
SETTLE_ROWS: int = 8
R_DOWN: np.ndarray = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # tool vertical


@dataclass(frozen=True)
class CalibrationSpec:
    levels_mm: tuple[float, ...] = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    length_mm: float = 26.0
    spacing_mm: float = 10.0
    step_mm: float = 1.0
    descent_rows: int = 6
    lift_rows: int = 4
    approach_mm: float = 3.0
    window_mm: tuple[float, float] = (11.0, 23.0)
    half_band_mm: float = 3.5
    min_width_mm: float = 0.4
    min_force: float = 0.05  # N

    def __post_init__(self) -> None:
        if not 0.0 <= self.window_mm[0] < self.window_mm[1] <= self.length_mm:
            raise ValueError(f"window {self.window_mm} outside the line of {self.length_mm} mm")
        if not self.half_band_mm < PAPER_BAND_MM[0] < PAPER_BAND_MM[1] < self.spacing_mm - self.half_band_mm:
            raise ValueError("the ink band, the paper band and the next line's ink band overlap")


@dataclass(frozen=True)
class LadderFit:
    intercept_mm: float  # commanded depth where the fitted line reaches 0 (nan with fewer than 2 points)
    slope: float  # reading per mm of commanded depth
    used: int  # points at or above the floor

    @property
    def offset_mm(self) -> float:
        """The paper's offset above the assumed paper top."""
        return -self.intercept_mm


@dataclass(frozen=True)
class HeightEstimate:
    levels_mm: list[float]
    widths_mm: list[float]
    forces: list[float]  # N
    seen: list[float]  # share of each window's cells the camera saw
    camera: LadderFit
    force: LadderFit
    rows: int  # rows the calibration took (20 Hz)


def look_offset(geometry: WristGeometry, yaw: float, height: float, pixel: tuple[float, float]) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    r_site = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN
    r_cam = r_site @ geometry.tip_rotation
    p_cam = np.array([0.0, 0.0, height]) + r_site @ geometry.tip_position
    h, w = geometry.size
    ray = np.array([(pixel[0] - 0.5 * w) / geometry.focal, -(pixel[1] - 0.5 * h) / geometry.focal, -1.0])
    direction = r_cam @ ray
    t = -p_cam[2] / direction[2]
    return (p_cam + t * direction)[:2]


class HeightCalibration:
    def __init__(self, spec: CalibrationSpec, start_uv: np.ndarray, along: np.ndarray, across: np.ndarray) -> None:
        self.spec = spec
        self.start = np.asarray(start_uv, dtype=float)
        self.along = np.asarray(along, dtype=float)
        self.across = np.asarray(across, dtype=float)

    @property
    def count(self) -> int:
        return len(self.spec.levels_mm)

    def origin(self, k: int) -> np.ndarray:
        return self.start + k * self.spec.spacing_mm * self.along

    @staticmethod
    def place(boxes: np.ndarray, paper_size_uv: tuple[float, float],
              spec: CalibrationSpec) -> "HeightCalibration | None":
        su, sv = paper_size_uv
        span = (len(spec.levels_mm) - 1) * spec.spacing_mm
        reach = PAPER_BAND_MM[1]
        u0, v0 = (su - span) / 2.0, (sv - span) / 2.0
        candidates = [  # (start, along, across): bottom, left, top, right
            (np.array([u0, sv - EDGE_MM - spec.length_mm]), np.array([1.0, 0.0]), np.array([0.0, 1.0])),
            (np.array([EDGE_MM, v0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])),
            (np.array([u0, EDGE_MM]), np.array([1.0, 0.0]), np.array([0.0, 1.0])),
            (np.array([su - EDGE_MM - spec.length_mm, v0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])),
        ]
        for start, along, across in candidates:
            a = start - reach * along
            b = start + (span + reach) * along + spec.length_mm * across
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            if np.any(lo < EDGE_MM - 1e-9) or np.any(hi > np.array([su, sv]) - EDGE_MM + 1e-9):
                continue
            clear = all(hi[0] + CLEARANCE_MM <= x0 or lo[0] - CLEARANCE_MM >= x1 or hi[1] + CLEARANCE_MM <= y0
                        or lo[1] - CLEARANCE_MM >= y1 for x0, y0, x1, y1 in boxes)
            if clear:
                return HeightCalibration(spec, start, along, across)
        return None

    def rows(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.spec
        o = self.origin(k)
        depth = s.levels_mm[k]
        out, window = [], []

        def add(position: float, d: float) -> None:
            p = o + position * self.across
            out.append([p[0], p[1], d, 0.0, 0.0, 0.0])
            window.append(s.window_mm[0] <= position <= s.window_mm[1])

        for i in range(s.descent_rows + 1):
            add(0.0, -s.approach_mm + (depth + s.approach_mm) * i / s.descent_rows)
        n = int(round(s.length_mm / s.step_mm))
        for i in range(1, n + 1):
            add(i * s.length_mm / n, depth)
        for i in range(1, s.lift_rows + 1):
            add(s.length_mm, depth + (-s.approach_mm - depth) * i / s.lift_rows)
        return np.array(out), np.array(window)

    def _band(self, k: int, lo: float, hi: float) -> np.ndarray:
        s = self.spec
        along = np.arange(s.window_mm[0] + CELL_MM / 2.0, s.window_mm[1], CELL_MM)
        side = np.arange(lo + CELL_MM / 2.0, hi, CELL_MM)
        a, b = np.meshgrid(along, side, indexing="ij")
        return (self.origin(k) + a.reshape(-1, 1) * self.across + b.reshape(-1, 1) * self.along)

    def ink_cells(self, k: int) -> np.ndarray:
        h = self.spec.half_band_mm
        return self._band(k, -h, h)

    def paper_cells(self, k: int) -> np.ndarray:
        lo, hi = PAPER_BAND_MM
        return np.concatenate([self._band(k, lo, hi), self._band(k, -hi, -lo)])

    def width(self, coverage: np.ndarray) -> float:
        return float(np.sum(coverage) * CELL_MM ** 2 / (self.spec.window_mm[1] - self.spec.window_mm[0]))

    @staticmethod
    def fit(levels: np.ndarray, values: np.ndarray, floor: float) -> LadderFit:
        levels, values = np.asarray(levels, dtype=float), np.asarray(values, dtype=float)
        use = values >= floor
        if use.sum() < 2:
            return LadderFit(float("nan"), float("nan"), int(use.sum()))
        slope, intercept = np.polyfit(levels[use], values[use], 1)
        return LadderFit(float(-intercept / slope), float(slope), int(use.sum()))


class HeightCalibrator:
    def __init__(self, calibration: HeightCalibration, writer: SheetWriter, frame: GlyphFrame, wrist_view: WristView,
                 geometry: WristGeometry, ink_ratio: float) -> None:
        self.calibration = calibration
        self.writer = writer
        self.frame = frame
        self.view = wrist_view
        self.ink_ratio = ink_ratio
        self.look = look_offset(geometry, writer.vertical.yaw, INSPECT_HEIGHT, INSPECT_PIXEL)
        self.images: list[np.ndarray] = []

    def _force(self) -> float:
        sensor = self.writer.rig.env.force_sensor
        rotation, _ = sensor.pose(self.writer.rig.env.data)
        return float((rotation @ sensor.reading().force)[2])

    def _hold(self, target: np.ndarray) -> None:
        w = self.writer
        w.run(np.repeat(target[None], SETTLE_ROWS, axis=0), [w.vertical] * SETTLE_ROWS)

    def _inspect(self, k: int) -> tuple[float, float]:
        w, c, f = self.writer, self.calibration, self.frame
        centre_uv = c.origin(k) + 0.5 * (c.spec.window_mm[0] + c.spec.window_mm[1]) * c.across
        centre = f.world_xy(centre_uv)
        tip = np.array([centre[0] - self.look[0], centre[1] - self.look[1], f.paper_top + INSPECT_HEIGHT])
        w.transit(tip, w.vertical)
        self._hold(tip)
        model, data = w.rig.scene.arm_scene.model, w.rig.env.data
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        w.renderer.upload_texture(w.rig.scene.paper_texture_id)
        image = w.renderer.render(data, WRIST_CAMERA)
        self.images.append(image)
        ink = self.view.read(image, data, f.world_xy(c.ink_cells(k)))
        blank = self.view.read(image, data, f.world_xy(c.paper_cells(k)))
        if not blank.valid.any():
            raise ValueError(f"line {k}: the paper beside it is not seen from the inspection pose")
        paper = float(np.median(1.0 - blank.ink[blank.valid]))
        grey = 1.0 - ink.ink
        coverage = np.clip((paper - grey) / (paper * (1.0 - self.ink_ratio)), 0.0, 1.0)
        coverage = np.where(ink.valid, coverage, 0.0)
        seen = float(ink.valid.mean())
        return c.width(coverage) / max(seen, 1e-9), seen

    def run(self) -> HeightEstimate:
        w, c, f = self.writer, self.calibration, self.frame
        start_rows = w.rows
        widths, forces, seen = [], [], []
        for k in range(c.count):
            rows, window = c.rows(k)
            first = f.tip(rows[0])
            w.transit(first, f.orientation(rows[0]))
            self._hold(first)
            w.rig.env.force_sensor.tare()
            read = []
            for row in rows:
                w.run(f.tip(row)[None], [f.orientation(row)])
                read.append(self._force())
            forces.append(float(np.mean(np.asarray(read)[window])))
            width, share = self._inspect(k)
            widths.append(width)
            seen.append(share)
        levels = np.asarray(c.spec.levels_mm)
        return HeightEstimate(levels_mm=levels.tolist(), widths_mm=widths, forces=forces, seen=seen,
                              camera=HeightCalibration.fit(levels, np.asarray(widths), c.spec.min_width_mm),
                              force=HeightCalibration.fit(levels, np.asarray(forces), c.spec.min_force),
                              rows=w.rows - start_rows)
