"""Pencil probe on the CPU, without the arm: single lines against force and passes, the hatch calibration, and the
paper texture against the graphite raster, for one pencil grade; writes the grade's layer table.

The pencil is `configs/pencil.json` with the graphite fields and tip radius of the grade `--grade`
(`PencilGrade.apply`, grades from `configs/pencil_grades.json`); the reference grade HB leaves the config unchanged.
The ink is the episodes' own `PencilInk` (`DrawingRig.tool_ink` on the pencil scene with that config), driven
with ideal tips: each row's tip is fed to `PencilInk.update` as the post-step tip of a control step (no arm, no IK).
A line from a to b at press depth d = `PencilConfig.depth_for(F)` is the rows (`ProbeMotion`):
1. at the paper top above a (depth 0, not pressed);
2. the plunge at a to d, `plunge_step` per row;
3. along the line at depth d, `spacing` per row (the last row at b);
4. the rise at b to the paper top, `rise_step` per row;
5. one row `lift_height` above b.
Darkness is read from `InkRecord.paper_tone` / 255 (0 paper, 1 black). Directions are view angles of the top-down
view (view right = world +y, view up = world -x), counter-clockwise from view right.

Sections (all run, in this order):
- `lines`: a 30 mm line along view right (world +y) at each force of `LINE_FORCES`, drawn `PASSES` times over the
  same path in the same direction, measured after each pass. The line centre lies `LINE_PHASE` px off the raster grid
  across the line and along it, so deposits do not fall on pixel boundaries. Measured over the line without
  `LINE_MARGIN` at each end, per raster column along the line: the darkness of the raster row nearest the line centre
  (core: mean and standard deviation along the line), the width of the pixels holding graphite and of the pixels at
  or above half the column's maximum (mm), and the cross integral (sum of the column's darkness times the pixel size,
  mm); and the largest darkness within `CAP_LENGTH` of each end (the plunge and rise caps).
- `hatch`: fields of `FIELD` x `FIELD` centred on the paper centre, at each force of `HATCH_FORCES` and each spacing of
  `SPACINGS`, with layers 1-4 at the view angles `LAYER_ANGLES` drawn in that order and measured after each layer
  (graphite adds, so layers 1..L measured after layer L equal L layers drawn alone). A layer is the parallel lines at
  offsets k * spacing (integer k) from the field centre across the lines, clipped to the field, drawn alternately in
  opposite directions; clipped lines shorter than `MIN_LINE` are not drawn. Measured on the inner `WINDOW` x `WINDOW`
  square: the mean darkness after a Gaussian blur of `BLUR_SIGMA` (`scipy.ndimage.gaussian_filter` of a crop with
  `BLUR_PAD` around the field, so the blur over the window equals the blur of the whole raster), its standard
  deviation, minimum and maximum, and the mean darkness without the blur. Then single layers at each angle of
  `LAYER_ANGLES` alone, at `ANGLE_FORCE` and each spacing of `ANGLE_SPACINGS`: the same blurred mean, to see whether
  it depends on the hatch direction.
- `texture`: a 30 mm line at each view angle of `LAYER_ANGLES` and each force of `LINE_FORCES` (one centre per force,
  `TEXTURE_PITCH` apart along world x), then the texels against the texture computed whole from the recorded
  `paper_tone`: texel (r, c) has its centre at world x0 + (c + 0.5) * size_x / width, y1 - (r + 0.5) * size_y / height
  (`SheetSpecBuilder.add_textured_paper`), shows the raster pixel under that point (`GraphiteCanvas.world_to_px`,
  floor) with a = tone / 255 and equals round(paper * (1 - a) + 255 * graphite_rgb * a). Then the pencil geom: the
  arm placed by `PenIK` with the tip at the paper centre at each depth of `GEOM_DEPTHS`, `PencilInk.update`,
  `mj_kinematics`, and the height of the pencil's lower end above the paper top.
- `stack`: one hatch field (as `hatch`) at `STACK_FORCE` and `STACK_SPACING`, layers 1-4, the blurred mean after
  each layer, beside the estimate of the layer table (`LayerTable.estimate`).

Layer table of the grade (`LayerTable`), written into `--layers` (`configs/pencil_layers.json`: one entry per grade
name; the run replaces its grade's entry and keeps the others):
- `force_integral_m`: (N, m) per force of `LINE_FORCES`, the single-line cross integral of one pass (`lines`,
  `cross_integral_mm` in m);
- `line_integral_8n_m`: the blurred darkness times the spacing of one layer at `INTEGRAL_FORCE`, mean over the
  spacings `INTEGRAL_SPACINGS` (`hatch`);
- `max_darkness`: the grade's darkness limit; `grade`: the grade parameters the table was probed with.
`LayerTable.estimate(force, spacing, layers)` is the darkness after each of `layers` layers laid on fresh paper, by
the layer model of `PencilLayer` with this table: a line integral I(F), linear in F between the table forces and scaled
so that `INTEGRAL_FORCE` gives `line_integral_8n_m`; each layer adds (I(F) / spacing)(1 - d / `max_darkness`) to the
darkness d so far.

Outputs under `--out-dir`: `lines.json`, `hatch_calibration.json` (the calibration table: per force, spacing and
layer count the blurred darkness; the single-layer angle check), `texture.json`, `stack.json` (the stack check),
`layer_table.json` (the grade's layer table), `summary.json` (timings), `lines.png` (rows: forces, columns: passes),
`hatch_<F>N.png` and `hatch_<F>N_blurred.png` (rows: spacings, columns: layers), `calibration.png` (blurred
darkness against spacing, one curve per layer count, one panel per force).

Usage (repository root):
  .venv/bin/python scripts/probe_pencil.py --grade 2B --out-dir runs/sketch/grades/2B
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.config.pencil_grade import PencilGrade
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.runtime.drawing_rig import (BRUSH, IK_DAMPING, IK_ITERATIONS, IK_MAX_STEP, IK_TOL_POS, IK_TOL_ROT,
                                          PENCIL, DrawingRig, Workcell)
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.scene.scene_factory import DrawingScene

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GRADES: str = "configs/pencil_grades.json"
LAYERS: str = "configs/pencil_layers.json"
MM: float = 1e-3
LINE_LENGTH: float = 0.030  # m
LINE_FORCES: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)  # N
PASSES: int = 6
LINE_PHASE: float = 0.3  # px off the raster grid, across and along the line
LINE_MARGIN: float = 0.005  # m at each end left out of the line measures
CAP_LENGTH: float = 0.001  # m at each end for the cap darkness
PROFILE_HALF: float = 0.001  # m across the line read for the profile
HATCH_FORCES: tuple[float, ...] = (4.0, 8.0, 12.0)  # N
SPACINGS: tuple[float, ...] = (0.0006, 0.0008, 0.001, 0.00125, 0.0015, 0.002, 0.0025, 0.003, 0.004)  # m
LAYER_ANGLES: tuple[float, ...] = (0.0, 90.0, 45.0, 135.0)  # deg, view angles of layers 1-4
FIELD: float = 0.020  # m, side of a hatch field
WINDOW: float = 0.010  # m, side of the measured inner square
BLUR_SIGMA: float = 0.002  # m
BLUR_PAD: float = 0.008  # m around the field in the blurred crop
MIN_LINE: float = 0.0005  # m
ANGLE_FORCE: float = 8.0  # N
ANGLE_SPACINGS: tuple[float, ...] = (0.0006, 0.001, 0.002, 0.004)  # m
INTEGRAL_FORCE: float = 8.0  # N, force of the layer table's hatch line integral
INTEGRAL_SPACINGS: tuple[float, ...] = (0.001, 0.00125, 0.0015, 0.002, 0.0025, 0.003, 0.004)  # m, of SPACINGS
STACK_FORCE: float = 6.0  # N
STACK_SPACING: float = 0.0012  # m
TEXTURE_PITCH: float = 0.004  # m between the texture section's line centres
GEOM_DEPTHS: tuple[float, ...] = (0.0, 0.002, 0.004, 0.008, 0.010, 0.012)  # m
TONE_SCALE: float = 255.0
PAPER_SHOW: tuple[int, int, int] = (247, 243, 232)  # SheetSpecBuilder PAPER_TEXTURE_RGB, for the PNGs


@dataclass(frozen=True)
class ProbeMotion:
    spacing: float  # m per row along a line
    plunge_step: float  # m of depth per row
    rise_step: float  # m of depth per row
    lift_height: float  # m above the paper top after a line


PROBE_MOTION: ProbeMotion = ProbeMotion(spacing=0.001, plunge_step=0.0005, rise_step=0.0005, lift_height=0.005)


@dataclass(frozen=True)
class LineMeasure:
    force_n: float
    depth_mm: float
    passes: int
    core_mean: float  # darkness of the row nearest the line centre, mean along the line
    core_std: float  # its standard deviation along the line
    core_max_mean: float  # largest darkness across the line, mean along the line
    width_graphite_mm: float  # pixels holding graphite across the line, mean
    width_half_mm: float  # pixels at or above half the column's largest darkness, mean
    cross_integral_mm: float  # sum of darkness across the line times the pixel size, mean
    start_cap: float  # largest darkness within CAP_LENGTH of the start
    end_cap: float  # largest darkness within CAP_LENGTH of the end


@dataclass(frozen=True)
class HatchMeasure:
    force_n: float
    spacing_mm: float
    layers: int
    angles_deg: list[float]
    blurred_mean: float
    blurred_std: float
    blurred_min: float
    blurred_max: float
    raw_mean: float
    lines: int  # lines drawn over all layers so far
    drawn_length_mm: float  # pressed line length over all layers so far
    rows: int  # rows fed to the ink over all layers so far


@dataclass(frozen=True)
class AngleMeasure:
    force_n: float
    spacing_mm: float
    angle_deg: float  # view angle of the single layer
    blurred_mean: float
    blurred_std: float


@dataclass(frozen=True)
class GeomMeasure:
    depth_mm: float
    tip_site_depth_mm: float  # paper top - tip site z after IK
    lower_end_above_paper_mm: float  # pencil cylinder's lower end - paper top


@dataclass(frozen=True)
class TextureMeasure:
    texture_size: tuple[int, int]  # width along world +x, height along world y
    raster_shape: tuple[int, int]
    texels_with_graphite: int  # texels whose pixel has a non-zero tone
    texel_mismatches: int  # texels that differ from the texture computed from paper_tone
    geom: list[GeomMeasure]


@dataclass(frozen=True)
class StackMeasure:
    force_n: float
    spacing_mm: float
    layers: int
    blurred_mean: float  # probe, as HatchMeasure
    table_estimate: float  # LayerTable.estimate


@dataclass(frozen=True)
class LayerTable:
    """Layer table of one grade (module docstring)."""
    grade: PencilGrade  # parameters the table was probed with
    max_darkness: float  # darkness limit of the grade
    force_integral_m: tuple[tuple[float, float], ...]  # (N, m) single-line cross integral, one pass
    line_integral_8n_m: float  # m, blurred darkness x spacing of one INTEGRAL_FORCE layer, mean over spacings
    line_integral_spacings_mm: tuple[float, ...]  # the spacings of that mean

    @staticmethod
    def measure(grade: PencilGrade, lines: list[LineMeasure], hatch: list[HatchMeasure]) -> "LayerTable":
        integrals = tuple((m.force_n, m.cross_integral_mm * MM) for m in lines if m.passes == 1)
        spacings_mm = tuple(s / MM for s in INTEGRAL_SPACINGS)
        products = [m.blurred_mean * m.spacing_mm * MM for m in hatch
                    if m.force_n == INTEGRAL_FORCE and m.layers == 1
                    and any(math.isclose(m.spacing_mm, s) for s in spacings_mm)]
        if len(products) != len(INTEGRAL_SPACINGS):
            raise ValueError(f"{len(products)} single-layer {INTEGRAL_FORCE:g} N fields, expected "
                             f"{len(INTEGRAL_SPACINGS)}")
        return LayerTable(grade=grade, max_darkness=grade.max_darkness, force_integral_m=integrals,
                          line_integral_8n_m=float(np.mean(products)), line_integral_spacings_mm=spacings_mm)

    def estimate(self, force: float, spacing: float, layers: int) -> list[float]:
        """Darkness after each of `layers` layers at `force` (N) and `spacing` (m) on fresh paper."""
        forces = np.array([f for f, _ in self.force_integral_m])
        integrals = np.array([v for _, v in self.force_integral_m])
        scale = self.line_integral_8n_m / float(np.interp(INTEGRAL_FORCE, forces, integrals))
        gain = float(np.interp(force, forces, integrals)) * scale / spacing
        darkness = [0.0]
        for _ in range(layers):
            d = darkness[-1]
            darkness.append(d + gain * min(max(1.0 - d / self.max_darkness, 0.0), 1.0))
        return darkness[1:]

    def write(self, path: Path) -> None:
        """Replaces this grade's entry in the per-grade tables at `path` (created when missing)."""
        tables = json.loads(path.read_text()) if path.exists() else {}
        tables[self.grade.name] = asdict(self)
        path.write_text(json.dumps(tables, indent=2) + "\n")


class PencilBench:
    """The pencil scene, its `PencilInk` and the ideal-tip rows of lines (module docstring)."""

    def __init__(self, cell: Workcell, motion: ProbeMotion) -> None:
        pencil = cell.pencil
        if pencil is None:
            raise ValueError("the probe needs a workcell with a pencil")
        self.cell = cell
        self.pencil = pencil
        self.motion = motion
        self.scene: DrawingScene = DrawingRig.tool_scene(cell, 1, "pencil")
        ink = DrawingRig.tool_ink(cell, self.scene, "pencil")
        if not isinstance(ink, PencilInk):
            raise TypeError(f"pencil tool ink is {type(ink).__name__}")
        self.ink = ink
        self.rows_fed = 0
        self.update_s = 0.0

    def reset(self) -> None:
        self.ink.reset()

    def line(self, a: np.ndarray, b: np.ndarray, force: float) -> float:
        """Draws one line from world xy `a` to `b` at `force` (N); returns the pressed length (m)."""
        m = self.motion
        depth = self.pencil.depth_for(force)
        rows: list[tuple[np.ndarray, float]] = [(a, 0.0)]
        n = max(1, math.ceil(depth / m.plunge_step - 1e-9))
        rows += [(a, depth * k / n) for k in range(1, n + 1)]
        length = float(np.linalg.norm(b - a))
        n = max(1, math.ceil(length / m.spacing - 1e-9))
        rows += [(a + (b - a) * k / n, depth) for k in range(1, n + 1)]
        n = max(1, math.ceil(depth / m.rise_step - 1e-9))
        rows += [(b, depth * (1.0 - k / n)) for k in range(1, n + 1)]
        rows.append((b, -m.lift_height))
        top = self.cell.paper_top
        t0 = time.perf_counter()
        for xy, d in rows:
            self.ink.update(np.array([xy[0], xy[1], top - d]), 0.0)
        self.update_s += time.perf_counter() - t0
        self.rows_fed += len(rows)
        return length

    def tone(self) -> np.ndarray:
        """(H, W) darkness from the recorded uint8 tone."""
        return self.ink.record().paper_tone.astype(np.float64) / TONE_SCALE

    def px(self, xy: np.ndarray) -> np.ndarray:
        """Continuous (row, column) of world xy on the paper raster grid (`GraphiteCanvas` convention)."""
        paper = self.cell.canvas.paper
        size = np.asarray(paper.size_xy, dtype=float)
        shape = np.round(size * self.pencil.paper_px_per_m)
        origin = self.cell.paper_centre - size / 2.0
        return (np.asarray(xy, dtype=float) - origin) * shape / size


class LineProbe:
    def __init__(self, bench: PencilBench) -> None:
        self.bench = bench
        self.px_size = 1.0 / bench.pencil.paper_px_per_m  # m

    def run(self) -> tuple[list[LineMeasure], dict[tuple[float, int], np.ndarray]]:
        bench = self.bench
        px = self.px_size
        centre = bench.cell.paper_centre + LINE_PHASE * px
        a = centre + np.array([0.0, -LINE_LENGTH / 2])
        b = centre + np.array([0.0, LINE_LENGTH / 2])
        measures: list[LineMeasure] = []
        crops: dict[tuple[float, int], np.ndarray] = {}
        for force in LINE_FORCES:
            bench.reset()
            for p in range(1, PASSES + 1):
                bench.line(a, b, force)
                tone = bench.tone()
                measures.append(self._measure(tone, a, b, force, p))
                crops[(force, p)] = self._crop(tone, a, b)
        return measures, crops

    def _measure(self, tone: np.ndarray, a: np.ndarray, b: np.ndarray, force: float, passes: int) -> LineMeasure:
        bench = self.bench
        px = self.px_size
        pa, pb = bench.px(a), bench.px(b)
        row_c = int(np.floor(pa[0]))
        half = int(round(PROFILE_HALF / px))
        margin = int(round(LINE_MARGIN / px))
        j0, j1 = int(np.floor(pa[1])) + margin, int(np.floor(pb[1])) - margin
        band = tone[row_c - half:row_c + half + 1, j0:j1 + 1]  # rows across, columns along
        core = tone[row_c, j0:j1 + 1]
        peak = band.max(axis=0)
        cap = int(round(CAP_LENGTH / px))
        ja, jb = int(np.floor(pa[1])), int(np.floor(pb[1]))
        start = tone[row_c - half:row_c + half + 1, ja - cap:ja + cap + 1]
        end = tone[row_c - half:row_c + half + 1, jb - cap:jb + cap + 1]
        return LineMeasure(
            force_n=force, depth_mm=bench.pencil.depth_for(force) / MM, passes=passes,
            core_mean=float(core.mean()), core_std=float(core.std()), core_max_mean=float(peak.mean()),
            width_graphite_mm=float((band > 0.0).sum(axis=0).mean() * px / MM),
            width_half_mm=float((band >= 0.5 * peak[None, :]).sum(axis=0).mean() * px / MM),
            cross_integral_mm=float(band.sum(axis=0).mean() * px / MM),
            start_cap=float(start.max()), end_cap=float(end.max()))

    def _crop(self, tone: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        pa, pb = self.bench.px(a), self.bench.px(b)
        half = int(round(1.5 * MM / self.px_size))
        pad = int(round(2.0 * MM / self.px_size))
        row_c = int(np.floor(pa[0]))
        return tone[row_c - half:row_c + half + 1, int(np.floor(pa[1])) - pad:int(np.floor(pb[1])) + pad + 1].copy()


class HatchProbe:
    def __init__(self, bench: PencilBench) -> None:
        self.bench = bench
        self.px_size = 1.0 / bench.pencil.paper_px_per_m

    def run(self) -> tuple[list[HatchMeasure], dict[tuple[float, float, int], tuple[np.ndarray, np.ndarray]]]:
        measures: list[HatchMeasure] = []
        crops: dict[tuple[float, float, int], tuple[np.ndarray, np.ndarray]] = {}
        for force in HATCH_FORCES:
            for spacing in SPACINGS:
                field_measures, field_crops = self.field(force, spacing)
                measures += field_measures
                for layer, crop in enumerate(field_crops, start=1):
                    crops[(force, spacing, layer)] = crop
        return measures, crops

    def field(self, force: float, spacing: float) -> tuple[list[HatchMeasure], list[tuple[np.ndarray, np.ndarray]]]:
        """One field on fresh paper, layers 1-4 at `force` (N) and `spacing` (m): the measures and the (raw, blurred)
        crops after each layer."""
        bench = self.bench
        centre = bench.cell.paper_centre
        measures: list[HatchMeasure] = []
        crops: list[tuple[np.ndarray, np.ndarray]] = []
        bench.reset()
        rows_before = bench.rows_fed
        lines = 0
        length = 0.0
        for layer, angle in enumerate(LAYER_ANGLES, start=1):
            for a, b in HatchProbe.layer_lines(centre, angle, spacing):
                length += bench.line(a, b, force)
                lines += 1
            raw, blurred = self._field(bench.tone())
            window = self._window(raw.shape)
            inner = blurred[window]
            measures.append(HatchMeasure(
                force_n=force, spacing_mm=spacing / MM, layers=layer, angles_deg=list(LAYER_ANGLES[:layer]),
                blurred_mean=float(inner.mean()), blurred_std=float(inner.std()),
                blurred_min=float(inner.min()), blurred_max=float(inner.max()),
                raw_mean=float(raw[window].mean()), lines=lines, drawn_length_mm=length / MM,
                rows=bench.rows_fed - rows_before))
            crops.append((self._unpad(raw), self._unpad(blurred)))
        return measures, crops

    def angles(self) -> list[AngleMeasure]:
        """Single layers at each angle alone (module docstring)."""
        bench = self.bench
        measures = []
        for spacing in ANGLE_SPACINGS:
            for angle in LAYER_ANGLES:
                bench.reset()
                for a, b in HatchProbe.layer_lines(bench.cell.paper_centre, angle, spacing):
                    bench.line(a, b, ANGLE_FORCE)
                raw, blurred = self._field(bench.tone())
                inner = blurred[self._window(raw.shape)]
                measures.append(AngleMeasure(force_n=ANGLE_FORCE, spacing_mm=spacing / MM, angle_deg=angle,
                                             blurred_mean=float(inner.mean()), blurred_std=float(inner.std())))
        return measures

    @staticmethod
    def layer_lines(centre: np.ndarray, angle_deg: float, spacing: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Clipped hatch lines of one layer in world xy, alternating in direction (module docstring)."""
        theta = math.radians(angle_deg)
        u = np.array([-math.sin(theta), math.cos(theta)])  # view right = world +y, view up = world -x
        v = np.array([-u[1], u[0]])
        half = FIELD / 2.0
        reach = half * (abs(v[0]) + abs(v[1]))
        k_max = int(math.floor(reach / spacing))
        lines = []
        for k in range(-k_max, k_max + 1):
            o = k * spacing
            t_lo, t_hi = -np.inf, np.inf
            for axis in range(2):
                base = o * v[axis]
                if abs(u[axis]) < 1e-12:
                    if abs(base) > half:
                        t_lo, t_hi = 1.0, -1.0
                    continue
                t1, t2 = (-half - base) / u[axis], (half - base) / u[axis]
                t_lo, t_hi = max(t_lo, min(t1, t2)), min(t_hi, max(t1, t2))
            if t_hi - t_lo < MIN_LINE:
                continue
            a = centre + o * v + t_lo * u
            b = centre + o * v + t_hi * u
            lines.append((a, b) if len(lines) % 2 == 0 else (b, a))
        return lines

    def _crop_slices(self) -> tuple[slice, slice]:
        centre = self.bench.px(self.bench.cell.paper_centre)
        reach = (FIELD / 2.0 + BLUR_PAD) / self.px_size
        return (slice(int(round(centre[0] - reach)), int(round(centre[0] + reach))),
                slice(int(round(centre[1] - reach)), int(round(centre[1] + reach))))

    def _field(self, tone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self._crop_slices()
        raw = tone[rows, cols]
        return raw, gaussian_filter(raw, sigma=BLUR_SIGMA / self.px_size)

    def _window(self, shape: tuple[int, ...]) -> tuple[slice, slice]:
        pad = int(round((BLUR_PAD + (FIELD - WINDOW) / 2.0) / self.px_size))
        return slice(pad, shape[0] - pad), slice(pad, shape[1] - pad)

    def _unpad(self, image: np.ndarray) -> np.ndarray:
        pad = int(round(BLUR_PAD / self.px_size))
        return image[pad:image.shape[0] - pad, pad:image.shape[1] - pad].copy()


class TextureProbe:
    def __init__(self, bench: PencilBench) -> None:
        self.bench = bench

    def run(self) -> TextureMeasure:
        bench = self.bench
        bench.reset()
        paper = self._texels().copy()
        centre = bench.cell.paper_centre + LINE_PHASE / bench.pencil.paper_px_per_m
        for k, force in enumerate(LINE_FORCES):
            offset = np.array([(k - len(LINE_FORCES) / 2) * TEXTURE_PITCH, 0.0])
            for angle in LAYER_ANGLES:
                theta = math.radians(angle)
                u = np.array([-math.sin(theta), math.cos(theta)]) * LINE_LENGTH / 2
                bench.line(centre + offset - u, centre + offset + u, force)
        graphite_texels, mismatches, texture_size, raster_shape = self.texels(paper)
        return TextureMeasure(texture_size=texture_size, raster_shape=raster_shape,
                              texels_with_graphite=graphite_texels, texel_mismatches=mismatches, geom=self.geom())

    def _texels(self) -> np.ndarray:
        """(H, W, 3) view of the paper texture in `model.tex_data`."""
        model = self.bench.scene.arm_scene.model
        t = self.bench.scene.paper_texture_id
        height, width = int(model.tex_height[t]), int(model.tex_width[t])
        start = int(model.tex_adr[t])
        return model.tex_data[start:start + height * width * 3].reshape(height, width, 3)

    def texels(self, paper: np.ndarray) -> tuple[int, int, tuple[int, int], tuple[int, int]]:
        """(texels with graphite, mismatching texels, texture size, raster shape) against `paper` (H, W, 3), the
        texels right after `reset`."""
        bench = self.bench
        texels = self._texels()
        height, width = texels.shape[:2]
        tone = bench.ink.record().paper_tone
        size = np.asarray(bench.cell.canvas.paper.size_xy, dtype=float)
        x0 = bench.cell.paper_centre[0] - size[0] / 2.0
        y1 = bench.cell.paper_centre[1] + size[1] / 2.0
        x = x0 + (np.arange(width) + 0.5) * size[0] / width
        y = y1 - (np.arange(height) + 0.5) * size[1] / height
        i = np.floor(bench.px(np.stack([x, np.full(width, bench.cell.paper_centre[1])], axis=1))[:, 0]).astype(int)
        j = np.floor(bench.px(np.stack([np.full(height, bench.cell.paper_centre[0]), y], axis=1))[:, 1]).astype(int)
        shown = tone[i[None, :], j[:, None]]  # [texel row, texel column]
        a = shown.astype(np.float64)[:, :, None] / TONE_SCALE
        graphite = TONE_SCALE * np.asarray(bench.pencil.graphite_rgb, dtype=float)
        expected = np.rint(paper.astype(np.float64) * (1.0 - a) + graphite * a).astype(np.uint8)
        mismatches = int(np.count_nonzero(np.any(texels != expected, axis=2)))
        return int(np.count_nonzero(shown)), mismatches, (width, height), (int(tone.shape[0]), int(tone.shape[1]))

    def geom(self) -> list[GeomMeasure]:
        bench = self.bench
        cell = bench.cell
        arm = bench.scene.arm_scene
        model = arm.model
        data = mujoco.MjData(model)
        ik = PenIK(arm, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        quat = PenIK.pen_down_quat(cell.canvas.pen_yaw)
        geom = bench.scene.pencil_geom_id
        half_length = float(model.geom_size[geom, 1])
        out = []
        for depth in GEOM_DEPTHS:
            target = np.array([*cell.paper_centre, cell.paper_top - depth])
            q = ik.solve_from_seeds(target, quat).q
            data.qpos[arm.left.qpos_adr] = cell.layout.home_left
            data.qpos[arm.right.qpos_adr] = q
            mujoco.mj_kinematics(model, data)
            tip = data.site_xpos[arm.right.pen_tip_site_id].copy()
            bench.ink.reset()
            bench.ink.update(tip, cell.canvas.pen_yaw)
            mujoco.mj_kinematics(model, data)
            axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]  # towards the tip
            lower = data.geom_xpos[geom] + half_length * axis
            out.append(GeomMeasure(depth_mm=depth / MM, tip_site_depth_mm=(cell.paper_top - tip[2]) / MM,
                                   lower_end_above_paper_mm=(lower[2] - cell.paper_top) / MM))
        bench.ink.reset()
        return out


class ProbeImages:
    """PNGs of the probe: darkness shown as paper (1 - D) + graphite D, upright as seen from above."""

    def __init__(self, pencil: PencilConfig) -> None:
        self.paper = np.asarray(PAPER_SHOW, dtype=float)
        self.graphite = TONE_SCALE * np.asarray(pencil.graphite_rgb, dtype=float)
        self.font = ImageFont.load_default()

    def rgb(self, darkness: np.ndarray) -> Image.Image:
        """Raster (rows along world +x = view down, columns along world +y = view right) -> view image."""
        d = np.clip(darkness, 0.0, 1.0)[:, :, None]
        return Image.fromarray(np.rint(self.paper * (1.0 - d) + self.graphite * d).astype(np.uint8))

    def grid(self, cells: list[list[np.ndarray]], row_labels: list[str], col_labels: list[str], scale: int,
             path: Path) -> None:
        label_w, label_h, gap = 90, 18, 6
        h = max(c.shape[0] for row in cells for c in row) * scale
        w = max(c.shape[1] for row in cells for c in row) * scale
        image = Image.new("RGB", (label_w + len(col_labels) * (w + gap), label_h + len(row_labels) * (h + gap)),
                          (255, 255, 255))
        draw = ImageDraw.Draw(image)
        for c, text in enumerate(col_labels):
            draw.text((label_w + c * (w + gap), 3), text, fill=(0, 0, 0), font=self.font)
        for r, (text, row) in enumerate(zip(row_labels, cells)):
            y = label_h + r * (h + gap)
            draw.text((4, y + h // 2 - 6), text, fill=(0, 0, 0), font=self.font)
            for c, cell in enumerate(row):
                tile = self.rgb(cell).resize((cell.shape[1] * scale, cell.shape[0] * scale), Image.NEAREST)
                image.paste(tile, (label_w + c * (w + gap), y))
        image.save(path)

    def calibration(self, measures: list[HatchMeasure], path: Path) -> None:
        """Blurred darkness against spacing: one panel per force, one curve per layer count."""
        colours = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
        panel_w, panel_h, left, bottom, top, gap = 360, 300, 50, 40, 30, 20
        forces = sorted({m.force_n for m in measures})
        image = Image.new("RGB", (len(forces) * (panel_w + gap) + left, panel_h + bottom + top), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        s_max = max(SPACINGS) / MM
        for p, force in enumerate(forces):
            x0 = left + p * (panel_w + gap)
            draw.rectangle([x0, top, x0 + panel_w, top + panel_h], outline=(120, 120, 120))
            draw.text((x0 + 4, 8), f"force {force:g} N, blur sigma {BLUR_SIGMA / MM:g} mm", fill=(0, 0, 0),
                      font=self.font)
            for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
                y = top + panel_h * (1.0 - tick)
                draw.line([x0, y, x0 + 4, y], fill=(120, 120, 120))
                if p == 0:
                    draw.text((x0 - 30, y - 6), f"{tick:.1f}", fill=(0, 0, 0), font=self.font)
            for tick in (0.0, 1.0, 2.0, 3.0, 4.0):
                x = x0 + panel_w * tick / s_max
                draw.line([x, top + panel_h, x, top + panel_h - 4], fill=(120, 120, 120))
                draw.text((x - 4, top + panel_h + 4), f"{tick:g}", fill=(0, 0, 0), font=self.font)
            draw.text((x0 + panel_w // 2 - 40, top + panel_h + 20), "spacing (mm)", fill=(0, 0, 0), font=self.font)
            for layers in range(1, len(LAYER_ANGLES) + 1):
                pts = [(x0 + panel_w * m.spacing_mm / s_max, top + panel_h * (1.0 - m.blurred_mean))
                       for m in measures if m.force_n == force and m.layers == layers]
                draw.line(pts, fill=colours[layers - 1], width=2)
                for x, y in pts:
                    draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colours[layers - 1])
                draw.text((x0 + panel_w - 70, top + 8 + 14 * (layers - 1)), f"{layers} layer(s)",
                          fill=colours[layers - 1], font=self.font)
        image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pencil", type=Path, default=REPOSITORY_ROOT / PENCIL)
    parser.add_argument("--grades", type=Path, default=REPOSITORY_ROOT / GRADES)
    parser.add_argument("--grade", type=str, default="HB")
    parser.add_argument("--layers", type=Path, default=REPOSITORY_ROOT / LAYERS)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    grades = PencilGrade.load_all(args.grades)
    if args.grade not in grades:
        raise ValueError(f"grade {args.grade} not in {args.grades}: {sorted(grades)}")
    grade = grades[args.grade]
    pencil = grade.apply(PencilConfig.load(args.pencil))
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH), pencil)
    bench = PencilBench(cell, PROBE_MOTION)
    images = ProbeImages(pencil)
    t1 = time.perf_counter()

    line_measures, line_crops = LineProbe(bench).run()
    (out / "lines.json").write_text(json.dumps(dict(
        grade=asdict(grade), pencil=asdict(pencil), motion=asdict(PROBE_MOTION), line_length_mm=LINE_LENGTH / MM,
        line_phase_px=LINE_PHASE, margin_mm=LINE_MARGIN / MM, cap_length_mm=CAP_LENGTH / MM,
        direction="view right (world +y)", measures=[asdict(m) for m in line_measures]), indent=2) + "\n")
    images.grid([[line_crops[(f, p)] for p in range(1, PASSES + 1)] for f in LINE_FORCES],
                [f"{f:g} N" for f in LINE_FORCES], [f"{p} pass(es)" for p in range(1, PASSES + 1)], 1,
                out / "lines.png")
    t2 = time.perf_counter()

    texture = TextureProbe(bench).run()
    (out / "texture.json").write_text(json.dumps(asdict(texture), indent=2) + "\n")
    t3 = time.perf_counter()

    hatch = HatchProbe(bench)
    hatch_measures, hatch_crops = hatch.run()
    angle_measures = hatch.angles()
    (out / "hatch_calibration.json").write_text(json.dumps(dict(
        grade=asdict(grade), pencil=asdict(pencil), motion=asdict(PROBE_MOTION), blur_sigma_mm=BLUR_SIGMA / MM,
        field_mm=FIELD / MM,
        window_mm=WINDOW / MM, layer_angles_deg=list(LAYER_ANGLES),
        angle_convention="top-down view angle, counter-clockwise from view right (world +y); view up = world -x",
        line_offsets="k * spacing from the field centre across the lines, k integer",
        darkness="0 paper, 1 black; paper_tone / 255",
        entries=[asdict(m) for m in hatch_measures],
        single_layer_by_angle=[asdict(m) for m in angle_measures]), indent=2) + "\n")
    for force in HATCH_FORCES:
        for blurred in (False, True):
            cells = [[hatch_crops[(force, s, layer)][int(blurred)] for layer in range(1, len(LAYER_ANGLES) + 1)]
                     for s in SPACINGS]
            name = f"hatch_{force:g}N{'_blurred' if blurred else ''}.png"
            images.grid(cells, [f"{s / MM:g} mm" for s in SPACINGS],
                        [f"{layer} layer(s)" for layer in range(1, len(LAYER_ANGLES) + 1)], 1, out / name)
    images.calibration(hatch_measures, out / "calibration.png")
    t4 = time.perf_counter()

    table = LayerTable.measure(grade, line_measures, hatch_measures)
    stack_measures, _ = hatch.field(STACK_FORCE, STACK_SPACING)
    estimate = table.estimate(STACK_FORCE, STACK_SPACING, len(LAYER_ANGLES))
    stack = [StackMeasure(force_n=m.force_n, spacing_mm=m.spacing_mm, layers=m.layers, blurred_mean=m.blurred_mean,
                          table_estimate=e) for m, e in zip(stack_measures, estimate)]
    (out / "stack.json").write_text(json.dumps(dict(
        grade=asdict(grade), layer_angles_deg=list(LAYER_ANGLES), measures=[asdict(m) for m in stack]),
        indent=2) + "\n")
    (out / "layer_table.json").write_text(json.dumps(asdict(table), indent=2) + "\n")
    table.write(args.layers.resolve())
    t5 = time.perf_counter()

    summary = dict(grade=grade.name, setup_s=t1 - t0, lines_s=t2 - t1, texture_s=t3 - t2, hatch_s=t4 - t3,
                   stack_s=t5 - t4, total_s=t5 - t0, rows_fed=bench.rows_fed,
                   update_ms_mean=1e3 * bench.update_s / bench.rows_fed)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
