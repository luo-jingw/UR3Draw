"""Brush writing of glyphs: characters x glyph sources x em box sizes -> brush canonical episodes, one character each.

Per job (character, source, size), in one process:
1. The glyph from its source: `MakeMeAHanziSource` (`makemeahanzi`) or a `RegisteredFontSource` of the Phase 2 font
   catalog (`ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc`, `zhi_mang_xing`). A failed registration skips the job.
2. `GlyphPlacement.centred` on the canvas centre (`configs/canvas.json` `ur3_centre_xy`) with the em box size.
3. `BrushTargetBuilder` with `StrokeProfiler` (samples `SPACING` apart), `PressPlanner` (`--planner naive` or
   `direction`, `--swing-window`) and `MotionSettings` -> `BrushPlan`.
4. Ideal-tracking ink: `PlanInkReplay` on the rig's `BrushInk` (no arm), its paper mask.
5. The episode: `TargetSequence` of the plan's targets, `EpisodeRunner.run` on the brush `DrawingRig`; the episode
   gets `arrays/press_depth_planned` (the plan's depth per row) and `arrays/stroke_index`, and the attributes `char`,
   `font`, `placement` (top-left painter xy and size), `planner`, `motion`, `glyph_overlap`, `replay_overlap`,
   `clipped_share` and `width_error`.
6. Measures (`episodes.jsonl`, `samples.npz`, `rows.npz`):
   - glyph overlap (iou, precision, recall) of `arrays/paper_mask` and of the replay mask against the glyph raster
     (`GlyphRasterizer` on the paper raster's grid);
   - per stroke sample (`samples.npz`): heading, the angle between heading and the tip-set direction, the target
     width (2 x half-width), the planned depth and clipping, and the widths across the heading (`StrokeWidthProbe`,
     nearest inked run) of the stroke's own glyph outline, of the whole glyph, of the episode ink and of the replay
     ink, with the ink runs' lateral offsets. A sample is at a crossing when the whole glyph's run is longer than
     the own stroke's by more than `CROSSING_MARGIN`;
   - per row (`rows.npz`): planned depth, press depth after the step (`arrays/press_depth`), the planned depth rate
     |d_t - d_(t-1)| and the stroke index;
   - `EpisodeMetrics` (tip error, IK, contacts, limits), steps and wall times.
   With `--replay-only` the arm is not run: no canonical file, and only the replay measures.

The canonical file holds one language (`LANGUAGE`); the character is the episode attribute `char`.

Outputs: `data/generated/ur3/<run>/<name>.canonical.h5`; under `--obs-dir`: `episodes.jsonl`, `samples.npz`,
`rows.npz`, `summary.json`, `failures.json`.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars 永你好世界 --fonts makemeahanzi,lxgw_wenkai \
      --sizes 0.07 --planner direction --run phase4_demo --name demo --obs-dir runs/phase4_planning/demo
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.glyph_overlap import GlyphOverlap, GlyphRasterizer, glyph_overlap
from draw_metrics.stroke_width import StrokeWidthProbe
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.glyph import Glyph, GlyphSource
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registered_font import RegisteredFontSource, RegistrationError
from glyph_sources.stroke_registration import RegistrationConfig, StrokeRegistrar
from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.press_planner import PressPlanner
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler
from ur3_draw.brush_planning.target_builder import BrushPlan, BrushTargetBuilder, MotionSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS, BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
TEMPLATE_FONT: str = "makemeahanzi"
LANGUAGE: str = "write the character with a brush"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_ur3.py
WRIST_SIZE: tuple[int, int] = (240, 320)
SPACING: float = 0.002  # m between stroke samples: 2 mm per control step, 4 cm/s
TRAVEL_STEP: float = 0.004  # m per control step in the air
LIFT_HEIGHT: float = 0.045  # m above the paper: BURGER's lift height LIFT_Z (0.11 m) at canvas scale 0.5
APPROACH_HEIGHT: float = 0.008  # m above the paper where the slow final approach starts
APPROACH_STEP: float = 0.002  # m per control step
PLUNGE_STEP: float = 0.0005  # m per control step into the paper
RISE_STEP: float = 0.0005  # m per control step out of the paper
DWELL_STEPS: int = 2
DEPTH_LEAD_STEPS: int = 0
SWING_WINDOW: float = 0.0  # m
SWING_BAND_DEG: float = 30.0  # guarded headings around the tip-set direction
PROBE_STEP: float = 0.00005  # m along the probe line
PROBE_REACH: float = 0.03  # m on each side of a sample
CROSSING_MARGIN: float = 0.0003  # m
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md)
PROCESS_MIB: int = 512  # GPU memory of one rendering process, rounded up


@dataclass(frozen=True)
class Job:
    index: int  # episode index (svg_index attribute)
    char: str
    font: str
    size: float  # m, em box side


@dataclass(frozen=True)
class WidthSummary:
    samples: int  # samples not at a crossing
    crossing: int
    missed: int  # samples without ink within reach
    mean_error_mm: float  # ink run - own glyph run, signed
    mean_abs_error_mm: float
    p95_abs_error_mm: float
    mean_abs_offset_mm: float  # lateral offset of the ink run
    band_samples: int  # heading within BAND_DEG of the tip-set direction
    band_mean_abs_error_mm: float
    band_mean_error_mm: float


@dataclass(frozen=True)
class DepthSummary:
    pressed_rows: int  # planned depth > 0
    error_mean_mm: float  # |press depth after the step - planned depth|
    error_p95_mm: float
    steady_p95_mm: float  # planned depth rate <= STEADY_RATE
    transition_p95_mm: float


@dataclass(frozen=True)
class EpisodeLog:
    job: Job
    steps: int
    strokes: int
    samples: int
    clipped_share: float
    replay_overlap: GlyphOverlap
    replay_width: WidthSummary
    overlap: GlyphOverlap | None
    width: WidthSummary | None
    depth: DepthSummary | None
    metrics: EpisodeMetrics | None
    glyph_s: float
    plan_s: float
    replay_s: float
    run_s: float
    measure_s: float
    write_s: float


BAND_DEG: float = 20.0
STEADY_RATE: float = 0.0005  # m per step


class Sources:
    """Glyph sources by id, built once per process."""

    def __init__(self, fonts: list[str]) -> None:
        catalog = FontCatalog(GLYPH_ROOT)
        self.template = MakeMeAHanziSource(catalog.path(catalog.template()))
        registrar = StrokeRegistrar(RegistrationConfig.default())
        self.sources: dict[str, GlyphSource] = {TEMPLATE_FONT: self.template}
        for font in fonts:
            if font != TEMPLATE_FONT:
                self.sources[font] = RegisteredFontSource(font, self.template, catalog.reader(font), registrar)

    def glyph(self, font: str, char: str) -> Glyph:
        return self.sources[font].glyph(char)


class SampleTable:
    """Per-sample measures of the planned strokes, appended episode by episode."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, **values: np.ndarray) -> None:
        for key, value in values.items():
            self.columns.setdefault(key, []).append(np.asarray(value))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: np.concatenate(v) for k, v in self.columns.items()})


class Measures:
    def __init__(self, cell: Workcell, brush: BrushConfig) -> None:
        self.frame = cell.frame
        self.raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
        self.rasterizer = GlyphRasterizer(cell.frame)
        self.probe = StrokeWidthProbe(self.raster, PROBE_STEP, PROBE_REACH)
        angle = np.radians(brush.tip_set_angle_deg)
        self.tip_set = np.array([-np.sin(angle), np.cos(angle)])

    def glyph_masks(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, list[np.ndarray]]:
        strokes = self.rasterizer.stroke_masks(glyph, placement, self.raster)
        union = np.zeros_like(strokes[0])
        for m in strokes:
            union |= m
        return np.where(union, INK, 0).astype(np.uint8), [np.where(m, INK, 0).astype(np.uint8) for m in strokes]

    def samples(self, plan: BrushPlan, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                inks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, list[np.ndarray]] = {}
        for n, stroke in enumerate(plan.strokes):
            xy = stroke.samples.xy + self.frame.origin_world[None, :2]
            h = stroke.profile.heading
            normal = np.stack([-h[:, 1], h[:, 0]], axis=1)
            own = self.probe.runs(stroke_masks[stroke.stroke], xy, normal)
            union = self.probe.runs(glyph_mask, xy, normal)
            row = dict(stroke=np.full(len(xy), n), heading_tipset_deg=np.degrees(np.arccos(np.clip(h @ self.tip_set,
                                                                                                  -1.0, 1.0))),
                       target_width=stroke.profile.target_width, depth=stroke.profile.depth,
                       clipped=stroke.profile.clipped, glyph_width=own.width, union_width=union.width)
            for name, mask in inks.items():
                runs = self.probe.runs(mask, xy, normal)
                row[f"{name}_width"] = runs.width
                row[f"{name}_offset"] = runs.offset
            for key, value in row.items():
                out.setdefault(key, []).append(np.asarray(value))
        return {k: np.concatenate(v) for k, v in out.items()}

    @staticmethod
    def width_summary(s: dict[str, np.ndarray], ink: str) -> WidthSummary:
        crossing = ~np.isfinite(s["glyph_width"]) | (s["union_width"] - s["glyph_width"] > CROSSING_MARGIN)
        free = ~crossing
        width = s[f"{ink}_width"]
        missed = free & ~np.isfinite(width)
        valid = free & np.isfinite(width)
        error = 1e3 * (width[valid] - s["glyph_width"][valid])
        band = valid & (s["heading_tipset_deg"] <= BAND_DEG)
        band_error = 1e3 * (width[band] - s["glyph_width"][band])
        return WidthSummary(samples=int(free.sum()), crossing=int(crossing.sum()), missed=int(missed.sum()),
                            mean_error_mm=Measures._mean(error), mean_abs_error_mm=Measures._mean(np.abs(error)),
                            p95_abs_error_mm=float(np.percentile(np.abs(error), 95)) if len(error) else float("nan"),
                            mean_abs_offset_mm=Measures._mean(1e3 * np.abs(s[f"{ink}_offset"][valid])),
                            band_samples=int(band.sum()), band_mean_abs_error_mm=Measures._mean(np.abs(band_error)),
                            band_mean_error_mm=Measures._mean(band_error))

    @staticmethod
    def depth_summary(planned: np.ndarray, actual: np.ndarray) -> DepthSummary:
        pressed = planned > 0.0
        rate = np.abs(np.diff(planned, prepend=planned[0]))
        error = 1e3 * np.abs(actual - planned)
        steady = pressed & (rate <= STEADY_RATE)
        transition = pressed & ~steady
        return DepthSummary(pressed_rows=int(pressed.sum()), error_mean_mm=Measures._mean(error[pressed]),
                            error_p95_mm=Measures._p95(error[pressed]), steady_p95_mm=Measures._p95(error[steady]),
                            transition_p95_mm=Measures._p95(error[transition]))

    @staticmethod
    def _mean(v: np.ndarray) -> float:
        return float(np.mean(v)) if len(v) else float("nan")

    @staticmethod
    def _p95(v: np.ndarray) -> float:
        return float(np.percentile(v, 95)) if len(v) else float("nan")


class GpuMemory:
    @staticmethod
    def device() -> tuple[int, int]:
        """Device used and total MiB."""
        used, total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     check=True).stdout.split(",")
        return int(used), int(total)

    @staticmethod
    def process(pid: int) -> int:
        """MiB of `pid` in the `nvidia-smi` process table."""
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout.splitlines()
        mib = 0
        in_table = False
        for line in table:
            in_table = in_table or "Processes:" in line
            parts = line.split()
            if in_table and len(parts) > 6 and parts[-1] == "|" and parts[-2].endswith("MiB") and parts[4].isdigit():
                if int(parts[4]) == pid:
                    mib += int(parts[-2][:-3])
        return mib


def jobs_of(chars: str, fonts: list[str], sizes: list[float]) -> list[Job]:
    jobs = []
    for size in sizes:
        for font in fonts:
            for char in chars:
                jobs.append(Job(index=len(jobs), char=char, font=font, size=size))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--fonts", required=True, help="comma-separated source ids")
    parser.add_argument("--sizes", required=True, help="comma-separated em box sizes, m")
    parser.add_argument("--planner", choices=("naive", "direction"), required=True)
    parser.add_argument("--swing-window", type=float, default=SWING_WINDOW, help="m, 0 = no swing guard")
    parser.add_argument("--swing-band", type=float, default=SWING_BAND_DEG, help="deg around the tip-set direction")
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    parser.add_argument("--plunge-step", type=float, default=PLUNGE_STEP)
    parser.add_argument("--rise-step", type=float, default=RISE_STEP)
    parser.add_argument("--dwell-steps", type=int, default=DWELL_STEPS)
    parser.add_argument("--depth-lead", type=int, default=DEPTH_LEAD_STEPS)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--run", help="output run directory (not with --replay-only)")
    parser.add_argument("--name", help="canonical file name (not with --replay-only)")
    parser.add_argument("--obs-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.replay_only and (args.run is None or args.name is None or os.environ.get("MUJOCO_GL") != "egl"):
        raise SystemExit("episodes need --run, --name and MUJOCO_GL=egl")
    obs_dir = args.obs_dir.resolve()
    obs_dir.mkdir(parents=True, exist_ok=True)
    fonts = [f for f in args.fonts.split(",") if f]
    jobs = jobs_of(args.chars, fonts, [float(s) for s in args.sizes.split(",") if s])
    t_start = time.perf_counter()

    brush = BrushConfig.load(args.brush)
    cell = Workcell(REPOSITORY_ROOT, brush)
    sources = Sources(fonts)
    motion = MotionSettings(spacing=SPACING, travel_step=TRAVEL_STEP, lift_height=LIFT_HEIGHT,
                            approach_height=APPROACH_HEIGHT, approach_step=APPROACH_STEP,
                            plunge_step=args.plunge_step, rise_step=args.rise_step, dwell_steps=args.dwell_steps,
                            depth_lead_steps=args.depth_lead)
    planner = PressPlanner(brush, direction=args.planner == "direction", swing_window=args.swing_window,
                           swing_band_deg=args.swing_band, substeps=INK_SUBSTEPS)
    builder = BrushTargetBuilder(StrokeProfiler(), planner, BrushFootprintModel(brush), cell.canvas, motion)
    replay = PlanInkReplay(cell.canvas, cell.frame)
    measures = Measures(cell, brush)
    if args.replay_only:
        scene = DrawingRig.tool_scene(cell, 1, "brush")
        replay_ink = DrawingRig.tool_ink(cell, scene, "brush")
        rig = None
        output = None
    else:
        used, total = GpuMemory.device()
        if total - used < MIN_FREE_MIB + PROCESS_MIB:
            raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} + {PROCESS_MIB} MiB needed")
        backend = cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE)
        rig = DrawingRig.build(cell, 1, backend, "brush")
        replay_ink = rig.ink
        run_dir = OUTPUT_ROOT / args.run
        run_dir.mkdir(parents=True, exist_ok=True)
        output = UR3CanonicalOutput(run_dir / f"{args.name}.canonical.h5", LANGUAGE, backend, brush)
    if not isinstance(replay_ink, BrushInk):
        raise TypeError("the brush rig has no BrushInk")
    setup_s = time.perf_counter() - t_start
    planner_record = dict(mode=args.planner, swing_window=args.swing_window, swing_band_deg=args.swing_band,
                          substeps=INK_SUBSTEPS)

    sample_table = SampleTable()
    row_table = SampleTable()
    failures = []
    gpu_mib = 0
    with open(obs_dir / "episodes.jsonl", "w") as log:
        for job in jobs:
            t0 = time.perf_counter()
            try:
                glyph = sources.glyph(job.font, job.char)
            except RegistrationError as error:
                failures.append(dict(job=asdict(job), reason=str(error)))
                continue
            placement = GlyphPlacement.centred(np.asarray(cell.canvas.canvas_map.ur3_centre_xy), job.size)
            t1 = time.perf_counter()
            plan = builder.build([(glyph, placement)])
            t2 = time.perf_counter()
            replay_mask = replay.replay(plan, replay_ink).paper_mask
            t3 = time.perf_counter()
            glyph_mask, stroke_masks = measures.glyph_masks(glyph, placement)
            inks = {"replay": replay_mask}
            episode = metrics = None
            if rig is not None:
                sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE,
                                          source=TargetSource(kind="svg", path=f"glyph:{job.font}:{job.char}",
                                                              episode_index=-1, trimmed_rows=0))
                episode, metrics = rig.runner.run(sequence, job.index)
                inks["ink"] = episode.arrays["paper_mask"]
            t4 = time.perf_counter()
            samples = measures.samples(plan, glyph_mask, stroke_masks, inks)
            clipped_share = float(np.mean(samples["clipped"]))
            replay_overlap = glyph_overlap(replay_mask, glyph_mask)
            overlap = width = depth = None
            if episode is not None:
                overlap = glyph_overlap(inks["ink"], glyph_mask)
                width = Measures.width_summary(samples, "ink")
                depth = Measures.depth_summary(plan.depth, episode.arrays["press_depth"])
                row_table.add(episode=np.full(len(plan.depth), job.index), planned=plan.depth,
                              actual=episode.arrays["press_depth"], stroke=plan.stroke_index)
            sample_table.add(episode=np.full(len(samples["stroke"]), job.index), **samples)
            t5 = time.perf_counter()
            if episode is not None and output is not None:
                episode.arrays["press_depth_planned"] = plan.depth
                episode.arrays["stroke_index"] = plan.stroke_index
                episode.meta.update(char=job.char, font=job.font,
                                    placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                                    planner=planner_record, motion=asdict(motion), glyph_overlap=asdict(overlap),
                                    replay_overlap=asdict(replay_overlap), clipped_share=clipped_share,
                                    width_error=asdict(width))
                output.add(episode)
                gpu_mib = max(gpu_mib, GpuMemory.process(os.getpid()))
            t6 = time.perf_counter()
            entry = EpisodeLog(job=job, steps=len(plan.depth), strokes=len(plan.strokes), samples=len(samples["stroke"]),
                               clipped_share=clipped_share, replay_overlap=replay_overlap,
                               replay_width=Measures.width_summary(samples, "replay"), overlap=overlap, width=width,
                               depth=depth, metrics=metrics, glyph_s=t1 - t0, plan_s=t2 - t1, replay_s=t3 - t2,
                               run_s=t4 - t3, measure_s=t5 - t4, write_s=t6 - t5)
            log.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            log.flush()
            del episode
    sample_table.save(obs_dir / "samples.npz")
    if row_table.columns:
        row_table.save(obs_dir / "rows.npz")
    validation = output.close() if output is not None else None
    if rig is not None:
        rig.close()
    (obs_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
    summary = dict(jobs=len(jobs), failed=len(failures), setup_s=setup_s, wall_s=time.perf_counter() - t_start,
                   gpu_mib=gpu_mib, validation=validation, brush=asdict(brush), planner=planner_record,
                   motion=asdict(motion), args={k: str(v) for k, v in vars(args).items()})
    (obs_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
