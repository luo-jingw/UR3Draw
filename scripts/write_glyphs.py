"""Brush writing of glyphs: characters x glyph sources x em box sizes -> brush canonical episodes, one character each.

Per job (character, source, size), in one process:
1. The glyph from its source (`GlyphSourceSet`, through the registration cache under `--cache-dir` when given):
   `MakeMeAHanziSource` (`makemeahanzi`) or a `RegisteredFontSource` of the Phase 2 font catalog (`ma_shan_zheng`,
   `lxgw_wenkai`, `noto_serif_sc`, `zhi_mang_xing`). A failed registration skips the job.
2. `GlyphEpisodeFactory.make` (`ur3_draw/brush_planning/glyph_episode.py`): placement centred on the canvas centre
   with the em box size, `BrushPlan` (`ADOPTED_MOTION` with the plunge, rise, dwell and lead options,
   `--planner naive` or `direction`; `--technique none`, or `ends` with `TechniqueSettings` from the technique
   options, `ur3_draw/brush_planning/stroke_technique.py`),
   the ideal-tracking ink of `PlanInkReplay` on the rig's `BrushInk` (no arm), the episode on the brush
   `DrawingRig` with `arrays/press_depth_planned`, `arrays/yaw_planned`, `arrays/stroke_index` and the attributes
   `char`, `font`, `placement`, `planner`, `motion` (motion settings, technique and its settings), `glyph_overlap`,
   `replay_overlap`, `clipped_share` and `width_error`.
3. Measures (`episodes.jsonl`, `samples.npz`, `rows.npz`, `ends.npz`):
   - glyph overlap (iou, precision, recall) of `arrays/paper_mask` and of the replay mask against the glyph raster
     (`GlyphRasterizer` on the paper raster's grid);
   - per stroke sample (`samples.npz`): heading, the angle between heading and the tip-set direction, the target
     width (2 x half-width), the planned depth and clipping, and the widths across the heading (`StrokeWidthProbe`,
     nearest inked run) of the stroke's own glyph outline, of the whole glyph, of the episode ink and of the replay
     ink, with the ink runs' lateral offsets. A sample is at a crossing when the whole glyph's run is longer than
     the own stroke's by more than `CROSSING_MARGIN`;
   - per row (`rows.npz`): planned depth, press depth after the step (`arrays/press_depth`), the planned depth rate
     |d_t - d_(t-1)|, the stroke index, and the planned and executed tool yaw (`arrays/yaw_planned`,
     `arrays/yaw`, rad about world z);
   - per glyph stroke (`ends.npz`, for either technique): `StrokeEndAnalyzer(StrokeEndSettings.default())` of the
     stroke, placed with the episode's placement: the first and last point of the glyph's median and of the extended
     median (painter m), the extension statuses, the entry and exit kinds, the extensions and the head, body and tail
     half-widths (m);
   - `EpisodeMetrics` (tip error, IK, contacts, limits), steps and wall times.
   With `--replay-only` the arm is not run: no canonical file, and only the replay measures.

The canonical file holds one language (`LANGUAGE`); the character is the episode attribute `char`.

The technique options (`--contact-depth` ... `--tail-hold-rows`, defaults `TechniqueSettings.default()`) apply to
`--technique ends` only; `summary.json` and the `motion` attribute record the settings used ("none": None).

`--brush` selects the brush and its footprint model (`configs/brush.json` kinematic, `configs/brush_dragged.json`
dragged-contact); `summary.json` records it as the `generation` attribute does (`UR3CanonicalOutput.brush_record`).

`--command-delay` (control steps, default 0) delays every joint command of the arm (`UR3DrawingEnv`): the command of
step t becomes the servo setpoint at step t + d; the canonical file's `backend_config` records it.

`--lean-deg B --lean-azimuth-deg A` (default 0, 0) lean the handle by B degrees from vertical, its top towards the
painter-xy azimuth A (degrees from +x towards +y), on every row of every episode on the arm (`ConstantLeanRunner`;
`ToolOrientation`, `ur3_draw/kinematics/tool_orientation.py`); a lean above 0 makes the episodes leaned
(`EpisodeRunner`: the ink reads the simulated lean, the episode records `arrays/lean_planned`,
`lean_azimuth_planned`, `lean`, `lean_azimuth`, and `rows.npz` the executed `lean` and `lean_azimuth`). The
ideal-tracking replay keeps the handle vertical, so a lean is refused with `--replay-only`, and the replay measures
of a leaned run are those of the vertical handle.

`--contact-path` (dragged brush only) plans the handle rows so that the dragged contact follows the samples
(`ContactPathPlanner`, `ur3_draw/brush_planning/contact_path.py`), with corner arcs above `--arc-threshold-deg`
(default `ContactPathSettings.default()`); the `motion` attribute records it as `contact_path`.

Arm lag (`ArmLagSettings`, `ur3_draw/brush_planning/target_builder.py`): `--touch-dwell N` holds each stroke N more
rows at the paper top at the end of its approach, before it touches down (default `ARM_LAG_TOUCH_DWELL`),
`--landing-dwell N` holds the first contact row of each stroke N more rows, `--bend-dwell N` holds each bend sample of
a stroke's written path N more rows, a bend turning by at least `--bend-angle-deg` (default `DEFAULT_BEND_ANGLE_DEG`)
over `--bend-window` m of arc on each side (default `ARM_LAG_WINDOW`, 6 mm), and `--bend-spacing M` (default
`ARM_LAG_SPACING`, 1 mm) moves at most M m per row in xy within the window of a bend. With `--arm-lag on` (the
default) the settings are always used: the slower step through bends and the touch-down hold, with no other holds
unless given; `--arm-lag off` plans rows without arm lag (no other arm-lag option allowed). The `motion` attribute
records them as `arm_lag`, absent with `--arm-lag off`.

Outputs: `data/generated/ur3/<run>/<name>.canonical.h5`; under `--obs-dir`: `episodes.jsonl`, `samples.npz`,
`rows.npz`, `ends.npz`, `summary.json`, `failures.json`.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/write_glyphs.py --chars 永你好世界 --fonts makemeahanzi,lxgw_wenkai \
      --sizes 0.07 --planner direction --technique ends --cache-dir data/generated/ur3/phase5_glyph_cache \
      --run phase4_demo --name demo --obs-dir runs/brush/planning/demo
"""

import argparse
import dataclasses
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from burger.data.canonical import Episode

from burger_repro.target_sequence import TargetSequence
from draw_metrics.brush_episode_measures import DepthSummary, WidthSummary
from draw_metrics.glyph_overlap import GlyphOverlap
from glyph_sources.registered_font import RegistrationError
from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_episode import LANGUAGE, GlyphEpisodeFactory, GlyphJob
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer, StrokeEndSettings
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import DEFAULT_BEND_ANGLE_DEG, DEFAULT_BEND_WINDOW, ArmLagSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics, EpisodeRunner
from ur3_draw.runtime.gpu_sampler import GpuSampler

ARM_LAG_SPACING: float = 0.001  # m per row through bends (docs/ur3_brush.md → Arm lag at landings and bends)
ARM_LAG_WINDOW: float = 0.006  # m of arc on each side of a bend
ARM_LAG_TOUCH_DWELL: int = 5  # rows held at the paper top before each stroke touches down

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_ur3.py
WRIST_SIZE: tuple[int, int] = (240, 320)
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md)
PROCESS_MIB: int = 512  # GPU memory of one rendering process, rounded up
TECHNIQUES: tuple[str, str] = ("none", "ends")


@dataclass(frozen=True)
class EpisodeLog:
    job: GlyphJob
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


class ConstantLeanRunner(EpisodeRunner):
    """The rig's episode runner with one tool lean on every row (`--lean-deg`, `--lean-azimuth-deg`): the glyph
    episodes pass the plan's yaw offsets only, and this runner adds the lean (rad) and its azimuth (rad) of the run."""

    def __init__(self, rig: DrawingRig, cell: Workcell, lean: float, lean_azimuth: float) -> None:
        super().__init__(rig.env, rig.ik, rig.monitor, cell.canvas, cell.frame, rig.ink)
        self.lean = lean
        self.lean_azimuth = lean_azimuth

    def run(self, sequence: TargetSequence, index: int, yaw_offset: np.ndarray, lean: np.ndarray | None = None,
            lean_azimuth: np.ndarray | None = None) -> tuple[Episode, EpisodeMetrics]:
        if lean is not None or lean_azimuth is not None:
            raise ValueError("the constant-lean runner takes no per-row leans")
        rows = len(sequence.targets)
        return super().run(sequence, index, yaw_offset, np.full(rows, self.lean), np.full(rows, self.lean_azimuth))


class SampleTable:
    """Per-sample measures of the planned strokes, appended episode by episode."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, **values: np.ndarray) -> None:
        for key, value in values.items():
            self.columns.setdefault(key, []).append(np.asarray(value))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: np.concatenate(v) for k, v in self.columns.items()})


def stroke_ends(analyzer: StrokeEndAnalyzer, glyph: Glyph, placement: GlyphPlacement) -> dict[str, np.ndarray]:
    """Columns of `ends.npz` for the strokes of one glyph."""
    rows: dict[str, list] = {}
    for k, stroke in enumerate(glyph.strokes):
        e = analyzer.analyze(stroke)
        original = placement.to_painter(stroke.median[[0, -1]])
        extended = placement.to_painter(e.median[[0, -1]])
        values = dict(stroke=k, head_xy=original[0], tail_xy=original[1], extended_head_xy=extended[0],
                      extended_tail_xy=extended[1], head_status=e.head_status.value, tail_status=e.tail_status.value,
                      entry=e.entry.value, exit=e.exit.value, head_extension=e.head_extension * placement.size,
                      tail_extension=e.tail_extension * placement.size,
                      head_half_width=e.head_half_width * placement.size,
                      body_half_width=e.body_half_width * placement.size,
                      tail_half_width=e.tail_half_width * placement.size)
        for key, value in values.items():
            rows.setdefault(key, []).append(value)
    return {key: np.array(value) for key, value in rows.items()}


def arm_lag_of(args: argparse.Namespace) -> ArmLagSettings | None:
    """The arm-lag settings of the options: with `--arm-lag on` (the default) a slower step through bends
    (`--bend-spacing`, default `ARM_LAG_SPACING`, within `--bend-window`, default `ARM_LAG_WINDOW`, of bends turning by
    at least `--bend-angle-deg`) and the holds; with `--arm-lag off` None (rows without arm lag), and the other
    arm-lag options are refused."""
    if args.arm_lag == "off":
        given = [args.landing_dwell, args.bend_dwell]
        options = (args.touch_dwell, args.bend_angle_deg, args.bend_window, args.bend_spacing)
        if any(given) or any(v is not None for v in options):
            raise SystemExit("--arm-lag off takes no other arm-lag option")
        return None
    angle = DEFAULT_BEND_ANGLE_DEG if args.bend_angle_deg is None else args.bend_angle_deg
    return ArmLagSettings(touch_dwell=ARM_LAG_TOUCH_DWELL if args.touch_dwell is None else args.touch_dwell,
                          landing_dwell=args.landing_dwell, bend_dwell=args.bend_dwell,
                          bend_angle=float(np.radians(angle)),
                          bend_window=ARM_LAG_WINDOW if args.bend_window is None else args.bend_window,
                          bend_spacing=ARM_LAG_SPACING if args.bend_spacing is None else args.bend_spacing)


def jobs_of(chars: str, fonts: list[str], sizes: list[float]) -> list[GlyphJob]:
    jobs = []
    for size in sizes:
        for font in fonts:
            for char in chars:
                jobs.append(GlyphJob(index=len(jobs), char=char, font=font, size=size))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--fonts", required=True, help="comma-separated source ids")
    parser.add_argument("--sizes", required=True, help="comma-separated em box sizes, m")
    parser.add_argument("--planner", choices=("naive", "direction"), required=True)
    parser.add_argument("--technique", choices=TECHNIQUES, required=True)
    technique_default = TechniqueSettings.default()
    parser.add_argument("--contact-depth", type=float, default=technique_default.contact_depth)
    parser.add_argument("--press-step", type=float, default=technique_default.press_step)
    parser.add_argument("--reverse-length", type=float, default=technique_default.reverse_length)
    parser.add_argument("--head-factor", type=float, default=technique_default.head_factor)
    parser.add_argument("--head-dwell-rows", type=int, default=technique_default.head_dwell_rows)
    parser.add_argument("--return-length", type=float, default=technique_default.return_length)
    parser.add_argument("--tail-hold-rows", type=int, default=technique_default.tail_hold_rows)
    parser.add_argument("--contact-path", action="store_true", help="dragged brush: handle rows leading the contact")
    parser.add_argument("--arc-threshold-deg", type=float,
                        help="with --contact-path; default ContactPathSettings.default()")
    parser.add_argument("--cache-dir", type=Path, help="registration cache root; registers anew without it")
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    parser.add_argument("--plunge-step", type=float, default=ADOPTED_MOTION.plunge_step)
    parser.add_argument("--rise-step", type=float, default=ADOPTED_MOTION.rise_step)
    parser.add_argument("--dwell-steps", type=int, default=ADOPTED_MOTION.dwell_steps)
    parser.add_argument("--depth-lead", type=int, default=ADOPTED_MOTION.depth_lead_steps)
    parser.add_argument("--arm-lag", choices=("on", "off"), default="on",
                        help="rows for the arm's lag: on (slow step through bends, holds as given) or off (no arm lag)")
    parser.add_argument("--touch-dwell", type=int,
                        help=f"rows held at the paper top before each touch-down; default {ARM_LAG_TOUCH_DWELL}")
    parser.add_argument("--landing-dwell", type=int, default=0, help="rows held at each stroke's first contact row")
    parser.add_argument("--bend-dwell", type=int, default=0, help="rows held at each bend sample")
    parser.add_argument("--bend-angle-deg", type=float, help=f"least turn of a bend; default {DEFAULT_BEND_ANGLE_DEG}")
    parser.add_argument("--bend-window", type=float, help=f"m of arc on each side; default {ARM_LAG_WINDOW}")
    parser.add_argument("--bend-spacing", type=float,
                        help=f"m per row in xy within the window of a bend; default {ARM_LAG_SPACING}")
    parser.add_argument("--command-delay", type=int, default=0,
                        help="control steps from a joint command to its servo setpoint on the arm")
    parser.add_argument("--lean-deg", type=float, default=0.0,
                        help="handle lean from vertical on every row on the arm, deg in [0, 90)")
    parser.add_argument("--lean-azimuth-deg", type=float, default=0.0,
                        help="painter-xy direction of the handle top's lean, deg from +x towards +y")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--run", help="output run directory (not with --replay-only)")
    parser.add_argument("--name", help="canonical file name (not with --replay-only)")
    parser.add_argument("--obs-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.replay_only and (args.run is None or args.name is None or os.environ.get("MUJOCO_GL") != "egl"):
        raise SystemExit("episodes need --run, --name and MUJOCO_GL=egl")
    if not 0.0 <= args.lean_deg < 90.0:
        raise SystemExit(f"--lean-deg {args.lean_deg}, expected [0, 90)")
    if args.replay_only and args.lean_deg != 0.0:
        raise SystemExit("--lean-deg needs the arm: the ideal-tracking replay keeps the handle vertical")
    obs_dir = args.obs_dir.resolve()
    obs_dir.mkdir(parents=True, exist_ok=True)
    fonts = [f for f in args.fonts.split(",") if f]
    jobs = jobs_of(args.chars, fonts, [float(s) for s in args.sizes.split(",") if s])
    t_start = time.perf_counter()

    brush = BrushConfig.load(args.brush)
    cell = Workcell(REPOSITORY_ROOT, brush)
    sources = GlyphSourceSet(GLYPH_ROOT, fonts, args.cache_dir.resolve() if args.cache_dir else None)
    motion = dataclasses.replace(ADOPTED_MOTION, plunge_step=args.plunge_step, rise_step=args.rise_step,
                                 dwell_steps=args.dwell_steps, depth_lead_steps=args.depth_lead)
    technique = None
    if args.technique == "ends":
        technique = TechniqueSettings(contact_depth=args.contact_depth, press_step=args.press_step,
                                      reverse_length=args.reverse_length, head_factor=args.head_factor,
                                      head_dwell_rows=args.head_dwell_rows, return_length=args.return_length,
                                      tail_hold_rows=args.tail_hold_rows)
    contact_path = None
    if args.contact_path:
        contact_path = ContactPathSettings.default()
        if args.arc_threshold_deg is not None:
            contact_path = ContactPathSettings(arc_threshold_deg=args.arc_threshold_deg)
    elif args.arc_threshold_deg is not None:
        raise SystemExit("--arc-threshold-deg needs --contact-path")
    analyzer = StrokeEndAnalyzer(StrokeEndSettings.default())
    if args.replay_only:
        scene = DrawingRig.tool_scene(cell, 1, "brush")
        replay_ink = DrawingRig.tool_ink(cell, scene, "brush")
        rig = None
        output = None
    else:
        used, total, _ = GpuSampler.sample(set())
        if total - used < MIN_FREE_MIB + PROCESS_MIB:
            raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} + {PROCESS_MIB} MiB needed")
        backend = cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE, args.command_delay)
        rig = DrawingRig.build(cell, 1, backend, "brush")
        if args.lean_deg != 0.0:
            rig.runner = ConstantLeanRunner(rig, cell, float(np.radians(args.lean_deg)),
                                            float(np.radians(args.lean_azimuth_deg)))
        replay_ink = rig.ink
        run_dir = OUTPUT_ROOT / args.run
        run_dir.mkdir(parents=True, exist_ok=True)
        output = UR3CanonicalOutput(run_dir / f"{args.name}.canonical.h5", LANGUAGE, backend, brush)
    if not isinstance(replay_ink, BrushInk):
        raise TypeError("the brush rig has no BrushInk")
    planner = GlyphPlanner(cell, motion, args.planner, technique, contact_path, arm_lag_of(args))
    factory = GlyphEpisodeFactory(planner, replay_ink, rig)
    setup_s = time.perf_counter() - t_start

    sample_table = SampleTable()
    row_table = SampleTable()
    end_table = SampleTable()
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
            t1 = time.perf_counter()
            result = factory.make(job, glyph)
            if result.episode is not None:
                arrays = result.episode.arrays
                lean_columns = (dict(lean=arrays["lean"], lean_azimuth=arrays["lean_azimuth"]) if "lean" in arrays
                                else {})
                row_table.add(episode=np.full(len(result.plan.depth), job.index), planned=result.plan.depth,
                              actual=arrays["press_depth"], stroke=result.plan.stroke_index,
                              yaw_planned=arrays["yaw_planned"], yaw=arrays["yaw"], **lean_columns)
            columns = result.samples.columns()
            sample_table.add(episode=np.full(len(result.samples.stroke), job.index), **columns)
            ends = stroke_ends(analyzer, glyph, result.placement)
            end_table.add(episode=np.full(len(glyph.strokes), job.index), **ends)
            t5 = time.perf_counter()
            if result.episode is not None and output is not None:
                output.add(result.episode)
                gpu_mib = max(gpu_mib, sum(GpuSampler.sample({os.getpid()})[2].values()))
            t6 = time.perf_counter()
            entry = EpisodeLog(job=job, steps=len(result.plan.depth), strokes=len(result.plan.strokes),
                               samples=len(result.samples.stroke), clipped_share=result.clipped_share,
                               replay_overlap=result.replay_overlap, replay_width=result.replay_width,
                               overlap=result.overlap, width=result.width, depth=result.depth,
                               metrics=result.metrics, glyph_s=t1 - t0, plan_s=result.plan_s,
                               replay_s=result.replay_s, run_s=result.run_s,
                               measure_s=(t5 - t1) - result.plan_s - result.replay_s - result.run_s,
                               write_s=t6 - t5)
            log.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            log.flush()
            del result
    sample_table.save(obs_dir / "samples.npz")
    if row_table.columns:
        row_table.save(obs_dir / "rows.npz")
    if end_table.columns:
        end_table.save(obs_dir / "ends.npz")
    validation = output.close() if output is not None else None
    if rig is not None:
        rig.close()
    (obs_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
    summary = dict(jobs=len(jobs), failed=len(failures), setup_s=setup_s, wall_s=time.perf_counter() - t_start,
                   gpu_mib=gpu_mib, validation=validation, brush=UR3CanonicalOutput.brush_record(brush),
                   planner=factory.planner.planner_record, motion=factory.planner.motion_record,
                   args={k: str(v) for k, v in vars(args).items()})
    (obs_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
