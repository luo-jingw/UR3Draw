"""Brush writing of glyphs: characters x glyph sources x em box sizes -> brush canonical episodes, one character each.

Per job (character, source, size), in one process:
1. The glyph from its source (`GlyphSourceSet`): `MakeMeAHanziSource` (`makemeahanzi`) or a `RegisteredFontSource`
   of the Phase 2 font catalog (`ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc`, `zhi_mang_xing`). A failed
   registration skips the job.
2. `GlyphEpisodeFactory.make` (`ur3_draw/brush_planning/glyph_episode.py`): placement centred on the canvas centre
   with the em box size, `BrushPlan` (`ADOPTED_MOTION` with the plunge, rise, dwell and lead options,
   `--planner naive` or `direction`),
   the ideal-tracking ink of `PlanInkReplay` on the rig's `BrushInk` (no arm), the episode on the brush
   `DrawingRig` with `arrays/press_depth_planned`, `arrays/stroke_index` and the attributes `char`, `font`,
   `placement`, `planner`, `motion`, `glyph_overlap`, `replay_overlap`, `clipped_share` and `width_error`.
3. Measures (`episodes.jsonl`, `samples.npz`, `rows.npz`):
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
import dataclasses
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from draw_metrics.brush_episode_measures import DepthSummary, WidthSummary
from draw_metrics.glyph_overlap import GlyphOverlap
from glyph_sources.registered_font import RegistrationError
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_episode import LANGUAGE, GlyphEpisodeFactory, GlyphJob
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics
from ur3_draw.runtime.gpu_sampler import GpuSampler

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_ur3.py
WRIST_SIZE: tuple[int, int] = (240, 320)
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md)
PROCESS_MIB: int = 512  # GPU memory of one rendering process, rounded up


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


class SampleTable:
    """Per-sample measures of the planned strokes, appended episode by episode."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, **values: np.ndarray) -> None:
        for key, value in values.items():
            self.columns.setdefault(key, []).append(np.asarray(value))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: np.concatenate(v) for k, v in self.columns.items()})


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
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    parser.add_argument("--plunge-step", type=float, default=ADOPTED_MOTION.plunge_step)
    parser.add_argument("--rise-step", type=float, default=ADOPTED_MOTION.rise_step)
    parser.add_argument("--dwell-steps", type=int, default=ADOPTED_MOTION.dwell_steps)
    parser.add_argument("--depth-lead", type=int, default=ADOPTED_MOTION.depth_lead_steps)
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
    sources = GlyphSourceSet(GLYPH_ROOT, fonts, None)
    motion = dataclasses.replace(ADOPTED_MOTION, plunge_step=args.plunge_step, rise_step=args.rise_step,
                                 dwell_steps=args.dwell_steps, depth_lead_steps=args.depth_lead)
    if args.replay_only:
        scene = DrawingRig.tool_scene(cell, 1, "brush")
        replay_ink = DrawingRig.tool_ink(cell, scene, "brush")
        rig = None
        output = None
    else:
        used, total, _ = GpuSampler.sample(set())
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
    factory = GlyphEpisodeFactory(GlyphPlanner(cell, motion, args.planner), replay_ink, rig)
    setup_s = time.perf_counter() - t_start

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
            t1 = time.perf_counter()
            result = factory.make(job, glyph)
            if result.episode is not None:
                row_table.add(episode=np.full(len(result.plan.depth), job.index), planned=result.plan.depth,
                              actual=result.episode.arrays["press_depth"], stroke=result.plan.stroke_index)
            columns = result.samples.columns()
            sample_table.add(episode=np.full(len(result.samples.stroke), job.index), **columns)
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
    validation = output.close() if output is not None else None
    if rig is not None:
        rig.close()
    (obs_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
    summary = dict(jobs=len(jobs), failed=len(failures), setup_s=setup_s, wall_s=time.perf_counter() - t_start,
                   gpu_mib=gpu_mib, validation=validation, brush=asdict(brush), planner=factory.planner.planner_record,
                   motion=asdict(motion), args={k: str(v) for k, v in vars(args).items()})
    (obs_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
