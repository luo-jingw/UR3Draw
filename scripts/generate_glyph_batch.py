"""Batch generation of brush glyph episodes over characters x fonts (plan Phase 5).

Sections:
- `run`: characters of a character set (`--charset gb2312_level1` or `makemeahanzi`; `--sample N` seeded random
  characters, 0 for all) x fonts (`--fonts`, source ids of `GlyphSourceSet`) at one em box size (`--size`).
  1. Job list: per font the characters it covers, in character-set order, cut into chunks of `--chunk` characters;
     one canonical file per (font, chunk): `data/generated/ur3/<run>/<font>/chunk_<k>.canonical.h5`. The queue holds
     the chunks chunk-major (chunk 0 of every font, then chunk 1, ...). The episode index (`svg_index`) of a
     character is its position in the character set, the same in every font.
  2. `--workers` spawned processes. Each builds the brush `DrawingRig`, the `GlyphSourceSet` (with the registration
     cache under `--cache-dir` when given) and a `GlyphEpisodeFactory` once, then takes chunks from the queue until
     it is empty. After `--deadline-s` seconds from the start, workers take no further chunk (a time-bounded batch);
     skipped chunks are logged.
  3. Per character (`GlyphEpisodeFactory.make`, the episode construction of `scripts/write_glyphs.py`): glyph lookup
     (template, registration or cache), plan, ideal-tracking replay, the episode on the arm, measures, then the
     episode is added to the chunk's file. A failed registration writes no episode. A worker writes one line per
     character to `worker_<rank>.jsonl` (`JobLog`) and one per chunk to `chunks_<rank>.jsonl` (`ChunkLog`), and its
     totals and peak RSS to `worker_<rank>.json`.
  4. Categories of a job (`JobLog.categories`): `registration_failure` (no episode), and for written episodes
     `planning_clip` (clipped share > 0), `ik` (IK non-converged steps), `limits` (joint- or tip-speed violations,
     elbow or wrist-axis entries below the limit or in the band), `contact` (arm contact steps) and
     `registration_flag` (a `GlyphFlags` flag of the registration).
  5. `nvidia-smi` every second (`GpuSampler`, `gpu_samples.csv`): the workers are terminated and the run fails when
     free device memory drops below `--min-free-mib` or the workers together exceed `--gpu-max-mib`. Before the
     spawn, the run needs `--workers` x `PROCESS_MIB` within both limits.
  6. `run_summary.json`: jobs, episodes, failures, steps, wall time, steps/s and characters per hour in total and per
     worker, GPU peaks, worker RSS, the run directory's bytes.
- `plan`: plan-only step counts (no simulation): every character of `--charset` in the template source at `--size`,
  with `--workers` processes (CPU). One CSV row per character (`plan_steps.csv`): index, character, GB2312 level-1
  membership, strokes, samples, rows (steps), pressed rows, clipped share.

Settings of both sections: `configs/brush.json`, `GlyphPlanner` with the direction planner and `ADOPTED_MOTION`,
images `cam_high` 180 x 320 and wrist 240 x 320 (as `scripts/generate_ur3.py`). Workers run with one BLAS / OpenMP
thread.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/generate_glyph_batch.py run --charset gb2312_level1 --sample 300 --seed 0 \
      --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc --size 0.15 --chunk 25 --workers 8 \
      --cache-dir data/generated/ur3/phase5_glyph_cache --run phase5_batch --obs-dir runs/phase5_batch/main
  .venv/bin/python scripts/generate_glyph_batch.py plan --charset makemeahanzi --size 0.15 --workers 12 \
      --out runs/phase5_batch/plan
"""

import argparse
import csv
import json
import multiprocessing
import os
import random
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from draw_metrics.brush_episode_measures import DepthSummary, WidthSummary
from draw_metrics.glyph_overlap import GlyphOverlap
from glyph_sources.char_sets import CharSets
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registration_flags import GlyphFlags
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_episode import LANGUAGE, GlyphEpisodeFactory, GlyphJob
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.kinematics.rig_limits import LimitReport
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3BackendConfig, UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.episode_runner import EpisodeMetrics
from ur3_draw.runtime.gpu_sampler import GpuSampler

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
OUTPUT_ROOT: Path = REPOSITORY_ROOT / "data/generated/ur3"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # px: height, width (scripts/generate_ur3.py)
WRIST_SIZE: tuple[int, int] = (240, 320)
PLANNER: str = "direction"
CHARSETS: tuple[str, str] = ("gb2312_level1", "makemeahanzi")
PROCESS_MIB: int = 432  # GPU memory of one brush rendering process (docs/ur3_brush.md)
GPU_SAMPLE_S: float = 1.0
PLAN_CHUNK: int = 200  # characters per task of the plan section
SINGLE_THREAD_ENV: tuple[str, ...] = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
LIMIT_COUNTS: tuple[str, ...] = ("joint_speed_violations", "tip_speed_violations", "elbow_below_min", "elbow_in_band",
                                 "wrist_axis_below_min", "wrist_axis_in_band")


@dataclass(frozen=True)
class ChunkJob:
    font: str
    chunk: int
    chars: tuple[str, ...]
    indices: tuple[int, ...]  # position of each character in the character set
    path: str  # canonical file


@dataclass(frozen=True)
class WorkerConfig:
    rank: int
    fonts: tuple[str, ...]
    size: float
    backend: UR3BackendConfig
    cache_dir: str  # empty: no registration cache
    deadline_unix: float  # 0: no deadline
    log: str
    chunk_log: str
    summary: str


@dataclass(frozen=True)
class RegistrationSummary:
    ink_assigned_share: float
    outline_outside_ink_share: float
    iou_deformed: float
    min_jacobian_det: float
    template_strokes: int
    registered_strokes: int
    seconds: float  # registration time recorded in the report (when it was registered, also for a cache hit)
    flags: GlyphFlags


@dataclass(frozen=True)
class JobLog:
    font: str
    char: str
    index: int
    chunk: int
    status: str  # "written" | "registration_failure"
    categories: tuple[str, ...]
    failure: str  # registration failure text
    cache_hit: bool
    registration: RegistrationSummary | None  # None for the template
    steps: int
    strokes: int
    samples: int
    clipped_share: float
    overlap: GlyphOverlap | None
    replay_overlap: GlyphOverlap | None
    width: WidthSummary | None
    depth: DepthSummary | None
    metrics: EpisodeMetrics | None
    wall_s: float  # lookup to written episode
    glyph_s: float  # template glyph, registration or cache read
    plan_s: float
    replay_s: float
    run_s: float  # episode on the arm (simulation and rendering)
    measure_s: float
    write_s: float  # episode added to the canonical file
    finished_unix: float


@dataclass(frozen=True)
class ChunkLog:
    font: str
    chunk: int
    path: str
    status: str  # "written" | "empty" | "skipped" (deadline)
    episodes: int
    failed: int
    total_steps: int
    file_bytes: int
    close_s: float  # completion and validate_file


@dataclass(frozen=True)
class WorkerSummary:
    rank: int
    pid: int
    chunks: int
    episodes: int
    failed: int
    steps: int
    setup_s: float
    busy_s: float  # sum of JobLog.wall_s and ChunkLog.close_s
    wall_s: float
    peak_rss_mib: float


@dataclass(frozen=True)
class PlanRow:
    index: int
    char: str
    gb2312_level1: bool
    strokes: int
    samples: int
    steps: int
    pressed_rows: int
    clipped_share: float


class CharacterSet:
    @staticmethod
    def of(name: str) -> list[str]:
        if name == "gb2312_level1":
            return CharSets.gb2312_level1()
        if name == "makemeahanzi":
            catalog = FontCatalog(GLYPH_ROOT)
            return MakeMeAHanziSource(catalog.path(catalog.template())).chars()
        raise ValueError(f"character set {name!r}, expected one of {CHARSETS}")

    @staticmethod
    def sample(chars: list[str], count: int, seed: int) -> list[int]:
        """Positions of `count` characters drawn with `seed` (all when `count` is 0), in character-set order."""
        if count == 0 or count >= len(chars):
            return list(range(len(chars)))
        return sorted(random.Random(seed).sample(range(len(chars)), count))


class JobCatalog:
    @staticmethod
    def chunks(chars: list[str], positions: list[int], fonts: list[str], chunk: int,
               run_dir: Path) -> tuple[list[ChunkJob], dict[str, int]]:
        """Chunk jobs in queue order and the characters each font does not cover."""
        catalog = FontCatalog(GLYPH_ROOT)
        template = catalog.template().font
        per_font: dict[str, list[int]] = {}
        uncovered: dict[str, int] = {}
        for font in fonts:
            covered = None if font == template else set(catalog.reader(font).chars())
            kept = [p for p in positions if covered is None or chars[p] in covered]
            per_font[font] = kept
            uncovered[font] = len(positions) - len(kept)
        jobs: list[ChunkJob] = []
        rounds = max((len(v) + chunk - 1) // chunk for v in per_font.values())
        for k in range(rounds):
            for font in fonts:
                part = per_font[font][k * chunk:(k + 1) * chunk]
                if part:
                    jobs.append(ChunkJob(font=font, chunk=k, chars=tuple(chars[p] for p in part),
                                         indices=tuple(part),
                                         path=str(run_dir / font / f"chunk_{k:04d}.canonical.h5")))
        return jobs, uncovered


class JobCategories:
    @staticmethod
    def of(clipped_share: float, metrics: EpisodeMetrics, flags: GlyphFlags | None) -> tuple[str, ...]:
        found = []
        if clipped_share > 0.0:
            found.append("planning_clip")
        if metrics.ik_nonconverged > 0:
            found.append("ik")
        if any(getattr(metrics.limits, name) > 0 for name in LIMIT_COUNTS):
            found.append("limits")
        if metrics.contact_steps > 0:
            found.append("contact")
        if flags is not None and flags.flagged():
            found.append("registration_flag")
        return tuple(found)


class Worker:
    @staticmethod
    def run(config: WorkerConfig, chunks: list[ChunkJob], todo: "multiprocessing.Queue[int]") -> None:
        """Writes the chunks at the positions taken from `todo` until it yields -1."""
        t_start = time.perf_counter()
        cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
        rig = DrawingRig.build(cell, 1, config.backend, "brush")
        if not isinstance(rig.ink, BrushInk):
            raise TypeError("the brush rig has no BrushInk")
        sources = GlyphSourceSet(GLYPH_ROOT, list(config.fonts), Path(config.cache_dir) if config.cache_dir else None)
        factory = GlyphEpisodeFactory(GlyphPlanner(cell, ADOPTED_MOTION, PLANNER), rig.ink, rig)
        setup_s = time.perf_counter() - t_start
        totals = dict(chunks=0, episodes=0, failed=0, steps=0)
        busy_s = 0.0
        with open(config.log, "w") as log, open(config.chunk_log, "w") as chunk_log:
            while True:
                position = todo.get()
                if position < 0:
                    break
                job = chunks[position]
                if config.deadline_unix and time.time() > config.deadline_unix:
                    entry = ChunkLog(font=job.font, chunk=job.chunk, path=job.path, status="skipped", episodes=0,
                                     failed=0, total_steps=0, file_bytes=0, close_s=0.0)
                    chunk_log.write(json.dumps(asdict(entry)) + "\n")
                    chunk_log.flush()
                    continue
                entry, job_s = Worker._chunk(job, config, cell, sources, factory, log)
                chunk_log.write(json.dumps(asdict(entry)) + "\n")
                chunk_log.flush()
                busy_s += job_s
                totals["chunks"] += 1
                totals["episodes"] += entry.episodes
                totals["failed"] += entry.failed
                totals["steps"] += entry.total_steps
        rig.close()
        summary = WorkerSummary(rank=config.rank, pid=os.getpid(), chunks=totals["chunks"],
                                episodes=totals["episodes"], failed=totals["failed"], steps=totals["steps"],
                                setup_s=setup_s, busy_s=busy_s, wall_s=time.perf_counter() - t_start,
                                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        Path(config.summary).write_text(json.dumps(asdict(summary), indent=2) + "\n")

    @staticmethod
    def _chunk(job: ChunkJob, config: WorkerConfig, cell: Workcell, sources: GlyphSourceSet,
               factory: GlyphEpisodeFactory, log: TextIO) -> tuple[ChunkLog, float]:
        output: UR3CanonicalOutput | None = None
        episodes = failed = 0
        busy_s = 0.0
        for char, index in zip(job.chars, job.indices):
            t0 = time.perf_counter()
            lookup = sources.lookup(job.font, char)
            t1 = time.perf_counter()
            report = lookup.report
            flags = GlyphFlags.of(report) if report is not None else None
            registration = None if report is None else RegistrationSummary(
                ink_assigned_share=report.ink_assigned_share,
                outline_outside_ink_share=report.outline_outside_ink_share, iou_deformed=report.iou_deformed,
                min_jacobian_det=report.min_jacobian_det, template_strokes=report.template_strokes,
                registered_strokes=report.registered_strokes, seconds=report.seconds, flags=flags)
            if lookup.glyph is None:
                failed += 1
                entry = JobLog(font=job.font, char=char, index=index, chunk=job.chunk, status="registration_failure",
                               categories=("registration_failure",), failure=report.failure if report else "",
                               cache_hit=lookup.cache_hit, registration=registration, steps=0, strokes=0, samples=0,
                               clipped_share=0.0, overlap=None, replay_overlap=None, width=None, depth=None,
                               metrics=None, wall_s=t1 - t0, glyph_s=t1 - t0, plan_s=0.0, replay_s=0.0, run_s=0.0,
                               measure_s=0.0, write_s=0.0, finished_unix=time.time())
                busy_s += t1 - t0
                log.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
                log.flush()
                continue
            result = factory.make(GlyphJob(index=index, char=char, font=job.font, size=config.size), lookup.glyph)
            t2 = time.perf_counter()
            if output is None:
                Path(job.path).parent.mkdir(parents=True, exist_ok=True)
                output = UR3CanonicalOutput(Path(job.path), LANGUAGE, config.backend, cell.brush)
            if result.episode is None or result.metrics is None:
                raise RuntimeError("the factory has no rig")
            output.add(result.episode)
            t3 = time.perf_counter()
            episodes += 1
            busy_s += t3 - t0
            entry = JobLog(font=job.font, char=char, index=index, chunk=job.chunk, status="written",
                           categories=JobCategories.of(result.clipped_share, result.metrics, flags), failure="",
                           cache_hit=lookup.cache_hit, registration=registration, steps=len(result.plan.depth),
                           strokes=len(result.plan.strokes), samples=len(result.samples.stroke),
                           clipped_share=result.clipped_share, overlap=result.overlap,
                           replay_overlap=result.replay_overlap, width=result.width, depth=result.depth,
                           metrics=result.metrics, wall_s=t3 - t0, glyph_s=t1 - t0, plan_s=result.plan_s,
                           replay_s=result.replay_s, run_s=result.run_s, measure_s=(t2 - t1) - result.plan_s
                           - result.replay_s - result.run_s, write_s=t3 - t2, finished_unix=time.time())
            log.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            log.flush()
            del result
        if output is None:
            return ChunkLog(font=job.font, chunk=job.chunk, path=job.path, status="empty", episodes=0, failed=failed,
                            total_steps=0, file_bytes=0, close_s=0.0), busy_s
        t0 = time.perf_counter()
        validation = output.close()
        close_s = time.perf_counter() - t0
        if validation["num_episodes"] != episodes:
            raise RuntimeError(f"{job.path}: {validation['num_episodes']} episodes validated, {episodes} written")
        return ChunkLog(font=job.font, chunk=job.chunk, path=job.path, status="written", episodes=episodes,
                        failed=failed, total_steps=int(validation["total_steps"]),
                        file_bytes=Path(job.path).stat().st_size, close_s=close_s), busy_s + close_s


class PlanSection:
    @staticmethod
    def rows(chars: tuple[str, ...], indices: tuple[int, ...], size: float, level1: frozenset[str]) -> list[PlanRow]:
        catalog = FontCatalog(GLYPH_ROOT)
        template = MakeMeAHanziSource(catalog.path(catalog.template()))
        planner = GlyphPlanner(Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH)), ADOPTED_MOTION,
                               PLANNER)
        placement = planner.placement(size)
        rows = []
        for char, index in zip(chars, indices):
            plan = planner.plan(template.glyph(char), placement)
            clipped = np.concatenate([s.profile.clipped for s in plan.strokes])
            rows.append(PlanRow(index=index, char=char, gb2312_level1=char in level1, strokes=len(plan.strokes),
                                samples=int(sum(len(s.samples.xy) for s in plan.strokes)), steps=len(plan.depth),
                                pressed_rows=int(np.count_nonzero(plan.depth > 0.0)),
                                clipped_share=float(np.mean(clipped))))
        return rows

    @staticmethod
    def run(charset: str, size: float, workers: int, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        chars = CharacterSet.of(charset)
        level1 = frozenset(CharSets.gb2312_level1())
        t0 = time.perf_counter()
        tasks = [(tuple(chars[i:i + PLAN_CHUNK]), tuple(range(i, min(i + PLAN_CHUNK, len(chars)))))
                 for i in range(0, len(chars), PLAN_CHUNK)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(PlanSection.rows, c, i, size, level1) for c, i in tasks]
            rows = [r for f in futures for r in f.result()]
        wall_s = time.perf_counter() - t0
        with open(out / "plan_steps.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
            writer.writeheader()
            writer.writerows(asdict(r) for r in rows)
        steps = np.array([r.steps for r in rows], dtype=float)
        in_level1 = np.array([r.gb2312_level1 for r in rows])
        summary = dict(charset=charset, size=size, characters=len(rows), wall_s=wall_s, workers=workers,
                       steps_total=int(steps.sum()), steps_mean=float(steps.mean()),
                       level1_characters=int(in_level1.sum()), level1_steps_total=int(steps[in_level1].sum()),
                       level1_steps_mean=float(steps[in_level1].mean()) if in_level1.any() else float("nan"))
        (out / "plan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


class RunSection:
    @staticmethod
    def run(args: argparse.Namespace) -> None:
        if os.environ.get("MUJOCO_GL") != "egl":
            raise SystemExit("set MUJOCO_GL=egl")
        for key in SINGLE_THREAD_ENV:
            os.environ[key] = "1"
        t_start = time.perf_counter()
        obs_dir = args.obs_dir.resolve()
        obs_dir.mkdir(parents=True, exist_ok=True)
        run_dir = OUTPUT_ROOT / args.run
        fonts = [f for f in args.fonts.split(",") if f]
        chars = CharacterSet.of(args.charset)
        positions = CharacterSet.sample(chars, args.sample, args.seed)
        chunks, uncovered = JobCatalog.chunks(chars, positions, fonts, args.chunk, run_dir)
        existing = [c.path for c in chunks if Path(c.path).exists()]
        if existing:
            raise SystemExit(f"{len(existing)} chunk files exist already, e.g. {existing[0]}")
        cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
        backend = cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE)
        workers = min(args.workers, len(chunks))
        used, total, _ = GpuSampler.sample(set())
        need = workers * PROCESS_MIB
        if need > args.gpu_max_mib or total - used - need < args.min_free_mib:
            raise SystemExit(f"GPU: {workers} workers need {need} MiB; {total - used} MiB free, "
                             f"{args.min_free_mib} MiB must stay free, at most {args.gpu_max_mib} MiB for the run")
        (obs_dir / "jobs.json").write_text(json.dumps(dict(
            charset=args.charset, sample=args.sample, seed=args.seed, characters=[chars[p] for p in positions],
            indices=positions, fonts=fonts, uncovered=uncovered, chunks=[asdict(c) for c in chunks]),
            ensure_ascii=False, indent=1) + "\n")
        deadline = time.time() + args.deadline_s if args.deadline_s > 0 else 0.0
        configs = [WorkerConfig(rank=r, fonts=tuple(fonts), size=args.size, backend=backend,
                                cache_dir=str(args.cache_dir.resolve()) if args.cache_dir else "",
                                deadline_unix=deadline, log=str(obs_dir / f"worker_{r}.jsonl"),
                                chunk_log=str(obs_dir / f"chunks_{r}.jsonl"),
                                summary=str(obs_dir / f"worker_{r}.json")) for r in range(workers)]
        ctx = multiprocessing.get_context("spawn")
        todo = ctx.Queue()
        for position in range(len(chunks)):
            todo.put(position)
        for _ in range(workers):
            todo.put(-1)
        processes = [ctx.Process(target=Worker.run, args=(c, chunks, todo)) for c in configs]
        sampler = GpuSampler(obs_dir / "gpu_samples.csv", args.min_free_mib, args.gpu_max_mib, GPU_SAMPLE_S)
        t_gen = time.perf_counter()
        for p in processes:
            p.start()
        sampler.start(processes)
        for p in processes:
            p.join()
        sampler.stop()
        generate_s = time.perf_counter() - t_gen
        if sampler.violation:
            raise SystemExit(f"GPU budget broken, workers stopped: {sampler.violation}")
        failed = [c.rank for c, p in zip(configs, processes) if p.exitcode != 0]
        if failed:
            raise SystemExit(f"workers {failed} failed")
        summaries = [json.loads(Path(c.summary).read_text()) for c in configs]
        logs = [json.loads(line) for c in configs for line in Path(c.log).read_text().splitlines()]
        chunk_logs = [json.loads(line) for c in configs for line in Path(c.chunk_log).read_text().splitlines()]
        written = [e for e in logs if e["status"] == "written"]
        steps = int(sum(e["steps"] for e in written))
        hours = generate_s / 3600.0
        summary = dict(
            charset=args.charset, sample=len(positions), seed=args.seed, fonts=fonts, size=args.size,
            chunk=args.chunk, workers=workers, cache_dir=str(args.cache_dir) if args.cache_dir else "",
            deadline_s=args.deadline_s, jobs=len(logs), episodes=len(written), registration_failures=len(logs)
            - len(written), uncovered=uncovered, chunks=dict(total=len(chunks), written=sum(
                c["status"] == "written" for c in chunk_logs), skipped=sum(c["status"] == "skipped" for c in
                                                                         chunk_logs)),
            steps=steps, wall_s=dict(generate=generate_s, total=time.perf_counter() - t_start),
            steps_per_s=steps / generate_s, characters_per_hour=len(logs) / hours,
            episodes_per_hour=len(written) / hours,
            per_worker=[dict(rank=s["rank"], steps_per_busy_s=s["steps"] / s["busy_s"] if s["busy_s"] else 0.0,
                             steps_per_wall_s=s["steps"] / s["wall_s"],
                             characters_per_hour=(s["episodes"] + s["failed"]) / (s["wall_s"] / 3600.0),
                             setup_s=s["setup_s"], peak_rss_mib=s["peak_rss_mib"]) for s in summaries],
            gpu=dict(peak_run_mib=sampler.peak_run_mib, peak_device_used_mib=sampler.peak_device_mib,
                     min_free_mib=sampler.min_free_mib,
                     peak_per_worker_mib={str(pid): mib for pid, mib in sampler.peak_per_pid.items()}),
            run_dir_bytes=sum(Path(c["path"]).stat().st_size for c in chunk_logs if c["status"] == "written"),
            backend_config=asdict(backend), motion=asdict(ADOPTED_MOTION), planner=PLANNER)
        (obs_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in ("jobs", "episodes", "registration_failures", "chunks", "steps",
                                                  "wall_s", "steps_per_s", "characters_per_hour", "gpu")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sections = parser.add_subparsers(dest="section", required=True)
    run = sections.add_parser("run")
    run.add_argument("--charset", choices=CHARSETS, default="gb2312_level1")
    run.add_argument("--sample", type=int, default=0, help="seeded random characters of the set; 0 for all")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--fonts", required=True, help="comma-separated source ids")
    run.add_argument("--size", type=float, required=True, help="em box side, m")
    run.add_argument("--chunk", type=int, default=25, help="characters per canonical file")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--cache-dir", type=Path, help="registration cache root")
    run.add_argument("--deadline-s", type=float, default=0.0, help="no further chunk after this; 0 for none")
    run.add_argument("--gpu-max-mib", type=int, default=3584)
    run.add_argument("--min-free-mib", type=int, default=12288)
    run.add_argument("--run", required=True)
    run.add_argument("--obs-dir", type=Path, required=True)
    plan = sections.add_parser("plan")
    plan.add_argument("--charset", choices=CHARSETS, default="makemeahanzi")
    plan.add_argument("--size", type=float, required=True)
    plan.add_argument("--workers", type=int, default=1)
    plan.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.section == "run":
        RunSection.run(args)
    else:
        for key in SINGLE_THREAD_ENV:
            os.environ[key] = "1"
        PlanSection.run(args.charset, args.size, args.workers, args.out.resolve())


if __name__ == "__main__":
    main()
