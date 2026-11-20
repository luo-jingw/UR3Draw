"""cProfile of brush glyph episodes in one process: where the time of a control step goes.

The process builds the brush `DrawingRig` and a `GlyphEpisodeFactory` (direction planner, `ADOPTED_MOTION`), then
writes `--chars` GB2312 level-1 characters (drawn with `--seed`) of the template source at `--size` through
`GlyphEpisodeFactory.make` and `UR3CanonicalOutput.add` under `cProfile` (the canonical file is removed afterwards).
`STAGES` lists the profiled functions; each stage's cumulative seconds are divided by the episodes' control steps.
Several processes started at once measure the stages under contention.

Outputs under `--out`: `profile.json` (characters, steps, wall time, steps/s, per stage seconds, ms per step and
calls) and `profile.pstats`.

Usage (repository root):
  MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/profile_glyph_episodes.py \
      --chars 16 --out runs/phase5_batch/profile/p1
"""

import argparse
import cProfile
import json
import pstats
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from glyph_sources.char_sets import CharSets
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_episode import LANGUAGE, GlyphEpisodeFactory, GlyphJob
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
FONT: str = "makemeahanzi"
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/generate_glyph_batch.py
WRIST_SIZE: tuple[int, int] = (240, 320)
BUILTIN: str = "~"  # pstats file name of C functions
STAGES: dict[str, tuple[str, str]] = {  # label: (file name suffix or BUILTIN, function name)
    "episode (GlyphEpisodeFactory.make)": ("glyph_episode.py", "make"),
    "plan (GlyphPlanner.plan)": ("glyph_planner.py", "plan"),
    "replay (PlanInkReplay.replay)": ("plan_replay.py", "replay"),
    "EpisodeRunner.run": ("episode_runner.py", "run"),
    "UR3DrawingEnv.step": ("drawing_env.py", "step"),
    "mj_step (30 substeps)": (BUILTIN, "<built-in method mujoco._functions.mj_step>"),
    "mj_forward": (BUILTIN, "<built-in method mujoco._functions.mj_forward>"),
    "BrushInk.update (episode and replay)": ("brush_ink.py", "update"),
    "CameraRenderer.upload_texture": ("camera_renderer.py", "upload_texture"),
    "UR3DrawingEnv.observe": ("drawing_env.py", "observe"),
    "CameraRenderer.render (2 cameras)": ("camera_renderer.py", "render"),
    "PenIK.solve": ("pen_ik.py", "solve"),
    "LimitMonitor.measure": ("rig_limits.py", "measure"),
    "measures (BrushEpisodeMeasures.samples)": ("brush_episode_measures.py", "samples"),
    "UR3CanonicalOutput.add": ("canonical_output.py", "add"),
}


@dataclass(frozen=True)
class StageTime:
    seconds: float  # cumulative
    ms_per_step: float
    calls: int


@dataclass(frozen=True)
class ProfileReport:
    characters: int
    steps: int
    wall_s: float
    steps_per_s: float
    stages: dict[str, StageTime]


class EpisodeProfiler:
    @staticmethod
    def run(chars: int, seed: int, size: float, out: Path) -> ProfileReport:
        cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
        backend = cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE)
        rig = DrawingRig.build(cell, 1, backend, "brush")
        if not isinstance(rig.ink, BrushInk):
            raise TypeError("the brush rig has no BrushInk")
        sources = GlyphSourceSet(GLYPH_ROOT, [FONT], None)
        factory = GlyphEpisodeFactory(GlyphPlanner(cell, ADOPTED_MOTION, "direction"), rig.ink, rig)
        charset = CharSets.gb2312_level1()
        picked = sorted(random.Random(seed).sample(range(len(charset)), chars))
        canonical = out / "profile.canonical.h5"
        output = UR3CanonicalOutput(canonical, LANGUAGE, backend, cell.brush)
        profiler = cProfile.Profile()
        steps = 0
        t0 = time.perf_counter()
        profiler.enable()
        for index in picked:
            char = charset[index]
            result = factory.make(GlyphJob(index=index, char=char, font=FONT, size=size), sources.glyph(FONT, char))
            if result.episode is None:
                raise RuntimeError("the factory has no rig")
            output.add(result.episode)
            steps += len(result.plan.depth)
        profiler.disable()
        wall_s = time.perf_counter() - t0
        output.close()
        rig.close()
        canonical.unlink()
        stats = pstats.Stats(profiler)
        stats.dump_stats(str(out / "profile.pstats"))
        return ProfileReport(characters=len(picked), steps=steps, wall_s=wall_s, steps_per_s=steps / wall_s,
                             stages=EpisodeProfiler.stages(stats, steps))

    @staticmethod
    def stages(stats: pstats.Stats, steps: int) -> dict[str, StageTime]:
        found: dict[str, StageTime] = {}
        for (filename, _, name), (_, calls, _, cumulative, _) in stats.stats.items():  # type: ignore[attr-defined]
            for label, (file_part, function) in STAGES.items():
                same_file = filename == BUILTIN if file_part == BUILTIN else filename.endswith(file_part)
                if name == function and same_file:
                    found[label] = StageTime(seconds=cumulative, ms_per_step=1e3 * cumulative / steps, calls=calls)
        return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chars", type=int, default=16)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--size", type=float, default=0.15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = EpisodeProfiler.run(args.chars, args.seed, args.size, out)
    (out / "profile.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
