"""Stroke programs of brush glyphs: export today's plans as programs, compile programs to rows, run them in the ideal
replay or on the arm, and draw them for an agent (`docs/ur3_brush.md` -> Stroke programs).

Programs are JSON files (`GlyphProgram`, `ur3_draw/brush_planning/stroke_program.py`); a file's stem names its
outputs. Modes (all write under `--out-dir`; each invocation appends its arguments to `invocations.jsonl`):
- `export --chars C --fonts F`: today's plan of each glyph (`GlyphPlanner` with the planner options below, em box
  `--size` centred on the canvas centre) as `programs/<font>_<char>_dense.json` (every row a keypoint, explicit air;
  `ProgramExporter.dense`) and `programs/<font>_<char>_simple.json` (`ProgramExporter.simplified` with
  `--tolerance-mm`, contact positions with `--contact-path`, else handle positions). The dense program is compiled at
  once and compared with today's plan; `export.jsonl` gets per glyph the rows, the keypoints of both programs, the
  simplified program's rows and whether the dense program's targets, depths, stroke indices and yaw equal the plan's
  bit for bit (the export stops otherwise).
- `compile --programs P...`: `compiled/<stem>.npz` with the rows (`painter`, `targets_burger`, `depth`,
  `stroke_index`, `yaw`, `lean`, `azimuth`; m and rad) and one summary line per program on stdout.
- `replay --programs P...`: the ink under ideal tracking (`PlanInkReplay` on the brush's `BrushInk`, no arm; a
  program with a lean on any row passes every row's planned lean and azimuth to the ink, as a leaned episode does):
  `replay/<stem>_overlay.png` (`ProgramOverlay` over the ink), `replay/<stem>_ink.png` (the paper mask),
  `replay/<stem>_diagnostics.json` (glyph measures and `GlyphDiagnostics.measure_paths` per glyph stroke, the excess
  ink attributed to the compiled paths), one line per program in `measures.jsonl` (ink "replay").
- `arm --programs P... --name NAME`: every program one episode on the brush rig (`DrawingRig`, the rig of
  `scripts/write_glyphs.py`), in one canonical file `data/generated/ur3/brush_program/<NAME>.canonical.h5` (never
  overwritten) with `arrays/press_depth_planned`, `arrays/yaw_planned`, `arrays/stroke_index` and the attributes
  `char`, `font`, `placement`, `program` (the file's text) and `glyph_overlap`; the outputs of `replay` under
  `arm_<NAME>/` for the arm's paper mask, the episode metrics in `arm_<NAME>/episodes.jsonl`, the `measures.jsonl`
  line with ink "arm" and the replay IoU of the same rows. Needs `MUJOCO_GL=egl` and `MIN_FREE_MIB` + `PROCESS_MIB`
  of free GPU memory. The runner gets the compiled rows' twist, lean and azimuth (`EpisodeRunner.run(sequence,
  index, yaw, lean, azimuth)`): an episode with a lean on any row is a leaned episode (the ink reads the simulated
  tool's lean; `arrays/lean_planned`, `lean_azimuth_planned`, `lean`, `lean_azimuth`), one without is run and
  recorded as before leans existed.
- `overlay --programs P... [--ink-mask PNG]`: `overlay/<stem>.png`, the program over the glyph (and over the ink mask
  written by `replay` or `arm` when given; one mask for one program).
`--brush` (default `configs/brush.json`; contact positions need the dragged model, `configs/brush_dragged.json`) sets
the brush of the compile, the replay and the rig; `--cache-dir` reads registered glyphs through the registration cache.

Planner options of `export` (as `scripts/refine_glyphs.py`): `--planner`, technique "ends" with
`TechniqueSettings.default()` except `--reverse-length`, `--return-length`, `--head-factor`, `ADOPTED_MOTION`,
`--contact-path` (dragged brush) and the arm-lag options (default: the slow step through bends and the touch-down
hold; `--arm-lag off` none).

Usage (repository root; a worktree adds `PYTHONPATH=<worktree>`):
  .venv/bin/python scripts/program_glyphs.py export --chars 永 --fonts makemeahanzi --brush configs/brush_dragged.json \
      --contact-path --reverse-length 1 --return-length 1 --head-factor 1.2 --out-dir runs/brush/program/demo \
      --cache-dir data/generated/ur3/phase5_glyph_cache
  .venv/bin/python scripts/program_glyphs.py replay --brush configs/brush_dragged.json \
      --programs runs/brush/program/demo/programs/makemeahanzi_永_simple.json --out-dir runs/brush/program/demo
  MUJOCO_GL=egl .venv/bin/python scripts/program_glyphs.py arm --brush configs/brush_dragged.json --name demo \
      --programs runs/brush/program/demo/programs/makemeahanzi_永_simple.json --out-dir runs/brush/program/demo
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.glyph_diagnostics import GlyphDiagnostics, StrokeDiagnostics, StrokePath
from draw_metrics.glyph_overlap import GlyphOverlap, glyph_overlap
from draw_metrics.program_overlay import ProgramOverlay
from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_episode import LANGUAGE
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramCompiler, ProgramPlan
from ur3_draw.brush_planning.program_export import ProgramExporter
from ur3_draw.brush_planning.stroke_adjustment import DEFAULT_STATIONS
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import DEFAULT_BEND_ANGLE_DEG, ArmLagSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.gpu_sampler import GpuSampler

ARM_LAG_SPACING: float = 0.001  # m per row through bends, as scripts/refine_glyphs.py
ARM_LAG_WINDOW: float = 0.006  # m of arc on each side of a bend
ARM_LAG_TOUCH_DWELL: int = 5  # rows held at the paper top before each stroke touches down
TOLERANCE_MM: float = 0.2  # Ramer-Douglas-Peucker tolerance of the simplified export when not given

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
ARM_OUTPUT: Path = REPOSITORY_ROOT / "data/generated/ur3/brush_program"
MODES: tuple[str, ...] = ("export", "compile", "replay", "arm", "overlay")
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/write_glyphs.py
WRIST_SIZE: tuple[int, int] = (240, 320)
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md), as scripts/write_glyphs.py
PROCESS_MIB: int = 512  # GPU memory of one rendering process, rounded up


@dataclass(frozen=True)
class ProgramMeasures:
    program: str  # file stem
    font: str
    char: str
    ink: str  # "replay" | "arm"
    iou: float
    precision: float
    recall: float
    abs_width_error_mm: float  # mean |ink width - own outline run| over the counted probe lines of all strokes
    head_overlap: float  # mean over the glyph strokes of the head disc IoU
    tail_overlap: float  # mean over the glyph strokes of the tail disc IoU
    missing_px: int
    excess_px: int
    rows: int
    keypoints: int
    replay_iou: float  # IoU of the ideal replay of the same rows


class ProgramRun:
    """Brush, compiler, replay, diagnostics and overlay of one invocation, and its files."""

    def __init__(self, out_dir: Path, brush_path: Path, cache_dir: Path | None, fonts: list[str]) -> None:
        self.out_dir = out_dir
        self.brush = BrushConfig.load(brush_path)
        self.cell = Workcell(REPOSITORY_ROOT, self.brush)
        self.compiler = ProgramCompiler(self.cell.canvas, self.brush,
                                        build_footprint_model(self.brush, INK_SUBSTEP_DT))
        self.sources = GlyphSourceSet(GLYPH_ROOT, fonts, cache_dir)
        scene = DrawingRig.tool_scene(self.cell, 1, "brush")
        ink = DrawingRig.tool_ink(self.cell, scene, "brush")
        if not isinstance(ink, BrushInk):
            raise TypeError("the brush scene has no BrushInk")
        self.ink = ink
        self.replay = PlanInkReplay(self.cell.canvas, self.cell.frame)
        self.diagnostics = GlyphDiagnostics(self.cell, self.brush, DEFAULT_STATIONS)
        self.overlay = ProgramOverlay(self.cell, self.brush)

    def directory(self, name: str) -> Path:
        path = self.out_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def glyph(self, program: GlyphProgram) -> Glyph:
        glyph = self.sources.glyph(program.font, program.char)
        program.check_glyph(glyph.font, glyph.char, len(glyph.strokes))
        return glyph

    def replay_mask(self, plan: ProgramPlan) -> np.ndarray:
        """The paper mask of the ideal replay; the planned leans go to the ink when any row leans."""
        if np.any(plan.lean > 0.0):
            mask = self.replay.replay(plan, self.ink, plan.lean, plan.azimuth).paper_mask
        else:
            mask = self.replay.replay(plan, self.ink).paper_mask
        if mask is None:
            raise ValueError("the brush ink record has no paper mask")
        return mask

    def measure(self, stem: str, program: GlyphProgram, glyph: Glyph, plan: ProgramPlan, ink_mask: np.ndarray,
                ink: str, replay_iou: float, out: Path) -> ProgramMeasures:
        """Measures, overlay, ink image and diagnostics of one program's ink (`ink`: "replay" | "arm")."""
        frame = self.compiler.frame(program)
        glyph_mask, _ = self.diagnostics.masks(glyph, frame.placement)
        overlap = glyph_overlap(ink_mask, glyph_mask)
        paths = tuple(StrokePath(stroke=s.stroke, xy=s.path_xy) for s in plan.strokes)
        strokes = self.diagnostics.measure_paths(ink_mask, glyph, frame.placement, paths)
        measures = ProgramRun.summarise(stem, program, ink, overlap, strokes, len(plan.depth), replay_iou)
        title = (f"{ProgramRun.label(stem, program)} ({ink}): IoU {overlap.iou:.3f} precision {overlap.precision:.3f}"
                 f" recall {overlap.recall:.3f}, {len(plan.depth)} rows, {measures.keypoints} keypoints")
        Image.fromarray(self.overlay.image(program, plan, frame, glyph, ink_mask, title)).save(
            out / f"{stem}_overlay.png")
        Image.fromarray(np.asarray(ink_mask, dtype=np.uint8)).save(out / f"{stem}_ink.png")
        record = dict(measures=asdict(measures), strokes=[d.to_record() for d in strokes])
        (out / f"{stem}_diagnostics.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n",
                                                      encoding="utf-8")
        with open(self.out_dir / "measures.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(asdict(measures), ensure_ascii=False) + "\n")
        return measures

    @staticmethod
    def label(stem: str, program: GlyphProgram) -> str:
        """The stem with the character as U+XXXX (the overlay font has no CJK glyphs)."""
        return stem.replace(program.char, f"U+{ord(program.char):04X}")

    @staticmethod
    def summarise(stem: str, program: GlyphProgram, ink: str, overlap: GlyphOverlap,
                  strokes: tuple[StrokeDiagnostics, ...], rows: int, replay_iou: float) -> ProgramMeasures:
        lines = np.array([d.lines.sum() for d in strokes], dtype=float)
        error = np.array([d.abs_width_error_mm for d in strokes])
        counted = lines > 0
        return ProgramMeasures(
            program=stem, font=program.font, char=program.char, ink=ink, iou=overlap.iou,
            precision=overlap.precision, recall=overlap.recall,
            abs_width_error_mm=float(np.sum(error[counted] * lines[counted]) / np.sum(lines[counted]))
            if counted.any() else float("nan"),
            head_overlap=float(np.mean([d.head_overlap for d in strokes])),
            tail_overlap=float(np.mean([d.tail_overlap for d in strokes])),
            missing_px=int(sum(d.missing_px for d in strokes)), excess_px=int(sum(d.excess_px for d in strokes)),
            rows=rows, keypoints=sum(len(s.keypoints) for s in program.strokes), replay_iou=replay_iou)


def arm_lag_of(args: argparse.Namespace) -> ArmLagSettings | None:
    """The arm-lag settings of the options, as scripts/refine_glyphs.py."""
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


def export(run: ProgramRun, args: argparse.Namespace) -> None:
    """Mode `export` (module docstring)."""
    technique = replace(TechniqueSettings.default(), reverse_length=args.reverse_length,
                        return_length=args.return_length, head_factor=args.head_factor)
    contact = ContactPathSettings.default() if args.contact_path else None
    arm_lag = arm_lag_of(args)
    planner = GlyphPlanner(run.cell, ADOPTED_MOTION, args.planner, technique, contact, arm_lag)
    exporter = ProgramExporter(run.cell.canvas)
    motion = ProgramExporter.motion(ADOPTED_MOTION, arm_lag, contact)
    slow = None if arm_lag is None else arm_lag.bend_spacing
    out = run.directory("programs")
    for font in [f for f in args.fonts.split(",") if f]:
        for char in args.chars:
            glyph = run.sources.glyph(font, char)
            placement = planner.placement(args.size)
            plan = planner.plan(glyph, placement)
            painter, strokes = planner.builder.painter_rows([(glyph, placement)], [None])
            dense = exporter.dense(font, char, placement, painter, plan.stroke_index, [s.stroke for s in strokes],
                                   motion, "explicit")
            stem = f"{font}_{char}"
            dense.save(out / f"{stem}_dense.json")
            compiled = run.compiler.compile(GlyphProgram.load(out / f"{stem}_dense.json"))
            equal = dict(targets_burger=bool(np.array_equal(compiled.targets_burger, plan.targets_burger)),
                         depth=bool(np.array_equal(compiled.depth, plan.depth)),
                         stroke_index=bool(np.array_equal(compiled.stroke_index, plan.stroke_index)),
                         yaw=bool(np.array_equal(compiled.yaw, plan.yaw)))
            written = planner.builder.written_strokes([(glyph, placement)], [None])
            simple = exporter.simplified(font, char, placement, written, motion,
                                         "contact" if contact is not None else "handle", ADOPTED_MOTION.spacing, slow,
                                         ADOPTED_MOTION.plunge_step, args.tolerance_mm)
            simple.save(out / f"{stem}_simple.json")
            simple_rows = len(run.compiler.compile(GlyphProgram.load(out / f"{stem}_simple.json")).depth)
            line = dict(font=font, char=char, rows=len(plan.depth),
                        dense_keypoints=sum(len(s.keypoints) for s in dense.strokes), dense_equal=equal,
                        simple_keypoints=[len(s.keypoints) for s in simple.strokes], simple_rows=simple_rows)
            with open(run.out_dir / "export.jsonl", "a", encoding="utf-8") as log:
                log.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(json.dumps(line, ensure_ascii=False))
            if not all(equal.values()):
                raise SystemExit(f"{stem}: the dense program does not compile to today's rows")


def load_programs(paths: list[Path]) -> list[tuple[str, GlyphProgram]]:
    return [(path.stem, GlyphProgram.load(path)) for path in paths]


def compile_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]]) -> None:
    out = run.directory("compiled")
    for stem, program in programs:
        plan = run.compiler.compile(program)
        np.savez_compressed(out / f"{stem}.npz", painter=plan.painter, targets_burger=plan.targets_burger,
                            depth=plan.depth, stroke_index=plan.stroke_index, yaw=plan.yaw, lean=plan.lean,
                            azimuth=plan.azimuth)
        pressed = plan.depth > 0.0
        print(json.dumps(dict(program=stem, rows=len(plan.depth), pressed_rows=int(pressed.sum()),
                              strokes=len(plan.strokes), max_depth_mm=float(1e3 * plan.depth.max()),
                              twist_deg=[float(np.degrees(plan.yaw.min())), float(np.degrees(plan.yaw.max()))],
                              lean_deg_max=float(np.degrees(plan.lean.max()))), ensure_ascii=False))


def replay_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]]) -> None:
    out = run.directory("replay")
    for stem, program in programs:
        glyph = run.glyph(program)
        plan = run.compiler.compile(program)
        mask = run.replay_mask(plan)
        replay_iou = glyph_overlap(mask, run.diagnostics.masks(glyph, run.compiler.placement(program))[0]).iou
        m = run.measure(stem, program, glyph, plan, mask, "replay", replay_iou, out)
        print(json.dumps(asdict(m), ensure_ascii=False))


def arm_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]], name: str) -> None:
    if os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("arm runs need MUJOCO_GL=egl")
    used, total, _ = GpuSampler.sample(set())
    if total - used < MIN_FREE_MIB + PROCESS_MIB:
        raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} + {PROCESS_MIB} MiB needed")
    path = ARM_OUTPUT / f"{name}.canonical.h5"
    if path.exists():
        raise SystemExit(f"{path} exists; canonical files are not overwritten")
    ARM_OUTPUT.mkdir(parents=True, exist_ok=True)
    backend = run.cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE)
    rig = DrawingRig.build(run.cell, 1, backend, "brush")
    output = UR3CanonicalOutput(path, LANGUAGE, backend, run.brush)
    out = run.directory(f"arm_{name}")
    for index, (stem, program) in enumerate(programs):
        glyph = run.glyph(program)
        plan = run.compiler.compile(program)
        placement = run.compiler.placement(program)
        replay_iou = glyph_overlap(run.replay_mask(plan), run.diagnostics.masks(glyph, placement)[0]).iou
        sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE,
                                  source=TargetSource(kind="svg", path=f"glyph:{glyph.font}:{glyph.char}",
                                                      episode_index=-1, trimmed_rows=0))
        episode, metrics = rig.runner.run(sequence, index, plan.yaw, plan.lean, plan.azimuth)
        m = run.measure(stem, program, glyph, plan, episode.arrays["paper_mask"], "arm", replay_iou, out)
        episode.arrays["press_depth_planned"] = plan.depth
        episode.arrays["yaw_planned"] = run.replay.yaws(plan)
        episode.arrays["stroke_index"] = plan.stroke_index
        episode.meta.update(char=glyph.char, font=glyph.font,
                            placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                            program=program.dumps(),
                            glyph_overlap=dict(iou=m.iou, precision=m.precision, recall=m.recall))
        output.add(episode)
        with open(out / "episodes.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(dict(program=stem, metrics=asdict(metrics)), ensure_ascii=False) + "\n")
        print(json.dumps(asdict(m), ensure_ascii=False))
    print(json.dumps(dict(file=str(path), validation=output.close()), ensure_ascii=False))
    rig.close()


def overlay_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]], ink_mask: Path | None) -> None:
    if ink_mask is not None and len(programs) != 1:
        raise SystemExit("--ink-mask goes with one program")
    out = run.directory("overlay")
    for stem, program in programs:
        glyph = run.glyph(program)
        plan = run.compiler.compile(program)
        mask = None if ink_mask is None else np.asarray(Image.open(ink_mask))
        title = (f"{ProgramRun.label(stem, program)}: {len(plan.depth)} rows, "
                 f"{sum(len(s.keypoints) for s in program.strokes)} keypoints")
        Image.fromarray(run.overlay.image(program, plan, run.compiler.frame(program), glyph, mask, title)).save(
            out / f"{stem}.png")
        print(out / f"{stem}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--programs", type=Path, nargs="+", help="compile, replay, arm, overlay: program files")
    parser.add_argument("--chars", help="export")
    parser.add_argument("--fonts", help="export: comma-separated source ids")
    parser.add_argument("--name", help="arm: canonical file name under data/generated/ur3/brush_program/")
    parser.add_argument("--ink-mask", type=Path, help="overlay: an ink mask PNG written by replay or arm")
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    parser.add_argument("--cache-dir", type=Path, help="registration cache root; registers anew without it")
    parser.add_argument("--size", type=float, default=0.07, help="export: em box side, m")
    parser.add_argument("--planner", choices=("naive", "direction"), default="direction")
    technique_default = TechniqueSettings.default()
    parser.add_argument("--reverse-length", type=float, default=technique_default.reverse_length)
    parser.add_argument("--return-length", type=float, default=technique_default.return_length)
    parser.add_argument("--head-factor", type=float, default=technique_default.head_factor)
    parser.add_argument("--contact-path", action="store_true", help="dragged brush: handle rows leading the contact")
    parser.add_argument("--arm-lag", choices=("on", "off"), default="on")
    parser.add_argument("--touch-dwell", type=int)
    parser.add_argument("--landing-dwell", type=int, default=0)
    parser.add_argument("--bend-dwell", type=int, default=0)
    parser.add_argument("--bend-angle-deg", type=float)
    parser.add_argument("--bend-window", type=float)
    parser.add_argument("--bend-spacing", type=float)
    parser.add_argument("--tolerance-mm", type=float, default=TOLERANCE_MM, help="export: simplification tolerance")
    args = parser.parse_args()
    if (args.mode == "export") == (args.programs is not None):
        raise SystemExit("export takes --chars and --fonts, the other modes --programs")
    if args.mode == "export" and (args.chars is None or args.fonts is None):
        raise SystemExit("export takes --chars and --fonts")
    if (args.mode == "arm") != (args.name is not None):
        raise SystemExit("arm takes --name, the other modes do not")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "invocations.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}), ensure_ascii=False) + "\n")
    programs = [] if args.programs is None else load_programs(args.programs)
    fonts = ([f for f in args.fonts.split(",") if f] if args.mode == "export"
             else sorted({p.font for _, p in programs}))
    run = ProgramRun(out_dir, args.brush, args.cache_dir.resolve() if args.cache_dir else None, fonts)
    if args.mode == "export":
        export(run, args)
    elif args.mode == "compile":
        compile_mode(run, programs)
    elif args.mode == "replay":
        replay_mode(run, programs)
    elif args.mode == "arm":
        arm_mode(run, programs, args.name)
    else:
        overlay_mode(run, programs, args.ink_mask)


if __name__ == "__main__":
    main()
