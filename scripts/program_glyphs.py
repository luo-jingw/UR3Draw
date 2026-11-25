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
  ink attributed to the compiled paths), `replay/<stem>_shape.md` and `_shape.json` (the stroke-shape score, below),
  one line per program in `measures.jsonl` (ink "replay").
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
- `process --episodes FILE...`: the process diagnostics of the stored episodes of canonical files written by `arm`,
  in `process_<file name without .canonical.h5>/<font>_<char>_ep_<k>_process.{md,json,png}`. Each episode's program
  (its `program` attribute) is compiled and must give the episode's commanded rows (row count, targets, planned depths
  and stroke indices bit for bit; refused otherwise); rows whose stored planned yaw, lean or azimuth differ from the
  compile (an episode run with an earlier compiler) are counted in the notes, and the measures use the stored ones.
  The file's brush record must be the `--brush` given. Beside them `<font>_<char>_ep_<k>_shape.{md,json}`, the
  stroke-shape score of the episode's paper mask; the stdout line per episode carries its glyph IoU and shape score.
- `compose --programs P... --choice JSON --name NAME`: a program composed from variants of one glyph
  (`ProgramComposer`, `ur3_draw/brush_planning/program_compose.py`): `programs/<font>_<char>_<NAME>.json` (never
  overwritten). The choice file maps each glyph stroke the variants write, numbered from 1 as in the tables and
  overlays, to a variant label: {"1": "r3", "2": "dwell", ...}. One line per program stroke in `compose.jsonl` (and on
  stdout): its source variant and whether its rows from its first keypoint to its lift-off equal those it has in the
  variant (the travel, approach and contact touch-down before them follow the composed program's previous stroke).

Process diagnostics (`--process`, `replay` and `arm`; `draw_metrics/program_process.py`): per program the ink model's
state rebuilt row by row from the run's tips (`InkTracer`, `draw_metrics/ink_trace.py`: for the arm the tip after each
step, `obs/pen_tip_world[t + 1]`, with the yaw and lean given to the ink, as `scripts/brush_episode_video.py`; for the
replay the replay's tips), checked against the run's paper mask and press depths (the notes of the table), and per
keypoint the executed tip against the planned one, the depth, the contact against the keypoint, the bristle state
and the pose: `<stem>_process.md` (`ProcessTable`), `<stem>_process.json` and `<stem>_process.png` (`ProgramOverlay`
with the process layer) in the ink's directory.

Variants (`--variants`, `replay` and `arm`; implies `--process`): the programs are variants labelled by their file
stems `<font>_<char>_<label>` (a stem without that prefix is refused). After the run, `variants.md` and
`variants.json` in the ink's directory hold per glyph the measures of every variant (`VariantTable`,
`draw_metrics/variant_table.py`): the glyph measures and per glyph stroke the head, tail and foot discs, missing and
excess pixels, mean |width error| and the process summary. `replay` with `--variants` needs `--name`.

Stroke-shape score (`replay`, `arm`, `process`; `draw_metrics/stroke_shape_score.py`, `docs/stroke_shapes.md` ->
Shape score): every stroke of the glyph measured on its target outline and on the ink (`GlyphStrokeShapes`, the ink
attributed with `own_stroke_ink`) and scored against `BCSS_REFERENCE`, the parts listed by the target outline, a part
the ink lacks scored 0 (`MissingParts.ZERO`). `<stem>_shape.md` (`ShapeScoreTable`: per scored feature its value and
score with the target outline's in parentheses, the BCSS median and quartiles, the unscored parts) and
`<stem>_shape.json` (glyph IoU, the score record and the target outline's own score record) in the ink's directory;
`measures.jsonl`, the stdout line and the `measures` of `_diagnostics.json` gain `shape_score`, `shape_parts` and
`shape_missing`; `variants.md` / `variants.json` a shape column per variant and per stroke. The other outputs are
those of before the score.

`replay --name NAME` writes its outputs to `replay_<NAME>/` instead of `replay/`.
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
  .venv/bin/python scripts/program_glyphs.py process --brush configs/brush_dragged.json --out-dir D \
      --episodes data/generated/ur3/brush_program/demo.canonical.h5
  MUJOCO_GL=egl .venv/bin/python scripts/program_glyphs.py arm --brush configs/brush_dragged.json --name trial \
      --variants --out-dir D --programs D/programs/makemeahanzi_永_a.json D/programs/makemeahanzi_永_b.json
  .venv/bin/python scripts/program_glyphs.py compose --brush configs/brush_dragged.json --out-dir D --name ab \
      --choice D/choice.json --programs D/programs/makemeahanzi_永_a.json D/programs/makemeahanzi_永_b.json
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.bcss_shape_reference import BCSS_REFERENCE
from draw_metrics.glyph_diagnostics import END_RADIUS_EM, GlyphDiagnostics, StrokeDiagnostics, StrokePath
from draw_metrics.glyph_overlap import GlyphOverlap, glyph_overlap
from draw_metrics.glyph_stroke_shapes import GlyphStrokeInputs, GlyphStrokeShapes, MeasuredStrokeShape
from draw_metrics.hook_feet import HookFeet, HookFootSettings
from draw_metrics.ink_trace import InkTrace, InkTracer
from draw_metrics.process_table import ProcessTable
from draw_metrics.program_episode import ProgramEpisode
from draw_metrics.program_overlay import ProgramOverlay
from draw_metrics.program_process import PlannedRows, ProcessMeter, ProgramProcess
from draw_metrics.shape_score_table import ShapeScoreTable
from draw_metrics.stroke_shape_score import GlyphShapeScore, MissingParts, StrokeShapeScorer
from draw_metrics.variant_table import VariantMeasures, VariantTable
from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from glyph_sources.stroke_types import StrokeTypeTable
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_episode import LANGUAGE
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.program_compiler import ProgramCompiler, ProgramPlan
from ur3_draw.brush_planning.program_compose import ProgramComposer, ProgramVariant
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
CNCHAR: Path = GLYPH_ROOT / "cnchar"
ARM_OUTPUT: Path = REPOSITORY_ROOT / "data/generated/ur3/brush_program"
MODES: tuple[str, ...] = ("export", "compile", "replay", "arm", "overlay", "process", "compose")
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
    shape_score: float  # stroke-shape score against BCSS (`GlyphShapeScore.score`); NaN without a counted part
    shape_parts: int  # counted parts of the score
    shape_missing: int  # counted parts that the ink lacks (scored 0)


@dataclass(frozen=True)
class TargetShapes:
    """The stroke-shape inputs, masks, target shapes and the target's own shape score of one placed glyph, measured
    once per invocation."""
    inputs: GlyphStrokeInputs
    glyph_mask: np.ndarray
    stroke_masks: list[np.ndarray]
    shapes: tuple[MeasuredStrokeShape, ...]
    score: GlyphShapeScore


class ProgramRun:
    """Brush, compiler, replay, diagnostics, overlay and shape score of one invocation, and its files."""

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
        self.tracer = InkTracer(self.ink, self.cell.frame, self.cell.canvas, self.brush)
        self.feet = HookFeet(HookFootSettings.default())
        types = StrokeTypeTable(CNCHAR / "stroke-order-jian.json", CNCHAR / "stroke-table.json")
        self.shapes = GlyphStrokeShapes(self.diagnostics.raster, self.cell.frame.origin_world[:2], types)
        self.scorer = StrokeShapeScorer(BCSS_REFERENCE, MissingParts.ZERO)
        self.targets: dict[tuple[str, str, tuple[float, ...]], TargetShapes] = {}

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
                ink: str, replay_iou: float,
                out: Path) -> tuple[ProgramMeasures, tuple[StrokeDiagnostics, ...], GlyphShapeScore]:
        """Measures, overlay, ink image, diagnostics and shape score of one program's ink (`ink`: "replay" | "arm");
        the measures, the per-stroke diagnostics and the shape score."""
        frame = self.compiler.frame(program)
        glyph_mask, _ = self.diagnostics.masks(glyph, frame.placement)
        overlap = glyph_overlap(ink_mask, glyph_mask)
        paths = tuple(StrokePath(stroke=s.stroke, xy=s.path_xy) for s in plan.strokes)
        strokes = self.diagnostics.measure_paths(ink_mask, glyph, frame.placement, paths)
        shape = self.shape(stem, program, glyph, frame.placement, ink_mask, overlap, ink, out)
        measures = ProgramRun.summarise(stem, program, ink, overlap, strokes, len(plan.depth), replay_iou, shape)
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
        return measures, strokes, shape

    def shape(self, stem: str, program: GlyphProgram, glyph: Glyph, placement: GlyphPlacement,
              ink_mask: np.ndarray, overlap: GlyphOverlap, ink: str, out: Path) -> GlyphShapeScore:
        """The stroke-shape score of one program's ink against BCSS, each stroke's parts listed by its target outline
        (`draw_metrics/stroke_shape_score.py`), and the target outline's own score: `<stem>_shape.md` and
        `<stem>_shape.json` in `out`."""
        key = (glyph.font, glyph.char, (*placement.top_left_xy.tolist(), placement.size))
        if key not in self.targets:
            glyph_mask, stroke_masks = self.diagnostics.masks(glyph, placement)
            inputs = self.shapes.inputs(glyph, placement)
            shapes = self.shapes.measure(inputs, glyph_mask, stroke_masks, None)
            own = self.scorer.glyph(tuple(self.scorer.stroke(t.inputs.stroke, t.shape, None, t.inputs.in_range)
                                          for t in shapes))
            self.targets[key] = TargetShapes(inputs=inputs, glyph_mask=glyph_mask, stroke_masks=stroke_masks,
                                             shapes=shapes, score=own)
        target = self.targets[key]
        measured = self.shapes.measure(target.inputs, target.glyph_mask, target.stroke_masks, ink_mask)
        score = self.scorer.glyph(tuple(self.scorer.stroke(t.inputs.stroke, m.shape, t.shape, t.inputs.in_range)
                                        for t, m in zip(target.shapes, measured)))
        notes = [f"glyph IoU {overlap.iou:.3f}, precision {overlap.precision:.3f}, recall {overlap.recall:.3f}",
                 f"reference {self.scorer.reference.name}; parts listed by the target outline; missing parts "
                 f"{self.scorer.missing.value}; the target outline itself scores {target.score.score:.3f} over "
                 f"{target.score.parts} parts (values and scores in parentheses)"]
        table = ShapeScoreTable.markdown(f"Stroke shapes of {stem} ({ink})", notes, score, target.score)
        (out / f"{stem}_shape.md").write_text(table, encoding="utf-8")
        record = dict(program=stem, font=program.font, char=program.char, ink=ink, iou=overlap.iou,
                      precision=overlap.precision, recall=overlap.recall, reference=self.scorer.reference.name,
                      missing_rule=self.scorer.missing.value, **score.to_record(), target=target.score.to_record())
        (out / f"{stem}_shape.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        return score

    def replay_trace(self, plan: ProgramPlan) -> tuple[PlannedRows, InkTrace]:
        """The planned rows and the ink trace of the ideal replay (the planned leans when any row leans)."""
        tips = self.replay.tips_world(plan)
        leaned = bool(np.any(plan.lean > 0.0))
        trace = self.tracer.trace(tips, self.replay.yaws(plan), plan.lean if leaned else None,
                                  plan.azimuth if leaned else None, len(plan.depth))
        return PlannedRows.of_replay(plan, self.replay, self.cell.frame), trace

    def episode_trace(self, episode: ProgramEpisode) -> tuple[PlannedRows, InkTrace, list[str]]:
        """The commanded rows, the ink trace rebuilt from the episode, and the rebuild check as notes."""
        tips, yaw, lean, azimuth = episode.ink_inputs()
        trace = self.tracer.trace(tips, yaw, lean, azimuth, episode.rows())
        differing = int(np.count_nonzero(trace.paper_mask != episode.paper_mask))
        depth = float(np.max(np.abs(trace.depth[:trace.traced] - episode.press_depth[:trace.traced])))
        notes = [f"ink rebuilt from the episode's tips (rows 0..{trace.traced - 1}): {differing} of "
                 f"{trace.paper_mask.size} px differ from the stored paper mask; press depth max |rebuilt - stored| "
                 f"{depth:.3e} m"]
        if differing or depth:
            print(json.dumps(dict(warning="rebuilt ink differs from the episode", differing_px=differing,
                                  depth_m=depth)))
        return PlannedRows.of_episode(episode, self.cell.frame, self.cell.canvas.pen_yaw), trace, notes

    def process(self, stem: str, program: GlyphProgram, glyph: Glyph, plan: ProgramPlan, planned: PlannedRows,
                trace: InkTrace, ink_mask: np.ndarray, ink: str, notes: list[str], out: Path) -> ProgramProcess:
        """Process diagnostics of one program's run: `<stem>_process.{md,json,png}` in `out`."""
        frame = self.compiler.frame(program)
        process = ProcessMeter(frame.placement).measure(program, plan, planned, trace)
        title = f"Process of {stem} ({ink})"
        (out / f"{stem}_process.md").write_text(ProcessTable.markdown(title, notes, process), encoding="utf-8")
        record = dict(program=stem, font=program.font, char=program.char, ink=ink, notes=notes, **process.to_record())
        (out / f"{stem}_process.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        image = self.overlay.image(program, plan, frame, glyph, ink_mask,
                                   f"process of {ProgramRun.label(stem, program)} ({ink})", process)
        Image.fromarray(image).save(out / f"{stem}_process.png")
        return process

    def variant(self, stem: str, program: GlyphProgram, glyph: Glyph, measures: ProgramMeasures,
                strokes: tuple[StrokeDiagnostics, ...], process: ProgramProcess, shape: GlyphShapeScore,
                ink_mask: np.ndarray) -> VariantMeasures:
        """The measures of one variant (`VariantTable`)."""
        placement = self.compiler.placement(program)
        glyph_mask, _ = self.diagnostics.masks(glyph, placement)
        radius_px = END_RADIUS_EM * placement.size * self.brush.paper_px_per_m
        feet = HookFeet.overlaps(ink_mask, glyph_mask, self.feet.feet(glyph, placement), self.diagnostics.raster,
                                 self.cell.frame.origin_world[:2], radius_px)
        return VariantMeasures(label=ProgramRun.variant_label(stem, program), program=stem, font=program.font,
                               char=program.char, iou=measures.iou, precision=measures.precision,
                               recall=measures.recall, replay_iou=measures.replay_iou, rows=measures.rows,
                               missing_px=measures.missing_px, excess_px=measures.excess_px,
                               shape_score=measures.shape_score,
                               strokes=VariantTable.strokes(strokes, feet, process, shape))

    def write_variants(self, title: str, variants: list[VariantMeasures], out: Path) -> None:
        """`variants.md` and `variants.json` in `out`, the variants grouped by glyph in order of appearance."""
        glyphs: dict[tuple[str, str], list[VariantMeasures]] = {}
        for v in variants:
            glyphs.setdefault((v.font, v.char), []).append(v)
        (out / "variants.md").write_text(VariantTable.markdown(title, list(glyphs.values())), encoding="utf-8")
        record = dict(title=title, glyphs=[[v.to_record() for v in vs] for vs in glyphs.values()])
        (out / "variants.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @staticmethod
    def label(stem: str, program: GlyphProgram) -> str:
        """The stem with the character as U+XXXX (the overlay font has no CJK glyphs)."""
        return stem.replace(program.char, f"U+{ord(program.char):04X}")

    @staticmethod
    def variant_label(stem: str, program: GlyphProgram) -> str:
        """The variant label of a program file stem `<font>_<char>_<label>`."""
        prefix = f"{program.font}_{program.char}_"
        if not stem.startswith(prefix) or len(stem) == len(prefix):
            raise SystemExit(f"{stem}: a variant's file stem is {prefix}<label>")
        return stem[len(prefix):]

    @staticmethod
    def summarise(stem: str, program: GlyphProgram, ink: str, overlap: GlyphOverlap,
                  strokes: tuple[StrokeDiagnostics, ...], rows: int, replay_iou: float,
                  shape: GlyphShapeScore) -> ProgramMeasures:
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
            rows=rows, keypoints=sum(len(s.keypoints) for s in program.strokes), replay_iou=replay_iou,
            shape_score=shape.score, shape_parts=shape.parts, shape_missing=shape.missing)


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


def replay_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]], name: str | None, process: bool,
                variants: bool) -> None:
    out = run.directory("replay" if name is None else f"replay_{name}")
    labelled = []
    for stem, program in programs:
        glyph = run.glyph(program)
        plan = run.compiler.compile(program)
        mask = run.replay_mask(plan)
        replay_iou = glyph_overlap(mask, run.diagnostics.masks(glyph, run.compiler.placement(program))[0]).iou
        m, strokes, shape = run.measure(stem, program, glyph, plan, mask, "replay", replay_iou, out)
        print(json.dumps(asdict(m), ensure_ascii=False))
        if process or variants:
            planned, trace = run.replay_trace(plan)
            differing = int(np.count_nonzero(trace.paper_mask != mask))
            notes = [f"ink traced from the replay's tips: {differing} of {mask.size} px differ from the replay's mask"]
            diagnosed = run.process(stem, program, glyph, plan, planned, trace, mask, "replay", notes, out)
            if variants:
                labelled.append(run.variant(stem, program, glyph, m, strokes, diagnosed, shape, mask))
    if variants:
        run.write_variants(f"Variants, replay{'' if name is None else ' ' + name}", labelled, out)


def arm_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]], name: str, process: bool,
             variants: bool) -> None:
    if os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("arm runs need MUJOCO_GL=egl")
    if variants:
        for stem, program in programs:
            ProgramRun.variant_label(stem, program)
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
    labelled = []
    for index, (stem, program) in enumerate(programs):
        glyph = run.glyph(program)
        plan = run.compiler.compile(program)
        placement = run.compiler.placement(program)
        replay_iou = glyph_overlap(run.replay_mask(plan), run.diagnostics.masks(glyph, placement)[0]).iou
        sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE,
                                  source=TargetSource(kind="svg", path=f"glyph:{glyph.font}:{glyph.char}",
                                                      episode_index=-1, trimmed_rows=0))
        episode, metrics = rig.runner.run(sequence, index, plan.yaw, plan.lean, plan.azimuth)
        m, strokes, shape = run.measure(stem, program, glyph, plan, episode.arrays["paper_mask"], "arm", replay_iou,
                                        out)
        episode.arrays["press_depth_planned"] = plan.depth
        episode.arrays["yaw_planned"] = run.replay.yaws(plan)
        episode.arrays["stroke_index"] = plan.stroke_index
        episode.meta.update(char=glyph.char, font=glyph.font,
                            placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                            program=program.dumps(),
                            glyph_overlap=dict(iou=m.iou, precision=m.precision, recall=m.recall))
        if process or variants:
            stored = ProgramEpisode.of(episode.obs, episode.arrays, program.dumps())
            planned, trace, notes = run.episode_trace(stored)
            diagnosed = run.process(stem, program, glyph, plan, planned, trace, stored.paper_mask, "arm", notes, out)
            if variants:
                labelled.append(run.variant(stem, program, glyph, m, strokes, diagnosed, shape,
                                            stored.paper_mask))
        output.add(episode)
        with open(out / "episodes.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(dict(program=stem, metrics=asdict(metrics)), ensure_ascii=False) + "\n")
        print(json.dumps(asdict(m), ensure_ascii=False))
    print(json.dumps(dict(file=str(path), validation=output.close()), ensure_ascii=False))
    rig.close()
    if variants:
        run.write_variants(f"Variants, arm {name}", labelled, out)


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


def process_mode(run: ProgramRun, episodes: list[Path]) -> None:
    """Mode `process` (module docstring)."""
    brush = json.loads(json.dumps(UR3CanonicalOutput.brush_record(run.brush)))
    for path in episodes:
        if ProgramEpisode.brush_record(path) != brush:
            raise SystemExit(f"{path}: the file's brush is not --brush")
        out = run.directory(f"process_{path.name.removesuffix('.canonical.h5')}")
        for group in ProgramEpisode.groups(path):
            episode = ProgramEpisode.load(path, group)
            program = episode.program
            glyph = run.glyph(program)
            plan = run.compiler.compile(program)
            world = run.cell.frame.to_world(run.cell.canvas.canvas_map.to_ur3(plan.targets_burger))
            if (len(plan.depth) != episode.rows() or not np.array_equal(world, episode.targets_world)
                    or not np.array_equal(plan.depth, episode.depth_planned)
                    or not np.array_equal(plan.stroke_index, episode.stroke_index)):
                raise SystemExit(f"{path} {group}: the program does not compile to the episode's commanded rows")
            yaw = int(np.count_nonzero(run.replay.yaws(plan) != episode.yaw_planned))
            leaned = episode.lean_planned > 0.0
            lean = int(np.count_nonzero((plan.lean != episode.lean_planned)
                                        | ((plan.azimuth != episode.azimuth_planned) & leaned)))
            notes = [f"episode {path.name} {group}; the program compiles to its rows; rows whose planned yaw / lean "
                     f"differ from the compile (the stored ones are used): {yaw} / {lean}"]
            planned, trace, rebuild = run.episode_trace(episode)
            stem = f"{program.font}_{program.char}_{group}"
            run.process(stem, program, glyph, plan, planned, trace, episode.paper_mask, "arm", notes + rebuild, out)
            placement = run.compiler.placement(program)
            overlap = glyph_overlap(episode.paper_mask, run.diagnostics.masks(glyph, placement)[0])
            shape = run.shape(stem, program, glyph, placement, episode.paper_mask, overlap, "arm", out)
            print(json.dumps(dict(file=str(path), episode=group, char=program.char, notes=notes + rebuild,
                                  iou=overlap.iou, shape_score=shape.score, shape_parts=shape.parts,
                                  shape_missing=shape.missing), ensure_ascii=False))


def compose_mode(run: ProgramRun, programs: list[tuple[str, GlyphProgram]], choice_path: Path, name: str) -> None:
    """Mode `compose` (module docstring)."""
    variants = tuple(ProgramVariant(ProgramRun.variant_label(stem, program), program) for stem, program in programs)
    raw = json.loads(choice_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not all(isinstance(k, str) and k.isdigit() and int(k) >= 1 and isinstance(v, str)
                                            for k, v in raw.items()):
        raise SystemExit(f"{choice_path}: expected {{\"<glyph stroke from 1>\": \"<variant label>\", ...}}")
    choice = {int(k) - 1: v for k, v in raw.items()}
    note = "composed from variants: " + ", ".join(f"s{k + 1} {choice[k]}" for k in sorted(choice))
    composed = ProgramComposer.compose(variants, choice, note)
    program = composed.program
    path = run.directory("programs") / f"{program.font}_{program.char}_{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; composed programs are not overwritten")
    program.save(path)
    plan = run.compiler.compile(GlyphProgram.load(path))
    plans = {v.label: run.compiler.compile(v.program) for v in variants}
    for n, (label, source) in enumerate(composed.sources):
        mine, theirs = plan.strokes[n], plans[label].strokes[source]
        a = slice(int(mine.keypoint_rows[0]), mine.last_row + 1)
        b = slice(int(theirs.keypoint_rows[0]), theirs.last_row + 1)
        equal = (a.stop - a.start == b.stop - b.start and np.array_equal(plan.painter[a], plans[label].painter[b])
                 and all(np.array_equal(getattr(plan, f)[a], getattr(plans[label], f)[b])
                         for f in ("depth", "yaw", "lean", "azimuth")))
        line = dict(program=path.stem, program_stroke=n, stroke=mine.stroke, variant=label, variant_stroke=source,
                    rows_from_first_keypoint_equal=bool(equal),
                    rows_before_first_keypoint=[int(mine.keypoint_rows[0]) - mine.first_row,
                                                int(theirs.keypoint_rows[0]) - theirs.first_row])
        with open(run.out_dir / "compose.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(json.dumps(line, ensure_ascii=False))
    print(json.dumps(dict(program=str(path), rows=len(plan.depth), note=note), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--programs", type=Path, nargs="+",
                        help="compile, replay, arm, overlay, compose: program files")
    parser.add_argument("--episodes", type=Path, nargs="+", help="process: canonical files written by arm")
    parser.add_argument("--chars", help="export")
    parser.add_argument("--fonts", help="export: comma-separated source ids")
    parser.add_argument("--name", help="arm: canonical file name under data/generated/ur3/brush_program/; replay: "
                                       "outputs under replay_<NAME>/; compose: the composed program's label")
    parser.add_argument("--ink-mask", type=Path, help="overlay: an ink mask PNG written by replay or arm")
    parser.add_argument("--process", action="store_true", help="replay, arm: process diagnostics per program")
    parser.add_argument("--variants", action="store_true", help="replay, arm: the per-stroke table across variants")
    parser.add_argument("--choice", type=Path, help="compose: JSON {glyph stroke from 1: variant label}")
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
    takes_programs = args.mode in ("compile", "replay", "arm", "overlay", "compose")
    if args.mode == "export" and (args.chars is None or args.fonts is None):
        raise SystemExit("export takes --chars and --fonts")
    if (args.programs is not None) != takes_programs:
        raise SystemExit("compile, replay, arm, overlay and compose take --programs, export and process do not")
    if (args.episodes is not None) != (args.mode == "process"):
        raise SystemExit("process takes --episodes, the other modes do not")
    if args.mode in ("arm", "compose") and args.name is None:
        raise SystemExit(f"{args.mode} takes --name")
    if args.mode not in ("arm", "compose", "replay") and args.name is not None:
        raise SystemExit("--name goes with arm, replay and compose")
    if (args.process or args.variants) and args.mode not in ("replay", "arm"):
        raise SystemExit("--process and --variants go with replay and arm")
    if args.mode == "replay" and args.variants and args.name is None:
        raise SystemExit("replay with --variants takes --name")
    if (args.choice is not None) != (args.mode == "compose"):
        raise SystemExit("compose takes --choice, the other modes do not")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "invocations.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}), ensure_ascii=False) + "\n")
    programs = [] if args.programs is None else load_programs(args.programs)
    if args.mode == "export":
        fonts = [f for f in args.fonts.split(",") if f]
    elif args.mode == "process":
        fonts = sorted({ProgramEpisode.program_of(path, group).font for path in args.episodes
                        for group in ProgramEpisode.groups(path)})
    else:
        fonts = sorted({p.font for _, p in programs})
    run = ProgramRun(out_dir, args.brush, args.cache_dir.resolve() if args.cache_dir else None, fonts)
    if args.mode == "export":
        export(run, args)
    elif args.mode == "compile":
        compile_mode(run, programs)
    elif args.mode == "replay":
        replay_mode(run, programs, args.name, args.process, args.variants)
    elif args.mode == "arm":
        arm_mode(run, programs, args.name, args.process, args.variants)
    elif args.mode == "process":
        process_mode(run, [p.resolve() for p in args.episodes])
    elif args.mode == "compose":
        compose_mode(run, programs, args.choice, args.name)
    else:
        overlay_mode(run, programs, args.ink_mask)


if __name__ == "__main__":
    main()
