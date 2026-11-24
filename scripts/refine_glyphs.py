"""Refinement rounds of brush glyph plans: plan -> ink -> diagnostics -> next record; each round judged by the ink
under ideal tracking (no arm) or by the ink of the arm.

Every (font, character) of a run directory (`--out-dir`) has one adjustment record per round,
`<out-dir>/adjustments/<font>_<char>_r<round>.json` (`GlyphAdjustment`, `ur3_draw/brush_planning/
stroke_adjustment.py`). Round r of a glyph:
1. `GlyphPlanner.plan(glyph, placement, record_r)`: placement centred on the canvas centre with an em box of `--size`;
2. the ink: with ink "replay" the ink under ideal tracking, `PlanInkReplay` on the brush's `BrushInk` (no arm), its
   paper mask; with ink "arm" the episode's `arrays/paper_mask` on the brush rig (`DrawingRig` and its
   `EpisodeRunner`, the rig path of `scripts/write_glyphs.py`);
3. measures: `glyph_overlap` of the ink against the glyph raster (IoU, precision, recall) and
   `GlyphDiagnostics.measure` (`draw_metrics/glyph_diagnostics.py`, `DEFAULT_STATIONS` stations per stroke);
4. under `<out-dir>/rounds/r<r>/` (ink "arm": `rounds/r<r>_arm/`): `<font>_<char>_overlay.png`
   (`GlyphDiagnostics.overlay`), `<font>_<char>_diagnostics.json` and `<font>_<char>_diagnostics.md` (the record's
   note, the per-stroke table with the entry and exit kinds of `StrokeEndAnalyzer(StrokeEndSettings.default())` and
   those of the record); one line per glyph and round in `<out-dir>/measures.jsonl`.

Modes:
- `auto --rounds N`: round 0 with a neutral record (author "auto": the unrefined plan), then rounds 1 ... N, record
  r + 1 = `AutoCorrection(WIDTH_GAIN, OFFSET_GAIN, hook tips).adjust(record r, diagnostics of round r, glyph,
  placement)`. Hook tips (`--hook-tips on|off`, default `HOOK_TIPS` "on", and `--hook-tip-factor F`; mode auto only):
  with `on` the offset gain at the hook-tip stations (`draw_metrics/hook_tips.py`: the tail station of a stroke whose
  median turns by at least `HOOK_TIP_ANGLE_DEG` over `HOOK_TIP_WINDOW` of arc on each side between its last two
  stations) is OFFSET_GAIN times F (default `HOOK_TIP_FACTOR`; 0 keeps their offsets); with `off` every station is
  corrected alike, the correction before hook tips existed.
- `prepare --round R`: round R with record R (for R = 0 a neutral record with author "agent" is written first), then
  the template of round R + 1: record R with round R + 1, author "agent" and an empty note, for an agent session to
  edit after reading the overlay and the table.
- `next --round R`: round R + 1 with the edited record R + 1, then the template of round R + 2.
- `arm --round R --name NAME`: record R of every glyph on the arm (ink "arm"). No template is written.
`--ink` (modes auto, prepare, next): the ink that judges every round of the invocation, "replay" (default) or "arm".
An existing record is never overwritten: a mode that would write one stops instead.

Arm rounds (mode `arm`, and `--ink arm`): `MUJOCO_GL=egl`, `MIN_FREE_MIB` + `PROCESS_MIB` of free GPU memory at the
start, and `--name NAME`: every arm round of the invocation is one episode, in the order run, of
`data/generated/ur3/brush_refine/<NAME>.canonical.h5` (never overwritten), with `arrays/press_depth_planned`,
`arrays/yaw_planned`, `arrays/stroke_index` and the attributes `char`, `font`, `placement`, `planner`, `motion`,
`adjustment` (the record as saved) and `glyph_overlap`; the episode metrics (tip error, IK, contacts, limits) go to
`rounds/r<r>_arm/episodes.jsonl`. With `--ink arm` the records an invocation reads or writes are checked before the
rig is built.

Planner: brush `--brush` (default `configs/brush.json`, as `scripts/write_glyphs.py`), planner mode `--planner`
(default "direction"), technique "ends" with `TechniqueSettings.default()` except `--reverse-length`,
`--return-length` and `--head-factor` (defaults those of `TechniqueSettings.default()`), `ADOPTED_MOTION`, with
`--contact-path` (dragged brush only) the contact path with `ContactPathSettings.default()`, else none, and with the
arm-lag options `--arm-lag on|off` (default on), `--touch-dwell`, `--landing-dwell`, `--bend-dwell`,
`--bend-angle-deg`, `--bend-window`, `--bend-spacing` (as `scripts/write_glyphs.py`: by default the slower step
through bends and `ARM_LAG_TOUCH_DWELL` rows held at the paper top before each touch-down) the `ArmLagSettings`;
none with `--arm-lag off`.
Each invocation appends its arguments, the brush, planner and motion records, the gains and the hook-tip settings (None
without hook tips) to `<out-dir>/invocations.jsonl`.

Measures per line of `measures.jsonl`: `ink` ("replay" | "arm"); `iou`, `precision`, `recall`; `abs_width_error_mm`,
the mean |ink width - own outline run| over the counted probe lines of all strokes (`GlyphDiagnostics`);
`abs_offset_mm`, the mean over stations with ink of |station offset| weighted by their inked lines; `head_overlap`,
`tail_overlap`, the mean over the strokes of the head and tail disc IoU; `missing_px`, `excess_px` summed over the
strokes; `rows` of the plan.

Usage (repository root; worktree: add `PYTHONPATH=<worktree>`):
  .venv/bin/python scripts/refine_glyphs.py auto --chars 永我心天风大 --fonts makemeahanzi --rounds 3 \
      --out-dir runs/brush_refine/auto_7cm
  .venv/bin/python scripts/refine_glyphs.py prepare --chars 永 --fonts makemeahanzi --round 0 \
      --out-dir runs/brush_refine/agent_7cm
  .venv/bin/python scripts/refine_glyphs.py next --chars 永 --fonts makemeahanzi --round 0 \
      --out-dir runs/brush_refine/agent_7cm
  MUJOCO_GL=egl .venv/bin/python scripts/refine_glyphs.py arm --chars 永 --fonts makemeahanzi --round 1 \
      --name agent_7cm_r1 --out-dir runs/brush_refine/agent_7cm
  MUJOCO_GL=egl .venv/bin/python scripts/refine_glyphs.py next --ink arm --chars 永 --fonts makemeahanzi --round 0 \
      --name agent_arm_7cm_r1 --out-dir runs/brush_refine/agent_arm_7cm
"""

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from burger.data.canonical import Episode
from PIL import Image

from burger_repro.target_sequence import TargetSequence, TargetSource
from draw_metrics.glyph_diagnostics import AutoCorrection, GlyphDiagnostics, StrokeDiagnostics
from draw_metrics.glyph_overlap import GlyphOverlap, glyph_overlap
from draw_metrics.hook_tips import HookTips, HookTipSettings
from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_episode import LANGUAGE
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.stroke_adjustment import (DEFAULT_STATIONS, EXTEND_BOUNDS_MM, OFFSET_BOUND_MM,
                                                       WIDTH_SCALE_BOUNDS, GlyphAdjustment, StrokeAdjustment)
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer, StrokeEnds, StrokeEndSettings
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import (DEFAULT_BEND_ANGLE_DEG, DEFAULT_BEND_WINDOW, ArmLagSettings,
                                                    BrushPlan)
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.gpu_sampler import GpuSampler

ARM_LAG_SPACING: float = 0.001  # m per row through bends (docs/ur3_brush.md → Arm lag at landings and bends)
ARM_LAG_WINDOW: float = 0.006  # m of arc on each side of a bend
ARM_LAG_TOUCH_DWELL: int = 5  # rows held at the paper top before each stroke touches down

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
ARM_OUTPUT: Path = REPOSITORY_ROOT / "data/generated/ur3/brush_refine"
WIDTH_GAIN: float = 0.5
OFFSET_GAIN: float = 0.5
HOOK_TIPS: str = "on"  # `--hook-tips` of mode auto when not given
HOOK_TIP_FACTOR: float = 0.0  # factor of OFFSET_GAIN at hook-tip stations when `--hook-tip-factor` is not given
HOOK_TIP_ANGLE_DEG: float = 45.0  # least turn of a hook's bend
HOOK_TIP_WINDOW: float = 0.002  # m of arc on each side of a median point over which its turn is measured
MODES: tuple[str, str, str, str] = ("auto", "prepare", "next", "arm")
INKS: tuple[str, str] = ("replay", "arm")
CAM_HIGH_SIZE: tuple[int, int] = (180, 320)  # as scripts/write_glyphs.py
WRIST_SIZE: tuple[int, int] = (240, 320)
MIN_FREE_MIB: int = 12288  # device memory that stays free (PROJECT.md), as scripts/write_glyphs.py
PROCESS_MIB: int = 512  # GPU memory of one rendering process, rounded up


@dataclass(frozen=True)
class RoundMeasures:
    font: str
    char: str
    round: int
    author: str
    ink: str  # "replay" (ideal tracking) | "arm"
    iou: float
    precision: float
    recall: float
    abs_width_error_mm: float
    abs_offset_mm: float
    head_overlap: float  # mean over the strokes of the head disc IoU
    tail_overlap: float  # mean over the strokes of the tail disc IoU
    missing_px: int
    excess_px: int
    strokes: int
    rows: int


@dataclass(frozen=True)
class RoundResult:
    measures: RoundMeasures
    diagnostics: tuple[StrokeDiagnostics, ...]


class RefinementRun:
    """The planner, ink replay and diagnostics of one run directory, and its files."""

    def __init__(self, out_dir: Path, brush_path: Path, planner_mode: str, technique: TechniqueSettings,
                 contact_path: ContactPathSettings | None, arm_lag: ArmLagSettings | None, size: float,
                 fonts: list[str], cache_dir: Path | None) -> None:
        self.out_dir = out_dir
        self.size = size
        brush = BrushConfig.load(brush_path)
        self.brush = brush
        cell = Workcell(REPOSITORY_ROOT, brush)
        self.cell = cell
        self.planner = GlyphPlanner(cell, ADOPTED_MOTION, planner_mode, technique, contact_path, arm_lag)
        self.sources = GlyphSourceSet(GLYPH_ROOT, fonts, cache_dir)
        scene = DrawingRig.tool_scene(cell, 1, "brush")
        ink = DrawingRig.tool_ink(cell, scene, "brush")
        if not isinstance(ink, BrushInk):
            raise TypeError("the brush scene has no BrushInk")
        self.ink = ink
        self.replay = PlanInkReplay(cell.canvas, cell.frame)
        self.diagnostics = GlyphDiagnostics(cell, brush, DEFAULT_STATIONS)
        self.analyzer = StrokeEndAnalyzer(StrokeEndSettings.default())
        (out_dir / "adjustments").mkdir(parents=True, exist_ok=True)

    def record_path(self, font: str, char: str, round_: int) -> Path:
        return self.out_dir / "adjustments" / f"{font}_{char}_r{round_}.json"

    def round_dir(self, round_: int, ink: str) -> Path:
        path = self.out_dir / "rounds" / (f"r{round_}" if ink == "replay" else f"r{round_}_{ink}")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def glyph(self, font: str, char: str) -> Glyph:
        return self.sources.glyph(font, char)

    def save_new(self, record: GlyphAdjustment) -> Path:
        path = self.record_path(record.font, record.char, record.round)
        if path.exists():
            raise SystemExit(f"{path} exists; records are not overwritten")
        record.save(path)
        return path

    def log_invocation(self, args: argparse.Namespace, hook_tips: HookTipSettings | None) -> None:
        line = dict(args={k: str(v) for k, v in vars(args).items()}, brush=UR3CanonicalOutput.brush_record(self.brush),
                    planner=self.planner.planner_record, motion=self.planner.motion_record,
                    stations=DEFAULT_STATIONS, width_gain=WIDTH_GAIN, offset_gain=OFFSET_GAIN,
                    hook_tips=None if hook_tips is None else asdict(hook_tips))
        with open(self.out_dir / "invocations.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")

    def run_round(self, glyph: Glyph, record: GlyphAdjustment) -> RoundResult:
        """Round `record.round` under ideal tracking."""
        placement = self.planner.placement(self.size)
        plan = self.planner.plan(glyph, placement, record)
        ink_mask = self.replay.replay(plan, self.ink).paper_mask
        if ink_mask is None:
            raise ValueError("the brush ink record has no paper mask")
        return self.measure_round(glyph, record, placement, plan, ink_mask, "replay")

    def run_arm(self, glyph: Glyph, record: GlyphAdjustment, rig: DrawingRig,
                index: int) -> tuple[RoundResult, Episode]:
        """Round `record.round` on the rig: the measures of the episode's paper mask and the episode with the glyph
        arrays and attributes."""
        placement = self.planner.placement(self.size)
        plan = self.planner.plan(glyph, placement, record)
        sequence = TargetSequence(targets=plan.targets_burger, language=LANGUAGE,
                                  source=TargetSource(kind="svg", path=f"glyph:{glyph.font}:{glyph.char}",
                                                      episode_index=-1, trimmed_rows=0))
        episode, metrics = rig.runner.run(sequence, index, plan.yaw)
        result = self.measure_round(glyph, record, placement, plan, episode.arrays["paper_mask"], "arm")
        m = result.measures
        episode.arrays["press_depth_planned"] = plan.depth
        episode.arrays["yaw_planned"] = self.replay.yaws(plan)
        episode.arrays["stroke_index"] = plan.stroke_index
        record_text = self.record_path(record.font, record.char, record.round).read_text(encoding="utf-8")
        episode.meta.update(char=glyph.char, font=glyph.font,
                            placement=dict(top_left_xy=placement.top_left_xy.tolist(), size=placement.size),
                            planner=self.planner.planner_record, motion=self.planner.motion_record,
                            adjustment=json.loads(record_text),
                            glyph_overlap=dict(iou=m.iou, precision=m.precision, recall=m.recall))
        line = dict(font=glyph.font, char=glyph.char, round=record.round, metrics=asdict(metrics))
        with open(self.round_dir(record.round, "arm") / "episodes.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")
        return result, episode

    def measure_round(self, glyph: Glyph, record: GlyphAdjustment, placement: GlyphPlacement, plan: BrushPlan,
                      ink_mask: np.ndarray, ink: str) -> RoundResult:
        """Measures, overlay and tables of one round's ink (`ink`: "replay" | "arm")."""
        glyph_mask, _ = self.diagnostics.masks(glyph, placement)
        overlap = glyph_overlap(ink_mask, glyph_mask)
        diagnostics = self.diagnostics.measure(ink_mask, glyph, placement, plan)
        measures = RefinementRun.summarise(record, ink, overlap, diagnostics, len(plan.depth))
        stem = f"{glyph.font}_{glyph.char}"
        out = self.round_dir(record.round, ink)
        title = (f"{glyph.font} U+{ord(glyph.char):04X} round {record.round} ({record.author}, {ink}): "
                 f"IoU {overlap.iou:.3f} precision {overlap.precision:.3f} recall {overlap.recall:.3f} "
                 f"|width error| {measures.abs_width_error_mm:.2f} mm")
        Image.fromarray(self.diagnostics.overlay(ink_mask, glyph, placement, title)).save(out / f"{stem}_overlay.png")
        kinds = [self.analyzer.analyze(stroke) for stroke in glyph.strokes]
        table = dict(measures=asdict(measures), placement=dict(top_left_xy=placement.top_left_xy.tolist(),
                                                               size=placement.size),
                     strokes=[dict(**d.to_record(), planner_entry=e.entry.value, planner_exit=e.exit.value)
                              for d, e in zip(diagnostics, kinds)])
        (out / f"{stem}_diagnostics.json").write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n",
                                                      encoding="utf-8")
        (out / f"{stem}_diagnostics.md").write_text(self.markdown(glyph, record, measures, diagnostics, kinds),
                                                    encoding="utf-8")
        with open(self.out_dir / "measures.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(asdict(measures), ensure_ascii=False) + "\n")
        return RoundResult(measures=measures, diagnostics=diagnostics)

    @staticmethod
    def summarise(record: GlyphAdjustment, ink: str, overlap: GlyphOverlap,
                  diagnostics: tuple[StrokeDiagnostics, ...], rows: int) -> RoundMeasures:
        lines = np.array([d.lines.sum() for d in diagnostics], dtype=float)
        error = np.array([d.abs_width_error_mm for d in diagnostics])
        counted = lines > 0
        offsets = np.concatenate([np.abs(d.offset_mm) for d in diagnostics])
        weights = np.concatenate([d.inked_lines for d in diagnostics]).astype(float)
        inked = np.isfinite(offsets) & (weights > 0)
        return RoundMeasures(
            font=record.font, char=record.char, round=record.round, author=record.author, ink=ink, iou=overlap.iou,
            precision=overlap.precision, recall=overlap.recall,
            abs_width_error_mm=float(np.sum(error[counted] * lines[counted]) / np.sum(lines[counted]))
            if counted.any() else float("nan"),
            abs_offset_mm=float(np.sum(offsets[inked] * weights[inked]) / np.sum(weights[inked]))
            if inked.any() else float("nan"),
            head_overlap=float(np.mean([d.head_overlap for d in diagnostics])),
            tail_overlap=float(np.mean([d.tail_overlap for d in diagnostics])),
            missing_px=int(sum(d.missing_px for d in diagnostics)),
            excess_px=int(sum(d.excess_px for d in diagnostics)), strokes=len(diagnostics), rows=rows)

    def markdown(self, glyph: Glyph, record: GlyphAdjustment, measures: RoundMeasures,
                 diagnostics: tuple[StrokeDiagnostics, ...], kinds: list[StrokeEnds]) -> str:
        stem = f"{glyph.font}_{glyph.char}"

        def row(values: np.ndarray | tuple[float, ...], digits: int) -> str:
            return " ".join("–" if not np.isfinite(v) else f"{v:+.{digits}f}" for v in np.asarray(values, float))

        low, high = WIDTH_SCALE_BOUNDS
        lines = [
            f"# {glyph.char} ({glyph.font}), round {record.round}, record by {record.author}, ink {measures.ink}",
            "",
            f"IoU {measures.iou:.3f}, precision {measures.precision:.3f}, recall {measures.recall:.3f}, "
            f"mean |width error| {measures.abs_width_error_mm:.3f} mm, mean |offset| {measures.abs_offset_mm:.3f} mm, "
            f"mean head / tail disc IoU {measures.head_overlap:.3f} / {measures.tail_overlap:.3f}, "
            f"missing {measures.missing_px} px, excess {measures.excess_px} px (1 px = "
            f"{1e3 / self.brush.paper_px_per_m:.2f} mm), {measures.rows} rows. Em box {self.size * 1e3:.0f} mm.",
            "",
            f"Overlay: `{stem}_overlay.png` (dark grey ink on the target, orange missing ink, blue excess ink, green "
            "target outline, red median with the stations as dots and the stroke number at the head).",
            "",
            "Record note:",
            "",
            *[f"> {line}" for line in (record.note.splitlines() or ["(empty)"])],
            "",
            f"Stations: {DEFAULT_STATIONS} per stroke, evenly spaced along the median, station 1 at the head. Widths "
            "across the median; width error = ink - target; offset = centre of the ink - centre of the target, "
            "+ to the left of the writing direction (up for a stroke written left to right, right for one written "
            "top to bottom). Stations at crossings have no measure (–).",
            "",
            "| Stroke | Entry planner / record | Exit planner / record | Head IoU | Tail IoU | Missing px "
            "| Excess px |",
            "|---|---|---|---|---|---|---|",
        ]
        for d, e in zip(diagnostics, kinds):
            a = record.stroke(d.stroke)
            entry = "–" if a is None or a.entry is None else a.entry.value
            exit_kind = "–" if a is None or a.exit is None else a.exit.value
            lines.append(f"| {d.stroke + 1} | {e.entry.value} / {entry} | {e.exit.value} / {exit_kind} | "
                         f"{d.head_overlap:.2f} | {d.tail_overlap:.2f} | {d.missing_px} | {d.excess_px} |")
        lines += ["", "| Stroke | Target width mm | Width error mm | Offset mm | Record width scale | "
                      "Record offset mm | Record head / tail extension mm |",
                  "|---|---|---|---|---|---|---|"]
        for d in diagnostics:
            a = record.stroke(d.stroke)
            a = StrokeAdjustment.neutral(d.stroke, DEFAULT_STATIONS) if a is None else a
            lines.append(f"| {d.stroke + 1} | {row(d.target_width_mm, 2)} | {row(d.width_error_mm, 2)} | "
                         f"{row(d.offset_mm, 2)} | {row(a.width_scale, 3)} | {row(a.normal_offset_mm, 3)} | "
                         f"{a.head_extend_mm:+.2f} / {a.tail_extend_mm:+.2f} |")
        low_e, high_e = EXTEND_BOUNDS_MM
        lines += [
            "",
            f"Next record: `adjustments/{stem}_r{record.round + 1}.json`. Per stroke (`stroke` is 0-based: table "
            f"stroke - 1): `width_scale` per station in [{low}, {high}] (multiplies the target half-width the press "
            f"planner inverts), `normal_offset_mm` per station within ±{OFFSET_BOUND_MM} mm (moves the brush path, + "
            f"to the left of the writing direction), `head_extend_mm` / `tail_extend_mm` in [{low_e}, {high_e}] "
            "(+ continues the stroke beyond its end, - cuts it short), `entry` \"exposed\" | \"hidden\" | null, "
            "`exit` \"tapered\" | \"returning\" | null (null keeps the planner's kind); `note`: the reasons, one line "
            "per stroke.",
            "",
        ]
        return "\n".join(lines)


class ArmSession:
    """The brush rig of one invocation's arm rounds and their canonical file (module docstring, Arm rounds)."""

    def __init__(self, run: RefinementRun, name: str) -> None:
        used, total, _ = GpuSampler.sample(set())
        if total - used < MIN_FREE_MIB + PROCESS_MIB:
            raise SystemExit(f"GPU: {total - used} MiB free, {MIN_FREE_MIB} + {PROCESS_MIB} MiB needed")
        path = ARM_OUTPUT / f"{name}.canonical.h5"
        if path.exists():
            raise SystemExit(f"{path} exists; canonical files are not overwritten")
        ARM_OUTPUT.mkdir(parents=True, exist_ok=True)
        backend = run.cell.backend_config(CAM_HIGH_SIZE, WRIST_SIZE)
        self.run = run
        self.path = path
        self.rig = DrawingRig.build(run.cell, 1, backend, "brush")
        self.output = UR3CanonicalOutput(path, LANGUAGE, backend, run.brush)
        self.index = 0

    def run_round(self, glyph: Glyph, record: GlyphAdjustment) -> RoundResult:
        """Round `record.round` on the arm, its episode added to the canonical file."""
        result, episode = self.run.run_arm(glyph, record, self.rig, self.index)
        self.output.add(episode)
        self.index += 1
        return result

    def close(self) -> None:
        print(json.dumps(dict(file=str(self.path), validation=self.output.close()), ensure_ascii=False))
        self.rig.close()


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


def hook_tips_of(args: argparse.Namespace) -> HookTipSettings | None:
    """The hook-tip settings of mode auto: with `--hook-tips on` (default `HOOK_TIPS`) bends of at least
    `HOOK_TIP_ANGLE_DEG` over `HOOK_TIP_WINDOW` and the offset factor `--hook-tip-factor` (default `HOOK_TIP_FACTOR`);
    None with `--hook-tips off` (which refuses `--hook-tip-factor`) and in the other modes (which refuse both
    options)."""
    if args.mode != "auto":
        if args.hook_tips is not None or args.hook_tip_factor is not None:
            raise SystemExit("--hook-tips and --hook-tip-factor apply to mode auto only")
        return None
    if (HOOK_TIPS if args.hook_tips is None else args.hook_tips) == "off":
        if args.hook_tip_factor is not None:
            raise SystemExit("--hook-tips off takes no --hook-tip-factor")
        return None
    return HookTipSettings(bend_angle=float(np.radians(HOOK_TIP_ANGLE_DEG)), bend_window=HOOK_TIP_WINDOW,
                           offset_factor=HOOK_TIP_FACTOR if args.hook_tip_factor is None else args.hook_tip_factor)


def template(record: GlyphAdjustment) -> GlyphAdjustment:
    """Record of the next round for an agent session to edit: the values of `record`."""
    return GlyphAdjustment(font=record.font, char=record.char, round=record.round + 1, author="agent",
                           strokes=record.strokes, note="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--chars", required=True)
    parser.add_argument("--fonts", required=True, help="comma-separated source ids")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, help="auto: rounds after round 0")
    parser.add_argument("--round", type=int, help="prepare, arm: the round to plan; next: the round before it")
    parser.add_argument("--ink", choices=INKS, help="auto, prepare, next: the ink that judges the rounds; default replay")
    parser.add_argument("--name", help="arm, --ink arm: canonical file name under data/generated/ur3/brush_refine/")
    parser.add_argument("--size", type=float, default=0.07, help="em box side, m")
    parser.add_argument("--planner", choices=("naive", "direction"), default="direction")
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    technique_default = TechniqueSettings.default()
    parser.add_argument("--reverse-length", type=float, default=technique_default.reverse_length)
    parser.add_argument("--return-length", type=float, default=technique_default.return_length)
    parser.add_argument("--head-factor", type=float, default=technique_default.head_factor)
    parser.add_argument("--contact-path", action="store_true", help="dragged brush: handle rows leading the contact")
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
    parser.add_argument("--hook-tips", choices=("on", "off"),
                        help=f"auto: damp the offset correction at hook-tip stations; default {HOOK_TIPS}")
    parser.add_argument("--hook-tip-factor", type=float,
                        help=f"auto, --hook-tips on: offset gain factor at hook tips; default {HOOK_TIP_FACTOR}")
    parser.add_argument("--cache-dir", type=Path, help="registration cache root; registers anew without it")
    args = parser.parse_args()
    if (args.mode == "auto") != (args.rounds is not None) or (args.mode != "auto") != (args.round is not None):
        raise SystemExit("auto takes --rounds, prepare, next and arm take --round")
    if args.mode == "arm" and args.ink is not None:
        raise SystemExit("arm takes no --ink: its round is judged by the arm")
    ink = "replay" if args.ink is None else args.ink
    on_arm = args.mode == "arm" or ink == "arm"
    if on_arm != (args.name is not None):
        raise SystemExit("arm and --ink arm take --name, the other invocations do not")
    if on_arm and os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("arm rounds need MUJOCO_GL=egl")
    fonts = [f for f in args.fonts.split(",") if f]
    technique = replace(TechniqueSettings.default(), reverse_length=args.reverse_length,
                        return_length=args.return_length, head_factor=args.head_factor)
    hook_tips = hook_tips_of(args)
    tips = None if hook_tips is None else HookTips(hook_tips, DEFAULT_STATIONS)
    run = RefinementRun(args.out_dir.resolve(), args.brush, args.planner, technique,
                        ContactPathSettings.default() if args.contact_path else None, arm_lag_of(args), args.size,
                        fonts, args.cache_dir.resolve() if args.cache_dir else None)
    run.log_invocation(args, hook_tips)
    if args.mode == "arm":
        arm(run, fonts, args.chars, args.round, args.name)
        return
    session = None
    judge: Callable[[Glyph, GlyphAdjustment], RoundResult] = run.run_round
    if ink == "arm":
        check_records(run, args.mode, fonts, args.chars, args.rounds, args.round)
        session = ArmSession(run, args.name)
        judge = session.run_round
    for font in fonts:
        for char in args.chars:
            glyph = run.glyph(font, char)
            if args.mode == "auto":
                record = GlyphAdjustment.neutral(font, char, 0, "auto", len(glyph.strokes), DEFAULT_STATIONS)
                run.save_new(record)
                correction = AutoCorrection(WIDTH_GAIN, OFFSET_GAIN, tips)
                for r in range(args.rounds + 1):
                    result = judge(glyph, record)
                    print(json.dumps(asdict(result.measures), ensure_ascii=False))
                    if r < args.rounds:
                        record = correction.adjust(record, result.diagnostics, glyph, run.planner.placement(run.size))
                        run.save_new(record)
                continue
            current = args.round if args.mode == "prepare" else args.round + 1
            path = run.record_path(font, char, current)
            if args.mode == "prepare" and current == 0 and not path.exists():
                run.save_new(GlyphAdjustment.neutral(font, char, 0, "agent", len(glyph.strokes), DEFAULT_STATIONS))
            record = load_round(path, current)
            result = judge(glyph, record)
            print(json.dumps(asdict(result.measures), ensure_ascii=False))
            print(f"template: {run.save_new(template(record))}")
    if session is not None:
        session.close()


def check_records(run: RefinementRun, mode: str, fonts: list[str], chars: str, rounds: int | None,
                  round_: int | None) -> None:
    """Stops unless every record that mode `mode` (auto, prepare, next) reads exists with its round and none that it
    writes exists."""
    for font in fonts:
        for char in chars:
            if mode == "auto":
                read, written = [], list(range(rounds + 1))
            elif mode == "prepare":
                read = [] if round_ == 0 and not run.record_path(font, char, 0).exists() else [round_]
                written = [round_ + 1]
            else:
                read, written = [round_ + 1], [round_ + 2]
            for r in read:
                load_round(run.record_path(font, char, r), r)
            for r in written:
                if run.record_path(font, char, r).exists():
                    raise SystemExit(f"{run.record_path(font, char, r)} exists; records are not overwritten")


def load_round(path: Path, round_: int) -> GlyphAdjustment:
    record = GlyphAdjustment.load(path)
    if record.round != round_:
        raise SystemExit(f"{path}: round {record.round}, expected {round_}")
    return record


def arm(run: RefinementRun, fonts: list[str], chars: str, round_: int, name: str) -> None:
    """Mode `arm`: record `round_` of every glyph on the brush rig, one canonical file `name`."""
    session = ArmSession(run, name)
    for font in fonts:
        for char in chars:
            glyph = run.glyph(font, char)
            record = load_round(run.record_path(font, char, round_), round_)
            result = session.run_round(glyph, record)
            print(json.dumps(asdict(result.measures), ensure_ascii=False))
    session.close()


if __name__ == "__main__":
    main()
