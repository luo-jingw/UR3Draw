"""Refinement rounds of brush glyph plans under ideal tracking (no arm): plan -> ink -> diagnostics -> next record.

Every (font, character) of a run directory (`--out-dir`) has one adjustment record per round,
`<out-dir>/adjustments/<font>_<char>_r<round>.json` (`GlyphAdjustment`, `ur3_draw/brush_planning/
stroke_adjustment.py`). Round r of a glyph:
1. `GlyphPlanner.plan(glyph, placement, record_r)`: placement centred on the canvas centre with an em box of `--size`;
2. the ink under ideal tracking: `PlanInkReplay` on the brush's `BrushInk` (no arm), its paper mask;
3. measures: `glyph_overlap` of the ink against the glyph raster (IoU, precision, recall) and
   `GlyphDiagnostics.measure` (`draw_metrics/glyph_diagnostics.py`, `DEFAULT_STATIONS` stations per stroke);
4. under `<out-dir>/rounds/r<r>/`: `<font>_<char>_overlay.png` (`GlyphDiagnostics.overlay`),
   `<font>_<char>_diagnostics.json` and `<font>_<char>_diagnostics.md` (the per-stroke table, with the entry and exit
   kinds of `StrokeEndAnalyzer(StrokeEndSettings.default())` and those of the record); one line per glyph and round
   in `<out-dir>/measures.jsonl`.

Modes:
- `auto --rounds N`: round 0 with a neutral record (author "auto": the unrefined plan), then rounds 1 ... N, record
  r + 1 = `AutoCorrection(WIDTH_GAIN, OFFSET_GAIN).adjust(record r, diagnostics of round r)`.
- `prepare --round R`: round R with record R (for R = 0 a neutral record with author "agent" is written first), then
  the template of round R + 1: record R with round R + 1, author "agent" and an empty note, for an agent session to
  edit after reading the overlay and the table.
- `next --round R`: round R + 1 with the edited record R + 1, then the template of round R + 2.
An existing record is never overwritten: a mode that would write one stops instead.

Planner: brush `--brush` (default `configs/brush.json`, as `scripts/write_glyphs.py`), planner mode `--planner`
(default "direction"), technique "ends" with `TechniqueSettings.default()`, `ADOPTED_MOTION`, no contact path.
Each invocation appends its arguments, the brush, planner and motion records to `<out-dir>/invocations.jsonl`.

Measures per line of `measures.jsonl`: `iou`, `precision`, `recall`; `abs_width_error_mm`, the mean |ink width -
own outline run| over the counted probe lines of all strokes (`GlyphDiagnostics`); `abs_offset_mm`, the mean over
stations with ink of |station offset| weighted by their inked lines; `missing_px`, `excess_px` summed over the
strokes; `rows` of the plan.

Usage (repository root; worktree: add `PYTHONPATH=<worktree>`):
  .venv/bin/python scripts/refine_glyphs.py auto --chars 永我心天风大 --fonts makemeahanzi --rounds 3 \
      --out-dir runs/brush_refine/auto_7cm
  .venv/bin/python scripts/refine_glyphs.py prepare --chars 永 --fonts makemeahanzi --round 0 \
      --out-dir runs/brush_refine/agent_7cm
  .venv/bin/python scripts/refine_glyphs.py next --chars 永 --fonts makemeahanzi --round 0 \
      --out-dir runs/brush_refine/agent_7cm
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from draw_metrics.glyph_diagnostics import AutoCorrection, GlyphDiagnostics, StrokeDiagnostics
from draw_metrics.glyph_overlap import GlyphOverlap, glyph_overlap
from glyph_sources.glyph import Glyph
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION, GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.stroke_adjustment import (DEFAULT_STATIONS, EXTEND_BOUNDS_MM, OFFSET_BOUND_MM,
                                                       WIDTH_SCALE_BOUNDS, GlyphAdjustment, StrokeAdjustment)
from ur3_draw.brush_planning.stroke_ends import StrokeEndAnalyzer, StrokeEnds, StrokeEndSettings
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.canonical_output import UR3CanonicalOutput
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
WIDTH_GAIN: float = 0.5
OFFSET_GAIN: float = 0.5
MODES: tuple[str, str, str] = ("auto", "prepare", "next")


@dataclass(frozen=True)
class RoundMeasures:
    font: str
    char: str
    round: int
    author: str
    iou: float
    precision: float
    recall: float
    abs_width_error_mm: float
    abs_offset_mm: float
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

    def __init__(self, out_dir: Path, brush_path: Path, planner_mode: str, size: float, fonts: list[str],
                 cache_dir: Path | None) -> None:
        self.out_dir = out_dir
        self.size = size
        brush = BrushConfig.load(brush_path)
        self.brush = brush
        cell = Workcell(REPOSITORY_ROOT, brush)
        self.planner = GlyphPlanner(cell, ADOPTED_MOTION, planner_mode, TechniqueSettings.default())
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

    def round_dir(self, round_: int) -> Path:
        path = self.out_dir / "rounds" / f"r{round_}"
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

    def log_invocation(self, args: argparse.Namespace) -> None:
        line = dict(args={k: str(v) for k, v in vars(args).items()}, brush=UR3CanonicalOutput.brush_record(self.brush),
                    planner=self.planner.planner_record, motion=self.planner.motion_record,
                    stations=DEFAULT_STATIONS, width_gain=WIDTH_GAIN, offset_gain=OFFSET_GAIN)
        with open(self.out_dir / "invocations.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")

    def run_round(self, glyph: Glyph, record: GlyphAdjustment) -> RoundResult:
        placement = self.planner.placement(self.size)
        plan = self.planner.plan(glyph, placement, record)
        ink_mask = self.replay.replay(plan, self.ink).paper_mask
        if ink_mask is None:
            raise ValueError("the brush ink record has no paper mask")
        glyph_mask, _ = self.diagnostics.masks(glyph, placement)
        overlap = glyph_overlap(ink_mask, glyph_mask)
        diagnostics = self.diagnostics.measure(ink_mask, glyph, placement, plan)
        measures = RefinementRun.summarise(record, overlap, diagnostics, len(plan.depth))
        stem = f"{glyph.font}_{glyph.char}"
        out = self.round_dir(record.round)
        title = (f"{glyph.font} U+{ord(glyph.char):04X} round {record.round} ({record.author}): IoU {overlap.iou:.3f} "
                 f"precision {overlap.precision:.3f} recall {overlap.recall:.3f} "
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
    def summarise(record: GlyphAdjustment, overlap: GlyphOverlap, diagnostics: tuple[StrokeDiagnostics, ...],
                  rows: int) -> RoundMeasures:
        lines = np.array([d.lines.sum() for d in diagnostics], dtype=float)
        error = np.array([d.abs_width_error_mm for d in diagnostics])
        counted = lines > 0
        offsets = np.concatenate([np.abs(d.offset_mm) for d in diagnostics])
        weights = np.concatenate([d.inked_lines for d in diagnostics]).astype(float)
        inked = np.isfinite(offsets) & (weights > 0)
        return RoundMeasures(
            font=record.font, char=record.char, round=record.round, author=record.author, iou=overlap.iou,
            precision=overlap.precision, recall=overlap.recall,
            abs_width_error_mm=float(np.sum(error[counted] * lines[counted]) / np.sum(lines[counted]))
            if counted.any() else float("nan"),
            abs_offset_mm=float(np.sum(offsets[inked] * weights[inked]) / np.sum(weights[inked]))
            if inked.any() else float("nan"),
            missing_px=int(sum(d.missing_px for d in diagnostics)),
            excess_px=int(sum(d.excess_px for d in diagnostics)), strokes=len(diagnostics), rows=rows)

    def markdown(self, glyph: Glyph, record: GlyphAdjustment, measures: RoundMeasures,
                 diagnostics: tuple[StrokeDiagnostics, ...], kinds: list[StrokeEnds]) -> str:
        stem = f"{glyph.font}_{glyph.char}"

        def row(values: np.ndarray | tuple[float, ...], digits: int) -> str:
            return " ".join("–" if not np.isfinite(v) else f"{v:+.{digits}f}" for v in np.asarray(values, float))

        low, high = WIDTH_SCALE_BOUNDS
        lines = [
            f"# {glyph.char} ({glyph.font}), round {record.round}, record by {record.author}",
            "",
            f"IoU {measures.iou:.3f}, precision {measures.precision:.3f}, recall {measures.recall:.3f}, "
            f"mean |width error| {measures.abs_width_error_mm:.3f} mm, mean |offset| {measures.abs_offset_mm:.3f} mm, "
            f"missing {measures.missing_px} px, excess {measures.excess_px} px (1 px = "
            f"{1e3 / self.brush.paper_px_per_m:.2f} mm), {measures.rows} rows. Em box {self.size * 1e3:.0f} mm.",
            "",
            f"Overlay: `{stem}_overlay.png` (dark grey ink on the target, orange missing ink, blue excess ink, green "
            "target outline, red median with the stations as dots and the stroke number at the head).",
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
            "`exit` \"tapered\" | \"returning\" | null (null keeps the planner's kind); `note`: the reason.",
            "",
        ]
        return "\n".join(lines)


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
    parser.add_argument("--round", type=int, help="prepare: the round to plan; next: the round before it")
    parser.add_argument("--size", type=float, default=0.07, help="em box side, m")
    parser.add_argument("--planner", choices=("naive", "direction"), default="direction")
    parser.add_argument("--brush", type=Path, default=REPOSITORY_ROOT / BRUSH)
    parser.add_argument("--cache-dir", type=Path, help="registration cache root; registers anew without it")
    args = parser.parse_args()
    if (args.mode == "auto") != (args.rounds is not None) or (args.mode != "auto") != (args.round is not None):
        raise SystemExit("auto takes --rounds, prepare and next take --round")
    fonts = [f for f in args.fonts.split(",") if f]
    run = RefinementRun(args.out_dir.resolve(), args.brush, args.planner, args.size, fonts,
                        args.cache_dir.resolve() if args.cache_dir else None)
    run.log_invocation(args)
    for font in fonts:
        for char in args.chars:
            glyph = run.glyph(font, char)
            if args.mode == "auto":
                record = GlyphAdjustment.neutral(font, char, 0, "auto", len(glyph.strokes), DEFAULT_STATIONS)
                run.save_new(record)
                correction = AutoCorrection(WIDTH_GAIN, OFFSET_GAIN)
                for r in range(args.rounds + 1):
                    result = run.run_round(glyph, record)
                    print(json.dumps(asdict(result.measures), ensure_ascii=False))
                    if r < args.rounds:
                        record = correction.adjust(record, result.diagnostics)
                        run.save_new(record)
                continue
            current = args.round if args.mode == "prepare" else args.round + 1
            path = run.record_path(font, char, current)
            if args.mode == "prepare" and current == 0 and not path.exists():
                run.save_new(GlyphAdjustment.neutral(font, char, 0, "agent", len(glyph.strokes), DEFAULT_STATIONS))
            record = GlyphAdjustment.load(path)
            if record.round != current:
                raise SystemExit(f"{path}: round {record.round}, expected {current}")
            result = run.run_round(glyph, record)
            print(json.dumps(asdict(result.measures), ensure_ascii=False))
            print(f"template: {run.save_new(template(record))}")


if __name__ == "__main__":
    main()
