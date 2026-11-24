"""Tags Make Me a Hanzi strokes with cnchar stroke types and segments every typed median into its limbs.

Usage:
  PYTHONPATH=<repository> .venv/bin/python scripts/report_stroke_types.py [--data-root data/glyph_sources]
      [--out runs/brush/stroke_types] [--random 12] [--seed 0]

Writes into --out:
  summary.json    coverage, per stroke type (code and chosen name), per limb kind, merged-code resolution with the
                  labelled component families, character level, order check;
  tables.txt      the same as text tables;
  strokes.jsonl   one record per typed stroke: type, chosen name, limb lengths, corners, directions, fit score;
  order_flags.txt characters flagged by the order check, with the flagged strokes and what clears the flags (an
                  adjacent transposition, reversed medians, or neither);
  overlays/<group>.png   inspection sheets: stroke outlines in grey, each limb of a median in its own colour,
                  corners as white dots, out-of-range limbs crossed in red, and per stroke its number, chosen name,
                  fit score and the limbs out of range. Groups: the FIXED_GROUPS; order_flags (ORDER_FLAG_CHARS and
                  the first EXTRA_FLAGGED other flagged characters); lowest_fit and out_of_range (unflagged
                  characters); random (--random characters drawn with --seed outside the fixed groups).

Order check: a stroke is flagged when the measured direction of its first limb lies more than ORDER_MARGIN_DEG outside
the direction range of the limb kind; a character is flagged when any of its strokes is. A flagged character is
explained by an adjacent transposition (i, i + 1) when swapping the types of strokes i and i + 1 clears every flag, and
by reversed medians when reversing the median of every flagged stroke clears its flag.
All values are observations; nothing is asserted.
"""

import argparse
import dataclasses
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyph_sources import (CharSets, Glyph, LimbSegmentation, LimbSegmenter, MakeMeAHanziSource, StrokeType,
                           StrokeTypeTable)
from glyph_sources.limb_segmentation import LIMB_TEMPLATES, MIN_LIMB_EM, SAMPLE_SPACING_EM

ORDER_MARGIN_DEG: float = 30.0         # order check: first limb further outside its direction range than this
PANEL_PX: int = 300
TEXT_PX: int = 190
SHEET_COLUMNS: int = 4
LIMB_PALETTE: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (214, 39, 40))
OUTLINE_GREY: int = 225
FIXED_GROUPS: tuple[tuple[str, str], ...] = (
    ("fixed", "永九几风气乙心我又宁阳乃"),
    ("failure_prone_types", "光见七儿乃仍那队及建这巡女好马弓"),
    ("merged_codes", "殳没朵凹专鼎宝室冠写夕之"),
)
ORDER_FLAG_CHARS: str = "冉苒髯盖衙夔"
EXTRA_FLAGGED: int = 6                 # further order-flagged characters on the order_flags sheet
WORST: int = 12                        # lowest character fit (minimum over strokes) sheet
OUT_OF_RANGE: int = 12                 # characters with out-of-range limbs, the most strokes out of range first


@dataclass(frozen=True)
class LabelledGroup:
    code: str
    name: str                          # stroke-type name every stroke of `code` in `chars` has
    component: str
    chars: str


LABELLED: tuple[LabelledGroup, ...] = (
    LabelledGroup("e", "横钩", "宀 冖 (top), 买", "安宝家它完定宜室宁守宇官写军冠买农"),
    LabelledGroup("e", "横撇", "又 夕 夂 水 之", "又双叉对水夕外多名之冬久各务条处"),
    LabelledGroup("w", "横撇弯钩", "阝", "那邦阳队阶防邓邪都部院际陈降限"),
    LabelledGroup("w", "横折折折钩", "乃", "乃仍扔奶艿孕秀透诱携莠绣锈"),
    LabelledGroup("y", "卧钩", "心 (bottom)", "心必志思忘念忠怎总急意"),
    LabelledGroup("y", "斜钩", "戈", "戈我找式武代成戒或伐战"),
    LabelledGroup("v", "横折弯", "殳, 几 without hook", "殳没投设股般殴段殷毅役疫朵沿船铅躲跺剁垛"),
    LabelledGroup("x", "竖折撇", "专", "专传转砖抟啭"),
)


@dataclass(frozen=True)
class StrokeRecord:
    char: str
    index: int                                 # 0-based stroke index in writing order
    code: str
    name: str                                  # chosen name
    limbs: tuple[str, ...]
    fit_score: float
    name_scores: tuple[float, ...]
    lengths_em: tuple[float, ...]
    corner_arc_em: tuple[float, ...]           # arc-length position of each corner from the median start
    corners_em: tuple[tuple[float, float], ...]
    directions_deg: tuple[float, ...]
    deviations_deg: tuple[float, ...]
    in_range: tuple[bool, ...]
    turns_deg: tuple[float, ...]


@dataclass(frozen=True)
class Distribution:
    n: int
    mean: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float


@dataclass(frozen=True)
class TypeRow:
    code: str
    name: str
    limbs: tuple[str, ...]
    fold_count: int
    strokes: int
    fit_score: Distribution
    all_in_range: float
    limb_in_range: tuple[float, ...]
    limb_direction_p50: tuple[float, ...]
    limb_length_p50_em: tuple[float, ...]
    corner_turn_abs_p5: tuple[float, ...]
    corner_turn_abs_p50: tuple[float, ...]


@dataclass(frozen=True)
class KindRow:
    kind: str
    centre_deg: float
    low_deg: float
    high_deg: float
    max_share: float
    limbs: int
    direction_p1: float
    direction_p5: float
    direction_p50: float
    direction_p95: float
    direction_p99: float
    in_range: float


@dataclass(frozen=True)
class MergedRow:
    code: str
    names: tuple[str, ...]
    strokes: int
    chosen: dict[str, int]


@dataclass(frozen=True)
class LabelledRow:
    code: str
    name: str
    component: str
    chars: int
    strokes: int
    chosen: dict[str, int]


@dataclass(frozen=True)
class ContextRow:
    code: str
    context: str                               # which characters, by the end of their cnchar code string
    strokes: int
    all_in_range: float
    limb_in_range: tuple[float, ...]


@dataclass(frozen=True)
class OrderFlag:
    char: str
    strokes: tuple[int, ...]                   # 1-based flagged strokes
    descriptions: tuple[str, ...]              # per flagged stroke: chosen name, measured / expected first limb
    transposition: tuple[int, int] | None      # 1-based strokes whose type swap clears every flag
    reversed_medians: bool                     # reversing every flagged stroke's median clears its flag


@dataclass(frozen=True)
class Coverage:
    makemeahanzi_chars: int
    cnchar_chars: int
    shared: int
    typed: int
    count_mismatch: dict[str, tuple[int, int]]    # char -> (Make Me a Hanzi strokes, cnchar strokes)
    missing: int
    typed_strokes: int
    gb2312_level1_typed: int
    gb2312_level1_missing: str
    order_flagged: int
    order_flagged_transposition: int
    order_flagged_reversed: int


@dataclass(frozen=True)
class CharLevel:
    typed: int
    strokes_all_in_range: float                   # share of typed strokes with every limb within range
    every_stroke_in_range: float
    every_stroke_in_range_without_order_flags: float
    char_fit_min: Distribution                    # per character: lowest stroke fit score


@dataclass(frozen=True)
class Summary:
    sample_spacing_em: float
    min_limb_em: float
    coverage: Coverage
    per_type: tuple[TypeRow, ...]
    per_kind: tuple[KindRow, ...]
    merged: tuple[MergedRow, ...]
    labelled: tuple[LabelledRow, ...]
    char_level: CharLevel
    fold_fold_pie: tuple[ContextRow, ...]
    order_margin_deg: float
    order_flags: tuple[OrderFlag, ...]
    seconds_per_stroke: float


class OrderCheck:
    def __init__(self, segmenter: LimbSegmenter) -> None:
        self._segmenter = segmenter

    @staticmethod
    def flagged(segmentations: tuple[LimbSegmentation, ...]) -> tuple[int, ...]:
        """0-based strokes whose first limb lies more than ORDER_MARGIN_DEG outside its direction range."""
        flagged: list[int] = []
        for k, seg in enumerate(segmentations):
            template = LIMB_TEMPLATES[seg.limbs[0]]
            d = seg.deviations_deg[0]
            outside = max(template.low_deg - template.centre_deg - d, d - (template.high_deg - template.centre_deg))
            if outside > ORDER_MARGIN_DEG:
                flagged.append(k)
        return tuple(flagged)

    def transposition(self, glyph: Glyph, types: tuple[StrokeType, ...], flagged: tuple[int, ...]) -> \
            tuple[int, int] | None:
        """Adjacent pair (i, i + 1) covering every flagged stroke whose type swap leaves both strokes unflagged."""
        if len(flagged) > 2 or flagged[-1] - flagged[0] > 1:
            return None
        for i in (flagged[0] - 1, flagged[0]):
            j = i + 1
            if i < 0 or j >= len(types) or not set(flagged) <= {i, j}:
                continue
            swapped = (self._segmenter.segment(glyph.strokes[i].median, types[j]),
                       self._segmenter.segment(glyph.strokes[j].median, types[i]))
            if not self.flagged(swapped):
                return (i, j)
        return None

    def reversal_clears(self, glyph: Glyph, types: tuple[StrokeType, ...], flagged: tuple[int, ...]) -> bool:
        """Whether every flagged stroke is unflagged when its median is reversed."""
        return all(not self.flagged((self._segmenter.segment(glyph.strokes[k].median[::-1], types[k]),))
                   for k in flagged)


class TypeOverlayRenderer:
    def __init__(self, panel_px: int, text_px: int, font_path: Path) -> None:
        self.panel_px = panel_px
        self.text_px = text_px
        self._label = ImageFont.truetype(str(font_path), 13)
        self._title = ImageFont.truetype(str(font_path), 18)

    def render(self, glyph: Glyph, segmentations: tuple[LimbSegmentation, ...] | None, title: str) -> Image.Image:
        n = self.panel_px
        image = Image.new("RGB", (n + self.text_px, n + 24), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((4, 2), title, fill=(0, 0, 0), font=self._title)
        draw.rectangle((0, 24, n - 1, n + 23), outline=(200, 200, 200))
        for stroke in glyph.strokes:
            draw.polygon(self._px(stroke.outline), fill=(OUTLINE_GREY,) * 3, outline=(200, 200, 200))
        if segmentations is None:
            for k, stroke in enumerate(glyph.strokes):
                draw.line(self._px(stroke.median), fill=(90, 90, 90), width=2)
                x, y = self._px(stroke.median)[0]
                draw.text((x + 3, y - 3), str(k + 1), fill=(0, 0, 0), font=self._label)
            draw.text((n + 4, 28), "untyped", fill=(200, 0, 0), font=self._label)
            return image
        for seg in segmentations:
            for limb, (a, b) in enumerate(zip(seg.boundaries[:-1], seg.boundaries[1:])):
                colour = LIMB_PALETTE[limb % len(LIMB_PALETTE)]
                draw.line(self._px(seg.points[a:b + 1]), fill=colour, width=3)
                if not seg.in_range[limb]:
                    x, y = self._px(seg.points[(a + b) // 2:(a + b) // 2 + 1])[0]
                    draw.line((x - 5, y - 5, x + 5, y + 5), fill=(220, 0, 0), width=2)
                    draw.line((x - 5, y + 5, x + 5, y - 5), fill=(220, 0, 0), width=2)
            for x, y in self._px(seg.corners):
                draw.ellipse((x - 3.5, y - 3.5, x + 3.5, y + 3.5), fill=(255, 255, 255), outline=(0, 0, 0))
        for k, seg in enumerate(segmentations):
            x, y = self._px(seg.points[:1])[0]
            draw.text((x + 3, y - 3), str(k + 1), fill=(0, 0, 0), font=self._label)
        line_px = min(15, (n - 4) // max(1, len(segmentations)))
        for k, seg in enumerate(segmentations):
            bad = [f"{limb.value}{d:.0f}" for limb, d, ok in zip(seg.limbs, seg.directions_deg, seg.in_range)
                   if not ok]
            text = f"{k + 1} {seg.name} {seg.fit_score:.2f}" + (" ✗" + " ".join(bad) if bad else "")
            draw.text((n + 4, 28 + k * line_px), text, fill=(200, 0, 0) if bad else (0, 0, 0), font=self._label)
        return image

    def sheet(self, images: list[Image.Image]) -> Image.Image:
        width = self.panel_px + self.text_px
        height = self.panel_px + 24
        rows = (len(images) + SHEET_COLUMNS - 1) // SHEET_COLUMNS
        sheet = Image.new("RGB", (SHEET_COLUMNS * (width + 6), rows * (height + 6)), (255, 255, 255))
        for k, im in enumerate(images):
            sheet.paste(im, ((k % SHEET_COLUMNS) * (width + 6), (k // SHEET_COLUMNS) * (height + 6)))
        return sheet

    def _px(self, points: np.ndarray) -> list[tuple[float, float]]:
        scaled = np.asarray(points, dtype=float) * self.panel_px
        return [(float(x), float(y) + 24.0) for x, y in scaled]


def distribution(values: list[float]) -> Distribution:
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return Distribution(n=0, mean=float("nan"), p5=float("nan"), p25=float("nan"), p50=float("nan"),
                            p75=float("nan"), p95=float("nan"))
    p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(a, [5, 25, 50, 75, 95]))
    return Distribution(n=int(len(a)), mean=float(a.mean()), p5=p5, p25=p25, p50=p50, p75=p75, p95=p95)


def record(char: str, index: int, stroke_type: StrokeType, seg: LimbSegmentation) -> StrokeRecord:
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg.points, axis=0), axis=1))])
    return StrokeRecord(
        char=char, index=index, code=stroke_type.code, name=seg.name, limbs=tuple(k.value for k in seg.limbs),
        fit_score=seg.fit_score, name_scores=seg.name_scores, lengths_em=seg.lengths,
        corner_arc_em=tuple(float(arc[b]) for b in seg.boundaries[1:-1]),
        corners_em=tuple((float(x), float(y)) for x, y in seg.corners), directions_deg=seg.directions_deg,
        deviations_deg=seg.deviations_deg, in_range=seg.in_range, turns_deg=seg.turns_deg)


def type_rows(table: StrokeTypeTable, records: list[StrokeRecord]) -> tuple[TypeRow, ...]:
    by_name: dict[tuple[str, str], list[StrokeRecord]] = defaultdict(list)
    for r in records:
        by_name[(r.code, r.name)].append(r)
    rows: list[TypeRow] = []
    for stroke_type in table.stroke_types():
        for name, limbs in zip(stroke_type.names, stroke_type.limbs):
            group = by_name.get((stroke_type.code, name), [])
            k_count = len(limbs)
            rows.append(TypeRow(
                code=stroke_type.code, name=name, limbs=tuple(k.value for k in limbs),
                fold_count=stroke_type.fold_count, strokes=len(group),
                fit_score=distribution([r.fit_score for r in group]),
                all_in_range=float(np.mean([all(r.in_range) for r in group])) if group else float("nan"),
                limb_in_range=tuple(float(np.mean([r.in_range[k] for r in group])) if group else float("nan")
                                    for k in range(k_count)),
                limb_direction_p50=tuple(float(np.median([r.directions_deg[k] for r in group])) if group
                                         else float("nan") for k in range(k_count)),
                limb_length_p50_em=tuple(float(np.median([r.lengths_em[k] for r in group])) if group
                                         else float("nan") for k in range(k_count)),
                corner_turn_abs_p5=tuple(float(np.percentile([abs(r.turns_deg[k]) for r in group], 5)) if group
                                         else float("nan") for k in range(k_count - 1)),
                corner_turn_abs_p50=tuple(float(np.median([abs(r.turns_deg[k]) for r in group])) if group
                                          else float("nan") for k in range(k_count - 1))))
    return tuple(rows)


def kind_rows(records: list[StrokeRecord]) -> tuple[KindRow, ...]:
    directions: dict[str, list[float]] = defaultdict(list)
    in_range: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        for kind, d, ok in zip(r.limbs, r.directions_deg, r.in_range):
            directions[kind].append(d)
            in_range[kind].append(ok)
    rows: list[KindRow] = []
    for kind, template in LIMB_TEMPLATES.items():
        d = np.asarray(directions.get(kind.value, []), dtype=float)
        # Percentiles of the direction relative to the expected direction, so up-left hooks do not wrap.
        rel = (d - template.centre_deg + 180.0) % 360.0 - 180.0 + template.centre_deg if len(d) else d
        p = np.percentile(rel, [1, 5, 50, 95, 99]) if len(d) else np.full(5, np.nan)
        rows.append(KindRow(kind=kind.value, centre_deg=template.centre_deg, low_deg=template.low_deg,
                            high_deg=template.high_deg, max_share=template.max_share, limbs=int(len(d)),
                            direction_p1=float(p[0]), direction_p5=float(p[1]), direction_p50=float(p[2]),
                            direction_p95=float(p[3]), direction_p99=float(p[4]),
                            in_range=float(np.mean(in_range[kind.value])) if len(d) else float("nan")))
    return tuple(rows)


def merged_rows(table: StrokeTypeTable, records: list[StrokeRecord]) -> tuple[MergedRow, ...]:
    rows: list[MergedRow] = []
    for stroke_type in table.stroke_types():
        if len(stroke_type.names) < 2:
            continue
        chosen = Counter(r.name for r in records if r.code == stroke_type.code)
        rows.append(MergedRow(code=stroke_type.code, names=stroke_type.names, strokes=sum(chosen.values()),
                              chosen={n: chosen.get(n, 0) for n in stroke_type.names}))
    return tuple(rows)


def labelled_rows(table: StrokeTypeTable, records: list[StrokeRecord]) -> tuple[LabelledRow, ...]:
    names = {t.code: t.names for t in table.stroke_types()}
    rows: list[LabelledRow] = []
    for group in LABELLED:
        members = set(group.chars)
        strokes = [r for r in records if r.code == group.code and r.char in members]
        chosen = Counter(r.name for r in strokes)
        rows.append(LabelledRow(code=group.code, name=group.name, component=group.component,
                                chars=len({r.char for r in strokes}), strokes=len(strokes),
                                chosen={n: chosen.get(n, 0) for n in names[group.code]}))
    return tuple(rows)


def fold_fold_pie_rows(records: list[StrokeRecord], sequences: dict[str, str]) -> tuple[ContextRow, ...]:
    """横折折撇 (code a) strokes by context: 辶 is 点, 横折折撇, 捺 at the end of the character (sequence ending in
    "kal"); 廴 and 及 end with 横折折撇, 捺 without the 点 ("al" but not "kal")."""
    groups: dict[str, list[StrokeRecord]] = {"辶 (...kal)": [], "廴, 及 (...al, not ...kal)": [], "other": []}
    for r in records:
        if r.code != "a":
            continue
        sequence = sequences[r.char]
        key = "辶 (...kal)" if sequence.endswith("kal") else \
            "廴, 及 (...al, not ...kal)" if sequence.endswith("al") else "other"
        groups[key].append(r)
    return tuple(ContextRow(code="a", context=key, strokes=len(group),
                            all_in_range=float(np.mean([all(r.in_range) for r in group])) if group else float("nan"),
                            limb_in_range=tuple(float(np.mean([r.in_range[k] for r in group])) if group
                                                else float("nan") for k in range(4)))
                 for key, group in groups.items())


def text_tables(summary: Summary) -> str:
    lines: list[str] = []
    c = summary.coverage
    lines += ["# Coverage", f"Make Me a Hanzi characters {c.makemeahanzi_chars}; cnchar characters {c.cnchar_chars}; "
              f"shared {c.shared}; typed (equal stroke count) {c.typed}; count mismatch {len(c.count_mismatch)} "
              f"{c.count_mismatch}; missing from cnchar {c.missing}; typed strokes {c.typed_strokes}",
              f"GB2312 level 1 typed {c.gb2312_level1_typed} of 3755; untyped: {c.gb2312_level1_missing}",
              f"order check (first limb > {summary.order_margin_deg:.0f} deg outside its range): {c.order_flagged} "
              f"characters flagged; explained by one adjacent transposition {c.order_flagged_transposition}, by "
              f"reversed medians {c.order_flagged_reversed}", ""]
    lines += ["# Per stroke type (code, chosen name)",
              "code name        limbs                         strokes fit p5 / p25 / p50 / p95   all-in  "
              "limb in-range        limb direction p50        corner |turn| p5 / p50"]
    for r in summary.per_type:
        lines.append(f"{r.code}    {r.name:<6}\t{' '.join(r.limbs):<28}\t{r.strokes:6d}  "
                     f"{r.fit_score.p5:.3f} {r.fit_score.p25:.3f} {r.fit_score.p50:.3f} {r.fit_score.p95:.3f}  "
                     f"{r.all_in_range:.3f}  {' '.join(f'{v:.3f}' for v in r.limb_in_range):<20} "
                     f"{' '.join(f'{v:.0f}' for v in r.limb_direction_p50):<24} "
                     f"{' '.join(f'{a:.0f}/{b:.0f}' for a, b in zip(r.corner_turn_abs_p5, r.corner_turn_abs_p50))}")
    lines += ["", "# Per limb kind (direction in degrees: 0 right, 90 down, -90 up)",
              "kind      centre  [low, high]   max share  limbs  measured p1 / p5 / p50 / p95 / p99   in range"]
    for k in summary.per_kind:
        lines.append(f"{k.kind:<8}\t{k.centre_deg:6.0f}  [{k.low_deg:.0f}, {k.high_deg:.0f}]\t{k.max_share:.1f}  "
                     f"{k.limbs:6d}  {k.direction_p1:.0f} / {k.direction_p5:.0f} / {k.direction_p50:.0f} / "
                     f"{k.direction_p95:.0f} / {k.direction_p99:.0f}\t{k.in_range:.3f}")
    lines += ["", "# Merged codes: chosen name"]
    for m in summary.merged:
        lines.append(f"{m.code} {'|'.join(m.names)}: {m.strokes} strokes, {m.chosen}")
    lines += ["", "# 横折折撇 by context: all limbs in range, per limb in range"]
    for row in summary.fold_fold_pie:
        lines.append(f"{row.context}: {row.strokes} strokes, all {row.all_in_range:.3f}, "
                     f"limbs {' '.join(f'{v:.3f}' for v in row.limb_in_range)}")
    lines += ["", "# Labelled component families: chosen name"]
    for g in summary.labelled:
        lines.append(f"{g.code} {g.name} ({g.component}): {g.chars} characters, {g.strokes} strokes, {g.chosen}")
    cl = summary.char_level
    lines += ["", "# Character level",
              f"typed {cl.typed}; strokes with every limb within range {cl.strokes_all_in_range:.4f}; "
              f"characters with every stroke within range {cl.every_stroke_in_range:.4f}; without order-flagged "
              f"characters {cl.every_stroke_in_range_without_order_flags:.4f}; lowest stroke fit per character "
              f"p5 / p25 / p50 {cl.char_fit_min.p5:.3f} / {cl.char_fit_min.p25:.3f} / {cl.char_fit_min.p50:.3f}",
              f"seconds per stroke {summary.seconds_per_stroke * 1e3:.3f} ms"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/glyph_sources"))
    parser.add_argument("--out", type=Path, default=Path("runs/brush/stroke_types"))
    parser.add_argument("--random", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out: Path = args.out
    (out / "overlays").mkdir(parents=True, exist_ok=True)

    source = MakeMeAHanziSource(args.data_root / "makemeahanzi" / "graphics.txt")
    table = StrokeTypeTable(args.data_root / "cnchar" / "stroke-order-jian.json",
                            args.data_root / "cnchar" / "stroke-table.json")
    segmenter = LimbSegmenter()
    check = OrderCheck(segmenter)
    cnchar_chars = set(table.chars())

    glyphs: dict[str, Glyph] = {}
    typed: dict[str, tuple[StrokeType, ...]] = {}
    segs: dict[str, tuple[LimbSegmentation, ...]] = {}
    records: list[StrokeRecord] = []
    mismatch: dict[str, tuple[int, int]] = {}
    segment_s = 0.0
    for char in source.chars():
        glyph = source.glyph(char)
        glyphs[char] = glyph
        types = table.types(char, len(glyph.strokes))
        if types is None:
            count = table.stroke_count(char)
            if count is not None:
                mismatch[char] = (len(glyph.strokes), count)
            continue
        t0 = time.perf_counter()
        char_segs = tuple(segmenter.segment(s.median, t) for s, t in zip(glyph.strokes, types))
        segment_s += time.perf_counter() - t0
        typed[char] = types
        segs[char] = char_segs
        records.extend(record(char, k, t, s) for k, (t, s) in enumerate(zip(types, char_segs)))

    flags: list[OrderFlag] = []
    for char, char_segs in segs.items():
        flagged = check.flagged(char_segs)
        if not flagged:
            continue
        pair = check.transposition(glyphs[char], typed[char], flagged)
        descriptions = tuple(
            f"{char_segs[k].name} first limb {char_segs[k].limbs[0].value} measured "
            f"{char_segs[k].directions_deg[0]:.0f}, range [{LIMB_TEMPLATES[char_segs[k].limbs[0]].low_deg:.0f}, "
            f"{LIMB_TEMPLATES[char_segs[k].limbs[0]].high_deg:.0f}]"
            for k in flagged)
        flags.append(OrderFlag(char=char, strokes=tuple(k + 1 for k in flagged), descriptions=descriptions,
                               transposition=(pair[0] + 1, pair[1] + 1) if pair is not None else None,
                               reversed_medians=check.reversal_clears(glyphs[char], typed[char], flagged)))
    flagged_chars = {f.char for f in flags}

    level1 = CharSets.gb2312_level1()
    in_range_char = {c: all(s.all_in_range() for s in v) for c, v in segs.items()}
    unflagged = [ok for c, ok in in_range_char.items() if c not in flagged_chars]
    summary = Summary(
        sample_spacing_em=SAMPLE_SPACING_EM, min_limb_em=MIN_LIMB_EM,
        coverage=Coverage(
            makemeahanzi_chars=len(glyphs), cnchar_chars=len(cnchar_chars),
            shared=sum(1 for c in glyphs if c in cnchar_chars), typed=len(typed), count_mismatch=mismatch,
            missing=sum(1 for c in glyphs if c not in cnchar_chars), typed_strokes=len(records),
            gb2312_level1_typed=sum(1 for c in level1 if c in typed),
            gb2312_level1_missing="".join(c for c in level1 if c not in typed),
            order_flagged=len(flags),
            order_flagged_transposition=sum(1 for f in flags if f.transposition is not None),
            order_flagged_reversed=sum(1 for f in flags if f.reversed_medians)),
        per_type=type_rows(table, records), per_kind=kind_rows(records), merged=merged_rows(table, records),
        labelled=labelled_rows(table, records),
        char_level=CharLevel(typed=len(typed), strokes_all_in_range=float(np.mean([all(r.in_range) for r in records])),
                             every_stroke_in_range=float(np.mean(list(in_range_char.values()))),
                             every_stroke_in_range_without_order_flags=float(np.mean(unflagged)),
                             char_fit_min=distribution([min(s.fit_score for s in v) for v in segs.values()])),
        fold_fold_pie=fold_fold_pie_rows(records, {c: "".join(t.code for t in v) for c, v in typed.items()}),
        order_margin_deg=ORDER_MARGIN_DEG, order_flags=tuple(flags),
        seconds_per_stroke=segment_s / max(1, len(records)))

    (out / "summary.json").write_text(json.dumps(dataclasses.asdict(summary), ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (out / "tables.txt").write_text(text_tables(summary), encoding="utf-8")
    with (out / "strokes.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")
    with (out / "order_flags.txt").open("w", encoding="utf-8") as f:
        for flag in flags:
            pair = f"transposition {flag.transposition}" if flag.transposition else \
                "reversed medians" if flag.reversed_medians else "neither"
            f.write(f"{flag.char}\t{pair}\t" + "; ".join(f"stroke {k}: {d}"
                                                       for k, d in zip(flag.strokes, flag.descriptions)) + "\n")
    print(text_tables(summary), end="")

    renderer = TypeOverlayRenderer(PANEL_PX, TEXT_PX, args.data_root / "lxgw_wenkai" / "LXGWWenKai-Regular.ttf")
    groups: list[tuple[str, str]] = list(FIXED_GROUPS)
    fixed_chars = set("".join(chars for _, chars in groups) + ORDER_FLAG_CHARS)
    extra_flags = [f.char for f in flags if f.char not in fixed_chars][:EXTRA_FLAGGED]
    groups.append(("order_flags", ORDER_FLAG_CHARS + "".join(extra_flags)))
    worst = sorted((c for c in segs if c not in flagged_chars), key=lambda c: min(s.fit_score for s in segs[c]))
    groups.append(("lowest_fit", "".join(worst[:WORST])))
    out_of_range = sorted((c for c in segs if c not in flagged_chars and not in_range_char[c]),
                          key=lambda c: -sum(not s.all_in_range() for s in segs[c]))
    groups.append(("out_of_range", "".join(out_of_range[:OUT_OF_RANGE])))
    pool = sorted(c for c in segs if c not in fixed_chars)
    groups.append(("random", "".join(random.Random(args.seed).sample(pool, args.random))))
    for group, chars in groups:
        images = []
        for char in chars:
            char_segs = segs.get(char)
            note = " order flag" if char in flagged_chars else ""
            images.append(renderer.render(glyphs[char], char_segs, f"{char} U+{ord(char):04X}{note}"))
        renderer.sheet(images).save(out / "overlays" / f"{group}.png")
        print(f"overlays/{group}.png: {chars}")


if __name__ == "__main__":
    main()
