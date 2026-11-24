"""Stroke-end observation: median extension and entry / exit classification (`StrokeEndAnalyzer`) over glyph sources.

Sections:
- `measure --fonts F1,F2,... --out D [--workers N] [--cache-dir C] [--sample N --seed S]`: every stroke of every
  character of GB2312 level 1 (`CharSets.gb2312_level1`; `--sample` draws N of them with `random.Random(S)`) in every
  font, through `GlyphSourceSet` (registered fonts read from and written to the registration cache `--cache-dir`, so
  missing entries are registered in the worker processes and stored). Characters whose registration fails are
  skipped and listed. Each stroke is analysed with the default `StrokeEndSettings` and with the one-factor variants
  of `SettingsGrid` (end tangent chord, head reach, tail reach). Writes `D/strokes_<font>.npz` (per stroke: character,
  stroke index, whether the glyph's registration is flagged (`GlyphFlags`), the distance of each original median end
  to the stroke's outline; per variant and stroke: extensions, extension statuses, the angle between each end tangent
  and the direction of the median's end segment, head / body / tail half-widths, entry and exit kinds),
  `D/failures_<font>.json` and `D/variants.json`.
- `report --out D`: from the measured files, `D/report.json`, `D/report.txt` (the printed tables) and histograms
  `D/hist/<quantity>.png` (one row per source; default thresholds marked):
  - extension of the head and tail over EXTENDED ends, mm at a 15 cm box and in body half-widths: p50 / p90 / p99 /
    max;
  - extension statuses (`ExtensionStatus`) of heads and tails, over all strokes and over strokes of glyphs with an
    unflagged registration, and the distance of OUTSIDE ends to their outline (mm at 15 cm);
  - the dependence of the extension, the statuses, the class shares and the angle between the end tangent and the
    median's end segment on the end tangent chord length;
  - head / body / tail half-widths (mm at 15 cm) and the head / body and tail / body ratios: percentiles, histograms,
    and the histogram valley around each threshold per source;
  - entry and exit class shares per source, and the HIDDEN / TAPERED shares against the head / tail reach;
  - the kinds per stroke of the characters of `KNOWN_CHARS` in every source.
- `overlays --fonts F1,... --out D [--cache-dir C] [--count N] [--seed S] [--extremes N]`: per source,
  - `D/overlays/<font>_<k>.png`: sheets of `SHEET_COLUMNS` x `SHEET_ROWS` characters, the characters of `KNOWN_CHARS`
    and then random GB2312 level-1 characters (seed S) up to N, the same in every source. Per stroke: the outline
    filled in the stroke's colour, the original median (thin, dark grey), the extended median (stroke colour), the
    added extension segments (black), the head marked by a square (filled: HIDDEN 藏锋, hollow: EXPOSED 露锋), the
    tail by a circle (filled: TAPERED 出锋, hollow: RETURNING 回锋), and an end that was not extended by a cross
    (red: OUTSIDE, magenta: FOLDS_BACK);
  - with `--extremes N` (needs `measure` in D): single-stroke tiles of the N longest EXTENDED ends
    (`<font>_longest.png`, heads and tails by extension in mm), and N random OUTSIDE and FOLDS_BACK ends (seed S;
    `<font>_outside.png`, `<font>_folds_back.png`).

Numbers are observations; nothing is asserted.

Usage (repository root; in a worktree add PYTHONPATH=<worktree>):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/report_stroke_ends.py measure \
      --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc --workers 14 \
      --cache-dir data/generated/ur3/phase5_glyph_cache --out runs/brush/technique_ends
  .venv/bin/python scripts/report_stroke_ends.py report --out runs/brush/technique_ends
  .venv/bin/python scripts/report_stroke_ends.py overlays --fonts makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc \
      --cache-dir data/generated/ur3/phase5_glyph_cache --count 48 --extremes 12 --out runs/brush/technique_ends
"""

import argparse
import dataclasses
import json
import random
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glyph_sources.char_sets import CharSets
from glyph_sources.glyph import Glyph
from glyph_sources.registration_flags import GlyphFlags
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_planning.stroke_ends import (EntryKind, ExitKind, ExtensionStatus, StrokeEndAnalyzer, StrokeEnds,
                                                 StrokeEndSettings)
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
BOX_MM: float = 150.0  # em box size for the reported lengths
CHUNK: int = 40  # characters per worker task
EXTENSION_QUANTILES: tuple[float, ...] = (50, 90, 99)
OUTSIDE_QUANTILES: tuple[float, ...] = (50, 90, 95, 99)
WIDTH_QUANTILES: tuple[float, ...] = (5, 25, 50, 75, 95)
KNOWN_CHARS: str = "永中十人大小心王下千了"
STATUSES: tuple[ExtensionStatus, ...] = tuple(ExtensionStatus)
RATIO_EDGES: np.ndarray = np.round(np.arange(0.0, 2.0001, 0.05), 4)
WIDTH_EDGES_MM: np.ndarray = np.round(np.arange(0.0, 10.0001, 0.25), 4)
EXTENSION_EDGES_MM: np.ndarray = np.round(np.arange(0.0, 10.0001, 0.25), 4)
VALLEY_EDGES: np.ndarray = np.round(np.arange(0.0, 2.0001, 0.025), 4)  # ratio bins of the valley density
VALLEY_SMOOTHING: int = 3  # bins of the moving average applied to the valley density
VALLEY_WINDOW: float = 0.35  # ratio units on each side of a threshold searched for the modes and the valley
SHEET_COLUMNS: int = 4
SHEET_ROWS: int = 3
EXTREME_COLUMNS: int = 6
TILE_PX: int = 360
STROKE_TILE_PX: int = 300
STROKE_TILE_MARGIN: float = 0.03  # em around a stroke in its tile
TITLE_PX: int = 24
LEGEND_PX: int = 22
PALETTE: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (90, 90, 90))
SOURCE_COLOURS: tuple[tuple[int, int, int], ...] = ((60, 60, 60), (214, 39, 40), (31, 119, 180), (44, 160, 44))
CROSS_COLOURS: dict[ExtensionStatus, tuple[int, int, int]] = {
    ExtensionStatus.OUTSIDE: (230, 0, 0), ExtensionStatus.FOLDS_BACK: (200, 0, 200)}
FILL_ALPHA: int = 70
MARKER_PX: int = 5
LEGEND: str = ("square = head (filled: HIDDEN 藏锋, hollow: EXPOSED 露锋); circle = tail (filled: TAPERED 出锋, hollow: "
               "RETURNING 回锋); grey = original median; black = extension; cross = not extended (red: outside, "
               "magenta: folds back)")


@dataclass(frozen=True)
class SettingsVariant:
    name: str
    settings: StrokeEndSettings


class SettingsGrid:
    """The default settings (variant 0) and one-factor variants of the end tangent chord, the head reach and the tail
    reach; every other setting at its default."""
    LAST_SEGMENT_ARC: float = 0.0001  # em, a chord this short has the direction of the median's end segment
    TANGENT_ARCS: tuple[float, ...] = (LAST_SEGMENT_ARC, 0.01, 0.02, 0.03, 0.05)  # em
    HEAD_REACHES: tuple[float, ...] = (1.5, 2.0, 3.0, 4.0)  # body half-widths
    TAIL_REACHES: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)  # body half-widths

    @staticmethod
    def variants() -> tuple[SettingsVariant, ...]:
        default = StrokeEndSettings.default()
        out = [SettingsVariant("default", default)]
        for field, values in (("tangent_arc", SettingsGrid.TANGENT_ARCS), ("head_reach", SettingsGrid.HEAD_REACHES),
                              ("tail_reach", SettingsGrid.TAIL_REACHES)):
            for value in values:
                if getattr(default, field) != value:
                    out.append(SettingsVariant(SettingsGrid.name(field, value),
                                               dataclasses.replace(default, **{field: value})))
        return tuple(out)

    @staticmethod
    def name(field: str, value: float) -> str:
        """The variant name of `field` at `value`: "default" when it is the default value."""
        if getattr(StrokeEndSettings.default(), field) == value:
            return "default"
        return f"{field}={value:g}"


@dataclass(frozen=True)
class MeasureJob:
    font: str
    chars: tuple[str, ...]
    cache_root: Path | None


@dataclass(frozen=True)
class StrokeRecord:
    char: str
    stroke: int
    strokes: int  # strokes of the glyph
    flagged: bool  # the glyph's registration has a `GlyphFlags` flag (False for the template)
    median_length: float  # em, original median
    head_outline_distance: float  # em, distance of the original first median point to the outline
    tail_outline_distance: float  # em, distance of the original last median point to the outline
    head_extension: tuple[float, ...]  # em per variant
    tail_extension: tuple[float, ...]
    head_status: tuple[str, ...]  # `ExtensionStatus` value per variant
    tail_status: tuple[str, ...]
    head_turn: tuple[float, ...]  # degrees per variant, between the head tangent and the median's end segment
    tail_turn: tuple[float, ...]
    head_half_width: tuple[float, ...]  # em per variant
    body_half_width: tuple[float, ...]
    tail_half_width: tuple[float, ...]
    hidden: tuple[bool, ...]  # entry HIDDEN per variant
    tapered: tuple[bool, ...]  # exit TAPERED per variant


@dataclass(frozen=True)
class MeasureResult:
    font: str
    records: tuple[StrokeRecord, ...]
    failed: tuple[str, ...]
    seconds: float


@dataclass(frozen=True)
class FontRecords:
    """The measured strokes of one font, as arrays: (S,) per stroke, (V, S) per variant and stroke."""
    font: str
    chars: np.ndarray
    stroke: np.ndarray
    strokes: np.ndarray
    flagged: np.ndarray
    median_length: np.ndarray
    head_outline_distance: np.ndarray
    tail_outline_distance: np.ndarray
    head_extension: np.ndarray
    tail_extension: np.ndarray
    head_status: np.ndarray
    tail_status: np.ndarray
    head_turn: np.ndarray
    tail_turn: np.ndarray
    head_half_width: np.ndarray
    body_half_width: np.ndarray
    tail_half_width: np.ndarray
    hidden: np.ndarray
    tapered: np.ndarray
    failed: tuple[str, ...]

    PER_STROKE: ClassVar[tuple[str, ...]] = ("chars", "stroke", "strokes", "flagged", "median_length",
                                             "head_outline_distance", "tail_outline_distance")
    PER_VARIANT: ClassVar[tuple[str, ...]] = ("head_extension", "tail_extension", "head_status", "tail_status",
                                              "head_turn", "tail_turn", "head_half_width", "body_half_width",
                                              "tail_half_width", "hidden", "tapered")

    @staticmethod
    def of(font: str, records: list[StrokeRecord], failed: list[str]) -> "FontRecords":
        def per_variant(name: str) -> np.ndarray:
            return np.array([getattr(r, name) for r in records]).T

        return FontRecords(font=font, chars=np.array([r.char for r in records]),
                           stroke=np.array([r.stroke for r in records], dtype=np.int32),
                           strokes=np.array([r.strokes for r in records], dtype=np.int32),
                           flagged=np.array([r.flagged for r in records], dtype=bool),
                           median_length=np.array([r.median_length for r in records]),
                           head_outline_distance=np.array([r.head_outline_distance for r in records]),
                           tail_outline_distance=np.array([r.tail_outline_distance for r in records]),
                           failed=tuple(failed), **{name: per_variant(name) for name in FontRecords.PER_VARIANT})

    def save(self, directory: Path) -> None:
        arrays = {name: getattr(self, name) for name in FontRecords.PER_STROKE + FontRecords.PER_VARIANT}
        np.savez_compressed(directory / f"strokes_{self.font}.npz", **arrays)
        (directory / f"failures_{self.font}.json").write_text(
            json.dumps(dict(font=self.font, failed="".join(self.failed), count=len(self.failed)), ensure_ascii=False,
                       indent=1))

    @staticmethod
    def load(directory: Path, font: str) -> "FontRecords":
        failed = json.loads((directory / f"failures_{font}.json").read_text())["failed"]
        with np.load(directory / f"strokes_{font}.npz") as stored:
            return FontRecords(font=font, failed=tuple(failed), **{k: np.array(stored[k]) for k in stored.files})


class StrokeMeasurer:
    @staticmethod
    def run(job: MeasureJob) -> MeasureResult:
        start = time.perf_counter()
        sources = GlyphSourceSet(GLYPH_ROOT, [job.font], job.cache_root)
        variants = SettingsGrid.variants()
        analyzers = [StrokeEndAnalyzer(v.settings) for v in variants]
        last = [v.name for v in variants].index(SettingsGrid.name("tangent_arc", SettingsGrid.LAST_SEGMENT_ARC))
        records: list[StrokeRecord] = []
        failed: list[str] = []
        for char in job.chars:
            lookup = sources.lookup(job.font, char)
            if lookup.glyph is None:
                failed.append(char)
                continue
            flagged = lookup.report is not None and GlyphFlags.of(lookup.report).flagged()
            for k, stroke in enumerate(lookup.glyph.strokes):
                ends = [a.analyze(stroke) for a in analyzers]
                length = float(np.sum(np.linalg.norm(np.diff(stroke.median, axis=0), axis=1)))
                distance = StrokeProfiler.outline_distance(stroke.median[[0, -1]], stroke.outline)
                records.append(StrokeRecord(
                    char=char, stroke=k, strokes=len(lookup.glyph.strokes), flagged=flagged, median_length=length,
                    head_outline_distance=float(distance[0]), tail_outline_distance=float(distance[1]),
                    head_extension=tuple(e.head_extension for e in ends),
                    tail_extension=tuple(e.tail_extension for e in ends),
                    head_status=tuple(e.head_status.value for e in ends),
                    tail_status=tuple(e.tail_status.value for e in ends),
                    head_turn=tuple(StrokeMeasurer.angle(e.head_tangent, ends[last].head_tangent) for e in ends),
                    tail_turn=tuple(StrokeMeasurer.angle(e.tail_tangent, ends[last].tail_tangent) for e in ends),
                    head_half_width=tuple(e.head_half_width for e in ends),
                    body_half_width=tuple(e.body_half_width for e in ends),
                    tail_half_width=tuple(e.tail_half_width for e in ends),
                    hidden=tuple(e.entry is EntryKind.HIDDEN for e in ends),
                    tapered=tuple(e.exit is ExitKind.TAPERED for e in ends)))
        return MeasureResult(font=job.font, records=tuple(records), failed=tuple(failed),
                             seconds=time.perf_counter() - start)

    @staticmethod
    def angle(a: np.ndarray, b: np.ndarray) -> float:
        """Degrees between the unit vectors a and b."""
        return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))

    @staticmethod
    def measure(fonts: list[str], chars: list[str], cache_root: Path | None, workers: int, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        jobs = [MeasureJob(font, tuple(chars[k:k + CHUNK]), cache_root)
                for font in fonts for k in range(0, len(chars), CHUNK)]
        records: dict[str, list[StrokeRecord]] = {f: [] for f in fonts}
        failed: dict[str, list[str]] = {f: [] for f in fonts}
        busy: dict[str, float] = {f: 0.0 for f in fonts}
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(StrokeMeasurer.run, jobs):
                records[result.font].extend(result.records)
                failed[result.font].extend(result.failed)
                busy[result.font] += result.seconds
        wall = time.perf_counter() - start
        for font in fonts:
            FontRecords.of(font, records[font], failed[font]).save(out)
            print(f"{font}: {len(chars) - len(failed[font])} characters, {len(records[font])} strokes, "
                  f"{len(failed[font])} failed registrations, {busy[font]:.0f} worker s")
        variants = [dict(index=i, name=v.name, settings=dataclasses.asdict(v.settings))
                    for i, v in enumerate(SettingsGrid.variants())]
        (out / "variants.json").write_text(json.dumps(dict(fonts=fonts, characters=len(chars), workers=workers,
                                                           wall_s=round(wall, 1), variants=variants), indent=1))
        print(f"wall {wall:.1f} s, {workers} workers")


@dataclass(frozen=True)
class Percentiles:
    n: int
    values: dict[str, float]  # "p<q>" -> value, plus "max"

    @staticmethod
    def of(values: np.ndarray, quantiles: tuple[float, ...]) -> "Percentiles":
        v = np.asarray(values, dtype=float)
        if len(v) == 0:
            return Percentiles(n=0, values={})
        out = {f"p{q:g}": round(float(np.percentile(v, q)), 3) for q in quantiles}
        out["max"] = round(float(v.max()), 3)
        return Percentiles(n=len(v), values=out)

    @staticmethod
    def text(values: dict[str, float]) -> str:
        return " / ".join(f"{v:.2f}" for v in values.values())


@dataclass(frozen=True)
class Valley:
    """Modes and valley of a ratio density around a threshold. The density is the share of strokes per bin of
    `VALLEY_EDGES`, smoothed by a moving average of `VALLEY_SMOOTHING` bins. The lower mode is its maximum over bin
    centres in [threshold - `VALLEY_WINDOW`, threshold), the upper mode its maximum in [threshold, threshold +
    `VALLEY_WINDOW`], the valley its minimum between the two modes. An upper mode at the first bin above the threshold
    means that the density has no second mode there."""
    threshold: float
    lower_mode: float  # bin centre
    lower_density: float  # share of strokes per bin
    valley: float
    valley_density: float
    upper_mode: float
    upper_density: float

    @staticmethod
    def density(ratios: np.ndarray) -> np.ndarray:
        counts = np.histogram(ratios, bins=VALLEY_EDGES)[0]
        share = counts / max(len(ratios), 1)
        return np.convolve(share, np.ones(VALLEY_SMOOTHING) / VALLEY_SMOOTHING, mode="same")

    @staticmethod
    def of(density: np.ndarray, threshold: float) -> "Valley":
        centres = (VALLEY_EDGES[:-1] + VALLEY_EDGES[1:]) / 2
        below = np.flatnonzero((centres >= threshold - VALLEY_WINDOW) & (centres < threshold))
        above = np.flatnonzero((centres >= threshold) & (centres <= threshold + VALLEY_WINDOW))
        lo = int(below[np.argmax(density[below])])
        hi = int(above[np.argmax(density[above])])
        between = np.arange(lo, hi + 1)
        va = int(between[np.argmin(density[between])])
        return Valley(threshold=threshold, lower_mode=round(float(centres[lo]), 4),
                      lower_density=round(float(density[lo]), 5), valley=round(float(centres[va]), 4),
                      valley_density=round(float(density[va]), 5), upper_mode=round(float(centres[hi]), 4),
                      upper_density=round(float(density[hi]), 5))


class HistogramFigure:
    """Histograms of one quantity, one row per source, on shared bins, with vertical marks."""
    WIDTH: int = 900
    ROW: int = 130
    MARGIN: int = 60

    def __init__(self) -> None:
        self.font = ImageFont.truetype(str(LABEL_FONT), 13, index=2)

    def draw(self, title: str, unit: str, rows: list[tuple[str, np.ndarray]], edges: np.ndarray,
             marks: list[float]) -> Image.Image:
        w, m = HistogramFigure.WIDTH, HistogramFigure.MARGIN
        image = Image.new("RGB", (w, 30 + len(rows) * HistogramFigure.ROW + 30), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((8, 6), title + "  (values beyond the axis are counted in the end bins)", fill=(0, 0, 0),
                  font=self.font)
        x0, x1 = m, w - 20
        span = float(edges[-1] - edges[0])

        def x_of(v: float) -> float:
            return x0 + (x1 - x0) * (v - edges[0]) / span

        for r, (label, values) in enumerate(rows):
            top = 30 + r * HistogramFigure.ROW
            bottom = top + HistogramFigure.ROW - 22
            counts, _ = np.histogram(np.clip(values, edges[0], edges[-1] - 1e-9), bins=edges)
            peak = max(int(counts.max()), 1)
            colour = SOURCE_COLOURS[r % len(SOURCE_COLOURS)]
            for k, c in enumerate(counts):
                height = (bottom - top - 16) * c / peak
                draw.rectangle((x_of(edges[k]) + 1, bottom - height, x_of(edges[k + 1]) - 1, bottom), fill=colour)
            draw.line((x0, bottom, x1, bottom), fill=(0, 0, 0))
            for mark in marks:
                draw.line((x_of(mark), top + 14, x_of(mark), bottom), fill=(0, 0, 0), width=1)
                draw.text((x_of(mark) + 3, top + 14), f"{mark:g}", fill=(0, 0, 0), font=self.font)
            draw.text((x0, top), f"{label}  n {len(values)}  p50 {np.median(values):.2f}  peak bin {peak}",
                      fill=colour, font=self.font)
        axis_y = 30 + len(rows) * HistogramFigure.ROW - 20
        step = max(1, (len(edges) - 1) // 10)
        for k in range(0, len(edges), step):
            draw.text((x_of(edges[k]) - 8, axis_y + 4), f"{edges[k]:g}", fill=(0, 0, 0), font=self.font)
        draw.text((x1 - 60, axis_y + 16), unit, fill=(0, 0, 0), font=self.font)
        return image


class EndReport:
    def __init__(self, out: Path) -> None:
        meta = json.loads((out / "variants.json").read_text())
        self.out = out
        self.fonts: list[str] = meta["fonts"]
        self.variants: list[dict] = meta["variants"]
        self.meta = meta
        self.records = {f: FontRecords.load(out, f) for f in self.fonts}
        self.default = StrokeEndSettings.default()

    def variant(self, field: str, value: float) -> int:
        name = SettingsGrid.name(field, value)
        return next(v["index"] for v in self.variants if v["name"] == name)

    @staticmethod
    def extension(records: FontRecords, v: int) -> dict:
        out = {}
        body = records.body_half_width[v]
        for end in ("head", "tail"):
            extended = getattr(records, f"{end}_status")[v] == ExtensionStatus.EXTENDED.value
            length = getattr(records, f"{end}_extension")[v]
            out[end] = dict(extended=int(extended.sum()),
                            mm=Percentiles.of(length[extended] * BOX_MM, EXTENSION_QUANTILES).values,
                            body_half_widths=Percentiles.of(length[extended] / body[extended],
                                                            EXTENSION_QUANTILES).values,
                            turn_degrees=Percentiles.of(getattr(records, f"{end}_turn")[v],
                                                        EXTENSION_QUANTILES).values)
        return out

    @staticmethod
    def statuses(records: FontRecords, v: int, mask: np.ndarray) -> dict:
        out = {}
        for end in ("head", "tail"):
            status = getattr(records, f"{end}_status")[v][mask]
            out[end] = {s.value: dict(count=int((status == s.value).sum()),
                                      share=round(float((status == s.value).mean()), 5)) for s in STATUSES}
        return out

    @staticmethod
    def outside_distance(records: FontRecords) -> dict:
        """Distance of OUTSIDE ends (default settings) to their outline, mm at the box size."""
        out = {}
        for end in ("head", "tail"):
            outside = getattr(records, f"{end}_status")[0] == ExtensionStatus.OUTSIDE.value
            distance = getattr(records, f"{end}_outline_distance")[outside] * BOX_MM
            out[end] = dict(mm=Percentiles.of(distance, OUTSIDE_QUANTILES).values,
                            within_0_3_mm=round(float((distance < 0.3).mean()), 4) if len(distance) else None)
        return out

    @staticmethod
    def classes(records: FontRecords, v: int) -> dict:
        hidden = records.hidden[v]
        tapered = records.tapered[v]
        return dict(strokes=int(len(hidden)), hidden=round(float(hidden.mean()), 4),
                    tapered=round(float(tapered.mean()), 4),
                    exposed_returning=round(float((~hidden & ~tapered).mean()), 4),
                    exposed_tapered=round(float((~hidden & tapered).mean()), 4),
                    hidden_returning=round(float((hidden & ~tapered).mean()), 4),
                    hidden_tapered=round(float((hidden & tapered).mean()), 4))

    def widths(self, records: FontRecords, v: int) -> dict:
        body = records.body_half_width[v]
        head_ratio = records.head_half_width[v] / body
        tail_ratio = records.tail_half_width[v] / body
        return dict(
            body_mm=Percentiles.of(body * BOX_MM, WIDTH_QUANTILES).values,
            head_mm=Percentiles.of(records.head_half_width[v] * BOX_MM, WIDTH_QUANTILES).values,
            tail_mm=Percentiles.of(records.tail_half_width[v] * BOX_MM, WIDTH_QUANTILES).values,
            head_ratio=Percentiles.of(head_ratio, WIDTH_QUANTILES).values,
            tail_ratio=Percentiles.of(tail_ratio, WIDTH_QUANTILES).values,
            head_ratio_counts=np.histogram(head_ratio, bins=RATIO_EDGES)[0].tolist(),
            tail_ratio_counts=np.histogram(tail_ratio, bins=RATIO_EDGES)[0].tolist(),
            ratio_edges=RATIO_EDGES.tolist(),
            head_valley=dataclasses.asdict(Valley.of(Valley.density(head_ratio), self.default.hidden_ratio)),
            tail_valley=dataclasses.asdict(Valley.of(Valley.density(tail_ratio), self.default.tapered_ratio)))

    def pooled_valleys(self) -> dict:
        """Valleys of the mean of the four sources' densities (each source weighted equally)."""
        out = {}
        for end, threshold in (("head", self.default.hidden_ratio), ("tail", self.default.tapered_ratio)):
            densities = [Valley.density(getattr(r, f"{end}_half_width")[0] / r.body_half_width[0])
                         for r in self.records.values()]
            out[end] = dataclasses.asdict(Valley.of(np.mean(densities, axis=0), threshold))
        return out

    def known(self) -> dict:
        out: dict[str, list[dict]] = {}
        for char in KNOWN_CHARS:
            rows = []
            for font in self.fonts:
                r = self.records[font]
                index = np.flatnonzero(r.chars == char)
                kinds = []
                for i in index[np.argsort(r.stroke[index])]:
                    kinds.append(dict(
                        stroke=int(r.stroke[i]), entry="hidden" if r.hidden[0, i] else "exposed",
                        exit="tapered" if r.tapered[0, i] else "returning",
                        head_ratio=round(float(r.head_half_width[0, i] / r.body_half_width[0, i]), 2),
                        tail_ratio=round(float(r.tail_half_width[0, i] / r.body_half_width[0, i]), 2),
                        head_status=str(r.head_status[0, i]), tail_status=str(r.tail_status[0, i])))
                rows.append(dict(font=font, strokes=kinds, failed=char in r.failed))
            out[char] = rows
        return out

    def histograms(self) -> list[str]:
        figure = HistogramFigure()
        directory = self.out / "hist"
        directory.mkdir(exist_ok=True)
        d = self.default

        def extended(r: FontRecords, end: str) -> np.ndarray:
            return getattr(r, f"{end}_status")[0] == ExtensionStatus.EXTENDED.value

        specs: tuple[tuple[str, str, str, np.ndarray, list[float], Callable[[FontRecords], np.ndarray]], ...] = (
            ("head_ratio", "head / body half-width (default settings)", "ratio", RATIO_EDGES, [d.hidden_ratio],
             lambda r: r.head_half_width[0] / r.body_half_width[0]),
            ("tail_ratio", "tail / body half-width (default settings)", "ratio", RATIO_EDGES, [d.tapered_ratio],
             lambda r: r.tail_half_width[0] / r.body_half_width[0]),
            ("body_mm", "body half-width, mm at a 15 cm box", "mm", WIDTH_EDGES_MM, [],
             lambda r: r.body_half_width[0] * BOX_MM),
            ("head_mm", "head half-width, mm at a 15 cm box", "mm", WIDTH_EDGES_MM, [],
             lambda r: r.head_half_width[0] * BOX_MM),
            ("tail_mm", "tail half-width, mm at a 15 cm box", "mm", WIDTH_EDGES_MM, [],
             lambda r: r.tail_half_width[0] * BOX_MM),
            ("head_extension_mm", "head extension of EXTENDED heads, mm at a 15 cm box", "mm", EXTENSION_EDGES_MM,
             [], lambda r: r.head_extension[0][extended(r, "head")] * BOX_MM),
            ("tail_extension_mm", "tail extension of EXTENDED tails, mm at a 15 cm box", "mm", EXTENSION_EDGES_MM,
             [], lambda r: r.tail_extension[0][extended(r, "tail")] * BOX_MM),
        )
        written = []
        for name, title, unit, edges, marks, quantity in specs:
            rows = [(font, quantity(self.records[font])) for font in self.fonts]
            path = directory / f"{name}.png"
            figure.draw(title, unit, rows, edges, marks).save(path)
            written.append(str(path.relative_to(self.out)))
        for end, reaches, mark in (("head", SettingsGrid.HEAD_REACHES, d.hidden_ratio),
                                   ("tail", SettingsGrid.TAIL_REACHES, d.tapered_ratio)):
            for reach in reaches:
                v = self.variant(f"{end}_reach", reach)
                rows = [(font, getattr(self.records[font], f"{end}_half_width")[v]
                         / self.records[font].body_half_width[v]) for font in self.fonts]
                path = directory / f"{end}_ratio_reach_{reach:g}.png"
                figure.draw(f"{end} / body half-width, {end} reach {reach:g} body half-widths", "ratio", rows,
                            RATIO_EDGES, [mark]).save(path)
                written.append(str(path.relative_to(self.out)))
        return written

    def build(self) -> dict:
        report: dict = dict(settings=dataclasses.asdict(self.default), box_mm=BOX_MM, run=self.meta, per_font={})
        for font in self.fonts:
            r = self.records[font]
            everything = np.ones(len(r.chars), dtype=bool)
            report["per_font"][font] = dict(
                characters=int(len(np.unique(r.chars))), failed_registrations=len(r.failed),
                failed_chars="".join(r.failed), strokes=int(len(r.chars)),
                flagged_characters=int(len(np.unique(r.chars[r.flagged]))), flagged_strokes=int(r.flagged.sum()),
                extension=EndReport.extension(r, 0), statuses=EndReport.statuses(r, 0, everything),
                statuses_unflagged=EndReport.statuses(r, 0, ~r.flagged),
                outside_distance=EndReport.outside_distance(r), widths=self.widths(r, 0),
                classes=EndReport.classes(r, 0),
                variants={v["name"]: dict(extension=EndReport.extension(r, v["index"]),
                                          statuses=EndReport.statuses(r, v["index"], everything),
                                          classes=EndReport.classes(r, v["index"])) for v in self.variants})
        report["pooled_valleys"] = self.pooled_valleys()
        report["known"] = self.known()
        report["histograms"] = self.histograms()
        return report

    def print_tables(self, report: dict) -> list[str]:
        lines: list[str] = []
        fonts = self.fonts
        per = report["per_font"]
        lines.append("Extension of EXTENDED ends (default settings): p50 / p90 / p99 / max, mm at a 15 cm box and in "
                     "body half-widths b")
        lines.append("| Source | Characters | Failed | Strokes | Head mm | Head b | Tail mm | Tail b |")
        for f in fonts:
            e = per[f]["extension"]
            lines.append(f"| {f} | {per[f]['characters']} | {per[f]['failed_registrations']} | {per[f]['strokes']} | "
                         f"{Percentiles.text(e['head']['mm'])} | {Percentiles.text(e['head']['body_half_widths'])} | "
                         f"{Percentiles.text(e['tail']['mm'])} | {Percentiles.text(e['tail']['body_half_widths'])} |")
        lines.append("")
        lines.append("Extension statuses (default settings): share of ends (count); all strokes, then strokes of "
                     "glyphs with an unflagged registration")
        lines.append("| Source | Strokes | End | " + " | ".join(s.value for s in STATUSES) + " |")
        for f in fonts:
            unflagged = per[f]["strokes"] - per[f]["flagged_strokes"]
            for label, key, n in (("all", "statuses", per[f]["strokes"]),
                                  ("unflagged", "statuses_unflagged", unflagged)):
                for end in ("head", "tail"):
                    s = per[f][key][end]
                    cells = [f"{s[x.value]['share']:.2%} ({s[x.value]['count']})" for x in STATUSES]
                    lines.append(f"| {f} {label} | {n} | {end} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Distance of OUTSIDE ends to their outline (default settings), mm at a 15 cm box: "
                     "p50 / p90 / p95 / p99 / max, and the share within 0.3 mm")
        lines.append("| Source | Head | Head within 0.3 mm | Tail | Tail within 0.3 mm |")
        for f in fonts:
            o = per[f]["outside_distance"]
            lines.append(f"| {f} | {Percentiles.text(o['head']['mm'])} | {o['head']['within_0_3_mm']} | "
                         f"{Percentiles.text(o['tail']['mm'])} | {o['tail']['within_0_3_mm']} |")
        lines.append("")
        lines.append("End tangent chord length: extension p50 / p90 / p99 mm of EXTENDED ends (head; tail), angle "
                     "p50 / p90 / p99 in degrees between the end tangent and the median's end segment (all ends), "
                     "OUTSIDE and FOLDS_BACK counts (head / tail), HIDDEN and TAPERED shares")
        lines.append("| Source | Chord em | Head mm | Tail mm | Head angle | Tail angle | OUTSIDE | FOLDS_BACK | "
                     "HIDDEN | TAPERED |")
        for f in fonts:
            for arc in sorted(SettingsGrid.TANGENT_ARCS):
                v = per[f]["variants"][SettingsGrid.name("tangent_arc", arc)]
                h, t = v["extension"]["head"], v["extension"]["tail"]
                head_mm = " / ".join(f"{h['mm'][k]:.2f}" for k in ("p50", "p90", "p99"))
                tail_mm = " / ".join(f"{t['mm'][k]:.2f}" for k in ("p50", "p90", "p99"))
                st = v["statuses"]
                outside = f"{st['head']['outside']['count']} / {st['tail']['outside']['count']}"
                folds = f"{st['head']['folds_back']['count']} / {st['tail']['folds_back']['count']}"
                head_turn = " / ".join(f"{h['turn_degrees'][k]:.1f}" for k in ("p50", "p90", "p99"))
                tail_turn = " / ".join(f"{t['turn_degrees'][k]:.1f}" for k in ("p50", "p90", "p99"))
                lines.append(f"| {f} | {arc:g} | {head_mm} | {tail_mm} | {head_turn} | {tail_turn} | {outside} | "
                             f"{folds} | {v['classes']['hidden']:.3f} | {v['classes']['tapered']:.3f} |")
        lines.append("")
        lines.append("Half-widths (default settings), mm at a 15 cm box, p5 / p25 / p50 / p75 / p95 / max; ratios")
        lines.append("| Source | Body | Head | Tail | Head / body | Tail / body |")
        for f in fonts:
            w = per[f]["widths"]
            cells = [Percentiles.text(w[k]) for k in ("body_mm", "head_mm", "tail_mm", "head_ratio", "tail_ratio")]
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Modes and valley of the ratio density around each threshold (default settings; bins of 0.025, "
                     "3-bin moving average; bin centres, share of strokes per bin in brackets); pooled = mean of the "
                     "sources' densities")
        lines.append("| Source | Ratio | Threshold | Lower mode | Valley | Upper mode |")
        rows = [(f, per[f]["widths"]["head_valley"], per[f]["widths"]["tail_valley"]) for f in fonts]
        rows.append(("pooled", report["pooled_valleys"]["head"], report["pooled_valleys"]["tail"]))
        for f, head, tail in rows:
            for va, label in ((head, "head / body"), (tail, "tail / body")):
                lines.append(f"| {f} | {label} | {va['threshold']:g} | {va['lower_mode']:.3f} "
                             f"({va['lower_density']:.2%}) | {va['valley']:.3f} ({va['valley_density']:.2%}) | "
                             f"{va['upper_mode']:.3f} ({va['upper_density']:.2%}) |")
        lines.append("")
        lines.append("Class shares per source (default settings)")
        lines.append("| Source | HIDDEN | TAPERED | EXPOSED+RETURNING | EXPOSED+TAPERED | HIDDEN+RETURNING | "
                     "HIDDEN+TAPERED |")
        for f in fonts:
            c = per[f]["classes"]
            lines.append(f"| {f} | {c['hidden']:.3f} | {c['tapered']:.3f} | {c['exposed_returning']:.3f} | "
                         f"{c['exposed_tapered']:.3f} | {c['hidden_returning']:.3f} | {c['hidden_tapered']:.3f} |")
        lines.append("")
        lines.append("Class shares against the reach at the default thresholds (body half-widths): HIDDEN share per "
                     "head reach; TAPERED share per tail reach")
        lines.append("| Source | " + " | ".join(f"head {r:g}" for r in SettingsGrid.HEAD_REACHES) + " | "
                     + " | ".join(f"tail {r:g}" for r in SettingsGrid.TAIL_REACHES) + " |")
        for f in fonts:
            cells = [f"{per[f]['variants'][SettingsGrid.name('head_reach', r)]['classes']['hidden']:.3f}"
                     for r in SettingsGrid.HEAD_REACHES]
            cells += [f"{per[f]['variants'][SettingsGrid.name('tail_reach', r)]['classes']['tapered']:.3f}"
                      for r in SettingsGrid.TAIL_REACHES]
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Known characters, default settings: entry / exit per stroke (H hidden, E exposed; T tapered, "
                     "R returning), head ratio : tail ratio")
        lines.append("| Character | Stroke | " + " | ".join(fonts) + " | HIDDEN share | TAPERED share |")
        for char, rows in report["known"].items():
            count = max(len(row["strokes"]) for row in rows)
            for k in range(count):
                cells, hidden, tapered, seen = [], 0, 0, 0
                for row in rows:
                    match = [s for s in row["strokes"] if s["stroke"] == k]
                    if row["failed"] or not match:
                        cells.append("failed" if row["failed"] else "-")
                        continue
                    s = match[0]
                    seen += 1
                    hidden += s["entry"] == "hidden"
                    tapered += s["exit"] == "tapered"
                    cells.append(f"{s['entry'][0].upper()}{s['exit'][0].upper()} "
                                 f"{s['head_ratio']:.2f}:{s['tail_ratio']:.2f}")
                lines.append(f"| {char} | {k + 1} | " + " | ".join(cells) +
                             f" | {hidden}/{seen} | {tapered}/{seen} |")
        return lines


@dataclass(frozen=True)
class EmFrame:
    """Pixel mapping of em coordinates: px = (em - origin) * scale."""
    origin: np.ndarray  # (2,) em
    scale: float  # px per em

    def px(self, em: np.ndarray) -> list[tuple[float, float]]:
        p = (np.asarray(em, dtype=float) - self.origin) * self.scale
        return [(float(x), float(y)) for x, y in p]


class EndOverlayRenderer:
    def __init__(self, analyzer: StrokeEndAnalyzer) -> None:
        self.analyzer = analyzer
        self.label = ImageFont.truetype(str(LABEL_FONT), 16, index=2)
        self.small = ImageFont.truetype(str(LABEL_FONT), 13, index=2)

    def tile(self, glyph: Glyph | None, title: str) -> Image.Image:
        """The whole character in the em box: every stroke filled, its medians and end markers."""
        n = TILE_PX
        base = Image.new("RGB", (n, n + TITLE_PX), (255, 255, 255))
        ImageDraw.Draw(base).text((4, 2), title, fill=(0, 0, 0), font=self.label)
        if glyph is None:
            ImageDraw.Draw(base).text((n // 4, n // 2), "registration failed", fill=(200, 0, 0), font=self.label)
            return base
        frame = EmFrame(origin=np.zeros(2), scale=float(n))
        ends = [self.analyzer.analyze(stroke) for stroke in glyph.strokes]
        body = Image.new("RGBA", (n, n), (255, 255, 255, 255))
        for k, stroke in enumerate(glyph.strokes):
            layer = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            ImageDraw.Draw(layer).polygon(frame.px(stroke.outline), fill=PALETTE[k % len(PALETTE)] + (FILL_ALPHA,))
            body = Image.alpha_composite(body, layer)
        draw = ImageDraw.Draw(body)
        draw.rectangle((0, 0, n - 1, n - 1), outline=(200, 200, 200, 255))
        for k, (stroke, e) in enumerate(zip(glyph.strokes, ends)):
            self._stroke(draw, frame, stroke.outline, stroke.median, e, PALETTE[k % len(PALETTE)])
        for k, (stroke, e) in enumerate(zip(glyph.strokes, ends)):
            self._markers(draw, frame, stroke.median, e, PALETTE[k % len(PALETTE)])
        base.paste(body.convert("RGB"), (0, TITLE_PX))
        return base

    def stroke_tile(self, glyph: Glyph, k: int, title: str) -> Image.Image:
        """One stroke of a character, zoomed to the stroke; the other strokes' outlines in light grey."""
        n = STROKE_TILE_PX
        stroke = glyph.strokes[k]
        e = self.analyzer.analyze(stroke)
        points = np.concatenate([stroke.outline, e.median])
        low = points.min(axis=0) - STROKE_TILE_MARGIN
        span = float((points.max(axis=0) + STROKE_TILE_MARGIN - low).max())
        frame = EmFrame(origin=low, scale=n / span)
        image = Image.new("RGBA", (n, n), (255, 255, 255, 255))
        draw = ImageDraw.Draw(image)
        for j, other in enumerate(glyph.strokes):
            if j != k:
                ring = frame.px(other.outline)
                draw.line(ring + ring[:1], fill=(210, 210, 210, 255), width=1)
        colour = PALETTE[0]
        layer = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(frame.px(stroke.outline), fill=colour + (FILL_ALPHA,))
        image = Image.alpha_composite(image, layer)
        draw = ImageDraw.Draw(image)
        self._stroke(draw, frame, stroke.outline, stroke.median, e, colour)
        self._markers(draw, frame, stroke.median, e, colour)
        out = Image.new("RGB", (n, n + TITLE_PX), (255, 255, 255))
        out.paste(image.convert("RGB"), (0, 0))
        ImageDraw.Draw(out).text((3, n + 2), title, fill=(0, 0, 0), font=self.small)
        return out

    def _stroke(self, draw: ImageDraw.ImageDraw, frame: EmFrame, outline: np.ndarray, median: np.ndarray,
                e: StrokeEnds, colour: tuple[int, int, int]) -> None:
        ring = frame.px(outline)
        draw.line(ring + ring[:1], fill=colour + (160,), width=1)
        draw.line(frame.px(e.median), fill=tuple(int(c * 0.75) for c in colour) + (255,), width=2)
        draw.line(frame.px(median), fill=(60, 60, 60, 255), width=1)
        if e.head_status is ExtensionStatus.EXTENDED:
            draw.line(frame.px(np.stack([e.median[0], median[0]])), fill=(0, 0, 0, 255), width=3)
        if e.tail_status is ExtensionStatus.EXTENDED:
            draw.line(frame.px(np.stack([median[-1], e.median[-1]])), fill=(0, 0, 0, 255), width=3)

    def _markers(self, draw: ImageDraw.ImageDraw, frame: EmFrame, median: np.ndarray, e: StrokeEnds,
                 colour: tuple[int, int, int]) -> None:
        r = MARKER_PX
        dark = tuple(int(c * 0.6) for c in colour) + (255,)
        (hx, hy), (tx, ty) = frame.px(e.median[[0, -1]])
        head_fill = dark if e.entry is EntryKind.HIDDEN else (255, 255, 255, 255)
        draw.rectangle((hx - r, hy - r, hx + r, hy + r), fill=head_fill, outline=(0, 0, 0, 255), width=1)
        tail_fill = dark if e.exit is ExitKind.TAPERED else (255, 255, 255, 255)
        draw.ellipse((tx - r, ty - r, tx + r, ty + r), fill=tail_fill, outline=(0, 0, 0, 255), width=1)
        for status, point in ((e.head_status, median[0]), (e.tail_status, median[-1])):
            if status in CROSS_COLOURS:
                (x, y), = frame.px(point[None])
                cross = CROSS_COLOURS[status] + (255,)
                draw.line((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill=cross, width=2)
                draw.line((x - r - 2, y + r + 2, x + r + 2, y - r - 2), fill=cross, width=2)

    def sheet(self, tiles: list[Image.Image], title: str, columns: int) -> Image.Image:
        tile_w, tile_h = tiles[0].size
        rows = (len(tiles) + columns - 1) // columns
        width = max(columns * tile_w + (columns + 1) * 4, 1400)
        height = TITLE_PX + LEGEND_PX + rows * (tile_h + 4) + 4
        image = Image.new("RGB", (width, height), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        draw.text((6, 2), title, fill=(0, 0, 0), font=self.label)
        draw.text((6, TITLE_PX), LEGEND, fill=(0, 0, 0), font=self.small)
        for k, tile in enumerate(tiles):
            row, column = divmod(k, columns)
            image.paste(tile, (4 + column * (tile_w + 4), TITLE_PX + LEGEND_PX + 4 + row * (tile_h + 4)))
        return image


class OverlaySheets:
    def __init__(self, fonts: list[str], cache_root: Path | None, out: Path) -> None:
        self.fonts = fonts
        self.sources = GlyphSourceSet(GLYPH_ROOT, fonts, cache_root)
        self.renderer = EndOverlayRenderer(StrokeEndAnalyzer(StrokeEndSettings.default()))
        self.directory = out / "overlays"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.out = out

    @staticmethod
    def chars(count: int, seed: int) -> list[str]:
        chars = list(KNOWN_CHARS)
        pool = [c for c in CharSets.gb2312_level1() if c not in chars]
        chars.extend(random.Random(seed).sample(pool, max(0, count - len(chars))))
        return chars

    def characters(self, chars: list[str]) -> list[str]:
        per_sheet = SHEET_COLUMNS * SHEET_ROWS
        written = []
        for font in self.fonts:
            for k in range(0, len(chars), per_sheet):
                tiles = [self.renderer.tile(self.sources.lookup(font, c).glyph, f"{c} U+{ord(c):04X}")
                         for c in chars[k:k + per_sheet]]
                path = self.directory / f"{font}_{k // per_sheet}.png"
                self.renderer.sheet(tiles, f"{font}: characters {k + 1}-{k + len(tiles)}", SHEET_COLUMNS).save(path)
                written.append(str(path))
        return written

    def extremes(self, count: int, seed: int) -> list[str]:
        written = []
        rng = np.random.default_rng(seed)
        for font in self.fonts:
            r = FontRecords.load(self.out, font)
            picks: dict[str, list[tuple[int, str]]] = {"longest": [], "outside": [], "folds_back": []}
            for end in ("head", "tail"):
                status = getattr(r, f"{end}_status")[0]
                length = np.where(status == ExtensionStatus.EXTENDED.value, getattr(r, f"{end}_extension")[0], -1.0)
                picks["longest"] += [(int(i), end) for i in np.argsort(-length)[:count // 2]]
                for name in ("outside", "folds_back"):
                    picks[name] += [(int(i), end) for i in np.flatnonzero(status == name)]
            for name, items in picks.items():
                if name != "longest" and len(items) > count:
                    items = [items[i] for i in sorted(rng.choice(len(items), count, replace=False))]
                if not items:
                    continue
                tiles = []
                for i, end in items:
                    glyph = self.sources.glyph(font, str(r.chars[i]))
                    k = int(r.stroke[i])
                    e = self.renderer.analyzer.analyze(glyph.strokes[k])
                    length = e.head_extension if end == "head" else e.tail_extension
                    status = e.head_status if end == "head" else e.tail_status
                    tiles.append(self.renderer.stroke_tile(
                        glyph, k, f"{r.chars[i]} stroke {k + 1} {end}: {status.value}, {length * BOX_MM:.1f} mm "
                                  f"= {length / e.body_half_width:.1f} b; {e.entry.value}, {e.exit.value}"))
                path = self.directory / f"{font}_{name}.png"
                self.renderer.sheet(tiles, f"{font}: {name} ends ({len(tiles)})", EXTREME_COLUMNS).save(path)
                written.append(str(path))
        return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="section", required=True)
    measure = sub.add_parser("measure")
    measure.add_argument("--fonts", required=True)
    measure.add_argument("--out", type=Path, required=True)
    measure.add_argument("--workers", type=int, default=12)
    measure.add_argument("--cache-dir", type=Path, default=None)
    measure.add_argument("--sample", type=int, default=0, help="0: every GB2312 level-1 character")
    measure.add_argument("--seed", type=int, default=0)
    report = sub.add_parser("report")
    report.add_argument("--out", type=Path, required=True)
    overlays = sub.add_parser("overlays")
    overlays.add_argument("--fonts", required=True)
    overlays.add_argument("--out", type=Path, required=True)
    overlays.add_argument("--cache-dir", type=Path, default=None)
    overlays.add_argument("--count", type=int, default=48)
    overlays.add_argument("--seed", type=int, default=0)
    overlays.add_argument("--extremes", type=int, default=0, help="0: no extreme-case sheets")
    args = parser.parse_args()
    if args.section == "measure":
        chars = CharSets.gb2312_level1()
        if args.sample:
            chars = random.Random(args.seed).sample(chars, args.sample)
        StrokeMeasurer.measure(args.fonts.split(","), chars, args.cache_dir, args.workers, args.out)
    elif args.section == "report":
        end_report = EndReport(args.out)
        built = end_report.build()
        (args.out / "report.json").write_text(json.dumps(built, ensure_ascii=False, indent=1))
        lines = end_report.print_tables(built)
        (args.out / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    else:
        sheets = OverlaySheets(args.fonts.split(","), args.cache_dir, args.out)
        written = sheets.characters(OverlaySheets.chars(args.count, args.seed))
        if args.extremes:
            written += sheets.extremes(args.extremes, args.seed)
        print("\n".join(written))


if __name__ == "__main__":
    main()
