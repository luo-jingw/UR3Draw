"""Profiles the glyph sources: coverage, licenses, registration quality, overlays and throughput.

Usage:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=<repository> .venv/bin/python scripts/profile_glyph_sources.py
      [--data-root data/glyph_sources] [--out runs/phase2_glyphs] [--sample 300] [--workers 7] [--seed 0]
      [--fixed 永你好世界]
One BLAS thread per worker process: the registration's matrix products are small.

Writes into --out:
  coverage.json       per source: characters, CJK unified ideographs (U+4E00-U+9FFF), and the intersections with
                      Make Me a Hanzi and GB2312 level 1;
  licenses.json       per source: SPDX id, license file, its SHA-256 and first line, and the data file's SHA-256;
  sample.txt          the registered characters: the fixed set, then a seeded random sample of GB2312 level 1
                      characters covered by the template and every font;
  reports_<font>.jsonl one `RegistrationReport` per character;
  summary.json        per font: quality distributions, flag counts, throughput;
  flags_<font>.txt    characters with a failed registration or a quality flag, with the reasons;
  overlays/<font>_fixed.png, overlays/<font>_flagged.png   `GlyphOverlayRenderer` sheets.

Quality flags are observations, not pass/fail checks; their thresholds are the constants below.
"""

import argparse
import dataclasses
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glyph_sources import (CharSets, FontCatalog, GlyphOverlayRenderer, MakeMeAHanziSource, RegisteredFontSource,
                           RegistrationConfig, RegistrationReport, SourceSpec, StrokeQuality, StrokeRegistrar)

CHUNK: int = 15                         # characters per worker task
PANEL_PX: int = 240
FLAGGED_OVERLAYS: int = 8
ASSIGNED_MIN: float = 0.97              # flag: share of the font ink assigned to a stroke below this
SHARE_RATIO_RANGE: tuple[float, float] = (0.5, 2.0)   # flag: a stroke's share ratio outside this range
MEDIAN_INSIDE_MIN: float = 0.9          # flag: a stroke's median samples inside its outline below this share
FOLD_DET_MIN: float = 0.05              # flag: smallest relative Jacobian determinant below this (fold or collapse)


@dataclass(frozen=True)
class ChunkJob:
    data_root: Path
    font: str
    chars: tuple[str, ...]


@dataclass(frozen=True)
class GlyphFlags:
    char: str
    failure: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CoverageRow:
    source: str
    chars: int
    cjk_unified: int
    and_makemeahanzi: int
    and_gb2312_level1: int
    and_makemeahanzi_and_gb2312_level1: int


@dataclass(frozen=True)
class LicenseRow:
    source: str
    family: str
    style: str
    license: str
    license_file: str
    license_sha256: str
    license_first_line: str
    data_file: str
    data_sha256: str


@dataclass(frozen=True)
class Distribution:
    n: int
    mean: float
    min: float
    p5: float
    p50: float
    p95: float
    max: float


@dataclass(frozen=True)
class FlagCounts:                       # glyphs with at least one flag of each kind
    ink_assigned: int
    fold: int
    share_ratio: int
    median_inside: int


@dataclass(frozen=True)
class FontSummary:
    glyphs: int
    failed: int
    flagged: int
    stroke_count_agreement: float
    strokes: int
    ink_assigned_share: Distribution
    outline_outside_ink_share: Distribution
    iou_global: Distribution
    iou_deformed: Distribution
    min_jacobian_det: Distribution
    max_snap_em: Distribution
    stroke_area_ratio: Distribution
    stroke_share_ratio: Distribution
    stroke_share_ratio_in_range: float
    stroke_median_inside: Distribution
    stroke_median_inside_all: float
    stroke_median_inside_below_min: float
    strokes_with_fragments: float       # share of strokes whose region had pixels outside its largest component
    merged_fragment_px: Distribution    # per glyph, ink pixels joined to strokes by the fragment merge
    glyphs_with_flag: FlagCounts
    seconds_per_glyph_one_process: Distribution
    glyphs_per_s_one_process: float
    pool_workers: int
    pool_wall_s: float
    glyphs_per_s_pool: float


def register_chunk(job: ChunkJob) -> list[RegistrationReport]:
    catalog = FontCatalog(job.data_root)
    template = MakeMeAHanziSource(catalog.path(catalog.template()))
    source = RegisteredFontSource(job.font, template, catalog.reader(job.font),
                                  StrokeRegistrar(RegistrationConfig.default()))
    return [source.registration(c).report for c in job.chars]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def coverage(name: str, chars: list[str], template: set[str], level1: set[str]) -> CoverageRow:
    chars_set = set(chars)
    return CoverageRow(source=name, chars=len(chars_set),
                       cjk_unified=sum(1 for c in chars_set if 0x4E00 <= ord(c) <= 0x9FFF),
                       and_makemeahanzi=len(chars_set & template), and_gb2312_level1=len(chars_set & level1),
                       and_makemeahanzi_and_gb2312_level1=len(chars_set & template & level1))


def license_row(catalog: FontCatalog, source: SourceSpec) -> LicenseRow:
    license_path = catalog.license_path(source)
    first = next(line.strip() for line in license_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return LicenseRow(source=source.font, family=source.family, style=source.style, license=source.license,
                      license_file=source.license_file, license_sha256=sha256(license_path),
                      license_first_line=first[:160], data_file=source.file,
                      data_sha256=sha256(catalog.path(source)))


def flags(report: RegistrationReport) -> GlyphFlags:
    reasons: list[str] = []
    if report.ink_assigned_share < ASSIGNED_MIN:
        reasons.append(f"ink assigned {report.ink_assigned_share:.3f}")
    if report.min_jacobian_det < FOLD_DET_MIN:
        reasons.append(f"min Jacobian det {report.min_jacobian_det:.3f}")
    for k, q in enumerate(report.strokes):
        if q.empty:
            continue
        if not SHARE_RATIO_RANGE[0] <= q.share_ratio <= SHARE_RATIO_RANGE[1]:
            reasons.append(f"stroke {k + 1} share ratio {q.share_ratio:.2f}")
        if q.median_inside < MEDIAN_INSIDE_MIN:
            reasons.append(f"stroke {k + 1} median inside {q.median_inside:.2f}")
    return GlyphFlags(report.char, report.failure, tuple(reasons))


def percentiles(values: list[float]) -> Distribution:
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return Distribution(n=0, mean=float("nan"), min=float("nan"), p5=float("nan"), p50=float("nan"),
                            p95=float("nan"), max=float("nan"))
    return Distribution(n=int(len(a)), mean=float(a.mean()), min=float(a.min()), p5=float(np.percentile(a, 5)),
                        p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def share(values: list[bool]) -> float:
    return float(np.mean(values)) if values else 0.0


def summarise(reports: list[RegistrationReport], wall_s: float, workers: int) -> FontSummary:
    ok = [r for r in reports if not r.failure]
    strokes: list[StrokeQuality] = [q for r in ok for q in r.strokes]
    share_ratio = [q.share_ratio for q in strokes]
    inside = [q.median_inside for q in strokes]
    glyph_flags = [flags(r) for r in reports]

    def count(match: str) -> int:
        return sum(1 for f in glyph_flags if any(match in reason for reason in f.reasons))

    return FontSummary(
        glyphs=len(reports), failed=len(reports) - len(ok),
        flagged=sum(1 for f in glyph_flags if f.failure or f.reasons),
        stroke_count_agreement=share([r.registered_strokes == r.template_strokes for r in reports]),
        strokes=len(strokes),
        ink_assigned_share=percentiles([r.ink_assigned_share for r in ok]),
        outline_outside_ink_share=percentiles([r.outline_outside_ink_share for r in ok]),
        iou_global=percentiles([r.iou_global for r in ok]),
        iou_deformed=percentiles([r.iou_deformed for r in ok]),
        min_jacobian_det=percentiles([r.min_jacobian_det for r in ok]),
        max_snap_em=percentiles([r.max_snap_em for r in ok]),
        stroke_area_ratio=percentiles([q.area_ratio for q in strokes]),
        stroke_share_ratio=percentiles(share_ratio),
        stroke_share_ratio_in_range=share([SHARE_RATIO_RANGE[0] <= v <= SHARE_RATIO_RANGE[1] for v in share_ratio]),
        stroke_median_inside=percentiles(inside),
        stroke_median_inside_all=share([v == 1.0 for v in inside]),
        stroke_median_inside_below_min=share([v < MEDIAN_INSIDE_MIN for v in inside]),
        strokes_with_fragments=share([q.dropped_px > 0 for q in strokes]),
        merged_fragment_px=percentiles([float(r.merged_fragment_px) for r in ok]),
        glyphs_with_flag=FlagCounts(ink_assigned=count("ink assigned"), fold=count("min Jacobian"),
                                    share_ratio=count("share ratio"), median_inside=count("median inside")),
        seconds_per_glyph_one_process=percentiles([r.seconds for r in reports]),
        glyphs_per_s_one_process=float(len(reports) / sum(r.seconds for r in reports)),
        pool_workers=workers, pool_wall_s=wall_s, glyphs_per_s_pool=float(len(reports) / wall_s))


def severity(report: RegistrationReport) -> float:
    """Ordering of flagged glyphs for the overlay sheet: failures first, then the largest share-ratio deviation."""
    if report.failure:
        return float("inf")
    deviations = [abs(np.log(max(q.share_ratio, 1e-6))) for q in report.strokes if not q.empty]
    return max(deviations) + (1.0 - report.ink_assigned_share) * 10.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/glyph_sources"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase2_glyphs"))
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed", type=str, default="永你好世界")
    args = parser.parse_args()
    out: Path = args.out
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    catalog = FontCatalog(args.data_root)

    start = time.perf_counter()
    template = MakeMeAHanziSource(catalog.path(catalog.template()))
    load_s = time.perf_counter() - start
    template_chars = template.chars()
    start = time.perf_counter()
    for c in template_chars[:2000]:
        template.glyph(c)
    template_glyphs_per_s = 2000 / (time.perf_counter() - start)
    print(f"makemeahanzi: {len(template_chars)} chars, load {load_s:.2f} s, parse {template_glyphs_per_s:.0f} glyphs/s")

    level1 = CharSets.gb2312_level1()
    level1_set, template_set = set(level1), set(template_chars)
    rows = [coverage("makemeahanzi", template_chars, template_set, level1_set)]
    font_chars: dict[str, set[str]] = {}
    for spec in catalog.fonts():
        chars = catalog.reader(spec.source.font).chars()
        font_chars[spec.source.font] = set(chars)
        rows.append(coverage(spec.source.font, chars, template_set, level1_set))
    (out / "coverage.json").write_text(json.dumps({"gb2312_level1": len(level1),
                                                   "sources": [dataclasses.asdict(r) for r in rows]},
                                                  indent=1, ensure_ascii=False))
    print("coverage (chars | CJK unified | & MMAH | & GB2312-L1 | & MMAH & GB2312-L1):")
    for row in rows:
        print(f"  {row.source:<16} {row.chars:>6} {row.cjk_unified:>6} {row.and_makemeahanzi:>6} "
              f"{row.and_gb2312_level1:>6} {row.and_makemeahanzi_and_gb2312_level1:>6}")

    licenses = [license_row(catalog, catalog.template())] + [license_row(catalog, s.source) for s in catalog.fonts()]
    (out / "licenses.json").write_text(json.dumps([dataclasses.asdict(r) for r in licenses], indent=1,
                                                  ensure_ascii=False))
    for lic in licenses:
        print(f"  {lic.source:<16} {lic.license:<12} {lic.license_first_line[:70]}")

    common = [c for c in level1 if c in template_set and all(c in s for s in font_chars.values())]
    fixed = [c for c in args.fixed if c in common]
    rest = [c for c in common if c not in fixed]
    sample = fixed + random.Random(args.seed).sample(rest, max(0, min(len(rest), args.sample - len(fixed))))
    (out / "sample.txt").write_text("".join(sample) + "\n", encoding="utf-8")
    print(f"sample: {len(sample)} chars ({len(fixed)} fixed) of {len(common)} common GB2312-L1 chars")

    summaries: dict[str, FontSummary] = {}
    registrar = StrokeRegistrar(RegistrationConfig.default())
    renderer = GlyphOverlayRenderer(PANEL_PX)
    for spec in catalog.fonts():
        font = spec.source.font
        jobs = [ChunkJob(args.data_root, font, tuple(sample[i:i + CHUNK])) for i in range(0, len(sample), CHUNK)]
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            reports = [r for chunk in pool.map(register_chunk, jobs) for r in chunk]
        wall = time.perf_counter() - start
        with (out / f"reports_{font}.jsonl").open("w", encoding="utf-8") as f:
            for r in reports:
                f.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")
        font_summary = summarise(reports, wall, args.workers)
        summaries[font] = font_summary
        flagged = [(r, flags(r)) for r in reports]
        flagged = [(r, g) for r, g in flagged if g.failure or g.reasons]
        with (out / f"flags_{font}.txt").open("w", encoding="utf-8") as f:
            for r, g in flagged:
                f.write(f"{g.char} U+{ord(g.char):04X}\t{g.failure or '-'}\t{'; '.join(g.reasons)}\n")
        source = RegisteredFontSource(font, template, catalog.reader(font), registrar)
        for name, chars in (("fixed", fixed),
                            ("flagged", [r.char for r, _ in sorted(flagged, key=lambda x: -severity(x[0]))]
                             [:FLAGGED_OVERLAYS])):
            images = []
            for c in chars:
                result = source.registration(c)
                images.append(renderer.render(template.glyph(c), result.mapped_template, result.glyph,
                                              source.reader.outline(c), f"U+{ord(c):04X} {font}"))
            if images:
                GlyphOverlayRenderer.stack(images).save(out / "overlays" / f"{font}_{name}.png")
        print(f"{font}: {font_summary.glyphs} glyphs, {font_summary.failed} failed, "
              f"{font_summary.flagged} flagged, assigned p50 {font_summary.ink_assigned_share.p50:.4f}, "
              f"share ratio in range {font_summary.stroke_share_ratio_in_range:.3f}, "
              f"median inside all {font_summary.stroke_median_inside_all:.3f}, "
              f"{font_summary.glyphs_per_s_one_process:.2f} glyphs/s/process, "
              f"{font_summary.glyphs_per_s_pool:.2f} glyphs/s with {args.workers} workers")
    # summary.json: the run's sample size and template timings, then one FontSummary per font id.
    payload = {"sample": len(sample), "template_load_s": load_s, "template_glyphs_per_s": template_glyphs_per_s}
    payload.update({font: dataclasses.asdict(summary) for font, summary in summaries.items()})
    (out / "summary.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
