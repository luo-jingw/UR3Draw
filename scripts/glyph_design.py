"""The agent's command line for glyph designs: one SVG per stroke, built from datasets and edited by named operations.

Usage: .venv/bin/python scripts/glyph_design.py <command> ...
- `sources`: the stroke sources (Make Me a Hanzi and the fonts its strokes are registered onto) and their styles.
- `lookup CHAR --font F --out DIR`: the glyph's strokes from source F as a design in DIR (`GlyphDesign.save`), and
  `DIR/preview.png`.
- `reference CHAR --font F --out PNG`: the font's own outline of CHAR filled (`FontOutlineReader`), black on white,
  `REFERENCE_PX` square, as a reference image.
- `preview DIR [--reference PNG]`: `DIR/preview.png` (`DesignPreview`); with a reference image (dark ink on light),
  also the overlay and the IoU of the design's union against it.
- `edit DIR --stroke K [--translate DX DY] [--scale FX FY] [--rotate DEG] [--width F] [--reverse]`: `StrokeEdit` on
  stroke K, in that order; distances in viewBox units (the em box is 1000).
- `borrow DIR --stroke K --from-char C --from-font F --from-stroke J`: stroke K replaced by stroke J of C from source
  F, fitted onto stroke K's median ends (`StrokeEdit.fit_to`).
- `order DIR --strokes I J ...`: the writing order rewritten (a stroke left out is dropped).
- `check DIR`: the writing-habit check (`WritingHabitCheck`) against the character's Make Me a Hanzi strokes and
  cnchar's stroke types: count, order, direction, and each stroke's shape against its stroke type.
`lookup` and every command that changes DIR rewrite its preview, print the strokes (index, label, median ends) and
run the writing-habit check.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from glyph_sources.font_catalog import FONTS, TEMPLATE, FontCatalog
from glyph_sources.stroke_types import StrokeTypeTable
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.glyph_design.design_preview import DesignPreview
from ur3_draw.glyph_design.glyph_design import GlyphDesign
from ur3_draw.glyph_design.stroke_edit import StrokeEdit
from ur3_draw.glyph_design.stroke_svg import VIEWBOX
from ur3_draw.glyph_design.writing_habit_check import WritingHabitCheck

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/glyph_sources"
PREVIEW_PX: int = 600
REFERENCE_PX: int = 800


def sources() -> GlyphSourceSet:
    return GlyphSourceSet(DATA, [f.source.font for f in FONTS], None)


def report(design: GlyphDesign) -> None:
    for k, s in enumerate(design.strokes):
        a, b = s.median[0] * VIEWBOX, s.median[-1] * VIEWBOX
        print(f"{k:2d} {s.label:32s} ({a[0]:4.0f},{a[1]:4.0f}) -> ({b[0]:4.0f},{b[1]:4.0f})")


def check(design: GlyphDesign, source_set: GlyphSourceSet) -> None:
    table = StrokeTypeTable(DATA / "cnchar/stroke-order-jian.json", DATA / "cnchar/stroke-table.json")
    report_ = WritingHabitCheck(table).check(design, source_set.glyph(TEMPLATE.font, design.char))
    print("\n".join(report_.lines()))


def write_preview(directory: Path, design: GlyphDesign, reference: Path | None) -> None:
    ref = None if reference is None else np.asarray(Image.open(reference).convert("L")) < 128
    image, iou = DesignPreview(PREVIEW_PX).render(design, ref)
    image.save(directory / "preview.png")
    if iou is not None:
        print(f"IoU against {reference}: {iou:.3f}")
    report(design)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("sources")
    q = sub.add_parser("lookup")
    q.add_argument("char")
    q.add_argument("--font", default="ma_shan_zheng")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("reference")
    q.add_argument("char")
    q.add_argument("--font", default="ma_shan_zheng")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("preview")
    q.add_argument("dir", type=Path)
    q.add_argument("--reference", type=Path, default=None)
    q = sub.add_parser("edit")
    q.add_argument("dir", type=Path)
    q.add_argument("--stroke", type=int, required=True)
    q.add_argument("--translate", type=float, nargs=2, default=None)
    q.add_argument("--scale", type=float, nargs=2, default=None)
    q.add_argument("--rotate", type=float, default=None)
    q.add_argument("--width", type=float, default=None)
    q.add_argument("--reverse", action="store_true")
    q.add_argument("--reference", type=Path, default=None)
    q = sub.add_parser("borrow")
    q.add_argument("dir", type=Path)
    q.add_argument("--stroke", type=int, required=True)
    q.add_argument("--from-char", required=True)
    q.add_argument("--from-font", required=True)
    q.add_argument("--from-stroke", type=int, required=True)
    q.add_argument("--reference", type=Path, default=None)
    q = sub.add_parser("check")
    q.add_argument("dir", type=Path)
    q = sub.add_parser("order")
    q.add_argument("dir", type=Path)
    q.add_argument("--strokes", type=int, nargs="+", required=True)
    q.add_argument("--reference", type=Path, default=None)
    a = p.parse_args()

    if a.command == "sources":
        for spec in (TEMPLATE,) + tuple(f.source for f in FONTS):
            print(f"{spec.font:16s} {spec.style}  ({spec.family}, {spec.license})")
        return
    if a.command == "lookup":
        source_set = sources()
        design = GlyphDesign.of_glyph(source_set.glyph(a.font, a.char))
        design.save(a.out)
        write_preview(a.out, design, None)
        check(design, source_set)
        return
    if a.command == "reference":
        rings = FontCatalog(DATA).reader(a.font).outline(a.char).rings
        mask = RingRasterizer(REFERENCE_PX).mask(list(rings))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(a.out)
        print(json.dumps({"reference": str(a.out), "ink_px": int(mask.sum())}))
        return
    design = GlyphDesign.load(a.dir)
    if a.command == "check":
        check(design, sources())
        return
    strokes = list(design.strokes)
    if a.command == "edit":
        s = strokes[a.stroke]
        if a.translate is not None:
            s = StrokeEdit.translate(s, a.translate[0] / VIEWBOX, a.translate[1] / VIEWBOX)
        if a.scale is not None:
            s = StrokeEdit.scale(s, a.scale[0], a.scale[1])
        if a.rotate is not None:
            s = StrokeEdit.rotate(s, a.rotate)
        if a.width is not None:
            s = StrokeEdit.width(s, a.width)
        if a.reverse:
            s = StrokeEdit.reverse(s)
        strokes[a.stroke] = s
    elif a.command == "borrow":
        donor = GlyphDesign.of_glyph(sources().glyph(a.from_font, a.from_char)).strokes[a.from_stroke]
        strokes[a.stroke] = StrokeEdit.fit_to(donor, strokes[a.stroke])
    elif a.command == "order":
        strokes = [strokes[i] for i in a.strokes]
    design = GlyphDesign(char=design.char, source=design.source, strokes=tuple(strokes))
    design.save(a.dir)
    write_preview(a.dir, design, a.reference)
    check(design, sources())


if __name__ == "__main__":
    main()
