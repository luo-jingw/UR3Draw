"""The evaluation glyph sets, planned: hanzi of a registered font, LXGW WenKai characters of other scripts and invented
glyphs, the last two through the skeleton (`SkeletonGlyph`).

`evaluation_glyphs(px_per_mm, ...)` gives the stroke-segmented glyphs (`Glyph`) of the sets, with the target image
of the skeleton ones; `evaluation_sets(builder, glyph_data, hanzi_font, hanzi, other, pseudo)` plans them:
{"hanzi": the characters `hanzi` of
`hanzi_font` (`GlyphSourceSet`), "other": the characters `other` of LXGW WenKai rasterised over the em box,
"pseudo": `pseudo` invented glyphs drawn from the generator seeded 11}; empty sets are left out. Canvas 100 mm, em box
70 mm at 15 mm, as `PlannedGlyphBuilder` places them.
"""

from pathlib import Path

import numpy as np

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.glyph import Glyph
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph

CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
PSEUDO_SEED: int = 11


def evaluation_glyphs(px_per_mm: float, glyph_data: Path, hanzi_font: str, hanzi: str, other: str,
                      pseudo: int) -> dict[str, list[tuple[Glyph, np.ndarray | None]]]:
    """The stroke-segmented glyphs of the sets with the target image of the skeleton ones (None for the hanzi)."""
    catalog = FontCatalog(glyph_data)
    sources = GlyphSourceSet(glyph_data, [hanzi_font], None)
    reader = catalog.reader("lxgw_wenkai")
    skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, px_per_mm)
    invented = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, px_per_mm, EM_MM, ORIGIN_MM)
    side = int(round(CANVAS_MM * px_per_mm))
    em_px, o = int(round(EM_MM * px_per_mm)), int(round(ORIGIN_MM * px_per_mm))
    others = []
    for c in other:
        mask = np.zeros((side, side), dtype=bool)
        mask[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(reader.outline(c).rings)
        others.append((skeleton.glyph(f"lxgw_wenkai:{c}", mask), mask))
    rng = np.random.default_rng(PSEUDO_SEED)
    pseudos = []
    for i in range(pseudo):
        mask = invented.mask(rng)
        pseudos.append((skeleton.glyph(f"pseudo:{i}", mask), mask))
    sets = {"hanzi": [(sources.glyph(hanzi_font, c), None) for c in hanzi], "other": others, "pseudo": pseudos}
    return {k: v for k, v in sets.items() if v}


def evaluation_sets(builder: PlannedGlyphBuilder, glyph_data: Path, hanzi_font: str, hanzi: str, other: str,
                    pseudo: int) -> dict[str, list[PlannedGlyph]]:
    glyphs = evaluation_glyphs(builder.tasks.px_per_mm, glyph_data, hanzi_font, hanzi, other, pseudo)
    return {k: [builder.build(g) if mask is None else builder.build(g, name=g.char, target=mask) for g, mask in v]
            for k, v in glyphs.items()}
