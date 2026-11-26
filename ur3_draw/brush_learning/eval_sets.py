"""The evaluation glyph sets, planned: hanzi of a registered font, LXGW WenKai characters of other scripts and invented
glyphs, the last two through the skeleton (`SkeletonGlyph`).

`evaluation_sets(builder, glyph_data, hanzi_font, hanzi, other, pseudo)`: {"hanzi": the characters `hanzi` of
`hanzi_font` (`GlyphSourceSet`), "other": the characters `other` of LXGW WenKai rasterised over the em box,
"pseudo": `pseudo` invented glyphs drawn from the generator seeded 11}; empty sets are left out. Canvas 100 mm, em box
70 mm at 15 mm, as `PlannedGlyphBuilder` places them.
"""

from pathlib import Path

import numpy as np

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph

CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
PSEUDO_SEED: int = 11


def evaluation_sets(builder: PlannedGlyphBuilder, glyph_data: Path, hanzi_font: str, hanzi: str, other: str,
                    pseudo: int) -> dict[str, list[PlannedGlyph]]:
    px = builder.tasks.px_per_mm
    catalog = FontCatalog(glyph_data)
    sources = GlyphSourceSet(glyph_data, [hanzi_font], None)
    reader = catalog.reader("lxgw_wenkai")
    skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, px)
    invented = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, px, EM_MM, ORIGIN_MM)
    side = int(round(CANVAS_MM * px))
    em_px, o = int(round(EM_MM * px)), int(round(ORIGIN_MM * px))

    def from_mask(name: str, mask: np.ndarray) -> PlannedGlyph:
        return builder.build(skeleton.glyph(name, mask), name=name, target=mask)

    others = []
    for c in other:
        mask = np.zeros((side, side), dtype=bool)
        mask[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(reader.outline(c).rings)
        others.append(from_mask(f"lxgw_wenkai:{c}", mask))
    rng = np.random.default_rng(PSEUDO_SEED)
    sets = {"hanzi": [builder.build(sources.glyph(hanzi_font, c)) for c in hanzi], "other": others,
            "pseudo": [from_mask(f"pseudo:{i}", invented.mask(rng)) for i in range(pseudo)]}
    return {k: v for k, v in sets.items() if v}
