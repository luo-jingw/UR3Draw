"""The training pool of the plan-residual policies: planned glyphs of three sources, built in parallel and cached.

`TrainingPool.build(root, brush_path, glyph_data, spec, jobs)`: `spec.hanzi` characters of `spec.hanzi_font`
(registered by `GlyphSourceSet`; drawn by `training_hanzi` from the Make Me a Hanzi template's characters the font
has), `spec.other` LXGW WenKai characters (`training_other`; both from the generator seeded `spec.seed`, in that
order) and `spec.pseudo` invented glyphs (seed (`spec.pseudo_seed`, i)), the last two through the skeleton
(`SkeletonGlyph`); each planned with the replay settings (`PlannedGlyphBuilder`, canvas 100 mm, em box 70 mm at 15 mm)
by `jobs` processes; a glyph the planner, the skeleton or the registration cannot handle is skipped (printed).
Returns {source: [PlannedGlyph]} in drawing order. `save(path, pool)` / `load(path)`: one `.npz` with the rows, stroke
indices, bit-packed targets and names.
"""

import json
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registered_font import RegistrationError
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.planned_glyph import PlannedGlyph, PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph
from ur3_draw.brush_learning.training_chars import training_hanzi, training_other
from ur3_draw.config.brush_config import BrushConfig

CANVAS_MM, EM_MM, ORIGIN_MM = 100.0, 70.0, 15.0
SOURCES: tuple[str, ...] = ("hanzi", "other", "pseudo")


@dataclass(frozen=True)
class PoolSpec:
    hanzi: int = 600
    other: int = 400
    pseudo: int = 400
    hanzi_font: str = "ma_shan_zheng"
    seed: int = 5
    pseudo_seed: int = 101


def plan_chunk(job: tuple[Path, Path, Path, str, int, list[tuple[str, str]]]) -> list[PlannedGlyph]:
    """Plans of one chunk of (source, key) specs: ("hanzi", char), ("other", char), ("pseudo", index)."""
    root, brush_path, glyph_data, hanzi_font, pseudo_seed, specs = job
    brush = BrushConfig.load(brush_path)
    builder = PlannedGlyphBuilder(root, brush, PlannerSettings(), CANVAS_MM, EM_MM, ORIGIN_MM)
    px = brush.paper_px_per_m / 1000.0
    skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, px)
    catalog = FontCatalog(glyph_data)
    hanzi = GlyphSourceSet(glyph_data, [hanzi_font], None)
    reader = catalog.reader("lxgw_wenkai")
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, px, EM_MM, ORIGIN_MM)
    side = int(round(CANVAS_MM * px))
    em_px, o = int(round(EM_MM * px)), int(round(ORIGIN_MM * px))
    out = []
    for source, key in specs:
        try:
            if source == "hanzi":
                out.append(builder.build(hanzi.glyph(hanzi_font, key)))
                continue
            if source == "other":
                mask = np.zeros((side, side), dtype=bool)
                mask[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(reader.outline(key).rings)
            else:
                mask = pseudo.mask(np.random.default_rng([pseudo_seed, int(key)]))
            glyph = skeleton.glyph(f"{source}:{key}", mask)
            if glyph.strokes:
                out.append(builder.build(glyph, name=f"{source}:{key}", target=mask))
        except (ValueError, IndexError, KeyError, RegistrationError) as error:
            print(f"skipped {source}:{key}: {error}", flush=True)
    return out


class TrainingPool:
    @staticmethod
    def build(root: Path, brush_path: Path, glyph_data: Path, spec: PoolSpec,
              jobs: int) -> dict[str, list[PlannedGlyph]]:
        rng = np.random.default_rng(spec.seed)
        catalog = FontCatalog(glyph_data)
        available = set(catalog.reader(spec.hanzi_font).chars()) if spec.hanzi_font != "makemeahanzi" else None
        hanzi_chars = training_hanzi(MakeMeAHanziSource(catalog.path(catalog.template())), spec.hanzi, rng,
                                     available)
        other_chars = training_other(catalog.reader("lxgw_wenkai"), spec.other, rng)
        sources = {"hanzi": [("hanzi", c) for c in hanzi_chars], "other": [("other", c) for c in other_chars],
                   "pseudo": [("pseudo", str(i)) for i in range(spec.pseudo)]}
        planned: dict[str, list[PlannedGlyph]] = {}
        with get_context("spawn").Pool(jobs) as pool:
            for name, specs in sources.items():
                chunks = [specs[i::jobs] for i in range(jobs)]
                parts = pool.map(plan_chunk, [(root, brush_path, glyph_data, spec.hanzi_font, spec.pseudo_seed, c)
                                              for c in chunks])
                by_name = {g.name: g for part in parts for g in part}
                order = [f"{spec.hanzi_font}:{k}" if s == "hanzi" else f"{s}:{k}" for s, k in specs]
                planned[name] = [by_name[n] for n in order if n in by_name]
        return planned

    @staticmethod
    def save(path: Path, pool: dict[str, list[PlannedGlyph]], spec: PoolSpec) -> None:
        glyphs = [g for s in SOURCES for g in pool.get(s, [])]
        rows = np.cumsum([0] + [len(g.rows) for g in glyphs])
        np.savez_compressed(path, rows=np.concatenate([g.rows for g in glyphs]),
                            stroke_index=np.concatenate([g.stroke_index for g in glyphs]), row_offset=rows,
                            targets=np.packbits(np.stack([g.target for g in glyphs]), axis=None),
                            target_shape=np.array([len(glyphs), *glyphs[0].target.shape]),
                            names=np.array([g.name for g in glyphs]),
                            sources=np.array([s for s in SOURCES for _ in pool.get(s, [])]),
                            spec=np.array(json.dumps(asdict(spec))))

    @staticmethod
    def load(path: Path) -> dict[str, list[PlannedGlyph]]:
        with np.load(path) as f:
            z = {k: f[k] for k in f.files}
        shape = tuple(int(v) for v in z["target_shape"])
        targets = np.unpackbits(z["targets"], count=int(np.prod(shape))).reshape(shape).astype(bool)
        off = z["row_offset"]
        out: dict[str, list[PlannedGlyph]] = {s: [] for s in SOURCES}
        for i, (name, source) in enumerate(zip(z["names"], z["sources"])):
            out[str(source)].append(PlannedGlyph(name=str(name), rows=z["rows"][off[i]:off[i + 1]],
                                                 stroke_index=z["stroke_index"][off[i]:off[i + 1]],
                                                 target=targets[i]))
        return out
