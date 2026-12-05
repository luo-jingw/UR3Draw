"""A glyph design: the ordered strokes an agent hands to the writer, one SVG file per stroke.

`GlyphDesign(char, source, strokes)`; writing order is the order of `strokes`.
- `of_glyph(glyph)`: from a stroke-segmented glyph of the glyph sources (Make Me a Hanzi, or its strokes registered
  onto a font), each stroke labelled `<font>:<char>#<index>`.
- `save(directory)`: `stroke_NN.svg` per stroke (`StrokeSvg`) and `design.json` (char, source, the stroke files in
  writing order); `load(directory)` reads the files in the order `design.json` lists them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from glyph_sources.glyph import Glyph
from ur3_draw.glyph_design.stroke_svg import StrokeSvg


@dataclass(frozen=True)
class GlyphDesign:
    char: str
    source: str
    strokes: tuple[StrokeSvg, ...]

    @staticmethod
    def of_glyph(glyph: Glyph) -> "GlyphDesign":
        return GlyphDesign(char=glyph.char, source=glyph.font, strokes=tuple(
            StrokeSvg(outline=s.outline, median=s.median, label=f"{glyph.font}:{glyph.char}#{k}")
            for k, s in enumerate(glyph.strokes)))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob("stroke_*.svg"):
            old.unlink()
        files = []
        for k, stroke in enumerate(self.strokes):
            name = f"stroke_{k:02d}.svg"
            (directory / name).write_text(stroke.text())
            files.append(name)
        (directory / "design.json").write_text(json.dumps({"char": self.char, "source": self.source,
                                                            "strokes": files}, ensure_ascii=False, indent=1) + "\n")

    @staticmethod
    def load(directory: Path) -> "GlyphDesign":
        meta = json.loads((directory / "design.json").read_text())
        strokes = tuple(StrokeSvg.parse((directory / f).read_text()) for f in meta["strokes"])
        return GlyphDesign(char=meta["char"], source=meta["source"], strokes=strokes)
