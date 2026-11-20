"""The glyph sources of this project and where their files live under the glyph data root.

The data root is `data/glyph_sources/`, filled by `scripts/fetch_glyph_data.sh`, which pins every file by upstream
commit or release and SHA-256. The template is Make Me a Hanzi `graphics.txt`; the fonts are registered onto it.
"""

from dataclasses import dataclass
from pathlib import Path

from glyph_sources.font_outline import FontOutlineReader


@dataclass(frozen=True)
class SourceSpec:
    font: str                  # source id, the `font` field of its glyphs
    file: str                  # data file, relative to the data root
    family: str                # upstream family name
    style: str                 # writing style
    license: str               # SPDX identifier
    license_file: str          # license text, relative to the data root


@dataclass(frozen=True)
class FontSpec:
    source: SourceSpec
    font_number: int                           # face index in a collection; 0 for a single font file
    variation: tuple[tuple[str, float], ...]   # variable-font axis location; empty for a static font


TEMPLATE = SourceSpec(
    font="makemeahanzi", file="makemeahanzi/graphics.txt", family="Make Me a Hanzi graphics.txt",
    style="Kai (from Arphic PL KaitiM GB and Arphic PL UKai)", license="Arphic-1999",
    license_file="makemeahanzi/APL/ARPHICPL.TXT")

FONTS: tuple[FontSpec, ...] = (
    FontSpec(SourceSpec(font="ma_shan_zheng", file="ma_shan_zheng/MaShanZheng-Regular.ttf", family="Ma Shan Zheng",
                        style="brush Kai", license="OFL-1.1", license_file="ma_shan_zheng/OFL.txt"), 0, ()),
    FontSpec(SourceSpec(font="lxgw_wenkai", file="lxgw_wenkai/LXGWWenKai-Regular.ttf", family="LXGW WenKai",
                        style="Kai", license="OFL-1.1", license_file="lxgw_wenkai/OFL.txt"), 0, ()),
    FontSpec(SourceSpec(font="noto_serif_sc", file="noto_serif_sc/NotoSerifSC[wght].ttf", family="Noto Serif SC",
                        style="Song (Ming), weight 400", license="OFL-1.1", license_file="noto_serif_sc/OFL.txt"),
             0, (("wght", 400.0),)),
    FontSpec(SourceSpec(font="zhi_mang_xing", file="zhi_mang_xing/ZhiMangXing-Regular.ttf", family="Zhi Mang Xing",
                        style="running-cursive brush (xingshu)", license="OFL-1.1",
                        license_file="zhi_mang_xing/OFL.txt"), 0, ()),
)


class FontCatalog:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def template() -> SourceSpec:
        return TEMPLATE

    @staticmethod
    def fonts() -> tuple[FontSpec, ...]:
        return FONTS

    @staticmethod
    def font(font: str) -> FontSpec:
        for spec in FONTS:
            if spec.source.font == font:
                return spec
        raise KeyError(f"unknown font {font!r}; known: {[s.source.font for s in FONTS]}")

    def path(self, source: SourceSpec) -> Path:
        return self.root / source.file

    def license_path(self, source: SourceSpec) -> Path:
        return self.root / source.license_file

    def reader(self, font: str) -> FontOutlineReader:
        spec = self.font(font)
        return FontOutlineReader(self.path(spec.source), spec.font_number, spec.variation)
