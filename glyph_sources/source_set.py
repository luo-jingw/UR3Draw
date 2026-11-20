"""The glyph sources of one process by source id: the template and registered fonts of the font catalog.

`GlyphSourceSet(root, fonts, cache_root)` reads the template (Make Me a Hanzi `graphics.txt`) once and makes one
registered source per listed font. With `cache_root`, each font's registrations go through a `RegistrationCache`
under it (`CachedFontSource`); with None, every lookup registers anew.

- `lookup(font, char)` -> `GlyphLookup`: the glyph (None when the registration failed), the registration report
  (None for the template, which needs no registration) and whether the registration came from the cache.
- `glyph(font, char)`: the glyph; raises `RegistrationError` on a failed registration.
"""

from dataclasses import dataclass
from pathlib import Path

from glyph_sources.cached_font import CachedFontSource
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.glyph import Glyph
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registered_font import RegisteredFontSource, RegistrationError
from glyph_sources.registration_cache import RegistrationCache
from glyph_sources.stroke_registration import RegistrationConfig, RegistrationReport, StrokeRegistrar


@dataclass(frozen=True)
class GlyphLookup:
    glyph: Glyph | None                 # None when the registration failed
    report: RegistrationReport | None   # None for the template
    cache_hit: bool                     # the registration was read from the cache


class GlyphSourceSet:
    def __init__(self, root: Path, fonts: list[str], cache_root: Path | None) -> None:
        catalog = FontCatalog(root)
        self.template_font = catalog.template().font
        template_file = catalog.path(catalog.template())
        self.template = MakeMeAHanziSource(template_file)
        config = RegistrationConfig.default()
        registrar = StrokeRegistrar(config)
        self.registered: dict[str, RegisteredFontSource | CachedFontSource] = {}
        for font in fonts:
            if font == self.template_font:
                continue
            source = RegisteredFontSource(font, self.template, catalog.reader(font), registrar)
            if cache_root is None:
                self.registered[font] = source
            else:
                spec = catalog.font(font)
                key = RegistrationCache.key(config, template_file, spec, catalog.path(spec.source))
                self.registered[font] = CachedFontSource(source, RegistrationCache(cache_root, font, key))

    def lookup(self, font: str, char: str) -> GlyphLookup:
        if font == self.template_font:
            return GlyphLookup(glyph=self.template.glyph(char), report=None, cache_hit=False)
        source = self.registered[font]
        hit = isinstance(source, CachedFontSource) and source.contains(char)
        result = source.registration(char)
        return GlyphLookup(glyph=result.glyph, report=result.report, cache_hit=hit)

    def glyph(self, font: str, char: str) -> Glyph:
        if font == self.template_font:
            return self.template.glyph(char)
        result = self.registered[font].registration(char)
        if result.glyph is None:
            raise RegistrationError(result.report)
        return result.glyph
