"""A font as a glyph source: each glyph is the template glyph registered onto the font's outline.

Characters are those of the template that the font maps, in the template's order. Each `glyph` call registers anew;
the source keeps no per-glyph state. A failed registration raises `RegistrationError` with its report.
"""

from glyph_sources.font_outline import FontOutlineReader
from glyph_sources.glyph import Glyph, GlyphSource
from glyph_sources.stroke_registration import RegistrationReport, RegistrationResult, StrokeRegistrar


class RegistrationError(Exception):
    def __init__(self, report: RegistrationReport) -> None:
        super().__init__(f"{report.font} {report.char!r}: {report.failure}")
        self.report = report


class RegisteredFontSource:
    def __init__(self, font: str, template: GlyphSource, reader: FontOutlineReader,
                 registrar: StrokeRegistrar) -> None:
        self.font = font
        self.template = template
        self.reader = reader
        self.registrar = registrar
        mapped = set(reader.chars())
        self._chars = [c for c in template.chars() if c in mapped]

    def chars(self) -> list[str]:
        return list(self._chars)

    def registration(self, char: str) -> RegistrationResult:
        return self.registrar.register(self.template.glyph(char), self.reader.outline(char), self.font)

    def glyph(self, char: str) -> Glyph:
        result = self.registration(char)
        if result.glyph is None:
            raise RegistrationError(result.report)
        return result.glyph
