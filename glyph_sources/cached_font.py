"""A registered font whose registrations are read from a `RegistrationCache` and written to it on a miss.

`registration(char)` loads the cached result when the entry exists; otherwise it registers through the wrapped
`RegisteredFontSource` and stores the result, failures included. `glyph(char)` raises `RegistrationError` on a
failed registration, as `RegisteredFontSource.glyph`. `contains(char)` tells whether the next `registration(char)`
is a cache hit.
"""

from glyph_sources.glyph import Glyph
from glyph_sources.registered_font import RegisteredFontSource, RegistrationError
from glyph_sources.registration_cache import RegistrationCache
from glyph_sources.stroke_registration import RegistrationResult


class CachedFontSource:
    def __init__(self, source: RegisteredFontSource, cache: RegistrationCache) -> None:
        self.font = source.font
        self.source = source
        self.cache = cache

    def chars(self) -> list[str]:
        return self.source.chars()

    def contains(self, char: str) -> bool:
        return self.cache.contains(char)

    def registration(self, char: str) -> RegistrationResult:
        if self.cache.contains(char):
            return self.cache.load(char)
        result = self.source.registration(char)
        self.cache.save(result)
        return result

    def glyph(self, char: str) -> Glyph:
        result = self.registration(char)
        if result.glyph is None:
            raise RegistrationError(result.report)
        return result.glyph
