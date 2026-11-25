"""Characters for training the stroke policies, without the evaluation characters.

- `training_hanzi(source, count, rng, available)`: Make Me a Hanzi characters (the stroke template) with 2-10 strokes,
  not in `EXCLUDED_HANZI` (the evaluation characters and the earlier rounds' 永我心天风大) and, when `available` is
  given, in it (the characters of the font the glyphs are taken from), `count` drawn without replacement;
- `training_other(reader, count, rng)`: LXGW WenKai characters whose Unicode name starts with one of
  `OTHER_PREFIXES` (Latin letters, digits, Greek, Cyrillic, kana, Hangul syllables; no letters "WITH" diacritics
  except Hangul), not in `EXCLUDED_OTHER`, sorted and drawn without replacement.
Both draw from the caller's generator in that order.
"""

import unicodedata

import numpy as np

from glyph_sources.font_outline import FontOutlineReader
from glyph_sources.hanzi_graphics import MakeMeAHanziSource

EXCLUDED_HANZI: str = "中国人文字书法学写画山水永我心天风大"
EXCLUDED_OTHER: str = "ABRSag&3ΩЖあク"
OTHER_PREFIXES: tuple[str, ...] = ("LATIN CAPITAL LETTER", "LATIN SMALL LETTER", "DIGIT", "GREEK", "CYRILLIC",
                                   "HIRAGANA", "KATAKANA", "HANGUL SYLLABLE")


def training_hanzi(source: MakeMeAHanziSource, count: int, rng: np.random.Generator,
                   available: set[str] | None = None) -> list[str]:
    pool = [c for c in source.chars() if c not in EXCLUDED_HANZI and (available is None or c in available)
            and 2 <= len(source.glyph(c).strokes) <= 10]
    return [str(c) for c in rng.choice(pool, count, replace=False)]


def training_other(reader: FontOutlineReader, count: int, rng: np.random.Generator) -> list[str]:
    names = []
    for c in reader.chars():
        if c in EXCLUDED_OTHER or len(c) != 1:
            continue
        try:
            name = unicodedata.name(c)
        except ValueError:
            continue
        if name.startswith(OTHER_PREFIXES) and ("WITH" not in name or name.startswith("HANGUL")):
            names.append(c)
    return [str(c) for c in rng.choice(sorted(names), count, replace=False)]
