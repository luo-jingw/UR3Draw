"""cnchar stroke types of a character, aligned with a glyph's strokes by stroke count.

cnchar's order plugin stores the simplified stroke order of a character as a string of stroke codes
(`stroke-order-jian.json`, e.g. 永 = "kresl") and the 26 codes in `stroke-table.json`, each with a name, a shape, a
plain / folded type and a fold count. Five codes (x, w, y, v, e) carry two names separated by "|", e.g.
e = "横撇|横钩". Both files are untrusted input: they are parsed as JSON only and their structure is checked.

Each stroke-type name is parsed into a sequence of limbs, one per morpheme of the name:

| Morpheme | Previous limb | Limb kind |
|---|---|---|
| 横 竖 撇 捺 点 点2 提 斜 卧 | any | the kind of that name |
| 折 | 横, 横(折) | 竖(折) |
| 折 | 竖, 竖(折) | 横(折) |
| 折 | 撇 | 提(折) |
| 弯 | none (first limb) | 弯(下) |
| 弯 | 竖, 竖(折) | 弯(右) |
| 弯 | 撇 | 弯(耳) |
| 钩 | 横 | 钩(左下) |
| 钩 | 竖, 竖(折), 弯(下), 弯(耳) | 钩(左上) |
| 钩 | 弯(右), 斜, 卧 | 钩(上) |

Any other combination is a parse error. "点2" is cnchar's own name of code d, read as one morpheme.
"""

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class LimbKind(Enum):
    HENG = "横"
    SHU = "竖"
    PIE = "撇"
    NA = "捺"
    DIAN = "点"
    DIAN2 = "点2"
    TI = "提"
    SLANT = "斜"
    LIE = "卧"
    FOLD_DOWN = "竖(折)"
    FOLD_RIGHT = "横(折)"
    FOLD_RISE = "提(折)"
    BEND_DOWN = "弯(下)"
    BEND_RIGHT = "弯(右)"
    BEND_EAR = "弯(耳)"
    HOOK_DOWN_LEFT = "钩(左下)"
    HOOK_UP_LEFT = "钩(左上)"
    HOOK_UP = "钩(上)"


_PLAIN_MORPHEMES: dict[str, LimbKind] = {
    "横": LimbKind.HENG, "竖": LimbKind.SHU, "撇": LimbKind.PIE, "捺": LimbKind.NA, "点": LimbKind.DIAN,
    "点2": LimbKind.DIAN2, "提": LimbKind.TI, "斜": LimbKind.SLANT, "卧": LimbKind.LIE,
}
_CONTEXT_MORPHEMES: dict[tuple[str, LimbKind | None], LimbKind] = {
    ("折", LimbKind.HENG): LimbKind.FOLD_DOWN,
    ("折", LimbKind.FOLD_RIGHT): LimbKind.FOLD_DOWN,
    ("折", LimbKind.SHU): LimbKind.FOLD_RIGHT,
    ("折", LimbKind.FOLD_DOWN): LimbKind.FOLD_RIGHT,
    ("折", LimbKind.PIE): LimbKind.FOLD_RISE,
    ("弯", None): LimbKind.BEND_DOWN,
    ("弯", LimbKind.SHU): LimbKind.BEND_RIGHT,
    ("弯", LimbKind.FOLD_DOWN): LimbKind.BEND_RIGHT,
    ("弯", LimbKind.PIE): LimbKind.BEND_EAR,
    ("钩", LimbKind.HENG): LimbKind.HOOK_DOWN_LEFT,
    ("钩", LimbKind.SHU): LimbKind.HOOK_UP_LEFT,
    ("钩", LimbKind.FOLD_DOWN): LimbKind.HOOK_UP_LEFT,
    ("钩", LimbKind.BEND_DOWN): LimbKind.HOOK_UP_LEFT,
    ("钩", LimbKind.BEND_EAR): LimbKind.HOOK_UP_LEFT,
    ("钩", LimbKind.BEND_RIGHT): LimbKind.HOOK_UP,
    ("钩", LimbKind.SLANT): LimbKind.HOOK_UP,
    ("钩", LimbKind.LIE): LimbKind.HOOK_UP,
}


@dataclass(frozen=True)
class StrokeType:
    code: str                                   # cnchar stroke code, one lower-case letter
    names: tuple[str, ...]                      # one name, or two for the merged codes x, w, y, v, e
    fold_count: int                             # cnchar foldCount of the code
    limbs: tuple[tuple[LimbKind, ...], ...]     # parsed limb sequence of each name, same order as `names`


class StrokeNameParser:
    @staticmethod
    def limbs(name: str) -> tuple[LimbKind, ...]:
        """Limb sequence of one stroke-type name (module docstring table); ValueError on an unknown morpheme or
        combination."""
        morphemes: list[str] = []
        for ch in name:
            if ch.isdigit():
                if not morphemes:
                    raise ValueError(f"stroke name {name!r} starts with a digit")
                morphemes[-1] += ch
            else:
                morphemes.append(ch)
        limbs: list[LimbKind] = []
        for morpheme in morphemes:
            previous = limbs[-1] if limbs else None
            if morpheme in _PLAIN_MORPHEMES:
                limbs.append(_PLAIN_MORPHEMES[morpheme])
            elif (morpheme, previous) in _CONTEXT_MORPHEMES:
                limbs.append(_CONTEXT_MORPHEMES[(morpheme, previous)])
            else:
                raise ValueError(f"stroke name {name!r}: morpheme {morpheme!r} after {previous} has no limb kind")
        return tuple(limbs)


class StrokeTypeTable:
    def __init__(self, order_path: Path, table_path: Path) -> None:
        with table_path.open(encoding="utf-8") as f:
            table = json.load(f)
        if not isinstance(table, dict):
            raise ValueError(f"{table_path}: expected a JSON object of stroke codes")
        self._types: dict[str, StrokeType] = {}
        for code, entry in table.items():
            if not (isinstance(code, str) and len(code) == 1 and isinstance(entry, dict)):
                raise ValueError(f"{table_path}: unexpected entry {code!r}")
            name, fold = entry.get("name"), entry.get("foldCount")
            if not (isinstance(name, str) and isinstance(fold, str) and fold.isdigit()):
                raise ValueError(f"{table_path}: code {code!r} has no string name or numeric foldCount")
            names = tuple(name.split("|"))
            self._types[code] = StrokeType(code=code, names=names, fold_count=int(fold),
                                           limbs=tuple(StrokeNameParser.limbs(n) for n in names))
        with order_path.open(encoding="utf-8") as f:
            order = json.load(f)
        if not isinstance(order, dict):
            raise ValueError(f"{order_path}: expected a JSON object of characters")
        self._order: dict[str, str] = {}
        for char, codes in order.items():
            if not (isinstance(char, str) and len(char) == 1 and isinstance(codes, str) and codes):
                raise ValueError(f"{order_path}: unexpected entry {char!r}")
            unknown = set(codes) - set(self._types)
            if unknown:
                raise ValueError(f"{order_path}: {char!r} uses unknown stroke codes {sorted(unknown)}")
            self._order[char] = codes

    def chars(self) -> list[str]:
        """Characters with a stroke order, in file order."""
        return list(self._order)

    def stroke_count(self, char: str) -> int | None:
        """cnchar's stroke count of `char`; None when cnchar has no order for it."""
        codes = self._order.get(char)
        return None if codes is None else len(codes)

    def stroke_types(self) -> tuple[StrokeType, ...]:
        """All stroke codes, in table order."""
        return tuple(self._types.values())

    def types(self, char: str, stroke_count: int) -> tuple[StrokeType, ...] | None:
        """Stroke types of `char` in cnchar's order; None when cnchar has no order for `char` or its stroke count
        differs from `stroke_count`."""
        codes = self._order.get(char)
        if codes is None or len(codes) != stroke_count:
            return None
        return tuple(self._types[c] for c in codes)
