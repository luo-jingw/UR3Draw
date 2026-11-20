"""Stroke registrations of one font stored on disk, one file per character.

Layout: `<root>/<font>/<key>/U+XXXX.npz`. The key is the first 16 hex digits of the SHA-256 of the registration
configuration (`RegistrationConfig` as JSON), the template file's SHA-256, the font file's SHA-256 and the font's face
index and axis location, so a cache entry belongs to exactly one registration of one pinned font version. A changed
configuration, template or font file gives a new key and an empty directory.

A file holds the `RegistrationReport` as JSON (`report`) and, when present, the registered glyph's and the mapped
template's strokes as float64 arrays (`glyph_outline_<k>`, `glyph_median_<k>`, `mapped_outline_<k>`,
`mapped_median_<k>`), so a loaded result equals the registered one array for array. A failed registration is stored
with its report and without a glyph. Files are written to a temporary name and renamed, so concurrent writers of the
same entry leave one complete file.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from glyph_sources.font_catalog import FontSpec
from glyph_sources.glyph import Glyph, GlyphStroke
from glyph_sources.stroke_registration import (RegistrationConfig, RegistrationReport, RegistrationResult,
                                               StrokeQuality)

KEY_DIGITS: int = 16


class RegistrationCache:
    def __init__(self, root: Path, font: str, key: str) -> None:
        self.directory = root / font / key
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(config: RegistrationConfig, template_file: Path, font: FontSpec, font_file: Path) -> str:
        record = dict(config=dataclasses.asdict(config), template_sha256=RegistrationCache._sha256(template_file),
                      font_sha256=RegistrationCache._sha256(font_file), font_number=font.font_number,
                      variation=[list(v) for v in font.variation])
        text = json.dumps(record, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:KEY_DIGITS]

    def path(self, char: str) -> Path:
        return self.directory / f"U+{ord(char):04X}.npz"

    def contains(self, char: str) -> bool:
        return self.path(char).is_file()

    def load(self, char: str) -> RegistrationResult:
        """The stored result; `FileNotFoundError` when the entry is missing."""
        with np.load(self.path(char)) as stored:
            report = RegistrationCache._report(json.loads(str(stored["report"])))
            glyph = RegistrationCache._glyph(stored, "glyph", report.char, report.font)
            mapped_font = str(json.loads(str(stored["mapped_font"]))) if "mapped_font" in stored.files else ""
            mapped = RegistrationCache._glyph(stored, "mapped", report.char, mapped_font)
        return RegistrationResult(glyph=glyph, mapped_template=mapped, report=report)

    def save(self, result: RegistrationResult) -> None:
        arrays: dict[str, np.ndarray] = dict(report=np.array(json.dumps(dataclasses.asdict(result.report))))
        for prefix, glyph in (("glyph", result.glyph), ("mapped", result.mapped_template)):
            if glyph is None:
                continue
            arrays[f"{prefix}_strokes"] = np.array(len(glyph.strokes))
            for k, stroke in enumerate(glyph.strokes):
                arrays[f"{prefix}_outline_{k}"] = np.asarray(stroke.outline, dtype=np.float64)
                arrays[f"{prefix}_median_{k}"] = np.asarray(stroke.median, dtype=np.float64)
        if result.mapped_template is not None:
            arrays["mapped_font"] = np.array(json.dumps(result.mapped_template.font))
        target = self.path(result.report.char)
        temporary = target.with_name(f"{target.stem}.{os.getpid()}.tmp")
        with open(temporary, "wb") as f:
            np.savez(f, **arrays)
        os.replace(temporary, target)

    @staticmethod
    def _glyph(stored: np.lib.npyio.NpzFile, prefix: str, char: str, font: str) -> Glyph | None:
        if f"{prefix}_strokes" not in stored.files:
            return None
        count = int(stored[f"{prefix}_strokes"])
        strokes = tuple(GlyphStroke(outline=np.array(stored[f"{prefix}_outline_{k}"]),
                                    median=np.array(stored[f"{prefix}_median_{k}"])) for k in range(count))
        return Glyph(char=char, font=font, strokes=strokes)

    @staticmethod
    def _report(record: dict[str, Any]) -> RegistrationReport:
        values = dict(record)
        strokes = tuple(StrokeQuality(**q) for q in values.pop("strokes"))
        return RegistrationReport(strokes=strokes, **values)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
