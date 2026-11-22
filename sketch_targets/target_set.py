"""Named sets of targets on disk.

`TargetSet(root)` keeps each set in `<root>/<name>/` (the repository's sets are under `data/sketch_targets/`):

- `<target name>.png`: 8-bit greyscale PNG of `TargetImage.darkness_uint8()`, i.e. darkness, 0 paper white and 255
  black (the PNG shows the target inverted);
- `targets.json`: the set name and, per target in order, its name, file, shape, the SHA-256 of the darkness bytes
  (`TargetImage.checksum()`) and its source record (`kind` plus the fields of `StillLifeSource`, with the
  `StillLifeSettings`, or of `ImageFileSource`).

`save(name, targets)` writes a new set and raises `FileExistsError` when `<root>/<name>/` exists. `load(name)` reads
it back in the saved order, checks every PNG against its recorded checksum (`ValueError` on a mismatch) and returns
targets whose darkness is the stored uint8 / 255, i.e. the saved darkness quantised to 1/255, with their subject
masks where the set records them.

`set_subjects(name, subjects)` records subject masks ({target name: (H, W) bool}) of targets of an existing set:
`<target name>.subject.png` (8-bit, 255 inside the subject) and, in the target's `targets.json` record,
`subject: {"file", "sha256"}` (SHA-256 of the PNG's uint8 bytes, row-major); it replaces earlier masks of those
targets and leaves the others as they are. Unknown target names or masks of another shape raise `ValueError`.
"""

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sketch_targets.image_file import ImageFileSource
from sketch_targets.still_life import StillLifeSettings, StillLifeSource
from sketch_targets.target_image import TargetImage, TargetSource

TARGETS_FILE: str = "targets.json"
NAME_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9_.-]+")


class TargetSet:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def directory(self, name: str) -> Path:
        return self.root / name

    def save(self, name: str, targets: list[TargetImage]) -> Path:
        """Writes the set `name`; returns its directory."""
        names = [t.name for t in targets]
        for n in [name] + names:
            if not NAME_PATTERN.fullmatch(n):
                raise ValueError(f"name {n!r} is not of the form {NAME_PATTERN.pattern}")
        if len(set(names)) != len(names):
            raise ValueError("target names in a set must be unique")
        directory = self.directory(name)
        directory.mkdir(parents=True, exist_ok=False)
        records = []
        for target in targets:
            file = f"{target.name}.png"
            Image.fromarray(target.darkness_uint8(), mode="L").save(directory / file)
            height, width = target.shape
            records.append(dict(name=target.name, file=file, height=height, width=width,
                                sha256=target.checksum(), source=self._source_record(target.source)))
        text = json.dumps(dict(name=name, targets=records), indent=2)
        (directory / TARGETS_FILE).write_text(text + "\n")
        return directory

    def set_subjects(self, name: str, subjects: dict[str, np.ndarray]) -> None:
        directory = self.directory(name)
        stored = json.loads((directory / TARGETS_FILE).read_text())
        records = {record["name"]: record for record in stored["targets"]}
        for target_name, mask in subjects.items():
            if target_name not in records:
                raise ValueError(f"set {name!r} has no target {target_name!r}")
            record = records[target_name]
            if mask.shape != (record["height"], record["width"]) or mask.dtype != np.bool_:
                raise ValueError(f"{target_name}: subject must be ({record['height']}, {record['width']}) bool")
            stored_mask = np.where(mask, 255, 0).astype(np.uint8)
            file = f"{target_name}.subject.png"
            Image.fromarray(stored_mask, mode="L").save(directory / file)
            record["subject"] = dict(file=file, sha256=TargetSet._mask_checksum(stored_mask))
        (directory / TARGETS_FILE).write_text(json.dumps(stored, indent=2) + "\n")

    def load(self, name: str) -> list[TargetImage]:
        directory = self.directory(name)
        stored = json.loads((directory / TARGETS_FILE).read_text())
        targets = []
        for record in stored["targets"]:
            with Image.open(directory / record["file"]) as image:
                darkness_uint8 = np.asarray(image.convert("L"), dtype=np.uint8)
            subject = None
            if "subject" in record:
                with Image.open(directory / record["subject"]["file"]) as image:
                    stored_mask = np.asarray(image.convert("L"), dtype=np.uint8)
                if TargetSet._mask_checksum(stored_mask) != record["subject"]["sha256"]:
                    raise ValueError(f"{directory / record['subject']['file']}: checksum differs from {TARGETS_FILE}")
                subject = stored_mask > 127
            target = TargetImage(name=record["name"], darkness=darkness_uint8.astype(np.float32) / np.float32(255.0),
                                 source=self._source(record["source"]), subject=subject)
            if target.checksum() != record["sha256"]:
                raise ValueError(f"{directory / record['file']}: checksum differs from {TARGETS_FILE}")
            targets.append(target)
        return targets

    @staticmethod
    def _mask_checksum(stored_mask: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(stored_mask).tobytes()).hexdigest()

    @staticmethod
    def _source_record(source: TargetSource) -> dict[str, Any]:
        if not isinstance(source, (StillLifeSource, ImageFileSource)):
            raise TypeError(f"unknown target source {type(source).__name__}")
        return dict(kind=source.kind, **dataclasses.asdict(source))

    @staticmethod
    def _source(record: dict[str, Any]) -> TargetSource:
        fields = {k: v for k, v in record.items() if k != "kind"}
        if record["kind"] == "still_life":
            settings = StillLifeSettings(**TargetSet._tuples(fields["settings"]))
            return StillLifeSource(seed=int(fields["seed"]), settings=settings)
        if record["kind"] == "image_file":
            return ImageFileSource(**TargetSet._tuples(fields))
        raise ValueError(f"unknown target source kind {record['kind']!r}")

    @staticmethod
    def _tuples(fields: dict[str, Any]) -> dict[str, Any]:
        """JSON lists back to the tuples of the frozen dataclasses."""
        return {k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}
