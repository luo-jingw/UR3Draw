"""Grey-level target images for sketching and the protocol of their source records.

A `TargetImage` holds a square or rectangular darkness image: (H, W) float32 in [0, 1], 0 the paper white and 1
black, row 0 at the top. Image x (columns) runs to the right and image y (rows) down, the em-box convention of
`glyph_sources.glyph`, so a target placed with `GlyphPlacement` maps image x to painter +y and image y to painter +x
and appears upright in the top-down view of the paper.

`subject` is the part of the image to draw, (H, W) bool, or None when no subject has been selected (masks come from
a reviewed segmentation, `subject_review.py`, and are stored with the set, `target_set.py`). The darkness and subject
arrays are read-only after construction. `source` records how the image was made (a `TargetSource`:
`StillLifeSource` in `still_life.py`, `ImageFileSource` in `image_file.py`); `kind` names the record type in
`targets.json` (`target_set.py`).

`darkness_uint8()` is the stored form, round(255 darkness); `checksum()` is the SHA-256 of its bytes (row-major), the
checksum `targets.json` records.
"""

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class TargetSource(Protocol):
    @property
    def kind(self) -> str: ...


@dataclass(frozen=True, eq=False)
class TargetImage:
    name: str
    darkness: np.ndarray  # (H, W) float32 in [0, 1]; 0 paper white, 1 black; row 0 at the top
    source: TargetSource
    subject: np.ndarray | None = None  # (H, W) bool, the part to draw; None: no subject selected

    def __post_init__(self) -> None:
        d = self.darkness
        if d.ndim != 2 or d.dtype != np.float32:
            raise ValueError(f"darkness must be (H, W) float32, got {d.shape} {d.dtype}")
        if not np.all(np.isfinite(d)) or d.min() < 0.0 or d.max() > 1.0:
            raise ValueError("darkness must be finite and in [0, 1]")
        frozen = np.array(d, dtype=np.float32, copy=True)
        frozen.flags.writeable = False
        object.__setattr__(self, "darkness", frozen)
        if self.subject is not None:
            m = self.subject
            if m.shape != d.shape or m.dtype != np.bool_:
                raise ValueError(f"subject must be {d.shape} bool, got {m.shape} {m.dtype}")
            mask = np.array(m, dtype=bool, copy=True)
            mask.flags.writeable = False
            object.__setattr__(self, "subject", mask)

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) px."""
        return int(self.darkness.shape[0]), int(self.darkness.shape[1])

    def darkness_uint8(self) -> np.ndarray:
        """(H, W) uint8, round(255 darkness)."""
        return np.rint(self.darkness.astype(np.float64) * 255.0).astype(np.uint8)

    def checksum(self) -> str:
        """SHA-256 hex digest of `darkness_uint8()` (row-major bytes)."""
        return hashlib.sha256(np.ascontiguousarray(self.darkness_uint8()).tobytes()).hexdigest()
