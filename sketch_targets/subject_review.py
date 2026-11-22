"""The subject of a sketch target: mask proposals, the review that picks the subject from them, and the mask it gives.

A subject mask says which part of a target is drawn (`TargetImage.subject`, `docs/sketch_targets.md` → Subjects).
Masks are proposed by a segmentation model (`MaskProposals`, made by `sam_proposals.SamProposals`, the only module that
needs torch), and a reviewer, an agent session reading the numbered overlays, picks the subject in a
`SubjectSelection`: the proposal ids that make it up and point prompts for parts the proposals miss or add.

`SubjectReview.load(path)` / `save(path, selections)` read and write the review record `subject_review.json` of a
target set: {"targets": [{"target", "mask_ids", "points": [[x px, y px, label], ...], "reviewer", "note"}, ...]},
label 1 adds the prompted region and 0 removes it.

`SubjectReview.compose(proposals, selection, added, removed)` -> (H, W) bool: the union of the selected proposals and
of `added` (the mask the label-1 prompts give, or None) with holes filled (`scipy.ndimage.binary_fill_holes`), minus
`removed` (label 0, or None), so that a label-0 prompt also removes background enclosed by the subject (the wall
between two tusks); a subject of no pixels raises `ValueError`.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class MaskProposals:
    masks: np.ndarray  # (M, H, W) bool, largest first; id = index
    scores: np.ndarray  # (M,) the model's predicted IoU of each mask


@dataclass(frozen=True)
class SubjectSelection:
    target: str
    mask_ids: tuple[int, ...]  # proposals joined into the subject
    points: tuple[tuple[float, float, int], ...]  # (x px, y px, 1 add / 0 remove) point prompts, image pixels
    reviewer: str  # who decided
    note: str  # why: what the subject is, what was added or removed


class SubjectReview:
    @staticmethod
    def load(path: Path) -> dict[str, SubjectSelection]:
        stored = json.loads(Path(path).read_text())
        out = {}
        for record in stored["targets"]:
            out[record["target"]] = SubjectSelection(
                target=record["target"], mask_ids=tuple(int(i) for i in record["mask_ids"]),
                points=tuple((float(x), float(y), int(label)) for x, y, label in record["points"]),
                reviewer=record["reviewer"], note=record["note"])
        return out

    @staticmethod
    def save(path: Path, selections: dict[str, SubjectSelection]) -> None:
        records = [dict(target=s.target, mask_ids=list(s.mask_ids), points=[list(p) for p in s.points],
                        reviewer=s.reviewer, note=s.note) for s in selections.values()]
        Path(path).write_text(json.dumps(dict(targets=records), indent=2) + "\n")

    @staticmethod
    def compose(proposals: MaskProposals, selection: SubjectSelection, added: np.ndarray | None,
                removed: np.ndarray | None) -> np.ndarray:
        count, height, width = proposals.masks.shape
        for i in selection.mask_ids:
            if not 0 <= i < count:
                raise ValueError(f"{selection.target}: mask id {i} not among {count} proposals")
        subject = np.zeros((height, width), dtype=bool)
        for i in selection.mask_ids:
            subject |= proposals.masks[i]
        if added is not None:
            subject |= added
        subject = ndimage.binary_fill_holes(subject)
        if removed is not None:
            subject &= ~removed
        if not subject.any():
            raise ValueError(f"{selection.target}: the subject has no pixels")
        return subject
