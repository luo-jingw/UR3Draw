"""A stroke to write: the target ink, the reference centreline and the start pose, plus the progress along the
reference that observations and termination use.

Canvas frame and raster as in `brush_stepper.py` (canvas mm; the target is a crop of a canvas-sized raster at the
stepper's px per mm, `target_box` = row0, col0, row1, col1, end-exclusive). The reference is a polyline in writing
direction, resampled every `REFERENCE_STEP_MM`; its arc length runs from 0 to `length_mm`. The start pose is in the
air (`START_HEIGHT_MM`) over the reference's first point.

Hindsight tasks (`StrokeTask.from_episode`) take the recorded ink of a random program as the target and the program's
contact path (belly centres of its pressed sub-steps) as the reference; their start pose is the program's own start
(`program_start=True`, so that replaying the program reproduces the target) or the default start over the
reference's first point (the start every other task has).

`stroke_width_mm(task, px_per_mm)`: twice the median distance (mm) from the reference points to the target's edge,
the target's typical width along the reference (at least `MIN_WIDTH_MM`).

`ProgressTracker`: the progress s (mm of arc) never decreases; each update projects a point (the contact while
pressed, otherwise the handle) onto the reference segments whose arc lies within [s - `BACK_MM`, s + `AHEAD_MM`] and
takes s = max(s, the arc length of the nearest projection). The task is done when s >= length - `END_TOL_MM`.
"""

from dataclasses import dataclass

import numpy as np

from scipy import ndimage

from ur3_draw.brush_learning.pose6 import vertical
from ur3_draw.brush_learning.transition_recorder import EpisodeTransitions

REFERENCE_STEP_MM: float = 1.0
START_HEIGHT_MM: float = 2.0
BACK_MM: float = 3.0
AHEAD_MM: float = 8.0
END_TOL_MM: float = 0.5
MIN_WIDTH_MM: float = 0.3


def resample(points: np.ndarray, step: float) -> np.ndarray:
    """(N, 2) polyline -> (M, 2) points every `step` mm of arc (first and last kept); consecutive duplicates
    dropped."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p = p[keep]
    if len(p) == 1:
        return p.copy()
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.arange(0.0, arc[-1], step)
    s = np.append(s, arc[-1]) if arc[-1] - s[-1] > 1e-9 else s
    return np.stack([np.interp(s, arc, p[:, 0]), np.interp(s, arc, p[:, 1])], axis=1)


@dataclass(frozen=True)
class StrokeTask:
    target: np.ndarray  # (h, w) bool crop
    target_box: np.ndarray  # (4,) int, canvas px
    reference: np.ndarray  # (M, 2) canvas mm, every REFERENCE_STEP_MM
    start: np.ndarray  # (6,) 6-axis pose (`pose6.py`)

    @property
    def length_mm(self) -> float:
        return float(np.linalg.norm(np.diff(self.reference, axis=0), axis=1).sum())

    def target_canvas(self, shape: tuple[int, int]) -> np.ndarray:
        out = np.zeros(shape, dtype=bool)
        b = self.target_box
        out[b[0]:b[2], b[1]:b[3]] = self.target
        return out

    @staticmethod
    def from_reference(target: np.ndarray, target_box: np.ndarray, reference: np.ndarray) -> "StrokeTask":
        ref = resample(reference, REFERENCE_STEP_MM)
        return StrokeTask(target=target, target_box=np.asarray(target_box, dtype=np.int64), reference=ref,
                          start=vertical(np.array([ref[0, 0], ref[0, 1], -START_HEIGHT_MM])))

    @staticmethod
    def from_episode(episode: EpisodeTransitions, program_start: bool) -> "StrokeTask":
        task = StrokeTask.from_reference(episode.mask, episode.mask_box, episode.contact_path)
        if not program_start:
            return task
        return StrokeTask(target=task.target, target_box=task.target_box, reference=task.reference,
                          start=np.asarray(episode.poses[0], dtype=float).copy())


def stroke_width_mm(task: StrokeTask, px_per_mm: float) -> float:
    dist = ndimage.distance_transform_edt(np.pad(task.target, 1))[1:-1, 1:-1] / px_per_mm
    rc = np.floor(task.reference[:, ::-1] * px_per_mm).astype(int) - task.target_box[:2]
    ok = (rc[:, 0] >= 0) & (rc[:, 0] < dist.shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < dist.shape[1])
    width = 2.0 * float(np.median(dist[rc[ok, 0], rc[ok, 1]])) if ok.any() else MIN_WIDTH_MM
    return max(MIN_WIDTH_MM, width)


class ProgressTracker:
    def __init__(self, reference: np.ndarray) -> None:
        self.reference = reference
        seg = np.linalg.norm(np.diff(reference, axis=0), axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.arc[-1])
        self.s = 0.0

    def reset(self) -> None:
        self.s = 0.0

    def update(self, point: np.ndarray) -> float:
        if len(self.reference) < 2:
            self.s = self.length
            return self.s
        lo = np.searchsorted(self.arc, self.s - BACK_MM, side="right") - 1
        hi = np.searchsorted(self.arc, self.s + AHEAD_MM, side="right")
        lo = max(lo, 0)
        hi = min(max(hi, lo + 1), len(self.reference) - 1)
        a = self.reference[lo:hi]
        b = self.reference[lo + 1:hi + 1]
        ab = b - a
        t = np.clip(((point - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        proj = a + t[:, None] * ab
        k = int(np.argmin(np.linalg.norm(proj - point, axis=1)))
        s = self.arc[lo + k] + t[k] * float(np.linalg.norm(ab[k]))
        self.s = max(self.s, float(s))
        return self.s

    def done(self) -> bool:
        return self.s >= self.length - END_TOL_MM

    def lookahead(self, count: int, spacing_mm: float) -> np.ndarray:
        """(count, 2) canvas mm: reference points at arc s + j * spacing, j = 0 ... count - 1, clamped to the end."""
        s = np.minimum(self.s + spacing_mm * np.arange(count), self.length)
        return np.stack([np.interp(s, self.arc, self.reference[:, 0]), np.interp(s, self.arc, self.reference[:, 1])],
                        axis=1)
