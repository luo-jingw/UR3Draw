"""Stroke-end technique of one glyph stroke: the contact rows of its entry (起笔), body (行笔) and exit (收笔).

`StrokeTechniquePlanner(settings).plan(samples, ends, em, planner, model)` -> `StrokeTechnique`.

Inputs:
- `samples`: `StrokeProfiler.samples` of the stroke with its extended median (`StrokeEnds.median`) in the UR3 painter
  frame: N samples evenly spaced in arc length, sample 0 at the head end and N - 1 at the tail end of the extended
  median; s_k is the arc length of sample k and L = s_(N-1);
- `ends`: `StrokeEndAnalyzer.analyze` of the stroke (em box);
- `em`: the em box side (m), which converts the em half-widths of `ends` to metres; b = `ends.body_half_width` em.

Body: every sample 0, ..., N - 1, written forward, one row each. The width inversion along the body tapers the depth
into the ends, where the half-width falls to 0 on the outline.

Path (`path`), as sample indices:
- entry `EXPOSED` (露锋): no entry samples and no press.
- entry `HIDDEN` (藏锋, 逆锋起笔): the touch-down sample q is the sample nearest to s = `reverse_length` b; the entry
  samples are q, q - 1, ..., 1 (the reverse move back to the head end; none when q = 0). The press sample p is the
  sample nearest to s = `ends.head_half_width` em (the centre of the largest disc that touches the head end).
- exit `TAPERED` (出锋): the hold sample is N - 1; no return samples.
- exit `RETURNING` (回锋): the hold sample t is the sample nearest to s = L - `ends.tail_half_width` em (the centre of
  the end cap); the return samples are N - 2, ..., r with r the sample nearest to s = L - `return_length` b (none when
  r = N - 1).
The ends of every status use these rules from the end points of `ends.median`: `EXTENDED` and `ON_OUTLINE` ends lie on
the outline; `OUTSIDE` ends are the original median end just outside it; `FOLDS_BACK` ends are the original median
end inside the stroke, so the stroke beyond them is not written.

Depths: the press planner inverts the widths along the written path, the entry samples followed by the body samples
(`PressPlanner.profile` of those samples), so its bristle simulation starts at the touch-down and runs through the
reverse move of a `HIDDEN` entry before the body, as `BrushInk` advances the bristles on these rows. Rows held in
place (press, dwell, hold) do not move the tip and do not turn the bristles. With d_k the inverted depth of body
sample k along the written path and D_k = max(d_k, `contact_depth`):
- entry rows (before the body): the touch-down and the reverse samples at `contact_depth`;
- body rows: sample k at D_k, so the brush stays on the paper at an end on the outline; held rows follow the row of
  their sample:
  - `HIDDEN` press at p: d_h = min(`head_factor` d_p, `max_depth`); n = ceil(|d_h - D_p| / `press_step`) rows from
    D_p to d_h (row j at D_p + (d_h - D_p) j / n), then `head_dwell_rows` rows at d_h;
  - hold at the hold sample h: `tail_hold_rows` rows at D_h;
- exit rows (after the body): the return samples, row j of n at D_k (1 - j / n) for its sample k, so the depth
  falls to 0 while the tip moves back along the stroke.
"""

from dataclasses import dataclass, replace

import numpy as np

from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush_planning.press_planner import PressPlanner, PressProfile
from ur3_draw.brush_planning.stroke_ends import EntryKind, ExitKind, StrokeEnds
from ur3_draw.brush_planning.stroke_profile import StrokeSamples


@dataclass(frozen=True)
class TechniqueSettings:
    contact_depth: float  # m, depth of the touch-down and reverse rows, and the least body depth
    press_step: float  # m per row of the HIDDEN press from the body depth to the head depth
    reverse_length: float  # body half-widths from the head end to the HIDDEN touch-down
    head_factor: float  # HIDDEN head depth / the inverted depth at the press sample
    head_dwell_rows: int  # rows held at the HIDDEN head depth
    return_length: float  # body half-widths of the RETURNING move back from the tail end
    tail_hold_rows: int  # rows held at the hold sample (TAPERED: the tail end; RETURNING: the end cap's centre)

    @staticmethod
    def default() -> "TechniqueSettings":
        return TechniqueSettings(contact_depth=0.001, press_step=0.0005, reverse_length=0.0, head_factor=1.0,
                                 head_dwell_rows=2, return_length=0.0, tail_hold_rows=4)


@dataclass(frozen=True)
class TechniqueRows:
    xy: np.ndarray  # (K, 2) painter m
    depth: np.ndarray  # (K,) m, planned press depth


@dataclass(frozen=True)
class TechniquePath:
    """Sample indices of one stroke's technique, into the samples over the extended median."""
    entry_kind: EntryKind
    exit_kind: ExitKind
    entry: np.ndarray  # (Ke,) int, the HIDDEN touch-down and reverse samples before the body; empty for EXPOSED
    press: int | None  # HIDDEN press sample; None for EXPOSED
    hold: int  # hold sample: N - 1 (TAPERED) or the end cap's centre (RETURNING)
    returning: np.ndarray  # (Kr,) int, the RETURNING return samples after the body; empty for TAPERED

    def written(self, samples: int) -> np.ndarray:
        """(Ke + samples,) int, the entry samples, then the `samples` body samples."""
        return np.concatenate([self.entry, np.arange(samples)]).astype(np.int64)


@dataclass(frozen=True)
class StrokeTechnique:
    path: TechniquePath
    samples: StrokeSamples  # the body samples: every sample over the extended median
    profile: PressProfile  # of the body samples along the written path; `depth` is the depth of their rows
    entry: TechniqueRows  # rows before the body, from the touch-down; empty for EXPOSED
    body: TechniqueRows  # the body samples' rows with the press and hold rows after the rows of their samples
    sample_rows: np.ndarray  # (N,) int, position of each body sample's row in `body`
    exit: TechniqueRows  # rows after the body; empty for TAPERED. The brush rises from the stroke's last row


class StrokeTechniquePlanner:
    def __init__(self, settings: TechniqueSettings) -> None:
        if settings.contact_depth <= 0.0 or settings.press_step <= 0.0:
            raise ValueError(f"contact_depth and press_step must be positive: {settings}")
        if settings.reverse_length < 0.0 or settings.return_length < 0.0 or settings.head_factor <= 0.0:
            raise ValueError(f"negative length or non-positive head factor: {settings}")
        if settings.head_dwell_rows < 0 or settings.tail_hold_rows < 0:
            raise ValueError(f"negative row count: {settings}")
        self.settings = settings

    def plan(self, samples: StrokeSamples, ends: StrokeEnds, em: float, planner: PressPlanner,
             model: BrushFootprintModel) -> StrokeTechnique:
        path = self.path(samples, ends, em)
        written = path.written(len(samples.xy))
        profile = planner.profile(StrokeSamples(xy=samples.xy[written], half_width=samples.half_width[written]),
                                  model)
        k = len(path.entry)
        inverted = PressProfile(depth=profile.depth[k:], target_width=profile.target_width[k:],
                                heading=profile.heading[k:], bristle_dir=profile.bristle_dir[k:],
                                width_per_depth=profile.width_per_depth[k:], clipped=profile.clipped[k:])
        depth = np.maximum(inverted.depth, self.settings.contact_depth)
        body, sample_rows = self.body_rows(samples, path, inverted, depth, planner.config.max_depth)
        return StrokeTechnique(path=path, samples=samples, profile=replace(inverted, depth=depth),
                               entry=self.entry_rows(samples, path), body=body, sample_rows=sample_rows,
                               exit=self.exit_rows(samples, path, depth))

    def path(self, samples: StrokeSamples, ends: StrokeEnds, em: float) -> TechniquePath:
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.asarray(samples.xy, dtype=float), axis=0), axis=1))]
        b = ends.body_half_width * em
        s = self.settings
        entry = np.zeros(0, dtype=np.int64)
        press = None
        if ends.entry is EntryKind.HIDDEN:
            touch = StrokeTechniquePlanner._nearest(arc, s.reverse_length * b)
            entry = np.arange(touch, 0, -1, dtype=np.int64)
            press = StrokeTechniquePlanner._nearest(arc, ends.head_half_width * em)
        last = len(arc) - 1
        hold = last
        returning = np.zeros(0, dtype=np.int64)
        if ends.exit is ExitKind.RETURNING:
            hold = StrokeTechniquePlanner._nearest(arc, arc[-1] - ends.tail_half_width * em)
            end = StrokeTechniquePlanner._nearest(arc, arc[-1] - s.return_length * b)
            returning = np.arange(last - 1, end - 1, -1, dtype=np.int64)
        return TechniquePath(entry_kind=ends.entry, exit_kind=ends.exit, entry=entry, press=press, hold=hold,
                             returning=returning)

    def entry_rows(self, samples: StrokeSamples, path: TechniquePath) -> TechniqueRows:
        """The touch-down and reverse rows at `contact_depth`."""
        return TechniqueRows(xy=np.asarray(samples.xy, dtype=float)[path.entry],
                             depth=np.full(len(path.entry), self.settings.contact_depth))

    def body_rows(self, samples: StrokeSamples, path: TechniquePath, inverted: PressProfile, depth: np.ndarray,
                  max_depth: float) -> tuple[TechniqueRows, np.ndarray]:
        """The body rows (`depth` per sample, then the press and hold rows of their samples) and the position of each
        sample's row among them; `inverted`: the profile before the `contact_depth` floor."""
        s = self.settings
        held = [np.zeros(0) for _ in range(len(depth))]
        if path.press is not None:
            k = path.press
            head = min(s.head_factor * float(inverted.depth[k]), max_depth)
            n = int(np.ceil(abs(head - depth[k]) / s.press_step - 1e-9))
            press = depth[k] + (head - depth[k]) * np.arange(1, n + 1) / max(n, 1)
            held[k] = np.concatenate([press, np.full(s.head_dwell_rows, head)])
        held[path.hold] = np.concatenate([held[path.hold], np.full(s.tail_hold_rows, depth[path.hold])])
        counts = 1 + np.array([len(h) for h in held], dtype=np.int64)
        xy = np.repeat(np.asarray(samples.xy, dtype=float), counts, axis=0)
        rows_depth = np.concatenate([np.r_[d, h] for d, h in zip(depth, held)])
        return TechniqueRows(xy=xy, depth=rows_depth), np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)

    def exit_rows(self, samples: StrokeSamples, path: TechniquePath, depth: np.ndarray) -> TechniqueRows:
        """The return rows; `depth`: the depth of the body samples' rows."""
        n = len(path.returning)
        falling = depth[path.returning] * (1.0 - np.arange(1, n + 1) / max(n, 1))
        return TechniqueRows(xy=np.asarray(samples.xy, dtype=float)[path.returning], depth=falling)

    @staticmethod
    def _nearest(arc: np.ndarray, s: float) -> int:
        """Index of the sample whose arc length is nearest to `s`, clipped to [0, L]."""
        return int(np.argmin(np.abs(arc - min(max(s, 0.0), float(arc[-1])))))
