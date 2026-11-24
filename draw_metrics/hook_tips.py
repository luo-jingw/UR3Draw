"""Hook tips of a glyph's strokes: the stations at which the automatic correction (`AutoCorrection`,
`draw_metrics/glyph_diagnostics.py`) damps its offset correction.

Bends of a stroke's median (the glyph's median placed with the glyph's placement, painter m): the median is resampled
every `RESAMPLE` m of arc; the turn at a point at arc length s is the angle between the chords from the point at
s - `bend_window` to it and from it to the point at s + `bend_window` (points within `bend_window` of either end have
none); a run of consecutive points turning by at least `bend_angle` gives one bend, at its largest turn.

Stations: K points at the arc-length fractions j / (K - 1) of the median (the stations of `StrokeAdjustment` and
`GlyphDiagnostics`). The tail station (j = K - 1) of a stroke is a hook tip when a bend lies between it and the station
before it (arc fraction of the bend >= (K - 2) / (K - 1)): the stroke ends in a hook shorter than one station interval,
and the offset of the tail station moves the hook across its bend. No other station is a hook tip; with K = 1 none is.

`HookTips(settings, stations)`:
- `stations(glyph, placement)` -> one (K,) bool array per stroke of the glyph, True at its hook-tip stations;
- `settings.offset_factor` multiplies the automatic correction's offset gain at hook-tip stations (0: their offsets
  are kept; 1: corrected as at every other station).
"""

from dataclasses import dataclass

import numpy as np

from glyph_sources.glyph import Glyph
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

RESAMPLE: float = 0.0001  # m of arc between the resampled median points


@dataclass(frozen=True)
class HookTipSettings:
    bend_angle: float  # rad, least turn of a hook's bend
    bend_window: float  # m of arc before and after a median point over which its turn is measured
    offset_factor: float  # in [0, 1], multiplies the automatic correction's offset gain at hook-tip stations


class HookTips:
    def __init__(self, settings: HookTipSettings, stations: int) -> None:
        if not 0.0 < settings.bend_angle <= np.pi or settings.bend_window <= 0.0:
            raise ValueError(f"bend_angle in (0, pi] and bend_window > 0 required: {settings}")
        if not 0.0 <= settings.offset_factor <= 1.0:
            raise ValueError(f"offset_factor in [0, 1] required: {settings}")
        if stations < 1:
            raise ValueError(f"stations {stations}")
        self.settings = settings
        self.station_count = stations

    def stations(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray, ...]:
        """Per stroke of `glyph`, (K,) bool: True at its hook-tip stations (module docstring)."""
        k = self.station_count
        out = []
        for stroke in glyph.strokes:
            tips = np.zeros(k, dtype=bool)
            if k >= 2:
                median = placement.to_painter(stroke.median)
                length = float(np.sum(np.linalg.norm(np.diff(median, axis=0), axis=1)))
                last = (k - 2) / (k - 1)
                tips[-1] = length > 0.0 and any(s / length >= last for s in self.bends(median))
            out.append(tips)
        return tuple(out)

    def bends(self, median: np.ndarray) -> list[float]:
        """Arc lengths (m) of the bends of a median polyline `median` (M, 2) m (module docstring)."""
        window = self.settings.bend_window
        median = np.asarray(median, dtype=float)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))]
        total = float(arc[-1])
        if total <= 2.0 * window:
            return []
        s = np.arange(window, total - window + 1e-12, RESAMPLE)

        def at(t: np.ndarray) -> np.ndarray:
            return np.stack([np.interp(t, arc, median[:, 0]), np.interp(t, arc, median[:, 1])], axis=1)

        p = at(s)
        into, out = p - at(s - window), at(s + window) - p
        turn = np.abs(np.arctan2(into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0], (into * out).sum(axis=1)))
        above = turn >= self.settings.bend_angle
        bends = []
        i = 0
        while i < len(s):
            if not above[i]:
                i += 1
                continue
            end = i
            while end + 1 < len(s) and above[end + 1]:
                end += 1
            bends.append(float(s[i + int(np.argmax(turn[i:end + 1]))]))
            i = end + 1
        return bends
