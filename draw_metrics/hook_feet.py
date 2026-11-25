"""Feet of a glyph's hook strokes: the point at the bottom of a hook's bend where the brush turns into the hook, and
the end disc there (the foot disc of `docs/ur3_brush.md` -> Agent rounds with stroke programs).

Bends of a stroke's median (placed with the glyph's placement, painter m) are those of `HookTips.bends`
(`draw_metrics/hook_tips.py`): resampled every `RESAMPLE` m, the turn between the chords over `bend_window` before
and after a point, one bend per run of points turning by at least `bend_angle`, at its largest turn.

A stroke ends in a hook when it has a bend and its last bend lies at an arc fraction of at least `tail_fraction` of
the median (the hook is the short limb after it). Its foot is the point of the stroke's own outline furthest along
the limb's direction into that bend (the unit chord from the median point `bend_window` of arc before the bend to the
bend), among the outline vertices within `reach_em` em of the bend. The foot disc is the IoU of the ink against the
whole glyph mask in a disc of `END_RADIUS_EM` em around the foot (`stroke_end_overlap`, as the head and tail discs of
`GlyphDiagnostics`).

`HookFeet(settings).feet(glyph, placement)` -> per stroke the foot (2,) painter m, or None for a stroke without a
hook; `HookFeet.overlaps(ink_mask, glyph_mask, feet, raster, origin_xy, radius_px)` -> per stroke the foot disc IoU,
NaN without a foot. `HookFootSettings.default()`: bends from 45 deg over 2 mm, the last bend in the last quarter of
the median, feet within 0.1 em; on 永我心天风大 (Make Me a Hanzi, 7 cm) these are the five hook strokes 永 2, 我 3,
我 5, 心 2 and 风 2, with the feet of the agent rounds (`docs/ur3_brush.md` -> Agent rounds with stroke programs).
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.hook_tips import HookTips, HookTipSettings
from draw_metrics.stroke_end_overlap import stroke_end_overlap
from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

BEND_ANGLE_DEG: float = 45.0
BEND_WINDOW: float = 0.002  # m of arc before and after a median point
TAIL_FRACTION: float = 0.75  # least arc fraction of a hook's last bend
REACH_EM: float = 0.1  # outline vertices within this distance of the bend are foot candidates


@dataclass(frozen=True)
class HookFootSettings:
    bend_angle: float  # rad, least turn of a bend
    bend_window: float  # m of arc on each side of a median point
    tail_fraction: float  # in (0, 1], least arc fraction of the last bend of a hook stroke
    reach_em: float  # em, radius around the bend within which the foot is searched

    @staticmethod
    def default() -> "HookFootSettings":
        return HookFootSettings(bend_angle=float(np.radians(BEND_ANGLE_DEG)), bend_window=BEND_WINDOW,
                                tail_fraction=TAIL_FRACTION, reach_em=REACH_EM)


class HookFeet:
    def __init__(self, settings: HookFootSettings) -> None:
        if not 0.0 < settings.tail_fraction <= 1.0 or settings.reach_em <= 0.0:
            raise ValueError(f"tail_fraction in (0, 1] and reach_em > 0 required: {settings}")
        self.settings = settings
        self.bends = HookTips(HookTipSettings(bend_angle=settings.bend_angle, bend_window=settings.bend_window,
                                              offset_factor=1.0), 1)

    def feet(self, glyph: Glyph, placement: GlyphPlacement) -> tuple[np.ndarray | None, ...]:
        """Per stroke of `glyph` its foot, (2,) painter m, or None (module docstring)."""
        out: list[np.ndarray | None] = []
        for stroke in glyph.strokes:
            median = placement.to_painter(stroke.median)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(median, axis=0), axis=1))]
            total = float(arc[-1])
            bends = self.bends.bends(median)
            if total <= 0.0 or not bends or bends[-1] / total < self.settings.tail_fraction:
                out.append(None)
                continue
            s = bends[-1]
            point = self._at(median, arc, s)
            into = point - self._at(median, arc, s - self.settings.bend_window)
            into = into / np.linalg.norm(into)
            outline = placement.to_painter(stroke.outline)
            near = outline[np.linalg.norm(outline - point[None, :], axis=1) <= self.settings.reach_em * placement.size]
            out.append(near[int(np.argmax((near - point[None, :]) @ into))].copy())
        return tuple(out)

    @staticmethod
    def overlaps(ink_mask: np.ndarray, glyph_mask: np.ndarray, feet: tuple[np.ndarray | None, ...], raster: PaperRaster,
                 origin_xy: np.ndarray, radius_px: float) -> np.ndarray:
        """(S,) foot disc IoU per stroke (NaN without a foot): `stroke_end_overlap` of `ink_mask` against `glyph_mask`
        (the whole glyph) on the grid of `raster`, the feet placed at painter + `origin_xy` (the painter origin's world
        xy)."""
        out = np.full(len(feet), np.nan)
        for k, foot in enumerate(feet):
            if foot is not None:
                px = raster.world_to_px((foot + np.asarray(origin_xy, dtype=float))[None, :])
                out[k] = float(stroke_end_overlap(ink_mask, glyph_mask, px, radius_px).iou[0])
        return out

    @staticmethod
    def _at(median: np.ndarray, arc: np.ndarray, s: float) -> np.ndarray:
        return np.array([np.interp(s, arc, median[:, 0]), np.interp(s, arc, median[:, 1])])
