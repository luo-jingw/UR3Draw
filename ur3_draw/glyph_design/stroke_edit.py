"""Edits of one stroke of a design, in em units, for an agent to apply by name instead of rewriting coordinates.

`StrokeEdit` (all return a new `StrokeSvg`; outline and median move together):
- `translate(stroke, dx, dy)`;
- `scale(stroke, fx, fy)`: about the outline's centroid;
- `rotate(stroke, degrees)`: about the outline's centroid, clockwise on screen (y down);
- `width(stroke, factor)`: each outline vertex moved along the line to its nearest point on the median, its distance
  times `factor` (thicker above 1, thinner below); the median stays;
- `reverse(stroke)`: the median's direction flipped (the brush writes the stroke the other way);
- `fit_to(stroke, place)`: the similarity transform (scale, rotation, shift) that puts the stroke's median ends on the
  median ends of `place` (e.g. a stroke borrowed from another glyph or font, put where this glyph's stroke was).
"""

import math

import numpy as np

from ur3_draw.glyph_design.stroke_svg import StrokeSvg


def _nearest_on_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None],
                0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(points[:, None, :] - proj, axis=-1)
    return proj[np.arange(len(points)), d.argmin(axis=1)]


class StrokeEdit:
    @staticmethod
    def translate(stroke: StrokeSvg, dx: float, dy: float) -> StrokeSvg:
        shift = np.array([dx, dy])
        return StrokeSvg(stroke.outline + shift, stroke.median + shift, stroke.label)

    @staticmethod
    def scale(stroke: StrokeSvg, fx: float, fy: float) -> StrokeSvg:
        c = stroke.outline.mean(axis=0)
        f = np.array([fx, fy])
        return StrokeSvg((stroke.outline - c) * f + c, (stroke.median - c) * f + c, stroke.label)

    @staticmethod
    def rotate(stroke: StrokeSvg, degrees: float) -> StrokeSvg:
        c = stroke.outline.mean(axis=0)
        a = math.radians(degrees)
        r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return StrokeSvg((stroke.outline - c) @ r.T + c, (stroke.median - c) @ r.T + c, stroke.label)

    @staticmethod
    def width(stroke: StrokeSvg, factor: float) -> StrokeSvg:
        near = _nearest_on_polyline(stroke.outline, stroke.median)
        return StrokeSvg(near + factor * (stroke.outline - near), stroke.median, stroke.label)

    @staticmethod
    def reverse(stroke: StrokeSvg) -> StrokeSvg:
        return StrokeSvg(stroke.outline, stroke.median[::-1].copy(), stroke.label)

    @staticmethod
    def fit_to(stroke: StrokeSvg, place: StrokeSvg) -> StrokeSvg:
        a0, a1 = stroke.median[0], stroke.median[-1]
        b0, b1 = place.median[0], place.median[-1]
        za, zb = complex(*(a1 - a0)), complex(*(b1 - b0))
        if abs(za) < 1e-12:
            raise ValueError("stroke median has coincident ends")
        k = zb / za

        def move(p: np.ndarray) -> np.ndarray:
            z = (p[:, 0] - a0[0] + 1j * (p[:, 1] - a0[1])) * k
            return np.stack([z.real + b0[0], z.imag + b0[1]], axis=1)

        return StrokeSvg(move(stroke.outline), move(stroke.median), stroke.label)
