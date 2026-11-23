"""Backdrop hatching around a sketch's subject: straight lines along the subject's outline, outside it, stepping
outwards with growing gaps, shorter and lighter outwards.

`BackdropHatching(settings).strokes(subject, whole_goal, spacing, forces, min_line, placement, layer, pencil_layer)`
-> tuple of hatch `SketchStroke` (kind HATCH, `layer`), on the target grid of `subject` ((H, W) bool) and
`whole_goal` (the goal darkness of the whole image, `ToneGoal.whole`), with the forces of the grade of
`pencil_layer` (`PencilLayer`):
1. Outline: the subject opened with a disk of diameter `min_width` (`RegionMask.open`: parts thinner than that,
   such as a tripod's legs, get no backdrop of their own, but lines still stop at them), its components of at least
   `min_part` of the image, their outer boundary (level 0.5 of the mask blurred `outline_smooth` px,
   `skimage.measure.find_contours`) simplified into straight edges (`approximate_polygon`, tolerance
   `outline_tolerance`); edges shorter than `edge_min` get no lines. d(x) is the distance of x to those components.
2. Need: n(x) = min(whole_goal, one layer at the largest force at `spacing`) x clip(1 - d / `band`, 0, 1) outside
   the subject, 0 inside it: the background's tone, at most one layer, fading out over `band`.
3. Lines of an edge of length L (outward normal from the edge's middle): line j = 0, 1, ... at offset
   o_j = `first_gap` + `first_gap` (g + g^2 + ... + g^j), g = `gap_growth`, while o_j < `band`; parallel to the edge,
   of length (L + 2 `overhang` L) `shrink`^j x a factor in [1 - `length_jitter`, 1], centred on the edge's middle
   shifted along it by up to `shift_jitter` L (draws of a generator seeded `seed`, in edge order). A line is sampled
   every `SAMPLE` and kept where it is outside the subject, inside the image, n >= half the smallest force's layer at
   `spacing`, and |d - o_j| <= o_j - o_{j-1} (o_{-1} = 0): where its distance to the subject is about its own
   offset, so lines of neighbouring edges do not run into each other's band at concave corners. Each kept run of at
   least `min_line` is one straight stroke: sampled every `SAMPLE`, each sample segment takes the force whose layer
   at `spacing` has the darkness n at the segment's middle (`pencil_layer.force_for`), rounded to a multiple of
   `force_step` and clipped to [min, max] of `forces`; neighbouring segments of equal force are one segment, so the
   stroke has a vertex only where its force changes.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from skimage.measure import approximate_polygon, find_contours

from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.sketch_planning.pencil_layer import PencilLayer
from ur3_draw.sketch_planning.region_mask import RegionMask
from ur3_draw.sketch_planning.sketch_planner import HATCH, SketchStroke

SAMPLE: float = 0.001  # m, step of the force samples along a line
FINE: float = 0.00025  # m, step of the samples that decide where a line is kept


@dataclass(frozen=True)
class BackdropSettings:
    band: float  # m, distance from the subject over which the backdrop fades out
    min_part: float  # share of the image a subject component needs to get a backdrop
    min_width: float  # m, thinner parts of the subject get no backdrop
    outline_smooth: float  # px, blur of the component mask before its outline is traced
    outline_tolerance: float  # m, simplification of the outline into straight edges
    edge_min: float  # m, shorter edges get no lines
    first_gap: float  # m, offset of the first line and first gap
    gap_growth: float  # each gap outwards is this much larger than the one before
    shrink: float  # each line outwards is this much shorter
    overhang: float  # share of the edge length the first line reaches past each end of the edge
    length_jitter: float  # lines are shortened by up to this share
    shift_jitter: float  # lines are shifted along the edge by up to this share of the edge length
    seed: int
    force_step: float  # N, segment forces are rounded to multiples of it

    @staticmethod
    def default() -> "BackdropSettings":
        return BackdropSettings(band=0.01, min_part=0.01, min_width=0.003, outline_smooth=1.5, outline_tolerance=0.0008,
                                edge_min=0.0025, first_gap=0.0006, gap_growth=1.3, shrink=0.92, overhang=0.15,
                                length_jitter=0.15, shift_jitter=0.1, seed=7, force_step=0.5)


class BackdropHatching:
    def __init__(self, settings: BackdropSettings) -> None:
        s = settings
        if s.band <= 0.0 or s.first_gap <= 0.0 or s.gap_growth < 1.0 or not 0.0 < s.shrink <= 1.0:
            raise ValueError("band > 0, first_gap > 0, gap_growth >= 1 and 0 < shrink <= 1 required")
        self.settings = settings

    def strokes(self, subject: np.ndarray, whole_goal: np.ndarray, spacing: float, forces: tuple[float, ...],
                min_line: float, placement: GlyphPlacement, layer: int,
                pencil_layer: PencilLayer) -> tuple[SketchStroke, ...]:
        s = self.settings
        height, width = subject.shape
        side = float(max(subject.shape))
        px_per_m = side / placement.size
        body = RegionMask.open(subject, 0.5 * s.min_width * px_per_m)
        labels, count = ndimage.label(body)
        sizes = ndimage.sum(body, labels, np.arange(1, count + 1))
        backed = np.isin(labels, 1 + np.flatnonzero(sizes >= s.min_part * subject.size))
        distance = distance_transform_edt(~backed) / px_per_m
        layer_max = pencil_layer.line_integral(max(forces)) / spacing
        threshold = 0.5 * pencil_layer.line_integral(min(forces)) / spacing
        need = np.minimum(whole_goal, layer_max) * np.clip(1.0 - distance / s.band, 0.0, None) * ~subject
        rng = np.random.default_rng(s.seed)
        out: list[SketchStroke] = []
        for curve in find_contours(gaussian_filter(backed.astype(np.float64), s.outline_smooth), 0.5):
            polygon = approximate_polygon(curve, s.outline_tolerance * px_per_m)
            xy = np.column_stack([polygon[:, 1] + 0.5, polygon[:, 0] + 0.5])  # image px (x, y)
            for a, b in zip(xy[:-1], xy[1:]):
                length = float(np.linalg.norm(b - a))
                if length < s.edge_min * px_per_m:
                    continue
                u = (b - a) / length
                normal = np.array([-u[1], u[0]])
                probe = 0.5 * (a + b) + 3.0 * normal
                if backed[int(np.clip(probe[1], 0, height - 1)), int(np.clip(probe[0], 0, width - 1))]:
                    normal = -normal
                previous, offset, gap, j = 0.0, s.first_gap, s.first_gap, 0
                while offset < s.band:
                    line_length = length * (1.0 + 2.0 * s.overhang) * s.shrink ** j * (
                        1.0 - s.length_jitter * rng.uniform())
                    centre = (0.5 * (a + b) + s.shift_jitter * length * rng.uniform(-1.0, 1.0) * u
                              + offset * px_per_m * normal)
                    out += self._runs(centre, u, line_length, offset, offset - previous, need, distance, subject,
                                      spacing, forces, threshold, min_line, placement, px_per_m, side, layer,
                                      s.force_step, pencil_layer)
                    previous = offset
                    gap *= s.gap_growth
                    offset += gap
                    j += 1
        return tuple(out)

    @staticmethod
    def _runs(centre: np.ndarray, u: np.ndarray, length: float, offset: float, tolerance: float, need: np.ndarray,
              distance: np.ndarray, subject: np.ndarray, spacing: float, forces: tuple[float, ...],
              threshold: float, min_line: float, placement: GlyphPlacement, px_per_m: float, side: float,
              layer: int, force_step: float, pencil_layer: PencilLayer) -> list[SketchStroke]:
        """The kept runs of one line (step 3)."""
        height, width = subject.shape
        t = np.arange(-0.5 * length, 0.5 * length, FINE * px_per_m)
        if len(t) < 2:
            return []
        pts = centre + t[:, None] * u
        rc = np.vstack([pts[:, 1] - 0.5, pts[:, 0] - 0.5])
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < width) & (pts[:, 1] >= 0) & (pts[:, 1] < height)
        outside = map_coordinates(subject.astype(np.float64), rc, order=0, mode="nearest") < 0.5
        own = np.abs(map_coordinates(distance, rc, order=1, mode="nearest") - offset) <= tolerance
        keep = inside & outside & own & (map_coordinates(need, rc, order=1, mode="nearest") >= threshold)
        out = []
        edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
        for i0, i1 in zip(edges[0::2], edges[1::2]):
            if (t[i1 - 1] - t[i0]) / px_per_m < min_line:
                continue
            ts = np.r_[np.arange(t[i0], t[i1 - 1], SAMPLE * px_per_m), t[i1 - 1]]
            run = centre + ts[:, None] * u
            mid = 0.5 * (run[:-1] + run[1:])
            segment_need = map_coordinates(need, np.vstack([mid[:, 1] - 0.5, mid[:, 0] - 0.5]), order=1,
                                           mode="nearest")
            sampled = [float(np.clip(force_step * round(pencil_layer.force_for(n * spacing) / force_step), min(forces),
                                     max(forces))) for n in segment_need]
            points, segment_forces = [run[0]], []
            for end, force in zip(run[1:], sampled):
                if segment_forces and force == segment_forces[-1]:
                    points[-1] = end
                else:
                    points.append(end)
                    segment_forces.append(force)
            out.append(SketchStroke(kind=HATCH, layer=layer, points=placement.to_painter(np.array(points) / side),
                                    forces=tuple(segment_forces)))
        return out
