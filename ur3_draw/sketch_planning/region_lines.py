"""Hatch lines of one loop step inside its region, each with the force band it lies in.

`RegionLines(max_gap, inset, coverage_area).lines(step, regions, zones, target, placement)` -> tuple of `RegionLine`
(points (2, 2) painter m [start, end], band index into `regions.forces`); `regions` is the step's `StepRegions`
(region and force bands on the target grid):
1. Components: the 8-connected components of the region; components smaller than `coverage_area` (m^2) are dropped.
   A component's width is sqrt(12) x the standard deviation of its pixel centres across its long axis (the principal
   axis of their covariance; the width of a uniform strip).
2. Narrow components (width <= 2 spacings): max(1, round(width / spacing)) lines along the long axis, one spacing
   apart and centred on the component's centroid.
3. Wide components: the lines of the step's layer (turn, spacing, offset) on each direction zone's lattice, clipped to
   the wide components (`Hatching.lines` with the region as tone and threshold 0.5: runs, gaps up to `max_gap`
   bridged, runs shorter than the step's `min_length` dropped, ends at the region's border shortened by `inset`).
   Each (direction zone, force band) pair is passed to `Hatching` as a zone of its own with the zone's angle, so a
   line is cut where the band changes, without shortening (the zone-border rule of `Hatching`), and continues on
   the same lattice in the next band: one line, two strokes at two forces. A run's band is the band at its
   midpoint. A wide component that no run crosses gets one line along its long axis.
5. Bands of axis lines: the band most of the component's pixels have.
4. An axis line is the longest stretch of the line inside its component, shortened by `inset` at both ends, kept from
   the step's `min_length`.
Every line is one stroke; nothing is joined.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.sketch_planning.force_regions import StepRegions
from ur3_draw.sketch_planning.hatch_directions import DirectionZones
from ur3_draw.sketch_planning.hatching import HatchLayer, Hatching
from ur3_draw.sketch_planning.loop_schedule import LoopStep

EIGHT_CONNECTED: np.ndarray = np.ones((3, 3), dtype=bool)
SAMPLE_PX: float = 0.5  # px between samples along axis lines and when rasterising runs
WIDTH_FACTOR: float = float(np.sqrt(12.0))


@dataclass(frozen=True)
class RegionLine:
    points: np.ndarray  # (2, 2) painter m
    band: int  # index into the step's forces


class MaskHatching(Hatching):
    """`Hatching` of one layer whose tone is a given mask (1 inside, 0 outside) on the target grid."""

    def __init__(self, mask: np.ndarray, layer: HatchLayer, min_length: float, max_gap: float, inset: float) -> None:
        super().__init__(1.0, (0.5,), (replace(layer, level=0),), min_length, max_gap, inset, 0.0, 0)
        self.mask = mask.astype(np.float64)

    def tone(self, target: TargetImage, placement: GlyphPlacement) -> np.ndarray:
        return self.mask


class RegionLines:
    def __init__(self, max_gap: float, inset: float, coverage_area: float) -> None:
        if max_gap < 0.0 or inset < 0.0 or coverage_area < 0.0:
            raise ValueError("max_gap, inset and coverage_area must be non-negative")
        self.max_gap = max_gap
        self.inset = inset
        self.coverage_area = coverage_area

    def lines(self, step: LoopStep, regions: StepRegions, zones: DirectionZones, target: TargetImage,
              placement: GlyphPlacement) -> tuple[RegionLine, ...]:
        region = regions.region
        bands = len(regions.forces)
        side = float(max(target.shape))
        px_per_m = side / placement.size
        spacing_px = step.spacing * px_per_m
        min_px = step.min_length * px_per_m
        inset_px = self.inset * px_per_m
        labels, _ = ndimage.label(region, structure=EIGHT_CONNECTED)
        wide = np.zeros(region.shape, dtype=bool)
        wide_parts: list[tuple[int, tuple[slice, slice], np.ndarray, np.ndarray]] = []
        out: list[RegionLine] = []
        for k, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            component = labels[box] == k
            if component.sum() < self.coverage_area * px_per_m * px_per_m:
                continue
            origin = (box[0].start, box[1].start)
            width, axis, centre = RegionLines._shape(component, origin)
            if width <= 2.0 * spacing_px:
                count = max(1, int(round(width / spacing_px)))
                band = RegionLines._majority(regions.band[box][component], bands)
                for line in RegionLines._axis_lines(component, origin, axis, centre, count, spacing_px, min_px,
                                                    inset_px):
                    out.append(RegionLine(points=placement.to_painter(line / side), band=band))
            else:
                wide[box] |= component
                wide_parts.append((k, box, axis, centre))
        if wide_parts:
            layer = HatchLayer(level=0, turn_deg=step.turn_deg, spacing=step.spacing, offset=step.offset)
            banded = DirectionZones(labels=zones.labels * bands + np.clip(regions.band, 0, None),
                                    angles_deg=np.repeat(zones.angles_deg, bands),
                                    background=np.repeat(zones.background, bands), weight=zones.weight)
            runs = list(MaskHatching(wide, layer, step.min_length, self.max_gap, self.inset).lines(
                target, placement, 1.0, banded)[0])
            for run in runs:
                out.append(RegionLine(points=run, band=RegionLines._band_at(run, banded.labels, bands, placement, side)))
            crossed = RegionLines._crossed(runs, labels, placement, side)
            for k, box, axis, centre in wide_parts:
                if k in crossed:
                    continue
                component = labels[box] == k
                band = RegionLines._majority(regions.band[box][component], bands)
                for line in RegionLines._axis_lines(component, (box[0].start, box[1].start), axis, centre, 1,
                                                    spacing_px, min_px, inset_px):
                    out.append(RegionLine(points=placement.to_painter(line / side), band=band))
        return tuple(out)

    @staticmethod
    def _majority(band: np.ndarray, bands: int) -> int:
        return int(np.argmax(np.bincount(np.clip(band, 0, None), minlength=bands)))

    @staticmethod
    def _band_at(run: np.ndarray, labels: np.ndarray, bands: int, placement: GlyphPlacement, side: float) -> int:
        """Band of the (zone, band) label at the run's midpoint."""
        px_m = placement.size / side
        mid = 0.5 * (run[0] + run[-1])
        row = int(np.clip(np.floor((mid[0] - placement.top_left_xy[0]) / px_m), 0, labels.shape[0] - 1))
        col = int(np.clip(np.floor((mid[1] - placement.top_left_xy[1]) / px_m), 0, labels.shape[1] - 1))
        return int(labels[row, col] % bands)

    @staticmethod
    def _shape(component: np.ndarray, origin: tuple[int, int]) -> tuple[float, np.ndarray, np.ndarray]:
        """(width px, unit long axis (x, y), centroid (x, y) px) of a component (step 1)."""
        rows, cols = np.nonzero(component)
        x = cols + origin[1] + 0.5
        y = rows + origin[0] + 0.5
        centre = np.array([x.mean(), y.mean()])
        if rows.size < 3:
            return 1.0, np.array([1.0, 0.0]), centre
        values, vectors = np.linalg.eigh(np.cov(np.vstack([x, y])))
        return max(1.0, WIDTH_FACTOR * float(np.sqrt(max(values[0], 0.0)))), vectors[:, 1], centre

    @staticmethod
    def _axis_lines(component: np.ndarray, origin: tuple[int, int], axis: np.ndarray, centre: np.ndarray, count: int,
                    spacing_px: float, min_px: float, inset_px: float) -> list[np.ndarray]:
        """`count` lines (2, 2) image px (x, y) along `axis`, `spacing_px` apart, centred on `centre` (step 4)."""
        normal = np.array([-axis[1], axis[0]])
        rows, cols = np.nonzero(component)
        along = (np.column_stack([cols + origin[1] + 0.5, rows + origin[0] + 0.5]) - centre) @ axis
        t = np.arange(along.min() - 1.0, along.max() + 1.0 + SAMPLE_PX, SAMPLE_PX)
        lines = []
        for j in range(count):
            base = centre + (j - 0.5 * (count - 1)) * spacing_px * normal
            p = base + t[:, None] * axis
            r = np.floor(p[:, 1]).astype(np.int64) - origin[0]
            c = np.floor(p[:, 0]).astype(np.int64) - origin[1]
            valid = (r >= 0) & (r < component.shape[0]) & (c >= 0) & (c < component.shape[1])
            inside = np.zeros(len(t), dtype=bool)
            inside[valid] = component[r[valid], c[valid]]
            if not inside.any():
                continue
            edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
            a0, a1 = max(((t[a], t[b - 1]) for a, b in zip(edges[0::2], edges[1::2])), key=lambda s: s[1] - s[0])
            a0, a1 = a0 + inset_px, a1 - inset_px
            if a1 - a0 >= min_px:
                lines.append(np.array([base + a0 * axis, base + a1 * axis]))
        return lines

    @staticmethod
    def _crossed(runs: list[np.ndarray], labels: np.ndarray, placement: GlyphPlacement, side: float) -> set[int]:
        """Labels of the components that the runs (painter m) pass through."""
        px_m = placement.size / side
        height, width = labels.shape
        crossed: set[int] = set()
        for run in runs:
            image = np.column_stack([(run[:, 1] - placement.top_left_xy[1]) / px_m,
                                     (run[:, 0] - placement.top_left_xy[0]) / px_m])
            n = max(2, int(np.ceil(np.linalg.norm(image[1] - image[0]) / SAMPLE_PX)) + 1)
            points = image[0] + np.linspace(0.0, 1.0, n)[:, None] * (image[1] - image[0])
            rows = np.clip(np.floor(points[:, 1]).astype(np.int64), 0, height - 1)
            cols = np.clip(np.floor(points[:, 0]).astype(np.int64), 0, width - 1)
            crossed.update(int(v) for v in np.unique(labels[rows, cols]))
        return crossed
