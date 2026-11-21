"""Hatch direction zones of a target from its contour polylines.

`HatchDirections(sigma, min_weight, background_deg, bin_deg, min_zone_area, grid_step).zones(contours, target,
placement)` -> `DirectionZones` on the target's pixel grid:

1. Contour segments: consecutive vertices of every polyline (painter m) mapped to target image px (the inverse of the
   placement of `ContourLines`: image x = (painter y - top-left y) / px, image y = (painter x - top-left x) / px, px =
   `placement.size` / max(H, W)). A segment from (x0, y0) to (x1, y1) has the view angle a = atan2(-(y1 - y0),
   x1 - x0) (counter-clockwise from view right = image +x; view up = image -y, the convention of `HatchLayer`) and
   length L (mm on the paper).
2. Field: at the centres of cells of `grid_step` px, the sum (in blocks of `SEGMENT_CHUNK` segments) over segments of L exp(-d^2 / (2 sigma^2)) (cos 2a,
   sin 2a), d the distance (mm) from the cell centre to the segment, and the weight W = the same sum without the
   vector. Doubled angles make a and a + 180 degrees equal. The cell values are interpolated bilinearly to every
   pixel centre (`scipy.ndimage.zoom` order 1 on the cell grid extended by one cell, edge values held).
3. Background: pixels with W < `min_weight` (mm of contour length at distance 0) take the angle `background_deg`;
   other pixels take the base angle a = atan2(v_y, v_x) / 2 of their summed vector v, in [0, 180).
4. Bins: contour pixels are binned by floor(a / `bin_deg`) (mod 180 / bin_deg); background pixels form one more bin.
   Zones are the 4-connected components of equal bins. A zone smaller than `min_zone_area` (mm^2) joins the zone that
   holds most of the pixels of its one-pixel 4-neighbour ring; zones are visited smallest first and the step repeats
   until no zone is smaller (or none has a neighbour). Labels are then renumbered 0 ... Z - 1 in raster order of each
   zone's first pixel.
5. Zone angle: background zones `background_deg`; other zones the half angle of the sum of v over their pixels.

`DirectionZones` holds `labels` (H, W) int, `angles_deg` (Z,), `background` (Z,) bool and `weight` (H, W) W. The
result is a deterministic function of the contours, the target shape, the placement and the settings.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

M_TO_MM: float = 1000.0
FOUR_CONNECTED: np.ndarray = ndimage.generate_binary_structure(2, 1)
MAX_MERGE_ROUNDS: int = 50
SEGMENT_CHUNK: int = 64  # segments per vectorised block of the field sum


@dataclass(frozen=True)
class DirectionZones:
    labels: np.ndarray  # (H, W) int, zone of each target pixel, 0 ... Z - 1
    angles_deg: np.ndarray  # (Z,) base view angle of each zone, [0, 180)
    background: np.ndarray  # (Z,) bool, the zone is background (far from every contour)
    weight: np.ndarray  # (H, W) float, contour weight W (mm)

    @property
    def count(self) -> int:
        return int(self.angles_deg.shape[0])


class HatchDirections:
    def __init__(self, sigma: float, min_weight: float, background_deg: float, bin_deg: float, min_zone_area: float,
                 grid_step: int) -> None:
        """`sigma` m on the paper; `min_weight` mm of contour length; `background_deg`, `bin_deg` degrees;
        `min_zone_area` m^2; `grid_step` target px per field cell."""
        if sigma <= 0.0 or min_weight < 0.0 or min_zone_area < 0.0 or grid_step < 1:
            raise ValueError("sigma must be positive, min_weight and min_zone_area non-negative, grid_step >= 1")
        if not 0.0 < bin_deg <= 180.0 or abs(180.0 / bin_deg - round(180.0 / bin_deg)) > 1e-9:
            raise ValueError(f"bin_deg {bin_deg} must divide 180")
        self.sigma = sigma
        self.min_weight = min_weight
        self.background_deg = float(np.mod(background_deg, 180.0))
        self.bin_deg = bin_deg
        self.min_zone_area = min_zone_area
        self.grid_step = grid_step

    def zones(self, contours: tuple[np.ndarray, ...], target: TargetImage,
              placement: GlyphPlacement) -> DirectionZones:
        height, width = target.shape
        px_m = placement.size / float(max(height, width))
        vector, weight = self._field(self._segments(contours, placement, px_m), height, width, px_m)
        angle = np.mod(np.degrees(0.5 * np.arctan2(vector[1], vector[0])), 180.0)
        is_background = weight < self.min_weight
        bins_total = int(round(180.0 / self.bin_deg))
        bins = np.where(is_background, bins_total, np.minimum(np.floor(angle / self.bin_deg), bins_total - 1))
        labels = self._components(bins.astype(np.int64), bins_total)
        labels = self._merge_small(labels, round(self.min_zone_area / (px_m * px_m)))
        count = int(labels.max()) + 1
        zone_background = ndimage.maximum(is_background, labels, index=np.arange(count)).astype(bool)
        sum_x = ndimage.sum(vector[0], labels, index=np.arange(count))
        sum_y = ndimage.sum(vector[1], labels, index=np.arange(count))
        angles = np.mod(np.degrees(0.5 * np.arctan2(sum_y, sum_x)), 180.0)
        angles = np.where(zone_background, self.background_deg, angles)
        return DirectionZones(labels=labels, angles_deg=np.asarray(angles, dtype=float),
                              background=np.asarray(zone_background), weight=weight)

    @staticmethod
    def _segments(contours: tuple[np.ndarray, ...], placement: GlyphPlacement, px_m: float) -> np.ndarray:
        """(S, 4) image px [x0, y0, x1, y1] of every contour segment of nonzero length."""
        rows = []
        for polyline in contours:
            p = np.asarray(polyline, dtype=float)
            image = np.column_stack([(p[:, 1] - placement.top_left_xy[1]) / px_m,
                                     (p[:, 0] - placement.top_left_xy[0]) / px_m])
            rows.append(np.hstack([image[:-1], image[1:]]))
        if not rows:
            return np.zeros((0, 4))
        segments = np.vstack(rows)
        return segments[np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]) > 0.0]

    def _field(self, segments: np.ndarray, height: int, width: int,
               px_m: float) -> tuple[np.ndarray, np.ndarray]:
        """(2, H, W) summed doubled-angle vector and (H, W) weight W at the pixel centres (step 2)."""
        step = self.grid_step
        rows, cols = -(-height // step) + 1, -(-width // step) + 1
        cy = (np.arange(rows) * step + 0.5 * step).reshape(-1, 1, 1)
        cx = (np.arange(cols) * step + 0.5 * step).reshape(1, -1, 1)
        vector = np.zeros((2, rows, cols))
        weight = np.zeros((rows, cols))
        sigma_mm = self.sigma * M_TO_MM
        for start in range(0, segments.shape[0], SEGMENT_CHUNK):
            x0, y0, x1, y1 = (segments[start:start + SEGMENT_CHUNK, i].reshape(1, 1, -1) for i in range(4))
            dx, dy = x1 - x0, y1 - y0
            length_px = np.hypot(dx, dy)
            t = np.clip(((cx - x0) * dx + (cy - y0) * dy) / (length_px * length_px), 0.0, 1.0)
            d_mm = np.hypot(cx - (x0 + t * dx), cy - (y0 + t * dy)) * px_m * M_TO_MM
            w = length_px * px_m * M_TO_MM * np.exp(-d_mm * d_mm / (2.0 * sigma_mm * sigma_mm))
            a = 2.0 * np.arctan2(-dy, dx)
            weight += w.sum(axis=2)
            vector += np.stack([(w * np.cos(a)).sum(axis=2), (w * np.sin(a)).sum(axis=2)])
        # cell (i, j) is centred at pixel coordinate (i + 0.5) step; pixel centre r + 0.5 maps to cell (r + 0.5) /
        # step - 0.5
        ry = (np.arange(height) + 0.5) / step - 0.5
        rx = (np.arange(width) + 0.5) / step - 0.5
        grid = np.meshgrid(ry, rx, indexing="ij")

        def resample(cells: np.ndarray) -> np.ndarray:
            return ndimage.map_coordinates(cells, grid, order=1, mode="nearest")

        return np.stack([resample(vector[0]), resample(vector[1])]), resample(weight)

    @staticmethod
    def _components(bins: np.ndarray, bins_total: int) -> np.ndarray:
        labels = np.full(bins.shape, -1, dtype=np.int64)
        next_label = 0
        for b in range(bins_total + 1):
            lab, n = ndimage.label(bins == b, structure=FOUR_CONNECTED)
            mask = lab > 0
            labels[mask] = lab[mask] - 1 + next_label
            next_label += n
        return HatchDirections._renumber(labels)

    @staticmethod
    def _merge_small(labels: np.ndarray, min_px: int) -> np.ndarray:
        for _ in range(MAX_MERGE_ROUNDS):
            count = int(labels.max()) + 1
            sizes = np.bincount(labels.ravel(), minlength=count)
            small = [int(z) for z in np.argsort(sizes, kind="stable") if sizes[z] < min_px]
            if not small:
                break
            changed = False
            for z in small:
                mask = labels == z
                if not mask.any():
                    continue
                ring = ndimage.binary_dilation(mask, structure=FOUR_CONNECTED) & ~mask
                neighbours = labels[ring]
                if neighbours.size == 0:
                    continue
                labels[mask] = int(np.bincount(neighbours).argmax())
                changed = True
            labels = HatchDirections._renumber(labels)
            if not changed:
                break
        return labels

    @staticmethod
    def _renumber(labels: np.ndarray) -> np.ndarray:
        """Labels 0 ... Z - 1 in raster order of each zone's first pixel."""
        flat = labels.ravel()
        _, first = np.unique(flat, return_index=True)
        order = flat[np.sort(first)]
        mapping = np.empty(int(flat.max()) + 1, dtype=np.int64)
        mapping[order] = np.arange(order.size)
        return mapping[labels]
