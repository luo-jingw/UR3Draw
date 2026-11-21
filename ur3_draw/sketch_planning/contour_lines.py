"""Contour lines of a target: the line map's skeleton traced into polylines and simplified to long straight segments.

`ContourLines(line_map, tolerance, min_length).trace(target, placement)` -> tuple of (N, 2) polylines, painter m:
1. Skeleton: `LineMap(line_map).compute(target).skeleton`, (H, W) bool, one-pixel lines on the target's grid.
2. Tracing. Two skeleton pixels are adjacent when they are 4-neighbours, or diagonal neighbours neither of whose two
   shared 4-neighbours is a skeleton pixel (m-adjacency: a staircase step is one path, not a triangle). A pixel with
   other than two adjacent pixels is a node (an end or a junction). Each path from a node through pixels with two
   adjacent pixels to the next node is one polyline; each closed loop of pixels with two adjacent pixels is one
   closed polyline (its first pixel repeated at the end). Paths are traced in raster order of their first node and
   first step, so the result is deterministic. A polyline runs through the pixel centres, image x = column + 0.5,
   image y = row + 0.5 (px).
3. Simplification: Ramer-Douglas-Peucker with `tolerance` (m on the paper): the fewest vertices, endpoints kept, such
   that every traced pixel centre lies within `tolerance` of the simplified polyline (distance to a segment; to the
   point itself for a segment of zero length).
4. Polylines whose simplified length is below `min_length` (m) are dropped.

Placement: the target's longer side spans the placement's box, one pixel = `placement.size` / max(H, W) m; image
point (x, y) px is the em point (x, y) / max(H, W) of `GlyphPlacement.to_painter` (image x -> painter +y, image y ->
painter +x).
"""

import numpy as np

from sketch_targets.line_map import LineMap, LineMapSettings
from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement

FOUR_NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, 0), (0, -1), (0, 1), (1, 0))
DIAGONAL_NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
PIXEL_CENTRE: float = 0.5  # px, offset of a pixel centre from its corner


class ContourLines:
    def __init__(self, line_map: LineMapSettings, tolerance: float, min_length: float) -> None:
        """`tolerance`, `min_length`: m on the paper."""
        if tolerance < 0.0 or min_length < 0.0:
            raise ValueError(f"tolerance {tolerance} and min_length {min_length} must be non-negative")
        self.line_map = LineMap(line_map)
        self.tolerance = tolerance
        self.min_length = min_length

    def trace(self, target: TargetImage, placement: GlyphPlacement) -> tuple[np.ndarray, ...]:
        """Simplified contour polylines (N >= 2, 2) painter m, in tracing order."""
        skeleton = self.line_map.compute(target).skeleton
        side = float(max(target.shape))
        m_per_px = placement.size / side
        lines = []
        for path in ContourLines.paths(skeleton):
            centres = path[:, ::-1].astype(float) + PIXEL_CENTRE  # (x, y) px
            simplified = ContourLines.simplify(centres, self.tolerance / m_per_px)
            length = float(np.sum(np.linalg.norm(np.diff(simplified, axis=0), axis=1))) * m_per_px
            if len(simplified) < 2 or length < self.min_length:
                continue
            lines.append(placement.to_painter(simplified / side))
        return tuple(lines)

    @staticmethod
    def paths(skeleton: np.ndarray) -> list[np.ndarray]:
        """Pixel paths (K, 2) int (row, column) of a (H, W) bool skeleton (module docstring, step 2)."""
        mask = np.asarray(skeleton, dtype=bool)
        adjacency = ContourLines._adjacency(mask)
        nodes = sorted(p for p, neighbours in adjacency.items() if len(neighbours) != 2)
        used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        paths = []
        for node in nodes:
            for step in adjacency[node]:
                if (node, step) not in used:
                    paths.append(ContourLines._walk(node, step, adjacency, used))
        for pixel in sorted(adjacency):
            for step in adjacency[pixel]:
                if (pixel, step) not in used:
                    paths.append(ContourLines._walk(pixel, step, adjacency, used))
        return [np.array(p, dtype=np.int64) for p in paths]

    @staticmethod
    def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
        """Ramer-Douglas-Peucker of (N, 2) `points` with `tolerance` (same units); endpoints kept."""
        p = np.asarray(points, dtype=float)
        if len(p) <= 2:
            return p.copy()
        keep = np.zeros(len(p), dtype=bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(p) - 1)]
        while stack:
            first, last = stack.pop()
            if last - first < 2:
                continue
            distance = ContourLines._segment_distance(p[first + 1:last], p[first], p[last])
            k = int(np.argmax(distance))
            if distance[k] > tolerance:
                split = first + 1 + k
                keep[split] = True
                stack.append((first, split))
                stack.append((split, last))
        return p[keep]

    @staticmethod
    def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(K,) distance of each point to the segment a-b (to a when a == b)."""
        ab = b - a
        length2 = float(ab @ ab)
        if length2 == 0.0:
            return np.linalg.norm(points - a, axis=1)
        t = np.clip((points - a) @ ab / length2, 0.0, 1.0)
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)

    @staticmethod
    def _adjacency(mask: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
        """m-adjacent skeleton pixels of every skeleton pixel, in raster order."""
        rows, cols = mask.shape
        padded = np.pad(mask, 1)
        adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for r, c in zip(*np.nonzero(mask)):
            r, c = int(r), int(c)
            neighbours = []
            for dr, dc in sorted(FOUR_NEIGHBOURS + DIAGONAL_NEIGHBOURS):
                if not padded[r + 1 + dr, c + 1 + dc]:
                    continue
                if dr != 0 and dc != 0 and (padded[r + 1 + dr, c + 1] or padded[r + 1, c + 1 + dc]):
                    continue  # the diagonal step is covered by a 4-neighbour path
                neighbours.append((r + dr, c + dc))
            adjacency[(r, c)] = neighbours
        return adjacency

    @staticmethod
    def _walk(start: tuple[int, int], step: tuple[int, int],
              adjacency: dict[tuple[int, int], list[tuple[int, int]]],
              used: set[tuple[tuple[int, int], tuple[int, int]]]) -> list[tuple[int, int]]:
        """Pixels from `start` through `step` up to the next node, or back to `start` on a closed loop."""
        path = [start, step]
        used.add((start, step))
        used.add((step, start))
        previous, current = start, step
        while len(adjacency[current]) == 2 and current != start:
            following = next(p for p in adjacency[current] if p != previous)
            if (current, following) in used:
                break
            used.add((current, following))
            used.add((following, current))
            path.append(following)
            previous, current = current, following
        return path
