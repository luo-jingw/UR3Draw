"""Strokes of an arbitrary glyph image: centrelines from the skeleton of the ink mask and, for each centreline, the
part of the mask nearest to it. Used for glyphs without stroke data (other scripts, invented shapes).

`SkeletonStrokes.decompose(mask, px_per_mm)` on a canvas raster (rows down, columns right):
1. skeleton (`skimage.morphology.skeletonize`); pixels with 8-neighbour degree != 2 are nodes;
2. branches: the pixel chains between nodes (and closed loops without nodes, opened at their top pixel);
3. spurs, branches with a free end shorter than `min_branch_mm`, are dropped, and so are isolated pixels;
4. each branch is oriented in writing order: left to right when it spans more in x than in y, otherwise top to
   bottom; the branches are ordered by their start point, top first (rows binned by `order_row_mm`), then left;
5. each mask pixel goes to the nearest kept branch pixel (`scipy.ndimage.distance_transform_edt` indices), giving the
   branch's target region;
6. the centreline in canvas mm (pixel centres), smoothed by a moving average over `smooth_px` pixels.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass(frozen=True)
class SkeletonStroke:
    centreline_mm: np.ndarray  # (N, 2) canvas mm, writing direction
    region: np.ndarray  # canvas-sized bool


@dataclass(frozen=True)
class SkeletonSettings:
    min_branch_mm: float = 3.0
    order_row_mm: float = 8.0
    smooth_px: int = 5


class SkeletonStrokes:
    def __init__(self, settings: SkeletonSettings) -> None:
        self.settings = settings

    def decompose(self, mask: np.ndarray, px_per_mm: float) -> list[SkeletonStroke]:
        skel = skeletonize(mask)
        pixels = {tuple(p) for p in np.argwhere(skel)}
        degree = {p: sum((p[0] + dr, p[1] + dc) in pixels for dr, dc in NEIGHBOURS) for p in pixels}
        nodes = {p for p, d in degree.items() if d != 2}
        branches = self._branches(pixels, nodes)
        min_len = self.settings.min_branch_mm * px_per_mm
        kept = []
        for b in branches:
            free_end = degree[b[0]] <= 1 or degree[b[-1]] <= 1
            if len(b) < 2 or (free_end and len(b) < min_len and len(branches) > 1):
                continue
            kept.append(np.array(b, dtype=float))
        if not kept:
            return []
        kept = [self._orient(b) for b in kept]
        row_bin = self.settings.order_row_mm * px_per_mm
        kept.sort(key=lambda b: (int(b[0, 0] // row_bin), b[0, 1]))
        labels = np.zeros(mask.shape, dtype=np.int32)
        for k, b in enumerate(kept):
            labels[b[:, 0].astype(int), b[:, 1].astype(int)] = k + 1
        _, (ri, ci) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        nearest = labels[ri, ci]
        out = []
        for k, b in enumerate(kept):
            region = mask & (nearest == k + 1)
            line = (b[:, ::-1] + 0.5) / px_per_mm  # (row, col) -> (x, y) mm
            out.append(SkeletonStroke(centreline_mm=self._smooth(line), region=region))
        return out

    @staticmethod
    def _branches(pixels: set[tuple[int, int]], nodes: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        seen_edges: set[frozenset[tuple[int, int]]] = set()
        branches = []

        def neighbours(p: tuple[int, int]) -> list[tuple[int, int]]:
            return [(p[0] + dr, p[1] + dc) for dr, dc in NEIGHBOURS if (p[0] + dr, p[1] + dc) in pixels]

        for start in nodes:
            for nb in neighbours(start):
                edge = frozenset((start, nb))
                if edge in seen_edges:
                    continue
                path = [start, nb]
                seen_edges.add(edge)
                while path[-1] not in nodes:
                    nxt = [q for q in neighbours(path[-1])
                           if q != path[-2] and frozenset((path[-1], q)) not in seen_edges]
                    if not nxt:
                        break
                    seen_edges.add(frozenset((path[-1], nxt[0])))
                    path.append(nxt[0])
                branches.append(path)
        visited = {p for b in branches for p in b}
        for p in sorted(pixels - visited):  # loops without nodes
            if p in visited:
                continue
            loop = [p]
            visited.add(p)
            while True:
                nxt = [q for q in neighbours(loop[-1]) if q not in visited]
                if not nxt:
                    break
                visited.add(nxt[0])
                loop.append(nxt[0])
            if len(loop) > 1:
                branches.append(loop + [loop[0]])
        return branches

    @staticmethod
    def _orient(b: np.ndarray) -> np.ndarray:
        d = b[-1] - b[0]
        if abs(d[1]) >= abs(d[0]):
            return b if d[1] >= 0 else b[::-1]
        return b if d[0] >= 0 else b[::-1]

    def _smooth(self, line: np.ndarray) -> np.ndarray:
        n = self.settings.smooth_px
        if len(line) <= n:
            return line
        kernel = np.ones(n) / n
        pad = n // 2
        padded = np.pad(line, ((pad, pad), (0, 0)), mode="edge")
        out = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)], axis=1)
        out[0], out[-1] = line[0], line[-1]
        return out
