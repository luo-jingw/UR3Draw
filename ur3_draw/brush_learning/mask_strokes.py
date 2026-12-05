"""Strokes of a glyph mask alone: centrelines from the pruned skeleton of the smoothed mask, joined through junctions by
good continuation, and each stroke's target region. No stroke data, font or plan is used.

`MaskStrokes(settings).decompose(mask, px_per_mm)` on a canvas raster (rows down, columns right):
1. smoothing: a Gaussian of `smooth_mm` over the mask, thresholded at 0.5; the half-width map is its distance transform;
2. skeleton graph: nodes are the 8-connected clusters of skeleton pixels whose 8-neighbour degree is not 2, edges the
   pixel chains between them (a closed loop without nodes is one edge from and to a node at its top pixel);
3. simplification, repeated until nothing changes:
   - a spur (an edge with a free end) shorter than `spur_factor` × the half-width at its junction + `spur_mm` goes;
   - an edge shorter than `join_mm` between two junctions is contracted, its two nodes merged;
   - a node left with two edges joins them into one;
4. joining: at each junction the edge ends are paired greedily by the smallest turn (directions taken `direction_mm`
   from the junction) while the turn stays below `max_turn_deg`; paired ends continue one stroke;
5. orientation: a stroke runs left to right when its chord spans more in x than in y, otherwise top to bottom; order:
   by start point, rows binned by `order_row_mm`, then left; strokes shorter than `min_stroke_mm` are dropped;
6. regions: each ink pixel goes to its nearest stroke centreline; a stroke's region also holds its tube, the discs of
   the half-width at its centreline samples (capped at `tube_cap` × its median half-width), within the ink.
Centrelines are in canvas mm (pixel centres), smoothed by a moving average of `smooth_px` samples.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass(frozen=True)
class MaskStrokeSettings:
    smooth_mm: float = 0.5
    spur_factor: float = 1.5
    spur_mm: float = 1.0
    join_mm: float = 3.0
    direction_mm: float = 3.0
    max_turn_deg: float = 50.0
    order_row_mm: float = 8.0
    min_stroke_mm: float = 1.5
    tube_cap: float = 1.2
    smooth_px: int = 5


@dataclass(frozen=True)
class MaskStroke:
    centreline_mm: np.ndarray  # (N, 2) canvas mm (x, y), writing direction
    region: np.ndarray  # canvas-sized bool


@dataclass
class _Edge:
    u: int
    v: int
    path: np.ndarray  # (N, 2) pixel (row, col) from node u's centre to node v's centre


class MaskStrokes:
    def __init__(self, settings: MaskStrokeSettings) -> None:
        self.s = settings

    def decompose(self, mask: np.ndarray, px_per_mm: float) -> list[MaskStroke]:
        s = self.s
        ink = ndimage.gaussian_filter(mask.astype(float), s.smooth_mm * px_per_mm) > 0.5
        half = ndimage.distance_transform_edt(ink)
        nodes, edges = self._graph(skeletonize(ink))
        self._simplify(nodes, edges, half, px_per_mm)
        chains = self._join(nodes, edges, px_per_mm)
        lines = []
        for chain in chains:
            pts = self._smooth(chain)
            if self._length(pts) / px_per_mm < s.min_stroke_mm:
                continue
            chord = pts[-1] - pts[0]
            if (abs(chord[1]) > abs(chord[0]) and chord[1] < 0) or (abs(chord[1]) <= abs(chord[0]) and chord[0] < 0):
                pts = pts[::-1]
            lines.append(pts)
        row_bin = s.order_row_mm * px_per_mm
        lines.sort(key=lambda p: (int(p[0, 0] // row_bin), p[0, 1]))
        regions = self._regions(ink & mask | mask, half, lines)
        return [MaskStroke(centreline_mm=np.stack([p[:, 1], p[:, 0]], axis=1) / px_per_mm + 0.5 / px_per_mm,
                           region=r) for p, r in zip(lines, regions)]

    @staticmethod
    def _length(path: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0

    def _smooth(self, path: np.ndarray) -> np.ndarray:
        k = self.s.smooth_px
        if len(path) <= k:
            return path.astype(float)
        padded = np.concatenate([np.repeat(path[:1], k // 2, 0), path, np.repeat(path[-1:], k // 2, 0)]).astype(float)
        kernel = np.ones(k) / k
        out = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(2)], axis=1)
        out[0], out[-1] = path[0], path[-1]
        return out

    @staticmethod
    def _graph(skel: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, _Edge]]:
        pix = {tuple(p) for p in np.argwhere(skel)}
        degree = {p: sum((p[0] + dr, p[1] + dc) in pix for dr, dc in NEIGHBOURS) for p in pix}
        node_mask = np.zeros(skel.shape, dtype=bool)
        for p, d in degree.items():
            if d != 2:
                node_mask[p] = True
        labels, count = ndimage.label(node_mask, structure=np.ones((3, 3), dtype=bool))
        node_of: dict[tuple[int, int], int] = {}
        nodes: dict[int, np.ndarray] = {}
        for k in range(1, count + 1):
            members = np.argwhere(labels == k)
            nodes[k] = members.mean(axis=0)
            for m in members:
                node_of[tuple(m)] = k
        edges: dict[int, _Edge] = {}
        visited: set[tuple[int, int]] = set()

        def walk(start_node: int, first: tuple[int, int], previous: tuple[int, int]) -> None:
            path = [first]
            prev, cur = previous, first
            while cur not in node_of:
                visited.add(cur)
                nxt = [(cur[0] + dr, cur[1] + dc) for dr, dc in NEIGHBOURS
                       if (cur[0] + dr, cur[1] + dc) in pix and (cur[0] + dr, cur[1] + dc) != prev
                       and (cur[0] + dr, cur[1] + dc) not in visited | {cur}]
                if not nxt:
                    return
                prev, cur = cur, nxt[0]
                path.append(cur)
            end_node = node_of[cur]
            body = np.array(path[:-1], dtype=float).reshape(-1, 2)
            edges[len(edges)] = _Edge(start_node, end_node,
                                      np.concatenate([nodes[start_node][None], body, nodes[end_node][None]]))

        for p, k in node_of.items():
            for dr, dc in NEIGHBOURS:
                q = (p[0] + dr, p[1] + dc)
                if q in pix and q not in node_of and q not in visited:
                    walk(k, q, p)
        for p in sorted(pix):
            if p in visited or p in node_of:
                continue
            k = len(nodes) + 1
            nodes[k] = np.array(p, dtype=float)
            node_of_loop = [p]
            visited.add(p)
            cur = p
            while True:
                nxt = [(cur[0] + dr, cur[1] + dc) for dr, dc in NEIGHBOURS
                       if (cur[0] + dr, cur[1] + dc) in pix and (cur[0] + dr, cur[1] + dc) not in visited]
                if not nxt:
                    break
                cur = nxt[0]
                visited.add(cur)
                node_of_loop.append(cur)
            path = np.array(node_of_loop + [p], dtype=float)
            edges[len(edges)] = _Edge(k, k, path)
        return nodes, edges

    @staticmethod
    def _incident(edges: dict[int, _Edge], n: int) -> list[int]:
        return [e for e, ed in edges.items() if ed.u == n] + [e for e, ed in edges.items() if ed.v == n and ed.u != n]

    def _simplify(self, nodes: dict[int, np.ndarray], edges: dict[int, _Edge], half: np.ndarray,
                  px_per_mm: float) -> None:
        s = self.s
        changed = True
        while changed:
            changed = False
            degree = {n: 0 for n in nodes}
            for ed in edges.values():
                degree[ed.u] += 1
                degree[ed.v] += 1
            for e, ed in list(edges.items()):
                if ed.u == ed.v:
                    continue
                free = degree[ed.u] == 1 or degree[ed.v] == 1
                both_free = degree[ed.u] == 1 and degree[ed.v] == 1
                if not free or both_free:
                    continue
                junction = ed.v if degree[ed.u] == 1 else ed.u
                r, c = np.round(nodes[junction]).astype(int)
                limit = s.spur_factor * half[r, c] + s.spur_mm * px_per_mm
                if self._length(ed.path) < limit:
                    del edges[e]
                    changed = True
                    break
            if changed:
                continue
            for e, ed in list(edges.items()):
                if ed.u != ed.v and degree[ed.u] > 1 and degree[ed.v] > 1 \
                        and self._length(ed.path) < s.join_mm * px_per_mm:
                    keep, gone = ed.u, ed.v
                    nodes[keep] = (nodes[keep] + nodes[gone]) / 2.0
                    del edges[e]
                    for other in edges.values():
                        if other.u == gone:
                            other.u = keep
                        if other.v == gone:
                            other.v = keep
                        other.path[0] = nodes[other.u] if other.u == keep else other.path[0]
                        other.path[-1] = nodes[other.v] if other.v == keep else other.path[-1]
                    del nodes[gone]
                    changed = True
                    break
            if changed:
                continue
            for n in list(nodes):
                inc = self._incident(edges, n)
                if len(inc) != 2 or inc[0] == inc[1]:
                    continue
                a, b = edges[inc[0]], edges[inc[1]]
                if a.u == a.v or b.u == b.v:
                    continue
                pa = a.path if a.v == n else a.path[::-1]
                pb = b.path if b.u == n else b.path[::-1]
                ua = a.u if a.v == n else a.v
                vb = b.v if b.u == n else b.u
                del edges[inc[0]], edges[inc[1]]
                edges[max(edges, default=-1) + 1] = _Edge(ua, vb, np.concatenate([pa, pb[1:]]))
                del nodes[n]
                changed = True
                break

    def _join(self, nodes: dict[int, np.ndarray], edges: dict[int, _Edge], px_per_mm: float) -> list[np.ndarray]:
        s = self.s
        reach = s.direction_mm * px_per_mm

        def direction(path: np.ndarray) -> np.ndarray:
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            k = int(np.searchsorted(arc, min(reach, arc[-1])))
            d = path[min(k, len(path) - 1)] - path[0]
            n = np.linalg.norm(d)
            return d / n if n > 0 else d

        partner: dict[tuple[int, int], tuple[int, int]] = {}
        for n in nodes:
            ends = []
            for e, ed in edges.items():
                if ed.u == n:
                    ends.append(((e, 0), direction(ed.path)))
                if ed.v == n:
                    ends.append(((e, 1), direction(ed.path[::-1])))
            pairs = []
            for i in range(len(ends)):
                for j in range(i + 1, len(ends)):
                    if ends[i][0][0] == ends[j][0][0]:
                        continue
                    turn = 180.0 - np.degrees(np.arccos(np.clip(ends[i][1] @ ends[j][1], -1.0, 1.0)))
                    pairs.append((turn, ends[i][0], ends[j][0]))
            used: set[tuple[int, int]] = set()
            for turn, a, b in sorted(pairs):
                if turn > s.max_turn_deg:
                    break
                if a in used or b in used:
                    continue
                partner[a], partner[b] = b, a
                used |= {a, b}
        chains = []
        done: set[int] = set()
        for e in edges:
            if e in done:
                continue
            start = (e, 0)
            seen_start: set[tuple[int, int]] = set()
            while start in partner and start not in seen_start:
                seen_start.add(start)
                prev_end = partner[start]
                start = (prev_end[0], 1 - prev_end[1])
                if start[0] == e:
                    break
            parts = []
            cur = start
            while cur[0] not in done:
                done.add(cur[0])
                path = edges[cur[0]].path if cur[1] == 0 else edges[cur[0]].path[::-1]
                parts.append(path if not parts else path[1:])
                far = (cur[0], 1 - cur[1])
                if far not in partner:
                    break
                nxt = partner[far]
                cur = (nxt[0], nxt[1])
            chains.append(np.concatenate(parts))
        return chains

    def _regions(self, ink: np.ndarray, half: np.ndarray, lines: list[np.ndarray]) -> list[np.ndarray]:
        if not lines:
            return []
        labels = np.zeros(ink.shape, dtype=np.int32)
        for k, p in enumerate(lines):
            rc = np.clip(np.round(p).astype(int), 0, np.array(ink.shape) - 1)
            labels[rc[:, 0], rc[:, 1]] = k + 1
        _, idx = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        nearest = labels[idx[0], idx[1]]
        rows, cols = np.indices(ink.shape)
        regions = []
        for k, p in enumerate(lines):
            rc = np.clip(np.round(p).astype(int), 0, np.array(ink.shape) - 1)
            radii = half[rc[:, 0], rc[:, 1]]
            cap = self.s.tube_cap * float(np.median(radii)) if len(radii) else 0.0
            tube = np.zeros(ink.shape, dtype=bool)
            for (r, c), rad in zip(rc[::2], np.minimum(radii, cap)[::2]):
                rr = int(np.ceil(rad)) + 1
                r0, r1, c0, c1 = max(r - rr, 0), min(r + rr + 1, ink.shape[0]), max(c - rr, 0), min(c + rr + 1,
                                                                                                  ink.shape[1])
                tube[r0:r1, c0:c1] |= (rows[r0:r1, c0:c1] - r) ** 2 + (cols[r0:r1, c0:c1] - c) ** 2 <= rad ** 2
            regions.append(ink & ((nearest == k + 1) | tube))
        return regions
