"""Flattening of a single-ring SVG path into polygon vertices.

Supported path data: absolute commands M (once, first), L, Q, C and Z (once, last), the subset Make Me a Hanzi stroke
outlines use. Any other command, a second subpath or a missing Z raises ValueError. Coordinates stay in the path's
own units; curves are flattened with `BezierSampler`.
"""

import re

import numpy as np

from glyph_sources.bezier_sampler import BezierSampler

_TOKEN = re.compile(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ARITY: dict[str, int] = {"L": 2, "Q": 4, "C": 6}


class SvgRingPath:
    def __init__(self, sampler: BezierSampler) -> None:
        self.sampler = sampler

    def vertices(self, d: str) -> np.ndarray:
        """(N, 2) vertices of the closed ring; the last vertex connects to the first and is not repeated."""
        tokens = _TOKEN.findall(d)
        if len(tokens) < 4 or tokens[0] != "M" or tokens[-1] != "Z":
            raise ValueError(f"path must be 'M x y ... Z', got {d[:40]!r}")
        current = np.array([float(tokens[1]), float(tokens[2])])
        points: list[np.ndarray] = [current[None, :]]
        i = 3
        end = len(tokens) - 1
        while i < end:
            command = tokens[i]
            if command not in _ARITY:
                raise ValueError(f"unsupported path command {command!r} in {d[:40]!r}")
            arity = _ARITY[command]
            values = np.array([float(v) for v in tokens[i + 1:i + 1 + arity]]).reshape(-1, 2)
            if len(values) * 2 != arity:
                raise ValueError(f"command {command} needs {arity} numbers in {d[:40]!r}")
            if command == "L":
                segment = values
            elif command == "Q":
                segment = self.sampler.quadratic(current, values[0], values[1])
            else:
                segment = self.sampler.cubic(current, values[0], values[1], values[2])
            points.append(segment)
            current = values[-1]
            i += 1 + arity
        ring = np.concatenate(points, axis=0)
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        return ring
