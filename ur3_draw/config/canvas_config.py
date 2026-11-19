"""Canvas placement of the UR3 drawing scene, read from and written to `configs/canvas.json`.

- `CanvasMap`: the similarity map from BURGER's painter frame to the UR3 painter frame. xy: uniform scale `scale`
  about the BURGER region centre, then a translation to the UR3 centre. z: the same scale about BURGER's canvas top
  (z = 0.02 m), which lands on the paper top.
- `PaperPlacement`: the paper sheet, a box lying flat on the table top, in the UR3 painter frame.
- `CanvasConfig`: drawing arm, pen yaw about world z, map and paper.

The UR3 painter frame has its origin at the drawing arm's base position and the world axes.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

BURGER_CANVAS_TOP_Z: float = 0.02  # m, BURGER painter frame (`burger.pipeline.svg_trajectory.CANVAS_TOP_Z`)
CANVAS_KEYS: frozenset[str] = frozenset({"arm", "pen_yaw", "canvas_map", "paper"})
MAP_KEYS: frozenset[str] = frozenset({"scale", "burger_centre_xy", "ur3_centre_xy", "paper_top_z"})
PAPER_KEYS: frozenset[str] = frozenset({"size_xy", "centre_xy", "thickness"})


@dataclass(frozen=True)
class CanvasMap:
    scale: float
    burger_centre_xy: tuple[float, float]  # m, BURGER painter frame
    ur3_centre_xy: tuple[float, float]  # m, UR3 painter frame
    paper_top_z: float  # m, UR3 painter frame

    def to_ur3(self, p: np.ndarray) -> np.ndarray:
        """(N, 3) BURGER painter frame -> (N, 3) UR3 painter frame."""
        p = CanvasMap._points(p)
        out = np.empty_like(p)
        out[:, :2] = np.asarray(self.ur3_centre_xy) + self.scale * (p[:, :2] - np.asarray(self.burger_centre_xy))
        out[:, 2] = self.paper_top_z + self.scale * (p[:, 2] - BURGER_CANVAS_TOP_Z)
        return out

    def to_burger(self, p: np.ndarray) -> np.ndarray:
        """(N, 3) UR3 painter frame -> (N, 3) BURGER painter frame; the inverse of `to_ur3`."""
        p = CanvasMap._points(p)
        out = np.empty_like(p)
        out[:, :2] = np.asarray(self.burger_centre_xy) + (p[:, :2] - np.asarray(self.ur3_centre_xy)) / self.scale
        out[:, 2] = BURGER_CANVAS_TOP_Z + (p[:, 2] - self.paper_top_z) / self.scale
        return out

    @staticmethod
    def _points(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"points have shape {p.shape}, expected (N, 3)")
        return p


@dataclass(frozen=True)
class PaperPlacement:
    size_xy: tuple[float, float]  # m, extent along painter x and y
    centre_xy: tuple[float, float]  # m, UR3 painter frame
    thickness: float  # m


@dataclass(frozen=True)
class CanvasConfig:
    arm: Literal["right"]
    pen_yaw: float  # rad, about world z: the pen-tip site y axis points along (cos, sin, 0)
    canvas_map: CanvasMap
    paper: PaperPlacement

    @staticmethod
    def load(path: Path) -> "CanvasConfig":
        raw = json.loads(path.read_text())
        CanvasConfig._check_keys(path, "", raw, CANVAS_KEYS)
        CanvasConfig._check_keys(path, "canvas_map.", raw["canvas_map"], MAP_KEYS)
        CanvasConfig._check_keys(path, "paper.", raw["paper"], PAPER_KEYS)
        if raw["arm"] != "right":
            raise ValueError(f"{path}: arm {raw['arm']!r}, expected 'right'")
        cmap, paper = raw["canvas_map"], raw["paper"]
        return CanvasConfig(
            arm="right",
            pen_yaw=float(raw["pen_yaw"]),
            canvas_map=CanvasMap(scale=float(cmap["scale"]),
                                 burger_centre_xy=CanvasConfig._xy(cmap["burger_centre_xy"]),
                                 ur3_centre_xy=CanvasConfig._xy(cmap["ur3_centre_xy"]),
                                 paper_top_z=float(cmap["paper_top_z"])),
            paper=PaperPlacement(size_xy=CanvasConfig._xy(paper["size_xy"]),
                                 centre_xy=CanvasConfig._xy(paper["centre_xy"]),
                                 thickness=float(paper["thickness"])),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @staticmethod
    def _check_keys(path: Path, prefix: str, raw: dict[str, Any], expected: frozenset[str]) -> None:
        if set(raw) != expected:
            raise ValueError(f"{path}: keys {sorted(prefix + k for k in raw)}, "
                             f"expected {sorted(prefix + k for k in expected)}")

    @staticmethod
    def _xy(values: list[float]) -> tuple[float, float]:
        x, y = (float(v) for v in values)
        return x, y
