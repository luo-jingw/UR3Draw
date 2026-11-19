"""Fit of BURGER's drawing region onto the UR3 reachability map: pen yaw, scale and centre of the canvas map, and the
paper sheet.

Region: `BurgerRegion` (`configs/burger_region.json`), an axis-aligned rectangle of pen-down targets in BURGER's
painter frame. Under a canvas map with scale s and UR3 centre c it becomes the rectangle c +- s * half size at the
paper top.

Feasibility of (yaw, s, c):
- the grid-aligned box of scan points enclosing the mapped rectangle lies inside the scanned grid and every point in
  it is ok for that yaw;
- the four corners of the mapped rectangle at the paper top project inside the `cam_high` image (pinhole model of the
  layout: optical centre `lens`, axes `CameraLayout.axes()`, vertical field of view `fovy_deg`, square pixels).

Search: s on a grid of `SCALE_STEP` from s_max down, s_max = (z_lift - z_draw) / 0.09, the largest scale whose lift
height (BURGER's 0.09 m above the canvas top, scaled) the scan covers; c on a grid of `CENTRE_STEP` over the scanned
area. The fit takes the largest feasible s; among the feasible (yaw, c) at that s, the largest minimum margin, where a
point's margin is min(elbow margin / elbow band, wrist-axis margin / wrist-axis band) and the minimum runs over the
enclosing box. Candidates within `MARGIN_TIE` of the largest minimum margin are tied: the smallest tied yaw index is
taken, then the tied centre of that yaw nearest the centroid of its tied centres. The pen axis is the wrist_3 axis,
so the arm's joints other than wrist_3, and with them both margins, do not depend on the yaw; margins of one point at
different yaws differ by the IK tolerance only, and `MARGIN_TIE` lies above that difference.

Paper: the smallest ISO sheet from A5 to A2 holding the mapped rectangle plus `PAPER_MARGIN` on each side, centred on
the mapped rectangle. When both orientations hold it, the long side runs along the rectangle's longer side.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ur3_draw.config.canvas_config import CanvasConfig, CanvasMap, PaperPlacement
from ur3_draw.kinematics.painter_frame import PainterFrame
from ur3_draw.kinematics.reachability import ReachabilityMap
from ur3_draw.kinematics.rig_limits import RigLimits
from ur3_draw.scene.workcell_layout import CameraLayout

ISO_SHEETS: tuple[tuple[str, float, float], ...] = (  # name, short side, long side (m)
    ("A5", 0.148, 0.210),
    ("A4", 0.210, 0.297),
    ("A3", 0.297, 0.420),
    ("A2", 0.420, 0.594),
)
PAPER_MARGIN: float = 0.01  # m, paper beyond the mapped region on each side
PAPER_THICKNESS: float = 0.0005  # m
BURGER_LIFT_HEIGHT: float = 0.09  # m, BURGER LIFT_Z (0.11) - CANVAS_TOP_Z (0.02)
SCALE_STEP: float = 0.01
CENTRE_STEP: float = 0.001  # m
MARGIN_TIE: float = 0.05  # band units (0.25 deg elbow, 1 mm wrist axis): candidates this close to the best are tied
GRID_EPS: float = 1e-9
REGION_KEYS: frozenset[str] = frozenset({"xy_min", "xy_max", "sources", "episodes"})


@dataclass(frozen=True)
class BurgerRegion:
    xy_min: tuple[float, float]  # BURGER painter frame: minimum over sources of each source's p0.5 of pen-down targets
    xy_max: tuple[float, float]  # maximum over sources of each source's p99.5
    sources: tuple[str, ...]  # "svg_samples", "painter-libero-single-v6"
    episodes: int  # sequences behind the region, all sources

    @staticmethod
    def load(path: Path) -> "BurgerRegion":
        raw = json.loads(path.read_text())
        if set(raw) != REGION_KEYS:
            raise ValueError(f"{path}: keys {sorted(raw)}, expected {sorted(REGION_KEYS)}")
        x0, y0 = (float(v) for v in raw["xy_min"])
        x1, y1 = (float(v) for v in raw["xy_max"])
        return BurgerRegion(xy_min=(x0, y0), xy_max=(x1, y1), sources=tuple(str(s) for s in raw["sources"]),
                            episodes=int(raw["episodes"]))

    def centre_xy(self) -> tuple[float, float]:
        return (0.5 * (self.xy_min[0] + self.xy_max[0]), 0.5 * (self.xy_min[1] + self.xy_max[1]))

    def half_size_xy(self) -> tuple[float, float]:
        return (0.5 * (self.xy_max[0] - self.xy_min[0]), 0.5 * (self.xy_max[1] - self.xy_min[1]))


@dataclass(frozen=True)
class GridBox:
    i0: int  # first and last scan-grid indices along x, inclusive
    i1: int
    j0: int  # along y
    j1: int


class CanvasFit:
    def __init__(self, reach: ReachabilityMap, cam_high: CameraLayout, frame: PainterFrame, limits: RigLimits) -> None:
        self._reach = reach
        self._cam = cam_high
        self._frame = frame
        self._limits = limits

    def fit(self, region: BurgerRegion, paper_top_z: float) -> CanvasConfig:
        grid = self._reach.grid
        if abs(grid.z_draw - paper_top_z) > GRID_EPS:
            raise ValueError(f"scan draw height {grid.z_draw} differs from the paper top {paper_top_z}")
        s_max = (grid.z_lift - grid.z_draw) / BURGER_LIFT_HEIGHT
        scales = np.arange(int(np.floor(s_max / SCALE_STEP + GRID_EPS)), 0, -1) * SCALE_STEP
        cx = np.arange(grid.x[0], grid.x[-1] + GRID_EPS, CENTRE_STEP)
        cy = np.arange(grid.y[0], grid.y[-1] + GRID_EPS, CENTRE_STEP)
        best_scale = 0.0
        feasible: dict[int, np.ndarray] = {}
        for k in range(len(grid.yaws)):
            for s in scales:
                if s < best_scale - GRID_EPS:
                    break
                mask = self._feasible(k, region, float(s), paper_top_z, cx, cy)
                if mask.any():
                    if s > best_scale + GRID_EPS:
                        best_scale = float(s)
                        feasible = {}
                    feasible[k] = mask
                    break
        if not feasible:
            raise ValueError("no scale on the search grid places the region in ok cells inside the cam_high image")
        k, centre = self._best_candidate(feasible, region, best_scale, cx, cy)
        canvas_map = CanvasMap(scale=best_scale, burger_centre_xy=region.centre_xy(), ur3_centre_xy=centre,
                               paper_top_z=paper_top_z)
        return CanvasConfig(arm="right", pen_yaw=float(grid.yaws[k]), canvas_map=canvas_map,
                            paper=self.paper(region, canvas_map))

    def region_box(self, region: BurgerRegion, canvas_map: CanvasMap) -> GridBox | None:
        """Scan-grid box enclosing the mapped region; None when the region leaves the scanned grid."""
        hx, hy = region.half_size_xy()
        s = canvas_map.scale
        cx, cy = canvas_map.ur3_centre_xy
        i0, i1, inside_x = self._index_range(self._reach.grid.x, np.array([cx - s * hx]), np.array([cx + s * hx]))
        j0, j1, inside_y = self._index_range(self._reach.grid.y, np.array([cy - s * hy]), np.array([cy + s * hy]))
        if not (inside_x[0] and inside_y[0]):
            return None
        return GridBox(i0=int(i0[0]), i1=int(i1[0]), j0=int(j0[0]), j1=int(j1[0]))

    def region_corners(self, region: BurgerRegion, canvas_map: CanvasMap) -> np.ndarray:
        """(4, 3) world corners of the mapped region at the paper top, in drawing order around the rectangle."""
        hx, hy = region.half_size_xy()
        s = canvas_map.scale
        cx, cy = canvas_map.ur3_centre_xy
        signs = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        painter = np.column_stack([cx + signs[:, 0] * s * hx, cy + signs[:, 1] * s * hy,
                                   np.full(4, canvas_map.paper_top_z)])
        return self._frame.to_world(painter)

    def project(self, world: np.ndarray) -> np.ndarray:
        """(..., 3) world points -> (..., 3): image column u, row v (px, origin top left), depth along the optical
        axis (m)."""
        cam = self._cam
        right, up = cam.axes()
        forward = np.cross(up, right)
        width, height = cam.resolution
        focal = 0.5 * height / np.tan(0.5 * np.radians(cam.fovy_deg))
        d = np.asarray(world, dtype=float) - np.asarray(cam.lens, dtype=float)
        depth = d @ forward
        u = 0.5 * width + focal * (d @ right) / depth
        v = 0.5 * height - focal * (d @ up) / depth
        return np.stack([u, v, depth], axis=-1)

    def paper(self, region: BurgerRegion, canvas_map: CanvasMap) -> PaperPlacement:
        hx, hy = region.half_size_xy()
        need_x = 2 * canvas_map.scale * hx + 2 * PAPER_MARGIN
        need_y = 2 * canvas_map.scale * hy + 2 * PAPER_MARGIN
        for _, short, long in ISO_SHEETS:
            long_x = need_x <= long and need_y <= short
            long_y = need_x <= short and need_y <= long
            if long_x and long_y:
                size = (long, short) if need_x >= need_y else (short, long)
            elif long_x:
                size = (long, short)
            elif long_y:
                size = (short, long)
            else:
                continue
            return PaperPlacement(size_xy=size, centre_xy=canvas_map.ur3_centre_xy, thickness=PAPER_THICKNESS)
        raise ValueError(f"region {need_x:.3f} x {need_y:.3f} m with margins exceeds every sheet A5-A2")

    @staticmethod
    def _index_range(axis: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices of the grid points enclosing each interval [lo, hi], and whether they exist on the grid."""
        step = float(axis[1] - axis[0])
        i0 = np.floor((lo - axis[0]) / step + GRID_EPS).astype(np.int64)
        i1 = np.ceil((hi - axis[0]) / step - GRID_EPS).astype(np.int64)
        inside = (i0 >= 0) & (i1 <= len(axis) - 1)
        return np.clip(i0, 0, len(axis) - 1), np.clip(i1, 0, len(axis) - 1), inside

    def _feasible(self, k: int, region: BurgerRegion, s: float, paper_top_z: float, cx: np.ndarray,
                  cy: np.ndarray) -> np.ndarray:
        """(len(cx), len(cy)) bool: feasibility of each centre at yaw index k and scale s."""
        grid = self._reach.grid
        hx, hy = region.half_size_xy()
        i0, i1, in_x = self._index_range(grid.x, cx - s * hx, cx + s * hx)
        j0, j1, in_y = self._index_range(grid.y, cy - s * hy, cy + s * hy)
        bad = np.zeros((len(grid.x) + 1, len(grid.y) + 1))
        bad[1:, 1:] = np.cumsum(np.cumsum(~self._reach.ok[k], axis=0), axis=1)
        i0, i1, j0, j1 = i0[:, None], i1[:, None], j0[None, :], j1[None, :]
        count = bad[i1 + 1, j1 + 1] - bad[i0, j1 + 1] - bad[i1 + 1, j0] + bad[i0, j0]
        mask = (count == 0) & in_x[:, None] & in_y[None, :]
        world_x = cx[:, None] + self._frame.origin_world[0]
        world_y = cy[None, :] + self._frame.origin_world[1]
        world_z = paper_top_z + self._frame.origin_world[2]
        width, height = self._cam.resolution
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                corner = np.stack(np.broadcast_arrays(world_x + sx * s * hx, world_y + sy * s * hy,
                                                      np.full((1, 1), world_z)), axis=-1)
                pixel = self.project(corner)
                mask &= ((pixel[..., 2] > 0.0) & (pixel[..., 0] >= 0.0) & (pixel[..., 0] <= width)
                         & (pixel[..., 1] >= 0.0) & (pixel[..., 1] <= height))
        return mask

    def _best_candidate(self, feasible: dict[int, np.ndarray], region: BurgerRegion, s: float, cx: np.ndarray,
                        cy: np.ndarray) -> tuple[int, tuple[float, float]]:
        grid = self._reach.grid
        lim = self._limits
        hx, hy = region.half_size_xy()
        i0, i1, _ = self._index_range(grid.x, cx - s * hx, cx + s * hx)
        j0, j1, _ = self._index_range(grid.y, cy - s * hy, cy + s * hy)
        scores: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # yaw index -> (x index, y index, score)
        for k in sorted(feasible):
            normalized = np.minimum(self._reach.elbow_margin[k] / lim.elbow_band_deg,
                                    self._reach.wrist_margin[k] / lim.wrist_axis_band)
            ia, ib = np.nonzero(feasible[k])
            boxes = np.stack([i0[ia], i1[ia], j0[ib], j1[ib]], axis=1)
            unique, inverse = np.unique(boxes, axis=0, return_inverse=True)
            box_score = np.array([normalized[b[0]:b[1] + 1, b[2]:b[3] + 1].min() for b in unique])
            scores[k] = (ia, ib, box_score[inverse.reshape(-1)])
        best = max(float(score.max()) for _, _, score in scores.values())
        k = next(k for k in sorted(scores) if float(scores[k][2].max()) >= best - MARGIN_TIE)
        ia, ib, score = scores[k]
        tied = np.column_stack([cx[ia], cy[ib]])[score >= best - MARGIN_TIE]
        pick = tied[int(np.argmin(np.linalg.norm(tied - tied.mean(axis=0), axis=1)))]
        return k, (float(pick[0]), float(pick[1]))
