"""Fit of BURGER's drawing region onto the UR3 reachability map at a given pen yaw: scale and centre of the canvas map,
and the paper sheet.

Region: `BurgerRegion` (`configs/burger_region.json`), an axis-aligned rectangle of pen-down targets in BURGER's
painter frame. Under a canvas map with scale s and UR3 centre c it becomes the rectangle c +- s * half size at the
paper top.

Feasibility of (yaw, s, c):
- the grid-aligned box of scan points enclosing the mapped rectangle lies inside the scanned grid and every point in
  it is ok for that yaw;
- the four corners of the mapped rectangle at the paper top project inside the `cam_high` image (pinhole model of the
  layout: optical centre `lens`, axes `CameraLayout.axes()`, vertical field of view `fovy_deg`, square pixels).

Search, per yaw of the map: s on a grid of `SCALE_STEP` from s_max down, where s_max is the largest scale whose lift
height (BURGER's 0.09 m above the canvas top) and end-ramp top (0.23 m above it) the scan covers,
s_max = min((z_lift - z_draw) / 0.09, (z_ramp - z_draw) / 0.23); c on a grid of `CENTRE_STEP` over the scanned area.
A yaw's fit is its largest feasible s and, at that s, its largest score: the minimum over the enclosing box of
min(elbow margin / elbow band, wrist-axis margin / wrist-axis band), in band units. The best fit is the largest s
over all yaws, then the largest score. A yaw is tied with the best fit when it reaches the same s and its score lies
within `MARGIN_TIE` of the best score. The pen axis is the wrist_3 axis, so the arm's joints other than wrist_3, and
with them both margins, do not depend on the yaw; margins of one point at different yaws differ by the IK tolerance
only, and `MARGIN_TIE` lies above that difference.

`fit` works at the given pen yaw, which must be a yaw of the map and tied with the best fit; otherwise it raises.
Among that yaw's centres whose score lies within `MARGIN_TIE` of the best score, it takes the centre nearest their
centroid.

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
BURGER_RAMP_HEIGHT: float = 0.23  # m, painter-libero-single-v6 end-ramp top (0.25) - CANVAS_TOP_Z (0.02)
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
class YawFit:
    yaw: float  # rad
    scale: float  # largest feasible scale at this yaw; 0 when none
    score: float  # largest minimum margin at that scale, band units; -inf when no scale is feasible
    tied: bool  # same scale as the best fit and score within MARGIN_TIE of the best score


@dataclass(frozen=True)
class YawCandidates:
    scale: float  # largest feasible scale at this yaw; 0 when none
    ix: np.ndarray  # (N,) int, indices into the centre-x search grid of the feasible centres at that scale
    iy: np.ndarray  # (N,) int, indices into the centre-y search grid
    score: np.ndarray  # (N,) band units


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

    def fit(self, region: BurgerRegion, paper_top_z: float, pen_yaw: float) -> CanvasConfig:
        grid = self._reach.grid
        k = self._yaw_index(pen_yaw)
        candidates = self._search(region, paper_top_z)
        fits = self._yaw_fits(candidates)
        if not fits[k].tied:
            best = max(fits, key=lambda f: (f.scale, f.score))
            raise ValueError(f"pen yaw {np.degrees(pen_yaw):.1f} deg (scale {fits[k].scale}, score {fits[k].score:.4f})"
                             f" is not tied with the best fit (yaw {np.degrees(best.yaw):.1f} deg, scale {best.scale},"
                             f" score {best.score:.4f}, tolerance {MARGIN_TIE})")
        best_score = max(f.score for f in fits if f.scale == fits[k].scale)
        cx, cy = self._centre_grid()
        chosen = candidates[k]
        selected = chosen.score >= best_score - MARGIN_TIE
        tied = np.column_stack([cx[chosen.ix], cy[chosen.iy]])[selected]
        pick = tied[int(np.argmin(np.linalg.norm(tied - tied.mean(axis=0), axis=1)))]
        canvas_map = CanvasMap(scale=chosen.scale, burger_centre_xy=region.centre_xy(),
                               ur3_centre_xy=(float(pick[0]), float(pick[1])), paper_top_z=paper_top_z)
        return CanvasConfig(arm="right", pen_yaw=float(grid.yaws[k]), canvas_map=canvas_map,
                            paper=self.paper(region, canvas_map))

    def yaw_fits(self, region: BurgerRegion, paper_top_z: float) -> tuple[YawFit, ...]:
        """Per yaw of the map: its fit and whether it is tied with the best fit."""
        return self._yaw_fits(self._search(region, paper_top_z))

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

    def _yaw_index(self, pen_yaw: float) -> int:
        yaws = self._reach.grid.yaws
        difference = np.abs((yaws - pen_yaw + np.pi) % (2 * np.pi) - np.pi)
        k = int(np.argmin(difference))
        if difference[k] > GRID_EPS:
            raise ValueError(f"pen yaw {np.degrees(pen_yaw)} deg is not a yaw of the reachability map")
        return k

    def _centre_grid(self) -> tuple[np.ndarray, np.ndarray]:
        grid = self._reach.grid
        return (np.arange(grid.x[0], grid.x[-1] + GRID_EPS, CENTRE_STEP),
                np.arange(grid.y[0], grid.y[-1] + GRID_EPS, CENTRE_STEP))

    def _search(self, region: BurgerRegion, paper_top_z: float) -> list[YawCandidates]:
        """Per yaw: the largest feasible scale and the score of every feasible centre at that scale."""
        grid = self._reach.grid
        if abs(grid.z_draw - paper_top_z) > GRID_EPS:
            raise ValueError(f"scan draw height {grid.z_draw} differs from the paper top {paper_top_z}")
        s_max = min((grid.z_lift - grid.z_draw) / BURGER_LIFT_HEIGHT, (grid.z_ramp - grid.z_draw) / BURGER_RAMP_HEIGHT)
        scales = np.arange(int(np.floor(s_max / SCALE_STEP + GRID_EPS)), 0, -1) * SCALE_STEP
        cx, cy = self._centre_grid()
        empty = np.zeros(0, dtype=np.int64)
        result = []
        for k in range(len(grid.yaws)):
            found = YawCandidates(scale=0.0, ix=empty, iy=empty, score=np.zeros(0))
            for s in scales:
                mask = self._feasible(k, region, float(s), paper_top_z, cx, cy)
                if mask.any():
                    ix, iy = np.nonzero(mask)
                    found = YawCandidates(scale=float(s), ix=ix, iy=iy,
                                          score=self._scores(k, region, float(s), cx[ix], cy[iy]))
                    break
            result.append(found)
        return result

    def _scores(self, k: int, region: BurgerRegion, s: float, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        """(N,) score of each centre (cx[n], cy[n]) at yaw index k and scale s."""
        grid = self._reach.grid
        lim = self._limits
        hx, hy = region.half_size_xy()
        i0, i1, _ = self._index_range(grid.x, cx - s * hx, cx + s * hx)
        j0, j1, _ = self._index_range(grid.y, cy - s * hy, cy + s * hy)
        normalized = np.minimum(self._reach.elbow_margin[k] / lim.elbow_band_deg,
                                self._reach.wrist_margin[k] / lim.wrist_axis_band)
        boxes = np.stack([i0, i1, j0, j1], axis=1)
        unique, inverse = np.unique(boxes, axis=0, return_inverse=True)
        box_score = np.array([normalized[b[0]:b[1] + 1, b[2]:b[3] + 1].min() for b in unique])
        return box_score[inverse.reshape(-1)]

    def _yaw_fits(self, candidates: list[YawCandidates]) -> tuple[YawFit, ...]:
        yaws = self._reach.grid.yaws
        scores = [float(c.score.max()) if c.score.size else -np.inf for c in candidates]
        best_scale = max(c.scale for c in candidates)
        if best_scale <= 0.0:
            raise ValueError("no scale on the search grid places the region in ok cells inside the cam_high image")
        best_score = max(score for c, score in zip(candidates, scores) if c.scale == best_scale)
        return tuple(YawFit(yaw=float(yaw), scale=c.scale, score=score,
                            tied=bool(c.scale == best_scale and score >= best_score - MARGIN_TIE))
                     for yaw, c, score in zip(yaws, candidates, scores))
