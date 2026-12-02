"""Tool-tip targets of a visit to the ink station (`InkStationConfig`), from where the tip is, tool vertical.

From the start point: straight up to `clearance` above the rim, across to above the dish centre, down to `dip_depth`
below the rim (the brush in the ink), held `HOLD_ROWS` rows, up to `WIPE_HEIGHT` above the rim, across `wipe_length`
along painter +x towards the rim (the wipe), and up to the clearance again. Steps of at most `step_xy` across and
`step_z` up or down per row.
"""

import numpy as np

from ur3_draw.config.ink_station_config import InkStationConfig

HOLD_ROWS: int = 6
WIPE_HEIGHT: float = 0.001  # m above the rim


def _line(a: np.ndarray, b: np.ndarray, step_xy: float, step_z: float) -> list[np.ndarray]:
    n = max(1, int(np.ceil(max(np.linalg.norm(b[:2] - a[:2]) / step_xy, abs(b[2] - a[2]) / step_z))))
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def visit_targets(start: np.ndarray, station: InkStationConfig, painter_origin: np.ndarray, paper_top: float,
                  clearance: float, step_xy: float, step_z: float) -> np.ndarray:
    """(n, 3) world targets; `start` (3,) world, `paper_top` world z."""
    centre = np.asarray(painter_origin, dtype=float)[:2] + np.asarray(station.centre_xy, dtype=float)
    rim = paper_top + station.top_height
    top = rim + clearance
    start = np.asarray(start, dtype=float)
    points = [start]
    for target in (np.array([start[0], start[1], max(top, start[2])]), np.array([centre[0], centre[1], top]),
                   np.array([centre[0], centre[1], rim - station.dip_depth])):
        points += _line(points[-1], target, step_xy, step_z)
    points += [points[-1].copy() for _ in range(HOLD_ROWS)]
    wipe_start = np.array([centre[0], centre[1], rim + WIPE_HEIGHT])
    points += _line(points[-1], wipe_start, step_xy, step_z)
    points += _line(points[-1], wipe_start + np.array([station.wipe_length, 0.0, 0.0]), step_xy, step_z)
    points += _line(points[-1], np.array([points[-1][0], points[-1][1], top]), step_xy, step_z)
    return np.array(points[1:])
