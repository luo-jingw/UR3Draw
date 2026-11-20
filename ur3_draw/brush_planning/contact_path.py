"""Handle rows that make the dragged contact (`DraggedFootprintModel`) follow a given contact path.

`ContactPathPlanner(spacing, arc_threshold_deg).handle_rows(contact_xy, depth, lag)` -> `ContactRows`.

Inputs: the contact path c_0 ... c_(N-1) (painter m, in writing order, consecutive samples at most a row apart), the
planned depth d_k of each sample and the dragged model's lag r_k = lag_touch + k_lag min(d_k, max_depth) at it.

Inverse pursuit. Under tension the dragged model tows the contact along the line to the handle until it is at the lag
(`DraggedFootprintModel`, step 3: c <- h + r (c - h) / |c - h|). A handle placed at h = c + r t, with t the path's
unit tangent at c, therefore pulls the contact along t, i.e. along the path:
- straight segment: with the contact at c_(k-1) and the handle moving from c_(k-1) + r_(k-1) t to c_k + r_k t, every
  interpolated handle position lies on the segment's line at distance r_(k-1) + a (|c_k - c_(k-1)| + r_k - r_(k-1))
  from c_(k-1) while the interpolated lag is r_(k-1) + a (r_k - r_(k-1)) (a in (0, 1], linear sub-steps of xy and
  depth as `BrushInk`), so the contact is under tension and is towed to c_(k-1) + a (c_k - c_(k-1)): it reaches c_k
  exactly, for any depth profile along the segment;
- curve: the tangent at an interior sample is the bisector t_k = unit(e_k + e_(k+1)) of the directions e_k of the
  segment into it and e_(k+1) of the segment out of it (sample 0: e_1; the last sample: its incoming segment). The
  discrete pursuit then leaves the contact off the path by an amount of second order in the turn per sample; a lateral
  offset of the contact decays over about one lag of travel (the tractrix of the pursuit).
- corner: where the turn theta_k from e_k to e_(k+1) at an interior sample exceeds `arc_threshold_deg`, the sample's
  row places the handle on the incoming direction, h = c_k + r_k e_k (the contact arrives exactly along the incoming
  segment), and n = ceil(r_k |theta_k| / spacing) arc rows swing the handle about the planted contact on the circle
  of radius r_k, row j at c_k + r_k R(theta_k j / n) e_k, at the sample's depth (GUO25 折笔: the tip stays planted and
  the handle swings an arc of radius equal to the tip lag). The interpolated sub-steps between arc rows run on chords
  inside that circle, so the contact reads as loose (|h - c| <= r) and holds at c_k; after the last arc row the
  handle leads along e_(k+1) and the next row tows the contact straight along the next segment. A reversal
  (theta = 180 deg) swings counter-clockwise.

Rows (`ContactRows`), in writing order: per sample its row (`arc` False), then its arc rows (`arc` True); each row
carries the index of the contact sample it serves (`sample_of_row`) and that sample's depth.

Limits:
- The construction keeps the contact on the path only if the contact starts at c_0 with the deflection along -t_0
  (trailing). The touch-down that achieves this is the caller's (`BrushTargetBuilder`).
- Depth changes along a curve change the lag between samples; only straight segments are exact for any depth
  profile.
- The handle must move away from the contact: when the lag shrinks faster than the path advances,
  r_k - r_(k-1) < -|c_k - c_(k-1)| (the depth falling by more than |c_k - c_(k-1)| / k_lag per sample), the handle
  moves back towards the contact, the contact reads as loose and holds, and the press level grows.
- During an arc the contact holds only while every arc row stays within the lag of the actual contact. A contact
  displaced from c_k (tracking error, an earlier deviation) by e is towed by up to e while the handle swings; the
  arc is about the planned c_k, not the actual contact.
- The rows of an arc are loose, and the press level grows on them at the dragged model's swing rate: per row by
  (sub-steps per row) x substep_dt / press_time times the growth weight of the arc's handle steps, swing_growth plus
  (1 - swing_growth) times their radial share (`DraggedFootprintModel`, step 3): 0.083 per row with swing_growth 1
  and press_time 0.6 s, below 0.01 per row with swing_growth 0. The bristle tip turns with the handle and sweeps the
  sector of radius R (the tip reach) about c_k from -e_k to -e_(k+1), behind the contact on the outer side of the
  corner.
- Turns at or below `arc_threshold_deg` are taken without an arc: the handle rotates its lead within one row and the
  contact is pulled off the path by an amount growing with the turn (a polyline vertex of the median usually falls
  between two samples, so a sharp corner can be split into two turns of about half its angle).
"""

from dataclasses import dataclass

import numpy as np

MIN_SEGMENT: float = 1e-12  # m, segment length below which a segment has no own direction
ARC_EPS: float = 1e-9  # rows per arc length rounding tolerance
DEFAULT_ARC_THRESHOLD_DEG: float = 35.0  # `ContactPathSettings.default()`, chosen from the sweep in docs/ur3_brush.md


@dataclass(frozen=True)
class ContactPathSettings:
    """The contact path of a glyph plan (`GlyphPlanner`), recorded in the episode attribute `motion`."""
    arc_threshold_deg: float  # turn at a sample above which the handle swings an arc about the planted contact

    @staticmethod
    def default() -> "ContactPathSettings":
        return ContactPathSettings(arc_threshold_deg=DEFAULT_ARC_THRESHOLD_DEG)


@dataclass(frozen=True)
class ContactRows:
    handle_xy: np.ndarray  # (M, 2) painter m, handle (tip-site) xy of each row
    depth: np.ndarray  # (M,) m, planned press depth of each row (the depth of the sample it serves)
    sample_of_row: np.ndarray  # (M,) int, index of the contact sample each row serves
    arc: np.ndarray  # (M,) bool, row of a corner arc about its planted contact sample


class ContactPathPlanner:
    def __init__(self, spacing: float, arc_threshold_deg: float) -> None:
        """`spacing`: largest handle travel per arc row (m), the planner's row spacing; `arc_threshold_deg`: turn at a
        sample above which the handle swings an arc about it, in [0, 180)."""
        if spacing <= 0.0:
            raise ValueError(f"spacing {spacing}, expected > 0")
        if not 0.0 <= arc_threshold_deg < 180.0:
            raise ValueError(f"arc_threshold_deg {arc_threshold_deg}, expected in [0, 180)")
        self.spacing = spacing
        self.arc_threshold_deg = arc_threshold_deg

    def handle_rows(self, contact_xy: np.ndarray, depth: np.ndarray, lag: np.ndarray) -> ContactRows:
        """Rows for the (N, 2) contact path `contact_xy` with (N,) depths and (N,) lags (m, > 0)."""
        c = np.asarray(contact_xy, dtype=float)
        d = np.asarray(depth, dtype=float)
        r = np.asarray(lag, dtype=float)
        n = len(c)
        if n < 2 or c.shape != (n, 2) or d.shape != (n,) or r.shape != (n,):
            raise ValueError(f"contact path {c.shape}, depth {d.shape}, lag {r.shape}: expected (N, 2), (N,), (N,), "
                             "N >= 2")
        if np.any(r <= 0.0):
            raise ValueError("lags must be positive")
        segment = ContactPathPlanner.segment_directions(c)
        threshold = np.radians(self.arc_threshold_deg)
        xy: list[np.ndarray] = []
        row_depth: list[float] = []
        sample: list[int] = []
        arc: list[bool] = []
        for k in range(n):
            turn = 0.0
            if k == 0:
                lead = segment[0]
            elif k == n - 1:
                lead = segment[-1]
            else:
                into, out = segment[k - 1], segment[k]
                turn = ContactPathPlanner.signed_angle(into, out)
                if abs(turn) > threshold:
                    lead = into
                else:
                    lead = ContactPathPlanner.unit(into + out)
                    turn = 0.0
            xy.append(c[k] + r[k] * lead)
            row_depth.append(float(d[k]))
            sample.append(k)
            arc.append(False)
            if turn != 0.0:
                for direction in self.arc_directions(segment[k - 1], turn, float(r[k])):
                    xy.append(c[k] + r[k] * direction)
                    row_depth.append(float(d[k]))
                    sample.append(k)
                    arc.append(True)
        return ContactRows(handle_xy=np.array(xy), depth=np.array(row_depth),
                           sample_of_row=np.array(sample, dtype=np.int64), arc=np.array(arc, dtype=bool))

    def arc_directions(self, start: np.ndarray, turn: float, radius: float) -> np.ndarray:
        """(n, 2) unit directions from a planted contact to the handle on an arc of `radius` (m) that turns the unit
        `start` by `turn` (rad, counter-clockwise positive) in n = ceil(radius |turn| / spacing) rows, the last at
        `start` turned by `turn`; (0, 2) for a zero turn."""
        rows = int(np.ceil(radius * abs(turn) / self.spacing - ARC_EPS))
        if rows <= 0:
            return np.zeros((0, 2))
        angles = turn * np.arange(1, rows + 1) / rows
        cos, sin = np.cos(angles), np.sin(angles)
        return np.stack([cos * start[0] - sin * start[1], sin * start[0] + cos * start[1]], axis=1)

    @staticmethod
    def segment_directions(xy: np.ndarray) -> np.ndarray:
        """(N - 1, 2) unit direction of each segment of the (N, 2) path; a segment shorter than `MIN_SEGMENT` takes
        the direction of the nearest longer one."""
        delta = np.diff(xy, axis=0)
        length = np.linalg.norm(delta, axis=1)
        moving = np.flatnonzero(length > MIN_SEGMENT)
        if len(moving) == 0:
            raise ValueError("contact path has zero length")
        nearest = moving[np.abs(np.arange(len(delta))[:, None] - moving[None, :]).argmin(axis=1)]
        return delta[nearest] / length[nearest, None]

    @staticmethod
    def signed_angle(a: np.ndarray, b: np.ndarray) -> float:
        """Angle (rad, in (-pi, pi]) from unit `a` to unit `b`, counter-clockwise positive; a reversal is +pi."""
        angle = float(np.arctan2(a[0] * b[1] - a[1] * b[0], float(np.dot(a, b))))
        return np.pi if angle == -np.pi else angle

    @staticmethod
    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)
