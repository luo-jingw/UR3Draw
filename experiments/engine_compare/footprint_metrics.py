"""Per-frame footprints of an `EngineTrace` and their steady-state and turn summaries.

The footprint of a frame is the set of engine-reported bristle-plane contact points. Distances are measured from the
handle axis (ferrule-centre xy) in the frame of the current drag direction m: lead = max (p - c)·m, tail =
max -(p - c)·m, width = extent across m. The bristle direction is the unit vector from the axis to the area centroid
of the contact hull.
"""

from dataclasses import dataclass

import numpy as np

from experiments.engine_compare.scenario import DEFAULT_MOTION, DEFAULT_TUFT, HandlePath, ScenarioCase
from experiments.engine_compare.trace_record import EngineTrace

MIN_DIRECTION_OFFSET = 2e-4   # m, centroid offset below which the bristle direction is undefined


def convex_hull(points: np.ndarray) -> np.ndarray:
    """(K, 2) counter-clockwise hull of (N, 2) points (monotone chain); fewer than 3 points are returned as given."""
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts

    def half(seq: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0:
                    out.pop()
                else:
                    break
            out.append(p)
        return out

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """(2,) area centroid of a polygon; the vertex mean for fewer than 3 vertices or zero area."""
    if len(poly) < 3:
        return poly.mean(axis=0)
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum()
    if abs(area) < 1e-14:
        return poly.mean(axis=0)
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6.0 * area)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@dataclass(frozen=True)
class FrameFootprint:
    t: float
    travel: float                  # m of drag travel
    handle_xy: np.ndarray          # (2,)
    depth: float                   # m, plane z minus handle-axis rest-tip z
    motion_dir: np.ndarray         # (2,) unit
    contacts_xy: np.ndarray        # (n, 2)
    hull: np.ndarray               # (K, 2)
    area: float                    # m^2 of the hull
    width: float                   # m across the drag direction
    lead: float                    # m ahead of the axis
    tail: float                    # m behind the axis
    direction: np.ndarray | None   # (2,) unit bristle direction, None when the centroid is at the axis


@dataclass(frozen=True)
class LineSummary:
    case_name: str
    depth: float
    heading_deg: float
    frames: int                    # steady-state frames with contacts
    width: float                   # m, mean over the steady window
    width_std: float
    lead: float
    tail: float
    area: float                    # m^2
    trail_angle_deg: float         # mean angle between the bristle direction and -m
    max_penetration: float         # m, largest penetration over the whole run (>= 0)
    contacts_per_frame: float


@dataclass(frozen=True)
class TurnSummary:
    case_name: str
    depth: float
    travel_after_corner: np.ndarray    # (F,) m
    angle_error_deg: np.ndarray        # (F,) angle between the bristle direction and the new trailing direction
    settle_travel: float               # m after the corner until the error stays below 20 degrees, nan if never
    tail_before: float                 # m, tail on the first leg just before the corner
    tail_after: float                  # m, tail at the end of the second leg


def trace_case(trace: EngineTrace) -> ScenarioCase:
    m = trace.meta
    return ScenarioCase(m.case_name, m.case_kind, m.depth, m.heading_deg)


class FootprintAnalyzer:
    """Computes frame footprints and summaries for traces of the shared scenario."""

    def __init__(self, steady_from: float, steady_to: float) -> None:
        self.steady_from = steady_from    # m of travel where the steady window of a line starts
        self.steady_to = steady_to

    def frames(self, trace: EngineTrace) -> list[FrameFootprint]:
        path = HandlePath(trace_case(trace), DEFAULT_TUFT, DEFAULT_MOTION)
        out: list[FrameFootprint] = []
        for k, t in enumerate(trace.times):
            c = trace.handle_xyz[k, :2]
            depth = DEFAULT_TUFT.length - trace.handle_xyz[k, 2]
            m = path.motion_direction(float(t))
            n = np.array([-m[1], m[0]])
            pts = trace.contacts(k)[:, :2].astype(np.float64)
            if len(pts) == 0:
                out.append(FrameFootprint(float(t), path.travel(float(t)), c, depth, m, pts, pts, 0.0, 0.0, 0.0,
                                          0.0, None))
                continue
            rel = pts - c
            along = rel @ m
            across = rel @ n
            hull = convex_hull(pts)
            centroid = polygon_centroid(hull) - c
            norm = float(np.linalg.norm(centroid))
            direction = centroid / norm if norm > MIN_DIRECTION_OFFSET else None
            out.append(FrameFootprint(
                t=float(t), travel=path.travel(float(t)), handle_xy=c, depth=depth, motion_dir=m,
                contacts_xy=pts, hull=hull, area=polygon_area(hull), width=float(across.max() - across.min()),
                lead=float(along.max()), tail=float(-along.min()), direction=direction,
            ))
        return out

    def line_summary(self, trace: EngineTrace, frames: list[FrameFootprint]) -> LineSummary:
        path = HandlePath(trace_case(trace), DEFAULT_TUFT, DEFAULT_MOTION)
        steady = [f for f in frames
                  if self.steady_from <= f.travel <= self.steady_to and f.t <= path.t_drag1 and len(f.contacts_xy)]
        angles = [np.degrees(np.arccos(np.clip(f.direction @ (-f.motion_dir), -1.0, 1.0)))
                  for f in steady if f.direction is not None]
        widths = np.array([f.width for f in steady]) if steady else np.array([np.nan])
        counts = trace.contact_offsets[1:] - trace.contact_offsets[:-1]
        return LineSummary(
            case_name=trace.meta.case_name, depth=trace.meta.depth, heading_deg=trace.meta.heading_deg,
            frames=len(steady), width=float(widths.mean()), width_std=float(widths.std()),
            lead=float(np.mean([f.lead for f in steady])) if steady else float("nan"),
            tail=float(np.mean([f.tail for f in steady])) if steady else float("nan"),
            area=float(np.mean([f.area for f in steady])) if steady else float("nan"),
            trail_angle_deg=float(np.mean(angles)) if angles else float("nan"),
            max_penetration=float(max(0.0, -float(trace.contact_dist.min()))) if len(trace.contact_dist) else 0.0,
            contacts_per_frame=float(counts.mean()),
        )

    def turn_summary(self, trace: EngineTrace, frames: list[FrameFootprint]) -> TurnSummary:
        path = HandlePath(trace_case(trace), DEFAULT_TUFT, DEFAULT_MOTION)
        corner = path.legs[0][1]
        after = [f for f in frames if corner <= f.travel and f.t <= path.t_drag1]
        trailing = -path.legs[1][0]
        travel = np.array([f.travel - corner for f in after])
        errors = np.array([
            np.degrees(np.arccos(np.clip(f.direction @ trailing, -1.0, 1.0))) if f.direction is not None else np.nan
            for f in after
        ])
        settle = float("nan")
        bad = np.where(~(errors < 20.0))[0]
        if len(errors) and (len(bad) == 0 or bad[-1] < len(errors) - 1):
            settle = float(travel[bad[-1] + 1]) if len(bad) else 0.0
        before = [f for f in frames if corner - 3e-3 <= f.travel < corner and len(f.contacts_xy)]
        end = [f for f in after if f.travel >= path.drag_length - 3e-3 and len(f.contacts_xy)]
        return TurnSummary(
            case_name=trace.meta.case_name, depth=trace.meta.depth, travel_after_corner=travel,
            angle_error_deg=errors, settle_travel=settle,
            tail_before=float(np.mean([f.tail for f in before])) if before else float("nan"),
            tail_after=float(np.mean([f.tail for f in end])) if end else float("nan"),
        )
