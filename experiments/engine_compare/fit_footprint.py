"""Fits k_radius, k_tail and turn_length of the kinematic footprint model to physical bristle-tuft traces.

- k_radius, k_tail: least squares through the origin on the steady-state line metrics of every pressed case
  (depth > 0): width = 2·k_radius·d, tail = (k_radius + k_tail)·d.
- turn_length: grid search over 0.1–50 mm minimising the RMS difference between the kinematic and the physical bristle
  direction (angle to the new trailing direction) over the first 15 mm after the corner of every pressed turn case.
- Residuals: RMS of width, tail and lead (model lead = k_radius·d) over the line cases, and the IoU between the
  physical and the kinematic swept hull rasters per case, for the default and the fitted parameters.

Usage (project venv, PYTHONPATH = repository root):
    python experiments/engine_compare/fit_footprint.py --physical runs/engines/comparison/mujoco/full/wet_c3 \
        --label mujoco_wet_c3 --out runs/engines/comparison/footprint_fit.json
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.engine_compare.footprint_metrics import FootprintAnalyzer, FrameFootprint, trace_case
from experiments.engine_compare.ink_raster import InkRaster, mask_iou
from experiments.engine_compare.kinematic_footprint import DEFAULT_PARAMS, KinematicFootprintModel, KinematicParams
from experiments.engine_compare.scenario import DEFAULT_MOTION, DEFAULT_TUFT, HandlePath
from experiments.engine_compare.trace_record import EngineTrace

UPDATE_INTERVAL = 0.001
RASTER_PX_PER_M = 5000.0           # 0.2 mm pixels
TURN_WINDOW = 0.015                # m after the corner


@dataclass(frozen=True)
class FitResiduals:
    width_rms: float               # m
    tail_rms: float
    lead_rms: float
    turn_angle_rms_deg: float
    swept_iou_mean: float
    swept_iou_min: float


@dataclass(frozen=True)
class FootprintFit:
    physical_label: str
    physical_dir: str
    line_cases: int
    turn_cases: int
    default: KinematicParams
    fitted: KinematicParams
    default_residuals: FitResiduals
    fitted_residuals: FitResiduals
    turn_length_grid: list[float]          # m
    turn_rms_grid_deg: list[float]


@dataclass(frozen=True)
class CaseData:
    trace: EngineTrace
    frames: list[FrameFootprint]
    path: HandlePath


def kinematic_frames(case_data: CaseData, params: KinematicParams) -> list[tuple[float, np.ndarray, np.ndarray | None]]:
    """(time, polygon, bristle direction) of the kinematic model at the trace's sample times."""
    model = KinematicFootprintModel(params)
    path = case_data.path
    out: list[tuple[float, np.ndarray, np.ndarray | None]] = []
    sample_times = list(case_data.trace.times)
    next_sample = 0
    steps = int(round(path.duration / UPDATE_INTERVAL))
    for k in range(steps + 1):
        t = k * UPDATE_INTERVAL
        handle = path.position(t)
        footprint = model.advance(handle[:2], DEFAULT_TUFT.length - handle[2])
        while next_sample < len(sample_times) and sample_times[next_sample] <= t + 1e-9:
            if footprint is None:
                out.append((t, np.zeros((0, 2)), None))
            else:
                out.append((t, footprint.polygon_xy, footprint.bristle_dir))
            next_sample += 1
    return out


def swept_mask(polygons: list[np.ndarray], path_xy: np.ndarray) -> np.ndarray:
    raster = InkRaster.around_path(path_xy, 0.03, RASTER_PX_PER_M)
    for poly in polygons:
        raster.stamp_polygon(poly)
    return raster.mask()


def turn_rms(cases: list[CaseData], params: KinematicParams) -> float:
    diffs: list[float] = []
    for c in cases:
        corner = c.path.legs[0][1]
        trailing = -c.path.legs[1][0]
        kin = kinematic_frames(c, params)
        for f, (_, _, u) in zip(c.frames, kin):
            if not (corner <= f.travel <= corner + TURN_WINDOW) or f.direction is None or u is None:
                continue
            phys = np.degrees(np.arccos(np.clip(f.direction @ trailing, -1.0, 1.0)))
            model = np.degrees(np.arccos(np.clip(u @ trailing, -1.0, 1.0)))
            diffs.append(phys - model)
    return float(np.sqrt(np.mean(np.square(diffs)))) if diffs else float("nan")


def residuals(lines: list[CaseData], turns: list[CaseData], analyzer: FootprintAnalyzer,
              params: KinematicParams) -> FitResiduals:
    w_err: list[float] = []
    t_err: list[float] = []
    l_err: list[float] = []
    ious: list[float] = []
    for c in lines:
        s = analyzer.line_summary(c.trace, c.frames)
        d = c.trace.meta.depth
        w_err.append(s.width - 2.0 * params.k_radius * d)
        t_err.append(s.tail - (params.k_radius + params.k_tail) * d)
        l_err.append(s.lead - params.k_radius * d)
    for c in lines + turns:
        path_xy = np.array([f.handle_xy for f in c.frames])
        kin = kinematic_frames(c, params)
        phys_mask = swept_mask([f.hull for f in c.frames], path_xy)
        kin_mask = swept_mask([poly for _, poly, _ in kin], path_xy)
        ious.append(mask_iou(phys_mask, kin_mask))

    def rms(v: list[float]) -> float:
        a = np.array(v, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan")

    iou = np.array([v for v in ious if np.isfinite(v)])
    return FitResiduals(rms(w_err), rms(t_err), rms(l_err), turn_rms(turns, params),
                        float(iou.mean()) if len(iou) else float("nan"),
                        float(iou.min()) if len(iou) else float("nan"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyzer = FootprintAnalyzer(steady_from=0.015, steady_to=0.030)
    lines: list[CaseData] = []
    turns: list[CaseData] = []
    for p in sorted(args.physical.glob("*.npz")):
        trace = EngineTrace.load(p)
        if trace.meta.depth <= 0.0:
            continue
        data = CaseData(trace, analyzer.frames(trace), HandlePath(trace_case(trace), DEFAULT_TUFT, DEFAULT_MOTION))
        (lines if trace.meta.case_kind == "line" else turns).append(data)
    depth = np.array([c.trace.meta.depth for c in lines])
    summaries = [analyzer.line_summary(c.trace, c.frames) for c in lines]
    width = np.array([s.width for s in summaries])
    tail = np.array([s.tail for s in summaries])
    ok = np.isfinite(width) & np.isfinite(tail)
    k_radius = float(np.sum(width[ok] * depth[ok]) / (2.0 * np.sum(depth[ok] ** 2)))
    k_total = float(np.sum(tail[ok] * depth[ok]) / np.sum(depth[ok] ** 2))
    grid = list(np.geomspace(1e-4, 5e-2, 28))
    grid_rms = [turn_rms(turns, KinematicParams(k_radius, k_total - k_radius, float(lam))) for lam in grid]
    finite = [i for i, v in enumerate(grid_rms) if np.isfinite(v)]
    best = min(finite, key=lambda i: grid_rms[i]) if finite else 0
    fitted = KinematicParams(k_radius, k_total - k_radius, float(grid[best]))
    fit = FootprintFit(
        physical_label=args.label, physical_dir=str(args.physical), line_cases=len(lines), turn_cases=len(turns),
        default=DEFAULT_PARAMS, fitted=fitted,
        default_residuals=residuals(lines, turns, analyzer, DEFAULT_PARAMS),
        fitted_residuals=residuals(lines, turns, analyzer, fitted),
        turn_length_grid=[float(v) for v in grid], turn_rms_grid_deg=grid_rms,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(asdict(fit), indent=1))
    print(json.dumps({"fitted": asdict(fitted), "default_residuals": asdict(fit.default_residuals),
                      "fitted_residuals": asdict(fit.fitted_residuals)}, indent=1))


if __name__ == "__main__":
    main()
