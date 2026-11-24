"""Analyses trace directories of the engine comparison and writes per-variant summaries, tables and contact maps.

Usage (project venv, PYTHONPATH = repository root):
    python experiments/engine_compare/analyze_engines.py --out runs/engines/comparison/analysis \
        --label mujoco_dry=runs/engines/comparison/mujoco/full/dry --label kinematic=runs/engines/comparison/kinematic/default
Writes <out>/<label>.json (per-case rows and run statistics), <out>/<label>_maps.png and prints markdown tables.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.engine_compare.footprint_images import ContactMapRenderer, tile
from experiments.engine_compare.footprint_metrics import FootprintAnalyzer, FrameFootprint, LineSummary, trace_case
from experiments.engine_compare.ink_raster import InkRaster
from experiments.engine_compare.scenario import DEFAULT_MOTION, DEFAULT_TUFT, HandlePath
from experiments.engine_compare.trace_record import EngineTrace

RASTER_PX_PER_M = 10000.0          # 0.1 mm pixels
MAP_PX_PER_M = 8000.0
MAP_CASES = ("line_d04.0_h000", "line_d10.0_h000", "line_d14.0_h000", "turn_d10.0_h000")


@dataclass(frozen=True)
class LineRow:
    summary: LineSummary
    swept_width: float             # m, hull-union raster across the stroke, travel 10–25 mm


@dataclass(frozen=True)
class TurnRow:
    case_name: str
    depth: float
    settle_travel: float           # m
    error_at_2mm: float            # deg, bristle direction against the new trailing direction 2 mm after the corner
    error_at_5mm: float
    error_at_10mm: float
    tail_before: float
    tail_after: float


@dataclass(frozen=True)
class RunStats:
    label: str
    engine: str
    variant: str
    cases: int
    timestep: float
    steps: int
    step_wall_seconds: float
    steps_per_second: float
    real_time_factor: float
    max_penetration: float         # m over all cases
    all_finite: bool
    resets: int
    device: str
    gpu_mib: float


def swept_width(frames: list[FrameFootprint], path: HandlePath) -> float:
    xy = np.array([f.handle_xy for f in frames])
    raster = InkRaster.around_path(xy, 0.03, RASTER_PX_PER_M)
    for f in frames:
        if f.t <= path.t_drag1:
            raster.stamp_polygon(f.hull)
    direction, _ = path.legs[0]
    return raster.swept_width(np.zeros(2), direction, 0.010, 0.025, 0.0005)


def error_at(travel: np.ndarray, error: np.ndarray, at: float) -> float:
    sel = np.where(travel >= at)[0]
    return float(error[sel[0]]) if len(sel) else float("nan")


def analyze_dir(label: str, directory: Path, analyzer: FootprintAnalyzer, out: Path) -> dict[str, object]:
    lines: list[LineRow] = []
    turns: list[TurnRow] = []
    maps = []
    renderer = ContactMapRenderer(MAP_PX_PER_M, 0.03)
    traces = sorted(directory.glob("*.npz"))
    steps = 0
    wall = 0.0
    sim = 0.0
    penetration = 0.0
    finite = True
    resets = 0
    meta = None
    for path_npz in traces:
        trace = EngineTrace.load(path_npz)
        meta = trace.meta
        frames = analyzer.frames(trace)
        path = HandlePath(trace_case(trace), DEFAULT_TUFT, DEFAULT_MOTION)
        steps += meta.steps
        wall += meta.step_wall_seconds
        sim += meta.steps * meta.timestep
        finite = finite and meta.finite
        resets += meta.resets
        if len(trace.contact_dist):
            penetration = max(penetration, -float(trace.contact_dist.min()))
        if meta.case_kind == "line":
            lines.append(LineRow(analyzer.line_summary(trace, frames), swept_width(frames, path)))
        else:
            s = analyzer.turn_summary(trace, frames)
            turns.append(TurnRow(s.case_name, s.depth, s.settle_travel,
                                 error_at(s.travel_after_corner, s.angle_error_deg, 0.002),
                                 error_at(s.travel_after_corner, s.angle_error_deg, 0.005),
                                 error_at(s.travel_after_corner, s.angle_error_deg, 0.010),
                                 s.tail_before, s.tail_after))
        if meta.case_name in MAP_CASES:
            maps.append(renderer.render(f"{label} {meta.case_name}", frames, (0.0, 0.01, 0.02, 0.029)))
    if meta is None:
        raise ValueError(f"no traces in {directory}")
    stats = RunStats(label, meta.engine, meta.variant, len(traces), meta.timestep, steps, wall,
                     steps / wall if wall > 0 else float("nan"), sim / wall if wall > 0 else float("nan"),
                     penetration, finite, resets, meta.device, meta.gpu_mib)
    if maps:
        tile(maps, 4).save(out / f"{label}_maps.png")
    result: dict[str, object] = {
        "stats": asdict(stats),
        "lines": [{**asdict(r.summary), "swept_width": r.swept_width} for r in lines],
        "turns": [asdict(r) for r in turns],
    }
    (out / f"{label}.json").write_text(json.dumps(result, indent=1))
    return result


def depth_table(results: dict[str, dict[str, object]]) -> str:
    depths = sorted({round(r["depth"] * 1e3, 1) for res in results.values() for r in res["lines"]})
    head = "| Variant | " + " | ".join(f"{d:g} mm" for d in depths) + " |"
    rows = [head, "|" + "---|" * (len(depths) + 1)]
    for label, res in results.items():
        cells = []
        for d in depths:
            sel = [r for r in res["lines"] if round(r["depth"] * 1e3, 1) == d]
            w = np.nanmean([r["width"] for r in sel]) * 1e3 if sel else float("nan")
            sw = np.nanmean([r["swept_width"] for r in sel]) * 1e3 if sel else float("nan")
            t = np.nanmean([r["tail"] for r in sel]) * 1e3 if sel else float("nan")
            ld = np.nanmean([r["lead"] for r in sel]) * 1e3 if sel else float("nan")
            cells.append(f"{w:.1f} / {sw:.1f} / {ld:.1f} / {t:.1f}")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", action="append", required=True, help="name=trace_directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    analyzer = FootprintAnalyzer(steady_from=0.015, steady_to=0.030)
    results: dict[str, dict[str, object]] = {}
    for item in args.label:
        label, directory = item.split("=", 1)
        results[label] = analyze_dir(label, Path(directory), analyzer, args.out)
        s = results[label]["stats"]
        print(f"{label}: cases {s['cases']} steps/s {s['steps_per_second']:.0f} RTF {s['real_time_factor']:.2f} "
              f"max pen {s['max_penetration'] * 1e3:.2f} mm finite {s['all_finite']} resets {s['resets']}")
    print("\nwidth / swept width / lead / tail (mm, mean over headings)")
    print(depth_table(results))


if __name__ == "__main__":
    main()
