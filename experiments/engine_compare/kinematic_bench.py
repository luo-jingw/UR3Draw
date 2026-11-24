"""Kinematic footprint model as a baseline "engine": the shared scenario cases without bristle physics.

The footprint polygon vertices are written as the frame's contact points (signed distance 0), so the same analysis
applies. Usage (project venv, PYTHONPATH = repository root):
    python experiments/engine_compare/kinematic_bench.py --cases full --out runs/engines/comparison/kinematic/default
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.engine_compare.kinematic_footprint import DEFAULT_PARAMS, KinematicFootprintModel, KinematicParams
from experiments.engine_compare.scenario import DEFAULT_MOTION, DEFAULT_TUFT, HandlePath, ScenarioCase, select_cases
from experiments.engine_compare.trace_record import EngineTrace, TraceBuilder, TraceMeta

UPDATE_INTERVAL = 0.001
RECORD_EVERY = 5


def run_case(case: ScenarioCase, params: KinematicParams, variant: str) -> EngineTrace:
    path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
    model = KinematicFootprintModel(params)
    steps = int(round(path.duration / UPDATE_INTERVAL))
    builder = TraceBuilder()
    empty_nodes = np.zeros((0, 0, 3))
    update_wall = 0.0
    loop_start = time.perf_counter()
    for k in range(steps + 1):
        t = k * UPDATE_INTERVAL
        handle = path.position(t)
        depth = DEFAULT_TUFT.length - handle[2]
        t0 = time.perf_counter()
        footprint = model.advance(handle[:2], depth)
        update_wall += time.perf_counter() - t0
        if k % RECORD_EVERY == 0:
            poly = footprint.polygon_xy if footprint is not None else np.zeros((0, 2))
            xyz = np.hstack([poly, np.zeros((len(poly), 1))])
            builder.add(t, handle, empty_nodes, xyz, np.zeros(len(poly)))
    loop_wall = time.perf_counter() - loop_start
    return builder.build(TraceMeta(
        engine="kinematic", variant=variant, case_name=case.name, case_kind=case.kind, depth=case.depth,
        heading_deg=case.heading_deg, timestep=UPDATE_INTERVAL, record_interval=RECORD_EVERY * UPDATE_INTERVAL,
        steps=steps, step_wall_seconds=update_wall, loop_wall_seconds=loop_wall, device="cpu", gpu_mib=0.0,
        finite=True,
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="full")
    parser.add_argument("--k-radius", type=float, default=DEFAULT_PARAMS.k_radius)
    parser.add_argument("--k-tail", type=float, default=DEFAULT_PARAMS.k_tail)
    parser.add_argument("--turn-length", type=float, default=DEFAULT_PARAMS.turn_length)
    parser.add_argument("--variant", default="default")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    params = KinematicParams(args.k_radius, args.k_tail, args.turn_length)
    args.out.mkdir(parents=True, exist_ok=True)
    for case in select_cases(args.cases):
        run_case(case, params, args.variant).save(args.out / f"{case.name}.npz")
    (args.out / "run.json").write_text(json.dumps({"engine": "kinematic", "variant": args.variant,
                                                   "case_set": args.cases, "k_radius": params.k_radius,
                                                   "k_tail": params.k_tail, "turn_length": params.turn_length},
                                                  indent=2))


if __name__ == "__main__":
    main()
