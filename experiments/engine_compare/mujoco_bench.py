"""MuJoCo (CPU) bristle-tuft benchmark: runs scenario cases for one variant and writes one `EngineTrace` per case.

Usage (project venv, PYTHONPATH = repository root):
    python experiments/engine_compare/mujoco_bench.py --variant wet --cases full --out runs/engines/comparison/mujoco/wet
Cases run in a process pool of `--workers` processes; each trace records the wall time of its own step calls.
"""

import argparse
import json
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from experiments.engine_compare.mujoco_flex_model import (FlexTuftOptions, build_flex_mjcf, flex_options,
                                                          section_columns)
from experiments.engine_compare.mujoco_tuft_model import build_tuft_mjcf, node_site_name
from experiments.engine_compare.mujoco_variants import MujocoVariant, mujoco_variant
from experiments.engine_compare.scenario import DEFAULT_MOTION, DEFAULT_TUFT, HandlePath, ScenarioCase, select_cases
from experiments.engine_compare.trace_record import TraceBuilder, TraceMeta

RECORD_INTERVAL = 0.005


@dataclass(frozen=True)
class MujocoJob:
    variant_name: str
    chain: MujocoVariant | None        # bristle-chain variants
    flex: FlexTuftOptions | None       # continuum variant
    case: ScenarioCase
    out_path: Path


def node_site_ids(model: mujoco.MjModel) -> np.ndarray:
    """(n_bristles, segments + 1) site ids of the bristle nodes."""
    ids = np.zeros((DEFAULT_TUFT.bristle_count(), DEFAULT_TUFT.segments + 1), dtype=np.int64)
    for b in range(ids.shape[0]):
        for n in range(ids.shape[1]):
            ids[b, n] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, node_site_name(b, n))
    return ids


def run_job(job: MujocoJob) -> str:
    path = HandlePath(job.case, DEFAULT_TUFT, DEFAULT_MOTION)
    if job.chain is not None:
        xml = build_tuft_mjcf(DEFAULT_TUFT, job.chain.dynamics, job.chain.options, path.position(0.0))
    elif job.flex is not None:
        xml = build_flex_mjcf(DEFAULT_TUFT, job.flex, path.position(0.0))
    else:
        raise ValueError("job without a model")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    sites = node_site_ids(model) if job.chain is not None else None
    handle_qpos = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"handle_{a}")]
                            for a in "xyz"])
    handle_dof = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"handle_{a}")]
                           for a in "xyz"])
    start = path.position(0.0)
    dt = model.opt.timestep
    steps = int(round(path.duration / dt))
    every = max(1, int(round(RECORD_INTERVAL / dt)))
    builder = TraceBuilder()
    step_wall = 0.0
    resets = 0
    loop_start = time.perf_counter()
    for k in range(steps + 1):
        if k % every == 0:
            ncon = data.ncon
            if sites is not None:
                nodes = data.site_xpos[sites]
            else:   # flex vertex columns as "bristles": (columns, layers, 3)
                columns = section_columns(job.flex.section_rings)
                nodes = data.flexvert_xpos.reshape(-1, columns, 3).transpose(1, 0, 2)
            builder.add(data.time, start + data.qpos[handle_qpos], nodes, data.contact.pos[:ncon],
                        data.contact.dist[:ncon])
        if k == steps:
            break
        data.qpos[handle_qpos] = path.position(data.time) - start
        data.qvel[handle_dof] = path.velocity(data.time)
        t_before = data.time
        t0 = time.perf_counter()
        mujoco.mj_step(model, data)
        step_wall += time.perf_counter() - t0
        if data.time < t_before:
            resets += 1
    loop_wall = time.perf_counter() - loop_start
    trace = builder.build(TraceMeta(
        engine="mujoco", variant=job.variant_name, case_name=job.case.name, case_kind=job.case.kind,
        depth=job.case.depth, heading_deg=job.case.heading_deg, timestep=dt, record_interval=every * dt,
        steps=steps, step_wall_seconds=step_wall, loop_wall_seconds=loop_wall, device="cpu", gpu_mib=0.0,
        finite=bool(np.isfinite(builder.nodes[-1]).all()), resets=resets,
    ))
    trace.save(job.out_path)
    return job.case.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--cases", default="full")
    parser.add_argument("--timestep", type=float, default=0.001)
    parser.add_argument("--stiffness-scale", type=float, default=1.0)
    parser.add_argument("--cohesion", type=float, default=30.0, help="N/m per cohesion tendon (wet variants)")
    parser.add_argument("--friction", type=float, default=0.3)
    parser.add_argument("--flex-rings", type=int, default=2)
    parser.add_argument("--flex-layers", type=int, default=11)
    parser.add_argument("--flex-poisson", type=float, default=0.3)
    parser.add_argument("--flex-mass", type=float, default=0.3, help="kg, mass-scaled flex tuft")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chain = None
    flex = None
    if args.variant == "flex":
        flex = flex_options(args.timestep, args.stiffness_scale, args.friction, args.flex_rings, args.flex_layers,
                            args.flex_poisson, args.flex_mass)
    else:
        chain = mujoco_variant(args.variant, args.timestep, args.stiffness_scale, args.cohesion, args.friction)
    cases = select_cases(args.cases)
    jobs = [MujocoJob(args.variant, chain, flex, case, args.out / f"{case.name}.npz") for case in cases]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with Pool(args.workers) as pool:
        for name in pool.imap_unordered(run_job, jobs):
            print(name, flush=True)
    wall = time.perf_counter() - start
    summary = {"engine": "mujoco", "mujoco_version": mujoco.__version__, "variant": args.variant,
               "case_set": args.cases, "cases": len(cases), "workers": args.workers, "wall_seconds": wall,
               "timestep": args.timestep, "stiffness_scale": args.stiffness_scale, "cohesion": args.cohesion,
               "friction": args.friction, "flex_rings": args.flex_rings, "flex_layers": args.flex_layers,
               "flex_poisson": args.flex_poisson, "flex_mass": args.flex_mass}
    (args.out / "run.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
