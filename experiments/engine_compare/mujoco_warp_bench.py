"""MuJoCo Warp (GPU) bristle-tuft benchmark on the same MJCF as the MuJoCo CPU benchmark.

Two modes (newton venv: third_party/engines/newton/.venv, PYTHONPATH = repository root):
    python experiments/engine_compare/mujoco_warp_bench.py traces --variant dry --out runs/engines/comparison/mujoco_warp/dry
        one world per case, every reduced-grid case, one `EngineTrace` per case;
    python experiments/engine_compare/mujoco_warp_bench.py batch --variant dry --nworld 1 64 256 1024 \
        --out runs/engines/comparison/mujoco_warp/batch
        one case (line, depth 10 mm, heading 0) in N identical worlds: steps/s per world and in total, GPU MiB.

The handle drive (qpos and qvel of the three handle slide joints, from `HandlePath`) is precomputed per step and
written on the device by a kernel indexed by a device step counter, so a whole recording interval of steps is
captured as one CUDA graph.

The constraint solver is CG by default: MuJoCo Warp's Newton solver factorises a dense nv x nv Hessian per world,
and with nv = 1083 it ran at about 20 steps/s for one world (measured), against about 950 steps/s with CG.
`compare` runs MuJoCo CPU (Newton and CG) and MuJoCo Warp on one case and reports node-position differences.
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
wp.config.kernel_cache_dir = str(REPOSITORY_ROOT / "third_party" / "engines" / "newton" / "warp_cache")

import mujoco_warp as mjw  # noqa: E402  (after the kernel cache directory is set)

from experiments.engine_compare.mujoco_tuft_model import build_tuft_mjcf, node_site_name  # noqa: E402
from experiments.engine_compare.mujoco_variants import mujoco_variant  # noqa: E402
from experiments.engine_compare.scenario import (DEFAULT_MOTION, DEFAULT_TUFT, REDUCED_DEPTHS_MM,  # noqa: E402
                                                 REDUCED_HEADINGS_DEG, HandlePath, ScenarioCase, build_cases)
from experiments.engine_compare.trace_record import TraceBuilder, TraceMeta  # noqa: E402

RECORD_STEPS = 5          # steps per recording interval (5 ms at 1 ms)
NCONMAX = 320             # contacts per world
NJMAX = 1024              # constraint rows per world
NNZ_PER_ROW = 40          # Jacobian non-zeros per constraint row (chain depth 10 ball joints + 3 handle DOFs)


@wp.kernel
def drive_handle(counter: wp.array(dtype=int), traj_q: wp.array2d(dtype=float), traj_v: wp.array2d(dtype=float),
                 qadr: wp.array(dtype=int), dadr: wp.array(dtype=int), qpos: wp.array2d(dtype=float),
                 qvel: wp.array2d(dtype=float)):
    world = wp.tid()
    k = wp.min(counter[0], traj_q.shape[0] - 1)
    for a in range(3):
        qpos[world, qadr[a]] = traj_q[k, a]
        qvel[world, dadr[a]] = traj_v[k, a]


@wp.kernel
def advance_counter(counter: wp.array(dtype=int)):
    counter[0] = counter[0] + 1


@dataclass(frozen=True)
class DeviceRun:
    mjm: mujoco.MjModel
    model: mjw.Model
    data: mjw.Data
    counter: wp.array
    traj_q: wp.array
    traj_v: wp.array
    qadr: wp.array
    dadr: wp.array
    nworld: int
    steps: int


def node_site_ids(mjm: mujoco.MjModel) -> np.ndarray:
    """(n_bristles, segments + 1) site ids of the bristle nodes."""
    ids = np.zeros((DEFAULT_TUFT.bristle_count(), DEFAULT_TUFT.segments + 1), dtype=np.int64)
    for b in range(ids.shape[0]):
        for n in range(ids.shape[1]):
            ids[b, n] = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, node_site_name(b, n))
    return ids


def gpu_mib() -> float:
    """MiB of device memory held by this process (nvidia-smi)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.strip().splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        if int(pid) == os.getpid():
            return float(mib)
    return 0.0


SOLVERS: dict[str, int] = {"cg": int(mujoco.mjtSolver.mjSOL_CG), "newton": int(mujoco.mjtSolver.mjSOL_NEWTON)}


def host_model(case: ScenarioCase, variant_name: str, cohesion: float, solver: str) -> mujoco.MjModel:
    variant = mujoco_variant(variant_name, 0.001, 1.0, cohesion, 0.3)
    start = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION).position(0.0)
    mjm = mujoco.MjModel.from_xml_string(build_tuft_mjcf(DEFAULT_TUFT, variant.dynamics, variant.options, start))
    mjm.opt.solver = SOLVERS[solver]
    return mjm


def prepare(case: ScenarioCase, variant_name: str, cohesion: float, nworld: int, solver: str) -> DeviceRun:
    path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
    start = path.position(0.0)
    mjm = host_model(case, variant_name, cohesion, solver)
    dt = mjm.opt.timestep
    steps = int(round(path.duration / dt))
    traj_q = np.array([path.position(k * dt) - start for k in range(steps + 1)], dtype=np.float32)
    traj_v = np.array([path.velocity(k * dt) for k in range(steps + 1)], dtype=np.float32)
    joints = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"handle_{a}") for a in "xyz"]
    model = mjw.put_model(mjm)
    data = mjw.make_data(mjm, nworld=nworld, nconmax=NCONMAX, njmax=NJMAX, njmax_nnz=NJMAX * NNZ_PER_ROW)
    return DeviceRun(
        mjm=mjm, model=model, data=data, counter=wp.zeros(1, dtype=int),
        traj_q=wp.array(traj_q, dtype=float), traj_v=wp.array(traj_v, dtype=float),
        qadr=wp.array(np.array([mjm.jnt_qposadr[j] for j in joints], dtype=np.int32), dtype=int),
        dadr=wp.array(np.array([mjm.jnt_dofadr[j] for j in joints], dtype=np.int32), dtype=int),
        nworld=nworld, steps=steps,
    )


def one_step(run: DeviceRun) -> None:
    wp.launch(drive_handle, dim=run.nworld, inputs=[run.counter, run.traj_q, run.traj_v, run.qadr, run.dadr,
                                                    run.data.qpos, run.data.qvel])
    mjw.step(run.model, run.data)
    wp.launch(advance_counter, dim=1, inputs=[run.counter])


def capture(run: DeviceRun, steps: int) -> tuple[wp.Graph, float]:
    """CUDA graph of `steps` steps and the capture time in s (the first call also compiles the kernels)."""
    t0 = time.perf_counter()
    with wp.ScopedCapture() as cap:
        for _ in range(steps):
            one_step(run)
    wp.synchronize()
    return cap.graph, time.perf_counter() - t0


def reset(run: DeviceRun) -> None:
    mjw.reset_data(run.model, run.data)
    run.counter.zero_()
    wp.synchronize()


def run_traces(variant_name: str, cohesion: float, solver: str, out: Path) -> None:
    cases = build_cases(REDUCED_DEPTHS_MM, REDUCED_HEADINGS_DEG, 0.0)
    rows: list[dict[str, float | str]] = []
    for case in cases:
        t0 = time.perf_counter()
        run = prepare(case, variant_name, cohesion, 1, solver)
        compile_start = time.perf_counter()
        mjw.step(run.model, run.data)       # compiles every kernel outside the capture
        wp.synchronize()
        reset(run)
        graph, capture_s = capture(run, RECORD_STEPS)
        reset(run)
        setup_s = time.perf_counter() - t0
        compile_s = time.perf_counter() - compile_start
        sites = node_site_ids(run.mjm)
        dt = run.mjm.opt.timestep
        builder = TraceBuilder()
        step_wall = 0.0
        loop_start = time.perf_counter()
        handle_start = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION).position(0.0)
        intervals = run.steps // RECORD_STEPS
        for k in range(intervals + 1):
            qpos = run.data.qpos.numpy()[0]
            site_xpos = run.data.site_xpos.numpy()[0]
            nacon = int(run.data.nacon.numpy()[0])
            pos = run.data.contact.pos.numpy()[:nacon]
            dist = run.data.contact.dist.numpy()[:nacon]
            builder.add(k * RECORD_STEPS * dt, handle_start + qpos[run.qadr.numpy()], site_xpos[sites], pos, dist)
            if k == intervals:
                break
            t1 = time.perf_counter()
            wp.capture_launch(graph)
            wp.synchronize()
            step_wall += time.perf_counter() - t1
        loop_wall = time.perf_counter() - loop_start
        trace = builder.build(TraceMeta(
            engine="mujoco_warp", variant=f"{variant_name}_{solver}", case_name=case.name, case_kind=case.kind, depth=case.depth,
            heading_deg=case.heading_deg, timestep=dt, record_interval=RECORD_STEPS * dt,
            steps=intervals * RECORD_STEPS, step_wall_seconds=step_wall, loop_wall_seconds=loop_wall,
            device="cuda", gpu_mib=gpu_mib(), finite=bool(np.isfinite(builder.nodes[-1]).all()),
        ))
        trace.save(out / f"{case.name}.npz")
        rows.append({"case": case.name, "setup_s": setup_s, "compile_capture_s": compile_s,
                     "steps_per_s": intervals * RECORD_STEPS / step_wall, "gpu_mib": trace.meta.gpu_mib})
        print(json.dumps(rows[-1]), flush=True)
    (out / "run.json").write_text(json.dumps({"engine": "mujoco_warp", "mujoco_warp": mjw.__version__,
                                              "warp": wp.config.version, "variant": variant_name,
                                              "cohesion": cohesion, "solver": solver, "cases": rows}, indent=2))


def run_batch(variant_name: str, cohesion: float, solver: str, nworlds: list[int], out: Path) -> None:
    case = ScenarioCase("line_d10.0_h000", "line", 0.010, 0.0)
    rows: list[dict[str, float | int | str]] = []
    for nworld in nworlds:
        mib_before = gpu_mib()
        t0 = time.perf_counter()
        run = prepare(case, variant_name, cohesion, nworld, solver)
        mjw.step(run.model, run.data)
        wp.synchronize()
        compile_s = time.perf_counter() - t0
        reset(run)
        chunk = 100
        graph, capture_s = capture(run, chunk)
        reset(run)
        chunks = run.steps // chunk
        t1 = time.perf_counter()
        for _ in range(chunks):
            wp.capture_launch(graph)
        wp.synchronize()
        wall = time.perf_counter() - t1
        steps = chunks * chunk
        qpos = run.data.qpos.numpy()
        nacon = int(run.data.nacon.numpy()[0])
        row = {"variant": variant_name, "solver": solver, "nworld": nworld, "steps": steps, "wall_s": wall,
               "steps_per_s_per_world": steps / wall, "world_steps_per_s": steps * nworld / wall,
               "realtime_factor_total": steps * run.mjm.opt.timestep * nworld / wall,
               "setup_compile_s": compile_s, "graph_capture_s": capture_s, "gpu_mib_process": gpu_mib(),
               "gpu_mib_before": mib_before, "finite": bool(np.isfinite(qpos).all()),
               "contacts_total_end": nacon,
               "world_spread_m": float(np.abs(qpos - qpos[0:1]).max())}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del run
    out.mkdir(parents=True, exist_ok=True)
    (out / f"batch_{variant_name}_{solver}.json").write_text(json.dumps(rows, indent=2))


def host_nodes(mjm: mujoco.MjModel, case: ScenarioCase, times: list[float]) -> tuple[list[np.ndarray], float]:
    """MuJoCo CPU node positions at the given times (same drive as mujoco_bench) and the steps/s of the run."""
    path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
    start = path.position(0.0)
    data = mujoco.MjData(mjm)
    sites = node_site_ids(mjm)
    joints = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"handle_{a}") for a in "xyz"]
    qadr = np.array([mjm.jnt_qposadr[j] for j in joints])
    dadr = np.array([mjm.jnt_dofadr[j] for j in joints])
    dt = mjm.opt.timestep
    targets = [int(round(t / dt)) for t in times]
    out: list[np.ndarray] = []
    t0 = time.perf_counter()
    for k in range(max(targets) + 1):
        if k in targets:
            out.append(data.site_xpos[sites].copy())
        data.qpos[qadr] = path.position(k * dt) - start
        data.qvel[dadr] = path.velocity(k * dt)
        mujoco.mj_step(mjm, data)
    return out, max(targets) / (time.perf_counter() - t0)


def run_compare(variant_name: str, cohesion: float, out: Path) -> None:
    """Node positions at the end of the press and the end of the drag: MuJoCo CPU (Newton, CG) vs MuJoCo Warp (CG)."""
    case = ScenarioCase("line_d10.0_h000", "line", 0.010, 0.0)
    path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
    times = [path.t_drag0, path.t_drag1]
    cpu: dict[str, list[np.ndarray]] = {}
    rates: dict[str, float] = {}
    for solver in ("newton", "cg"):
        cpu[solver], rates[solver] = host_nodes(host_model(case, variant_name, cohesion, solver), case, times)
    run = prepare(case, variant_name, cohesion, 1, "cg")
    sites = node_site_ids(run.mjm)
    dt = run.mjm.opt.timestep
    gpu: list[np.ndarray] = []
    targets = [int(round(t / dt)) for t in times]
    for k in range(max(targets) + 1):
        if k in targets:
            gpu.append(run.data.site_xpos.numpy()[0][sites].astype(np.float64))
        one_step(run)
    wp.synchronize()
    result: dict[str, float] = {"cpu_newton_steps_per_s": rates["newton"], "cpu_cg_steps_per_s": rates["cg"]}
    for label, idx in (("end_of_press", 0), ("end_of_drag", 1)):
        result[f"{label}_max_m_cpu_newton_vs_cpu_cg"] = float(np.abs(cpu["newton"][idx] - cpu["cg"][idx]).max())
        result[f"{label}_max_m_cpu_cg_vs_warp_cg"] = float(np.abs(cpu["cg"][idx] - gpu[idx]).max())
        result[f"{label}_max_m_cpu_newton_vs_warp_cg"] = float(np.abs(cpu["newton"][idx] - gpu[idx]).max())
        result[f"{label}_tip_mean_m_cpu_newton_vs_warp_cg"] = float(
            np.linalg.norm(cpu["newton"][idx][:, -1] - gpu[idx][:, -1], axis=1).mean())
    (out / f"compare_{variant_name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["traces", "batch", "compare"])
    parser.add_argument("--solver", choices=sorted(SOLVERS), default="cg")
    parser.add_argument("--variant", default="dry")
    parser.add_argument("--cohesion", type=float, default=0.0)
    parser.add_argument("--nworld", type=int, nargs="+", default=[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wp.init()
    if args.mode == "traces":
        run_traces(args.variant, args.cohesion, args.solver, args.out)
    elif args.mode == "batch":
        run_batch(args.variant, args.cohesion, args.solver, args.nworld, args.out)
    else:
        run_compare(args.variant, args.cohesion, args.out)


if __name__ == "__main__":
    main()
