"""Isaac Sim 6.2 (PhysX) bristle-tuft benchmark of the shared scenario: one `EngineTrace` per case.

Usage (Isaac Sim venv third_party/engines/isaacsim/.venv, PYTHONPATH = repository root, OMNI_KIT_ACCEPT_EULA=YES):
    python experiments/engine_compare/isaac_bench.py traces --variant chains --cases reduced \
        --out runs/engines/isaac/traces/chains/reduced
    python experiments/engine_compare/isaac_bench.py traces --variant fem --fem-layers 21 --cases reduced \
        --out runs/engines/isaac/traces/fem_r3_l21/reduced
    python experiments/engine_compare/isaac_bench.py throughput --variant chains --out runs/engines/isaac/throughput

Importing this module starts the headless Kit app (`APP`); other Isaac modules are imported after it.

Every case builds a new stage (`IsaacSession`): scene and tuft (`isaac_tuft_model`), physics loaded from USD, one
warm-up step at the start pose (the GPU tensor API reads states only after a step; the handle is 2 mm above the
paper and at rest), tensor views bound. Then, for k = 0 .. steps, the state is sampled every `RECORD_INTERVAL`
(handle, nodes, plane contacts) and the ferrule is driven from `HandlePath.position(k dt)` / `velocity(k dt)` before
`simulate(dt)`. `step_wall_seconds` is the time inside `simulate` + `fetch_results`; `loop_wall_seconds` includes
the ferrule writes and the sampling. Each trace gets a sidecar `<case>.json` with build time, model facts read back
from PhysX and contact statistics.
"""

from isaacsim import SimulationApp

APP = SimulationApp({"headless": True})

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.physics.core  # noqa: E402
import omni.physics.tensors  # noqa: E402
import omni.usd  # noqa: E402

from experiments.engine_compare.isaac_tuft_model import (ChainTuft, IsaacRunOptions, IsaacTuft,  # noqa: E402
                                                          build_isaac_tuft)
from experiments.engine_compare.scenario import (DEFAULT_DYNAMICS, DEFAULT_MOTION, DEFAULT_TUFT,  # noqa: E402
                                                 HandlePath, ScenarioCase, select_cases)
from experiments.engine_compare.trace_record import EngineTrace, TraceBuilder, TraceMeta  # noqa: E402

RECORD_INTERVAL = 0.005
THROUGHPUT_CASE = ScenarioCase("line_d10.0_h000", "line", 0.010, 0.0)

# Run options of the variants (the `fem_*` fields apply to "fem" only). Chains: 1 ms steps as the MuJoCo chains,
# capsules touch the paper at rest offset 0. Fem: 1 ms steps (0.5 and 0.25 ms steps and 4-64 iterations changed the
# width, lead and tail of `line_d02.0_h000` and `line_d10.0_h000` by at most 1.2 mm), the flex_qs material and mass,
# and a 0.4 mm rest offset, the vertex-sphere radius of the MuJoCo flex.
CHAIN_OPTIONS = IsaacRunOptions(
    device="cuda", timestep=0.001, position_iterations=16, velocity_iterations=1, contact_offset=5e-4,
    rest_offset=0.0, contact_record_separation=1e-5, fem_section_rings=3, fem_layers=11, fem_young=5e4,
    fem_poisson=0.3, fem_total_mass=0.019, fem_elasticity_damping=0.0,
)
FEM_OPTIONS = replace(CHAIN_OPTIONS, rest_offset=4e-4)
DEFAULT_OPTIONS: dict[str, IsaacRunOptions] = {"chains": CHAIN_OPTIONS, "fem": FEM_OPTIONS}


def process_gpu_mib() -> float:
    """MiB of device memory held by this process (nvidia-smi), 0 when not listed."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    for line in out.strip().splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        if int(pid) == os.getpid():
            return float(mib)
    return 0.0


def variant_id(variant: str, options: IsaacRunOptions) -> str:
    if variant == "fem":
        return f"fem_r{options.fem_section_rings}_l{options.fem_layers}"
    return variant


class IsaacSession:
    """A new stage holding one tuft with physics loaded, stepped through `omni.physics.core`."""

    def __init__(self, variant: str, options: IsaacRunOptions, handle_start: np.ndarray) -> None:
        self.options = options
        settings = carb.settings.get_settings()
        if options.device == "cuda":
            settings.set_int("/physics/cudaDevice", 0)
            settings.set_bool("/physics/suppressReadback", True)
        else:
            settings.set_bool("/physics/suppressReadback", False)
        t0 = time.perf_counter()
        context = omni.usd.get_context()
        context.new_stage()
        APP.update()
        self.stage = context.get_stage()
        self.tuft: IsaacTuft = build_isaac_tuft(self.stage, variant, DEFAULT_TUFT, DEFAULT_DYNAMICS, options,
                                                handle_start)
        self.author_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.sim = omni.physics.core.get_physics_simulation_interface()
        self.stage_update = omni.physics.core.get_physics_stage_update_interface()
        self.stage_update.force_load_physics_from_usd()
        self.stage_update.start_simulation()
        self.view = omni.physics.tensors.create_simulation_view("torch", stage_id=context.get_stage_id())
        self.sim.simulate(options.timestep, 0.0)           # warm-up step at the start pose
        self.sim.fetch_results()
        self.tuft.bind(self.view)
        self.load_seconds = time.perf_counter() - t0

    def step(self, t: float) -> float:
        """One physics step from time t; returns its wall time (simulate + fetch_results)."""
        t0 = time.perf_counter()
        self.sim.simulate(self.options.timestep, t)
        self.sim.fetch_results()
        return time.perf_counter() - t0

    def close(self) -> None:
        self.view.invalidate()
        self.stage_update.reset_simulation()
        omni.usd.get_context().new_stage()
        APP.update()


@dataclass(frozen=True)
class CaseResult:
    trace: EngineTrace
    author_seconds: float
    load_seconds: float
    model: dict[str, object]
    reported_separation_min: float      # m, chains: all reported capsule-plane contacts incl. speculative
    reported_separation_max: float
    reported_contacts: int


def run_case(variant: str, options: IsaacRunOptions, case: ScenarioCase) -> CaseResult:
    path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
    session = IsaacSession(variant, options, path.position(0.0))
    tuft = session.tuft
    model = tuft.describe()
    dt = options.timestep
    steps = int(round(path.duration / dt))
    every = max(1, int(round(RECORD_INTERVAL / dt)))
    builder = TraceBuilder()
    step_wall = 0.0
    sep_min, sep_max, sep_count = float("inf"), float("-inf"), 0
    loop_start = time.perf_counter()
    for k in range(steps + 1):
        t = k * dt
        if k % every == 0:
            pts, dist = tuft.plane_contacts()
            builder.add(t, tuft.handle_position(), tuft.node_positions(), pts, dist)
            if isinstance(tuft, ChainTuft):
                seps = tuft.reported_separations()
                if len(seps):
                    sep_min, sep_max = min(sep_min, float(seps.min())), max(sep_max, float(seps.max()))
                    sep_count += len(seps)
        if k == steps:
            break
        tuft.set_ferrule(path.position(t), path.velocity(t))
        step_wall += session.step(t)
    loop_wall = time.perf_counter() - loop_start
    finite = bool(all(np.isfinite(n).all() for n in builder.nodes))
    trace = builder.build(TraceMeta(
        engine="isaacsim", variant=variant_id(variant, options), case_name=case.name, case_kind=case.kind,
        depth=case.depth, heading_deg=case.heading_deg, timestep=dt, record_interval=every * dt, steps=steps,
        step_wall_seconds=step_wall, loop_wall_seconds=loop_wall, device=options.device,
        gpu_mib=process_gpu_mib(), finite=finite,
    ))
    session.close()
    return CaseResult(trace, session.author_seconds, session.load_seconds, model,
                      sep_min if sep_count else float("nan"), sep_max if sep_count else float("nan"), sep_count)


def make_options(args: argparse.Namespace) -> IsaacRunOptions:
    """The variant's `DEFAULT_OPTIONS` with every option given on the command line replaced."""
    given = {field: getattr(args, field) for field in OPTION_FLAGS if getattr(args, field) is not None}
    return replace(DEFAULT_OPTIONS[args.variant], **given)


def versions() -> dict[str, str]:
    manager = omni.kit.app.get_app().get_extension_manager()
    physx = [e["id"] for e in manager.get_extensions() if e["id"].startswith("omni.physx-") and e["enabled"]]
    return {"kit": omni.kit.app.get_app().get_kit_version(), "omni.physx": physx[0] if physx else ""}


def command_traces(args: argparse.Namespace) -> None:
    options = make_options(args)
    cases = select_cases(args.cases)
    if args.only:
        cases = [c for c in cases if c.name in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.perf_counter()
    for case in cases:
        result = run_case(args.variant, options, case)
        result.trace.save(args.out / f"{case.name}.npz")
        m = result.trace.meta
        row = {"case": case.name, "steps": m.steps, "steps_per_s": m.steps / m.step_wall_seconds,
               "loop_steps_per_s": m.steps / m.loop_wall_seconds, "author_s": result.author_seconds,
               "load_s": result.load_seconds, "gpu_mib": m.gpu_mib, "finite": m.finite,
               "max_penetration_mm": float(max(0.0, -result.trace.contact_dist.min()) * 1e3)
               if len(result.trace.contact_dist) else 0.0,
               "contacts_per_frame": float(len(result.trace.contact_dist) / len(result.trace.times)),
               "reported_separation_min_m": result.reported_separation_min,
               "reported_separation_max_m": result.reported_separation_max,
               "reported_contacts": result.reported_contacts, "model": result.model}
        (args.out / f"{case.name}.json").write_text(json.dumps(row, indent=1))
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "model"}), flush=True)
    summary = {"engine": "isaacsim", **versions(), "variant": variant_id(args.variant, options),
               "case_set": args.cases, "cases": len(rows), "wall_seconds": time.perf_counter() - start,
               "options": asdict(options), "record_interval": RECORD_INTERVAL}
    (args.out / "run.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


def command_throughput(args: argparse.Namespace) -> None:
    """Steps/s of one d = 10 mm line case without sampling: physics only, and physics + ferrule writes."""
    options = make_options(args)
    path = HandlePath(THROUGHPUT_CASE, DEFAULT_TUFT, DEFAULT_MOTION)
    gpu_before = process_gpu_mib()
    session = IsaacSession(args.variant, options, path.position(0.0))
    dt = options.timestep
    steps = int(round(path.duration / dt))
    step_wall = 0.0
    loop_start = time.perf_counter()
    for k in range(steps):
        t = k * dt
        session.tuft.set_ferrule(path.position(t), path.velocity(t))
        step_wall += session.step(t)
    loop_wall = time.perf_counter() - loop_start
    nodes = session.tuft.node_positions()
    row = {"engine": "isaacsim", **versions(), "variant": variant_id(args.variant, options),
           "case": THROUGHPUT_CASE.name, "options": asdict(options), "steps": steps,
           "physics_steps_per_s": steps / step_wall, "loop_steps_per_s": steps / loop_wall,
           "real_time_factor": steps * dt / loop_wall, "author_s": session.author_seconds,
           "load_s": session.load_seconds, "gpu_mib_before_build": gpu_before, "gpu_mib": process_gpu_mib(),
           "finite": bool(np.isfinite(nodes).all())}
    session.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"throughput_{row['variant']}_{options.device}_dt{dt:g}.json").write_text(json.dumps(row, indent=2))
    print(json.dumps(row))


OPTION_FLAGS: dict[str, tuple[type, str]] = {
    "device": (str, "cuda or cpu"),
    "timestep": (float, "s"),
    "position_iterations": (int, ""),
    "velocity_iterations": (int, ""),
    "contact_offset": (float, "m"),
    "rest_offset": (float, "m"),
    "contact_record_separation": (float, "m, chains"),
    "fem_section_rings": (int, ""),
    "fem_layers": (int, ""),
    "fem_young": (float, "Pa"),
    "fem_poisson": (float, ""),
    "fem_total_mass": (float, "kg"),
    "fem_elasticity_damping": (float, ""),
}


def add_options(parser: argparse.ArgumentParser) -> None:
    """--variant, --out and one optional flag per `IsaacRunOptions` field (default: the variant's options)."""
    parser.add_argument("--variant", choices=tuple(DEFAULT_OPTIONS), required=True)
    for field, (kind, unit) in OPTION_FLAGS.items():
        parser.add_argument("--" + field.replace("_", "-"), dest=field, type=kind, default=None, help=unit)
    parser.add_argument("--out", type=Path, required=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    traces = sub.add_parser("traces")
    add_options(traces)
    traces.add_argument("--cases", choices=("reduced", "full", "sensitivity"), default="reduced")
    traces.add_argument("--only", nargs="*", default=[], help="run only these case names")
    throughput = sub.add_parser("throughput")
    add_options(throughput)
    args = parser.parse_args()
    if args.command == "traces":
        command_traces(args)
    else:
        command_throughput(args)
    APP.close()


if __name__ == "__main__":
    main()
