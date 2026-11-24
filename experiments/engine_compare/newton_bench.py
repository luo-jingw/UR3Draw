"""Newton 1.8 bristle-tuft benchmark: native solvers (SolverVBD, SolverXPBD) on the shared scenario.

Modes (newton venv: third_party/engines/newton/.venv, PYTHONPATH = repository root):
    python experiments/engine_compare/newton_bench.py traces --variant rods --cases reduced \
        --out runs/engines/newton/traces/rods
        one world per case, one `EngineTrace` per case (`TraceMeta.engine` = "newton");
    python experiments/engine_compare/newton_bench.py batch --variant rods --nworld 1 64 256 \
        --out runs/engines/newton/batch
        one case (line, depth 10 mm, heading 0) in N identical worlds (`ModelBuilder.replicate`): steps/s per world
        and in total, GPU MiB, spread between the worlds.

The ferrule is kinematic: before every step a kernel writes the anchor-body poses (rods) or the ferrule-vertex
positions and velocities (FEM) from the precomputed `HandlePath` offsets, indexed by a device step counter, so one
recording interval of steps is captured as one CUDA graph. SolverVBD keeps a zero-mass body or particle where the
input state puts it, so it receives the pose at the end of the step; SolverXPBD advances a zero-mass particle by its
velocity, so it receives the position at the start of the step and the path velocity.

Trace contacts are the engine's plane contacts with a signed separation <= 0 (touching or penetrating): rods from
the rigid contacts (capsule against plane, separation n·(p1 - p0) - (thickness0 + thickness1)), FEM from the soft
contacts (particle against plane, separation n·(x - p_plane) - radius).
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import warp as wp

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
wp.config.kernel_cache_dir = str(REPOSITORY_ROOT / "third_party" / "engines" / "newton" / "warp_cache")

import newton  # noqa: E402  (after the kernel cache directory is set)

from experiments.engine_compare.newton_tuft_model import (FEM_VARIANTS, ROD_VARIANTS, NewtonRunOptions,  # noqa: E402
                                                          NewtonTuft, build_newton_tuft, gravity_vector,
                                                          plane_shape_config)
from experiments.engine_compare.scenario import (DEFAULT_DYNAMICS, DEFAULT_MOTION, DEFAULT_TUFT,  # noqa: E402
                                                 HandlePath, ScenarioCase, select_cases)
from experiments.engine_compare.trace_record import TraceBuilder, TraceMeta  # noqa: E402

RECORD_INTERVAL = 0.005            # s between trace samples
BATCH_CHUNK = 100                  # steps per CUDA graph in batch mode
VARIANTS: tuple[str, ...] = ROD_VARIANTS + FEM_VARIANTS


@wp.kernel
def drive_bodies(counter: wp.array(dtype=int), shift: int, traj_q: wp.array(dtype=wp.vec3),
                 index: wp.array(dtype=int), rest: wp.array(dtype=wp.transform), per_world: int, body_count: int,
                 body_q: wp.array(dtype=wp.transform)):
    tid = wp.tid()
    world = tid / per_world
    i = tid - world * per_world
    k = wp.min(counter[0] + shift, traj_q.shape[0] - 1)
    r = rest[i]
    body_q[index[i] + world * body_count] = wp.transform(wp.transform_get_translation(r) + traj_q[k],
                                                         wp.transform_get_rotation(r))


@wp.kernel
def drive_particles(counter: wp.array(dtype=int), shift: int, traj_q: wp.array(dtype=wp.vec3),
                    traj_v: wp.array(dtype=wp.vec3), index: wp.array(dtype=int), rest: wp.array(dtype=wp.vec3),
                    per_world: int, particle_count: int, particle_q: wp.array(dtype=wp.vec3),
                    particle_qd: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    world = tid / per_world
    i = tid - world * per_world
    k = wp.min(counter[0] + shift, traj_q.shape[0] - 1)
    p = index[i] + world * particle_count
    particle_q[p] = rest[i] + traj_q[k]
    particle_qd[p] = traj_v[wp.min(counter[0], traj_v.shape[0] - 1)]


@wp.kernel
def advance_counter(counter: wp.array(dtype=int)):
    counter[0] = counter[0] + 1


def default_options(variant: str) -> NewtonRunOptions:
    """Settings used for the traces unless overridden on the command line."""
    base = NewtonRunOptions(timestep=1e-3, iterations=10, contact_ke=1e4, contact_kd=0.0, contact_gap=5e-4,
                            gravity=True, rod_contact=False, rod_poisson=0.3, section_rings=3, layers=11, young=5e4,
                            poisson=0.3, tet_damping=0.0, total_mass=0.019, vertex_radius=4e-4,
                            xpbd_relaxation=0.9, friction_epsilon=1e-2)
    if variant == "vbd_fem":
        return replace(base, gravity=False, contact_ke=1e3)
    if variant == "xpbd_fem":
        # Jacobi tetrahedron corrections diverge at 1 ms with relaxation 0.9 (measured); 0.1 ms, 10 iterations,
        # relaxation 0.5 is the smallest step of the sensitivity grid.
        return replace(base, gravity=False, contact_ke=1e3, timestep=1e-4, iterations=10, xpbd_relaxation=0.5)
    return base


def gpu_mib() -> float:
    """MiB of device memory held by this process (nvidia-smi)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.strip().splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        if int(pid) == os.getpid():
            return float(mib)
    return 0.0


@dataclass(frozen=True)
class PlaneContacts:
    xyz: np.ndarray                # (n, 3) m
    dist: np.ndarray               # (n,) m, signed separation


class TuftRun:
    """One Newton model of `nworld` identical tuft worlds driven along one case path."""

    def __init__(self, variant: str, case: ScenarioCase, options: NewtonRunOptions, nworld: int,
                 deterministic: bool) -> None:
        self.variant = variant
        self.case = case
        self.options = options
        self.nworld = nworld
        self.path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
        self.start = self.path.position(0.0)
        t0 = time.perf_counter()
        tuft_builder = newton.ModelBuilder(gravity=gravity_vector(options))
        self.tuft: NewtonTuft = build_newton_tuft(tuft_builder, variant, DEFAULT_TUFT, DEFAULT_DYNAMICS, options,
                                                  self.start)
        builder = newton.ModelBuilder(gravity=gravity_vector(options))
        builder.replicate(tuft_builder, nworld)
        self.plane_shape = builder.add_ground_plane(cfg=plane_shape_config(DEFAULT_DYNAMICS, options))
        builder.color()
        self.model = builder.finalize()
        self.build_seconds = time.perf_counter() - t0
        if variant in FEM_VARIANTS:
            self.model.soft_contact_ke = options.contact_ke
            self.model.soft_contact_kd = options.contact_kd
            self.model.soft_contact_mu = DEFAULT_DYNAMICS.friction
        if variant == "xpbd_fem":
            # SolverXPBD applies particle-particle contact to every particle pair closer than two radii, without a
            # topology filter, whenever model.particle_max_radius > 0; it pushes the mesh vertices (0.3-1.3 mm
            # apart, radius 0.4 mm) apart on the first step. The plane contacts read the per-particle radius.
            self.model.particle_max_radius = 0.0
            self.model.particle_grid = None
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=options.contact_gap,
                                                 deterministic=deterministic)
        self.contacts = self.pipeline.contacts()
        if variant == "xpbd_fem":
            self.solver = newton.solvers.SolverXPBD(self.model, iterations=options.iterations,
                                                    soft_body_relaxation=options.xpbd_relaxation)
            self.shift = 0
        else:
            self.solver = newton.solvers.SolverVBD(self.model, iterations=options.iterations,
                                                   friction_epsilon=options.friction_epsilon,
                                                   deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic
                                                   else None)
            self.shift = 1
        self.state_a = self.model.state()
        self.state_b = self.model.state()
        self.state_0 = self.state_a
        self.state_1 = self.state_b
        self.control = self.model.control()
        dt = options.timestep
        self.steps = int(round(self.path.duration / dt))
        self.counter = wp.zeros(1, dtype=int)
        self.traj_q_host = np.array([self.path.position(k * dt) - self.start for k in range(self.steps + 2)])
        self.traj_q = wp.array(self.traj_q_host.astype(np.float32), dtype=wp.vec3)
        self.traj_v = wp.array(np.array([self.path.velocity(k * dt) for k in range(self.steps + 2)],
                                        dtype=np.float32), dtype=wp.vec3)
        self.kin_index = wp.array(self.tuft.kinematic_index.astype(np.int32), dtype=int)
        if self.tuft.is_rods():
            self.kin_rest = wp.array(self.tuft.kinematic_rest_q.astype(np.float32), dtype=wp.transform)
        else:
            self.kin_rest = wp.array(self.tuft.kinematic_rest_q.astype(np.float32), dtype=wp.vec3)
        self.shape_body = self.model.shape_body.numpy()
        self.particle_radius = self.model.particle_radius.numpy() if self.model.particle_count else np.zeros(0)
        self.shape_margin = self.model.shape_margin.numpy()

    def drive(self) -> None:
        per_world = len(self.tuft.kinematic_index)
        if self.tuft.is_rods():
            wp.launch(drive_bodies, dim=per_world * self.nworld,
                      inputs=[self.counter, self.shift, self.traj_q, self.kin_index, self.kin_rest, per_world,
                              self.tuft.body_count, self.state_0.body_q])
        else:
            wp.launch(drive_particles, dim=per_world * self.nworld,
                      inputs=[self.counter, self.shift, self.traj_q, self.traj_v, self.kin_index, self.kin_rest,
                              per_world, self.tuft.particle_count, self.state_0.particle_q, self.state_0.particle_qd])

    def one_step(self) -> None:
        self.drive()
        self.state_0.clear_forces()
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.options.timestep)
        self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(advance_counter, dim=1, inputs=[self.counter])

    def steps_block(self, count: int) -> None:
        """`count` steps that end with the newest state in `state_a` (a fixed buffer, as CUDA graphs need)."""
        for _ in range(count):
            self.one_step()
        if self.state_0 is not self.state_a:
            self.state_a.assign(self.state_0)
            self.state_0, self.state_1 = self.state_a, self.state_b

    def capture(self, count: int) -> tuple[wp.Graph, float]:
        t0 = time.perf_counter()
        with wp.ScopedCapture() as cap:
            self.steps_block(count)
        wp.synchronize()
        return cap.graph, time.perf_counter() - t0

    def nodes(self, world: int) -> np.ndarray:
        body_q = self.state_0.body_q.numpy() if self.model.body_count else np.zeros((0, 7))
        particle_q = self.state_0.particle_q.numpy() if self.model.particle_count else np.zeros((0, 3))
        return self.tuft.node_positions(body_q, particle_q, world)

    def plane_contacts(self) -> PlaneContacts:
        """Contacts of the bristles with the plane, world 0, separation <= 0."""
        if self.tuft.is_rods():
            return self.rigid_plane_contacts()
        return self.soft_plane_contacts()

    def rigid_plane_contacts(self) -> PlaneContacts:
        c = self.contacts
        n = int(c.rigid_contact_count.numpy()[0])
        s0 = c.rigid_contact_shape0.numpy()[:n]
        s1 = c.rigid_contact_shape1.numpy()[:n]
        keep = (s0 == self.plane_shape) | (s1 == self.plane_shape)
        if not keep.any():
            return PlaneContacts(np.zeros((0, 3)), np.zeros(0))
        body_q = self.state_0.body_q.numpy().astype(np.float64)
        p0 = self.to_world(c.rigid_contact_point0.numpy()[:n][keep], s0[keep], body_q)
        p1 = self.to_world(c.rigid_contact_point1.numpy()[:n][keep], s1[keep], body_q)
        normal = c.rigid_contact_normal.numpy()[:n][keep].astype(np.float64)
        m0 = c.rigid_contact_margin0.numpy()[:n][keep].astype(np.float64)
        m1 = c.rigid_contact_margin1.numpy()[:n][keep].astype(np.float64)
        sep = np.einsum("ij,ij->i", normal, p1 - p0) - (m0 + m1)
        mid = 0.5 * ((p0 + normal * m0[:, None]) + (p1 - normal * m1[:, None]))
        active = sep <= 0.0
        return PlaneContacts(mid[active], sep[active])

    def to_world(self, local: np.ndarray, shapes: np.ndarray, body_q: np.ndarray) -> np.ndarray:
        bodies = self.shape_body[shapes]
        out = local.astype(np.float64).copy()
        moving = bodies >= 0
        if moving.any():
            q = body_q[bodies[moving]]
            x, y, z, w = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
            u = np.stack([x, y, z], axis=1)
            v = out[moving]
            out[moving] = q[:, :3] + v + 2.0 * np.cross(u, np.cross(u, v) + w[:, None] * v)
        return out

    def soft_plane_contacts(self) -> PlaneContacts:
        c = self.contacts
        n = int(c.soft_contact_count.numpy()[0])
        part = c.soft_contact_particle.numpy()[:n]
        shape = c.soft_contact_shape.numpy()[:n]
        keep = (part >= 0) & (shape == self.plane_shape) & (part < self.tuft.particle_count)
        if not keep.any():
            return PlaneContacts(np.zeros((0, 3)), np.zeros(0))
        part = part[keep]
        x = self.state_0.particle_q.numpy()[part].astype(np.float64)
        plane = c.soft_contact_body_pos.numpy()[:n][keep].astype(np.float64)
        normal = c.soft_contact_normal.numpy()[:n][keep].astype(np.float64)
        radius = self.particle_radius[part] + self.shape_margin[self.plane_shape]
        sep = np.einsum("ij,ij->i", normal, x - plane) - radius
        point = x - normal * self.particle_radius[part][:, None]
        active = sep <= 0.0
        return PlaneContacts(point[active], sep[active])


def trace_variant_name(variant: str, options: NewtonRunOptions) -> str:
    """`TraceMeta.variant`: the variant id plus the model choices that change the tuft (rod contact, mesh)."""
    if variant in ROD_VARIANTS:
        return f"{variant}_rodcontact" if options.rod_contact else variant
    return f"{variant}_r{options.section_rings}_l{options.layers}"


def steps_per_record(options: NewtonRunOptions) -> int:
    return max(1, int(round(RECORD_INTERVAL / options.timestep)))


def run_case(variant: str, case: ScenarioCase, options: NewtonRunOptions, deterministic: bool,
             out_path: Path | None) -> tuple[dict[str, object], np.ndarray]:
    """Runs one case in one world; returns the case row and the node array (T, n, m, 3)."""
    t0 = time.perf_counter()
    run = TuftRun(variant, case, options, 1, deterministic)
    every = steps_per_record(options)
    intervals = run.steps // every
    builder = TraceBuilder()
    step_wall = 0.0
    graph = None
    capture_s = 0.0
    setup_s = time.perf_counter() - t0
    loop_start = time.perf_counter()
    for k in range(intervals + 1):
        contacts = run.plane_contacts() if k > 0 else PlaneContacts(np.zeros((0, 3)), np.zeros(0))
        builder.add(k * every * options.timestep, run.start + run.traj_q_host[min(k * every, run.steps)],
                    run.nodes(0), contacts.xyz, contacts.dist)
        if k == intervals:
            break
        t1 = time.perf_counter()
        if graph is None:
            run.steps_block(every)            # first interval eagerly: loads modules and sizes buffers
            wp.synchronize()
            step_wall += time.perf_counter() - t1
            graph, capture_s = run.capture(every)
            continue
        wp.capture_launch(graph)
        wp.synchronize()
        step_wall += time.perf_counter() - t1
    loop_wall = time.perf_counter() - loop_start - capture_s
    nodes = np.array(builder.nodes)
    meta = TraceMeta(
        engine="newton", variant=trace_variant_name(variant, options), case_name=case.name, case_kind=case.kind,
        depth=case.depth, heading_deg=case.heading_deg, timestep=options.timestep,
        record_interval=every * options.timestep, steps=intervals * every, step_wall_seconds=step_wall,
        loop_wall_seconds=loop_wall, device="cuda", gpu_mib=gpu_mib(), finite=bool(np.isfinite(nodes).all()),
    )
    if out_path is not None:
        builder.build(meta).save(out_path)
    row: dict[str, object] = {
        "case": case.name, "setup_s": setup_s, "build_s": run.build_seconds, "graph_capture_s": capture_s,
        "steps": intervals * every, "step_wall_s": step_wall, "steps_per_s": intervals * every / step_wall,
        "gpu_mib": meta.gpu_mib, "finite": meta.finite,
        "max_penetration_m": float(max(0.0, -min((float(d.min()) for d in builder.contact_dist if len(d)),
                                                  default=0.0))),
        "contacts_last": int(len(builder.contact_dist[-1])),
    }
    return row, nodes


def model_summary(variant: str, options: NewtonRunOptions) -> dict[str, object]:
    """Counts and material mapping of the one-world model."""
    case = ScenarioCase("line_d10.0_h000", "line", 0.010, 0.0)
    run = TuftRun(variant, case, options, 1, False)
    m = run.model
    out: dict[str, object] = {"bodies": m.body_count, "joints": m.joint_count, "shapes": m.shape_count,
                              "particles": m.particle_count, "tetrahedra": m.tet_count,
                              "kinematic": int(len(run.tuft.kinematic_index))}
    if run.tuft.is_rods():
        mat = run.tuft.rod_materials
        out["rod_material_first_bristle"] = asdict(mat[0])
        out["segment_length_range_m"] = [min(x.segment_length for x in mat), max(x.segment_length for x in mat)]
        ke = m.joint_target_ke.numpy()
        kd = m.joint_target_kd.numpy()
        jt = m.joint_type.numpy()
        start = m.joint_qd_start.numpy()
        rod = [j for j in range(m.joint_count) if jt[j] == int(newton.JointType.ROD)]
        dofs = np.array([ke[start[j]:start[j] + 6] for j in rod])
        damp = np.array([kd[start[j]:start[j] + 6] for j in rod])
        out["rod_joints"] = len(rod)
        out["rod_joint_target_ke_min"] = dofs.min(axis=0).tolist()
        out["rod_joint_target_ke_max"] = dofs.max(axis=0).tolist()
        out["rod_joint_target_kd_first"] = damp[0].tolist()
        mass = m.body_mass.numpy()
        inertia = m.body_inertia.numpy()
        seg = run.tuft.segment_body[0, 0]
        out["segment_mass_kg"] = float(mass[seg])
        out["segment_inertia_diag_kg_m2"] = np.diag(inertia[seg]).tolist()
        out["anchor_mass_kg"] = float(mass[run.tuft.kinematic_index[0]])
    else:
        out["fem_mu_pa"] = run.tuft.fem_mu
        out["fem_lambda_pa"] = run.tuft.fem_lambda
        out["fem_density_kg_m3"] = run.tuft.fem_density
        out["fem_dynamic_mass_kg"] = run.tuft.fem_dynamic_mass
        out["particle_mass_total_kg"] = float(m.particle_mass.numpy().sum())
    return out


def run_traces(variant: str, case_set: str, options: NewtonRunOptions, deterministic: bool, out: Path) -> None:
    cases = select_cases(case_set)
    out.mkdir(parents=True, exist_ok=True)
    summary = model_summary(variant, options)
    print(json.dumps(summary), flush=True)
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    warmup, _ = run_case(variant, cases[0], options, deterministic, None)   # loads every kernel module once
    print(json.dumps({"warmup": warmup}), flush=True)
    for case in cases:
        row, _ = run_case(variant, case, options, deterministic, out / f"{case.name}.npz")
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "run.json").write_text(json.dumps({
        "engine": "newton", "newton": newton.__version__, "warp": wp.config.version, "variant": variant,
        "case_set": case_set, "options": asdict(options), "deterministic": deterministic,
        "wall_seconds": time.perf_counter() - start, "model": summary, "warmup": warmup, "cases": rows}, indent=2))


def run_batch(variant: str, options: NewtonRunOptions, nworlds: list[int], out: Path) -> None:
    case = ScenarioCase("line_d10.0_h000", "line", 0.010, 0.0)
    rows: list[dict[str, object]] = []
    out.mkdir(parents=True, exist_ok=True)
    for nworld in nworlds:
        mib_before = gpu_mib()
        t0 = time.perf_counter()
        run = TuftRun(variant, case, options, nworld, False)
        run.steps_block(BATCH_CHUNK)
        wp.synchronize()
        warm_s = time.perf_counter() - t0
        graph, capture_s = run.capture(BATCH_CHUNK)
        chunks = run.steps // BATCH_CHUNK - 1
        t1 = time.perf_counter()
        for _ in range(chunks):
            wp.capture_launch(graph)
        wp.synchronize()
        wall = time.perf_counter() - t1
        steps = chunks * BATCH_CHUNK
        nodes = np.array([run.nodes(w) for w in range(nworld)])
        row: dict[str, object] = {
            "variant": variant, "nworld": nworld, "steps": steps, "wall_s": wall,
            "steps_per_s_per_world": steps / wall, "world_steps_per_s": steps * nworld / wall,
            "realtime_factor_total": steps * options.timestep * nworld / wall, "build_s": run.build_seconds,
            "setup_warmup_s": warm_s, "graph_capture_s": capture_s, "gpu_mib_process": gpu_mib(),
            "gpu_mib_before": mib_before, "finite": bool(np.isfinite(nodes).all()),
            "world_spread_m": float(np.abs(nodes - nodes[0:1]).max()),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del run
    (out / f"batch_{variant}.json").write_text(json.dumps({"options": asdict(options), "rows": rows}, indent=2))


def options_from_args(args: argparse.Namespace) -> NewtonRunOptions:
    options = default_options(args.variant)
    overrides = {name: getattr(args, name) for name in ("timestep", "iterations", "contact_ke", "contact_kd",
                                                        "contact_gap", "layers", "section_rings", "tet_damping",
                                                        "total_mass", "xpbd_relaxation", "friction_epsilon")
                 if getattr(args, name) is not None}
    if args.rod_contact:
        overrides["rod_contact"] = True
    if args.no_gravity:
        overrides["gravity"] = False
    return replace(options, **overrides)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["traces", "batch"])
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--cases", default="reduced")
    parser.add_argument("--nworld", type=int, nargs="+", default=[1])
    parser.add_argument("--timestep", type=float)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--contact-ke", dest="contact_ke", type=float)
    parser.add_argument("--contact-kd", dest="contact_kd", type=float)
    parser.add_argument("--contact-gap", dest="contact_gap", type=float)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--section-rings", dest="section_rings", type=int)
    parser.add_argument("--tet-damping", dest="tet_damping", type=float)
    parser.add_argument("--total-mass", dest="total_mass", type=float)
    parser.add_argument("--xpbd-relaxation", dest="xpbd_relaxation", type=float)
    parser.add_argument("--friction-epsilon", dest="friction_epsilon", type=float)
    parser.add_argument("--rod-contact", action="store_true")
    parser.add_argument("--no-gravity", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    wp.init()
    options = options_from_args(args)
    if args.mode == "traces":
        run_traces(args.variant, args.cases, options, args.deterministic, args.out)
    else:
        run_batch(args.variant, options, args.nworld, args.out)


if __name__ == "__main__":
    main()
