"""PyBullet (CPU) bristle-tuft benchmark of the shared scenario, one `EngineTrace` per case.

Usage (pybullet venv: third_party/engines/pybullet/.venv, PYTHONPATH = repository root):
    python experiments/engine_compare/pybullet_bench.py --out runs/engines/comparison/pybullet/dry --workers 2
    python experiments/engine_compare/pybullet_bench.py --out runs/engines/comparison/pybullet/determinism --repeat 2 \
        --only line_d10.0_h000

Model mapping (dry tuft of `DEFAULT_TUFT`, `DEFAULT_DYNAMICS`):
- one multibody per bristle (`createMultiBody` keeps at most 127 links, the tuft has 363), each with a fixed
  massless base at the handle start, three prismatic handle links (x, y, z) and, under the z link, the bristle's
  chain of capsule links joined by spherical joints; all 36 handles follow the same path;
- PyBullet has no joint armature, so every segment gets the rotational inertia `joint_armature` about its centre of
  mass (`localInertiaDiagonal`), which keeps the explicit joint springs stable at 1 ms;
- joint springs are explicit torques −k·rotvec(q) − c·ω applied every step with TORQUE_CONTROL after the default
  spherical-joint motors are disabled;
- the handle is driven kinematically: `resetJointState` writes the path position and velocity of the three
  prismatic joints before every step, so the handle has velocity and friction acts on the dragged bristles;
- bristles collide only with the plane (no self-collision); the friction product of plane (1.0) and bristle
  (`friction`) equals `friction`.
Contacts are `getContactPoints(tuft, plane)` points with contact distance ≤ 0 (midpoint of the two surface points).
"""

import argparse
import json
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as pb

from experiments.engine_compare.scenario import (DEFAULT_DYNAMICS, DEFAULT_MOTION, DEFAULT_TUFT, REDUCED_DEPTHS_MM,
                                                 REDUCED_HEADINGS_DEG, HandlePath, ScenarioCase, build_cases)
from experiments.engine_compare.trace_record import TraceBuilder, TraceMeta

TIMESTEP = 0.001
RECORD_STEPS = 5
SOLVER_ITERATIONS = 50
CONTACT_BREAKING_THRESHOLD = 0.0005    # m


@dataclass(frozen=True)
class PybulletJob:
    case: ScenarioCase
    out_path: Path
    variant: str


HANDLE_JOINTS: list[int] = [0, 1, 2]                                     # prismatic x, y, z of every bristle body
SEGMENT_JOINTS: list[int] = [3 + s for s in range(DEFAULT_TUFT.segments)]  # spherical, link index = joint index


@dataclass(frozen=True)
class TuftBody:
    bodies: list[int]                  # one multibody per bristle
    plane: int
    step_vectors: np.ndarray           # (n_bristles, 3) segment vector in the (unrotated) link frame


def z_to(direction: np.ndarray) -> list[float]:
    """Quaternion (x, y, z, w) rotating +z onto `direction`."""
    d = direction / np.linalg.norm(direction)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(z, d))
    if s < 1e-12:
        return [0.0, 0.0, 0.0, 1.0] if c > 0 else [1.0, 0.0, 0.0, 0.0]
    angle = np.arctan2(s, c)
    axis = axis / s * np.sin(angle / 2.0)
    return [float(axis[0]), float(axis[1]), float(axis[2]), float(np.cos(angle / 2.0))]


def build_tuft(client: int, handle_start: np.ndarray) -> TuftBody:
    tuft = DEFAULT_TUFT
    dyn = DEFAULT_DYNAMICS
    plane_shape = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=client)
    plane = pb.createMultiBody(0.0, plane_shape, -1, [0.0, 0.0, 0.0], physicsClientId=client)
    pb.changeDynamics(plane, -1, lateralFriction=1.0, physicsClientId=client)
    bases, tips = tuft.bristle_lines()
    steps = (tips - bases) / tuft.segments
    bodies: list[int] = []
    for b in range(len(bases)):
        step = steps[b]
        shape = pb.createCollisionShape(pb.GEOM_CAPSULE, radius=tuft.bristle_radius, height=float(np.linalg.norm(step)),
                                        collisionFramePosition=list(0.5 * step),
                                        collisionFrameOrientation=z_to(step), physicsClientId=client)
        masses = [0.05, 0.05, 0.05] + [dyn.segment_mass] * tuft.segments
        shapes = [-1, -1, -1] + [shape] * tuft.segments
        positions = [[0.0, 0.0, 0.0]] * 3 + [list(bases[b])] + [list(step)] * (tuft.segments - 1)
        inertial = [[0.0, 0.0, 0.0]] * 3 + [list(0.5 * step)] * tuft.segments
        parents = [0, 1, 2] + [3 + s for s in range(tuft.segments)]   # 1-based parent link, 0 = base
        types = [pb.JOINT_PRISMATIC] * 3 + [pb.JOINT_SPHERICAL] * tuft.segments
        axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] + [[0.0, 0.0, 1.0]] * tuft.segments
        n = len(masses)
        body = pb.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=list(handle_start),
            linkMasses=masses, linkCollisionShapeIndices=shapes, linkVisualShapeIndices=[-1] * n,
            linkPositions=positions, linkOrientations=[[0.0, 0.0, 0.0, 1.0]] * n,
            linkInertialFramePositions=inertial, linkInertialFrameOrientations=[[0.0, 0.0, 0.0, 1.0]] * n,
            linkParentIndices=parents, linkJointTypes=types, linkJointAxis=axes, physicsClientId=client,
        )
        if pb.getNumJoints(body, physicsClientId=client) != n:
            raise RuntimeError(f"bristle body {b} has {pb.getNumJoints(body, physicsClientId=client)} joints, not {n}")
        for link in range(n):
            pb.changeDynamics(body, link, lateralFriction=dyn.friction, linearDamping=0.0, angularDamping=0.0,
                              physicsClientId=client)
        for link in SEGMENT_JOINTS:
            pb.changeDynamics(body, link, localInertiaDiagonal=[dyn.joint_armature] * 3, physicsClientId=client)
        for j in HANDLE_JOINTS:
            pb.setJointMotorControl2(body, j, pb.VELOCITY_CONTROL, force=0.0, physicsClientId=client)
        for j in SEGMENT_JOINTS:
            pb.setJointMotorControlMultiDof(body, j, pb.POSITION_CONTROL, targetPosition=[0.0, 0.0, 0.0, 1.0],
                                            targetVelocity=[0.0, 0.0, 0.0], positionGain=0.0, velocityGain=0.0,
                                            force=[0.0, 0.0, 0.0], physicsClientId=client)
        bodies.append(body)
    return TuftBody(bodies, plane, steps)


def rotvec(quats: np.ndarray) -> np.ndarray:
    """(N, 3) rotation vectors of (N, 4) quaternions (x, y, z, w)."""
    q = quats * np.where(quats[:, 3:4] < 0.0, -1.0, 1.0)
    s = np.linalg.norm(q[:, :3], axis=1)
    angle = 2.0 * np.arctan2(s, q[:, 3])
    scale = np.where(s > 1e-12, angle / np.maximum(s, 1e-12), 2.0)
    return q[:, :3] * scale[:, None]


def apply_springs(client: int, tuft: TuftBody) -> None:
    for body in tuft.bodies:
        states = pb.getJointStatesMultiDof(body, SEGMENT_JOINTS, physicsClientId=client)
        quats = np.array([st[0] for st in states])
        omega = np.array([st[1] for st in states])
        torque = -DEFAULT_DYNAMICS.bend_stiffness * rotvec(quats) - DEFAULT_DYNAMICS.bend_damping * omega
        pb.setJointMotorControlMultiDofArray(body, SEGMENT_JOINTS, pb.TORQUE_CONTROL,
                                             forces=[list(t) for t in torque], physicsClientId=client)


def drive_handles(client: int, tuft: TuftBody, q: np.ndarray, v: np.ndarray) -> None:
    for body in tuft.bodies:
        for a, j in enumerate(HANDLE_JOINTS):
            pb.resetJointState(body, j, targetValue=float(q[a]), targetVelocity=float(v[a]), physicsClientId=client)


def node_positions(client: int, tuft: TuftBody) -> np.ndarray:
    """(n_bristles, segments + 1, 3) segment start points and tips."""
    nodes = np.zeros((len(tuft.bodies), DEFAULT_TUFT.segments + 1, 3))
    for b, body in enumerate(tuft.bodies):
        states = pb.getLinkStates(body, SEGMENT_JOINTS, computeForwardKinematics=1, physicsClientId=client)
        nodes[b, :-1] = np.array([st[4] for st in states])
        rot = np.array(pb.getMatrixFromQuaternion(states[-1][5])).reshape(3, 3)
        nodes[b, -1] = nodes[b, -2] + rot @ tuft.step_vectors[b]
    return nodes


def plane_contacts(client: int, tuft: TuftBody) -> tuple[np.ndarray, np.ndarray]:
    points = pb.getContactPoints(bodyA=tuft.plane, physicsClientId=client)
    pos = [0.5 * (np.array(p[5]) + np.array(p[6])) for p in points if p[8] <= 0.0]
    dist = [p[8] for p in points if p[8] <= 0.0]
    return np.array(pos).reshape(-1, 3), np.array(dist)


def run_job(job: PybulletJob) -> str:
    client = pb.connect(pb.DIRECT)
    pb.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
    pb.setPhysicsEngineParameter(fixedTimeStep=TIMESTEP, numSolverIterations=SOLVER_ITERATIONS,
                                 contactBreakingThreshold=CONTACT_BREAKING_THRESHOLD, deterministicOverlappingPairs=1,
                                 physicsClientId=client)
    path = HandlePath(job.case, DEFAULT_TUFT, DEFAULT_MOTION)
    start = path.position(0.0)
    tuft = build_tuft(client, start)
    steps = int(round(path.duration / TIMESTEP))
    builder = TraceBuilder()
    step_wall = 0.0                    # stepSimulation only
    drive_wall = 0.0                   # handle reset and explicit joint springs (Python API calls)
    loop_start = time.perf_counter()
    for k in range(steps + 1):
        t = k * TIMESTEP
        if k % RECORD_STEPS == 0:
            handle = start + np.array([pb.getJointState(tuft.bodies[0], j, physicsClientId=client)[0]
                                       for j in HANDLE_JOINTS])
            pos, dist = plane_contacts(client, tuft)
            builder.add(t, handle, node_positions(client, tuft), pos, dist)
        if k == steps:
            break
        t0 = time.perf_counter()
        drive_handles(client, tuft, path.position(t) - start, path.velocity(t))
        apply_springs(client, tuft)
        t1 = time.perf_counter()
        pb.stepSimulation(physicsClientId=client)
        step_wall += time.perf_counter() - t1
        drive_wall += t1 - t0
    loop_wall = time.perf_counter() - loop_start
    pb.disconnect(physicsClientId=client)
    trace = builder.build(TraceMeta(
        engine="pybullet", variant=job.variant, case_name=job.case.name, case_kind=job.case.kind,
        depth=job.case.depth, heading_deg=job.case.heading_deg, timestep=TIMESTEP,
        record_interval=RECORD_STEPS * TIMESTEP, steps=steps, step_wall_seconds=step_wall,
        loop_wall_seconds=loop_wall, device="cpu", gpu_mib=0.0, finite=bool(np.isfinite(builder.nodes[-1]).all()),
    ))
    trace.save(job.out_path)
    timing = {"case": job.out_path.stem, "steps": steps, "step_simulation_s": step_wall, "drive_and_springs_s": drive_wall,
              "loop_s": loop_wall}
    job.out_path.with_suffix(".timing.json").write_text(json.dumps(timing))
    return json.dumps(timing)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", default="", help="run only the case with this name")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case, written as <case>_r<k>.npz")
    args = parser.parse_args()
    cases = build_cases(REDUCED_DEPTHS_MM, REDUCED_HEADINGS_DEG, 0.0)
    if args.only:
        cases = [c for c in cases if c.name == args.only]
    jobs: list[PybulletJob] = []
    for case in cases:
        for r in range(args.repeat):
            name = case.name if args.repeat == 1 else f"{case.name}_r{r}"
            jobs.append(PybulletJob(case, args.out / f"{name}.npz", "dry"))
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(run_job, jobs):
            print(line, flush=True)
    summary = {"engine": "pybullet", "pybullet_api": pb.getAPIVersion(), "variant": "dry", "cases": len(jobs),
               "workers": args.workers, "wall_seconds": time.perf_counter() - start, "timestep": TIMESTEP,
               "solver_iterations": SOLVER_ITERATIONS, "contact_breaking_threshold": CONTACT_BREAKING_THRESHOLD}
    (args.out / "run.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
