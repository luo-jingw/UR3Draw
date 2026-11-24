"""Genesis bristle-tuft benchmark: the dry MJCF tuft of `mujoco_tuft_model` loaded through `gs.morphs.MJCF`.

Usage (Genesis venv, PYTHONPATH = repository root):
    python experiments/engine_compare/genesis_bench.py --backend cpu --cases reduced --out runs/engines/comparison/genesis/cpu
    python experiments/engine_compare/genesis_bench.py --backend gpu --cases batch --n-envs 16 --out ...

Every case starts from the same handle position, so one scene is built per process and reset between cases. The
handle slide joints are driven kinematically as in `mujoco_bench`: before every step their positions and velocities
are written from the path (`zero_velocity=False`, so the bristle velocities are kept). Contacts and penetrations come
from the rigid solver's collider. Environment 0 is recorded; with `--n-envs` > 1 every environment runs the same case.
"""

import argparse
import copy
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from experiments.engine_compare.mujoco_tuft_model import bristle_body_name, build_tuft_mjcf
from experiments.engine_compare.mujoco_variants import mujoco_variant
from experiments.engine_compare.scenario import (DEFAULT_MOTION, DEFAULT_TUFT, REDUCED_DEPTHS_MM, REDUCED_HEADINGS_DEG,
                                                 HandlePath, ScenarioCase, build_cases)
from experiments.engine_compare.trace_record import EngineTrace, TraceBuilder, TraceMeta

RECORD_INTERVAL = 0.005


@dataclass(frozen=True)
class GenesisSceneInfo:
    build_seconds: float
    n_links: int
    n_dofs: int
    n_geoms: int
    n_entities: int
    stiffness_values: list[float]
    damping_values: list[float]
    armature_values: list[float]


def to_numpy(value: object) -> np.ndarray:
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def quat_rotate(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate (..., 3) vectors by (..., 4) unit quaternions (w, x, y, z)."""
    w = quat_wxyz[..., :1]
    q = quat_wxyz[..., 1:]
    t = 2.0 * np.cross(q, vec)
    return vec + w * t + np.cross(q, t)


def process_gpu_mib() -> float:
    """Device memory of this process from nvidia-smi, MiB (0 when not listed)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    for line in out.strip().splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        if int(pid) == os.getpid():
            return float(mib)
    return 0.0


def split_bristle_mjcfs(xml: str) -> tuple[str, list[str]]:
    """The tuft MJCF as one paper-plane MJCF and one MJCF per bristle, each bristle on its own handle slide joints.

    The handle is driven kinematically and bristles do not collide with each other, so per-bristle handles move
    identically to the shared one; the split turns one 1,083-DOF tree into 36 trees of 33 DOFs.
    """
    root = ET.fromstring(xml)
    paper = copy.deepcopy(root)
    paper_world = paper.find("worldbody")
    paper_world.remove(paper_world.find("body[@name='handle']"))
    bristles: list[str] = []
    for b in range(DEFAULT_TUFT.bristle_count()):
        one = copy.deepcopy(root)
        world = one.find("worldbody")
        for child in list(world):
            if child.tag != "body":
                world.remove(child)
        handle = world.find("body[@name='handle']")
        for child in list(handle):
            if child.tag == "geom" or (child.tag == "body" and child.attrib["name"] != bristle_body_name(b, 0)):
                handle.remove(child)
        bristles.append(ET.tostring(one, encoding="unicode"))
    return ET.tostring(paper, encoding="unicode"), bristles


class GenesisTuftScene:
    """One Genesis scene holding the tuft; `run_case` drives the handle along a case path.

    `split_bristles` loads one entity per bristle (see `split_bristle_mjcfs`) instead of the whole tuft as one entity.
    """

    def __init__(self, timestep: float, n_envs: int, mjcf_dir: Path, mujoco_compatibility: bool,
                 split_bristles: bool) -> None:
        variant = mujoco_variant("dry", timestep, 1.0, 0.0, 0.3)
        start = HandlePath(build_cases((2.0,), (0.0,), 0.0)[0], DEFAULT_TUFT, DEFAULT_MOTION).position(0.0)
        mjcf_dir.mkdir(parents=True, exist_ok=True)
        xml = build_tuft_mjcf(DEFAULT_TUFT, variant.dynamics, variant.options, start)
        files: list[Path] = []
        if split_bristles:
            paper_xml, bristle_xmls = split_bristle_mjcfs(xml)
            files.append(mjcf_dir / "paper.xml")
            files[-1].write_text(paper_xml)
            for b, text in enumerate(bristle_xmls):
                files.append(mjcf_dir / f"bristle_{b:02d}.xml")
                files[-1].write_text(text)
        else:
            files.append(mjcf_dir / "tuft.xml")
            files[-1].write_text(xml)
        self.start = start
        self.timestep = timestep
        self.n_envs = n_envs
        self.variant_name = ("dry_split" if split_bristles else "dry") + ("_mjcompat" if mujoco_compatibility else "")
        t0 = time.perf_counter()
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=timestep, substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=True,
                                                  integrator=gs.integrator.implicitfast,
                                                  friction_cone=gs.friction_cone.elliptic,
                                                  enable_mujoco_compatibility=mujoco_compatibility),
            show_viewer=False,
        )
        entities = [self.scene.add_entity(gs.morphs.MJCF(file=str(f))) for f in files]
        self.scene.build(n_envs=n_envs if n_envs > 1 else 0)
        build_seconds = time.perf_counter() - t0
        bristle_entities = entities[1:] if split_bristles else entities * DEFAULT_TUFT.bristle_count()
        link_idx = np.zeros((DEFAULT_TUFT.bristle_count(), DEFAULT_TUFT.segments), dtype=np.int64)
        handle_dofs: list[int] = []
        for b, entity in enumerate(bristle_entities):
            names = [link.name for link in entity.links]
            for s in range(DEFAULT_TUFT.segments):
                link_idx[b, s] = entity.link_start + names.index(bristle_body_name(b, s))
            if split_bristles or b == 0:
                handle_dofs += [entity.dof_start + entity.get_joint(f"handle_{a}").dofs_idx_local[0] for a in "xyz"]
        self.link_idx = link_idx
        self.handle_dofs = np.array(handle_dofs)
        self.handle_copies = len(handle_dofs) // 3
        bases, tips = DEFAULT_TUFT.bristle_lines()
        self.tip_step = (tips - bases) / DEFAULT_TUFT.segments
        self.solver = self.scene.sim.rigid_solver
        self.collider = self.solver.collider
        self.info = GenesisSceneInfo(
            build_seconds=build_seconds, n_links=int(self.solver.n_links), n_dofs=int(self.solver.n_dofs),
            n_geoms=int(self.solver.n_geoms), n_entities=len(entities),
            stiffness_values=sorted({round(float(v), 9) for v in to_numpy(self.solver.get_dofs_stiffness()).ravel()}),
            damping_values=sorted({round(float(v), 9) for v in to_numpy(self.solver.get_dofs_damping()).ravel()}),
            armature_values=sorted({round(float(v), 12) for v in to_numpy(self.solver.get_dofs_armature()).ravel()}),
        )

    def nodes(self) -> np.ndarray:
        """(n_bristles, segments + 1, 3) node positions of environment 0."""
        pos = to_numpy(self.solver.get_links_pos())
        quat = to_numpy(self.solver.get_links_quat())
        if pos.ndim == 3:
            pos, quat = pos[0], quat[0]
        starts = pos[self.link_idx]
        tip = starts[:, -1] + quat_rotate(quat[self.link_idx[:, -1]], self.tip_step)
        return np.concatenate([starts, tip[:, None]], axis=1)

    def contacts(self) -> tuple[np.ndarray, np.ndarray]:
        """Contact points (n, 3) and signed distances (n,) of environment 0."""
        data = self.collider.get_contacts(as_tensor=True, to_torch=True)
        pos = to_numpy(data["position"])
        pen = to_numpy(data["penetration"])
        if self.n_envs > 1:
            valid = to_numpy(data["valid_mask"])[0] if "valid_mask" in data else np.ones(pos.shape[1], bool)
            pos, pen = pos[0][valid], pen[0][valid]
        return pos.reshape(-1, 3), -pen.reshape(-1)

    def handle_position(self) -> np.ndarray:
        """(3,) ferrule centre of environment 0 from the first handle's slide joints."""
        q = to_numpy(self.solver.get_dofs_position(self.handle_dofs[:3]))
        return self.start + (q[0] if q.ndim == 2 else q)

    def set_handle(self, position: np.ndarray, velocity: np.ndarray) -> None:
        rel = np.tile(position - self.start, self.handle_copies)
        vel = np.tile(velocity, self.handle_copies)
        if self.n_envs > 1:
            rel = np.tile(rel, (self.n_envs, 1))
            vel = np.tile(vel, (self.n_envs, 1))
        self.solver.set_dofs_position(rel, self.handle_dofs)
        self.solver.set_dofs_velocity(vel, self.handle_dofs)

    def run_case(self, case: ScenarioCase, backend: str, record: bool) -> EngineTrace:
        self.scene.reset()
        path = HandlePath(case, DEFAULT_TUFT, DEFAULT_MOTION)
        dt = self.timestep
        steps = int(round(path.duration / dt))
        every = max(1, int(round(RECORD_INTERVAL / dt)))
        builder = TraceBuilder()
        step_wall = 0.0
        loop_start = time.perf_counter()
        t = 0.0
        for k in range(steps + 1):
            if record and k % every == 0:
                points, dist = self.contacts()
                builder.add(t, self.handle_position(), self.nodes(), points, dist)
            if k == steps:
                break
            self.set_handle(path.position(t), path.velocity(t))
            t0 = time.perf_counter()
            self.scene.step()
            if backend == "gpu":
                torch.cuda.synchronize()
            step_wall += time.perf_counter() - t0
            t = (k + 1) * dt
        loop_wall = time.perf_counter() - loop_start
        nodes = self.nodes()
        if not record:
            builder.add(t, path.position(t), nodes, np.zeros((0, 3)), np.zeros(0))
        return builder.build(TraceMeta(
            engine="genesis", variant=self.variant_name, case_name=case.name, case_kind=case.kind, depth=case.depth,
            heading_deg=case.heading_deg, timestep=dt, record_interval=every * dt, steps=steps,
            step_wall_seconds=step_wall, loop_wall_seconds=loop_wall, device="cuda" if backend == "gpu" else "cpu",
            gpu_mib=process_gpu_mib() if backend == "gpu" else 0.0, finite=bool(np.isfinite(nodes).all()),
        ))


def select_cases(name: str) -> list[ScenarioCase]:
    if name == "reduced":
        return build_cases(REDUCED_DEPTHS_MM, REDUCED_HEADINGS_DEG, 0.0)
    if name == "one":
        return [build_cases((10.0,), (0.0,), 0.0)[0]]
    raise ValueError(f"unknown case set {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cases", default="reduced")
    parser.add_argument("--timestep", type=float, default=0.001)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1, help="runs per case (determinism check)")
    parser.add_argument("--mujoco-compatibility", action="store_true",
                        help="Genesis MuJoCo-compatibility mode (impratio 1, convex contact resolution)")
    parser.add_argument("--split-bristles", action="store_true", help="one entity per bristle")
    parser.add_argument("--no-record", action="store_true", help="time stepping only, no per-sample readback")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gs.init(backend=gs.cpu if args.backend == "cpu" else gs.gpu, precision="64", logging_level="warning",
            seed=0)
    args.out.mkdir(parents=True, exist_ok=True)
    scene = GenesisTuftScene(args.timestep, args.n_envs, args.out / "mjcf", args.mujoco_compatibility,
                             args.split_bristles)
    print(json.dumps(scene.info.__dict__), flush=True)
    runs: list[dict[str, float | str | int | bool]] = []
    for case in select_cases(args.cases):
        for r in range(args.repeat):
            trace = scene.run_case(case, args.backend, not args.no_record)
            suffix = f"_r{r}" if args.repeat > 1 else ""
            trace.save(args.out / f"{case.name}{suffix}.npz")
            m = trace.meta
            row = {"case": case.name, "repeat": r, "steps": m.steps, "step_wall_seconds": m.step_wall_seconds,
                   "loop_wall_seconds": m.loop_wall_seconds,
                   "steps_per_second": m.steps / m.step_wall_seconds,
                   "env_steps_per_second": args.n_envs * m.steps / m.step_wall_seconds,
                   "real_time_factor": m.steps * m.timestep / m.step_wall_seconds, "gpu_mib": m.gpu_mib,
                   "finite": m.finite,
                   "max_penetration_mm": float(max(0.0, -trace.contact_dist.min()) * 1e3)
                   if len(trace.contact_dist) else 0.0}
            runs.append(row)
            print(json.dumps(row), flush=True)
    summary = {"engine": "genesis", "genesis_version": gs.__version__, "backend": args.backend,
               "mujoco_compatibility": args.mujoco_compatibility, "split_bristles": args.split_bristles,
               "timestep": args.timestep, "n_envs": args.n_envs, "scene": scene.info.__dict__, "runs": runs}
    (args.out / "run.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
