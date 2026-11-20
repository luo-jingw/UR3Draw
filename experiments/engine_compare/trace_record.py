"""Raw per-run output of an engine benchmark: sampled bristle nodes and bristle-plane contacts, plus timing.

Engine scripts write one `EngineTrace` per scenario case; the analysis reads them in the project environment. Only
numpy and the standard library are used.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TraceMeta:
    engine: str                    # engine id, e.g. "mujoco"
    variant: str                   # bristle-model variant id within the engine
    case_name: str
    case_kind: str                 # "line" or "turn"
    depth: float                   # m
    heading_deg: float
    timestep: float                # s, physics step
    record_interval: float         # s between samples
    steps: int                     # physics steps run
    step_wall_seconds: float       # s spent inside the engine's step calls
    loop_wall_seconds: float       # s for the whole loop, including path updates and sampling
    device: str                    # "cpu" or "cuda"
    gpu_mib: float                 # device memory held by the process after the run, 0 on CPU
    finite: bool                   # every sampled node position is finite
    resets: int = 0                # automatic engine resets during the run (MuJoCo bad-qacc reset), 0 if none


@dataclass(frozen=True)
class EngineTrace:
    meta: TraceMeta
    times: np.ndarray              # (T,) s
    handle_xyz: np.ndarray         # (T, 3) m, ferrule centre
    node_xyz: np.ndarray           # (T, n_bristles, segments + 1, 3) m, segment end points
    contact_offsets: np.ndarray    # (T + 1,) int, frame k holds contacts offsets[k] : offsets[k + 1]
    contact_xyz: np.ndarray        # (N, 3) m, engine-reported bristle-plane contact points
    contact_dist: np.ndarray       # (N,) m, signed contact distance (negative = penetration)

    def contacts(self, frame: int) -> np.ndarray:
        """(n, 3) contact points of one frame."""
        return self.contact_xyz[self.contact_offsets[frame]:self.contact_offsets[frame + 1]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(asdict(self.meta))),
            times=self.times,
            handle_xyz=self.handle_xyz,
            node_xyz=self.node_xyz.astype(np.float32),
            contact_offsets=self.contact_offsets.astype(np.int64),
            contact_xyz=self.contact_xyz.astype(np.float32),
            contact_dist=self.contact_dist.astype(np.float32),
        )

    @staticmethod
    def load(path: Path) -> "EngineTrace":
        with np.load(path) as f:
            meta = TraceMeta(**json.loads(str(f["meta"])))
            return EngineTrace(
                meta=meta,
                times=f["times"],
                handle_xyz=f["handle_xyz"],
                node_xyz=f["node_xyz"],
                contact_offsets=f["contact_offsets"],
                contact_xyz=f["contact_xyz"],
                contact_dist=f["contact_dist"],
            )


class TraceBuilder:
    """Accumulates samples during a run and builds the `EngineTrace`."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.handle: list[np.ndarray] = []
        self.nodes: list[np.ndarray] = []
        self.offsets: list[int] = [0]
        self.contact_xyz: list[np.ndarray] = []
        self.contact_dist: list[np.ndarray] = []

    def add(self, t: float, handle_xyz: np.ndarray, node_xyz: np.ndarray, contact_xyz: np.ndarray,
            contact_dist: np.ndarray) -> None:
        self.times.append(t)
        self.handle.append(np.asarray(handle_xyz, dtype=np.float64).copy())
        self.nodes.append(np.asarray(node_xyz, dtype=np.float32).copy())
        self.contact_xyz.append(np.asarray(contact_xyz, dtype=np.float32).reshape(-1, 3))
        self.contact_dist.append(np.asarray(contact_dist, dtype=np.float32).reshape(-1))
        self.offsets.append(self.offsets[-1] + len(self.contact_dist[-1]))

    def build(self, meta: TraceMeta) -> EngineTrace:
        return EngineTrace(
            meta=meta,
            times=np.array(self.times),
            handle_xyz=np.array(self.handle),
            node_xyz=np.array(self.nodes),
            contact_offsets=np.array(self.offsets),
            contact_xyz=np.concatenate(self.contact_xyz) if self.contact_xyz else np.zeros((0, 3), np.float32),
            contact_dist=np.concatenate(self.contact_dist) if self.contact_dist else np.zeros(0, np.float32),
        )
