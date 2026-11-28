"""Supervised data of the per-step residual from teacher rows, collected in parallel CPU processes and kept as shards.

For a teacher glyph (plan rows and teacher rows of the same length, `plan_distill.TeacherGlyph`) the teacher's rows are
replayed in a `BrushStepper` (reset at row 0, then per row the action teacher row t + 1 - the commanded pose); before
each step the observation of `PlanRollout` is recorded (`plan_vector` with the previous action and the plan's
lookahead, the ink and target patches as uint8) with the label r* / `PLAN_RESIDUAL_LIMIT` (clipped to ±`LABEL_CLIP`),
r* = teacher row t + 1 - plan row t + 1 (`plan_distill.py`). Every `stride`-th step is kept.

`TeacherDataset.collect(teachers, workers, stride)` returns the arrays (`vector` (N, PLAN_VECTOR_DIM) float32,
`patches` (N, 2, PATCH_PX, PATCH_PX) uint8, `label` (N, 6) float32, `glyph` (N,) int); `save` / `load` keep them as
one `.npz`.
"""

from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.patch_window import crop, pooled, window_origin
from ur3_draw.brush_learning.plan_distill import LABEL_CLIP, TeacherGlyph
from ur3_draw.brush_learning.plan_observation import plan_lookahead, plan_vector
from ur3_draw.brush_learning.pose6 import POSE6_DIM
from ur3_draw.brush_learning.stroke_policy import PLAN_RESIDUAL_LIMIT
from ur3_draw.config.brush_config import BrushConfig

CANVAS_MM: float = 100.0


@dataclass(frozen=True)
class TeacherArrays:
    vector: np.ndarray
    patches: np.ndarray
    label: np.ndarray
    glyph: np.ndarray


def _collect(job: tuple[Path, list[tuple[int, TeacherGlyph]], int]) -> TeacherArrays:
    brush_path, teachers, stride = job
    st = BrushStepper(BrushConfig.load(brush_path), CANVAS_MM)
    limit = np.asarray(PLAN_RESIDUAL_LIMIT)
    vecs, pats, labs, ids = [], [], [], []
    for gid, teacher in teachers:
        plan = teacher.planned
        target_grid = pooled(plan.target, st.px_per_mm)
        st.reset(teacher.rows[0])
        previous = np.zeros(POSE6_DIM)
        for t in range(len(plan.rows) - 1):
            pose = st.pose()
            if t % stride == 0:
                origin = window_origin(pose[:2])
                vecs.append(plan_vector(st.state_vector(), previous, plan_lookahead(plan.rows, t, pose,
                                                                                    st.max_depth_mm)))
                pats.append(np.round(np.stack([crop(pooled(st.mask() > 0, st.px_per_mm), origin),
                                               crop(target_grid, origin)]) * 255.0).astype(np.uint8))
                labs.append(np.clip((teacher.rows[t + 1] - plan.rows[t + 1]) / limit, -LABEL_CLIP, LABEL_CLIP))
                ids.append(gid)
            action = teacher.rows[t + 1] - pose
            st.step(action)
            previous = action
    return TeacherArrays(vector=np.asarray(vecs, np.float32), patches=np.asarray(pats, np.uint8),
                         label=np.asarray(labs, np.float32), glyph=np.asarray(ids, np.int64))


class TeacherDataset:
    @staticmethod
    def collect(teachers: list[TeacherGlyph], brush_path: Path, workers: int, stride: int) -> TeacherArrays:
        indexed = list(enumerate(teachers))
        jobs = [(brush_path, indexed[i::workers], stride) for i in range(workers)]
        with get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_collect, jobs)
        parts = [p for p in parts if len(p.label)]
        return TeacherArrays(vector=np.concatenate([p.vector for p in parts]),
                             patches=np.concatenate([p.patches for p in parts]),
                             label=np.concatenate([p.label for p in parts]),
                             glyph=np.concatenate([p.glyph for p in parts]))

    @staticmethod
    def save(path: Path, data: TeacherArrays, names: list[str]) -> None:
        np.savez(path, vector=data.vector, patches=data.patches, label=data.label, glyph=data.glyph,
                 names=np.array(names))

    @staticmethod
    def load(path: Path) -> tuple[TeacherArrays, list[str]]:
        with np.load(path) as f:
            return (TeacherArrays(vector=f["vector"], patches=f["patches"], label=f["label"], glyph=f["glyph"]),
                    [str(n) for n in f["names"]])
