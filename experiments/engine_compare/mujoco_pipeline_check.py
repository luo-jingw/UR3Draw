"""Whole-pipeline checks for MuJoCo 3.17: UR3 + AG-105 MJCF load, offscreen camera rendering, run-time texture
update, and deterministic replay of a tuft case.

Usage (project venv, PYTHONPATH = repository root, MUJOCO_GL=egl):
    python experiments/engine_compare/mujoco_pipeline_check.py --out runs/engines/comparison/mujoco_pipeline
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from experiments.engine_compare.mujoco_bench import MujocoJob, run_job
from experiments.engine_compare.mujoco_variants import mujoco_variant
from experiments.engine_compare.scenario import ScenarioCase
from experiments.engine_compare.trace_record import EngineTrace

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

TEXTURED_PAPER = """
<mujoco>
  <asset>
    <texture name="paper_tex" type="2d" builtin="flat" width="512" height="512" rgb1="0.95 0.93 0.88"/>
    <material name="paper_mat" texture="paper_tex"/>
  </asset>
  <worldbody>
    <light pos="0 0 1" dir="0 0 -1"/>
    <geom name="paper" type="plane" size="0.05 0.05 0.01" material="paper_mat"/>
    <camera name="top" pos="0 0 0.12" xyaxes="1 0 0 0 1 0" fovy="45"/>
  </worldbody>
</mujoco>
"""


@dataclass(frozen=True)
class PipelineResult:
    mujoco_version: str
    ur3_load_seconds: float
    ur3_nbody: int
    ur3_nq: int
    ur3_ncam: int
    render_seconds_per_frame: float        # 640 x 480, mean of 20 frames
    texture_upload_seconds: float          # 512 x 512 RGB, mean of 20 uploads
    texture_pixel_change: float            # mean absolute RGB change of the rendered image after the upload
    replay_max_abs_node_diff: float        # m, two runs of the same case
    replay_bitwise_equal: bool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ur3 = mujoco.MjModel.from_xml_path(str(REPOSITORY_ROOT / "assets/ur3/ur3_ag105.xml"))
    ur3_load = time.perf_counter() - t0

    model = mujoco.MjModel.from_xml_string(TEXTURED_PAPER)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 480, 640)
    renderer.update_scene(data, camera="top")
    before = renderer.render().copy()
    t0 = time.perf_counter()
    for _ in range(20):
        renderer.update_scene(data, camera="top")
        renderer.render()
    render_s = (time.perf_counter() - t0) / 20
    tex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "paper_tex")
    adr = model.tex_adr[tex]
    h, w, c = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
    pixels = model.tex_data[adr:adr + h * w * c].reshape(h, w, c)
    pixels[h // 4: 3 * h // 4, w // 2 - 20: w // 2 + 20] = 20       # a dark vertical bar of ink
    t0 = time.perf_counter()
    for _ in range(20):
        mujoco.mjr_uploadTexture(model, renderer._mjr_context, tex)
    upload_s = (time.perf_counter() - t0) / 20
    renderer.update_scene(data, camera="top")
    after = renderer.render().copy()
    Image.fromarray(np.hstack([before, after])).save(args.out / "texture_update.png")
    renderer.close()

    variant = mujoco_variant("wet", 0.001, 1.0, 3.0, 0.3)
    case = ScenarioCase("turn_d10.0_h000", "turn", 0.010, 0.0)
    paths = [args.out / f"replay_{k}.npz" for k in range(2)]
    for p in paths:
        run_job(MujocoJob("wet", variant, None, case, p))
    a, b = (EngineTrace.load(p) for p in paths)

    result = PipelineResult(
        mujoco_version=mujoco.__version__, ur3_load_seconds=ur3_load, ur3_nbody=ur3.nbody, ur3_nq=ur3.nq,
        ur3_ncam=ur3.ncam, render_seconds_per_frame=render_s, texture_upload_seconds=upload_s,
        texture_pixel_change=float(np.abs(after.astype(float) - before.astype(float)).mean()),
        replay_max_abs_node_diff=float(np.abs(a.node_xyz - b.node_xyz).max()),
        replay_bitwise_equal=bool(np.array_equal(a.node_xyz, b.node_xyz) and np.array_equal(a.contact_xyz,
                                                                                               b.contact_xyz)),
    )
    (args.out / "pipeline.json").write_text(json.dumps(asdict(result), indent=1))
    print(json.dumps(asdict(result), indent=1))


if __name__ == "__main__":
    main()
