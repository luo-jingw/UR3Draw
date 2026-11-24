"""Reference forward kinematics and `cam_high` render of the `ur3_cloth_sim` workcell model.

The model is `ur3_cloth_sim/scenes/pick_place.xml` with the workcell of `assets/workcell/real_20261103.json` added
by `ur3_cloth.workcell_spec.WorkcellSpecBuilder`, all read from `ur3_cloth_sim` itself. The joint sets are:

- `teleop_home`: the layout's teleoperation home, fingers open;
- `reference_pose`: the layout's `reference_pose.q`, fingers open;
- `random_00` .. `random_19`: arm joints uniform in [-pi, pi], gripper commands uniform in [0, 1] mapped to the
  finger joints through the finger lookup (numpy `default_rng(0)`).

Output (`--out`, default `runs/burger/scene/reference/` of this repository):
- `ur3_cloth_reference.npz`: set names, joint names and values, body names, body positions and quaternions per set,
  the `cam_high` image at `teleop_home`, model sizes and the MuJoCo version;
- `cam_high_home_reference.png`.

Runs with `~/workspace/ur3_cloth_sim/.venv/bin/python -B` and `MUJOCO_GL=egl`, from a working directory
outside `ur3_cloth_sim` (MuJoCo writes its log file to the working directory). `ur3_cloth_sim` is read only: its
root is put on `sys.path` and no bytecode is written.
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

UR3_CLOTH_SIM: Path = Path.home() / "workspace/ur3_cloth_sim"
REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UR3_CLOTH_SIM))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ur3_cloth.workcell import WorkcellLayout  # noqa: E402
from ur3_cloth.workcell_spec import WorkcellSpecBuilder  # noqa: E402

LAYOUT: Path = UR3_CLOTH_SIM / "assets" / "workcell" / "real_20261103.json"
BASE_SCENE: Path = UR3_CLOTH_SIM / "scenes" / "pick_place.xml"
ARMS: tuple[str, str] = ("left", "right")
ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
RANDOM_SETS: int = 20
RANDOM_SEED: int = 0


class ReferenceModel:
    """The `ur3_cloth_sim` workcell model and the joint sets evaluated on it."""

    def __init__(self) -> None:
        self.layout = WorkcellLayout.load(LAYOUT)
        spec = mujoco.MjSpec.from_file(str(BASE_SCENE))
        WorkcellSpecBuilder(self.layout).apply(spec)
        self.model = spec.compile()
        self.joint_names = [self.model.joint(j).name for j in range(self.model.njnt)]
        lookup = np.load(self.layout.robot.finger_lookup)
        self._lookup_command = np.asarray(lookup["command"], dtype=float)
        self._lookup_table = np.asarray(lookup["table"], dtype=float)
        self._finger_names = [str(n) for n in lookup["names"]]

    def joint_sets(self) -> tuple[list[str], np.ndarray]:
        """Set names (S,) and joint values (S, njnt), ordered as `joint_names`."""
        raw = json.loads(LAYOUT.read_text())
        names = ["teleop_home", "reference_pose"]
        values = [self._arm_values(np.asarray(self.layout.teleop_home, dtype=float), np.zeros(2)),
                  self._arm_values(np.array(raw["reference_pose"]["q"], dtype=float), np.zeros(2))]
        rng = np.random.default_rng(RANDOM_SEED)
        for k in range(RANDOM_SETS):
            q = rng.uniform(-np.pi, np.pi, size=(2, 6))
            command = rng.uniform(0.0, 1.0, size=2)
            names.append(f"random_{k:02d}")
            values.append(self._arm_values(q, command))
        return names, np.array(values)

    def _arm_values(self, q: np.ndarray, command: np.ndarray) -> np.ndarray:
        values = np.zeros(len(self.joint_names))
        for a, arm in enumerate(ARMS):
            for i, joint in enumerate(ARM_JOINTS):
                values[self.joint_names.index(f"{arm}/{joint}_joint")] = q[a, i]
            for f, finger in enumerate(self._finger_names):
                values[self.joint_names.index(f"{arm}/gripper/{finger}")] = np.interp(
                    command[a], self._lookup_command, self._lookup_table[:, f])
        return values

    def set_joints(self, data: mujoco.MjData, values: np.ndarray) -> None:
        data.qpos[:] = self.model.qpos0
        for j in range(self.model.njnt):
            data.qpos[self.model.jnt_qposadr[j]] = values[j]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs" / "burger" / "scene" / "reference")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    reference = ReferenceModel()
    m = reference.model
    if any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in range(m.njnt)):
        raise ValueError("the reference model has non-hinge joints; joint values are one qpos entry per joint")
    set_names, joint_values = reference.joint_sets()
    data = mujoco.MjData(m)
    body_xpos = np.zeros((len(set_names), m.nbody, 3))
    body_xquat = np.zeros((len(set_names), m.nbody, 4))
    for s, values in enumerate(joint_values):
        reference.set_joints(data, values)
        mujoco.mj_kinematics(m, data)
        body_xpos[s] = data.xpos
        body_xquat[s] = data.xquat

    width, height = reference.layout.cam_high.resolution
    reference.set_joints(data, joint_values[set_names.index("teleop_home")])
    mujoco.mj_forward(m, data)
    with mujoco.Renderer(m, height=height, width=width) as renderer:
        renderer.update_scene(data, camera="cam_high")
        image = renderer.render().copy()
    Image.fromarray(image).save(args.out / "cam_high_home_reference.png")

    np.savez(
        args.out / "ur3_cloth_reference.npz",
        set_names=np.array(set_names),
        joint_names=np.array(reference.joint_names),
        joint_values=joint_values,
        body_names=np.array([m.body(b).name for b in range(m.nbody)]),
        body_xpos=body_xpos,
        body_xquat=body_xquat,
        cam_high_home=image,
        model_sizes=np.array([m.nbody, m.ngeom, m.nq, m.nv, m.nu, m.nsite, m.ncam]),
        model_size_names=np.array(["nbody", "ngeom", "nq", "nv", "nu", "nsite", "ncam"]),
        timestep=np.array(m.opt.timestep),
        mujoco_version=np.array(mujoco.__version__),
    )
    print(f"mujoco {mujoco.__version__}; nbody {m.nbody} ngeom {m.ngeom} nq {m.nq} nu {m.nu} "
          f"timestep {m.opt.timestep}; sets {len(set_names)}; image {image.shape} {image.dtype}")
    print(f"wrote {args.out / 'ur3_cloth_reference.npz'} and {args.out / 'cam_high_home_reference.png'}")


if __name__ == "__main__":
    main()
