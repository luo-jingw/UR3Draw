"""Observations of the UR3 arm scene against `ur3_cloth_sim`.

1. Copied assets: SHA-256 and size of every file listed in `assets/PROVENANCE.md`, against the recorded values and
   against the source file.
2. Model sizes of `SceneFactory.workcell_scene()` and `.arm_scene()`, and of the reference.
3. Forward kinematics: per joint set of the reference file, the maximum position difference over same-named bodies
   between `workcell_scene()` and the `ur3_cloth_sim` model.
4. `cam_high` at the teleoperation home: mean and maximum absolute pixel difference against the reference image, and
   the fraction of pixels that differ in any channel.
5. Pen-tip site offset from the pinch site in the pinch frame, and the angle between the two site frames, over the
   reference joint sets.
6. `gripper_pen_ctrl`, the finger-pad gap at that closure with the finger joints from the lookup, and the pad gap of
   both grippers while the arm scene settles from open fingers at the teleoperation home (arm servos at home,
   gripper control `gripper_pen_ctrl`).
7. Hold at the teleoperation home after the same settling: joint error and pinch / pen-tip displacement per arm.
8. Model ids and limits of both arms.

The reference file comes from `scripts/reference_render_ur3_cloth.py`. Output: `check_scene.json`,
`cam_high_home_workcell.png`, `cam_high_home_diff.png` (absolute difference, scaled by 8, clipped),
`cam_high_home_arm_scene.png`, `pen_closeup.png` under `--out`.

Usage: MUJOCO_GL=egl PYTHONPATH=<repository> .venv/bin/python scripts/check_scene.py
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ur3_draw.config.pen_config import PenConfig
from ur3_draw.scene.arm_index import ArmIndex
from ur3_draw.scene.scene_factory import DRAWING_ARM, PAD_DISTANCE_MAX, PAD_GEOMS, ArmScene, SceneFactory
from ur3_draw.scene.workcell_layout import WorkcellLayout

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
UR3_CLOTH_SIM: Path = Path.home() / "workspace/ur3_cloth_sim"
SETTLE_SECONDS: float = 1.0
SETTLE_SAMPLE_SECONDS: float = 0.1
DIFF_SCALE: int = 8


@dataclass(frozen=True)
class AssetCheck:
    path: str
    source: str
    bytes_recorded: int
    bytes_copy: int
    bytes_source: int
    sha256_recorded: str
    sha256_copy: str
    sha256_source: str


@dataclass(frozen=True)
class ModelSizes:
    nbody: int
    ngeom: int
    nq: int
    nv: int
    nu: int
    nsite: int
    ncam: int
    timestep: float


@dataclass(frozen=True)
class KinematicsDifference:
    set_name: str
    bodies_compared: int
    max_position_difference: float  # m
    worst_body: str


@dataclass(frozen=True)
class ImageDifference:
    shape: tuple[int, int, int]
    mean_abs: float
    max_abs: int
    differing_pixel_fraction: float


@dataclass(frozen=True)
class PenTipOffset:
    sets: int
    mean_offset_pinch_frame: tuple[float, float, float]  # m
    max_deviation_from_config: float  # m, |offset - (0, 0, tip_offset)| over the sets
    max_frame_angle: float  # rad, rotation between the pen-tip and pinch site frames


@dataclass(frozen=True)
class GripperClosure:
    gripper_pen_ctrl: float  # fingers_actuator control
    ctrl_upper: float  # fingers_actuator upper control limit
    closure_command: float  # gripper_pen_ctrl / ctrl_upper, lookup command (1 = closed)
    pen_diameter: float  # m
    kinematic_pad_gap: float  # m, finger joints interpolated from the lookup at closure_command
    settle_times: tuple[float, ...]  # s
    settle_gap_right: tuple[float, ...]  # m
    settle_gap_left: tuple[float, ...]  # m
    driver_qpos_right: float  # rad, left_main_joint after settling
    driver_qpos_left: float  # rad


@dataclass(frozen=True)
class HomeHold:
    arm: str
    max_joint_error: float  # rad, max |q - q_home| over the six arm joints after settling
    pinch_displacement: float  # m, pinch site after settling against its kinematic home position
    pen_tip_displacement: float  # m; 0 on the arm without a pen


@dataclass(frozen=True)
class ArmReport:
    arm: str
    qpos_adr: tuple[int, ...]
    dof_adr: tuple[int, ...]
    actuator_ids: tuple[int, ...]
    gripper_actuator_id: int
    gripper_qpos_adr: int
    gripper_driver_joint: str  # joint driven by fingers_actuator, from the actuator transmission
    pinch_site_id: int
    pen_tip_site_id: int
    base_body_id: int
    wrist_1_body_id: int
    collision_geoms: int
    joint_range: tuple[tuple[float, float], ...]  # rad; (0, 0) for an unlimited joint
    actuator_ctrlrange: tuple[tuple[float, float], ...]
    actuator_kp: tuple[float, ...]


@dataclass(frozen=True)
class SceneReport:
    assets: list[AssetCheck]
    workcell_sizes: ModelSizes
    arm_scene_sizes: ModelSizes
    reference_sizes: ModelSizes
    reference_mujoco: str
    bodies_only_in_workcell: list[str]
    bodies_only_in_reference: list[str]
    kinematics: list[KinematicsDifference]
    cam_high: ImageDifference
    pen_tip: PenTipOffset
    gripper: GripperClosure
    hold: list[HomeHold]
    arms: list[ArmReport]


@dataclass(frozen=True)
class SettleRun:
    data: mujoco.MjData
    times: tuple[float, ...]
    gap_right: tuple[float, ...]
    gap_left: tuple[float, ...]


class SceneCheck:
    def __init__(self, layout: WorkcellLayout, pen: PenConfig, base_scene: Path, reference: Path, out: Path) -> None:
        self._layout = layout
        self._pen = pen
        self._factory = SceneFactory(layout, pen, base_scene)
        self._reference = np.load(reference)
        self._out = out

    def run(self) -> SceneReport:
        workcell = self._factory.workcell_scene()
        arm_scene = self._factory.arm_scene()
        ref = self._reference
        ref_sizes = dict(zip([str(n) for n in ref["model_size_names"]], [int(v) for v in ref["model_sizes"]]))
        workcell_names = [workcell.body(b).name for b in range(workcell.nbody)]
        settle = self._settled(arm_scene, self._set_index("teleop_home"))
        ref_names = [str(n) for n in ref["body_names"]]
        return SceneReport(
            assets=self.assets(),
            workcell_sizes=self.sizes(workcell),
            arm_scene_sizes=self.sizes(arm_scene.model),
            reference_sizes=ModelSizes(nbody=ref_sizes["nbody"], ngeom=ref_sizes["ngeom"], nq=ref_sizes["nq"],
                                       nv=ref_sizes["nv"], nu=ref_sizes["nu"], nsite=ref_sizes["nsite"],
                                       ncam=ref_sizes["ncam"], timestep=float(ref["timestep"])),
            reference_mujoco=str(ref["mujoco_version"]),
            bodies_only_in_workcell=sorted(set(workcell_names) - set(ref_names)),
            bodies_only_in_reference=sorted(set(ref_names) - set(workcell_names)),
            kinematics=self.kinematics(workcell),
            cam_high=self.cam_high(workcell, arm_scene, settle),
            pen_tip=self.pen_tip(arm_scene),
            gripper=self.gripper(arm_scene, settle),
            hold=[self.hold(arm_scene, "left", arm_scene.left, settle),
                  self.hold(arm_scene, "right", arm_scene.right, settle)],
            arms=[self.arm_report(arm_scene.model, "left", arm_scene.left),
                  self.arm_report(arm_scene.model, "right", arm_scene.right)],
        )

    @staticmethod
    def assets() -> list[AssetCheck]:
        rows = []
        for line in (REPOSITORY_ROOT / "assets" / "PROVENANCE.md").read_text().splitlines():
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            if len(cells) != 4 or not cells[2].isdigit():
                continue
            path, source, size, sha = cells
            copy, original = REPOSITORY_ROOT / path, UR3_CLOTH_SIM / source
            rows.append(AssetCheck(path=path, source=source, bytes_recorded=int(size),
                                   bytes_copy=copy.stat().st_size, bytes_source=original.stat().st_size,
                                   sha256_recorded=sha, sha256_copy=SceneCheck._sha256(copy),
                                   sha256_source=SceneCheck._sha256(original)))
        return rows

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def sizes(model: mujoco.MjModel) -> ModelSizes:
        return ModelSizes(nbody=model.nbody, ngeom=model.ngeom, nq=model.nq, nv=model.nv, nu=model.nu,
                          nsite=model.nsite, ncam=model.ncam, timestep=float(model.opt.timestep))

    def _set_joints(self, model: mujoco.MjModel, data: mujoco.MjData, set_index: int) -> None:
        data.qpos[:] = model.qpos0
        for name, value in zip(self._reference["joint_names"], self._reference["joint_values"][set_index]):
            data.qpos[model.joint(str(name)).qposadr[0]] = value

    def _set_index(self, name: str) -> int:
        return [str(n) for n in self._reference["set_names"]].index(name)

    def kinematics(self, model: mujoco.MjModel) -> list[KinematicsDifference]:
        ref_names = [str(n) for n in self._reference["body_names"]]
        common = [(model.body(n).id, r) for r, n in enumerate(ref_names)
                  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0]
        ids = np.array([c[0] for c in common])
        ref_rows = np.array([c[1] for c in common])
        data = mujoco.MjData(model)
        result = []
        for s, set_name in enumerate(self._reference["set_names"]):
            self._set_joints(model, data, s)
            mujoco.mj_kinematics(model, data)
            diff = np.linalg.norm(data.xpos[ids] - self._reference["body_xpos"][s][ref_rows], axis=1)
            worst = int(np.argmax(diff))
            result.append(KinematicsDifference(set_name=str(set_name), bodies_compared=len(ids),
                                               max_position_difference=float(diff[worst]),
                                               worst_body=ref_names[ref_rows[worst]]))
        return result

    def cam_high(self, workcell: mujoco.MjModel, arm_scene: ArmScene, settle: SettleRun) -> ImageDifference:
        width, height = self._layout.cam_high.resolution
        home = self._set_index("teleop_home")
        data = mujoco.MjData(workcell)
        self._set_joints(workcell, data, home)
        mujoco.mj_forward(workcell, data)
        with mujoco.Renderer(workcell, height=height, width=width) as renderer:
            renderer.update_scene(data, camera="cam_high")
            image = renderer.render().copy()
        reference = np.asarray(self._reference["cam_high_home"])
        diff = np.abs(image.astype(np.int16) - reference.astype(np.int16))
        Image.fromarray(image).save(self._out / "cam_high_home_workcell.png")
        Image.fromarray(np.clip(diff * DIFF_SCALE, 0, 255).astype(np.uint8)).save(self._out / "cam_high_home_diff.png")
        self._render_arm_scene(arm_scene, settle, width, height)
        return ImageDifference(shape=(int(image.shape[0]), int(image.shape[1]), int(image.shape[2])),
                               mean_abs=float(diff.mean()), max_abs=int(diff.max()),
                               differing_pixel_fraction=float(np.any(diff > 0, axis=2).mean()))

    def _render_arm_scene(self, scene: ArmScene, settle: SettleRun, width: int, height: int) -> None:
        """`cam_high` and a close-up of the pen, arm scene at home with the fingers settled at the pen closure."""
        model, data = scene.model, settle.data
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera="cam_high")
            Image.fromarray(renderer.render()).save(self._out / "cam_high_home_arm_scene.png")
            camera = mujoco.MjvCamera()
            camera.lookat[:] = data.site_xpos[scene.right.pinch_site_id]
            camera.distance = 0.35
            camera.azimuth = 135.0
            camera.elevation = -10.0
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(self._out / "pen_closeup.png")

    def pen_tip(self, scene: ArmScene) -> PenTipOffset:
        model, arm = scene.model, scene.right
        data = mujoco.MjData(model)
        offsets, angles = [], []
        for s in range(len(self._reference["set_names"])):
            self._set_joints(model, data, s)
            mujoco.mj_kinematics(model, data)
            pinch_rot = data.site_xmat[arm.pinch_site_id].reshape(3, 3)
            tip_rot = data.site_xmat[arm.pen_tip_site_id].reshape(3, 3)
            offsets.append(pinch_rot.T @ (data.site_xpos[arm.pen_tip_site_id] - data.site_xpos[arm.pinch_site_id]))
            relative = pinch_rot.T @ tip_rot
            sine = 0.5 * np.linalg.norm([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                                         relative[1, 0] - relative[0, 1]])
            angles.append(float(np.arctan2(sine, 0.5 * (np.trace(relative) - 1.0))))
        offset = np.array(offsets)
        mean = offset.mean(axis=0)
        expected = np.array([0.0, 0.0, self._pen.tip_offset])
        return PenTipOffset(sets=len(offsets), mean_offset_pinch_frame=(float(mean[0]), float(mean[1]), float(mean[2])),
                            max_deviation_from_config=float(np.linalg.norm(offset - expected, axis=1).max()),
                            max_frame_angle=float(max(angles)))

    @staticmethod
    def _pad_gap(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> float:
        pads = [model.geom(f"{arm}/gripper/{name}").id for name in PAD_GEOMS]
        return float(mujoco.mj_geomDistance(model, data, pads[0], pads[1], PAD_DISTANCE_MAX, np.zeros(6)))

    def _settled(self, scene: ArmScene, home: int) -> SettleRun:
        model = scene.model
        data = mujoco.MjData(model)
        self._set_joints(model, data, home)
        for arm in (scene.left, scene.right):
            data.ctrl[arm.actuator_ids] = data.qpos[arm.qpos_adr]
            data.ctrl[arm.gripper_actuator_id] = scene.gripper_pen_ctrl
        mujoco.mj_forward(model, data)
        steps = int(round(SETTLE_SECONDS / model.opt.timestep))
        sample = int(round(SETTLE_SAMPLE_SECONDS / model.opt.timestep))
        times, right, left = [], [], []
        for k in range(1, steps + 1):
            mujoco.mj_step(model, data)
            if k % sample == 0:
                times.append(k * model.opt.timestep)
                right.append(self._pad_gap(model, data, "right"))
                left.append(self._pad_gap(model, data, "left"))
        return SettleRun(data=data, times=tuple(times), gap_right=tuple(right), gap_left=tuple(left))

    def gripper(self, scene: ArmScene, run: SettleRun) -> GripperClosure:
        model = scene.model
        ctrl_upper = float(model.actuator_ctrlrange[scene.right.gripper_actuator_id, 1])
        command = scene.gripper_pen_ctrl / ctrl_upper
        lookup = np.load(self._layout.finger_lookup)
        data = mujoco.MjData(model)
        for f, name in enumerate(lookup["names"]):
            data.qpos[model.joint(f"{DRAWING_ARM}/gripper/{name}").qposadr[0]] = np.interp(
                command, lookup["command"], lookup["table"][:, f])
        mujoco.mj_kinematics(model, data)
        kinematic_gap = self._pad_gap(model, data, DRAWING_ARM)
        return GripperClosure(gripper_pen_ctrl=scene.gripper_pen_ctrl, ctrl_upper=ctrl_upper, closure_command=command,
                              pen_diameter=self._pen.diameter, kinematic_pad_gap=kinematic_gap,
                              settle_times=run.times, settle_gap_right=run.gap_right, settle_gap_left=run.gap_left,
                              driver_qpos_right=float(run.data.qpos[scene.right.gripper_qpos_adr]),
                              driver_qpos_left=float(run.data.qpos[scene.left.gripper_qpos_adr]))

    def hold(self, scene: ArmScene, arm: str, index: ArmIndex, run: SettleRun) -> HomeHold:
        model = scene.model
        data = mujoco.MjData(model)
        self._set_joints(model, data, self._set_index("teleop_home"))
        home_q = data.qpos[index.qpos_adr].copy()
        mujoco.mj_kinematics(model, data)
        pinch = np.linalg.norm(run.data.site_xpos[index.pinch_site_id] - data.site_xpos[index.pinch_site_id])
        tip = 0.0
        if index.pen_tip_site_id >= 0:
            tip = np.linalg.norm(run.data.site_xpos[index.pen_tip_site_id] - data.site_xpos[index.pen_tip_site_id])
        return HomeHold(arm=arm, max_joint_error=float(np.abs(run.data.qpos[index.qpos_adr] - home_q).max()),
                        pinch_displacement=float(pinch), pen_tip_displacement=float(tip))

    @staticmethod
    def arm_report(model: mujoco.MjModel, arm: str, index: ArmIndex) -> ArmReport:
        joints = [int(model.dof_jntid[d]) for d in index.dof_adr]
        return ArmReport(
            arm=arm, qpos_adr=tuple(int(v) for v in index.qpos_adr), dof_adr=tuple(int(v) for v in index.dof_adr),
            actuator_ids=tuple(int(v) for v in index.actuator_ids), gripper_actuator_id=index.gripper_actuator_id,
            gripper_qpos_adr=index.gripper_qpos_adr,
            gripper_driver_joint=model.joint(int(model.actuator_trnid[index.gripper_actuator_id, 0])).name,
            pinch_site_id=index.pinch_site_id, pen_tip_site_id=index.pen_tip_site_id,
            base_body_id=index.base_body_id, wrist_1_body_id=index.wrist_1_body_id,
            collision_geoms=len(index.geom_ids),
            joint_range=tuple((float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])) for j in joints),
            actuator_ctrlrange=tuple((float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1]))
                                     for a in index.actuator_ids),
            actuator_kp=tuple(float(model.actuator_gainprm[a, 0]) for a in index.actuator_ids),
        )


class ReportPrinter:
    def __init__(self, report: SceneReport) -> None:
        self._r = report

    def print(self) -> None:
        r = self._r
        same = sum(a.sha256_copy == a.sha256_recorded == a.sha256_source
                   and a.bytes_copy == a.bytes_recorded == a.bytes_source for a in r.assets)
        print(f"assets: {len(r.assets)} files, {same} with equal SHA-256 and size (copy, record, source), "
              f"{sum(a.bytes_copy for a in r.assets)} bytes")
        for a in r.assets:
            if not (a.sha256_copy == a.sha256_recorded == a.sha256_source):
                print(f"  differs: {a.path}")
        print("model sizes (nbody ngeom nq nv nu nsite ncam timestep):")
        for name, s in (("workcell", r.workcell_sizes), ("arm scene", r.arm_scene_sizes),
                        (f"reference (mujoco {r.reference_mujoco})", r.reference_sizes)):
            print(f"  {name}: {s.nbody} {s.ngeom} {s.nq} {s.nv} {s.nu} {s.nsite} {s.ncam} {s.timestep!r}")
        print(f"bodies only in workcell: {r.bodies_only_in_workcell}; only in reference: {r.bodies_only_in_reference}")
        random = [k for k in r.kinematics if k.set_name.startswith("random_")]
        for k in r.kinematics:
            if not k.set_name.startswith("random_"):
                print(f"FK {k.set_name}: {k.bodies_compared} bodies, max |dx| {k.max_position_difference:.3e} m "
                      f"({k.worst_body})")
        worst = max(random, key=lambda k: k.max_position_difference)
        print(f"FK {len(random)} random sets: max |dx| {worst.max_position_difference:.3e} m "
              f"({worst.set_name}, {worst.worst_body})")
        c = r.cam_high
        print(f"cam_high {c.shape}: mean |d| {c.mean_abs:.4f}, max |d| {c.max_abs}, "
              f"differing pixels {c.differing_pixel_fraction:.6f}")
        p = r.pen_tip
        print(f"pen tip in pinch frame over {p.sets} sets: mean {np.round(p.mean_offset_pinch_frame, 9).tolist()} m, "
              f"max deviation {p.max_deviation_from_config:.3e} m, max frame angle {p.max_frame_angle:.3e} rad")
        g = r.gripper
        print(f"gripper_pen_ctrl {g.gripper_pen_ctrl:.6f} (upper {g.ctrl_upper}, command {g.closure_command:.6f}); "
              f"pen diameter {g.pen_diameter}; kinematic pad gap {g.kinematic_pad_gap:.6f} m")
        for t, gr, gl in zip(g.settle_times, g.settle_gap_right, g.settle_gap_left):
            print(f"  t {t:.2f} s: pad gap right {gr:.6f} m, left {gl:.6f} m")
        print(f"  driver qpos after settling: right {g.driver_qpos_right:.6f}, left {g.driver_qpos_left:.6f} rad")
        for h in r.hold:
            print(f"hold at home after {g.settle_times[-1]:.1f} s, {h.arm}: max joint error "
                  f"{h.max_joint_error:.3e} rad, pinch displacement {h.pinch_displacement:.3e} m, "
                  f"pen tip displacement {h.pen_tip_displacement:.3e} m")
        for a in r.arms:
            print(f"{a.arm}: qpos {a.qpos_adr} dof {a.dof_adr} act {a.actuator_ids} gripper act "
                  f"{a.gripper_actuator_id} driver {a.gripper_driver_joint} qpos {a.gripper_qpos_adr}; pinch site "
                  f"{a.pinch_site_id}, pen tip site {a.pen_tip_site_id}, base body {a.base_body_id}, wrist_1 body "
                  f"{a.wrist_1_body_id}, {a.collision_geoms} collision geoms")
            print(f"  joint range {a.joint_range}")
            print(f"  ctrlrange {a.actuator_ctrlrange}; kp {a.actuator_kp}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, default=REPOSITORY_ROOT / "assets" / "workcell" / "real_20261103.json")
    parser.add_argument("--pen", type=Path, default=REPOSITORY_ROOT / "configs" / "pen.json")
    parser.add_argument("--base-scene", type=Path, default=REPOSITORY_ROOT / "scenes" / "drawing_base.xml")
    parser.add_argument("--reference", type=Path,
                        default=REPOSITORY_ROOT / "runs" / "burger" / "scene" / "reference" / "ur3_cloth_reference.npz")
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs" / "burger" / "scene")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check = SceneCheck(WorkcellLayout.load(args.layout), PenConfig.load(args.pen), args.base_scene, args.reference,
                       args.out)
    report = check.run()
    ReportPrinter(report).print()
    (args.out / "check_scene.json").write_text(json.dumps(asdict(report), indent=1))
    print(f"wrote {args.out / 'check_scene.json'}")


if __name__ == "__main__":
    main()
