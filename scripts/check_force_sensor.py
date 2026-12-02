"""Wrist force sensor (`ur3_draw/runtime/force_sensor.py`) on the arm: payload, identification and contact estimates.

Writes `<out>/force_sensor.json` and per-row arrays `<out>/<tool>_rows.npz`.

1. Static payload (the sensor's true wrench): at the hover pose above the canvas centre, tool vertical, the true
   force against the subtree weight of `tool0` (model mass x g) and the true torque against (subtree centre of mass -
   sensor origin) x weight.
2. Identification (`PayloadModel.fit`, configured sensor): `POSES` hover orientations (tool yaw offset, lean, lean
   azimuth), each held `SETTLE` rows, then `AVERAGE` readings averaged; fitted mass and centre of mass against the
   model's.
3. Lines per tool (configured sensor): for each depth of `PENCIL_DEPTHS` / `BRUSH_DEPTHS` (and for the brush with the
   tool vertical and leaned `BRUSH_LEAN` across the line) a line of `LINE` m along painter +x at the canvas centre:
   hover `HOVER` above its start (`SETTLE` rows, then a tare), down at `PLUNGE` per row to the depth, along at `STEP`
   per row, up at `PLUNGE` per row to the hover height. Per row, the paper's true normal force (`ToolContact`) against
   two estimates: the tared reading's world z (`tare`) and the reported wrench minus the identified payload's static
   wrench (`payload`); the true wrench's inertial part (true payload world z + weight) per row.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.drawing_rig import BRUSH, FORCE_SENSOR, PENCIL, DrawingRig, Workcell
from ur3_draw.runtime.force_sensor import FLANGE_BODY
from ur3_draw.runtime.payload_model import GRAVITY, PayloadModel
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT

CAM_SIZE: tuple[int, int] = (360, 640)
WRIST_SIZE: tuple[int, int] = (240, 424)
HOVER: float = 0.01  # m above the paper top
SETTLE: int = 10  # rows held before a tare or an identification average
AVERAGE: int = 20  # readings averaged per identification pose
PLUNGE: float = 0.001  # m per row, down and up
STEP: float = 0.002  # m per row along a line
LINE: float = 0.05  # m
PENCIL_DEPTHS: tuple[float, ...] = (0.000125, 0.00025, 0.0005, 0.001, 0.002)  # m: 0.5, 1, 2, 4, 8 N at 4,000 N/m
BRUSH_DEPTHS: tuple[float, ...] = (0.001, 0.002, 0.004, 0.008)  # m
BRUSH_LEAN: float = np.radians(10.0)  # rad, leaned towards painter +y (across the line)
POSES: tuple[tuple[float, float, float], ...] = (  # yaw offset, lean, lean azimuth (rad)
    (0.0, 0.0, 0.0), (0.5 * np.pi, 0.0, 0.0), (0.0, np.radians(10.0), 0.0), (0.0, np.radians(10.0), 0.5 * np.pi),
    (0.0, np.radians(10.0), np.pi), (0.0, np.radians(10.0), 1.5 * np.pi))


class ArmDriver:
    """The right arm through `PenIK` and `UR3DrawingEnv.step`, one painter target per row."""

    def __init__(self, rig: DrawingRig, cell: Workcell) -> None:
        self.rig = rig
        self.cell = cell
        self.q = np.zeros(6)

    def quat(self, yaw_offset: float, lean: float, azimuth: float) -> np.ndarray:
        yaw = self.cell.canvas.pen_yaw + yaw_offset
        if lean == 0.0:
            return PenIK.pen_down_quat(yaw)
        return ToolOrientation(yaw, lean, azimuth).quat()

    def world(self, painter: np.ndarray) -> np.ndarray:
        return self.cell.frame.to_world(np.asarray(painter, dtype=float)[None])[0]

    def reset(self, painter: np.ndarray, quat: np.ndarray) -> None:
        result = self.rig.ik.solve_from_seeds(self.world(painter), quat)
        self.q = result.q
        self.rig.env.reset(self.q)

    def step(self, painter: np.ndarray, quat: np.ndarray, leaned: bool) -> None:
        result = self.rig.ik.solve(self.world(painter), quat, self.q)
        self.q = result.q
        self.rig.env.step(self.q, leaned=leaned)


def build(tool: str) -> tuple[Workcell, DrawingRig]:
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH),
                    PencilConfig.load(REPOSITORY_ROOT / PENCIL))
    return cell, DrawingRig.build(cell, 10, cell.backend_config(CAM_SIZE, WRIST_SIZE), tool)


def static_payload(cell: Workcell, rig: DrawingRig, driver: ArmDriver) -> dict[str, float]:
    model, data = rig.scene.arm_scene.model, rig.env.data
    hover = np.array([*cell.canvas.canvas_map.ur3_centre_xy, cell.canvas.canvas_map.paper_top_z + HOVER])
    quat = driver.quat(0.0, 0.0, 0.0)
    driver.reset(hover, quat)
    for _ in range(SETTLE):
        driver.step(hover, quat, False)
    body = model.body(f"{DRAWING_ARM}/{FLANGE_BODY}").id
    mass = float(model.body_subtreemass[body])
    rotation, origin = rig.env.force_sensor.pose(data)
    truth = rig.env.force_sensor.truth()
    weight = mass * GRAVITY
    expected_torque = np.cross(data.subtree_com[body] - origin, weight)
    return {"subtree_mass_kg": mass,
            "force_error_N": float(np.linalg.norm(rotation @ truth.force - weight)),
            "torque_error_Nm": float(np.linalg.norm(rotation @ truth.torque - expected_torque)),
            "weight_N": float(-weight[2])}


def identify(cell: Workcell, rig: DrawingRig, driver: ArmDriver, hover: np.ndarray) -> tuple[PayloadModel, dict]:
    model, data = rig.scene.arm_scene.model, rig.env.data
    sensor = rig.env.force_sensor
    wrenches, rotations = [], []
    driver.reset(hover, driver.quat(*POSES[0]))
    for pose in POSES:
        quat = driver.quat(*pose)
        for _ in range(SETTLE):
            driver.step(hover, quat, pose[1] != 0.0)
        readings, rots = [], []
        for _ in range(AVERAGE):
            driver.step(hover, quat, pose[1] != 0.0)
            readings.append(sensor.reported().vector())
            rots.append(sensor.pose(data)[0])
        wrenches.append(np.mean(readings, axis=0))
        rotations.append(rots[-1])
    payload = PayloadModel.fit(np.array(wrenches), np.array(rotations))
    body = model.body(f"{DRAWING_ARM}/{FLANGE_BODY}").id
    rotation, origin = sensor.pose(data)
    com_model = rotation.T @ (data.subtree_com[body] - origin)
    return payload, {"mass_fit_kg": payload.mass, "mass_model_kg": float(model.body_subtreemass[body]),
                     "com_fit_mm": (payload.com * 1000).round(3).tolist(),
                     "com_model_mm": (com_model * 1000).round(3).tolist(),
                     "com_error_mm": float(np.linalg.norm(payload.com - com_model) * 1000)}


def lines(cell: Workcell, rig: DrawingRig, driver: ArmDriver, payload: PayloadModel, depths: tuple[float, ...],
          leans: tuple[float, ...]) -> dict[str, np.ndarray]:
    data = rig.env.data
    sensor = rig.env.force_sensor
    contact_model = rig.env.contact_model
    top = cell.canvas.canvas_map.paper_top_z
    centre = np.array(cell.canvas.canvas_map.ur3_centre_xy)
    start = centre - np.array([LINE / 2, 0.0])
    rows: dict[str, list] = {k: [] for k in ("depth", "lean", "phase", "true_fz", "tare_fz", "payload_fz",
                                             "inertia_z")}
    body = rig.scene.arm_scene.model.body(f"{DRAWING_ARM}/{FLANGE_BODY}").id
    mass = float(rig.scene.arm_scene.model.body_subtreemass[body])
    for lean in leans:
        quat = driver.quat(0.0, lean, 0.5 * np.pi)
        leaned = lean != 0.0
        for depth in depths:
            path = [np.array([*start, top + HOVER])] * SETTLE
            phase = [0] * SETTLE
            z = top + HOVER
            while z > top - depth + 1e-12:
                z = max(z - PLUNGE, top - depth)
                path.append(np.array([*start, z]))
                phase.append(1)
            for s in np.arange(STEP, LINE + 1e-12, STEP):
                path.append(np.array([start[0] + s, start[1], top - depth]))
                phase.append(2)
            while z < top + HOVER - 1e-12:
                z = min(z + PLUNGE, top + HOVER)
                path.append(np.array([start[0] + LINE, start[1], z]))
                phase.append(3)
            for k, (p, ph) in enumerate(zip(path, phase)):
                driver.step(p, quat, leaned)
                if k == SETTLE - 1:
                    sensor.tare()
                if k < SETTLE:
                    continue
                rotation, _ = sensor.pose(data)
                contact = contact_model.contact(data)
                truth = sensor.truth()
                payload_world = rotation @ truth.force - contact.force
                rows["depth"].append(depth)
                rows["lean"].append(lean)
                rows["phase"].append(ph)
                rows["true_fz"].append(contact.force[2])
                rows["tare_fz"].append((rotation @ sensor.reading().force)[2])
                rows["payload_fz"].append(payload.contact_force(sensor.reported().vector(), rotation)[2])
                rows["inertia_z"].append(payload_world[2] + mass * 9.81)
    return {k: np.array(v) for k, v in rows.items()}


def summarise(rows: dict[str, np.ndarray]) -> list[dict]:
    out = []
    for lean in np.unique(rows["lean"]):
        for depth in np.unique(rows["depth"]):
            sel = (rows["lean"] == lean) & (rows["depth"] == depth)
            pressed = sel & (rows["true_fz"] > 0)
            air = sel & (rows["true_fz"] == 0)
            entry = {"lean_deg": round(float(np.degrees(lean)), 1), "depth_mm": float(depth * 1000),
                     "true_fz_pressed_N": float(rows["true_fz"][pressed].mean()) if pressed.any() else 0.0}
            for name in ("tare", "payload"):
                err = rows[f"{name}_fz"] - rows["true_fz"]
                entry[f"{name}_err_pressed_mean_N"] = float(err[pressed].mean()) if pressed.any() else None
                entry[f"{name}_err_pressed_p95_N"] = float(np.percentile(np.abs(err[pressed]), 95)) \
                    if pressed.any() else None
                entry[f"{name}_err_air_p95_N"] = float(np.percentile(np.abs(err[air]), 95)) if air.any() else None
            entry["inertia_p95_N"] = float(np.percentile(np.abs(rows["inertia_z"][sel]), 95))
            entry["inertia_max_N"] = float(np.abs(rows["inertia_z"][sel]).max())
            out.append(entry)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    cell, rig = build("pencil")
    driver = ArmDriver(rig, cell)
    report["static_ideal"] = static_payload(cell, rig, driver)
    for tool in ("pencil", "brush"):
        cell, rig = build(tool)
        driver = ArmDriver(rig, cell)
        hover = np.array([*cell.canvas.canvas_map.ur3_centre_xy, cell.canvas.canvas_map.paper_top_z + HOVER])
        payload, ident = identify(cell, rig, driver, hover)
        if tool == "pencil":
            rows = lines(cell, rig, driver, payload, PENCIL_DEPTHS, (0.0,))
        else:
            rows = lines(cell, rig, driver, payload, BRUSH_DEPTHS, (0.0, BRUSH_LEAN))
        np.savez_compressed(args.out / f"{tool}_rows.npz", **rows)
        report[tool] = {"identification": ident, "lines": summarise(rows)}
    report["sensor"] = json.loads((REPOSITORY_ROOT / FORCE_SENSOR).read_text())
    (args.out / "force_sensor.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
