"""Plan-residual policies written closed loop by the UR3 in MuJoCo, each observed as it was trained: the privileged
student from the simulator's bristle state and exact ink, the sensed student from the wrist force sensor and the
rendered wrist camera.

Usage: MUJOCO_GL=egl brush_learning_arm_policy.py --chars 月我光 --policy A.pt [B.pt ...] --out OUT.json

Per hanzi (Ma Shan Zheng, `PlannedGlyphBuilder`, 100 mm canvas, `configs/brush_dragged_lean.json`) the arm writes the
plan (no policy) and each policy on the scene's servos (`ArmBrushStepper`, anchor "actual": each action moves the
simulated pose, the meaning it has under ideal tracking). At each step:
- privileged (`GpuPlanObserver`): the arm's state vector (`ArmBrushStepper.state_vector`) and the canvas ink;
- sensed: the state of `SensedPlanObserver` from the sensors (the arm's state vector instead when the policy was
  trained with `sense_state` False). Entry 0 is the world z of the wrist sensor's tared
  reading (tared in the air after `SETTLE` rows held at the first row); entries 1-5 are 0; the depth and lean come
  from the simulated pose. The patches are `WristView.read` of the `right/wrist_cam` render (720 x 1280) on the
  context and fovea cells, with the glyph target cropped as `GpuPlanObserver` crops it and the validity (the exact ink
  patches instead when the policy was trained with `sense_camera` False).
The policy's action (absolute 6-axis step) goes to `ArmBrushStepper.step`. Scored: whole-glyph IoU of the arm's
paper ink against the target, and the per-stroke IoU (`StrokeInk`) of the achieved poses. Also the policies' IoU in
the GPU rollout with ideal tracking (`GpuPlanRollout`, their own observation).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.arm_stepper import ArmBrushStepper
from ur3_draw.brush_learning.fovea_policy import FoveaActor
from ur3_draw.brush_learning.gpu_plan_observation import FOVEA_PX, GpuPlanObserver
from ur3_draw.brush_learning.gpu_plan_rollout import GpuPlanRollout
from ur3_draw.brush_learning.observer_choice import PRIVILEGED, ObserverChoice
from ur3_draw.brush_learning.patch_window import PATCH_PX, PATCH_PX_PER_MM
from ur3_draw.brush_learning.plan_follower import plan_base_action
from ur3_draw.brush_learning.plan_scale_trainer import GlyphTensors
from ur3_draw.brush_learning.planned_glyph import PlannedGlyphBuilder, PlannerSettings
from ur3_draw.brush_learning.sensed_observation import FORCE, FOVEA_PX_PER_MM, HIDDEN, cell_grid
from ur3_draw.brush_learning.stroke_score import MIN_STROKE_PX, StrokeInk, stroke_targets
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell
from ur3_draw.runtime.wrist_geometry import WristGeometry
from ur3_draw.runtime.wrist_view import WRIST_CAMERA, WristCalibration, WristView
from ur3_draw.scene.scene_factory import DRAWING_ARM
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
CANVAS_MM: float = 100.0
SIZE: tuple[int, int] = (720, 1280)
SETTLE: int = 10  # rows held at the first row before the tare


class ArmWriter:
    def __init__(self, device: torch.device) -> None:
        self.brush = BrushConfig.load(REPO / BRUSH)
        self.cell = Workcell(REPO, self.brush)
        self.rig = DrawingRig.build(self.cell, 1, self.cell.backend_config((64, 64), SIZE), "brush")
        self.arm = ArmBrushStepper(self.rig, self.cell, CANVAS_MM, "actual")
        self.geometry = WristGeometry.load(REPO / "configs/wrist_geometry.npz")
        calibration = WristCalibration(**json.loads((REPO / "configs/wrist_view.json").read_text()))
        self.view = WristView(self.rig.scene.arm_scene.model, DRAWING_ARM, SIZE, self.cell.paper_top, calibration,
                              self.geometry.self_mask)
        self.device = device
        self.camera = f"{DRAWING_ARM}/{WRIST_CAMERA}"

    def sensed(self, obs: GpuPlanObserver, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """State (1, 9), context (1, 3, P, P), fovea (1, 3, F, F) from the sensor and the wrist render."""
        env, data = self.rig.env, self.rig.env.data
        state = torch.zeros(1, 9, dtype=torch.float64, device=self.device)
        rotation, _ = env.force_sensor.pose(data)
        state[0, FORCE] = float((rotation @ env.force_sensor.reading().force)[2])
        state[0, HIDDEN] = 0.0
        state[0, 6] = pose[0, 2].clamp(-5.0, self.arm.max_depth_mm)
        state[0, 7:9] = pose[0, 4:6]
        image = self.rig.renderer.render(data, self.camera)
        targets = obs.patches(torch.zeros(1, *obs.targets_full.shape[1:], device=self.device), pose)
        out = []
        for (n, res), target in zip(((PATCH_PX, PATCH_PX_PER_MM), (FOVEA_PX, FOVEA_PX_PER_MM)), targets):
            cells = cell_grid(pose, n, res)[0].cpu().numpy()
            patch = self.view.read(image, data, self.arm.world_xy(cells))
            out.append(torch.stack([torch.as_tensor(patch.ink, dtype=torch.float32, device=self.device),
                                    target[0, 1],
                                    torch.as_tensor(patch.valid, dtype=torch.float32, device=self.device)])[None])
        return state, out[0], out[1]

    def write(self, rows: np.ndarray, target: np.ndarray, actor: FoveaActor | None,
              choice: ObserverChoice | None) -> tuple[np.ndarray, np.ndarray]:
        """The achieved poses (T, 6) and the arm's canvas ink (H, W) bool."""
        dev = self.device
        arm = self.arm
        rows_t = torch.as_tensor(rows, device=dev)[None]
        lengths = torch.tensor([len(rows)], device=dev)
        obs = GpuPlanObserver(int(round(CANVAS_MM * arm.px_per_mm)), arm.px_per_mm, arm.max_depth_mm, dev)
        obs.set_targets(torch.as_tensor(target, device=dev)[None])
        arm.reset(rows[0])
        for _ in range(SETTLE):
            arm.goto(rows[0])
        self.rig.env.force_sensor.tare()
        previous = torch.zeros(1, 6, dtype=torch.float64, device=dev)
        achieved = [arm.pose()]
        for t in range(len(rows) - 1):
            pose = torch.as_tensor(arm.pose(), device=dev)[None]
            privileged = choice is None or choice.name == PRIVILEGED
            sense_state = not privileged and choice.sensed.sense_state
            sense_camera = not privileged and choice.sensed.sense_camera
            state = torch.as_tensor(arm.state_vector(), device=dev)[None]
            context, fovea = obs.patches(torch.as_tensor(arm.mask() > 0, dtype=torch.float32, device=dev)[None],
                                         pose)
            if sense_state or sense_camera:
                sensed_state, sensed_context, sensed_fovea = self.sensed(obs, pose)
                state = sensed_state if sense_state else state
                context, fovea = (sensed_context, sensed_fovea) if sense_camera else (context, fovea)
            vector = obs.vector(state, previous, rows_t, lengths, t, pose)
            with torch.no_grad():
                action = plan_base_action(vector) if actor is None else actor(vector, context, fovea)
            action = action.to(torch.float64)
            arm.step(action[0].cpu().numpy())
            previous = action
            achieved.append(arm.pose())
        return np.array(achieved), arm.mask() > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chars", required=True)
    parser.add_argument("--policy", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dev = torch.device("cuda")
    writer = ArmWriter(dev)
    builder = PlannedGlyphBuilder(REPO, writer.brush, PlannerSettings(), CANVAS_MM, 70.0, 15.0)
    sources = GlyphSourceSet(REPO / "data/glyph_sources", ["ma_shan_zheng"], None)
    ink = StrokeInk(writer.brush, CANVAS_MM)
    policies: list[tuple[str, FoveaActor | None, ObserverChoice | None]] = [("plan", None, None)]
    for path in args.policy:
        saved = torch.load(path, map_location=dev)
        choice = ObserverChoice.of_saved(saved)
        actor = FoveaActor(saved["vector_dim"], saved["width"], choice.channels).to(dev).eval()
        actor.load_state_dict(saved["policy"])
        policies.append((str(path), actor, choice))
    result: dict = {"chars": {}}
    for char in dict.fromkeys(args.chars):
        src = sources.glyph("ma_shan_zheng", char)
        glyph = builder.build(src)
        targets = stroke_targets(src, builder.tasks)
        entry = {}
        for name, actor, choice in policies:
            achieved, mask = writer.write(glyph.rows, glyph.target, actor, choice)
            k = ink.stroke_counts(achieved, glyph.stroke_index, targets)
            big = k[:, 0] >= MIN_STROKE_PX
            gt = GlyphTensors.of([glyph], dev)
            if actor is None:
                ideal = None
            else:
                rec = GpuPlanRollout(writer.brush, CANVAS_MM, dev, choice.factory(REPO)).run(
                    actor, gt.rows, gt.lengths, gt.targets)
                ideal = float(rec.iou[0])
            entry[name] = {"arm_whole": iou(mask, glyph.target.astype(bool)),
                           "arm_per_stroke": float(np.mean(k[big, 1] / np.maximum(k[big, 2], 1))),
                           "ideal_whole": ideal}
            print(char, name.split("/")[-2] if "/" in name else name, json.dumps(entry[name]), flush=True)
        result["chars"][char] = entry
    names = [p[0] for p in policies]
    result["mean"] = {n: {k: float(np.mean([result["chars"][c][n][k] for c in result["chars"]
                                             if result["chars"][c][n][k] is not None]))
                          for k in ("arm_whole", "arm_per_stroke")} for n in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result["mean"], indent=1))


if __name__ == "__main__":
    main()
