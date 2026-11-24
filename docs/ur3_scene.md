# UR3 Scene

The UR3 scene is the dual-UR3 workcell of `~/workspace/ur3_cloth_sim` rebuilt in this repository, plus a
pen held by the right arm. It is built from copied assets (`assets/`, `scenes/drawing_base.xml`) by the package
`ur3_draw.scene`. The workcell model equals the `ur3_cloth_sim` model built from the same layout: forward kinematics
and the `cam_high` image match exactly (Measurements).

## Assets

62 files (53,458,772 bytes) copied byte for byte from `ur3_cloth_sim`; `assets/PROVENANCE.md` lists each file's
source path, size and SHA-256 and the origin and licence of each directory.

| Directory | Files | Bytes | Content |
|---|---|---|---|
| `assets/ur3/` | 25 | 4,276,454 | `ur3_ag105.xml` (UR3 CB3 + AG-105 + D405 on `tool0`), 23 meshes, `LICENSE` |
| `assets/dh_ag105/` | 23 | 3,166,884 | `ag105.xml`, 20 meshes, `finger_lookup.npz`, `PROVENANCE.txt` |
| `assets/realsense_d435i/` | 12 | 46,008,112 | MuJoCo Menagerie D435i model (`d435i_8.obj` 30.9 MB, `d435i_4.obj` 11.4 MB) |
| `assets/workcell/` | 1 | 6,022 | `real_20261103.json` |
| `scenes/` | 1 | 1,300 | `drawing_base.xml` (copy of `scenes/pick_place.xml`) |

The relative layout of the source directories is kept, so the include `../dh_ag105/ag105.xml` and the mesh directories
of the copied MJCFs resolve without edits.

## Workcell layout

`assets/workcell/real_20261103.json`, workcell frame: x across the table away from the robot bases, y towards the
left arm, z up.

| Element | Values |
|---|---|
| Table | centre (0.205, −0.15), size 0.96 × 1.6 × 0.035 m, top z = 0.75 m: x −0.275 … 0.685, y −0.95 … 0.65 |
| Arm bases | left (−0.3, 0.36, 0.781), right (−0.3, −0.36, 0.781); yaw −π/2 (−1.5707963268) for both |
| Wrist-camera yaw | left 3.1415926536, right 0 rad (D405 bracket and camera turned about `tool0` z) |
| Mounting plates | 0.23 × 0.23 × 0.031 m under each base |
| `cam_high` | lens (0.706, −0.0535, 1.3297), look-at (−0.0194, −0.0462, 0.75), vertical FOV 42.57°, 640 × 360, post 0.025 m |
| Backdrop | centre (0.74, 0, 0.98), size 0.015 × 1.65 × 1.5 m |
| Teleoperation home | left (−1.658, −1.6174, −1.3916, −1.7034, 1.5708, 3.0544), right (1.658, −1.5242, 1.3916, −1.4382, −1.5708, 0.0872) rad |

`cam_high` looks towards −x, 38.6° below the horizontal; its image right axis is (0.010, 1.000, 0), so the right
(drawing) arm appears in the left half of the image. The layout's `reference_pose` is not part of `WorkcellLayout`;
`scripts/reference_render_ur3_cloth.py` reads it for the kinematics comparison.

## Scene composition

### Base scene

`scenes/drawing_base.xml`: timestep 1/600 s, `implicitfast` integrator, elliptic cones, impratio 10, gravity
(0, 0, −9.81), offscreen buffer 1280 × 720, headlight (diffuse 0.49, ambient 0.308), floor plane (contype 1,
conaffinity 3). It holds no other lights.

### Workcell (`WorkcellSpecBuilder`)

Added in this order, with the parameters of `ur3_cloth_sim/ur3_cloth/workcell_spec.py`:

1. Body `table` at (0.205, −0.15, 0.75): geom `table_top` (box, contype 1, conaffinity 3, friction 0.6, 0.005,
   0.0001) and four visual legs (0.045 m square, 0.08 m inset from the edges).
2. For left, then right: frame `<arm>_mount` at the base pose; the arm MJCF attached with prefix `<arm>/`, after
   turning geom `d405_bracket` and body `d405` by the wrist-camera yaw about `tool0` z; a visual mounting plate.
3. Frame `cam_high_mount` with the D435i body attached as `cam_high/d435i` (RGB lens 0.0325 m from the body origin
   at the camera position); camera `cam_high`; a visual post from the table top to the lens.
4. The visual backdrop box.

Collision geoms (37): `floor`, `table_top`, the D435i capsule of `cam_high/d435i` (contype 1, conaffinity 1), and
17 per arm (arm links, D405 case, gripper base, fingers and pads). Legs, plates, post, backdrop, the D435i visual
meshes and the pen are visual only.

### Arm model (`assets/ur3/ur3_ag105.xml`)

| Item | Value |
|---|---|
| Joints | `shoulder_pan`, `shoulder_lift`, `wrist_1`, `wrist_2`: range ±6.28319; `elbow`: ±3.1415; `wrist_3`: unlimited. Armature 0.1, damping 0.5 |
| Joint servos | `general` actuators, kp 1000 / kv 100 (shoulder, elbow), kp 300 / kv 30 (wrists); ctrlrange ±6.2831, elbow ±3.1415; joint actuator force range ±56 (shoulder), ±28 (elbow), ±12 N m (wrists); the drawing environment can delay their setpoints by whole control steps (`docs/ur3_generator.md` → Command delay) |
| Gravity compensation | arm bodies `base` … `tool0` and `d405`: `gravcomp` 1, applied through the actuators (`actuatorgravcomp`); gripper bodies: none |
| Gripper | AG-105: `fingers_actuator` on `left_main_joint`, kp 20, kv 1, ctrlrange 0 … 0.931244, force ±5; equalities couple `left_tip_joint` = −q, `right_main_joint` = −q, `right_tip_joint` = q |
| Pinch site | `gripper/pinch` at (3.0e-6, 0, 0.248459) m in `gripper/base_mount`, rotated 90° about z; z = approach axis, y = finger closing axis |
| Wrist camera | `wrist_cam` on body `d405` under `tool0`, vertical FOV 70.8807° |

At the teleoperation home the right pinch site is at (−0.0029, −0.2212, 0.8741) m with its z axis along world −z and
its y axis along world +y; the left pinch site mirrors it at y = +0.2212.

### Pen (`PenSpecBuilder`, `configs/pen.json`)

| Field | Value |
|---|---|
| `tip_offset` | 0.05 m beyond the pinch site along the pinch-site z axis |
| `diameter` | 0.012 m |
| `length` | 0.13 m back from the tip: the pen body ends 0.08 m behind the pinch site, between the finger arms (z = 0.168 m in `gripper/base_mount`) |
| `rgba` | (0.12, 0.3, 0.8, 1.0), blue against the black gripper and the dark table top |

The pen is added to the right arm only: geom `right/pen` (cylinder, contype 0, conaffinity 0, density 0, group 2)
and site `right/pen_tip` (group 5), both children of `right/gripper/base_mount`. The site has the pinch site's
orientation. At the teleoperation home the pen tip is at (−0.0029, −0.2212, 0.8241) m, 0.0741 m above the table
top.

### Gripper closure for the pen

`finger_lookup.npz` tabulates the four finger joints against a command c ∈ [0, 1] (0 = open, 1 = closed, 47
samples); the `fingers_actuator` control is c × 0.931244. The finger gap is the signed distance (`mj_geomDistance`)
between the pad collision geoms `gripper/left_tip_part_001` and `gripper/right_tip_part_024`, with the finger joints
set to the lookup row:

| c | 0 | 0.5 | 0.9 | 0.925355 | 1 |
|---|---|---|---|---|---|
| Pad gap (m) | 0.145 | 0.079112 | 0.016084 | 0.012000 | 0.000 |

`SceneFactory.arm_scene` interpolates c at the pen diameter and returns `gripper_pen_ctrl` = 0.925355 × 0.931244 =
0.861731.

## Interfaces

```python
# ur3_draw/config/pen_config.py
@dataclass(frozen=True)
class PenConfig:
    tip_offset: float; diameter: float; length: float; rgba: tuple[float, float, float, float]
    @staticmethod
    def load(path: Path) -> "PenConfig": ...   # keys must be exactly the four fields

# ur3_draw/scene/workcell_layout.py
REPOSITORY_ROOT: Path                          # paths in the layout JSON are relative to it
MountLayout(pos, yaw, wrist_camera_yaw)
TableLayout(centre_xy, size, top_z, rgba)
CameraLayout(lens, look_at, fovy_deg, resolution, post_size)
    def axes(self) -> tuple[np.ndarray, np.ndarray]: ...  # MuJoCo camera (right, up)
BackdropLayout(centre, size, rgba)
WorkcellLayout(arm_mjcf, finger_lookup, left, right, mount_plate, table, cam_high, backdrop, home_left, home_right)
    @staticmethod
    def load(path: Path) -> "WorkcellLayout": ...

# ur3_draw/scene/workcell_spec.py
class WorkcellSpecBuilder:
    def __init__(self, layout: WorkcellLayout) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...

# ur3_draw/scene/pen_spec.py
class PenSpecBuilder:
    def __init__(self, arm: str, pen: PenConfig) -> None: ...
    def apply(self, spec: mujoco.MjSpec) -> None: ...

# ur3_draw/scene/arm_index.py
ArmIndex(qpos_adr, dof_adr, actuator_ids, gripper_actuator_id, gripper_qpos_adr, pinch_site_id, pen_tip_site_id,
         base_body_id, wrist_1_body_id, geom_ids)
def build_arm_index(model: mujoco.MjModel, arm: str) -> ArmIndex: ...

# ur3_draw/scene/scene_factory.py
DRAWING_ARM = "right"
ArmScene(model, left, right, gripper_pen_ctrl)
class SceneFactory:
    def __init__(self, layout: WorkcellLayout, pen: PenConfig, base_scene: Path) -> None: ...
    def workcell_scene(self) -> mujoco.MjModel: ...   # base scene + workcell
    def arm_scene(self) -> ArmScene: ...              # base scene + workcell + pen on DRAWING_ARM
```

`ArmIndex.geom_ids` holds every geom with nonzero contype or conaffinity in the bodies under `<arm>/base`.
`ArmIndex.gripper_qpos_adr` is `<arm>/gripper/left_main_joint`, the joint driven by `fingers_actuator`.

## Model index of the arm scene

| | Left | Right |
|---|---|---|
| `qpos_adr` = `dof_adr` | 0 … 5 | 10 … 15 |
| Finger joints (qpos) | 6 … 9 | 16 … 19 |
| `actuator_ids` | 0 … 5 | 7 … 12 |
| `gripper_actuator_id` | 6 | 13 |
| `gripper_qpos_adr` | 6 | 16 |
| `pinch_site_id` | 2 | 5 |
| `pen_tip_site_id` | −1 | 6 |
| `base_body_id` | 2 | 17 |
| `wrist_1_body_id` | 6 | 21 |
| Collision geoms | 17 | 17 (ids 63, 66, 70, 74, 77, 80, 83, 86, 93, 94, 96, 99, 103, 104, 107, 111, 112) |

Other ids: geom `floor` 0, `table_top` 5, `right/pen` 90; cameras `cam_high` 0, `left/wrist_cam` 1,
`right/wrist_cam` 2.

## Measurements

Measured on 2026-11-19 with MuJoCo 3.17.0 in both environments (`.venv` of this repository and of `ur3_cloth_sim`),
EGL rendering on the RTX 5090. Raw output: `runs/burger/scene/` (`check_scene.json`, PNG renders) and
`runs/burger/scene/reference/`.

### Copied assets

All 62 files: size and SHA-256 of the copy equal the values in `assets/PROVENANCE.md` and those of the source file.

### Model sizes

| Model | nbody | ngeom | nq | nv | nu | nsite | ncam | timestep (s) |
|---|---|---|---|---|---|---|---|---|
| `ur3_cloth_sim` reference | 33 | 122 | 20 | 20 | 14 | 6 | 3 | 1/600 |
| `workcell_scene()` | 33 | 122 | 20 | 20 | 14 | 6 | 3 | 1/600 |
| `arm_scene()` | 33 | 123 | 20 | 20 | 14 | 7 | 3 | 1/600 |

### Forward kinematics against `ur3_cloth_sim`

Reference: `ur3_cloth_sim/scenes/pick_place.xml` + `ur3_cloth.workcell_spec.WorkcellSpecBuilder` on the source
layout. Joint sets: teleoperation home and `reference_pose` with open fingers; 20 random sets (numpy
`default_rng(0)`: arm joints uniform in [−π, π], gripper commands uniform in [0, 1] through the finger lookup). Both
models have the same 33 body names.

| Joint set | Bodies compared | Maximum body-position difference (m) |
|---|---|---|
| Teleoperation home | 33 | 0 |
| `reference_pose` | 33 | 0 |
| 20 random sets | 33 | 0 (every set) |

### `cam_high` at the teleoperation home

640 × 360 × 3, fingers open, `workcell_scene()` against the reference image: mean absolute difference 0, maximum 0,
fraction of differing pixels 0. Images: `runs/burger/scene/cam_high_home_workcell.png`,
`runs/burger/scene/reference/cam_high_home_reference.png`; the arm scene with the pen: `runs/burger/scene/cam_high_home_arm_scene.png`,
`runs/burger/scene/pen_closeup.png`.

### Pen-tip site

Over the 22 joint sets, the pen-tip position in the pinch frame is (5.0e-18, 2.1e-17, 0.05) m on average; the
largest deviation from (0, 0, 0.05) is 1.8e-16 m. The rotation between the pen-tip and pinch site frames is 0.

### Gripper closure and settling

`gripper_pen_ctrl` = 0.861731 (c = 0.925355); the pad gap with the finger joints from the lookup at c is 0.012000 m.
Arm scene at the teleoperation home, arm servos at home, both grippers at `gripper_pen_ctrl`, fingers starting open:

| t (s) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| Pad gap, right and left (m) | 0.071495 | 0.030100 | 0.017451 | 0.013661 | 0.012526 | 0.012187 | 0.012054 | 0.012043 |

After 1 s `left_main_joint` is at 0.861482 rad on both grippers (0.25 mrad short of the control) and the pad gap is
0.012043 m.

### Hold at the teleoperation home

After the same 1 s, with the joint servos targeting the home joints:

| Arm | Maximum joint error (rad) | Pinch-site displacement (m) | Pen-tip displacement (m) |
|---|---|---|---|
| Left | 3.916e-3 | 3.643e-3 | — |
| Right | 3.919e-3 | 3.648e-3 | 4.058e-3 |

The gripper bodies carry no gravity compensation, so their weight loads the joint servos.

## Reproduction

From the repository root:

```bash
MUJOCO_GL=egl ~/workspace/ur3_cloth_sim/.venv/bin/python -B scripts/reference_render_ur3_cloth.py
MUJOCO_GL=egl .venv/bin/python scripts/check_scene.py
```

The first command reads `ur3_cloth_sim` without writing to it (no bytecode; MuJoCo's log file goes to the working
directory) and writes `runs/burger/scene/reference/`. The second writes `runs/burger/scene/check_scene.json` and the renders; it
runs in about 1 s.
