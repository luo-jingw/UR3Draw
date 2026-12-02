# Wrist Force Sensor

The drawing arm carries a simulated six-axis force/torque sensor between the flange (body `right/tool0`) and the
gripper. After every 20 Hz control step it reports the wrench the tool side exerts on the robot side, in the `tool0`
frame. The reported wrench has three parts:
- the payload's weight and inertia;
- the paper's force on the tool;
- the errors of a real sensor.

The ink models do not apply the paper's force to the arm: the arm's motion is the same as without the sensor, and only
the sensor reads the force.

Files:
- `ur3_draw/runtime/force_sensor.py` (`WristForceSensor`, `Wrench`);
- `ur3_draw/runtime/payload_model.py` (`PayloadModel`);
- `ur3_draw/runtime/tool_contact.py` (`ToolContact`, `ToolContactModel`, `ZeroContact`);
- `ur3_draw/runtime/pencil_contact.py`, `ur3_draw/runtime/brush_contact.py`;
- `ur3_draw/config/force_sensor_config.py`, `configs/force_sensor.json`;
- `ur3_draw/config/brush_contact_config.py`, `configs/brush_contact.json`;
- `scripts/check_force_sensor.py`.

## Model

Payload: the subtree of `tool0`, which holds the D405, the gripper and the tool. Its mass is M = 1.36 kg
(`body_subtreemass`); the pencil, pen and brush geoms are massless.

Each reading uses, from `mj_subtreeVel` after the step:
- the subtree's centre of mass c;
- its linear velocity v;
- its angular momentum L about c.

Over the step, a = (v − v_prev) / 0.05 s and dL = (L − L_prev) / 0.05 s; both are 0 on the first reading after a
reset. With g = (0, 0, −9.81) m/s² and sensor origin o:

| Part | Force (world) | Torque about o (world) |
|---|---|---|
| Payload | M g − M a | (c − o) × (M g − M a) − dL |
| Contact, paper force F_c at p | + F_c | + (p − o) × F_c |

Both rows are summed and rotated into the `tool0` frame. The step averages are what a sensor low-pass filtered at the
control rate reads.

MuJoCo's own `force` and `torque` sensors are not used. With the scene's `implicitfast` integrator, the acceleration
of `mj_forward` leaves out the implicit damping. A `force` sensor at `tool0` then reads a force proportional to the
arm's speed that the motion does not have. Example: 0.31 N while the tool moves straight down at 20 mm/s at constant
speed. In that motion:
- the subtree's centre of mass, differenced over control steps, has zero acceleration;
- `mj_forward`'s acceleration of the subtree centre of mass is 0.229 m/s², and 0.229 × 1.36 kg = 0.31 N.

Contact models (`ToolContactModel.contact(data)`). The depth is d = paper top − tip-site z; the force is zero while
d ≤ 0.

| Tool | Force (world z, up) | Point |
|---|---|---|
| Pencil (`PencilContact`) | `PencilConfig.force(d)`, the holder force `PencilInk` deposits with (4,000 N/m, up to `max_depth`), d from the pencil's real tip (`PencilInk.physical_tip`) | tip xy on the paper top |
| Brush (`BrushContact`) | `stiffness` × d, `configs/brush_contact.json` | belly centre of the dragged-contact state (`BrushInk.bristle_state().contact`), else the tip xy, on the paper top |
| Pen (`ZeroContact`) | 0: the ink-dot model has no force | — |

Pencil contact details:
- The depth is that of the pencil's real tip: the tip site itself when the controller knows the pencil's length
  (`PencilSetup.length_known`), the site moved up by the shortening otherwise.
- Station tops (tray, sharpening area) are not contacts.
- The paper top is the scene's (`Workcell.physical_paper_top`), which lies `paper_offset` above the one the
  controller assumes.

What the brush contact model leaves out:
- lateral drag;
- the loading/unloading hysteresis of bristles.

The brush stiffness, 203 N/m, is the loading stiffness of about 200 fine-art round brushes (diameter 1.1–25 mm) at
small deformation, perpendicular to the paper: "k_l ≃ 203 ± 114 N/m", nearly independent of length and diameter
(Taub et al., arXiv 2609.39410, 2026). Their unloading stiffness is 27 ± 15 N/m. No measurement of a Chinese
calligraphy brush was found. At the brush's `max_depth` of 14 mm the model gives 2.8 N.

Sensor errors (`ForceSensorConfig`):
- offset: per axis, drawn once per episode (`reset`), removed by a tare;
- bias: a random walk, N(0, drift × √0.05 s) per reading and axis;
- noise: white, per reading and axis.

Reading k of episode e draws from `np.random.default_rng([FORCE_SEED, e, k])`, with `FORCE_SEED` = 5
(`drawing_rig.py`). The episode number e counts the resets of the environment.

| Value | `configs/force_sensor.json` | Reference | Assumed |
|---|---|---|---|
| Noise Fx, Fy | 0.0092 N | Bota SensONE T5 noise-free resolution (NFR) Fxy 0.055 N | NFR as 6σ (Bota's convention), no averaging over the sensor's 3.8 kHz samples |
| Noise Fz | 0.0042 N | SensONE T5 NFR Fz 0.025 N | as above |
| Noise torque | 0.0002 N m | no torque NFR found | the value |
| Offset | 1.0 N, 0.05 N m | — | the magnitude: any offset is removed by a tare |
| Drift | 0.005 N/√s, 0.0002 N m/√s | Wacoh zero drift 0.4 N/°C (another make), about 1 °C over an hour | a random walk of that size |

The sensor has no thickness and no mass. A real SensONE adds about 0.24 kg and 35–38 mm between the flange and the
gripper, which would move the tool tip along the tool axis.

## Interfaces

```python
# ur3_draw/runtime/tool_contact.py
@dataclass(frozen=True)
class ToolContact:
    point: np.ndarray  # (3,) world m
    force: np.ndarray  # (3,) world N, the paper's force on the tool
    @staticmethod
    def none() -> "ToolContact": ...
class ToolContactModel(Protocol):
    def contact(self, data: mujoco.MjData) -> ToolContact: ...
class ZeroContact: ...  # the pen
# ur3_draw/runtime/pencil_contact.py, brush_contact.py
class PencilContact:
    def __init__(self, tip_site_id: int, paper_top: float, config: PencilConfig, ink: PencilInk) -> None: ...
class BrushContact:
    def __init__(self, tip_site_id: int, paper_top: float, ink: BrushInk, config: BrushContactConfig) -> None: ...

# ur3_draw/runtime/force_sensor.py
@dataclass(frozen=True)
class Wrench:
    force: np.ndarray  # (3,) N, sensor frame
    torque: np.ndarray  # (3,) N m about the sensor origin, sensor frame
    def vector(self) -> np.ndarray: ...  # (6,)
    @staticmethod
    def of(vector: np.ndarray) -> "Wrench": ...
class WristForceSensor:
    def __init__(self, model: mujoco.MjModel, arm: str, config: ForceSensorConfig, seed: int, period: float) -> None: ...
    mass: float  # kg, the payload below the sensor
    def reset(self, episode: int) -> None: ...
    def pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]: ...  # sensor-to-world rotation, origin
    def read(self, data: mujoco.MjData, contact: ToolContact) -> Wrench: ...  # the reported wrench
    def tare(self) -> None: ...  # the last reported wrench becomes the zero
    def reading(self) -> Wrench: ...  # reported minus the tare
    def reported(self) -> Wrench: ...
    def truth(self) -> Wrench: ...  # without errors: for measuring the sensor only

# ur3_draw/runtime/payload_model.py
@dataclass(frozen=True)
class PayloadModel:
    mass: float; com: np.ndarray; zero: np.ndarray  # kg, (3,) m sensor frame, (6,) the zero at the fit
    def static(self, rotation: np.ndarray) -> np.ndarray: ...  # (6,) static reading at a sensor rotation
    def contact_force(self, wrench: np.ndarray, rotation: np.ndarray) -> np.ndarray: ...  # (3,) world N
    @staticmethod
    def fit(wrenches: np.ndarray, rotations: np.ndarray) -> "PayloadModel": ...  # N >= 3 static readings
```

`UR3DrawingEnv(scene, renderer, ink, substeps, left_home, command_delay, sensor, contact)` owns the sensor:
- `reset` starts the sensor's episode and takes a first reading;
- every `step` takes one reading after the ink update;
- `force_sensor` is the sensor;
- `contact_model` is the contact model the sensor reads.

`DrawingRig` builds both: `configs/force_sensor.json`, and `DrawingRig.tool_contact` by the ink model's type.

`PayloadModel.fit` is least squares over static readings at different sensor rotations:
- the force rows give the mass and the force zero;
- the torque rows give the centre of mass and the torque zero.

`contact_force` is the reported wrench minus the static reading at the current rotation, rotated to world.

## Force loop

`ForceLoop` (`ur3_draw/runtime/force_loop.py`, `ForceLoopSettings`) closes the pencil's press depth on the sensor.
The episode runner applies it when `DrawingRig` is built with loop settings; `scripts/write_sketches.py
--force-loop on` does so by default.

The loop keeps one depth offset o (m, positive presses deeper) for all rows of an episode:
- Before a row: the IK target is the planned tool-tip target moved down by o.
- After the row's step, with the row's planned normal force F_p (N, from the planned press depth through the
  holder, `press_force`) and the planned tip height h above the assumed paper top:
  - F_p > 0: F_m is the world z of the tared reading, and o += `gain` × (F_p − F_m) / holder stiffness, clipped to
    ±`max_offset`;
  - F_p = 0, h ≥ `tare_height`, and the tool-tip site (forward kinematics of the joints) at least `tare_height`
    above the assumed paper top: the sensor is tared. The site's height decides, not only the plan's: the arm lags
    its rows, and right after a lift the plan is in the air while the pencil still presses.
- At the episode's start (`ForceLoop.reset`, after the environment's reset at the first row, which does not press)
  the sensor is tared. Without that tare the first strokes read the payload's weight (−11.8 N on still_life_012) as
  a missing force, and the offset ran to its 3 mm limit on the first stroke.
- Rows with F_p = 0 more than `tare_height` above the assumed paper top (hop apexes at 3 mm, transits, the station
  visits) keep their planned height: the stations stand on the table, not on the paper.

| Setting | Default |
|---|---|
| `gain` | 0.3 of the force error's depth per row |
| `max_offset` | 3 mm |
| `tare_height` | 3 mm |

- The offset carries over between strokes, so a paper higher than assumed, or a pencil shorter after a sharpening,
  is learned on the first rows that press.
- The recorded targets of the episode stay the planned ones.
- `ForceLoop.log` holds (F_p, F_m, o) per row.

What the controller does not know:
- `Workcell(..., paper_offset)`: the scene's paper is `paper_offset` thicker than the canvas the planners and IK
  assume. The scene, the ink models and the contact models use `physical_canvas` and `physical_paper_top`.
- `PencilSetup(..., length_known=False)`: after a sharpening or an exchange the tool-tip site stays at the
  configured length, and the real tip lies the shortening above it.
  - `PencilInk` deposits, meets the stations and records the depth at the real tip; `PencilContact` uses it too.
  - `write_sketches.py --length-known off` is the default.

## Measurements

Measured on 2026-12-01 with MuJoCo 3.17.0: `scripts/check_force_sensor.py --out runs/force_sensor/check_v2`
(`force_sensor.json`, `<tool>_rows.npz`).

Static payload at the hover pose above the canvas centre, tool vertical, true wrench: the force equals the subtree
weight 13.3416 N within 4e-10 N, the torque (c − o) × weight within 1e-10 N m.

Identification:
- Poses: six hover orientations: vertical at the canvas yaw and turned 90°, and leaned 10° towards four azimuths.
- Readings: each pose held 10 rows, then 20 readings averaged, with the configured errors.
- Result, pencil scene: mass 1.3633 kg against 1.3600; centre of mass (−0.07, −3.35, 97.88) mm against
  (−0.06, −3.29, 98.07) mm, 0.19 mm apart.
- The brush scene gives the same to 0.0001 kg.

Lines:
- Path: a 50 mm line along painter +x at the canvas centre. Hover 10 mm above its start (10 rows), tare, down 1 mm
  per row to the depth, along 2 mm per row (40 mm/s), up 1 mm per row.
- Estimates:
  - tare: the tared reading's world z;
  - payload: the reported wrench minus the identified payload's static wrench.
- Compared with the true normal force of the contact model, per row.
- Errors are estimate − truth.

| Tool | Depth (mm) | True force pressed (N) | Tare: mean / p95 \|error\| pressed (N) | Payload: mean / p95 \|error\| pressed (N) | p95 \|error\| in the air (N) |
|---|---|---|---|---|---|
| Pencil | 0.125 | 0.37 | −0.002 / 0.014 | −0.004 / 0.015 | 0.19 |
| Pencil | 0.25 | 0.83 | 0.003 / 0.020 | −0.012 / 0.034 | 0.18 |
| Pencil | 0.5 | 1.71 | 0.001 / 0.063 | −0.002 / 0.066 | 0.14 |
| Pencil | 1 | 3.42 | −0.021 / 0.149 | −0.025 / 0.153 | 0.12 |
| Pencil | 2 | 7.00 | −0.023 / 0.152 | −0.030 / 0.158 | 0.11 |
| Brush, vertical | 1 | 0.17 | −0.028 / 0.157 | −0.030 / 0.159 | 0.12 |
| Brush, vertical | 2 | 0.36 | −0.021 / 0.145 | −0.035 / 0.160 | 0.12 |
| Brush, vertical | 4 | 0.69 | −0.012 / 0.130 | −0.015 / 0.134 | 0.11 |
| Brush, vertical | 8 | 1.29 | −0.014 / 0.105 | −0.019 / 0.110 | 0.12 |
| Brush, leaned 10° across | 1 | 0.17 | −0.037 / 0.169 | −0.035 / 0.167 | 0.11 |
| Brush, leaned 10° across | 2 | 0.36 | −0.031 / 0.165 | −0.031 / 0.165 | 0.11 |
| Brush, leaned 10° across | 4 | 0.69 | −0.018 / 0.133 | −0.015 / 0.130 | 0.11 |
| Brush, leaned 10° across | 8 | 1.29 | −0.002 / 0.096 | −0.002 / 0.097 | 0.13 |

- The payload's inertia sets the error: the inertial part of the true wrench (world z) reaches 0.19 N while the
  tool goes down or up at 20 mm/s and starts or stops a line. Pencil rows by phase:

  | Phase | p95 \|tare error\| | p95 \|inertia\| |
  |---|---|---|
  | Down | 0.19 N | 0.18 N |
  | Along | 0.10 N | 0.11 N |
  | Up | 0.19 N | 0.19 N |

- The sensor's own noise, drift and offset after a tare are small beside the inertia: on the pencil's 0.125 mm line
  the pressed error is 0.014 N at p95.
- A shallow brush press (1 mm, 0.17 N) is within the inertial error of the same motion: the sensor does not tell a
  1 mm brush contact from the air while the arm moves.
