# Engine Comparison for Brush Writing

Measured comparison of simulation engines on one bristle-tuft scenario, the fit of the kinematic footprint model to
the most stable physical tuft, and the resulting engine choice. Code: `experiments/engine_compare/`; environments:
`scripts/setup_engine_envs.sh`; raw output: `runs/phase3_engines/`. Measured on 2026-11-20 on the host of
`PROJECT.md` (RTX 5090, 32 CPU threads shared with other users and other jobs; per-process step rates were taken
with 4 benchmark processes running at once).

## Scenario

Defined once in `experiments/engine_compare/scenario.py` (numpy only, imported by every engine environment).

| Item | Value |
|---|---|
| Tuft | 25 mm axial length; 36 bristles in rings of 6, 12, 18 at ferrule radii 1.2, 2.4, 3.6 mm (8 mm ferrule diameter with the capsule radius); each bristle runs straight from the ferrule towards the axis, ending at 0.15 × its ferrule radius (converging tuft) |
| Bristle | 10 capsule segments of 2.50–2.52 mm, radius 0.4 mm, 2 mg each; ball joint per segment, bending stiffness 3e-3 N m/rad, armature 1e-7 kg m², damping 2√(k a) = 3.46e-5 N m s/rad |
| Paper | rigid plane z = 0, friction 0.3; bristles collide with the plane only (no bristle–bristle contact) |
| Handle | three slide joints; before every step the joint positions and velocities are written from the path (kinematic drive with velocity) |
| Press depth d | plane minus the handle-axis rest-tip height (ferrule at z = 25 mm − d) |
| Path | start 2 mm above, press at 4 cm/s, dwell 0.2 s, drag at 4 cm/s, dwell 0.1 s |
| Cases | `full`: d ∈ {0, 2, …, 14} mm × 8 headings (0°, 45°, …, 315°) of a 30 mm line, plus a 15 mm + 15 mm left turn of 90° per depth (72 cases); `reduced`: d ∈ {2, 6, 10, 14} × headings {0°, 90°, 225°} + 4 turns; `sensitivity`: d ∈ {4, 10}, heading 0°, line and turn |
| Sampling | every 5 ms: handle position, bristle nodes (segment ends), engine-reported bristle–plane contacts with signed distance (`trace_record.py`) |

A mocap handle (MuJoCo) moves without velocity, so contact friction never acts against the drag: in a smoke run the
contact centroid followed the handle with 0.00 mm offset during a 30 mm drag. All engines therefore drive the handle
through joints with written velocities.

### Footprint metrics (`footprint_metrics.py`, `ink_raster.py`)

Footprint of a frame = engine-reported contact points; hull = their convex hull. With the drag direction m and the
handle axis c: width = extent across m; lead = max (p − c)·m; tail = max −(p − c)·m; bristle direction = unit vector
from c to the hull's area centroid. Line metrics are means over travel 15–30 mm; swept width is the median ink
extent across the stroke (travel 10–25 mm) of the union of frame hulls rasterised at 0.1 mm. Turn metrics: angle
between the bristle direction and the new trailing direction at 2, 5, 10 mm after the corner, and the travel after
which it stays below 20° ("settle").

On the kinematic model's own traces the analysis returns width = d, lead = 0.5 d and tail = 1.1 d exactly
(k_radius 0.5, k_tail 0.6), and the fit recovers k_radius 0.5000, k_tail 0.6000, turn_length 3.98 mm (grid step
26 %); the swept-raster IoU of identical models is 0.983 on average (minimum 0.911), which is the floor of that metric.

## Engines and environments

| Engine | Version | Environment | Install (warm uv cache) | Size | License | Hands-on |
|---|---|---|---|---|---|---|
| MuJoCo | 3.17.0 | project `.venv` (Python 3.12) | — | 570 MB (whole project venv) | Apache-2.0 | yes |
| Kinematic footprint | — | project `.venv` | — | — | — | yes (baseline, no bristle physics) |
| Genesis | 1.4.7 (quadrants 1.4.0, torch 2.9.1+cu128) | `third_party/engines/genesis/.venv` (Python 3.12) | 17 s | 9.01 GB | Apache-2.0 (dist-info license file) | partly: tuft built and stepped in probes; no complete case |
| PyBullet | 3.2.7 (API 202010061) | `third_party/engines/pybullet/.venv` (Python 3.11: no wheel for 3.12) | 3 s | 0.35 GB | zlib | yes (dry chains, `reduced` cases) |
| MuJoCo Warp / Newton | mujoco-warp 3.17.0, newton 1.8.0, warp-lang 1.19.0, mujoco 3.17.0 | `third_party/engines/newton/.venv` (Python 3.12) | 3 s | 0.58 GB | Apache-2.0 | MuJoCo Warp: yes (dry and wet chains, `reduced` cases, batched worlds); Newton's own solvers: API inspection |
| SAPIEN / ManiSkill | SAPIEN 3.0.3, ManiSkill 3.0.1 | BURGER's `.venv-maniskill` | — | 7.84 GB | MIT / Apache-2.0 | documentation and API inspection |
| Isaac Sim / Isaac Lab | Isaac Sim 6.0 requirements page; Isaac Lab 3.0 | — | — | — | — | documentation only |

Install times are with the wheels already in the uv cache; cold downloads were not timed. Genesis 1.4.7 warns that
torch below 2.8 is unsupported, so its environment uses torch 2.9.1+cu128 (CUDA 12.8 build for sm_120). The Genesis
environment pulls mujoco 4.0.1 as a dependency of its MJCF parser.

## Bristle models

| Variant | Engine | Bodies / DOF | Elastic model | Contact |
|---|---|---|---|---|
| dry chains | MuJoCo | 362 bodies, nv 1083 | ball-joint springs (`stiffness`) | capsule–plane, elliptic cones, solref 2 Δt, solimp (0.99, 0.999, 0.5 mm) |
| wet chains, cohesion 3 or 30 N/m | MuJoCo | as dry + 990 spatial tendons | ball-joint springs + tendon springs (rest length at the rest shape) between ring neighbours, the two nearest inner-ring bristles and the inner-ring diameters, at every node level | as dry |
| cable, cohesion 3 N/m | MuJoCo | as wet + 36 `mujoco.elasticity.cable` plugin instances | cable plugin, E = 3.75e8 Pa on the 0.4 mm capsule radius (EI equal to the ball variant), shear modulus E / 2.6 | as dry |
| flex | MuJoCo | tetrahedral flex: 11 sections × 19 vertices (209 vertices, 720 tetrahedra, nv 573), ferrule section pinned | linear elasticity E 5e4 Pa, ν 0.3, total mass 0.3 kg, gravity off; integrator `discrete`, solver CG, 200 iterations | vertex spheres (0.4 mm)–plane |
| flex, quasi-static (`flex_qs`) | MuJoCo | 11 sections × 37 vertices (407 vertices, 1620 tetrahedra, nv 1113) | as flex, total mass 0.019 kg, Δt 0.125 ms (wave speed 1.3 m/s, 33 × the drag speed) | as flex |
| dry chains | Genesis | the MuJoCo MJCF through `gs.morphs.MJCF`: 362 links, 1083 DOF, 361 collision geoms | MJCF ball joints become spherical joints with stiffness 0.003, damping 3.4641e-05, armature 1e-07 on all three DOF (solver getters) | collider of the rigid solver; elliptic cones only with `friction_cone=elliptic`; Genesis defaults are impratio 100 and Signorini resolution, `enable_mujoco_compatibility=True` gives impratio 1 and convex resolution; no sites, nodes from link poses |
| dry chains | PyBullet | 36 multibodies (one per bristle: 3 prismatic handle joints + 10 spherical joints); `createMultiBody` keeps at most 127 links | spring and damping torques applied from Python every step; segment inertia 1e-7 kg m² in place of armature | Bullet contact, friction combined by product (plane 1.0 × bristle 0.3); handle driven by `resetJointState` with position and velocity |
| dry and wet chains | MuJoCo Warp | the MuJoCo MJCF (`put_model`) | as MuJoCo; CG solver (Newton solver: 20 steps/s at nv 1083), tolerance raised to 1e-6 by Warp; the cable variant fails (`NotImplementedError: Body plugins not supported`) | as MuJoCo |

The flex tuft is a tapered solid: section radius r(s) = 1 mm + 3 mm (1 − s^1.5), s = 0 at the ferrule and 1 at the
tip. Its mass is scaled up from the real 0.3 g so that 1 ms or 0.125 ms steps converge, and gravity is off.

## Throughput

Per-process rates are step-call wall time inside each benchmark process; "pool" is the whole case set in a pool of
4 processes (`run.json` wall time).

| Engine / variant | Device | Δt (ms) | Steps/s per process | Real-time factor | Pool of 4: steps/s, RTF | GPU MiB |
|---|---|---|---|---|---|---|
| kinematic footprint | CPU | 1 | 25,867 updates/s | 25.9 | — | 0 |
| MuJoCo dry chains | CPU | 1 | 1,284 | 1.28 | 4,716, 4.72 | 0 |
| MuJoCo wet chains c3 | CPU | 1 | 356 | 0.36 | 1,360, 1.36 | 0 |
| MuJoCo wet chains c30 | CPU | 1 | 323 | 0.32 | 1,228, 1.23 | 0 |
| MuJoCo cable c3 | CPU | 1 | 353 | 0.35 | 1,360, 1.36 | 0 |
| MuJoCo flex (209 vertices) | CPU | 1 | 2,684 | 2.68 | 9,608, 9.61 | 0 |
| MuJoCo flex_qs (407 vertices) | CPU | 0.125 | 1,372 | 0.17 | 5,277, 0.66 | 0 |
| MuJoCo Warp dry chains, 1 world | GPU | 1 | 328 (16 cases: 189–330, median 302) | 0.33 | — | 682 |
| MuJoCo Warp dry chains, 64 worlds | GPU | 1 | 206 per world, 13,195 world-steps/s | 13.2 (all worlds) | — | 778 |
| MuJoCo Warp dry chains, 256 worlds | GPU | 1 | 118 per world, 30,239 world-steps/s | 30.2 (all worlds) | — | 1,034 |
| MuJoCo Warp wet chains c30, 1 / 64 worlds | GPU | 1 | 47.9 / 14.9 per world (953 world-steps/s) | 0.05 / 0.95 | — | 688 (1 world) |
| PyBullet dry chains | CPU | 1 | 88 (`stepSimulation` alone 79–111, median 86; with the Python springs 58–84) | 0.09 | 16 cases in 159 s with 2 processes | 0 |
| Genesis dry chains, defaults | CPU | 1 | 3.2 free air, 0.8 in contact (build 30.3 s cold, 4.6 s warm) | ≤ 0.0035 | — | 0 |
| Genesis dry chains, MuJoCo compatibility | CPU | 1 | 3.5 free air, 2.7–2.8 with 36 contacts (build 3.4–3.8 s) | ≤ 0.0035 | 2 runs of 1,350 steps did not finish in 1,000 s | 0 |
| Genesis dry chains, one entity per bristle | CPU | 1 | 0.3 free air; broad phase overflows its 1,200-pair limit (overlapping converging tips) | — | — | 0 |
| Genesis dry chains, defaults (Newton solver) | GPU | 1 | 0.9 free air, 0.5 → 0.2 in contact (build 98 s cold); Genesis warns that a contact island wider than 448 DOF takes seconds per step | — | — | 2,668 at 1 environment (`QD_DEVICE_MEMORY_GB=0.25` did not lower it) |

## Stability and sensitivity

Maximum penetration is the largest negative contact distance over all cases; MuJoCo resets a run whose
accelerations become invalid (bad qacc), counted as resets. No MuJoCo run produced a non-finite state.

| Variant (MuJoCo: full case set) | Max penetration (mm) | Resets | Width spread across headings at d = 10 mm (mm) |
|---|---|---|---|
| dry chains | 2.17 | 0 | 33.1–33.6 |
| wet chains c3 | 2.20 | 0 | 13.9–17.5 |
| wet chains c30 | 2.71 | 0 | 0.3–0.5 |
| flex | 0.60 | 0 | 3.0–3.2 |
| flex_qs | 1.29 | 0 | 3.5–3.9 |
| cable c3 (reduced) | 2.16 | 0 | 0.2–0.4 |
| MuJoCo Warp dry chains (reduced) | 2.17 | — | 33.1–33.6 |
| PyBullet dry chains (reduced) | 1.00 | — | 18.1–20.8 |
| Genesis dry chains (110-step probe at d = 10 mm, MuJoCo compatibility) | 1.06 | — | — |

The chain penetration peaks during the vertical press, when all 36 tips meet the plane on the axis and push along
their nearly straight chains (1.36 mm at 35 ms after touchdown in the dry and wet runs at d = 10 mm); it falls to
0.03–0.5 mm during the drag.

Sensitivity grid (`run_mujoco_grid.sh`, `sensitivity` cases): timestep × stiffness scale (bending, and cohesion for
wet), and friction. Width / lead / tail in mm at d = 4 and 10 mm.

| Variant | Δt (ms) | k × | μ | Max pen. (mm) | Resets | d = 4: width / lead / tail | d = 10: width / lead / tail |
|---|---|---|---|---|---|---|---|
| dry | 0.5 | 0.33 | 0.3 | 0.82 | 0 | 3.7 / −10.3 / 15.2 | 9.6 / −15.4 / 21.2 |
| dry | 0.5 | 1 | 0.3 | 1.05 | 0 | 4.0 / −10.2 / 16.2 | 10.7 / −15.4 / 21.3 |
| dry | 0.5 | 3 | 0.3 | 1.80 | 0 | 22.1 / 7.0 / 15.1 | 34.6 / 19.0 / 20.4 |
| dry | 1 | 0.33 | 0.3 | 1.81 | 0 | 3.0 / −10.2 / 16.2 | 10.2 / −15.5 / 21.3 |
| dry | 1 | 1 | 0.3 | 2.17 | 0 | 22.8 / 9.0 / 14.1 | 33.1 / 17.0 / 17.3 |
| dry | 1 | 3 | 0.3 | 2.89 | 0 | 22.3 / 9.4 / 13.6 | 33.4 / 16.9 / 17.2 |
| dry | 2 | 0.33 | 0.3 | 2.98 | 0 | 22.7 / 9.0 / 14.1 | 33.0 / 16.9 / 17.4 |
| dry | 2 | 1 | 0.3 | 3.95 | 0 | 22.3 / 9.0 / 13.8 | 32.9 / 16.8 / 17.2 |
| dry | 2 | 3 | 0.3 | 6.68 | 0 | 4.1 / −9.3 / 15.3 | 32.8 / 16.4 / 16.7 |
| dry | 1 | 1 | 0.15 | 2.16 | 0 | 22.8 / 11.7 / 11.9 | 32.8 / 17.0 / 17.3 |
| dry | 1 | 1 | 0.5 | 2.17 | 0 | 2.1 / −10.1 / 16.2 | 13.5 / −15.5 / 20.7 |
| wet c3 | 0.5 | 0.33 | 0.3 | 0.90 | 0 | 1.3 / −10.3 / 15.9 | 1.4 / −15.6 / 21.2 |
| wet c3 | 0.5 | 1 | 0.3 | 1.15 | 0 | 1.2 / −10.3 / 16.0 | 1.6 / −15.4 / 21.1 |
| wet c3 | 0.5 | 3 | 0.3 | 1.67 | 0 | 10.7 / −5.6 / 13.7 | 14.5 / −6.9 / 18.8 |
| wet c3 | 1 | 0.33 | 0.3 | 2.11 | 0 | 1.2 / −10.3 / 16.0 | 1.5 / −15.5 / 21.1 |
| wet c3 | 1 | 1 | 0.3 | 2.20 | 0 | 9.3 / −6.9 / 14.1 | 13.9 / −7.9 / 18.9 |
| wet c3 | 1 | 3 | 0.3 | 3.10 | 0 | 15.6 / 0.5 / 11.0 | 25.3 / 5.4 / 15.6 |
| wet c3 | 2 | 0.33 | 0.3 | 2.98 | 0 | 9.1 / −7.2 / 14.1 | 15.6 / −6.8 / 18.5 |
| wet c3 | 2 | 1 | 0.3 | 4.14 | 0 | 10.8 / −5.0 / 12.9 | 20.0 / −0.9 / 17.0 |
| wet c3 | 2 | 3 | 0.3 | 7.22 | 0 | 1.7 / −9.3 / 15.1 | 24.5 / 10.2 / 13.0 |
| wet c3 | 1 | 1 | 0.15 | 2.19 | 0 | 7.3 / −7.3 / 14.5 | 9.5 / −10.6 / 19.7 |
| wet c3 | 1 | 1 | 0.5 | 2.20 | 0 | 1.1 / −10.3 / 15.9 | 16.8 / −7.2 / 18.5 |
| flex | 0.5 | 0.33 | 0.3 | 0.30 | 0 | 0.0 / −9.0 / 9.0 | 2.7 / 0.1 / 2.3 |
| flex | 0.5 | 1 | 0.3 | 0.47 | 0 | 1.5 / −4.5 / 5.0 | 4.2 / 0.3 / 1.3 |
| flex | 0.5 | 3 | 0.3 | 0.55 | 0 | 1.2 / −6.0 / 6.4 | 2.1 / −7.0 / 7.5 |
| flex | 1 | 0.33 | 0.3 | 0.37 | 0 | 0.4 / −7.7 / 7.8 | 2.7 / −0.1 / 1.8 |
| flex | 1 | 1 | 0.3 | 0.47 | 0 | 1.2 / −5.0 / 5.3 | 3.1 / −1.7 / 2.8 |
| flex | 1 | 3 | 0.3 | 0.18 | 90 | — | — |
| flex | 2 | 0.33 | 0.3 | 0.33 | 0 | 0.0 / −8.8 / 8.8 | 3.2 / 0.5 / 1.7 |
| flex | 2 | 1 | 0.3 | 0.23 | 82 | — | — |
| flex | 2 | 3 | 0.3 | 0.22 | 92 | — | — |
| flex | 1 | 1 | 0.15 | 0.47 | 0 | 1.5 / −4.6 / 5.0 | 4.6 / 1.9 / 1.3 |
| flex | 1 | 1 | 0.5 | 0.45 | 0 | 0.8 / −5.8 / 6.0 | 2.3 / −2.2 / 3.6 |

Across engines with the same dry-chain parameters: MuJoCo Warp (CG) matches MuJoCo CPU (Newton solver) to 1.1e-7 m
at the end of the press and 7.4e-7 m at the end of the d = 10 mm drag, while MuJoCo CPU with CG differs from CPU
Newton by 0.27 mm and 0.56 mm at the same points (`runs/phase3_engines/mujoco_warp/compare_dry.json`). PyBullet
(hard contact, maximum penetration 1.00 mm) folds the tuft back at every depth (lead −7 to −15 mm), where MuJoCo
splays it at d ≥ 6 mm.

The chain tufts have two states after the vertical press: the converging bristles either splay radially into a
"flower" that is dragged along (width 22–35 mm, lead +7 to +19 mm), or fold back behind the handle (width 1–16 mm,
lead −5 to −16 mm). Timestep, stiffness and friction each switch the state, so no chain variant gives a stable
footprint. Cohesion 30 N/m holds the bundle together as a rod that touches the paper only along a 0.3–1.3 mm line
trailing 12–22 mm behind the axis.

Flex runs (`run_flex_grid.sh`, `sensitivity` cases unless noted; resolution = rings / sections):

| Resolution | Mass (kg) | Δt (ms) | Wave speed (m/s) | ν | Steps/s | Max pen. (mm) | Resets | d = 4: width / lead / tail | d = 10: width / lead / tail |
|---|---|---|---|---|---|---|---|---|---|
| 3 / 11 | 0.3 | 0.5 | 0.33 | 0.3 | 1,415 | 0.51 | 0 | 2.0 / −5.0 / 5.7 | 4.6 / 1.1 / 1.4 |
| 3 / 11 | 0.075 | 0.25 | 0.66 | 0.3 | 1,157 | 0.79 | 0 | 1.5 / −6.4 / 6.6 | 3.0 / −7.1 / 7.5 |
| 3 / 11 | 0.019 | 0.125 | 1.32 | 0.3 | 1,414 | 0.95 | 0 | 1.9 / −6.2 / 6.6 | 3.6 / −6.8 / 7.5 |
| 2 / 11 | 0.019 | 0.125 | 1.32 | 0.3 | 3,131 | 1.04 | 0 | 2.0 / −6.0 / 6.5 | 3.4 / −6.6 / 7.4 |
| 4 / 11 | 0.019 | 0.125 | 1.32 | 0.3 | 787 | 0.98 | 0 | 2.1 / −6.2 / 6.7 | 4.0 / −6.8 / 7.5 |
| 3 / 21 | 0.019 | 0.125 | 1.32 | 0.3 | 688 | 0.71 | 0 | 2.5 / −6.1 / 6.6 | 5.2 / 1.2 / 1.6 |
| 3 / 11 | 0.019 | 0.125 | 1.32 | 0.45 | 1,839 | 0.16 | 90 | — | — |

Mesh convergence over the `reduced` cases at wave speed 1.32 m/s (width / lead / tail in mm, mean over 3 headings):

| Resolution | d = 2 | d = 6 | d = 10 | d = 14 |
|---|---|---|---|---|
| 3 / 11 (`flex_qs`, full set) | 1.4 / −7.3 / 7.5 | 3.1 / −4.4 / 5.2 | 3.6 / −6.8 / 7.4 | 5.8 / −2.5 / 4.6 |
| 4 / 11 | 1.4 / −7.4 / 7.6 | 3.3 / −4.5 / 5.3 | 4.0 / −6.8 / 7.5 | 5.9 / −2.7 / 4.7 |
| 3 / 21 | 2.0 / −4.6 / 5.1 | 2.7 / −6.1 / 7.8 | 5.2 / 1.2 / 1.6 | 5.9 / −1.2 / 4.6 |

The flex tuft converges with the section resolution (rings 3 → 4: width within 0.4 mm, tail within 0.1 mm) but not
with the axial resolution: with 21 sections the d = 10 mm stroke switches from the bent-back state (contact 7 mm
behind the axis) to contact under the axis. Below a wave speed of about 0.66 m/s inertia changes the footprint
(mass 0.3 kg); MuJoCo's discrete integrator needs about wave speed × Δt ≤ 0.15 × element size, and ν = 0.45 or a
3 × stiffer flex at Δt ≥ 1 ms gives repeated bad-qacc resets.

## Footprint against depth

Steady-state width / lead / tail in mm, mean over the 8 headings (`full` cases; the 0 mm row of every physical tuft
is contact of the rest tip within the contact margin).

| Variant | 2 mm | 4 mm | 6 mm | 8 mm | 10 mm | 12 mm | 14 mm |
|---|---|---|---|---|---|---|---|
| kinematic, default (0.5, 0.6, 4 mm) | 2.0 / 1.0 / 2.2 | 4.0 / 2.0 / 4.4 | 6.0 / 3.0 / 6.6 | 8.0 / 4.0 / 8.8 | 10.0 / 5.0 / 11.0 | 12.0 / 6.0 / 13.2 | 14.0 / 7.0 / 15.4 |
| kinematic, fitted to flex_qs | 0.8 / 0.4 / 1.3 | 1.6 / 0.8 / 2.5 | 2.4 / 1.2 / 3.8 | 3.2 / 1.6 / 5.1 | 4.0 / 2.0 / 6.3 | 4.8 / 2.4 / 7.6 | 5.7 / 2.8 / 8.9 |
| MuJoCo dry chains | 6.1 / −7.1 / 13.3 | 22.9 / 9.4 / 13.4 | 27.5 / 12.4 / 14.2 | 30.8 / 14.2 / 15.9 | 33.3 / 15.6 / 17.2 | 35.3 / 16.6 / 18.2 | 36.9 / 17.4 / 19.0 |
| MuJoCo wet chains c3 | 2.9 / −7.1 / 12.6 | 9.5 / −6.5 / 14.1 | 14.4 / −3.9 / 15.3 | 16.3 / −3.5 / 16.8 | 15.6 / −5.2 / 18.6 | 14.2 / −8.4 / 20.2 | 13.0 / −9.4 / 21.5 |
| MuJoCo wet chains c30 | 0.3 / −9.8 / 12.0 | 0.5 / −12.3 / 15.0 | 0.4 / −13.9 / 17.2 | 0.5 / −15.3 / 18.9 | 0.4 / −16.1 / 20.3 | 0.5 / −16.6 / 21.4 | 1.3 / −14.5 / 22.5 |
| MuJoCo flex | 1.2 / −1.2 / 1.8 | 1.2 / −5.0 / 5.2 | 2.2 / −3.8 / 4.5 | 3.2 / −1.9 / 3.2 | 3.1 / −1.2 / 2.9 | 3.9 / −4.7 / 5.9 | 4.9 / −1.8 / 4.9 |
| MuJoCo flex_qs | 1.4 / −7.3 / 7.5 | 2.1 / −6.2 / 6.7 | 3.1 / −4.4 / 5.2 | 2.8 / −8.2 / 8.6 | 3.6 / −6.8 / 7.4 | 4.7 / −5.0 / 6.1 | 5.8 / −2.5 / 4.6 |
| MuJoCo cable c3 (reduced: 2, 6, 10, 14) | 0.1 / −14.4 / 14.7 | — | 0.1 / −20.2 / 20.5 | — | 0.3 / −23.4 / 24.1 | — | 0.4 / −25.5 / 26.4 |
| MuJoCo Warp dry chains (reduced) | 6.1 / −7.1 / 13.3 | — | 27.4 / 12.6 / 14.2 | — | 33.3 / 15.7 / 17.2 | — | 36.9 / 17.6 / 19.0 |
| PyBullet dry chains (reduced) | 5.6 / −7.1 / 13.2 | — | 10.3 / −12.3 / 18.1 | — | 19.1 / −15.2 / 20.2 | — | 30.2 / −11.2 / 22.0 |

Genesis completed no case (fewer than 1.35 steps/s for a 1,350-step case), so it has no footprint row.

Contact maps (grey: swept hull ink; black: contact points; red: handle path; blue: hulls at 0, 10, 20, 29 mm of
travel) for d = 4, 10, 14 mm lines and the d = 10 mm turn: `runs/phase3_engines/analysis/footprint_maps.png`
(rows: kinematic default, kinematic fitted, dry chains, wet chains c3, wet chains c30, flex_qs); per variant:
`runs/phase3_engines/analysis/<variant>_maps.png`.

## Trailing offset against heading and response at the turn

d = 10 mm. Tail and width ranges over the 8 headings; turn: angle between the bristle direction and the new trailing
direction 2 / 5 / 10 mm after the corner, and the settle travel.

| Variant | Tail range (mm) | Width range (mm) | Turn error 2 / 5 / 10 mm (°) | Settle (mm) |
|---|---|---|---|---|
| kinematic default | 11.0–11.0 | 10.0–10.0 | 62 / 32 / 9 | 7.0 |
| kinematic fitted | 6.3–6.3 | 4.0–4.0 | 76 / 56 / 32 | 13.8 |
| MuJoCo dry chains | 17.0–17.3 | 33.1–33.6 | 69 / 61 / 53 | never within 15 mm |
| MuJoCo wet chains c3 | 18.0–18.9 | 13.9–17.5 | 79 / 68 / 55 | never |
| MuJoCo wet chains c30 | 20.2–20.4 | 0.3–0.5 | 88 / 79 / 65 | never |
| MuJoCo flex | 2.5–3.1 | 3.0–3.2 | 70 / 14 / 2 | 15.0 |
| MuJoCo flex_qs | 7.4–7.5 | 3.5–3.9 | 74 / 54 / 34 | 14.2 |
| MuJoCo Warp dry chains | 17.0–17.3 | 33.1–33.6 | 69 / 61 / 53 | never |
| PyBullet dry chains | 20.0–20.4 | 18.1–20.8 | 100 / 89 / 77 | never |

The flex_qs stroke cuts the inside of the corner (`footprint_maps.png`, last column), and its turn error at 10 mm
after the corner is 18–43° over the depths 2–14 mm.

## Whole-pipeline fit

| Engine | Loads the UR3 + AG-105 MJCF | Camera rendering | Run-time texture update | CPU-parallel environments | Deterministic replay |
|---|---|---|---|---|---|
| MuJoCo 3.17 | yes: `assets/ur3/ur3_ag105.xml` in 33 ms (16 bodies, nq 10, 1 camera); the full workcell scene is in use (`docs/ur3_scene.md`) | EGL offscreen, 640 × 480 plane scene 0.19 ms/frame | `model.tex_data` + `mjr_uploadTexture`: 512 × 512 RGB in 0.23 ms; the rendered image changed by 6.6 grey levels on average (`runs/phase3_engines/mujoco_pipeline/texture_update.png`) | process pool: 4 processes give 3.7 × (dry chains, 4,716 vs 1,284 steps/s) | yes: two runs of the wet c3 turn at d = 10 mm are bitwise equal |
| MuJoCo Warp 3.17 | the same MJCF as MuJoCo; the cable plugin is not supported | not measured | not measured | batched worlds on the GPU (table above); compile 12.6 s on first use, 0.37–0.42 s with cached kernels, graph capture of 100 steps 0.33 s | identical worlds drift apart: maximum qpos difference 9.0e-5 (64 worlds) and 1.1e-4 (256 worlds) for dry chains, 7.3e-3 for wet chains at 64 worlds |
| PyBullet 3.2.7 | no: `loadMJCF` returns 1 body with 0 joints (10 expected) and 38 warnings (default classes, joint axes, `camera`, `attach`); needs a URDF conversion | TinyRenderer 26–30 ms per 640 × 360 frame (CPU); EGL plugin 4–19 ms per frame, but it did not draw the plane visual | `changeTexture` returns in 0.3 ms (256²) but changed no rendered pixel; writing a TGA and `loadTexture` + `changeVisualShape` takes 0.64 ms (256²) / 9.3 ms (1024²) and changes the image | process pool (no batched API) | yes: two runs bitwise equal |
| Genesis 1.4.7 | yes, with the working directory at `assets/ur3/`: Genesis resolves `<include>` only at the root, and the arm MJCF includes `../dh_ag105/ag105.xml` inside a body (otherwise `ValueError: XML Error: ... Error opening file '../dh_ag105/ag105.xml'`); 15 links, 10 DOF, 17 collision geoms, 3 joint equalities; 600 steps in 0.077 s (CPU), finite; MJCF cameras are not imported | EGL rasterizer, 640 × 360 in 0.09 s after a 38.9 s build (`runs/phase3_engines/genesis/pipeline/`) | no public run-time path: replacing an image texture after the build changed 0 rendered pixels, and debug spheres do not appear in camera renders | `n_envs` batching on the GPU (not measured within the budget: 2,668 MiB at one environment) | not measured |

## Documentation-level engines

- **Isaac Sim / Isaac Lab.** The Isaac Sim 6.0 requirements give a minimum of a GeForce RTX 4080 with 16 GB VRAM
  and 32 GB RAM (<https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>), above the
  2.5 GB GPU budget, so it was not installed. Isaac Lab 3.0 has `DeformableObject` (FEM volume and surface
  deformables, PhysX or Newton VBD) and an experimental `CableObject` (capsule chains with cable joints, Newton VBD
  only; a transform attachment is a ball joint, so a cable cannot be clamped to a ferrule; damping is not exposed)
  (<https://docs.nvidia.com/isaaclab/concepts/deformables>).
- **SAPIEN 3.0.3 / ManiSkill 3.0.1** (BURGER's environment): `sapien.physx` exposes no soft-body, particle or cloth
  API (attribute inspection), so bristles are rigid PhysX articulations at best. `sapien.render.RenderTexture2D` has
  `upload`, and ManiSkill has an MJCF loader (`mani_skill/utils/building/mjcf_loader.py`); neither was exercised
  here. BURGER's ManiSkill backend draws ink as a pool of dots (`docs/burger_reproduction.md`).

## Footprint fit

`fit_footprint.py` on `flex_qs` (all 56 pressed line cases and 7 pressed turns), written to
`runs/phase3_engines/footprint_fit.json`:

| Parameters | k_radius | k_tail | turn_length (mm) | Width RMS (mm) | Tail RMS (mm) | Lead RMS (mm) | Turn angle RMS (°) | Swept IoU mean / min |
|---|---|---|---|---|---|---|---|---|
| default | 0.5 | 0.6 | 4.0 | 5.35 | 5.54 | 9.95 | 19.0 | 0.34 / 0.16 |
| fitted | 0.202 | 0.431 | 7.93 | 0.47 | 3.64 | 7.56 | 6.6 | 0.61 / 0.17 |

turn_length grid (RMS turn-angle difference): 5.0 mm 13.9°, 6.3 mm 8.7°, 7.9 mm 6.6°, 10.0 mm 10.8°, 12.6 mm 17.0°.
For comparison, the fit to wet chains c3 gives k_radius 0.686, k_tail 1.166, turn_length 15.8 mm with width RMS
4.46 mm, lead RMS 12.6 mm and swept IoU 0.38 (`runs/phase3_engines/analysis/footprint_fit_wet_c3.json`).

The remaining residual is structural: the kinematic model centres the belly on the handle axis (lead = k_radius·d),
while the flex footprint lies behind the axis (lead −2.5 to −8.2 mm), and the flex tail does not grow with depth
(4.6–8.6 mm over 2–14 mm).

## Recommendation

**Robot scene: MuJoCo 3.17 on the CPU.** Of the engines measured, it is the only one that loads the UR3 + AG-105
MJCF and the workcell unchanged, renders both cameras through EGL, updates a paper texture at run time (0.23 ms per
512 × 512 upload), replays bit for bit, and scales over processes (3.7 × with 4 processes). Genesis 1.4.7 loads the
arm only with a working-directory workaround, has no run-time texture update, and steps the 1083-DOF tuft at 0.2–3.5
steps/s with 2,668 MiB of GPU memory for one environment. PyBullet cannot load the MJCF and runs the tuft at
88 steps/s. Isaac Sim needs at least 16 GB of VRAM. MuJoCo Warp
runs the same MJCF on the GPU and is the upgrade path when many environments must run in parallel: 13,195
world-steps/s at 64 worlds and 30,239 at 256 worlds for the tuft within 1,034 MiB, against 4,716 steps/s for a
4-process CPU pool, matching MuJoCo CPU (Newton solver) to 7.4e-7 m.

**Brush: the kinematic footprint model, in the robot scene's MuJoCo process.** It runs 25,867 updates/s, is
deterministic and has no stability parameters. None of the physical tufts is a reliable reference yet:

- the bristle chains (MuJoCo, MuJoCo Warp, PyBullet; Genesis did not finish a case) switch between a radial splay and a folded-back tuft with the
  timestep, stiffness, friction and engine, and penetrate 0.8–7.2 mm (MuJoCo) or 1.0 mm (PyBullet) at touchdown;
- the wet chains with stiff cohesion and the cable variant drag a 0.1–1.3 mm line 12–26 mm behind the axis;
- the flex tuft is the most stable model (no splay, isotropic across headings within 0.4 mm, converged with the
  section resolution) and draws a continuous stroke that widens with depth and cuts the inside of a corner, but its
  lead/tail state changes with the axial resolution, and it needs mass scaling and Δt = 0.125 ms (RTF 0.17).

The fit to the flex tuft (k_radius 0.202, k_tail 0.431, turn_length 7.9 mm) halves the width and turn residuals and
raises the swept-ink IoU from 0.34 to 0.61, but the flex material (E 5e4 Pa, ν 0.3, isotropic) is not calibrated
against a real brush, and the kinematic model cannot place the footprint behind the axis (lead residual 7.6 mm). The
default parameters stay in use until a footprint measurement of the real brush is available; the fitted values are a
physically motivated alternative (narrower belly, longer turn) for Phase 4 to compare against.

**If fidelity mattered more:** a physical tuft needs anisotropic bristles (stiff along the hair, soft in bending)
with cohesion and calibration against real strokes. The candidates are rod models with bend and twist stiffness on
the GPU: Newton's `ModelBuilder.add_rod` with `SolverVBD` (installed, not exercised) or Isaac Lab's `CableObject`
(needs ≥ 16 GB VRAM); in MuJoCo the flex tuft with a finer axial mesh at Δt ≤ 0.125 ms. Coupling either to the robot
scene means a second simulator or a custom ink interface, because the arm stays position-controlled and the brush has
no collision in the robot scene.

**If throughput mattered more:** keep the kinematic footprint and move the robot scene to MuJoCo Warp batches; a
physical tuft per environment would cost 323–1,372 steps/s per CPU process (MuJoCo) or 118–206 steps/s per world
(MuJoCo Warp), against 25,867 kinematic updates/s.

## Reproduction

From the repository root (the project `.venv`; `PYTHONPATH` = repository root; engine environments from
`bash scripts/setup_engine_envs.sh genesis pybullet newton`):

```bash
PYTHON=.venv/bin/python bash experiments/engine_compare/run_mujoco_grid.sh      # runs/phase3_engines/mujoco/{full,reduced,sens}
PYTHON=.venv/bin/python bash experiments/engine_compare/run_flex_grid.sh        # flex grid and full/flex_qs
.venv/bin/python experiments/engine_compare/kinematic_bench.py --cases full --out runs/phase3_engines/kinematic/default
.venv/bin/python experiments/engine_compare/analyze_engines.py --out runs/phase3_engines/analysis \
    --label mujoco_flex_qs=runs/phase3_engines/mujoco/full/flex_qs   # one --label per trace directory
.venv/bin/python experiments/engine_compare/fit_footprint.py --physical runs/phase3_engines/mujoco/full/flex_qs \
    --label mujoco_flex_qs --out runs/phase3_engines/footprint_fit.json
MUJOCO_GL=egl .venv/bin/python experiments/engine_compare/mujoco_pipeline_check.py --out runs/phase3_engines/mujoco_pipeline
third_party/engines/newton/.venv/bin/python experiments/engine_compare/mujoco_warp_bench.py traces --variant dry \
    --out runs/phase3_engines/mujoco_warp/dry_cg
third_party/engines/newton/.venv/bin/python experiments/engine_compare/mujoco_warp_bench.py batch --variant dry \
    --nworld 1 64 256 --out runs/phase3_engines/mujoco_warp/batch
third_party/engines/pybullet/.venv/bin/python experiments/engine_compare/pybullet_bench.py --out runs/phase3_engines/pybullet/dry --workers 2
third_party/engines/pybullet/.venv/bin/python experiments/engine_compare/pybullet_pipeline_check.py --out runs/phase3_engines/pybullet/pipeline
third_party/engines/genesis/.venv/bin/python experiments/engine_compare/genesis_bench.py --backend cpu --mujoco-compatibility \
    --cases reduced --out runs/phase3_engines/genesis/cpu
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl third_party/engines/genesis/.venv/bin/python \
    experiments/engine_compare/genesis_pipeline_check.py --out runs/phase3_engines/genesis/pipeline
```
