# Engine Comparison for Brush Writing

Measured comparison of simulation engines on one bristle-tuft scenario, the fit of the kinematic footprint model to
the most stable physical tuft, and the resulting engine choice. Code: `experiments/engine_compare/`; environments:
`scripts/setup_engine_envs.sh`; raw output: `runs/engines/comparison/` (MuJoCo, MuJoCo Warp, Genesis, PyBullet,
kinematic model), `runs/engines/isaac/` (Isaac Sim), `runs/engines/newton/` (Newton native solvers) and
`runs/engines/isaac_newton/` (combined analysis, idle-GPU throughput). Measured on 2026-11-20 on the host of
`PROJECT.md` (RTX 5090, 32 CPU threads shared with other users and other jobs). Per-process step rates of MuJoCo,
MuJoCo Warp, PyBullet and Genesis were taken with 4 benchmark processes running at once; the Isaac Sim and Newton
traces ran while the other engine's jobs shared the GPU, and their throughput was measured one job at a time on an
otherwise idle GPU.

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

| Engine | Version | Environment | Install | Size | GPU memory | License | Hands-on |
|---|---|---|---|---|---|---|---|
| MuJoCo | 3.17.0 | project `.venv` (Python 3.12) | — | 570 MB (whole project venv) | 0 (CPU) | Apache-2.0 | yes |
| Kinematic footprint | — | project `.venv` | — | — | 0 | — | yes (baseline, no bristle physics) |
| Genesis | 1.4.7 (quadrants 1.4.0, torch 2.9.1+cu128) | `third_party/engines/genesis/.venv` (Python 3.12) | 17 s | 9.01 GB | 2,668 MiB at 1 environment | Apache-2.0 (dist-info license file) | partly: tuft built and stepped in probes; no complete case |
| PyBullet | 3.2.7 (API 202010061) | `third_party/engines/pybullet/.venv` (Python 3.11: no wheel for 3.12) | 3 s | 0.35 GB | 0 (CPU) | zlib | yes (dry chains, `reduced` cases) |
| MuJoCo Warp / Newton | mujoco-warp 3.17.0, newton 1.8.0, warp-lang 1.19.0, mujoco 3.17.0, trimesh 5.2.1, pillow 13.0.0 | `third_party/engines/newton/.venv` (Python 3.12) | 3 s | 0.58 GB at install, 0.74 GB with trimesh and pillow; Warp kernel cache 60 MB | MuJoCo Warp 682–1,034 MiB, Newton native solvers 600–962 MiB (1–256 worlds) | Apache-2.0 | MuJoCo Warp: yes (dry and wet chains, `reduced` cases, batched worlds); Newton native solvers: yes (Cosserat rods and tetrahedral FEM, `full` and `reduced` cases, batched worlds, pipeline check) |
| Isaac Sim | 6.2.0.0 (Kit 110.4.0, omni.physx 110.4.4, torch 2.11.0, mujoco 3.12.0, mujoco-usd-converter 0.6.1) | `third_party/engines/isaacsim/.venv` (Python 3.12; `isaacsim[all,extscache]` from `https://pypi.nvidia.com`) | 99 s (wheels downloaded) | 23.8 GB | 2,784 MiB for Kit before physics; 2,892–4,342 MiB per tuft process | NVIDIA Omniverse License Agreement (`isaacsim/LICENSE.txt`; wheel metadata "NVIDIA Proprietary Software") | yes (PhysX articulation chains and PhysX FEM, `full` cases; pipeline check) |
| SAPIEN / ManiSkill | SAPIEN 3.0.3, ManiSkill 3.0.1 | BURGER's `.venv-maniskill` | — | 7.84 GB | not measured | MIT / Apache-2.0 | documentation and API inspection |
| Isaac Lab | 3.0 | — | — | — | — | — | documentation only |

Install times of Genesis, PyBullet and Newton are with the wheels already in the uv cache; the Isaac Sim time
includes downloading its wheels. Genesis 1.4.7 warns that torch below 2.8 is unsupported, so its environment uses
torch 2.9.1+cu128 (CUDA 12.8 build for sm_120). The Genesis environment pulls mujoco 4.0.1 as a dependency of its
MJCF parser. The Newton environment needs trimesh for `add_mjcf` to load meshes and pillow for the pipeline check;
both were added after the install measurement.

The uv install of Isaac Sim needs `--index-strategy unsafe-best-match` (mujoco-usd-converter is on both indexes, the
pinned 0.6.1 only on PyPI). Every run needs `OMNI_KIT_ACCEPT_EULA=YES`, the acceptance of the NVIDIA Omniverse
License Agreement. Kit writes its cache and logs inside the venv (`isaacsim/kit/`). Headless, Kit reports start-up
complete after 3.4–4.1 s; a throughput process (start, tuft build, 1,350 steps, shut-down) takes 6.5–8.9 s on the
GPU, and a bench process holds about 7.5 GB RSS.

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
| chains | Isaac Sim (PhysX 110.4.4, TGS, GPU pipeline) | 36 articulations, one per bristle (PhysX allows at most 64 links per articulation): fixed-base anchor, 3 prismatic handle links (0.05 kg, no gravity) and 10 capsule segment links of 2 mg; 14 links and 33 DOF each | D6 joints with the translations locked and the three rotations driven towards the straight rest shape: stiffness 3e-3 N m/rad, damping 3.46e-5 N m s/rad, armature 1e-7 kg m² (read back from PhysX); Δt 1 ms, 16 position and 1 velocity iterations | capsule–plane, contact offset 0.5 mm, rest offset 0; recorded contacts have separation ≤ 0.01 mm |
| FEM 3 / 11, 3 / 21, 3 / 31 (rings / sections) | Isaac Sim (PhysX volume deformable, GPU) | the flex tuft mesh (`flex_mesh`): 407 / 777 / 1,147 nodes, 1,620 / 3,240 / 4,860 tetrahedra; stage in millimetres (PhysX skips tetrahedra with 6 · volume ≤ 1e-9 stage units³, 342 of the 1,620 in metres); the 37 ferrule-section nodes are nodal kinematic targets set to the ferrule pose at the end of each step | E 5e4 Pa, ν 0.3, total mass 0.019 kg (as flex_qs), no gravity, elasticity damping 0; Δt 1 ms, 16 iterations (Δt 0.5 and 0.25 ms and 4–64 iterations changed width, lead and tail of two probe cases by at most 1.2 mm) | tuft–plane, contact offset 0.5 mm, rest offset 0.4 mm (the flex vertex radius); PhysX exposes no deformable contact points, so the contacts of a frame are the nodes with z ≤ 0.5 mm, at distance z − 0.4 mm |
| rods | Newton 1.8 `SolverVBD` (AVBD for bodies) | 36 rods (`add_rod`), each 10 dynamic capsule segments of 2 mg plus 1 kinematic anchor segment above the ferrule: 396 bodies, 360 rod joints | section rigidities that give the scenario's per-joint bend stiffness 3e-3 N m/rad: EI = GJ = 3e-3 N m/rad × segment length (7.5e-6 N m²), E 3.73e8 Pa, EA 188 N, kGA 65 N (ν 0.3); bend damping 3.46e-5 N m s/rad; the armature (no joint armature in `SolverVBD`) is added to the segment inertia (1e-7 kg m²); gravity on; Δt 1 ms, 10 iterations | capsule–plane, ke 1e4 N/m, kd 0, gap 0.5 mm, friction smoothing 0.01 m/s; no contact between bristles (`rods_rodcontact`: with rod–rod contact) |
| VBD FEM 3 / 11, 3 / 21, 3 / 31 | Newton 1.8 `SolverVBD` | `add_soft_mesh` of `flex_mesh`: 407 / 777 / 1,147 particles, 1,620 / 3,240 / 4,860 tetrahedra; the 37 ferrule-layer particles have zero mass and are written from the path | Lamé μ 1.92e4 Pa, λ 2.88e4 Pa (E 5e4 Pa, ν 0.3), uniform density for 0.019 kg in total (0.0173 kg dynamic), no gravity, tetrahedron damping 0; Δt 1 ms, 10 iterations | particle spheres (0.4 mm)–plane, ke 1e3 N/m, kd 0, gap 0.5 mm |
| XPBD FEM 3 / 11, 3 / 21 | Newton 1.8 `SolverXPBD` | as VBD FEM | as VBD FEM; Δt 0.1 ms, 10 iterations, soft-body relaxation 0.5 (the Jacobi tetrahedron corrections diverge at Δt 1 ms with relaxation 0.9); particle–particle contact off (`particle_max_radius` 0), because `SolverXPBD` applies it to every particle pair closer than two radii, mesh neighbours included | as VBD FEM |

The flex tuft is a tapered solid: section radius r(s) = 1 mm + 3 mm (1 − s^1.5), s = 0 at the ferrule and 1 at the
tip. Its mass is scaled up from the real 0.3 g so that 1 ms or 0.125 ms steps converge, and gravity is off. The
Isaac Sim and Newton FEM variants use the same mesh, material and mass; a variant name `3 / n` gives the vertex rings
per cross-section and the number of sections.

## Throughput

Per-process rates are step-call wall time inside each benchmark process; "pool" is the whole case set in a pool of
4 processes (`run.json` wall time). The MuJoCo, MuJoCo Warp, PyBullet and Genesis rates were measured with 4
benchmark processes running at once. The Isaac Sim and Newton rows were measured one job at a time
(`runs/engines/isaac_newton/throughput/`): before and during every job the GPU held no other compute process (only
Xorg, 20 MiB), with a CPU load average of 0.9–4.8 on 32 threads.

- Isaac Sim (`isaac_bench.py throughput`): one d = 10 mm line case without sampling; the first rate is the physics
  step (`simulate` + `fetch_results`), the second adds the ferrule writes; GPU MiB is the whole Kit process.
- Newton `traces`: one world, nodes and contacts read back every 5 ms, 4 `sensitivity` cases.
- Newton `batch`: the d = 10 mm line in N identical worlds (`ModelBuilder.replicate`), 1,200 steps replayed as CUDA
  graphs of 100 steps, one process per world count.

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
| Isaac Sim chains | GPU | 1 | 573 physics, 522 with the ferrule writes | 0.52 | — | 3,252 (2,784 before the tuft is built) |
| Isaac Sim chains, CPU PhysX | CPU | 1 | 74 physics, 73 with the ferrule writes | 0.07 | — | 2,892 |
| Isaac Sim FEM 3 / 11 | GPU | 1 | 832 physics, 753 with the ferrule writes | 0.75 | — | 4,134 |
| Isaac Sim FEM 3 / 21 | GPU | 1 | 823 physics, 744 with the ferrule writes | 0.74 | — | 4,134 |
| Newton rods, 1 world (traces) | GPU | 1 | 2,607–2,725 | 2.6–2.7 | — | 600 |
| Newton rods, batch 1 / 64 / 256 worlds | GPU | 1 | 2,541 / 1,960 / 873 per world; 2,541 / 125,419 / 223,573 world-steps/s | 2.5 / 125 / 224 (all worlds) | — | 642 / 706 / 962 |
| Newton VBD FEM 3 / 11, 1 world (traces) | GPU | 1 | 1,474–1,491 | 1.5 | — | 604 |
| Newton VBD FEM 3 / 11, batch 1 / 64 / 256 worlds | GPU | 1 | 1,359 / 944 / 471 per world; 1,359 / 60,400 / 120,465 world-steps/s | 1.4 / 60 / 120 (all worlds) | — | 736 / 768 / 864 |
| Newton XPBD FEM 3 / 11, 1 world (traces) | GPU | 0.1 | 7,320–7,333 | 0.73 | — | 638 |

With the other engine's jobs sharing the GPU, the same Newton batches gave 108,487 / 191,291 (rods) and 54,608 /
97,419 (VBD FEM) world-steps/s at 64 / 256 worlds, 10–19 % below the idle-GPU rates; the shared-GPU Isaac Sim rates
were within 1 % of the idle ones. Over the trace runs, Isaac Sim chains held 3,524 MiB and the Isaac FEM tufts
4,342 MiB per process.

## Stability and sensitivity

Maximum penetration is the largest negative contact distance over all cases; MuJoCo resets a run whose
accelerations become invalid (bad qacc), counted as resets. No MuJoCo, Isaac Sim or Newton run produced a non-finite
state. Isaac Sim FEM penetration is the depth of the lowest node below the 0.4 mm rest offset.

| Variant (full case set unless noted) | Max penetration (mm) | Resets | Width spread across headings at d = 10 mm (mm) |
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
| Isaac Sim chains | 0.71 | — | 30.2–32.7 |
| Isaac Sim FEM 3 / 11 | 0.15 | — | 1.7–6.9 |
| Isaac Sim FEM 3 / 21 | 0.17 | — | 1.4–5.8 |
| Isaac Sim FEM 3 / 31 | 0.13 | — | 1.6–3.4 |
| Newton rods | 0.39 | — | 32.5–33.5 |
| Newton VBD FEM 3 / 11 | 0.06 | — | 0.8–6.7 |
| Newton XPBD FEM 3 / 11 | 0.00 | — | 1.2–6.6 |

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
Newton by 0.27 mm and 0.56 mm at the same points (`runs/engines/comparison/mujoco_warp/compare_dry.json`). PyBullet
(hard contact, maximum penetration 1.00 mm) folds the tuft back at every depth (lead −7 to −15 mm), where MuJoCo
splays it at d ≥ 6 mm. Isaac Sim chains and Newton rods carry the same bend stiffness, damping, armature and segment
mass. Newton rods follow the MuJoCo dry chains: over the `full` cases the heading means differ by at most 0.6 mm in
width, 1.8 mm in lead and 1.3 mm in tail at d ≥ 4 mm, both fold back at d = 2 mm, and the rods penetrate at most
0.39 mm. Isaac Sim chains penetrate at most 0.71 mm and splay at every heading at d ≥ 10 mm (mean width within
1.5 mm of MuJoCo), but at d = 2–8 mm they splay at some headings and fold back at others (d = 8 mm: lead −9.9 to
+13.2 mm over the 8 headings).

The chain tufts have two states after the vertical press: the converging bristles either splay radially into a
"flower" that is dragged along (width 22–35 mm, lead +7 to +19 mm), or fold back behind the handle (width 1–16 mm,
lead −5 to −16 mm). Timestep, stiffness and friction each switch the state, so no chain variant gives a stable
footprint. Cohesion 30 N/m holds the bundle together as a rod that touches the paper only along a 0.3–1.3 mm line
trailing 12–22 mm behind the axis. Isaac Sim chains and Newton rods have the same two states, and solver settings
switch them as well (`sensitivity` cases, heading 0°, width / lead / tail in mm;
`runs/engines/isaac/analysis/sensitivity/`, `runs/engines/newton/grid_analysis/`):

| Engine / variant | Δt (ms) | Iterations | Other | Max pen. (mm) | d = 4: width / lead / tail | d = 10: width / lead / tail |
|---|---|---|---|---|---|---|
| Isaac Sim chains | 1 | 16 | — | 0.71 | 22.4 / 7.3 / 16.3 | 32.7 / 14.3 / 21.3 |
| Isaac Sim chains | 0.5 | 16 | — | 0.14 | 22.0 / 6.6 / 15.2 | 32.6 / 13.0 / 20.4 |
| Isaac Sim chains | 1 | 64 | — | 0.16 | 6.5 / −10.2 / 16.3 | 14.2 / −15.5 / 21.1 |
| Newton rods | 2 | 10 | — | 0.41 | 22.9 / 11.5 / 13.0 | 30.4 / 14.8 / 16.8 |
| Newton rods | 1 | 10 | — | 0.39 | 23.2 / 7.9 / 14.5 | 32.6 / 16.5 / 17.3 |
| Newton rods | 0.5 | 10 | — | 0.52 | 22.2 / 6.1 / 15.4 | 33.1 / 14.6 / 19.5 |
| Newton rods | 0.25 | 10 | — | 0.42 | 25.4 / 13.7 / 16.4 | 39.7 / 19.1 / 21.6 |
| Newton rods | 1 | 20 | — | 0.41 | 3.7 / −10.3 / 16.8 | 33.1 / 14.4 / 19.6 |
| Newton rods | 1 | 10 | contact ke 1e5 N/m | 0.05 | 22.5 / 5.1 / 15.8 | 32.3 / 16.5 / 18.4 |
| Newton rods | 1 | 10 | friction smoothing 1e-3 m/s | 0.39 | 23.2 / 7.9 / 14.5 | 32.6 / 16.5 / 17.3 |
| Newton rods | 1 | 10 | rod–rod contact | 0.17 | 28.6 / 15.4 / 16.9 | 39.1 / 19.2 / 21.7 |
| Newton VBD FEM 3 / 11 | 1 | 10 | — | 0.04 | 0.7 / −9.3 / 10.9 | 1.4 / −9.1 / 14.6 |
| Newton VBD FEM 3 / 11 | 1 | 40 | — | 0.04 | 0.7 / −9.0 / 10.9 | 2.3 / −8.6 / 13.9 |
| Newton VBD FEM 3 / 11 | 0.5 | 10 | — | 0.04 | 0.7 / −9.1 / 10.9 | 1.7 / −9.0 / 14.4 |
| Newton VBD FEM 3 / 11 | 0.25 | 10 | — | 0.04 | 0.7 / −9.1 / 10.8 | 1.6 / −9.0 / 14.4 |
| Newton VBD FEM 3 / 11 | 0.25 | 40 | — | 0.04 | 0.7 / −9.2 / 10.8 | 1.6 / −9.0 / 14.4 |
| Newton VBD FEM 3 / 11 | 1 | 10 | contact ke 1e4 N/m | 0.03 | 0.7 / −9.3 / 10.9 | 1.3 / −9.2 / 14.7 |
| Newton VBD FEM 3 / 11 | 1 | 10 | friction smoothing 1e-3 m/s | 0.04 | 0.7 / −9.4 / 11.0 | 1.6 / −9.0 / 14.4 |
| Newton VBD FEM 3 / 21 | 1 | 10 | — | 0.02 | 0.8 / −8.5 / 10.8 | 4.4 / −5.7 / 10.8 |
| Newton XPBD FEM 3 / 11 | 1 | 10 | relaxation 0.1 | 0.06 | 2.4 / −3.6 / 6.3 | 3.7 / −6.7 / 11.9 |
| Newton XPBD FEM 3 / 11 | 0.25 | 10 | relaxation 0.2 | 0.01 | 0.7 / −8.3 / 9.7 | 3.4 / −6.5 / 11.8 |
| Newton XPBD FEM 3 / 11 | 0.1 | 2 | relaxation 0.9 | 0.01 | 0.0 / −9.7 / 9.7 | 1.8 / −7.5 / 11.0 |
| Newton XPBD FEM 3 / 11 | 0.1 | 10 | relaxation 0.5 | 0.00 | 0.5 / −9.2 / 9.8 | 4.5 / −4.2 / 8.3 |

64 TGS iterations fold the Isaac Sim chains back at d = 4 and 10 mm; 20 VBD iterations fold the Newton rods back at
d = 4 mm, and Δt 0.25 ms widens their d = 10 mm splay from 32.6 to 39.7 mm. Newton VBD FEM is converged in the
timestep (1–0.25 ms) and the iterations (10–40): width, lead and tail stay within 0.9 mm at d = 4 and 10 mm. Newton
XPBD FEM changes with the timestep and the relaxation (d = 10 mm: width 1.8–4.5 mm, lead −7.5 to −4.2 mm).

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

Axial resolution of the Isaac Sim and Newton FEM tufts (3 rings; width / lead / tail in mm, mean over the headings:
Isaac Sim `full` set, 8 headings; Newton `reduced` set, 3 headings; `runs/engines/isaac_newton/analysis/`). The last
column is the largest difference of a single line case at d ≥ 6 mm against the next finer mesh
(`analysis/resolution_diff.txt`):

| Engine / solver | Sections | d = 2 | d = 6 | d = 10 | d = 14 | Largest single-case change to the next mesh: width / lead / tail |
|---|---|---|---|---|---|---|
| Isaac Sim FEM | 11 | 1.1 / −8.3 / 8.4 | 1.2 / −9.5 / 13.2 | 3.8 / −6.0 / 12.5 | 4.6 / −4.9 / 12.4 | 8.1 / 20.9 / 19.5 (40 cases) |
| Isaac Sim FEM | 21 | 1.2 / −7.8 / 8.3 | 2.2 / −6.4 / 10.6 | 3.2 / −4.3 / 12.2 | 3.8 / −2.3 / 12.1 | 6.2 / 23.5 / 21.2 (40 cases) |
| Isaac Sim FEM | 31 | 1.2 / −7.3 / 8.2 | 2.4 / −6.7 / 11.1 | 2.2 / −7.8 / 15.8 | 4.5 / −4.9 / 14.3 | — |
| Newton VBD | 11 | 0.7 / −8.2 / 8.2 | 0.7 / −10.3 / 13.2 | 3.2 / −3.3 / 8.6 | 4.4 / −2.4 / 9.6 | 7.0 / 16.5 / 18.1 (9 cases) |
| Newton VBD | 21 | 0.8 / −7.8 / 8.1 | 1.9 / −7.9 / 11.6 | 3.3 / −6.5 / 11.9 | 4.2 / −4.8 / 11.9 | 2.5 / 3.3 / 5.1 (9 cases) |
| Newton VBD | 31 | 0.9 / −7.5 / 8.0 | 2.2 / −6.8 / 10.4 | 3.6 / −5.8 / 10.6 | 4.5 / −4.5 / 10.6 | — |
| Newton XPBD | 11 | 0.8 / −4.7 / 4.8 | 0.9 / −8.9 / 11.4 | 3.6 / −6.2 / 11.1 | 5.4 / −3.1 / 10.6 | 2.7 / 6.6 / 9.2 (9 cases) |
| Newton XPBD | 21 | 0.8 / −4.6 / 4.7 | 1.1 / −8.6 / 11.6 | 2.9 / −8.2 / 14.0 | 5.4 / −5.6 / 14.5 | — |

From 21 to 31 sections the Newton VBD means agree within 1.3 mm, the Isaac Sim means within 3.6 mm; single cases
change by up to 5.1 mm (Newton VBD) and 23.5 mm (Isaac Sim). At d = 2 mm the meshes of each engine agree within
1.0 mm.

At the end of the vertical press, before the drag, the contact centroid of the Isaac Sim and Newton FEM tufts lies
away from the axis in a world direction that changes with the mesh and the engine but by at most 8° with the heading
wherever the centroid is more than 5 mm away (`analysis/press_direction.txt`). At d = 10–14 mm it lies 7–13 mm away
at −126° to −153° (Isaac Sim 11 and 21 sections, Newton VBD 11 sections), 1–7 mm away with Isaac Sim 31 sections (at
d = 14 mm at +75° to +81°), and 5–11 mm away at −1° to +41° with Newton XPBD. The MuJoCo flex_qs centroid stays
0.4–2.0 mm from the axis. The drag then trails the bent tuft as a narrow strip, or pushes it ahead when the heading
points towards it, so lead and tail depend on the heading (d = 10 mm tail: −5.2 to +16.4 mm over the 8 headings in
Isaac Sim, −3.4 to +14.7 mm in Newton VBD).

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
| Isaac Sim chains | 11.9 / −1.8 / 13.2 | 17.0 / 1.5 / 16.4 | 21.3 / 3.8 / 18.6 | 25.6 / 5.5 / 20.3 | 31.9 / 13.5 / 21.5 | 33.9 / 14.6 / 22.2 | 35.4 / 15.8 / 22.7 |
| Isaac Sim FEM 3 / 11 | 1.1 / −8.3 / 8.4 | 1.1 / −9.2 / 10.9 | 1.2 / −9.5 / 13.2 | 1.7 / −9.6 / 15.2 | 3.8 / −6.0 / 12.5 | 4.5 / −5.3 / 12.6 | 4.6 / −4.9 / 12.4 |
| Isaac Sim FEM 3 / 21 | 1.2 / −7.8 / 8.3 | 1.2 / −8.4 / 10.8 | 2.2 / −6.4 / 10.6 | 2.9 / −5.3 / 11.6 | 3.2 / −4.3 / 12.2 | 3.7 / −3.4 / 12.2 | 3.8 / −2.3 / 12.1 |
| Isaac Sim FEM 3 / 31 | 1.2 / −7.3 / 8.2 | 1.4 / −7.8 / 10.5 | 2.4 / −6.7 / 11.1 | 3.3 / −6.4 / 12.2 | 2.2 / −7.8 / 15.8 | 3.1 / −6.5 / 15.0 | 4.5 / −4.9 / 14.3 |
| Newton rods | 4.9 / −7.2 / 14.0 | 23.5 / 8.7 / 14.5 | 27.9 / 12.1 / 14.6 | 30.9 / 13.7 / 16.1 | 32.9 / 14.8 / 17.3 | 34.8 / 15.5 / 18.1 | 36.5 / 15.6 / 20.3 |
| Newton VBD FEM 3 / 11 | 0.7 / −8.2 / 8.2 | 0.6 / −9.4 / 11.0 | 0.7 / −10.3 / 13.3 | 2.5 / −7.5 / 12.1 | 3.0 / −6.0 / 10.9 | 3.5 / −5.9 / 10.8 | 4.1 / −4.8 / 11.8 |
| Newton XPBD FEM 3 / 11 | 0.8 / −4.7 / 4.9 | 0.5 / −9.2 / 9.8 | 0.9 / −9.1 / 11.4 | 2.0 / −7.5 / 11.2 | 3.1 / −6.4 / 11.3 | 3.6 / −4.5 / 11.1 | 4.5 / −4.6 / 12.4 |

Genesis completed no case (fewer than 1.35 steps/s for a 1,350-step case), so it has no footprint row.

Range over the 8 headings (minimum to maximum) of the steady-state width / lead / tail in mm (`full` cases;
per-case rows in `runs/engines/isaac_newton/analysis/full/<variant>.json`):

| Variant | 2 mm | 4 mm | 6 mm | 8 mm | 10 mm | 12 mm | 14 mm |
|---|---|---|---|---|---|---|---|
| MuJoCo dry chains | 6.0 to 6.1 / −7.1 to −7.1 / 13.2 to 13.3 | 22.6 to 23.1 / 9.0 to 9.9 / 12.7 to 14.1 | 27.0 to 28.2 / 11.8 to 13.9 / 14.1 to 14.2 | 30.5 to 31.3 / 13.6 to 15.6 / 15.7 to 16.0 | 33.1 to 33.6 / 15.0 to 17.0 / 17.0 to 17.3 | 35.2 to 35.5 / 16.1 to 18.0 / 18.0 to 18.4 | 36.8 to 37.1 / 16.9 to 18.8 / 18.7 to 19.2 |
| MuJoCo flex_qs | 1.3 to 1.5 / −7.4 to −7.3 / 7.5 to 7.6 | 1.9 to 2.2 / −6.3 to −6.2 / 6.6 to 6.7 | 2.9 to 3.3 / −4.5 to −4.4 / 5.1 to 5.3 | 2.5 to 2.9 / −8.2 to −8.2 / 8.6 to 8.6 | 3.5 to 3.9 / −6.8 to −6.8 / 7.4 to 7.5 | 4.6 to 4.8 / −5.0 to −4.9 / 6.0 to 6.2 | 5.7 to 5.9 / −2.6 to −2.5 / 4.3 to 4.8 |
| Isaac Sim chains | 9.2 to 16.0 / −7.1 to 3.7 / 13.0 to 13.3 | 14.4 to 22.4 / −9.4 to 8.4 / 16.3 to 16.4 | 18.4 to 27.0 / −10.0 to 11.3 / 18.5 to 18.6 | 23.3 to 30.4 / −9.9 to 13.2 / 20.2 to 20.3 | 30.2 to 32.7 / 8.7 to 16.4 / 21.3 to 21.6 | 33.0 to 34.7 / 10.7 to 16.2 / 21.4 to 22.7 | 33.3 to 36.9 / 11.6 to 17.8 / 21.3 to 23.6 |
| Isaac Sim FEM 3 / 11 | 1.0 to 1.3 / −8.3 to −8.3 / 8.4 to 8.4 | 1.0 to 1.2 / −9.3 to −8.8 / 10.8 to 11.0 | 1.1 to 1.4 / −10.0 to −8.8 / 13.0 to 13.4 | 1.3 to 2.1 / −10.0 to −9.2 / 14.9 to 15.3 | 1.7 to 6.9 / −9.1 to 8.3 / −2.8 to 16.4 | 1.6 to 9.3 / −8.3 to 6.7 / −1.1 to 16.5 | 1.9 to 10.5 / −7.2 to 5.0 / 0.5 to 15.8 |
| Isaac Sim FEM 3 / 21 | 1.1 to 1.3 / −7.9 to −7.7 / 8.3 to 8.3 | 1.1 to 1.3 / −8.7 to −8.1 / 10.6 to 11.0 | 1.1 to 4.9 / −8.8 to 5.7 / −2.1 to 13.2 | 1.3 to 4.8 / −8.5 to 11.4 / −4.4 to 15.1 | 1.4 to 5.8 / −8.4 to 15.1 / −5.2 to 16.2 | 1.6 to 6.5 / −7.3 to 16.5 / −4.9 to 16.3 | 1.9 to 6.7 / −5.9 to 17.4 / −4.0 to 15.7 |
| Isaac Sim FEM 3 / 31 | 1.2 to 1.3 / −7.4 to −7.2 / 8.2 to 8.2 | 1.1 to 2.0 / −8.6 to −6.3 / 9.2 to 11.0 | 1.2 to 5.1 / −8.6 to 0.2 / 2.2 to 13.2 | 1.5 to 7.0 / −8.1 to 0.5 / 2.7 to 14.7 | 1.6 to 3.4 / −8.0 to −7.2 / 15.0 to 16.2 | 1.8 to 5.9 / −7.0 to −5.2 / 12.5 to 16.1 | 2.3 to 8.7 / −6.0 to −2.3 / 8.3 to 16.2 |
| Newton rods | 4.9 to 4.9 / −7.3 to −7.2 / 14.0 to 14.0 | 23.2 to 23.7 / 7.9 to 9.9 / 14.4 to 14.5 | 27.4 to 28.6 / 11.2 to 14.0 / 14.5 to 14.6 | 30.4 to 31.5 / 12.9 to 15.5 / 16.0 to 16.1 | 32.5 to 33.5 / 14.0 to 16.5 / 17.2 to 17.3 | 34.4 to 35.4 / 14.7 to 17.3 / 18.0 to 18.2 | 36.2 to 36.8 / 15.0 to 16.4 / 20.2 to 20.4 |
| Newton VBD FEM 3 / 11 | 0.6 to 0.8 / −8.2 to −8.2 / 8.2 to 8.2 | 0.4 to 0.7 / −9.6 to −9.2 / 10.9 to 11.0 | 0.5 to 0.9 / −10.4 to −10.1 / 13.2 to 13.3 | 0.6 to 5.1 / −10.0 to 2.8 / −0.4 to 15.3 | 0.8 to 6.7 / −9.3 to 8.3 / −3.4 to 14.7 | 1.7 to 7.6 / −8.4 to 3.1 / 0.3 to 14.0 | 1.9 to 8.9 / −7.4 to 7.3 / −1.2 to 15.6 |
| Newton XPBD FEM 3 / 11 | 0.7 to 0.9 / −5.2 to −4.4 / 4.5 to 5.3 | 0.3 to 0.6 / −9.4 to −8.8 / 9.6 to 10.0 | 0.6 to 1.2 / −9.7 to −8.4 / 11.1 to 11.8 | 1.0 to 4.2 / −9.0 to −2.1 / 5.1 to 13.1 | 1.2 to 6.6 / −8.6 to −0.4 / 3.5 to 14.1 | 2.2 to 6.0 / −7.6 to 10.8 / −3.0 to 14.3 | 2.2 to 9.8 / −6.5 to 2.4 / 2.6 to 15.2 |

The MuJoCo dry chains, flex_qs and the Newton rods keep their state across the headings (lead ranges within 2.8 mm
per depth). Isaac Sim chains switch between fold-back and splay with the heading at d = 2–8 mm. The FEM tufts of
Isaac Sim and Newton are isotropic up to d = 4–8 mm (lead ranges ≤ 2.3 mm) and not at deeper presses (lead ranges up
to 23.8 mm; Isaac Sim 31 sections: 8.6–8.8 mm at d = 6–8 mm, ≤ 3.7 mm at d = 10–14 mm).

Contact maps (grey: swept hull ink; black: contact points; red: handle path; blue: hulls at 0, 10, 20, 29 mm of
travel) for d = 4, 10, 14 mm lines and the d = 10 mm turn: `runs/engines/comparison/analysis/footprint_maps.png`
(rows: kinematic default, kinematic fitted, dry chains, wet chains c3, wet chains c30, flex_qs) and
`runs/engines/isaac_newton/analysis/full/footprint_maps.png` (rows: kinematic default, MuJoCo dry chains, flex_qs,
Isaac Sim chains, Isaac Sim FEM 3 / 11, 3 / 21, 3 / 31, Newton rods, VBD FEM, XPBD FEM; heading 0°); per variant:
`<analysis directory>/<variant>_maps.png`. In these maps the chain and rod tufts of the three engines splay into the
same dragged flower; the Isaac Sim and Newton VBD FEM tufts draw a 1–5 mm strip that starts at the tip, bent
sideways and back from the start point; the Newton XPBD strip runs beside the path at d ≥ 10 mm and, after the turn,
ahead along the new leg.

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
| Isaac Sim chains | 21.3–21.6 | 30.2–32.7 | 79 / 66 / 44 | never |
| Isaac Sim FEM 3 / 11 | −2.8 to 16.4 | 1.7–6.9 | 68 / 57 / 39 | never |
| Isaac Sim FEM 3 / 21 | −5.2 to 16.2 | 1.4–5.8 | 62 / 53 / 37 | never |
| Isaac Sim FEM 3 / 31 | 15.0–16.2 | 1.6–3.4 | 64 / 53 / 37 | never |
| Newton rods | 17.2–17.3 | 32.5–33.5 | 30 / 58 / 46 | never |
| Newton VBD FEM 3 / 11 | −3.4 to 14.7 | 0.8–6.7 | 68 / 54 / 39 | never |
| Newton XPBD FEM 3 / 11 | 3.5–14.1 | 1.2–6.6 | 173 / 179 / 178 | never |

The flex_qs stroke cuts the inside of the corner (`footprint_maps.png`, last column), and its turn error at 10 mm
after the corner is 18–43° over the depths 2–14 mm. Over the same depths the turn error at 10 mm is 7–43° for Isaac
Sim FEM 3 / 11, 14–47° for Newton VBD FEM 3 / 11, 17–67° for Isaac Sim chains and 45–69° for Newton rods; the Newton
XPBD bristle direction points along the new leg at d = 8 and 10 mm (122° and 178°).

## Whole-pipeline fit

| Engine | Loads the UR3 + AG-105 MJCF | Camera rendering | Run-time texture update | Parallel environments | Deterministic replay |
|---|---|---|---|---|---|
| MuJoCo 3.17 | yes: `assets/ur3/ur3_ag105.xml` in 33 ms (16 bodies, nq 10, 1 camera); the full workcell scene is in use (`docs/ur3_scene.md`) | EGL offscreen, 640 × 480 plane scene 0.19 ms/frame | `model.tex_data` + `mjr_uploadTexture`: 512 × 512 RGB in 0.23 ms; the rendered image changed by 6.6 grey levels on average (`runs/engines/comparison/mujoco_pipeline/texture_update.png`) | process pool: 4 processes give 3.7 × (dry chains, 4,716 vs 1,284 steps/s) | yes: two runs of the wet c3 turn at d = 10 mm are bitwise equal |
| MuJoCo Warp 3.17 | the same MJCF as MuJoCo; the cable plugin is not supported | not measured | not measured | batched worlds on the GPU (table above); compile 12.6 s on first use, 0.37–0.42 s with cached kernels, graph capture of 100 steps 0.33 s | identical worlds drift apart: maximum qpos difference 9.0e-5 (64 worlds) and 1.1e-4 (256 worlds) for dry chains, 7.3e-3 for wet chains at 64 worlds |
| PyBullet 3.2.7 | no: `loadMJCF` returns 1 body with 0 joints (10 expected) and 38 warnings (default classes, joint axes, `camera`, `attach`); needs a URDF conversion | TinyRenderer 26–30 ms per 640 × 360 frame (CPU); EGL plugin 4–19 ms per frame, but it did not draw the plane visual | `changeTexture` returns in 0.3 ms (256²) but changed no rendered pixel; writing a TGA and `loadTexture` + `changeVisualShape` takes 0.64 ms (256²) / 9.3 ms (1024²) and changes the image | process pool (no batched API) | yes: two runs bitwise equal |
| Genesis 1.4.7 | yes, with the working directory at `assets/ur3/`: Genesis resolves `<include>` only at the root, and the arm MJCF includes `../dh_ag105/ag105.xml` inside a body (otherwise `ValueError: XML Error: ... Error opening file '../dh_ag105/ag105.xml'`); 15 links, 10 DOF, 17 collision geoms, 3 joint equalities; 600 steps in 0.077 s (CPU), finite; MJCF cameras are not imported | EGL rasterizer, 640 × 360 in 0.09 s after a 38.9 s build (`runs/engines/comparison/genesis/pipeline/`) | no public run-time path: replacing an image texture after the build changed 0 rendered pixels, and debug spheres do not appear in camera renders | `n_envs` batching on the GPU (not measured; 2,668 MiB at one environment) | not measured |
| Isaac Sim 6.2 | no, directly: the MJCF converter (mujoco-usd-converter 0.6.1) looks for the meshes of the `<attach>`ed gripper in `assets/ur3/meshes/` (`Mesh gripper/visual_base_black file .../assets/ur3/meshes/visual_base_black.stl does not exist`); yes, from a copy written by MuJoCo with absolute mesh paths: converted in 1.18 s to 15 rigid bodies, 10 revolute + 5 fixed joints, 3 mimic joints, 43 meshes and one articulation, after selecting "physx" in the USD "Physics" variant set; 600 PhysX GPU steps of the arm (1/600 s) in 1.74 s, finite | Replicator render product, 640 × 480 RGBA headless, 13.7 ms/frame (first frame 0.15 s); 14,297 pixels change when the arm is hidden; Kit process 3,147 MiB (`runs/engines/isaac/pipeline/`) | `UsdUVTexture` file swap (set in 0.23 ms) and `omni.ui.DynamicTextureProvider` (512 × 512 RGBA upload in 1.3 ms); both visible in the next rendered frame (856 and 786 pixels changed by more than 30 levels) | not measured: one stage per Kit process (Isaac Lab not installed) | chains: two runs of the turn at d = 10 mm bitwise equal; FEM: the same case ends 0.49 mm apart (maximum node difference), none of 16 repeated FEM cases is bitwise equal, PhysX enhanced determinism changes nothing; footprint metrics of repeats differ by a median below 0.06 mm and at most 2.6 mm |
| Newton 1.8 | partly: `add_mjcf` of `ur3_ag105.xml` loads the arm alone (9 bodies, 6 DOF) and silently drops the `<attach>`ed gripper (5 bodies) and the MJCF camera; the MJCF written back by MuJoCo (`MjSpec.to_xml`) with a mesh resolver loads 15 bodies, 10 DOF, 54 shapes and 3 mimic constraints in 0.35 s | `newton.sensors.SensorCamera` (Warp ray tracer, no window or GL context): 640 × 480 RGB in 2.1 ms/frame (first frame 43 ms); cameras are added in code (`runs/engines/newton/pipeline/`) | `Model.shape_color` (public) recolours the paper in 0.14 ms (4,823 pixels changed); a texture changes only through a private attribute (`SensorCamera._render_context._texture_data_source[id].texture.copy_from`, 256² in 0.06 ms, 799 pixels changed) | batched worlds on the GPU (`ModelBuilder.replicate`, table above); build 0.2–2.3 s and warm-up 0.9–3.1 s for 1–256 worlds with cached kernels | one world: two runs bitwise equal (rods and VBD FEM, turn at d = 10 mm; rods 0.9–1.4 s per run, 20.7–26.2 s with the run-to-run deterministic mode); identical worlds in one batch: rods equal, VBD FEM 1.18 mm (64 worlds) and 1.27 mm (256 worlds) apart |

## Documentation-level engines

- **Isaac Lab 3.0** (not installed; it runs on Isaac Sim, whose 6.x requirements give a minimum of a GPU with 16 GB
  VRAM and 32 GB RAM, <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>). It has
  `DeformableObject` (FEM volume and surface deformables, PhysX or Newton VBD) and an experimental `CableObject`
  (capsule chains with cable joints, Newton VBD only; a transform attachment is a ball joint, so a cable cannot be
  clamped to a ferrule; damping is not exposed) (<https://docs.nvidia.com/isaaclab/concepts/deformables>). The PhysX
  FEM and Newton VBD solvers underneath `DeformableObject` were measured directly (Isaac Sim FEM, Newton VBD FEM
  above).
- **SAPIEN 3.0.3 / ManiSkill 3.0.1** (BURGER's environment): `sapien.physx` exposes no soft-body, particle or cloth
  API (attribute inspection), so bristles are rigid PhysX articulations at best. `sapien.render.RenderTexture2D` has
  `upload`, and ManiSkill has an MJCF loader (`mani_skill/utils/building/mjcf_loader.py`); neither was exercised
  here. BURGER's ManiSkill backend draws ink as a pool of dots (`docs/burger_reproduction.md`).

## Footprint fit

`fit_footprint.py` on `flex_qs` (all 56 pressed line cases and 7 pressed turns), written to
`runs/engines/comparison/footprint_fit.json`:

| Parameters | k_radius | k_tail | turn_length (mm) | Width RMS (mm) | Tail RMS (mm) | Lead RMS (mm) | Turn angle RMS (°) | Swept IoU mean / min |
|---|---|---|---|---|---|---|---|---|
| default | 0.5 | 0.6 | 4.0 | 5.35 | 5.54 | 9.95 | 19.0 | 0.34 / 0.16 |
| fitted | 0.202 | 0.431 | 7.93 | 0.47 | 3.64 | 7.56 | 6.6 | 0.61 / 0.17 |

turn_length grid (RMS turn-angle difference): 5.0 mm 13.9°, 6.3 mm 8.7°, 7.9 mm 6.6°, 10.0 mm 10.8°, 12.6 mm 17.0°.
For comparison, the fit to wet chains c3 gives k_radius 0.686, k_tail 1.166, turn_length 15.8 mm with width RMS
4.46 mm, lead RMS 12.6 mm and swept IoU 0.38 (`runs/engines/comparison/analysis/footprint_fit_wet_c3.json`).

The remaining residual is structural: the kinematic model centres the belly on the handle axis (lead = k_radius·d),
while the flex footprint lies behind the axis (lead −2.5 to −8.2 mm), and the flex tail does not grow with depth
(4.6–8.6 mm over 2–14 mm).

The Isaac Sim and Newton tufts are not fitted. A fit needs a physical tuft whose footprint is stable across headings
and converged with resolution, and none of them is (`runs/engines/isaac_newton/analysis/`):

- Isaac Sim chains switch between splay and fold-back with the heading at d = 2–8 mm (lead −9.9 to +13.2 mm over the
  headings at d = 8 mm) and fold back with 64 instead of 16 iterations;
- Newton rods are isotropic at Δt 1 ms (lead range ≤ 2.8 mm per depth) but not converged in the solver settings:
  Δt 0.25 ms changes the width of single cases by 6.5–7.1 mm at d ≥ 6 mm, and 20 iterations fold the d = 4 mm case
  back;
- the FEM tufts (Isaac Sim 11, 21, 31 sections; Newton VBD 11, 21, 31; Newton XPBD 11, 21) depend on the heading at
  d ≥ 6–10 mm (d = 10 mm tail ranges up to −5.2 to +16.4 mm) and are not converged per case along the bristle axis:
  between 21 and 31 sections single cases change by up to 23.5 mm in lead (Isaac Sim, 40 cases at d ≥ 6 mm) and
  5.1 mm in tail (Newton VBD, 9 cases).

## Glyph replay in Isaac Sim

One glyph's brush motion from the sheet pipeline is replayed with an Isaac Sim FEM tuft
(`runs/engines/isaac_glyph/孩/`).

- Recording: `scripts/brush_sheet_student.py --char 孩 --record` (`GlyphReplayRecorder`, `glyph_replay_record.py`).
  - It is the MuJoCo run of `docs/brush_pipeline.md` → Sensed student on the sheet: paper at (6, −4) mm and 3°, 1 mm
    thicker than assumed.
  - For each of the glyph's 736 rows it stores the tool-tip site and the handle frame, in a frame on the glyph cell's
    paper top.
  - Every second row it also renders a 960 × 720 close-up: a free camera tracking the tip, 0.11 m away and 22° down.
- Replay: `isaac_glyph_replay.py`.
  - The tuft is the engine comparison's FEM tuft (3 rings, 21 sections; E 5e4 Pa, ν 0.3; 1 ms steps,
    16 iterations; contact offset 0.5 mm, rest offset 0.4 mm), scaled to the pipeline's brush: 30 mm long, 10 mm at
    the ferrule; 777 vertices, 3,240 tetrahedra; the mass scaled by volume, 0.036 kg.
  - The ferrule section's nodes follow the recorded handle frame, interpolated to 1 ms (tip linearly, frame by
    slerp). The arm is not simulated.
  - Ink: every 2 ms, the convex hull of the nodes within the contact offset is stamped into the cell's raster
    (4 px/mm).
  - The close-ups are rendered from the same camera poses (RTX, Replicator, 960 × 720). The renderer reads textures
    and material colours as linear, so they are written as the linear values of their sRGB colours.
- Video: `glyph_compare_video.py` → `compare.mp4`. MuJoCo is on the left, Isaac Sim on the right; under each, the
  glyph cell against its target.
- Figure: `engine_choice_figure.py` → `engine_choice.png`. It shows three moments of both engines and the written
  glyphs, with the reasons of the engine choice as a table.

Three replays of the same rows; the table gives the last one.

| | MuJoCo, kinematic footprint (the run) | Isaac Sim 6.2, PhysX FEM tuft (replay) |
|---|---|---|
| IoU against the target (precision / recall) | 0.704 (0.897 / 0.767) | 0.328 (0.719 / 0.375) |
| IoU over the runs | 0.70449 in all three MuJoCo runs | 0.325, 0.324, 0.328 |
| Ink area / target area | 0.855 | 0.522 |
| Wall time | 13.0 s for the glyph, the student included | 94.0 s: physics 55.2 s (666 steps/s), 368 renders 38.5 s |
| GPU memory | — | 4,446 MiB |

- The FEM tuft draws a thin line from its tip.
- Where the tuft bends sideways it leaves blobs off the stroke, the red ink in `compare_final.png`.
- No node went below the rest offset (lowest 0.400 mm).
- The rows were written by a student trained on the kinematic footprint, so they suit that model. The FEM material is
  not calibrated against a real brush.

### Calibration pattern and scheme D's rows in Isaac Sim

Canvas rows are replayed without the arm (`canvas_rows_replay.py` → `isaac_glyph_replay.py`,
`runs/engines/isaac_train/`):
- the brush identification's calibration pattern (`CalibrationPattern.default()`, 831 rows);
- scheme D's rows of 孩 鸣 义 (`rl/stroke_opt/k2_anneal/heldout_hanzi/rows`).

The tip goes to `(canvas y − 50, canvas x − 50, −depth)` mm on the glyph cell. The handle frame comes from
`ToolOrientation` at the nominal paper.

| Rows | Kinematic footprint (IoU against the target) | Isaac Sim FEM tuft | Isaac ink area / target area |
|---|---|---|---|
| 孩 | 0.981 | 0.359 | 1.14 |
| 鸣 | 0.980 | 0.273 | 1.18 |
| 义 | 0.994 | 0.370 | 0.96 |

Calibration pattern (`isaac_brush_fit.py`, `fit/`):
- The Isaac ink and the nominal footprint's ink of the pattern overlap at IoU 0.121 (19,761 against 16,130 px).
- The straight lines of the pattern come out bent to one side in Isaac Sim, by several millimetres along a 26 mm
  line (`fit/pattern.png`).
- The fit: `BrushIdentifier.fit` with each factor within [1/3, 3], narrowed to valid configs. It used 6,480 replays
  in 110 s.
  - It lowers the mismatch from 1.42 to 1.09 by shrinking the ink to 4,201 px.
  - The IoU with the Isaac ink falls to 0.051.
  - The footprint model has no sideways drift of the tip, so no factor setting reproduces the Isaac lines.

### Isaac Sim re-render of a sheet run

The calibrated glyph run of `docs/brush_pipeline.md` → Camera calibration was recorded with `--record-scene`. Isaac
Sim renders it again (`isaac_scene_render.py`, `runs/brush_pipeline/camera_calibration/calibrated_scene/scene/`):
- Scene: the 92 visible geoms, each as a USD prim of its own mesh or primitive and colour, without the MJCF importer.
  Each frame takes the recorded world poses.
- Paper: the paper raster as a dynamic texture on the paper's top face.
- Brush: the tuft is a tube from the ferrule. Lifted, it hangs straight. Pressed, it bends to the footprint's belly
  centre and lies on the paper to the footprint's tip. The ink and the bend come from the same footprint model.
- Cameras: `cam_high` at its true pose, and the tracking close-up. No physics runs.
- 945 frames in 470 s on the RTX 5090.

`scene_compare_video.py` → `render_compare.mp4`: MuJoCo on the left, Isaac Sim on the right; `cam_high` above, the
close-up below.

## Recommendation

**Robot scene: MuJoCo 3.17 on the CPU.** Of the six engines measured, it is the only one that loads the UR3 + AG-105
MJCF and the workcell unchanged, renders both cameras through EGL (0.19 ms per 640 × 480 frame), updates a paper
texture at run time through a public call (0.23 ms per 512 × 512 upload), replays bit for bit, and scales over
processes (3.7 × with 4 processes). Isaac Sim 6.2 and Newton 1.8 load the arm with its gripper only from a copy of the
MJCF written by MuJoCo: Isaac Sim's converter misplaces the meshes of the `<attach>`ed gripper, and Newton's
`add_mjcf` drops the gripper and the camera. From that copy Isaac Sim covers every pipeline step through public APIs
(render 13.7 ms per frame, a texture change visible in the next frame, arm physics on the GPU, bitwise replay of
chains); Newton renders headless at 2.1 ms per frame but changes a texture only through a private attribute. Genesis
1.4.7 loads the arm only with a working-directory workaround and has no run-time texture update; PyBullet cannot load
the MJCF.

**Brush: the kinematic footprint model, in the robot scene's MuJoCo process.** It runs 25,867 updates/s, is
deterministic and has no stability parameters. No physical tuft in any engine is a usable reference:

- the chain and rod tufts (MuJoCo, MuJoCo Warp, PyBullet, Isaac Sim PhysX articulations, Newton Cosserat rods;
  Genesis did not finish a case) switch between a radial splay and a folded-back tuft with the timestep, solver
  iterations, stiffness, friction, engine and, in Isaac Sim, the heading, and penetrate up to 7.2 mm (MuJoCo),
  1.0 mm (PyBullet), 0.71 mm (Isaac Sim) or 0.52 mm (Newton) at touchdown; where they splay, Isaac Sim chains and
  Newton rods match the MuJoCo dry-chain width within 1.5 mm;
- the wet chains with stiff cohesion and the cable variant drag a 0.1–1.3 mm line 12–26 mm behind the axis;
- the tetrahedral tufts draw a narrow stroke that widens with depth. MuJoCo's flex_qs is isotropic within 0.4 mm and
  converged in the ring count, but changes state between 11 and 21 sections and needs Δt = 0.125 ms (RTF 0.17). In
  Isaac Sim PhysX FEM and Newton VBD and XPBD the tuft bends sideways at the press into a direction that does not
  follow the heading, so lead and tail depend on the heading at d ≥ 6–10 mm, and single cases change by up to
  23.5 mm (Isaac Sim) and 5.1 mm (Newton VBD) between 21 and 31 sections. Newton VBD is converged in timestep and
  iterations; Isaac Sim FEM repeats are never bitwise equal, and Newton VBD worlds of one batch end 1.2–1.3 mm
  apart.

The fit to the flex tuft (k_radius 0.202, k_tail 0.431, turn_length 7.9 mm) halves the width and turn residuals and
raises the swept-ink IoU from 0.34 to 0.61, but the flex material (E 5e4 Pa, ν 0.3, isotropic) is not calibrated
against a real brush, and the kinematic model cannot place the footprint behind the axis (lead residual 7.6 mm). The
default parameters stay in use until a footprint measurement of the real brush is available; the fitted values are a
physically motivated alternative (narrower belly, longer turn) to compare against.

**GPU batching: the Newton environment (`third_party/engines/newton`).** It is the upgrade path when many
environments must run in parallel. It holds MuJoCo Warp, which runs the same MJCF as MuJoCo and matches MuJoCo CPU
(Newton solver) to 7.4e-7 m on the dry-chain tuft (13,195 world-steps/s at 64 worlds and 30,239 at 256 worlds within
1,034 MiB), and Newton's native solvers, whose own tufts run 125,419 / 223,573 (Cosserat rods) and 60,400 / 120,465
(VBD FEM) world-steps/s at 64 / 256 worlds within 962 MiB on an idle GPU, next to a headless GPU camera (2.1 ms per
640 × 480 frame) in the same process. The rates are not a speed-up on one model: MuJoCo Warp solves the 1,083-DOF
chain MJCF with the MuJoCo constraint solver (CG), Newton VBD 396 rod-jointed bodies or a 407-particle mesh, and
neither engine was measured on a batched robot scene. For the robot scene Newton needs the MuJoCo-written MJCF and
cameras added in code, and it has no public texture-update path. Isaac Sim runs one tuft per Kit
process at 522–753 steps/s (Isaac Lab, which batches environments on Isaac Sim, was not installed).

**Isaac Sim 6.2 costs:** a 23.8 GB environment (99 s install with downloads) under the NVIDIA Omniverse License
Agreement, accepted through `OMNI_KIT_ACCEPT_EULA=YES` on every run; 3.4–4.1 s of Kit start-up per process; 2,784 MiB
of GPU memory for Kit before any physics, 2,892–4,342 MiB per tuft process and about 7.5 GB RSS; FEM runs that do not
repeat (0.49 mm apart in the same case); and workarounds for the MJCF import (MuJoCo-written copy with absolute mesh
paths, "physx" physics variant), for FEM units (a millimetre stage, because PhysX skips small tetrahedra in metres)
and for driving (nodal kinematic targets, because attachments to kinematic bodies do not follow them on the GPU
pipeline; one articulation per bristle under the 64-link limit).

**If fidelity mattered more:** a physical tuft first needs a model that is stable across headings and converged with
resolution before it can be calibrated against real strokes; none of the chain, rod or tetrahedral models in MuJoCo,
Isaac Sim or Newton is. Coupling a tuft to the robot scene means a second simulator or a custom ink interface,
because the arm stays position-controlled and the brush has no collision in the robot scene.

**If throughput mattered more:** keep the kinematic footprint and batch the robot scene on the GPU (above); a
physical tuft per environment would cost 323–1,372 steps/s per CPU process (MuJoCo), 118–206 steps/s per world
(MuJoCo Warp) or 471–873 steps/s per world at 256 worlds (Newton), against 25,867 kinematic updates/s.

## Reproduction

From the repository root (the project `.venv`; `PYTHONPATH` = repository root; engine environments from
`bash scripts/setup_engine_envs.sh genesis pybullet newton isaacsim`; every Isaac Sim run needs
`OMNI_KIT_ACCEPT_EULA=YES`):

```bash
PYTHON=.venv/bin/python bash experiments/engine_compare/run_mujoco_grid.sh      # runs/engines/comparison/mujoco/{full,reduced,sens}
PYTHON=.venv/bin/python bash experiments/engine_compare/run_flex_grid.sh        # flex grid and full/flex_qs
.venv/bin/python experiments/engine_compare/kinematic_bench.py --cases full --out runs/engines/comparison/kinematic/default
.venv/bin/python experiments/engine_compare/analyze_engines.py --out runs/engines/comparison/analysis \
    --label mujoco_flex_qs=runs/engines/comparison/mujoco/full/flex_qs   # one --label per trace directory
.venv/bin/python experiments/engine_compare/fit_footprint.py --physical runs/engines/comparison/mujoco/full/flex_qs \
    --label mujoco_flex_qs --out runs/engines/comparison/footprint_fit.json
MUJOCO_GL=egl .venv/bin/python experiments/engine_compare/mujoco_pipeline_check.py --out runs/engines/comparison/mujoco_pipeline
third_party/engines/newton/.venv/bin/python experiments/engine_compare/mujoco_warp_bench.py traces --variant dry \
    --out runs/engines/comparison/mujoco_warp/dry_cg
third_party/engines/newton/.venv/bin/python experiments/engine_compare/mujoco_warp_bench.py batch --variant dry \
    --nworld 1 64 256 --out runs/engines/comparison/mujoco_warp/batch
third_party/engines/pybullet/.venv/bin/python experiments/engine_compare/pybullet_bench.py --out runs/engines/comparison/pybullet/dry --workers 2
third_party/engines/pybullet/.venv/bin/python experiments/engine_compare/pybullet_pipeline_check.py --out runs/engines/comparison/pybullet/pipeline
third_party/engines/genesis/.venv/bin/python experiments/engine_compare/genesis_bench.py --backend cpu --mujoco-compatibility \
    --cases reduced --out runs/engines/comparison/genesis/cpu
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl third_party/engines/genesis/.venv/bin/python \
    experiments/engine_compare/genesis_pipeline_check.py --out runs/engines/comparison/genesis/pipeline

ISAAC="env OMNI_KIT_ACCEPT_EULA=YES third_party/engines/isaacsim/.venv/bin/python"
$ISAAC experiments/engine_compare/isaac_bench.py traces --variant chains --cases full \
    --out runs/engines/isaac/traces/chains/full                     # also --cases reduced / sensitivity
$ISAAC experiments/engine_compare/isaac_bench.py traces --variant fem --fem-layers 21 --cases full \
    --out runs/engines/isaac/traces/fem_r3_l21/full                 # --fem-layers 11, 21, 31
$ISAAC experiments/engine_compare/isaac_bench.py traces --variant chains --cases sensitivity \
    --position-iterations 64 --out runs/engines/isaac/traces/chains_it64/sensitivity   # or --timestep 0.0005
$ISAAC experiments/engine_compare/isaac_bench.py throughput --variant chains \
    --out runs/engines/isaac_newton/throughput/isaac
$ISAAC experiments/engine_compare/isaac_bench.py throughput --variant chains --device cpu \
    --out runs/engines/isaac_newton/throughput/isaac
$ISAAC experiments/engine_compare/isaac_bench.py throughput --variant fem --fem-layers 11 \
    --out runs/engines/isaac_newton/throughput/isaac              # and --fem-layers 21
$ISAAC experiments/engine_compare/isaac_pipeline_check.py --out runs/engines/isaac/pipeline
MUJOCO_GL=egl .venv/bin/python scripts/brush_sheet_student.py --char 孩 --out runs/engines/isaac_glyph/孩 --record
$ISAAC experiments/engine_compare/isaac_glyph_replay.py --replay runs/engines/isaac_glyph/孩
.venv/bin/python experiments/engine_compare/glyph_compare_video.py --replay runs/engines/isaac_glyph/孩
.venv/bin/python experiments/engine_compare/engine_choice_figure.py --replay runs/engines/isaac_glyph/孩
T=runs/engines/isaac_train
.venv/bin/python experiments/engine_compare/canvas_rows_replay.py --out $T/pattern --pattern --every 100000
for c in 孩 鸣 义; do .venv/bin/python experiments/engine_compare/canvas_rows_replay.py --out $T/nominal_rows/$c \
    --rows runs/brush_learning/six_axis/rl/stroke_opt/k2_anneal/heldout_hanzi/rows/ma_shan_zheng_$c.npy \
    --glyph ma_shan_zheng:$c; done
for d in pattern nominal_rows/孩 nominal_rows/鸣 nominal_rows/义; do $ISAAC experiments/engine_compare/isaac_glyph_replay.py \
    --replay $T/$d; done
.venv/bin/python experiments/engine_compare/isaac_brush_fit.py --pattern $T/pattern --out $T/fit

NEWTON=third_party/engines/newton/.venv/bin/python
$NEWTON experiments/engine_compare/newton_bench.py traces --variant rods --cases full \
    --out runs/engines/newton/traces/rods_full
$NEWTON experiments/engine_compare/newton_bench.py traces --variant vbd_fem --cases full \
    --out runs/engines/newton/traces/vbd_fem_r3_l11_full
$NEWTON experiments/engine_compare/newton_bench.py traces --variant xpbd_fem --cases full \
    --out runs/engines/newton/traces/xpbd_fem_r3_l11_full
$NEWTON experiments/engine_compare/newton_bench.py traces --variant vbd_fem --layers 21 --cases reduced \
    --out runs/engines/newton/traces/vbd_fem_r3_l21              # --layers 31; xpbd_fem --layers 21
$NEWTON experiments/engine_compare/newton_bench.py traces --variant rods --rod-contact --cases reduced \
    --out runs/engines/newton/traces/rods_rodcontact             # rods_dt0.25: --timestep 2.5e-4, no --rod-contact
$NEWTON experiments/engine_compare/newton_bench.py traces --variant rods --cases sensitivity --timestep 2.5e-4 \
    --iterations 10 --out runs/engines/newton/grid/rods_dt0.25_it10    # solver grid of the sensitivity table
$NEWTON experiments/engine_compare/newton_bench.py traces --variant rods --cases sensitivity \
    --out runs/engines/isaac_newton/throughput/newton_traces/rods     # also vbd_fem, xpbd_fem
$NEWTON experiments/engine_compare/newton_bench.py batch --variant rods --nworld 256 \
    --out runs/engines/isaac_newton/throughput/newton_batch_n256   # one process per world count; also vbd_fem
$NEWTON experiments/engine_compare/newton_pipeline_check.py --out runs/engines/newton/pipeline
$NEWTON experiments/engine_compare/newton_pipeline_check.py --replay-variant vbd_fem \
    --out runs/engines/newton/pipeline_replay_vbd_fem

.venv/bin/python experiments/engine_compare/analyze_engines.py --out runs/engines/isaac_newton/analysis/full \
    --label kinematic_default=runs/engines/comparison/kinematic/default \
    --label mujoco_dry=runs/engines/comparison/mujoco/full/dry \
    --label mujoco_flex_qs=runs/engines/comparison/mujoco/full/flex_qs \
    --label isaac_chains=runs/engines/isaac/traces/chains/full \
    --label isaac_fem_r3_l11=runs/engines/isaac/traces/fem_r3_l11/full \
    --label isaac_fem_r3_l21=runs/engines/isaac/traces/fem_r3_l21/full \
    --label isaac_fem_r3_l31=runs/engines/isaac/traces/fem_r3_l31/full \
    --label newton_rods=runs/engines/newton/traces/rods_full \
    --label newton_vbd_fem_r3_l11=runs/engines/newton/traces/vbd_fem_r3_l11_full \
    --label newton_xpbd_fem_r3_l11=runs/engines/newton/traces/xpbd_fem_r3_l11_full
.venv/bin/python experiments/engine_compare/analyze_engines.py --out runs/engines/isaac_newton/analysis/reduced \
    --label mujoco_flex_r3_l21=runs/engines/comparison/mujoco/flex_grid/reduced_r3_l21_m0.019_dt0.000125 \
    --label newton_vbd_fem_r3_l21=runs/engines/newton/traces/vbd_fem_r3_l21   # one --label per reduced trace directory
```

`runs/engines/isaac_newton/analysis/full/footprint_maps.png` stacks the `<variant>_maps.png` rows of that directory
with `footprint_images.tile(images, 1)`. The heading ranges, resolution differences and press directions come from
the per-case rows of the analysis JSON files and the traces (`runs/engines/isaac_newton/analysis/helpers/`).
