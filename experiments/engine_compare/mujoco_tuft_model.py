"""MJCF of the shared bristle tuft: a handle on three slide joints with one chain of capsules per bristle above a
paper plane.

The handle is driven kinematically: before every step the caller writes the handle joints' qpos and qvel from the
path (slide-joint qpos is the offset from `handle_start`). A mocap handle is not used because a mocap body moves
without velocity, so contact friction, a velocity-level constraint, never acts against the drag.

Bristle joint models (`joint_model`):
- "ball": one ball joint per segment with joint stiffness, damping and armature (passive spring towards the
  straight rest shape);
- "cable": ball joints without joint springs; bending and twisting from MuJoCo's `mujoco.elasticity.cable` plugin
  (Young's and shear modulus of a circular rod of the capsule radius).

Optional cohesion (`cohesion_stiffness` > 0) models the wet tuft: spatial tendon springs with rest length at the
rest shape join the nodes of neighbouring bristles at the same segment level (ring neighbours, the two nearest
bristles of the next inner ring, and the diameters of the innermost ring).

Bristle capsules collide only with the plane (contype 2, conaffinity 1 against the plane's 1 / 1), so bristles do not
collide with each other. The same MJCF is used by every engine that reads MJCF (MuJoCo, MuJoCo Warp, Genesis).
"""

from dataclasses import dataclass

import numpy as np

from experiments.engine_compare.scenario import BristleDynamics, TuftGeometry


@dataclass(frozen=True)
class MujocoTuftOptions:
    joint_model: str               # "ball" or "cable"
    timestep: float                # s
    integrator: str                # MuJoCo integrator name, e.g. "implicitfast"
    cable_young: float             # Pa, cable plugin only
    cable_shear: float             # Pa, cable plugin only
    solref_timeconst: float        # s, contact time constant
    solimp: tuple[float, float, float]  # contact impedance (d0, dwidth, width)
    noslip_iterations: int
    cohesion_stiffness: float      # N/m per tendon, 0 = dry tuft without tendons
    cohesion_damping: float        # N s/m per tendon


def bristle_body_name(bristle: int, segment: int) -> str:
    return f"b{bristle:02d}_s{segment:02d}"


def node_site_name(bristle: int, node: int) -> str:
    return f"n{bristle:02d}_{node:02d}"


def cohesion_pairs(tuft: TuftGeometry) -> list[tuple[int, int]]:
    """Bristle index pairs joined by cohesion tendons."""
    pairs: list[tuple[int, int]] = []
    start = 0
    ring_ids: list[list[int]] = []
    for count in tuft.ring_counts:
        ring_ids.append(list(range(start, start + count)))
        start += count
    bases, _ = tuft.bristle_lines()
    angles = np.arctan2(bases[:, 1], bases[:, 0])
    for ring, ids in enumerate(ring_ids):
        count = len(ids)
        for k in range(count):
            pairs.append((ids[k], ids[(k + 1) % count]))
        if ring == 0:
            for k in range(count // 2):
                pairs.append((ids[k], ids[k + count // 2]))
        else:
            inner = ring_ids[ring - 1]
            for b in ids:
                gap = np.abs(np.angle(np.exp(1j * (angles[inner] - angles[b]))))
                for j in np.argsort(gap)[:2]:
                    pairs.append((inner[int(j)], b))
    return pairs


def build_tuft_mjcf(tuft: TuftGeometry, dynamics: BristleDynamics, options: MujocoTuftOptions,
                    handle_start: np.ndarray) -> str:
    """MJCF text of the tuft with the handle (ferrule centre) at `handle_start`."""
    bases, tips = tuft.bristle_lines()
    mu = dynamics.friction
    lines: list[str] = []
    add = lines.append
    add('<mujoco model="bristle_tuft">')
    add('  <compiler angle="radian" autolimits="true"/>')
    add(f'  <option timestep="{options.timestep}" integrator="{options.integrator}" cone="elliptic" '
        f'gravity="0 0 -9.81" noslip_iterations="{options.noslip_iterations}"/>')
    add('  <size memory="64M"/>')
    add('  <visual><global offwidth="640" offheight="480"/></visual>')
    add('  <default>')
    add(f'    <geom contype="2" conaffinity="1" condim="3" friction="{mu} 0.005 0.0001" '
        f'solref="{options.solref_timeconst} 1" solimp="{options.solimp[0]} {options.solimp[1]} {options.solimp[2]}" '
        'rgba="0.15 0.1 0.08 1"/>')
    add('  </default>')
    add('  <worldbody>')
    add('    <light pos="0 0 0.5" dir="0 0 -1"/>')
    add(f'    <geom name="paper" type="plane" size="0.1 0.1 0.01" contype="1" conaffinity="1" '
        f'friction="{mu} 0.005 0.0001" rgba="0.95 0.93 0.88 1"/>')
    hx, hy, hz = (float(v) for v in handle_start)
    add(f'    <body name="handle" pos="{hx} {hy} {hz}" gravcomp="1">')
    for axis_name, axis in (("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")):
        add(f'      <joint name="handle_{axis_name}" type="slide" axis="{axis}"/>')
    add('      <inertial pos="0 0 0.02" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>')
    add('      <geom name="handle_visual" type="cylinder" size="0.005 0.02" pos="0 0 0.02" contype="0" '
        'conaffinity="0" mass="0" rgba="0.55 0.35 0.2 1"/>')
    stiffness = dynamics.bend_stiffness if options.joint_model == "ball" else 0.0
    for b in range(len(bases)):
        step = (tips[b] - bases[b]) / tuft.segments
        sx, sy, sz = (float(v) for v in step)
        indent = "      "
        for s in range(tuft.segments):
            pos = bases[b] if s == 0 else step
            px, py, pz = (float(v) for v in pos)
            add(f'{indent}<body name="{bristle_body_name(b, s)}" pos="{px} {py} {pz}">')
            if options.joint_model == "cable":
                add(f'{indent}  <plugin instance="cable{b:02d}"/>')
            add(f'{indent}  <joint name="{bristle_body_name(b, s)}_j" type="ball" stiffness="{stiffness}" '
                f'damping="{dynamics.bend_damping}" armature="{dynamics.joint_armature}"/>')
            add(f'{indent}  <geom type="capsule" fromto="0 0 0 {sx} {sy} {sz}" size="{tuft.bristle_radius}" '
                f'mass="{dynamics.segment_mass}"/>')
            add(f'{indent}  <site name="{node_site_name(b, s)}" pos="0 0 0"/>')
            if s == tuft.segments - 1:
                add(f'{indent}  <site name="{node_site_name(b, s + 1)}" pos="{sx} {sy} {sz}"/>')
            indent += "  "
        for s in range(tuft.segments - 1, -1, -1):
            indent = "      " + "  " * s
            add(f'{indent}</body>')
    add('    </body>')
    add('  </worldbody>')
    if options.cohesion_stiffness > 0.0:
        add('  <tendon>')
        for b1, b2 in cohesion_pairs(tuft):
            for node in range(1, tuft.segments + 1):
                add(f'    <spatial stiffness="{options.cohesion_stiffness}" damping="{options.cohesion_damping}">'
                    f'<site site="{node_site_name(b1, node)}"/><site site="{node_site_name(b2, node)}"/></spatial>')
        add('  </tendon>')
    if options.joint_model == "cable":
        add('  <extension><plugin plugin="mujoco.elasticity.cable">')
        for b in range(len(bases)):
            add(f'    <instance name="cable{b:02d}">')
            add('      <config key="twist" value="{:g}"/>'.format(options.cable_shear))
            add('      <config key="bend" value="{:g}"/>'.format(options.cable_young))
            add('      <config key="vmax" value="0"/>')
            add('    </instance>')
        add('  </plugin></extension>')
    add('</mujoco>')
    return "\n".join(lines)
