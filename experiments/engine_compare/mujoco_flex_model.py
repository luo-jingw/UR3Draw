"""MJCF of a continuum tuft: a tapered tetrahedral MuJoCo flex (linear elasticity) pinned to a slide-joint handle.

The tuft is a cohesive soft solid of the shared tuft length and ferrule radius: `layers` cross-sections from the
ferrule (z = 0) to the tip (z = −length), each a disc of concentric vertex rings (1 + 6 + 12 + ... vertices, Delaunay
triangles) with radius
r(s) = tip_radius + (ferrule_radius − tip_radius)(1 − s^1.5), s = 0 at the ferrule and 1 at the tip. Every triangular
prism between two layers is split into three tetrahedra by vertex order, so neighbouring prisms share faces. The
ferrule layer is pinned to the handle. Vertex spheres of `vertex_radius` collide with the plane only.

MuJoCo 3.17 integrates flex elasticity implicitly only with integrator "discrete", which needs solver "CG" for a flex
attached to a moving body. Gravity is off: the mass is scaled up for a stable 1 ms step and the run is quasi-static.

The handle is driven like the bristle tuft (`mujoco_tuft_model`): slide-joint qpos and qvel written before every step.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay

from experiments.engine_compare.scenario import TuftGeometry

@dataclass(frozen=True)
class FlexTuftOptions:
    section_rings: int             # vertex rings per cross-section (1 + 3 n (n + 1) vertices)
    layers: int                    # cross-sections including ferrule and tip
    tip_radius: float              # m
    vertex_radius: float           # m, collision sphere of each vertex
    young: float                   # Pa
    poisson: float
    elastic_damping: float         # flex elasticity damping
    total_mass: float              # kg, spread over the vertices
    friction: float
    timestep: float                # s
    solref_timeconst: float        # s
    solimp: tuple[float, float, float]
    solver_iterations: int         # CG iterations; the default 100 under-converges the M+K solve and MuJoCo resets


def section_columns(rings: int) -> int:
    """Vertices per cross-section: the centre plus rings of 6, 12, ... vertices."""
    return 1 + 3 * rings * (rings + 1)


def section_points(rings: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit-radius disc: centre plus ring k of 6k points at radius k / rings, and its Delaunay triangles."""
    pts = [np.zeros(2)]
    for k in range(1, rings + 1):
        for j in range(6 * k):
            a = 2.0 * np.pi * j / (6 * k)
            pts.append(k / rings * np.array([np.cos(a), np.sin(a)]))
    points = np.array(pts)
    return points, Delaunay(points).simplices


def flex_mesh(tuft: TuftGeometry, options: FlexTuftOptions) -> tuple[np.ndarray, np.ndarray]:
    """(V, 3) vertices in the handle frame (layer-major: vertex = layer * columns + column), (E, 4) tetrahedra."""
    unit, tris = section_points(options.section_rings)
    columns = len(unit)
    ferrule = max(tuft.ring_radii) + tuft.bristle_radius
    verts: list[np.ndarray] = []
    for layer in range(options.layers):
        s = layer / (options.layers - 1)
        radius = options.tip_radius + (ferrule - options.tip_radius) * (1.0 - s ** 1.5)
        for p in unit:
            verts.append(np.array([radius * p[0], radius * p[1], -s * tuft.length]))
    tets: list[list[int]] = []
    for layer in range(options.layers - 1):
        lo = layer * columns
        hi = lo + columns
        for tri in tris:
            a, b, c = sorted(int(v) for v in tri)
            pa, pb, pc = a + lo, b + lo, c + lo
            qa, qb, qc = a + hi, b + hi, c + hi
            tets.extend([[pa, pb, pc, qc], [pa, pb, qb, qc], [pa, qa, qb, qc]])
    verts_arr = np.array(verts)
    tets_arr = np.array(tets)
    # Orient every tetrahedron positively.
    for e in tets_arr:
        v = verts_arr[e]
        if np.linalg.det(np.stack([v[1] - v[0], v[2] - v[0], v[3] - v[0]])) < 0:
            e[[2, 3]] = e[[3, 2]]
    return verts_arr, tets_arr


def build_flex_mjcf(tuft: TuftGeometry, options: FlexTuftOptions, handle_start: np.ndarray) -> str:
    verts, tets = flex_mesh(tuft, options)
    hx, hy, hz = (float(v) for v in handle_start)
    mu = options.friction
    point = " ".join(f"{v:.6g}" for v in verts.reshape(-1))
    element = " ".join(str(int(i)) for i in tets.reshape(-1))
    pinned = " ".join(str(i) for i in range(section_columns(options.section_rings)))
    si = options.solimp
    return "\n".join([
        '<mujoco model="flex_tuft">',
        f'  <option timestep="{options.timestep}" integrator="discrete" solver="CG" '
        f'iterations="{options.solver_iterations}" cone="elliptic" gravity="0 0 0"/>',
        '  <size memory="64M"/>',
        '  <worldbody>',
        f'    <geom name="paper" type="plane" size="0.1 0.1 0.01" friction="{mu} 0.005 0.0001"/>',
        f'    <body name="handle" pos="{hx} {hy} {hz}">',
        '      <joint name="handle_x" type="slide" axis="1 0 0"/>',
        '      <joint name="handle_y" type="slide" axis="0 1 0"/>',
        '      <joint name="handle_z" type="slide" axis="0 0 1"/>',
        '      <inertial pos="0 0 0.02" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>',
        f'      <flexcomp name="tuft" type="direct" dim="3" point="{point}" element="{element}" '
        f'radius="{options.vertex_radius}" mass="{options.total_mass}" rgba="0.15 0.1 0.08 1">',
        f'        <contact condim="3" friction="{mu} 0.005 0.0001" solref="{options.solref_timeconst} 1" '
        f'solimp="{si[0]} {si[1]} {si[2]}" selfcollide="none" contype="1" conaffinity="1"/>',
        f'        <elasticity young="{options.young}" poisson="{options.poisson}" damping="{options.elastic_damping}"/>',
        f'        <pin id="{pinned}"/>',
        '      </flexcomp>',
        '    </body>',
        '  </worldbody>',
        '</mujoco>',
    ])


def flex_options(timestep: float, stiffness_scale: float, friction: float, section_rings: int, layers: int,
                 poisson: float, total_mass: float) -> FlexTuftOptions:
    """Continuum tuft: Young's modulus 5e4 Pa x scale, mass-scaled total mass (kg), tip radius 1 mm.

    The wave speed sqrt(E / rho) must stay well above the 4 cm/s drag for a quasi-static run, and MuJoCo's discrete
    integrator needs about wave speed x timestep <= 0.15 x element size to converge (otherwise bad-qacc resets)."""
    return FlexTuftOptions(section_rings=section_rings, layers=layers, tip_radius=0.001, vertex_radius=0.0004,
                           young=5e4 * stiffness_scale, poisson=poisson, elastic_damping=0.0, total_mass=total_mass,
                           friction=friction, timestep=timestep, solref_timeconst=2.0 * timestep,
                           solimp=(0.99, 0.999, 0.0005), solver_iterations=200)
