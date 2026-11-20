"""Newton 1.8 models of the shared bristle tuft: Cosserat rods (`add_rod`) and a tetrahedral soft solid
(`add_soft_mesh`), each with a kinematic ferrule driven along `HandlePath`.

Variants:
- "rods": one rod per bristle from `TuftGeometry.bristle_lines()`. Each rod has `segments` dynamic capsule segments
  plus one kinematic anchor segment of the same length above the ferrule point, so the first rod joint sits at the
  ferrule like the first ball joint of the MuJoCo chain. The rod is built from section rigidities so that Newton's
  per-joint stiffness R / L_dual reproduces `BristleDynamics.bend_stiffness` per joint:
  EI = GJ = bend_stiffness x segment length (twist as stiff as bending, like the isotropic MuJoCo ball joint);
  E = EI / (pi r^4 / 4); EA = E pi r^2; kGA = 0.9 E / (2 (1 + nu)) pi r^2.
  `SolverVBD` (AVBD for rigid bodies) does not support joint armature, so the armature of `BristleDynamics` is added
  to every segment's rotational inertia instead.
- "vbd_fem" / "xpbd_fem": the tetrahedral tuft of `mujoco_flex_model.flex_mesh`, Lame parameters from Young's
  modulus and Poisson's ratio (mu = E / (2 (1 + nu)), lambda = E nu / ((1 + nu)(1 - 2 nu))), mass spread by a uniform
  density so that the whole mesh weighs `total_mass`; the ferrule-layer vertices have zero mass (kinematic).

The paper is a ground plane at z = 0 added by the caller (it is shared by every replicated world). Model
construction happens at the handle start of the case (`HandlePath.position(0)`); the caller moves the kinematic
bodies or particles by the path offset from that start.
"""

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from experiments.engine_compare.mujoco_flex_model import flex_mesh, flex_options, section_columns
from experiments.engine_compare.scenario import BristleDynamics, TuftGeometry

ROD_VARIANTS: tuple[str, ...] = ("rods",)
FEM_VARIANTS: tuple[str, ...] = ("vbd_fem", "xpbd_fem")
SHEAR_CORRECTION = 0.9          # Newton's circular-section transverse shear factor k in kGA
PLANE_COLLISION_GROUP = 1       # positive group: collides with every negative group


@dataclass(frozen=True)
class NewtonRunOptions:
    """Engine settings of one Newton tuft run."""

    timestep: float                # s
    iterations: int                # solver iterations per step
    contact_ke: float              # N/m, normal contact stiffness against the plane
    contact_kd: float              # N s/m, normal contact damping against the plane
    contact_gap: float             # m, contact detection distance beyond touching
    gravity: bool                  # gravity -9.81 m/s^2 along z, else off
    rod_contact: bool              # rods: capsule contact between different bristles
    rod_poisson: float             # rods: Poisson's ratio for the shear rigidity
    section_rings: int             # FEM: vertex rings per cross-section
    layers: int                    # FEM: cross-sections including ferrule and tip
    young: float                   # FEM: Pa
    poisson: float                 # FEM
    tet_damping: float             # FEM: k_damp of every tetrahedron
    total_mass: float              # FEM: kg of the whole mesh (mass-scaled like MuJoCo flex_qs)
    vertex_radius: float           # FEM: m, particle contact radius
    xpbd_relaxation: float         # xpbd_fem: SolverXPBD soft_body_relaxation (Jacobi under-relaxation)
    friction_epsilon: float        # VBD: friction smoothing (velocity threshold, m/s)


@dataclass(frozen=True)
class RodMaterial:
    """Section rigidities of one bristle and the per-joint stiffness Newton derives from them."""

    segment_length: float          # m
    young: float                   # Pa, E = EI / I
    bend_rigidity: float           # N m^2, EI
    twist_rigidity: float          # N m^2, GJ
    stretch_rigidity: float        # N, EA
    shear_rigidity: float          # N, kGA
    joint_bend_stiffness: float    # N m / rad, EI / L
    joint_stretch_stiffness: float # N / m, EA / L


@dataclass(frozen=True)
class NewtonTuft:
    """Index maps of one tuft inside one world of a finalized model (indices local to the world's copy)."""

    variant: str
    kinematic_index: np.ndarray    # rods: anchor body ids (n_bristles,); FEM: ferrule particle ids (columns,)
    kinematic_rest_q: np.ndarray   # rods: (n_bristles, 7) anchor transforms; FEM: (columns, 3) positions; world m
    segment_body: np.ndarray       # rods: (n_bristles, segments) dynamic segment body ids; FEM: empty
    segment_half_length: np.ndarray  # rods: (n_bristles,) m, half the segment length; FEM: empty
    node_particle: np.ndarray      # FEM: (columns, layers) particle ids; rods: empty
    body_count: int                # bodies of one world's copy
    particle_count: int            # particles of one world's copy
    rod_materials: tuple[RodMaterial, ...]
    fem_mu: float                  # Pa, FEM first Lame parameter (0 for rods)
    fem_lambda: float              # Pa, FEM second Lame parameter
    fem_density: float             # kg / m^3
    fem_dynamic_mass: float        # kg, mass of the non-kinematic vertices

    def is_rods(self) -> bool:
        return self.variant in ROD_VARIANTS

    def node_positions(self, body_q: np.ndarray, particle_q: np.ndarray, world: int) -> np.ndarray:
        """Trace node layout of one world: rods (n_bristles, segments + 1, 3); FEM (columns, layers, 3)."""
        if self.is_rods():
            q = body_q[self.segment_body + world * self.body_count]          # (n, s, 7)
            axis = quat_rotate_z(q[..., 3:7])                                 # (n, s, 3) local +z in world
            half = self.segment_half_length[:, None, None]
            starts = q[..., :3] - axis * half
            tip = q[:, -1, :3] + axis[:, -1] * self.segment_half_length[:, None]
            return np.concatenate([starts, tip[:, None, :]], axis=1)
        return particle_q[self.node_particle + world * self.particle_count]


def quat_rotate_z(q: np.ndarray) -> np.ndarray:
    """(..., 3) image of the unit z axis under quaternions (..., 4) in Warp's (x, y, z, w) order."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)


def rod_material(segment_length: float, radius: float, bend_stiffness: float, poisson: float) -> RodMaterial:
    """Section rigidities whose Newton per-joint stiffness (R / L) equals `bend_stiffness` in bend and twist."""
    bend_rigidity = bend_stiffness * segment_length
    young = bend_rigidity / (np.pi * radius ** 4 / 4.0)
    area = np.pi * radius ** 2
    stretch_rigidity = young * area
    shear_rigidity = SHEAR_CORRECTION * young / (2.0 * (1.0 + poisson)) * area
    return RodMaterial(segment_length=segment_length, young=young, bend_rigidity=bend_rigidity,
                       twist_rigidity=bend_rigidity, stretch_rigidity=stretch_rigidity,
                       shear_rigidity=shear_rigidity, joint_bend_stiffness=bend_rigidity / segment_length,
                       joint_stretch_stiffness=stretch_rigidity / segment_length)


def lame_parameters(young: float, poisson: float) -> tuple[float, float]:
    """(mu, lambda) in Pa."""
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return mu, lam


def tet_volumes(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v = verts[tets]
    return np.abs(np.linalg.det(np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=1))) / 6.0


def plane_shape_config(dynamics: BristleDynamics, options: NewtonRunOptions) -> newton.ModelBuilder.ShapeConfig:
    """Contact material of the paper plane."""
    return newton.ModelBuilder.ShapeConfig(mu=dynamics.friction, ke=options.contact_ke, kd=options.contact_kd,
                                           gap=options.contact_gap, collision_group=PLANE_COLLISION_GROUP)


def gravity_vector(options: NewtonRunOptions) -> tuple[float, float, float]:
    return (0.0, 0.0, -9.81) if options.gravity else (0.0, 0.0, 0.0)


def build_newton_tuft(builder: newton.ModelBuilder, variant: str, tuft: TuftGeometry, dynamics: BristleDynamics,
                      options: NewtonRunOptions, handle_start: np.ndarray) -> NewtonTuft:
    """Adds the tuft of `variant` to `builder` (one world, without the plane) with the ferrule at `handle_start`."""
    if variant in ROD_VARIANTS:
        return build_rods(builder, variant, tuft, dynamics, options, handle_start)
    if variant in FEM_VARIANTS:
        return build_fem(builder, variant, tuft, dynamics, options, handle_start)
    raise ValueError(f"unknown Newton variant {variant}")


def build_rods(builder: newton.ModelBuilder, variant: str, tuft: TuftGeometry, dynamics: BristleDynamics,
               options: NewtonRunOptions, handle_start: np.ndarray) -> NewtonTuft:
    bases, tips = tuft.bristle_lines()
    anchors: list[int] = []
    segments: list[list[int]] = []
    materials: list[RodMaterial] = []
    halves: list[float] = []
    body_start = builder.body_count
    for b in range(len(bases)):
        step = (tips[b] - bases[b]) / tuft.segments
        length = float(np.linalg.norm(step))
        material = rod_material(length, tuft.bristle_radius, dynamics.bend_stiffness, options.rod_poisson)
        points = np.array([handle_start + bases[b] + k * step for k in range(-1, tuft.segments + 1)])
        rod = newton.Rod(points, radius=tuft.bristle_radius, stretch_rigidity=material.stretch_rigidity,
                         shear_rigidity=material.shear_rigidity, bend_rigidity=material.bend_rigidity,
                         twist_rigidity=material.twist_rigidity)
        group = -(b + 2) if options.rod_contact else -1
        cfg = newton.ModelBuilder.ShapeConfig(mu=dynamics.friction, ke=options.contact_ke, kd=options.contact_kd,
                                              gap=options.contact_gap, collision_group=group)
        bodies, _ = builder.add_rod(rod=rod, cfg=cfg, bend_damping=dynamics.bend_damping, label=f"bristle{b:02d}")
        anchor = bodies[0]
        builder.body_mass[anchor] = 0.0
        builder.body_inv_mass[anchor] = 0.0
        builder.body_inertia[anchor] = wp.mat33(0.0)
        builder.body_inv_inertia[anchor] = wp.mat33(0.0)
        for shape in builder.body_shapes[anchor]:
            builder.shape_collision_group[shape] = 0
        for body in bodies[1:]:
            inertia = np.array(builder.body_inertia[body], dtype=np.float64).reshape(3, 3)
            inertia = inertia * (dynamics.segment_mass / builder.body_mass[body]) + dynamics.joint_armature * np.eye(3)
            builder.body_mass[body] = dynamics.segment_mass
            builder.body_inv_mass[body] = 1.0 / dynamics.segment_mass
            builder.body_inertia[body] = wp.mat33(*inertia.reshape(-1))
            builder.body_inv_inertia[body] = wp.mat33(*np.linalg.inv(inertia).reshape(-1))
        anchors.append(anchor)
        segments.append(list(bodies[1:]))
        materials.append(material)
        halves.append(0.5 * length)
    rest = np.array([np.array(builder.body_q[a], dtype=np.float64) for a in anchors])
    return NewtonTuft(
        variant=variant, kinematic_index=np.array(anchors) - body_start, kinematic_rest_q=rest,
        segment_body=np.array(segments) - body_start, segment_half_length=np.array(halves),
        node_particle=np.zeros((0, 0), dtype=np.int64), body_count=builder.body_count - body_start,
        particle_count=0, rod_materials=tuple(materials), fem_mu=0.0, fem_lambda=0.0, fem_density=0.0,
        fem_dynamic_mass=0.0,
    )


def build_fem(builder: newton.ModelBuilder, variant: str, tuft: TuftGeometry, dynamics: BristleDynamics,
              options: NewtonRunOptions, handle_start: np.ndarray) -> NewtonTuft:
    mesh_options = flex_options(options.timestep, 1.0, dynamics.friction, options.section_rings, options.layers,
                                options.poisson, options.total_mass)
    verts, tets = flex_mesh(tuft, mesh_options)
    density = options.total_mass / float(tet_volumes(verts, tets).sum())
    mu, lam = lame_parameters(options.young, options.poisson)
    start = len(builder.particle_q)
    builder.add_soft_mesh(pos=wp.vec3(*(float(v) for v in handle_start)), rot=wp.quat_identity(), scale=1.0,
                          vel=wp.vec3(0.0, 0.0, 0.0), vertices=[wp.vec3(*v) for v in verts],
                          indices=[int(i) for i in tets.reshape(-1)], density=density, k_mu=mu, k_lambda=lam,
                          k_damp=options.tet_damping, particle_radius=options.vertex_radius, label="tuft")
    columns = section_columns(options.section_rings)
    ferrule = np.arange(columns)
    for i in ferrule:
        builder.particle_mass[start + int(i)] = 0.0
    dynamic_mass = float(sum(builder.particle_mass[start:]))
    rest = np.array([np.array(builder.particle_q[start + int(i)], dtype=np.float64) for i in ferrule])
    nodes = np.arange(len(verts)).reshape(options.layers, columns).T
    return NewtonTuft(
        variant=variant, kinematic_index=ferrule, kinematic_rest_q=rest, segment_body=np.zeros((0, 0), np.int64),
        segment_half_length=np.zeros(0), node_particle=nodes, body_count=0,
        particle_count=len(builder.particle_q) - start, rod_materials=(), fem_mu=mu, fem_lambda=lam,
        fem_density=density, fem_dynamic_mass=dynamic_mass,
    )
