"""USD authoring and tensor-API access of the shared bristle tuft in Isaac Sim 6.2 (PhysX 110.4).

Import only after `isaacsim.SimulationApp` has started (pxr and omni.* are provided by the running Kit app).

Units: the stage is authored in millimetres (metersPerUnit 0.001, kilogramsPerUnit 1). PhysX rejects a tetrahedron
whose edge-vector determinant (6 x volume) is at most 1e-9 in stage units ("tetrahedron is degenerate or inverted";
342 of the 1620 flex_qs tetrahedra in metres, none in millimetres), so the tuft cannot be simulated in metres. All
public inputs and outputs of this module are SI (m, m/s); `UNITS_PER_M` converts at the boundary.

Scene (`author_scene`): z up; one PhysX scene (TGS); a static plane collider at z = 0 (the paper); physics materials
with static = dynamic friction `dynamics.friction` and restitution 0.

Variants (`build_isaac_tuft`):
- "chains": one articulation per bristle (`ChainTuft`). PhysX articulations keep at most 64 links, so the 36 x 10
  segments cannot be one articulation. Each bristle articulation has a fixed-base anchor link at the handle start,
  three prismatic links (x, y, z, the handle) and the bristle's segment links joined by D6 joints with the three
  translations locked and the three rotations free (a PhysX spherical articulation joint, 3 DOF). The bending spring
  is an implicit joint drive towards the straight rest shape on rotX / rotY / rotZ. USD angular drive stiffness and
  damping are per degree, so they are authored as `bend_stiffness` x pi / 180 and `bend_damping` x pi / 180 (times
  the unit scale); `describe()` reads them back in SI per radian. `joint_armature` is the PhysX joint armature of each
  rotational DOF. Segment links carry `segment_mass` (inertia from the capsule shape); the handle links are 0.05 kg
  each without gravity. Before every step the handle DOF positions (offset from the handle start) and velocities are
  written from the path, as in the MuJoCo, PyBullet and Genesis benchmarks. Contacts are the PhysX capsule-plane
  contact points of a rigid contact view (segment links as sensors, the paper as filter) with separation
  <= `options.contact_record_separation`.
- "fem": a PhysX volume deformable (`FemTuft`) whose simulation and collision mesh is the tetrahedral tuft of
  `mujoco_flex_model.flex_mesh` (same vertices and tetrahedra as the MuJoCo flex). Material: Young's modulus,
  Poisson's ratio and total mass from the options, friction `dynamics.friction`, no gravity. The ferrule-section
  vertices are kinematic nodes (`DeformableBodyView.set_simulation_nodal_kinematic_targets`) that follow the
  ferrule: before every step their targets are set to the rest offsets plus the ferrule position at the step end
  (path position + velocity x timestep, the handle update of the MuJoCo flex). An `OmniPhysicsVtxXformAttachment` to
  a kinematic rigid body holds the vertices only at the body's initial pose in this build: moving the body with
  `RigidBodyView.set_transforms` / `set_velocities` changes its pose but not the attachment, `set_kinematic_targets`
  fails on the GPU pipeline ("GPU Rigid Body View kinematic target setting not implemented"), and USD transform
  writes are not read between direct `simulate` calls. PhysX does not expose deformable contact points through the
  tensor API, so the contacts of a frame are the simulation nodes within the contact offset of the plane
  (z <= contact offset), with distance z - rest offset.

Node layout of `node_positions()` (n, k, 3): chains (bristles, segments + 1) segment end points; fem (section
columns, layers) as the MuJoCo flex traces.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from omni.physx.scripts import deformableUtils, physicsUtils

from experiments.engine_compare.mujoco_flex_model import flex_mesh, flex_options, section_columns
from experiments.engine_compare.scenario import BristleDynamics, TuftGeometry

UNITS_PER_M = 1000.0               # stage units (mm) per metre
SCENE_PATH = "/World/physicsScene"
PAPER_PATH = "/World/Paper"
PAPER_MATERIAL_PATH = "/World/PaperMaterial"
TUFT_MATERIAL_PATH = "/World/TuftMaterial"
BRISTLE_GROUP_PATH = "/World/BristleGroup"
FEM_PATH = "/World/Tuft"
HANDLE_LINK_MASS = 0.05            # kg per prismatic handle link (chains)
PAPER_CONTACT_OFFSET = 1e-5        # m


@dataclass(frozen=True)
class IsaacRunOptions:
    device: str                        # "cuda" (GPU dynamics, GPU broadphase) or "cpu"
    timestep: float                    # s
    position_iterations: int           # TGS position iterations (articulation or deformable body)
    velocity_iterations: int           # TGS velocity iterations (articulations)
    contact_offset: float              # m, PhysX contact generation distance of the bristle / tuft collider
    rest_offset: float                 # m, PhysX rest distance of the bristle / tuft collider
    contact_record_separation: float   # m, chains: recorded contacts have separation <= this value
    fem_section_rings: int             # fem: vertex rings per cross-section
    fem_layers: int                    # fem: cross-sections including ferrule and tip
    fem_young: float                   # Pa
    fem_poisson: float
    fem_total_mass: float              # kg, mass-scaled tuft
    fem_elasticity_damping: float      # PhysX deformable material elasticity damping (s)


def stage_vec(position_m: np.ndarray) -> Gf.Vec3d:
    return Gf.Vec3d(*(float(v) * UNITS_PER_M for v in position_m))


def quat_z_to(direction: np.ndarray) -> Gf.Quatf:
    """Rotation taking +z onto `direction`."""
    d = direction / np.linalg.norm(direction)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(z, d))
    if s < 1e-12:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0) if c > 0 else Gf.Quatf(0.0, 1.0, 0.0, 0.0)
    angle = np.arctan2(s, c)
    a = axis / s * np.sin(angle / 2.0)
    return Gf.Quatf(float(np.cos(angle / 2.0)), float(a[0]), float(a[1]), float(a[2]))


def rotate_xyzw(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate (n, 3) vectors by (n, 4) unit quaternions (x, y, z, w)."""
    q = quat[:, :3]
    w = quat[:, 3:4]
    t = 2.0 * np.cross(q, vec)
    return vec + w * t + np.cross(q, t)


def to_numpy(value: object) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def tensor_device(options: IsaacRunOptions) -> str:
    return "cuda:0" if options.device == "cuda" else "cpu"


def author_material(stage: Usd.Stage, path: str, friction: float) -> None:
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)


def author_scene(stage: Usd.Stage, options: IsaacRunOptions, dynamics: BristleDynamics, gravity: bool) -> None:
    """Physics scene and the paper plane (static collider, top face at z = 0)."""
    u = UNITS_PER_M
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0 / u)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, SCENE_PATH)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81 * u if gravity else 0.0)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateTimeStepsPerSecondAttr(int(round(1.0 / options.timestep)))
    px.CreateSolverTypeAttr("TGS")
    gpu = options.device == "cuda"
    px.CreateEnableGPUDynamicsAttr(gpu)
    px.CreateBroadphaseTypeAttr("GPU" if gpu else "MBP")
    px.CreateEnableStabilizationAttr(False)
    px.CreateEnableCCDAttr(False)
    # Defaults (0.04 m, 0.025 m) are for metre-scale bodies; the tuft is millimetre-scale.
    px.CreateFrictionOffsetThresholdAttr(1e-4 * u)
    px.CreateFrictionCorrelationDistanceAttr(1e-4 * u)
    px.CreateBounceThresholdAttr(0.2 * u)
    # 36 articulation aggregates overlap at the ferrule; the default capacity (1024) drops broadphase pairs.
    px.CreateGpuFoundLostAggregatePairsCapacityAttr(1 << 16)
    px.CreateGpuTotalAggregatePairsCapacityAttr(1 << 16)
    plane = UsdGeom.Plane.Define(stage, PAPER_PATH)
    plane.CreateAxisAttr("Z")
    plane.CreateWidthAttr(0.2 * u)
    plane.CreateLengthAttr(0.2 * u)
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    pc = PhysxSchema.PhysxCollisionAPI.Apply(plane.GetPrim())
    pc.CreateContactOffsetAttr(PAPER_CONTACT_OFFSET * u)
    pc.CreateRestOffsetAttr(0.0)
    author_material(stage, PAPER_MATERIAL_PATH, dynamics.friction)
    physicsUtils.add_physics_material_to_prim(stage, plane.GetPrim(), Sdf.Path(PAPER_MATERIAL_PATH))


class IsaacTuft(ABC):
    """A tuft authored on the stage; `bind` creates its tensor views once physics is loaded. SI units."""

    @abstractmethod
    def bind(self, sim_view: object) -> None:
        """Create the tensor views (after the stage is loaded into PhysX and stepped once)."""

    @abstractmethod
    def set_ferrule(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """Drive the ferrule for the coming step from the path position and velocity at the step start (m, m/s)."""

    @abstractmethod
    def handle_position(self) -> np.ndarray:
        """(3,) world m of the ferrule centre as simulated."""

    @abstractmethod
    def node_positions(self) -> np.ndarray:
        """(n, k, 3) world m, the variant's node layout."""

    @abstractmethod
    def plane_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) contact points (m) and (N,) signed distances (m, negative = penetration) against the paper."""

    @abstractmethod
    def describe(self) -> dict[str, object]:
        """Model facts read back from PhysX (counts, DOF parameters in SI)."""


class ChainTuft(IsaacTuft):
    """One fixed-base articulation per bristle: anchor, prismatic x / y / z handle links, D6 (spherical) segments."""

    def __init__(self, stage: Usd.Stage, tuft: TuftGeometry, dynamics: BristleDynamics, options: IsaacRunOptions,
                 handle_start: np.ndarray) -> None:
        self.tuft = tuft
        self.dynamics = dynamics
        self.options = options
        self.handle_start = np.asarray(handle_start, dtype=np.float64)
        bases, tips = tuft.bristle_lines()
        self.steps = (tips - bases) / tuft.segments       # (n, 3) m, segment vector in the world-aligned link frame
        self.paths = [f"/World/Bristle_{b:02d}" for b in range(len(bases))]
        author_material(stage, TUFT_MATERIAL_PATH, dynamics.friction)
        group = UsdPhysics.CollisionGroup.Define(stage, BRISTLE_GROUP_PATH)
        group.CreateFilteredGroupsRel().AddTarget(Sdf.Path(BRISTLE_GROUP_PATH))   # no bristle-bristle contact
        includes = Usd.CollectionAPI.Apply(group.GetPrim(), "colliders").CreateIncludesRel()
        for b in range(len(bases)):
            self._author_bristle(stage, b, bases[b], includes)
        self.view = None
        self.contact_view = None
        self.indices = None
        self.handle_dofs = np.zeros(3, dtype=np.int64)
        self.segment_links = np.zeros(tuft.segments, dtype=np.int64)

    @staticmethod
    def _link(stage: Usd.Stage, path: str, position: np.ndarray, mass: float, gravity: bool) -> Usd.Prim:
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set(stage_vec(position))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateDisableGravityAttr(not gravity)
        rb.CreateSleepThresholdAttr(0.0)
        rb.CreateStabilizationThresholdAttr(0.0)
        rb.CreateLinearDampingAttr(0.0)
        rb.CreateAngularDampingAttr(0.0)
        return prim

    @staticmethod
    def _joint(joint: UsdPhysics.Joint, body0: str, body1: str, local0: np.ndarray) -> None:
        joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) * UNITS_PER_M for v in local0)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    def _author_bristle(self, stage: Usd.Stage, b: int, base: np.ndarray, includes: Usd.Relationship) -> None:
        tuft, dyn, opt = self.tuft, self.dynamics, self.options
        u = UNITS_PER_M
        root = self.paths[b]
        root_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(root_prim)
        art = PhysxSchema.PhysxArticulationAPI.Apply(root_prim)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(opt.position_iterations)
        art.CreateSolverVelocityIterationCountAttr(opt.velocity_iterations)
        art.CreateSleepThresholdAttr(0.0)
        art.CreateStabilizationThresholdAttr(0.0)
        start = self.handle_start
        self._link(stage, f"{root}/anchor", start, HANDLE_LINK_MASS, False)
        fixed = UsdPhysics.FixedJoint.Define(stage, f"{root}/anchor_fixed")
        fixed.CreateBody1Rel().SetTargets([Sdf.Path(f"{root}/anchor")])
        previous = f"{root}/anchor"
        for axis in ("X", "Y", "Z"):
            link = f"{root}/handle_{axis.lower()}"
            self._link(stage, link, start, HANDLE_LINK_MASS, False)
            joint = UsdPhysics.PrismaticJoint.Define(stage, f"{root}/slide_{axis.lower()}")
            joint.CreateAxisAttr(axis)
            self._joint(joint, previous, link, np.zeros(3))
            previous = link
        step = self.steps[b]
        length = float(np.linalg.norm(step))
        k_stage = dyn.bend_stiffness * u * u * np.pi / 180.0       # kg mm^2 / s^2 per degree
        c_stage = dyn.bend_damping * u * u * np.pi / 180.0         # kg mm^2 / s per degree
        for s in range(tuft.segments):
            link = f"{root}/s{s:02d}"
            prim = self._link(stage, link, start + base + s * step, dyn.segment_mass, True)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)   # contact-view sensor
            capsule = UsdGeom.Capsule.Define(stage, f"{link}/collider")
            capsule.CreateAxisAttr("Z")
            capsule.CreateRadiusAttr(tuft.bristle_radius * u)
            capsule.CreateHeightAttr(length * u)
            xf = UsdGeom.Xformable(capsule.GetPrim())
            xf.AddTranslateOp().Set(stage_vec(0.5 * step))
            xf.AddOrientOp().Set(quat_z_to(step))
            UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(capsule.GetPrim())
            pc.CreateContactOffsetAttr(opt.contact_offset * u)
            pc.CreateRestOffsetAttr(opt.rest_offset * u)
            physicsUtils.add_physics_material_to_prim(stage, capsule.GetPrim(), Sdf.Path(TUFT_MATERIAL_PATH))
            includes.AddTarget(capsule.GetPrim().GetPath())
            joint = UsdPhysics.Joint.Define(stage, f"{root}/ball_{s:02d}")
            self._joint(joint, previous, link, base if s == 0 else step)
            jp = joint.GetPrim()
            for trans in ("transX", "transY", "transZ"):
                limit = UsdPhysics.LimitAPI.Apply(jp, trans)
                limit.CreateLowAttr(1.0)
                limit.CreateHighAttr(-1.0)            # low > high: locked
            for rot in ("rotX", "rotY", "rotZ"):
                drive = UsdPhysics.DriveAPI.Apply(jp, rot)
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(k_stage)
                drive.CreateDampingAttr(c_stage)
                drive.CreateTargetPositionAttr(0.0)
                drive.CreateMaxForceAttr(1e30)
            PhysxSchema.PhysxJointAPI.Apply(jp).CreateArmatureAttr(dyn.joint_armature * u * u)
            previous = link

    def bind(self, sim_view: object) -> None:
        self.view = sim_view.create_articulation_view("/World/Bristle_*")
        dof_paths = self.view.dof_paths[0]
        link_paths = self.view.link_paths[0]
        root = self.paths[0]
        self.handle_dofs = np.array([dof_paths.index(f"{root}/slide_{a}") for a in "xyz"])
        self.segment_links = np.array([link_paths.index(f"{root}/s{s:02d}") for s in range(self.tuft.segments)])
        sensors = [f"{p}/s{s:02d}" for p in self.paths for s in range(self.tuft.segments)]
        self.contact_view = sim_view.create_rigid_contact_view(sensors, filter_patterns=[[PAPER_PATH]] * len(sensors),
                                                               max_contact_data_count=16 * len(sensors))
        device = tensor_device(self.options)
        self.indices = torch.arange(self.view.count, dtype=torch.int32, device=device)
        self.handle_cols = torch.as_tensor(self.handle_dofs, device=device)

    def set_ferrule(self, position: np.ndarray, velocity: np.ndarray) -> None:
        q = self.view.get_dof_positions()
        v = self.view.get_dof_velocities()
        q[:, self.handle_cols] = torch.as_tensor((position - self.handle_start) * UNITS_PER_M, dtype=q.dtype,
                                                 device=q.device)
        v[:, self.handle_cols] = torch.as_tensor(velocity * UNITS_PER_M, dtype=v.dtype, device=v.device)
        self.view.set_dof_positions(q, self.indices)
        self.view.set_dof_velocities(v, self.indices)

    def handle_position(self) -> np.ndarray:
        q = to_numpy(self.view.get_dof_positions())
        return self.handle_start + q[0, self.handle_dofs].astype(np.float64) / UNITS_PER_M

    def node_positions(self) -> np.ndarray:
        tf = to_numpy(self.view.get_link_transforms()).astype(np.float64)   # (n, links, 7) xyz, qx qy qz qw
        seg = tf[:, self.segment_links]                                      # (n, segments, 7)
        nodes = np.zeros((seg.shape[0], self.tuft.segments + 1, 3))
        nodes[:, :-1] = seg[:, :, :3] / UNITS_PER_M
        last = seg[:, -1]
        nodes[:, -1] = last[:, :3] / UNITS_PER_M + rotate_xyzw(last[:, 3:7], self.steps)
        return nodes

    def _reported_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        _, points, _, separation, counts, starts = self.contact_view.get_normal_contact_data(self.options.timestep)
        points = to_numpy(points).reshape(-1, 3)
        separation = to_numpy(separation).reshape(-1)
        counts = to_numpy(counts).reshape(-1)
        starts = to_numpy(starts).reshape(-1)
        if counts.sum() == 0:
            return np.zeros((0, 3)), np.zeros(0)
        sel = np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts) if c > 0])
        return points[sel].astype(np.float64) / UNITS_PER_M, separation[sel].astype(np.float64) / UNITS_PER_M

    def plane_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        pts, dist = self._reported_contacts()
        keep = dist <= self.options.contact_record_separation
        return pts[keep], dist[keep]

    def reported_separations(self) -> np.ndarray:
        """(N,) m, separations of every reported capsule-plane contact, speculative ones included."""
        return self._reported_contacts()[1]

    def describe(self) -> dict[str, object]:
        u2 = UNITS_PER_M ** 2
        stiff = to_numpy(self.view.get_dof_stiffnesses()) / u2
        damp = to_numpy(self.view.get_dof_dampings()) / u2
        arm = to_numpy(self.view.get_dof_armatures()) / u2
        masses = to_numpy(self.view.get_masses())
        rot = np.setdiff1d(np.arange(self.view.max_dofs), self.handle_dofs)
        return {
            "articulations": int(self.view.count), "links_per_articulation": int(self.view.max_links),
            "dofs_per_articulation": int(self.view.max_dofs),
            "bend_dof_stiffness_n_m_per_rad": sorted({float(x) for x in np.round(stiff[:, rot].ravel(), 12)}),
            "bend_dof_damping_n_m_s_per_rad": sorted({float(x) for x in np.round(damp[:, rot].ravel(), 14)}),
            "bend_dof_armature_kg_m2": sorted({float(x) for x in np.round(arm[:, rot].ravel(), 14)}),
            "segment_link_mass_kg": sorted({float(x) for x in np.round(masses[:, self.segment_links].ravel(), 12)}),
            "contact_sensors": int(self.contact_view.sensor_count),
        }


class FemTuft(IsaacTuft):
    """PhysX volume deformable of the `flex_mesh` tetrahedra, ferrule section as kinematic nodes."""

    def __init__(self, stage: Usd.Stage, tuft: TuftGeometry, dynamics: BristleDynamics, options: IsaacRunOptions,
                 handle_start: np.ndarray) -> None:
        u = UNITS_PER_M
        self.tuft = tuft
        self.options = options
        self.handle_start = np.asarray(handle_start, dtype=np.float64)
        mesh_options = flex_options(options.timestep, 1.0, dynamics.friction, options.fem_section_rings,
                                    options.fem_layers, options.fem_poisson, options.fem_total_mass)
        verts, tets = flex_mesh(tuft, mesh_options)
        self.rest_vertices = verts
        self.tets = tets
        self.columns = section_columns(options.fem_section_rings)
        self.layers = options.fem_layers
        tetmesh = UsdGeom.TetMesh.Define(stage, FEM_PATH)
        world = (verts + self.handle_start) * u
        tetmesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*(float(c) for c in p)) for p in world]))
        tetmesh.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray([Gf.Vec4i(*(int(i) for i in t)) for t in tets]))
        if not deformableUtils.set_physics_volume_deformable_body(stage, Sdf.Path(FEM_PATH)):
            raise RuntimeError("set_physics_volume_deformable_body failed")
        prim = tetmesh.GetPrim()
        prim.GetAttribute("omniphysics:mass").Set(float(options.fem_total_mass))
        if not prim.ApplyAPI("PhysxBaseDeformableBodyAPI"):
            raise RuntimeError("PhysxBaseDeformableBodyAPI could not be applied")
        prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(int(options.position_iterations))
        prim.GetAttribute("physxDeformableBody:disableGravity").Set(True)
        prim.GetAttribute("physxDeformableBody:selfCollision").Set(False)
        prim.GetAttribute("physxDeformableBody:sleepThreshold").Set(0.0)
        prim.GetAttribute("physxDeformableBody:settlingThreshold").Set(0.0)
        prim.GetAttribute("physxDeformableBody:settlingDamping").Set(0.0)
        prim.GetAttribute("physxDeformableBody:linearDamping").Set(0.0)
        pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        pc.CreateContactOffsetAttr(options.contact_offset * u)
        pc.CreateRestOffsetAttr(options.rest_offset * u)
        if not deformableUtils.add_deformable_material(stage, Sdf.Path(TUFT_MATERIAL_PATH), density=0.0,
                                                       static_friction=dynamics.friction,
                                                       dynamic_friction=dynamics.friction,
                                                       youngs_modulus=options.fem_young / u,   # kg / (mm s^2)
                                                       poissons_ratio=options.fem_poisson):
            raise RuntimeError("add_deformable_material failed")
        material_prim = stage.GetPrimAtPath(TUFT_MATERIAL_PATH)
        if not material_prim.ApplyAPI("PhysxDeformableMaterialAPI"):
            raise RuntimeError("PhysxDeformableMaterialAPI could not be applied")
        material_prim.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(
            float(options.fem_elasticity_damping))
        physicsUtils.add_physics_material_to_prim(stage, prim, Sdf.Path(TUFT_MATERIAL_PATH))
        self.view = None
        self.indices = None
        self.targets = None
        self.rest_pinned = None

    def bind(self, sim_view: object) -> None:
        self.view = sim_view.create_volume_deformable_body_view(FEM_PATH)
        device = tensor_device(self.options)
        self.indices = torch.zeros(1, dtype=torch.int32, device=device)
        # (1, nodes, 4): xyz target and 0 = kinematic / 1 = dynamic; layer 0 (the ferrule section) is kinematic.
        self.targets = torch.zeros((1, self.view.max_simulation_nodes_per_body, 4), dtype=torch.float32,
                                   device=device)
        self.targets[0, :, 3] = 1.0
        self.targets[0, :self.columns, 3] = 0.0
        self.rest_pinned = torch.as_tensor(self.rest_vertices[:self.columns] * UNITS_PER_M, dtype=torch.float32,
                                           device=device)

    def set_ferrule(self, position: np.ndarray, velocity: np.ndarray) -> None:
        end = (position + velocity * self.options.timestep) * UNITS_PER_M
        self.targets[0, :self.columns, :3] = self.rest_pinned + torch.as_tensor(end, dtype=torch.float32,
                                                                                device=self.rest_pinned.device)
        self.view.set_simulation_nodal_kinematic_targets(self.targets, self.indices)

    def handle_position(self) -> np.ndarray:
        """Centroid of the ferrule-section nodes (the section is symmetric about the axis)."""
        return self.vertex_positions()[:self.columns].mean(axis=0)

    def vertex_positions(self) -> np.ndarray:
        """(V, 3) m, simulation-mesh vertices in the `flex_mesh` order."""
        nodes = to_numpy(self.view.get_simulation_nodal_positions())[0, :len(self.rest_vertices)]
        return nodes.astype(np.float64) / UNITS_PER_M

    def node_positions(self) -> np.ndarray:
        return self.vertex_positions().reshape(self.layers, self.columns, 3).transpose(1, 0, 2)

    def plane_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        verts = self.vertex_positions()
        sel = verts[:, 2] <= self.options.contact_offset
        return verts[sel], verts[sel, 2] - self.options.rest_offset

    def describe(self) -> dict[str, object]:
        rest = to_numpy(self.view.get_rest_nodal_positions())[0].astype(np.float64) / UNITS_PER_M
        sim = self.vertex_positions()
        n = len(self.rest_vertices)
        return {
            "simulation_nodes_per_body": int(self.view.max_simulation_nodes_per_body),
            "simulation_elements_per_body": int(self.view.max_simulation_elements_per_body),
            "collision_nodes_per_body": int(self.view.max_collision_nodes_per_body),
            "mesh_vertices": n, "mesh_tetrahedra": int(len(self.tets)),
            "sections": self.layers, "section_columns": self.columns,
            "max_rest_vs_mesh_m": float(np.abs(rest[:n] - self.rest_vertices - self.handle_start).max()),
            "max_initial_vs_mesh_m": float(np.abs(sim - (self.rest_vertices + self.handle_start)).max()),
        }


def build_isaac_tuft(stage: Usd.Stage, variant: str, tuft: TuftGeometry, dynamics: BristleDynamics,
                     options: IsaacRunOptions, handle_start: np.ndarray) -> IsaacTuft:
    """Author the scene and the tuft of `variant` ("chains" or "fem") on an empty stage, handle at `handle_start`."""
    author_scene(stage, options, dynamics, gravity=(variant == "chains"))
    if variant == "chains":
        return ChainTuft(stage, tuft, dynamics, options, handle_start)
    if variant == "fem":
        return FemTuft(stage, tuft, dynamics, options, handle_start)
    raise ValueError(f"unknown Isaac tuft variant {variant}")
