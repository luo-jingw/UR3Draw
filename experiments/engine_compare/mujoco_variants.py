"""Named bristle-chain variants of the MuJoCo tuft benchmark (MuJoCo CPU and MuJoCo Warp read the same MJCF).

The flex continuum tuft has its options in `mujoco_flex_model.flex_options`."""

from dataclasses import dataclass, replace

import numpy as np

from experiments.engine_compare.mujoco_tuft_model import MujocoTuftOptions
from experiments.engine_compare.scenario import DEFAULT_DYNAMICS, DEFAULT_TUFT, BristleDynamics


@dataclass(frozen=True)
class MujocoVariant:
    name: str
    dynamics: BristleDynamics
    options: MujocoTuftOptions


BASE_OPTIONS = MujocoTuftOptions(
    joint_model="ball",
    timestep=0.001,
    integrator="implicitfast",
    cable_young=0.0,
    cable_shear=0.0,
    solref_timeconst=0.002,
    solimp=(0.99, 0.999, 0.0005),
    noslip_iterations=0,
    cohesion_stiffness=0.0,
    cohesion_damping=0.0,
)

# The armature of DEFAULT_DYNAMICS also keeps MuJoCo's contact, whose stiffness scales with the effective mass,
# stiffer than the joint springs.
BASE_DYNAMICS = DEFAULT_DYNAMICS

VARIANT_NAMES: tuple[str, ...] = ("dry", "wet", "cable_wet")


def mujoco_variant(name: str, timestep: float, stiffness_scale: float, cohesion_stiffness: float,
                   friction: float) -> MujocoVariant:
    """Variant `name` with the physics timestep (contact time constant 2 timesteps), a factor on every bending and
    cohesion stiffness, the wet cohesion (N/m per tendon) and the bristle-paper friction coefficient."""
    k = BASE_DYNAMICS.bend_stiffness * stiffness_scale
    dynamics = replace(BASE_DYNAMICS, bend_stiffness=k, friction=friction,
                       bend_damping=2.0 * (k * BASE_DYNAMICS.joint_armature) ** 0.5)
    options = replace(BASE_OPTIONS, timestep=timestep, solref_timeconst=2.0 * timestep)
    cohesion = cohesion_stiffness * stiffness_scale
    if name == "dry":
        pass
    elif name == "wet":
        options = replace(options, cohesion_stiffness=cohesion, cohesion_damping=0.01 * cohesion)
    elif name == "cable_wet":
        # Rod of the capsule radius with the bending stiffness EI = k * segment length of the ball variant.
        second_moment = np.pi * DEFAULT_TUFT.bristle_radius ** 4 / 4.0
        young = float(k * DEFAULT_TUFT.segment_length().mean() / second_moment)
        options = replace(options, joint_model="cable", cable_young=young, cable_shear=young / 2.6,
                          cohesion_stiffness=cohesion, cohesion_damping=0.01 * cohesion)
    else:
        raise ValueError(f"unknown MuJoCo variant {name}")
    return MujocoVariant(name, dynamics, options)
