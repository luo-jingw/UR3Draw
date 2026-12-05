"""The label by which the Isaac Sim mirror picks a geom's look: `geom_label(model, geom)` = "<geom name>|<body
name>|<material name>" (empty where MuJoCo has no name or no material), e.g. "|right/upper_arm_link|right/urblue".
"""

import mujoco


def geom_label(model: mujoco.MjModel, geom: int) -> str:
    material = model.material(int(model.geom_matid[geom])).name if model.geom_matid[geom] >= 0 else ""
    return f"{model.geom(geom).name}|{model.body(int(model.geom_bodyid[geom])).name}|{material}"
