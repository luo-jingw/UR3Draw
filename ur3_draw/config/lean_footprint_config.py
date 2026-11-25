"""Parameters of the leaned footprint, the optional `lean_footprint` object of the dragged model's parameters
(`DraggedFootprintConfig.lean_footprint`). Absent, a leaned handle only moves the contact's anchor and the trail
direction (`DraggedFootprintModel`, Lean) and the footprint keeps its upright outline.

Lean beta (rad) of the handle's top from vertical towards the world-xy unit vector t; u is the footprint's deflection
(from the handle axis towards the contact and the bristle tip). The tilt in the deflection plane is
beta_u = beta (-u . t): beta when the top leans away from the tip (the tip points to -t), -beta when it leans over the
tip, 0 for a lean across the deflection. Evidence keys are those of `docs/brush_reference_evidence.md`.

Fields (all required in the record, `REQUIRED_KEYS`):
- `tip_gain` (per rad): the bristle tip's reach beyond the contact is multiplied by 1 + tip_gain beta_u. WM21 (Eq. 3,
  static presses at tilts 0-10 deg and depths h 8-20 mm, linear regression) gives the tip length
  Lt = 0.2055 h + 0.0405 alpha + 0.4814 (alpha in deg, units of Lt not stated): 0.0405 / Lt(h = 8 mm) = 1.91 % per deg,
  1.092 per rad, at the depth where WM21's footprint proportions, (Lt + Lh) / (2 Lr) = 1.40, equal the dragged
  teardrop's at k_tip 0.9 (assumption: the relative rate does not depend on the depth; WM21's relative rate falls from
  1.91 % per deg at h 8 mm to 0.88 % at 20 mm). WM21 does not vary the lean's direction relative to the tip; the
  projection on the deflection plane and its sign-symmetric extrapolation (a lean over the tip shortens it) are
  assumptions, as is any lean beyond 10 deg.
- `width_gain` (per rad): the belly radius is multiplied by 1 + width_gain beta_u (same tilt and assumptions). WM21's
  belly half-width Lr = 0.0575 h + 0.0097 alpha + 0.4134 grows by 1.11 % per deg at h 8 mm; the oblique section below
  already widens the belly across t by 1.9 % at 10 deg, and width_gain 0.515 per rad brings the static press with the
  tip away from the lean to WM21's +11.1 % at 10 deg (+5.0 % against WM21's +5.6 % at 5 deg).
- `section` ([0, 1]): share of the handle lean taken by the contact cone that the paper cuts in the belly
  (`ur3_draw/brush/lean_section.py`): 0 keeps the belly a disc, 1 leans the cone with the handle. The belly as an
  oblique section of a cone follows CCD23's construction (an oblique section of a cone with two tangent curves to the
  tip, then a dilation); the cone of half-angle atan(k_width) with its apex at the tip site is an assumption of this
  model (it gives the upright belly k_width d at lean 0), not a CCD23 value.

Domain: `DraggedFootprintModel.set_lean` rejects a lean at which a factor would reach 0 (tip_gain beta or
width_gain beta of at least 1) or the paper would no longer cut the cone in an ellipse (section beta + atan(k_width)
of at least pi / 2).
"""

import math
from dataclasses import dataclass

REQUIRED_KEYS: frozenset[str] = frozenset({"tip_gain", "width_gain", "section"})


@dataclass(frozen=True)
class LeanFootprintConfig:
    tip_gain: float  # per rad: relative tip-reach change per radian of tilt in the deflection plane
    width_gain: float  # per rad: relative belly-radius change per radian of tilt in the deflection plane
    section: float  # [0, 1]: share of the handle lean taken by the contact cone cut by the paper

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tip_gain) and math.isfinite(self.width_gain)):
            raise ValueError("tip_gain and width_gain must be finite")
        if self.tip_gain < 0.0 or self.width_gain < 0.0:
            raise ValueError(f"tip_gain {self.tip_gain}, width_gain {self.width_gain}: expected non-negative")
        if not 0.0 <= self.section <= 1.0:
            raise ValueError(f"section {self.section}, expected [0, 1]")

    @staticmethod
    def from_record(record: dict[str, object]) -> "LeanFootprintConfig":
        """From the `lean_footprint` object of a brush JSON's `dragged` section: exactly the keys of `REQUIRED_KEYS`."""
        if set(record) != REQUIRED_KEYS:
            raise ValueError(f"lean_footprint keys {sorted(record)}, expected {sorted(REQUIRED_KEYS)}")
        return LeanFootprintConfig(tip_gain=float(record["tip_gain"]), width_gain=float(record["width_gain"]),
                                   section=float(record["section"]))
