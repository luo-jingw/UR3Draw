"""Dragged-contact brush footprint (`FootprintModel`): the bristles' contact patch is towed behind the handle at a
depth-dependent lag, holds where it is when the handle moves into the bristles or stays still, grows while the handle
stands on a loose contact, keeps its deflection across lifts and turns with the handle's twist.

World xy in metres; press depth d = paper top - tip-site z, clipped to `max_depth`; h is the tip site's xy (`advance`).
Parameters: `DraggedFootprintConfig` (k_width, lag_touch, k_lag, k_tip, press_ratio, press_time, release_length,
init_angle_deg; tip_growth, tip_compression, k_release, swing_growth, twist_gain, lean_footprint); `substep_dt` is the
time of one `advance` call (one ink sub-step: 1 / (20 Hz x 8) s in `BrushInk`); `ferrule_length` is the distance from
the tip site back along the brush axis to the ferrule, where the hair leaves the handle (`BrushConfig.tuft_length`,
0.03 m).

Lean (`set_lean(beta, phi)`, the handle's top leaning by beta from vertical towards t = (cos phi, sin phi)): the tip
site lies on the brush axis at depth d below the paper, so the axis meets the paper plane at the anchor
A = h + t d tan(beta), and the ferrule, `ferrule_length` up the axis from the tip site, lies over F = h + t
ferrule_length sin(beta) at the height k_o = ferrule_length cos(beta) - d above the paper. A = F - t k_o tan(beta) is
the evidence's lean anchor A = h + o, o = -t k_o tan(beta) (`docs/brush_reference_evidence.md` -> Mechanisms that need
a tilted handle) with its h at the ferrule and k_o the ferrule's height from the scene's tuft geometry. The contact
pursues A; the deflection u, the direction in which the bristles leave the handle towards the contact and the tip, is
taken from F (the hair continues the handle axis). For a vertical handle (beta = 0) A = F = h, and the model is the
one before leans existed, bit for bit.

State owned by `DraggedFootprintModel`:
- contact c (world xy): the belly centre on the paper, None while lifted;
- deflection u (world unit vector): from the handle axis (the ferrule's xy F) towards the contact and the bristle
  tip; kept across lifts;
- press level p in [0, 1]: growth of the belly while the handle stands on a loose contact; 0 while lifted;
- the last pressed anchor A (None while lifted), the handle yaw (None until the first `set_yaw` after `reset`) and
  the lean (beta, t), vertical after `reset`, with the leaned footprint's belly section of that lean.

Per `advance(h, depth)`, with lag r = lag_touch + k_lag * d and the anchor A and ferrule F of the lean (above; both h
for a vertical handle):
1. lift (d <= 0): no footprint; c is cleared and p = 0; u is kept.
2. touch-down (the first update with d > 0 after a lift or `reset`): c = A + r * u; p rises by
   substep_dt / press_time (a loose update of a standing handle); leaned, u = (c - F) / |c - F|.
3. tension (|A - c| > r + `TENSION_TOL`): the contact is towed along the line to the anchor until it is at the lag,
   c <- A + r * (c - A) / |c - A|, a discrete pursuit whose limit for small steps is the tractrix; p falls by the
   contact's travel |delta c| / L(d), to at least 0, with the release length L(d) = release_length + k_release * d.
   The update is defined for any anchor step, also one longer than the lag or one that crosses the contact: c ends on
   the segment from the new anchor to the old contact.
   loose (|A - c| <= r + `TENSION_TOL`: the handle held, moved into the bristles, swinging about the contact at the
   lag, or pressed deeper in place): c stays; p rises by w * substep_dt / press_time, to at most 1, with the growth
   weight w = 1 for a held handle (step s = A - previous A no longer than `HELD_STEP`) and
   w = swing_growth + (1 - swing_growth) |s . u| / |s| otherwise (u before the update: a step along the trail line
   grows at the full rate, a step across it, a swing about the contact, at swing_growth). `TENSION_TOL` keeps a
   towed contact, which sits at the lag up to rounding, from reading as tension while the handle is held.
4. u = (c - F) / |c - F| when |c - F| > `MIN_NORM`, otherwise u is kept (the ferrule exactly over the contact).
5. footprint: belly disc of radius rho = k_width * d * (1 + (press_ratio - 1) * p) centred on c; bristle tip at
   c + R * u with the reach R = k_tip * d * (1 + tip_growth * (press_ratio - 1) * p) * (1 - tip_compression *
   (1 - min(1, q / r))), q = |c - A| (the tip grows with the press and folds as the anchor reaches the contact);
   outline the convex hull of the disc and the tip as in the kinematic model (the tip, the two tangent points at
   +-acos(rho / R) from u, and the far arc in `ARC_VERTICES` segments, counter-clockwise), or the disc alone in
   `ARC_VERTICES` segments when R <= rho. `BrushFootprint.handle_xy` is A.
In steady drag along m the contact trails A by r, so the bristles leave the ferrule at an angle
atan2(o_perp, r + o_par) from -m, o = A - F (the evidence's steady trail deviation).

Leaned footprint (`DraggedFootprintConfig.lean_footprint` set, `LeanFootprintConfig`, and beta > 0): step 5 with the
tilt in the deflection plane beta_u = beta (-u . t) (beta when the top leans away from the tip):
- the reach R and the belly radius rho of step 5 are multiplied by 1 + tip_gain beta_u and 1 + width_gain beta_u;
- the belly is the oblique section of the contact cone leaned by section * beta towards t (`lean_section.py`), scaled by
  rho and placed with its axis point on c: an ellipse with semi-axes rho * along (along t) and rho * across, centred
  at c + rho * offset * t;
- the outline is the convex hull of that ellipse and the tip c + R u (`SectionOutline.polygon`), or the ellipse alone
  when the tip lies inside it. `BrushFootprint.radius` is rho.
The contact, the deflection, the press level and the anchor evolve as without it. With beta = 0, or without
`lean_footprint`, step 5 runs unchanged, bit for bit.

Twist (`set_yaw(yaw)`, the handle's absolute yaw about world z, rad): the first call after `reset` sets the
reference; each later call with a change delta = yaw - previous yaw (wrapped to [-pi, pi]) rotates
- while pressed: the contact about the last anchor (the handle axis at the paper plane), and u with it, by
  twist_gain * delta. The press level is unchanged; the next `advance` continues from the rotated contact (a twisted
  contact off the trailing line is pulled back towards trailing by the pursuit over about one lag of travel);
- while lifted: the kept deflection u by delta. In the air the bunch hangs from the ferrule and turns with the handle;
  twist_gain describes the planted contact turning against the paper's friction and applies on the paper only.

`state()` returns a copy of the contact, the deflection, the press level and the last pressed anchor
(`DraggedBrushState`, `dragged_brush_state.py`); it changes nothing.

`reset()` lifts the brush, sets u to the view angle `init_angle_deg` (view right = world +y, view up = world -x),
clears the yaw reference and sets the lean to vertical.

Swept width: `swept_width` = rho0 + max(rho0, R0 * |u . n|), rho0 = k_width * d and R0 = k_tip * d (dragged, p = 0,
no compression), n the unit normal of the heading: the kinematic formula with the dragged belly radius and the tip
reach.

With the optional parameters at their defaults (tip_growth 0, tip_compression 0, k_release 0, swing_growth 1) the
footprints are those of the model before these parameters existed, bit for bit.
"""

import math

import numpy as np

from ur3_draw.brush.dragged_brush_state import DraggedBrushState
from ur3_draw.brush.footprint_model import ARC_VERTICES
from ur3_draw.brush.footprint_protocol import BrushFootprint, FootprintModel
from ur3_draw.brush.lean_section import SectionOutline, SectionShape
from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig

MIN_NORM: float = 1e-12  # m, handle-to-contact distance below which the deflection is kept
TENSION_TOL: float = 1e-9  # m, stretch beyond the lag below which the contact counts as loose
HELD_STEP: float = 1e-9  # m, handle step per update up to which the handle counts as held


class DraggedFootprintModel(FootprintModel):
    def __init__(self, config: DraggedFootprintConfig, max_depth: float, substep_dt: float,
                 ferrule_length: float) -> None:
        if max_depth <= 0.0 or substep_dt <= 0.0:
            raise ValueError(f"max_depth {max_depth} and substep_dt {substep_dt} must be positive")
        if ferrule_length <= max_depth:
            raise ValueError(f"ferrule_length {ferrule_length}, expected above max_depth {max_depth}")
        self._config = config
        self._max_depth = max_depth
        self._ferrule_length = ferrule_length
        self._press_step = substep_dt / config.press_time
        angle = np.radians(config.init_angle_deg)
        self._init_dir = np.array([-np.sin(angle), np.cos(angle)])  # view (right, up) -> world (x, y)
        self._dir = self._init_dir.copy()
        self._contact: np.ndarray | None = None
        self._press = 0.0
        self._handle: np.ndarray | None = None  # last pressed anchor
        self._yaw: float | None = None
        self._lean = 0.0
        self._lean_dir = np.array([1.0, 0.0])
        self._section: SectionShape | None = None  # leaned footprint's belly section, None: upright outline

    def reset(self) -> None:
        """Lifted brush, deflection at `init_angle_deg`, press level 0, no yaw reference, vertical handle."""
        self._dir = self._init_dir.copy()
        self._contact = None
        self._press = 0.0
        self._handle = None
        self._yaw = None
        self._lean = 0.0
        self._lean_dir = np.array([1.0, 0.0])
        self._section = None

    def state(self) -> DraggedBrushState:
        """A copy of the bristle state (module docstring)."""
        return DraggedBrushState(contact=None if self._contact is None else self._contact.copy(),
                                 deflection=self._dir.copy(), press=float(self._press),
                                 anchor=None if self._handle is None else self._handle.copy())

    def set_lean(self, lean: float, lean_azimuth: float) -> None:
        """Handle lean (rad from vertical, [0, pi / 2)) towards the world-xy azimuth `lean_azimuth` (rad) for the next
        `advance` (module docstring). With a leaned footprint the lean must keep tip_gain * lean and width_gain * lean
        below 1 and section * lean + atan(k_width) below pi / 2."""
        if not (math.isfinite(lean) and math.isfinite(lean_azimuth)) or not 0.0 <= lean < 0.5 * math.pi:
            raise ValueError(f"lean {lean}, azimuth {lean_azimuth}: expected a finite lean in [0, pi / 2)")
        leaned = self._config.lean_footprint
        section: SectionShape | None = None
        if leaned is not None and lean != 0.0:
            if leaned.tip_gain * lean >= 1.0 or leaned.width_gain * lean >= 1.0:
                raise ValueError(f"lean {lean}: tip_gain {leaned.tip_gain} or width_gain {leaned.width_gain} times "
                                 f"the lean reaches 1")
            section = SectionShape.of(leaned.section * float(lean), self._config.k_width)
        self._lean = float(lean)
        self._lean_dir = np.array([math.cos(lean_azimuth), math.sin(lean_azimuth)])
        self._section = section

    def set_yaw(self, yaw: float) -> None:
        """Handle yaw about world z (rad, absolute); the change since the previous call twists the bristle state
        (module docstring). The first call after `reset` only sets the reference."""
        if not math.isfinite(yaw):
            raise ValueError(f"yaw {yaw}, expected a finite angle")
        previous = self._yaw
        self._yaw = float(yaw)
        if previous is None:
            return
        delta = math.remainder(self._yaw - previous, 2.0 * math.pi)
        if delta == 0.0:
            return
        if self._contact is None or self._handle is None:
            self._dir = self._rotate(self._dir, delta)
            return
        angle = self._config.twist_gain * delta
        self._contact = self._handle + self._rotate(self._contact - self._handle, angle)
        self._dir = self._rotate(self._dir, angle)

    def advance(self, tip_xy: np.ndarray, depth: float) -> BrushFootprint | None:
        """Moves the handle to `tip_xy` (2,) at press depth `depth` (m); the footprint there, None when depth <= 0."""
        if depth <= 0.0:
            self._contact = None
            self._press = 0.0
            self._handle = None
            return None
        c = self._config
        h = np.array(tip_xy, dtype=float).reshape(2)
        d = min(depth, self._max_depth)
        lag = c.lag_touch + c.k_lag * d
        if self._lean == 0.0:
            anchor = ferrule = h
        else:
            anchor = h + (d * math.tan(self._lean)) * self._lean_dir
            ferrule = h + (self._ferrule_length * math.sin(self._lean)) * self._lean_dir
        if self._contact is None:  # touch-down: at the lag along the kept deflection, a loose update
            self._contact = anchor + lag * self._dir
            self._press = min(1.0, self._press + self._press_step)
            if self._lean != 0.0:
                self._trail_from(ferrule)
            self._handle = anchor
            return self._footprint(anchor, d, lag)
        offset = self._contact - anchor
        dist = float(np.linalg.norm(offset))
        if dist > lag + TENSION_TOL:
            towed = anchor + (lag / dist) * offset
            self._press = max(0.0, self._press - float(np.linalg.norm(towed - self._contact)) / c.release_at(d))
            self._contact = towed
            offset = towed - anchor
            dist = lag
        else:
            self._press = min(1.0, self._press + self._press_step * self._growth_weight(anchor))
        if self._lean != 0.0:
            self._trail_from(ferrule)
        elif dist > MIN_NORM:
            self._dir = offset / dist
        self._handle = anchor
        return self._footprint(anchor, d, lag)

    def swept_width(self, depth: float, heading: np.ndarray, bristle_dir: np.ndarray) -> float:
        """Width (m) of the band covered by the dragged footprint (press level 0) at `depth` with unit `bristle_dir`
        (2,) moving along `heading` (2,): the outline's extent perpendicular to the heading. 0 when depth <= 0."""
        if depth <= 0.0:
            return 0.0
        c = self._config
        d = min(depth, self._max_depth)
        rho = c.k_width * d
        reach = c.k_tip * d
        h = np.asarray(heading, dtype=float)
        h = h / np.linalg.norm(h)
        normal = np.array([-h[1], h[0]])
        return float(rho + max(rho, reach * abs(float(np.dot(bristle_dir, normal)))))

    def _trail_from(self, ferrule: np.ndarray) -> None:
        """Leaned handle: u from the ferrule's xy through the contact (module docstring, steps 2 and 4)."""
        trail = self._contact - ferrule
        norm = float(np.linalg.norm(trail))
        if norm > MIN_NORM:
            self._dir = trail / norm

    def _growth_weight(self, handle: np.ndarray) -> float:
        """Press growth weight of a loose update moving the anchor to `handle` (module docstring, step 3)."""
        if self._config.swing_growth == 1.0 or self._handle is None:
            return 1.0
        step = handle - self._handle
        length = float(np.linalg.norm(step))
        if length <= HELD_STEP:
            return 1.0
        along = abs(float(np.dot(step, self._dir))) / length
        return self._config.swing_growth + (1.0 - self._config.swing_growth) * along

    def _footprint(self, handle: np.ndarray, d: float, lag: float) -> BrushFootprint:
        c = self._config
        centre = self._contact.copy()
        grown = (c.press_ratio - 1.0) * self._press
        rho = c.k_width * d * (1.0 + grown)
        folded = 1.0 - min(1.0, float(np.linalg.norm(centre - handle)) / lag)
        reach = c.k_tip * d * (1.0 + c.tip_growth * grown) * (1.0 - c.tip_compression * folded)
        if self._section is not None:
            return self._leaned_footprint(handle, centre, rho, reach)
        tip = centre + reach * self._dir
        phi = float(np.arctan2(self._dir[1], self._dir[0]))
        if reach > rho:
            half = float(np.arccos(rho / reach))
            angles = np.linspace(phi + half, phi + 2.0 * np.pi - half, ARC_VERTICES + 1)
            arc = centre + rho * np.stack([np.cos(angles), np.sin(angles)], axis=1)
            polygon = np.vstack([tip[None, :], arc])
        else:
            angles = phi + np.linspace(0.0, 2.0 * np.pi, ARC_VERTICES, endpoint=False)
            polygon = centre + rho * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return BrushFootprint(centre_xy=centre, radius=rho, tip_xy=tip, bristle_dir=self._dir.copy(),
                              polygon_xy=polygon, handle_xy=handle)

    def _leaned_footprint(self, handle: np.ndarray, centre: np.ndarray, rho: float, reach: float) -> BrushFootprint:
        """Step 5 with the leaned footprint (module docstring): `rho`, `reach` (m) as of the upright step 5."""
        leaned = self._config.lean_footprint
        tilt = self._lean * -float(self._dir @ self._lean_dir)
        rho = rho * (1.0 + leaned.width_gain * tilt)
        reach = reach * (1.0 + leaned.tip_gain * tilt)
        tip = centre + reach * self._dir
        polygon = SectionOutline.polygon(centre, rho, self._lean_dir, self._section, tip, ARC_VERTICES)
        return BrushFootprint(centre_xy=centre, radius=rho, tip_xy=tip, bristle_dir=self._dir.copy(),
                              polygon_xy=polygon, handle_xy=handle)

    @staticmethod
    def _rotate(v: np.ndarray, angle: float) -> np.ndarray:
        cos, sin = math.cos(angle), math.sin(angle)
        return np.array([cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]])
