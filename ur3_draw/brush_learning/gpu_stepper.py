"""The brush stepper batched on the GPU (torch, float64): `batch` independent brushes, each the `BrushStepper` of
`brush_stepper.py` (ideal tracking, 6-axis pose, `InkSubsteps` sub-steps, `DraggedFootprintModel` with the leaned
footprint, `PaperRaster.stamp` into a canvas raster), written with the same formulas in the same order so that the
ink equals the CPU stepper's (`scripts/brush_learning_check_gpu_stepper.py` measures the differing pixels).

`reset(poses)`: every brush lifted, its raster cleared, the commanded pose set to the clipped 6-axis pose and run as
one sub-step. `step(actions, active)`: the brushes in `active` (all by default) move their commanded pose by the
action (clipped) and run `INK_SUBSTEPS` sub-steps; the others keep their state and ink. `mask()` (B, H, W) bool,
`pose()` (B, 6), `state_vector()` (B, `STATE_DIM`) as the CPU stepper's. `load_state(states, poses)` sets the
brushes to the state a step leaves (the inverse of `state_vector` with the commanded pose; raster cleared).
`replay_iou(rows, lengths, targets)` replays plan rows (as `replay_farm.replay_iou`) and scores the ink against the
targets. `snapshot()` returns every dynamic field (`BrushStepperState`, the raster excluded) and `restore(state)` sets
them, so that a run continues exactly from a recorded step; `load_ink(raster)` sets the raster.

Footprint outlines have `ARC_VERTICES` + 2 vertices; an outline without the tip (the tip inside the belly) has
`ARC_VERTICES` and is padded with its last vertex, which adds zero-length edges only.
"""

import math
from dataclasses import dataclass, fields

import torch

from ur3_draw.brush.footprint_model import ARC_VERTICES
from ur3_draw.brush_learning.brush_stepper import MAX_HEIGHT_MM, STATE_DIM
from ur3_draw.brush_learning.canvas_frame import MM_PER_M
from ur3_draw.brush_learning.pose6 import MAX_LEAN, POSE6_DIM
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, INK_SUBSTEPS

MIN_NORM: float = 1e-12
TENSION_TOL: float = 1e-9
HELD_STEP: float = 1e-9
TWO_PI: float = 2.0 * math.pi


def _ieee_remainder(x: torch.Tensor) -> torch.Tensor:
    """math.remainder(x, 2 pi): x - 2 pi n, n the nearest integer (ties to even)."""
    return x - TWO_PI * torch.round(x / TWO_PI)


def _norm(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1])


def _rotate(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.stack([cos * v[..., 0] - sin * v[..., 1], sin * v[..., 0] + cos * v[..., 1]], dim=-1)


def _linspace(start: torch.Tensor, stop: torch.Tensor, num: int, endpoint: bool) -> torch.Tensor:
    """(N,), (N,) -> (N, num) as numpy.linspace: start + k * step, the last value `stop` with the endpoint."""
    div = num - 1 if endpoint else num
    step = (stop - start) / div
    k = torch.arange(num, dtype=start.dtype, device=start.device)
    y = k[None, :] * step[:, None] + start[:, None]
    if endpoint:
        y[:, -1] = stop
    return y


@dataclass(frozen=True)
class BrushStepperState:
    """Every dynamic field of `GpuBrushStepper` but the raster, (B, ...) each."""
    pose6: torch.Tensor
    dir: torch.Tensor
    contact: torch.Tensor
    pressed: torch.Tensor
    press: torch.Tensor
    handle: torch.Tensor
    has_handle: torch.Tensor
    yaw: torch.Tensor
    has_yaw: torch.Tensor
    last_xy: torch.Tensor
    last_depth: torch.Tensor
    last_yaw: torch.Tensor
    last_lean: torch.Tensor

    def select(self, index: torch.Tensor) -> "BrushStepperState":
        return BrushStepperState(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


class GpuBrushStepper:
    def __init__(self, config: BrushConfig, canvas_mm: float, batch: int, device: torch.device) -> None:
        c = config.dragged
        if c is None:
            raise ValueError("the GPU stepper needs the dragged-contact model")
        self.c = c
        self.lean_cfg = c.lean_footprint
        self.batch = batch
        self.device = device
        self.max_depth = float(config.max_depth)
        self.max_depth_mm = config.max_depth * MM_PER_M
        self.ferrule = float(config.tuft_length)
        self.press_step = INK_SUBSTEP_DT / c.press_time
        self.canvas_mm = float(canvas_mm)
        self.px_per_mm = config.paper_px_per_m / MM_PER_M
        size = canvas_mm / MM_PER_M
        shape = int(round(size * config.paper_px_per_m))
        self.shape = (shape, shape)
        self.origin = size / 2.0 - size / 2.0
        self.scale = shape / size
        angle = math.radians(c.init_angle_deg)
        self.init_dir = torch.tensor([-math.sin(angle), math.cos(angle)], dtype=torch.float64, device=device)
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
        self.raster = torch.zeros(batch, shape, shape, dtype=torch.uint8, device=device)
        self.pose6 = z(batch, POSE6_DIM)
        self.dir = self.init_dir.expand(batch, 2).clone()
        self.contact = z(batch, 2)
        self.pressed = torch.zeros(batch, dtype=torch.bool, device=device)
        self.press = z(batch)
        self.handle = z(batch, 2)
        self.has_handle = torch.zeros(batch, dtype=torch.bool, device=device)
        self.yaw = z(batch)
        self.has_yaw = torch.zeros(batch, dtype=torch.bool, device=device)
        self.last_xy = z(batch, 2)
        self.last_depth = z(batch)
        self.last_yaw = z(batch)
        self.last_lean = z(batch, 2)

    # pose ---------------------------------------------------------------------------------------------------------
    def _clip(self, pose: torch.Tensor) -> torch.Tensor:
        depth = torch.clamp(pose[:, 2], -MAX_HEIGHT_MM, self.max_depth_mm)
        lean_vec = pose[:, 4:6]
        lean = self._lean_magnitude(lean_vec)
        over = lean > MAX_LEAN
        factor = torch.where(over, MAX_LEAN / torch.where(over, lean, torch.ones_like(lean)), torch.ones_like(lean))
        lean_vec = torch.where(over[:, None], lean_vec * factor[:, None], lean_vec)
        return torch.cat([pose[:, 0:2], depth[:, None], pose[:, 3:4], lean_vec], dim=1)

    def _substep_pose(self, pose: torch.Tensor) -> tuple[torch.Tensor, ...]:
        xy = torch.stack([pose[:, 1], pose[:, 0]], dim=-1) / MM_PER_M
        lean = torch.stack([pose[:, 5], pose[:, 4]], dim=-1)
        return xy, pose[:, 2] / MM_PER_M, pose[:, 3].clone(), lean

    # API ----------------------------------------------------------------------------------------------------------
    def reset(self, poses: torch.Tensor) -> None:
        b, dev = self.batch, self.device
        self.raster.zero_()
        self.dir = self.init_dir.expand(b, 2).clone()
        self.contact = torch.zeros(b, 2, dtype=torch.float64, device=dev)
        self.pressed = torch.zeros(b, dtype=torch.bool, device=dev)
        self.press = torch.zeros(b, dtype=torch.float64, device=dev)
        self.handle = torch.zeros(b, 2, dtype=torch.float64, device=dev)
        self.has_handle = torch.zeros(b, dtype=torch.bool, device=dev)
        self.yaw = torch.zeros(b, dtype=torch.float64, device=dev)
        self.has_yaw = torch.zeros(b, dtype=torch.bool, device=dev)
        self.pose6 = self._clip(poses.to(torch.float64))
        xy, depth, yaw, lean = self._substep_pose(self.pose6)
        everyone = torch.ones(b, dtype=torch.bool, device=self.device)
        self._substep(xy, depth, yaw, lean, everyone)
        self.last_xy, self.last_depth, self.last_yaw, self.last_lean = xy, depth, yaw, lean

    def step(self, actions: torch.Tensor, active: torch.Tensor | None = None) -> None:
        if active is None:
            active = torch.ones(self.batch, dtype=torch.bool, device=self.device)
        new = self._clip(self.pose6 + actions.to(torch.float64))
        self.pose6 = torch.where(active[:, None], new, self.pose6)
        xy, depth, yaw, lean = self._substep_pose(self.pose6)
        pressed = (self.last_depth > 0.0) & (depth > 0.0)
        turn = _ieee_remainder(yaw - self.last_yaw)
        for k in range(1, INK_SUBSTEPS + 1):
            a = k / INK_SUBSTEPS
            sub_xy = (1.0 - a) * self.last_xy + a * xy
            if k == INK_SUBSTEPS:
                sub_depth = torch.where(pressed, (1.0 - a) * self.last_depth + a * depth, depth)
            else:
                sub_depth = torch.where(pressed, (1.0 - a) * self.last_depth + a * depth, torch.zeros_like(depth))
            sub_yaw = self.last_yaw + a * turn
            sub_lean = (1.0 - a) * self.last_lean + a * lean
            self._substep(sub_xy, sub_depth, sub_yaw, sub_lean, active)
        a = active
        self.last_xy = torch.where(a[:, None], xy, self.last_xy)
        self.last_depth = torch.where(a, depth, self.last_depth)
        self.last_yaw = torch.where(a, yaw, self.last_yaw)
        self.last_lean = torch.where(a[:, None], lean, self.last_lean)

    def mask(self) -> torch.Tensor:
        return self.raster > 0

    def pose(self) -> torch.Tensor:
        return self.pose6.clone()

    def state_vector(self) -> torch.Tensor:
        out = torch.zeros(self.batch, STATE_DIM, dtype=torch.float64, device=self.device)
        contact_mm = torch.stack([self.contact[:, 1], self.contact[:, 0]], dim=-1) * MM_PER_M
        out[:, 0] = self.pressed.to(torch.float64)
        out[:, 1:3] = torch.where(self.pressed[:, None], contact_mm - self.pose6[:, :2], torch.zeros_like(contact_mm))
        out[:, 3:5] = torch.stack([self.dir[:, 1], self.dir[:, 0]], dim=-1)
        out[:, 5] = self.press
        out[:, 6] = self.pose6[:, 2]
        out[:, 7:9] = self.pose6[:, 4:6]
        return out

    def load_state(self, states: torch.Tensor, poses: torch.Tensor) -> None:
        """Brushes at the end of a step: `states` (B, `STATE_DIM`, `state_vector` layout) and commanded `poses` (B, 6;
        its depth and lean replaced by the state's). The handle is the anchor of the pose, the deflection, contact and
        press level the state's; the raster is cleared."""
        dev = self.device
        st = states.to(torch.float64)
        pose = torch.cat([poses[:, 0:2].to(torch.float64), st[:, 6:7], poses[:, 3:4].to(torch.float64), st[:, 7:9]],
                         dim=1)
        self.raster.zero_()
        self.pose6 = self._clip(pose)
        xy, depth, yaw, lean_vec = self._substep_pose(self.pose6)
        self.last_xy, self.last_depth, self.last_yaw, self.last_lean = xy, depth, yaw, lean_vec
        pressed = st[:, 0] > 0.5
        lean, lean_dir, leaned = self._lean_polar(lean_vec)
        d = torch.clamp(depth, max=self.max_depth)
        anchor = torch.where(leaned[:, None], xy + (d * torch.tan(lean))[:, None] * lean_dir, xy)
        zero2 = torch.zeros(self.batch, 2, dtype=torch.float64, device=dev)
        contact_mm = st[:, 1:3] + self.pose6[:, 0:2]
        self.contact = torch.where(pressed[:, None], torch.stack([contact_mm[:, 1], contact_mm[:, 0]], -1) / MM_PER_M,
                                   zero2)
        self.dir = torch.stack([st[:, 4], st[:, 3]], dim=-1)
        self.press = torch.where(pressed, st[:, 5], torch.zeros_like(st[:, 5]))
        self.pressed = pressed
        self.handle = torch.where(pressed[:, None], anchor, zero2)
        self.has_handle = pressed.clone()
        self.yaw = yaw.clone()
        self.has_yaw = torch.ones(self.batch, dtype=torch.bool, device=dev)

    def snapshot(self) -> BrushStepperState:
        return BrushStepperState(**{f.name: getattr(self, f.name).detach().clone() for f in fields(BrushStepperState)})

    def restore(self, state: BrushStepperState) -> None:
        """Every dynamic field from `state` (batch `batch`); the ink is kept."""
        for f in fields(BrushStepperState):
            setattr(self, f.name, getattr(state, f.name).clone())

    def load_ink(self, raster: torch.Tensor) -> None:
        """The raster set to (B, H, W) bool."""
        self.raster = raster.to(torch.uint8).contiguous() * 255

    def replay_iou(self, rows: torch.Tensor, lengths: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """(B, T, 6) rows (padded), (B,) lengths, (B, H, W) bool targets -> (B,) IoU of each replay."""
        rows = rows.to(torch.float64)
        self.reset(rows[:, 0])
        for t in range(rows.shape[1] - 1):
            active = (t + 1) < lengths
            if not bool(active.any()):
                break
            self.step(rows[:, t + 1] - self.pose6, active)
        m = self.mask()
        inter = (m & targets).flatten(1).sum(-1).to(torch.float64)
        union = (m | targets).flatten(1).sum(-1).to(torch.float64)
        return inter / union.clamp_min(1.0)

    # model ----------------------------------------------------------------------------------------------------------
    def _substep(self, xy: torch.Tensor, depth: torch.Tensor, yaw: torch.Tensor, lean_vec: torch.Tensor,
                 active: torch.Tensor) -> None:
        c = self.c
        # set_yaw
        delta = _ieee_remainder(yaw - self.yaw)
        turn = active & self.has_yaw & self._turning(delta)
        planted = self.pressed & self.has_handle
        free = turn & ~planted
        self.dir = torch.where(free[:, None], _rotate(self.dir, delta), self.dir)
        twist = turn & planted
        angle = c.twist_gain * delta
        self.contact = torch.where(twist[:, None], self.handle + _rotate(self.contact - self.handle, angle),
                                   self.contact)
        self.dir = torch.where(twist[:, None], _rotate(self.dir, angle), self.dir)
        self.yaw = torch.where(active, yaw, self.yaw)
        self.has_yaw = self.has_yaw | active
        # set_lean
        lean, lean_dir, leaned = self._lean_polar(lean_vec)
        # advance
        lift = active & (depth <= 0.0)
        self.contact = torch.where(lift[:, None], torch.zeros_like(self.contact), self.contact)
        self.press = torch.where(lift, torch.zeros_like(self.press), self.press)
        self.pressed = self.pressed & ~lift
        self.has_handle = self.has_handle & ~lift
        go = active & (depth > 0.0)
        d = torch.clamp(depth, max=self.max_depth)
        lag = c.lag_touch + c.k_lag * d
        h = xy
        anchor = torch.where(leaned[:, None], h + (d * torch.tan(lean))[:, None] * lean_dir, h)
        ferrule = torch.where(leaned[:, None], h + (self.ferrule * torch.sin(lean))[:, None] * lean_dir, h)
        touch = go & ~self.pressed
        cont = go & self.pressed
        # touch-down
        touch_contact = anchor + lag[:, None] * self.dir
        new_contact = torch.where(touch[:, None], touch_contact, self.contact)
        press = torch.where(touch, torch.clamp(self.press + self.press_step, max=1.0), self.press)
        # continuing
        offset = self.contact - anchor
        dist = self._norm(offset)
        safe = torch.where(dist > 0.0, dist, torch.ones_like(dist))
        towed = anchor + (lag / safe)[:, None] * offset
        release = c.release_length + c.k_release * d
        towed_press = torch.clamp(self.press - self._norm(towed - self.contact) / release, min=0.0)
        weight = self._growth_weight(anchor)
        w = self._tension_weight(dist, lag)
        if w is None:
            tension = cont & (dist > lag + TENSION_TOL)
            new_contact = torch.where(tension[:, None], towed, new_contact)
            press = torch.where(tension, towed_press, press)
            loose = cont & ~tension
            press = torch.where(loose, torch.clamp(self.press + self.press_step * weight, max=1.0), press)
            offset = torch.where(tension[:, None], towed - anchor, offset)
            dist = torch.where(tension, lag, dist)
        else:  # relaxed switch (`diff_stepper.py`): towed and loose updates blended by the tension weight
            loose_press = torch.clamp(self.press + self.press_step * weight, max=1.0)
            new_contact = torch.where(cont[:, None], w[:, None] * towed + (1.0 - w[:, None]) * self.contact,
                                      new_contact)
            press = torch.where(cont, w * towed_press + (1.0 - w) * loose_press, press)
            offset = w[:, None] * (towed - anchor) + (1.0 - w[:, None]) * offset
            dist = w * lag + (1.0 - w) * dist
        self.contact = new_contact
        self.press = press
        # deflection: trail from the ferrule when leaned, else from the offset
        trail = self.contact - ferrule
        tnorm = self._norm(trail)
        trail_ok = go & leaned & (tnorm > MIN_NORM)
        self.dir = torch.where(trail_ok[:, None],
                               trail / torch.where(tnorm > 0.0, tnorm, torch.ones_like(tnorm))[:, None], self.dir)
        off_ok = cont & ~leaned & (dist > MIN_NORM)
        self.dir = torch.where(off_ok[:, None],
                               offset / torch.where(dist > 0.0, dist, torch.ones_like(dist))[:, None], self.dir)
        self.handle = torch.where(go[:, None], anchor, self.handle)
        self.has_handle = self.has_handle | go
        self.pressed = self.pressed | go
        if self._inks(go):
            self._ink(anchor, d, lag, lean, lean_dir, leaned, lean_vec, go)

    # hooks: exact maths and the hard raster here, safe maths and a soft raster in `diff_stepper.py` -----------------
    def _norm(self, v: torch.Tensor) -> torch.Tensor:
        return _norm(v)

    def _lean_magnitude(self, lean_vec: torch.Tensor) -> torch.Tensor:
        return torch.hypot(lean_vec[:, 0], lean_vec[:, 1])

    def _turning(self, delta: torch.Tensor) -> torch.Tensor:
        """Brushes whose yaw changes by `delta` turn (`set_yaw`): delta != 0."""
        return delta != 0.0

    def _tension_weight(self, dist: torch.Tensor, lag: torch.Tensor) -> torch.Tensor | None:
        """None: the exact switch between towing and a loose contact at lag + `TENSION_TOL`."""
        return None

    def _lean_polar(self, lean_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lean (B,), its world direction (B, 2) as `set_lean` forms it (cos, sin of the azimuth) and lean != 0."""
        lean = torch.hypot(lean_vec[:, 0], lean_vec[:, 1])
        azimuth = torch.atan2(lean_vec[:, 1], lean_vec[:, 0])
        lean_dir = torch.stack([torch.cos(azimuth), torch.sin(azimuth)], dim=-1)
        return lean, lean_dir, lean != 0.0

    def _inks(self, go: torch.Tensor) -> bool:
        """Whether the sub-step stamps the footprints of the brushes `go`: when any is down (a host sync)."""
        return bool(go.any())

    def _ink(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
             lean_dir: torch.Tensor, leaned: torch.Tensor, lean_vec: torch.Tensor, go: torch.Tensor) -> None:
        self._stamp(self._footprint(handle, d, lag, lean, lean_dir, leaned), go)

    def _growth_weight(self, anchor: torch.Tensor) -> torch.Tensor:
        sg = self.c.swing_growth
        if sg == 1.0:
            return torch.ones(self.batch, dtype=torch.float64, device=self.device)
        step = anchor - self.handle
        length = self._norm(step)
        along = torch.abs(step[:, 0] * self.dir[:, 0] + step[:, 1] * self.dir[:, 1]) / torch.where(
            length > 0.0, length, torch.ones_like(length))
        w = sg + (1.0 - sg) * along
        return torch.where(~self.has_handle | (length <= HELD_STEP), torch.ones_like(w), w)

    def _footprint_params(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
                          lean_dir: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Belly centre, upright radius and reach, leaned radius and tip (world m), as `DraggedFootprintModel` forms
        them (step 5 and the leaned footprint)."""
        c = self.c
        centre = self.contact
        grown = (c.press_ratio - 1.0) * self.press
        rho = c.k_width * d * (1.0 + grown)
        folded = 1.0 - torch.clamp(self._norm(centre - handle) / lag, max=1.0)
        reach = c.k_tip * d * (1.0 + c.tip_growth * grown) * (1.0 - c.tip_compression * folded)
        if self.lean_cfg is None:
            return centre, rho, reach, rho, centre + reach[:, None] * self.dir
        lc = self.lean_cfg
        tilt = lean * -(self.dir[:, 0] * lean_dir[:, 0] + self.dir[:, 1] * lean_dir[:, 1])
        rho_l = rho * (1.0 + lc.width_gain * tilt)
        reach_l = reach * (1.0 + lc.tip_gain * tilt)
        return centre, rho, reach, rho_l, centre + reach_l[:, None] * self.dir

    def _footprint(self, handle: torch.Tensor, d: torch.Tensor, lag: torch.Tensor, lean: torch.Tensor,
                   lean_dir: torch.Tensor, leaned: torch.Tensor) -> torch.Tensor:
        """(B, ARC_VERTICES + 2, 2) world outlines."""
        centre, rho, reach, rho_l, tip = self._footprint_params(handle, d, lag, lean, lean_dir)
        upright = self._upright_outline(centre, rho, reach)
        if self.lean_cfg is None:
            return upright
        leaned_outline = self._section_outline(centre, rho_l, lean_dir, self.lean_cfg.section * lean, tip)
        return torch.where(leaned[:, None, None], leaned_outline, upright)

    def _pad(self, arc: torch.Tensor) -> torch.Tensor:
        return torch.cat([arc, arc[:, -1:].expand(-1, 2, -1)], dim=1)

    def _upright_outline(self, centre: torch.Tensor, rho: torch.Tensor, reach: torch.Tensor) -> torch.Tensor:
        tip = centre + reach[:, None] * self.dir
        phi = torch.atan2(self.dir[:, 1], self.dir[:, 0])
        long_tip = reach > rho
        half = torch.acos(torch.where(long_tip, rho / torch.where(reach > 0.0, reach, torch.ones_like(reach)),
                                      torch.ones_like(rho)))
        ang_tip = _linspace(phi + half, phi + TWO_PI - half, ARC_VERTICES + 1, endpoint=True)
        arc_tip = centre[:, None, :] + rho[:, None, None] * torch.stack([torch.cos(ang_tip), torch.sin(ang_tip)], -1)
        with_tip = torch.cat([tip[:, None, :], arc_tip], dim=1)
        zero = torch.zeros_like(phi)
        ang_disc = phi[:, None] + _linspace(zero, zero + TWO_PI, ARC_VERTICES, endpoint=False)
        disc = centre[:, None, :] + rho[:, None, None] * torch.stack([torch.cos(ang_disc), torch.sin(ang_disc)], -1)
        return torch.where(long_tip[:, None, None], with_tip, self._pad(disc))

    def _section_outline(self, contact: torch.Tensor, radius: torch.Tensor, t: torch.Tensor, section_lean: torch.Tensor,
                         tip: torch.Tensor) -> torch.Tensor:
        k = self.c.k_width
        gamma = math.atan(k)
        upper = torch.tan(section_lean + gamma)
        lower = torch.tan(section_lean - gamma)
        x = 0.5 * (upper + lower)
        y2 = ((x * torch.sin(section_lean) + torch.cos(section_lean)) / math.cos(gamma)) ** 2 - x * x - 1.0
        along = 0.5 * (upper - lower) / k
        across = torch.sqrt(torch.clamp(y2, min=0.0)) / k
        offset = (x - torch.tan(section_lean)) / k
        n = torch.stack([-t[:, 1], t[:, 0]], dim=-1)
        centre = contact + (radius * offset)[:, None] * t
        a = radius * along
        b = radius * across
        rel = tip - centre
        q0 = (rel[:, 0] * t[:, 0] + rel[:, 1] * t[:, 1]) / a
        q1 = (rel[:, 0] * n[:, 0] + rel[:, 1] * n[:, 1]) / b
        qn = torch.hypot(q0, q1)
        phi = torch.atan2(q1, q0)
        outside = qn > 1.0
        half = torch.acos(torch.where(outside, 1.0 / torch.where(qn > 0.0, qn, torch.ones_like(qn)),
                                      torch.ones_like(qn)))
        ang_tip = _linspace(phi + half, phi + TWO_PI - half, ARC_VERTICES + 1, endpoint=True)
        zero = torch.zeros_like(phi)
        ang_disc = phi[:, None] + _linspace(zero, zero + TWO_PI, ARC_VERTICES, endpoint=False)

        def arc(angles: torch.Tensor) -> torch.Tensor:
            return (centre[:, None, :] + (a[:, None] * torch.cos(angles))[..., None] * t[:, None, :]
                    + (b[:, None] * torch.sin(angles))[..., None] * n[:, None, :])

        with_tip = torch.cat([tip[:, None, :], arc(ang_tip)], dim=1)
        return torch.where(outside[:, None, None], with_tip, self._pad(arc(ang_disc)))

    def _stamp(self, polygon: torch.Tensor, go: torch.Tensor) -> None:
        """`PaperRaster.stamp` for the outlines of the brushes in `go`."""
        idx = torch.nonzero(go)[:, 0]
        p = (polygon[idx] - self.origin) * self.scale  # (N, V, 2) continuous (row, column)
        rows, cols = self.shape
        i0 = torch.clamp(torch.ceil(p[:, :, 0].min(1).values - 0.5), min=0).long()
        i1 = torch.clamp(torch.floor(p[:, :, 0].max(1).values - 0.5), max=rows - 1).long()
        span = int((i1 - i0).max().item()) + 1
        if span <= 0:
            return
        r = torch.arange(span, device=self.device)
        row_idx = i0[:, None] + r[None, :]  # (N, R)
        row_ok = row_idx <= i1[:, None]
        centres = row_idx.to(torch.float64) + 0.5
        a, b = p, torch.roll(p, -1, dims=1)
        rise = b[:, :, 0] - a[:, :, 0]
        sloped = rise != 0.0
        t = (centres[:, :, None] - a[:, None, :, 0]) / torch.where(sloped, rise, torch.ones_like(rise))[:, None, :]
        crossing = sloped[:, None, :] & (t >= 0.0) & (t <= 1.0)
        cc = a[:, None, :, 1] + t * (b[:, :, 1] - a[:, :, 1])[:, None, :]
        inf = torch.full_like(cc, math.inf)
        c_min = torch.where(crossing, cc, inf).min(-1).values
        c_max = torch.where(crossing, cc, -inf).max(-1).values
        hit = torch.isfinite(c_min) & row_ok
        any_hit = hit.any(1)
        j0 = torch.clamp(torch.ceil(torch.where(hit, c_min, torch.full_like(c_min, math.inf)).min(1).values - 0.5),
                         min=0)
        j1 = torch.clamp(torch.floor(torch.where(hit, c_max, torch.full_like(c_max, -math.inf)).max(1).values - 0.5),
                         max=cols - 1)
        ok = any_hit & (j1 >= j0)
        if not bool(ok.any()):
            return
        j0 = torch.where(ok, j0, torch.zeros_like(j0)).long()
        j1 = torch.where(ok, j1, torch.zeros_like(j1)).long()
        cspan = int((j1 - j0).max().item()) + 1
        q = torch.arange(cspan, device=self.device)
        col_idx = j0[:, None] + q[None, :]  # (N, C)
        col_ok = col_idx <= j1[:, None]
        col_centres = col_idx.to(torch.float64) + 0.5
        inside = ((col_centres[:, None, :] >= c_min[:, :, None]) & (col_centres[:, None, :] <= c_max[:, :, None])
                  & hit[:, :, None] & col_ok[:, None, :] & ok[:, None, None])
        n_i, r_i, c_i = torch.nonzero(inside, as_tuple=True)
        env = idx[n_i]
        flat = (env * rows + row_idx[n_i, r_i]) * cols + col_idx[n_i, c_i]
        self.raster.view(-1)[flat] = 255
