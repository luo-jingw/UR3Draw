"""Press depth along a stroke from its width profile, by inverting the footprint model's swept width.

Heading h_k at sample k: the direction from sample k - 1 to sample k (sample 0: towards sample 1); a sample that
coincides with its predecessor takes the heading of the nearest moving segment.

`direction` False (naive, the prototype's rule): the bristles are taken to trail along the heading, so the swept
width is that of the centred brush, `swept_width(d, h, h)` = 2 k_radius d, and d = half-width / k_radius.

`direction` True: the bristle direction is simulated with the footprint model along the samples as `BrushInk` will
advance it: a touch-down at sample 0 (bristles at the tip set), then `substeps` linearly interpolated updates between
consecutive samples, at a positive depth (the turning does not depend on the depth). The swept width per depth at
sample k is `swept_width(max_depth, h_k, u) / max_depth` with u the bristle direction at sample k.

Swing guard (`swing_window` > 0, ISSUE-009): where the stroke heading passes the tip-set direction, the bristles'
equilibrium direction flips and the tip swings across the stroke over a few `turn_length` of travel; the band is then
wider than the local bristle direction predicts. The guard applies to samples whose heading lies within
`swing_band_deg` of the tip-set direction: there u is the simulated direction, among the sub-step directions within
`swing_window` of arc length of the sample, that reaches farthest across h_k (the largest |u . n_k|, which gives the
largest swept width). Other samples, and every sample when `swing_window` is 0, use the local direction.

Depth: the target width is twice the half-width; the swept width is proportional to the depth up to `max_depth`
(belly radius and bristle reach both scale with d), so d_k = target_k / width_per_depth_k, clipped to
[0, `max_depth`]. A sample whose target exceeds the width at `max_depth` is clipped.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush_planning.stroke_profile import StrokeSamples
from ur3_draw.config.brush_config import BrushConfig

MIN_SEGMENT: float = 1e-9  # m, segment length below which a sample has no own heading
CLIP_TOLERANCE: float = 1e-12  # m


@dataclass(frozen=True)
class PressProfile:
    depth: np.ndarray  # (N,) m, planned press depth, in [0, max_depth]
    target_width: np.ndarray  # (N,) m, twice the half-width
    heading: np.ndarray  # (N, 2) unit, painter (= world) axes
    bristle_dir: np.ndarray  # (N, 2) unit, simulated bristle direction at each sample (naive: the heading reversed)
    width_per_depth: np.ndarray  # (N,) swept width per metre of depth used for the inversion
    clipped: np.ndarray  # (N,) bool, target wider than the swept width at max_depth


class PressPlanner:
    def __init__(self, config: BrushConfig, direction: bool, swing_window: float, swing_band_deg: float,
                 substeps: int) -> None:
        """`config`: the brush of the footprint model passed to `depths`; `swing_window`: m, 0 disables the guard;
        `swing_band_deg`: guarded headings around the tip-set direction; `substeps`: footprint updates between
        consecutive samples (`BrushInk`'s per control step)."""
        if swing_window < 0.0 or swing_band_deg < 0.0 or substeps < 1:
            raise ValueError(f"swing_window {swing_window}, swing_band_deg {swing_band_deg}, substeps {substeps}")
        self.config = config
        self.direction = direction
        self.swing_window = swing_window
        self.swing_band_deg = swing_band_deg
        self.substeps = substeps
        angle = np.radians(config.tip_set_angle_deg)
        self.tip_set = np.array([-np.sin(angle), np.cos(angle)])  # view (right, up) -> world (x, y)

    def depths(self, samples: StrokeSamples, model: BrushFootprintModel) -> np.ndarray:
        return self.profile(samples, model).depth

    def profile(self, samples: StrokeSamples, model: BrushFootprintModel) -> PressProfile:
        xy = np.asarray(samples.xy, dtype=float)
        heading = PressPlanner.headings(xy)
        max_depth = self.config.max_depth
        if self.direction:
            bristle = self._bristle_directions(xy, heading, model)
        else:
            bristle = -heading
        width_per_depth = np.array([model.swept_width(max_depth, h, u) / max_depth for h, u in zip(heading, bristle)])
        target = 2.0 * np.asarray(samples.half_width, dtype=float)
        raw = target / width_per_depth
        return PressProfile(depth=np.clip(raw, 0.0, max_depth), target_width=target, heading=heading,
                            bristle_dir=bristle, width_per_depth=width_per_depth,
                            clipped=raw > max_depth + CLIP_TOLERANCE)

    @staticmethod
    def headings(xy: np.ndarray) -> np.ndarray:
        """(N, 2) unit heading of each sample."""
        delta = np.diff(xy, axis=0)
        length = np.linalg.norm(delta, axis=1)
        moving = np.flatnonzero(length > MIN_SEGMENT)
        if len(moving) == 0:
            raise ValueError("stroke median has zero length")
        segment = np.zeros_like(delta)
        segment[moving] = delta[moving] / length[moving, None]
        nearest = moving[np.abs(np.arange(len(delta))[:, None] - moving[None, :]).argmin(axis=1)]
        segment = segment[nearest]
        return np.vstack([segment[:1], segment])

    def _bristle_directions(self, xy: np.ndarray, heading: np.ndarray, model: BrushFootprintModel) -> np.ndarray:
        """(N, 2) bristle direction used at each sample: simulated, with the swing guard over the sub-steps."""
        probe = self.config.max_depth
        model.reset()
        first = model.advance(xy[0], probe)
        arcs = [0.0]
        dirs = [first.bristle_dir]
        at_sample = [0]
        arc = 0.0
        for k in range(1, len(xy)):
            step = float(np.linalg.norm(xy[k] - xy[k - 1]))
            for j in range(1, self.substeps + 1):
                a = j / self.substeps
                footprint = model.advance((1.0 - a) * xy[k - 1] + a * xy[k], probe)
                arcs.append(arc + a * step)
                dirs.append(footprint.bristle_dir)
            arc += step
            at_sample.append(len(dirs) - 1)
        model.reset()
        arcs_a = np.array(arcs)
        dirs_a = np.array(dirs)
        local = dirs_a[at_sample]
        if self.swing_window == 0.0:
            return local
        chosen = local.copy()
        sample_arc = arcs_a[at_sample]
        guarded = heading @ self.tip_set >= np.cos(np.radians(self.swing_band_deg))
        for k in np.flatnonzero(guarded):
            window = np.abs(arcs_a - sample_arc[k]) <= self.swing_window
            normal = np.array([-heading[k, 1], heading[k, 0]])
            across = np.abs(dirs_a[window] @ normal)
            chosen[k] = dirs_a[window][int(np.argmax(across))]
        return chosen
