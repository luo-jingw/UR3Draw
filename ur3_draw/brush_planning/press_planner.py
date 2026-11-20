"""Press depth along a stroke from its width profile, by inverting the footprint model's swept width.

The footprint model is any `FootprintModel` (`ur3_draw/brush/footprint_protocol.py`), as `build_footprint_model`
selects it from the brush: the kinematic `BrushFootprintModel` or the dragged-contact `DraggedFootprintModel`.

Heading h_k at sample k: the direction from sample k - 1 to sample k (sample 0: towards sample 1); a sample that
coincides with its predecessor takes the heading of the nearest moving segment.

`direction` False (naive, the prototype's rule): the bristles are taken to trail along the heading, so the swept
width is that of the trailing footprint, `swept_width(d, h, -h)`: 2 k_radius d for the kinematic model and
2 k_width d for the dragged model (its belly radius at press level 0).

`direction` True: the bristle direction is simulated with the footprint model along the samples as `BrushInk` will
advance it: a touch-down at sample 0 (the model's state after `reset`: the kinematic tip set, the dragged model's
`init_angle_deg` deflection), then `substeps` linearly interpolated updates between consecutive samples, all at the
probe depth `max_depth`. The kinematic turning does not depend on the depth. The dragged deflection follows the
contact's pursuit at the lag of the probe depth, lag_touch + k_lag max_depth, the longest lag of the model. The swept
width per depth at sample k is `swept_width(max_depth, h_k, u) / max_depth` with u the bristle direction at sample k.

Where the heading passes the kinematic tip-set direction (ISSUE-009), the simulated direction swings across the
stroke over a few `turn_length` of travel; the per-sample inversion follows the swing, because each sample is
inverted with its own simulated direction.

Depth: the target width is twice the half-width; the swept width is proportional to the depth up to `max_depth`
(belly radius and bristle reach both scale with d in either model), so d_k = target_k / width_per_depth_k, clipped to
[0, `max_depth`]. A sample whose target exceeds the width at `max_depth` is clipped.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush.footprint_protocol import FootprintModel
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
    def __init__(self, config: BrushConfig, direction: bool, substeps: int) -> None:
        """`config`: the brush of the footprint model passed to `depths`; `substeps`: footprint updates between
        consecutive samples (`BrushInk`'s per control step)."""
        if substeps < 1:
            raise ValueError(f"substeps {substeps}")
        self.config = config
        self.direction = direction
        self.substeps = substeps

    def depths(self, samples: StrokeSamples, model: FootprintModel) -> np.ndarray:
        return self.profile(samples, model).depth

    def profile(self, samples: StrokeSamples, model: FootprintModel) -> PressProfile:
        xy = np.asarray(samples.xy, dtype=float)
        heading = PressPlanner.headings(xy)
        max_depth = self.config.max_depth
        if self.direction:
            bristle = self._bristle_directions(xy, model)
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

    def _bristle_directions(self, xy: np.ndarray, model: FootprintModel) -> np.ndarray:
        """(N, 2) simulated bristle direction at each sample."""
        probe = self.config.max_depth
        model.reset()
        dirs = [model.advance(xy[0], probe).bristle_dir]
        for k in range(1, len(xy)):
            for j in range(1, self.substeps + 1):
                a = j / self.substeps
                footprint = model.advance((1.0 - a) * xy[k - 1] + a * xy[k], probe)
            dirs.append(footprint.bristle_dir)
        model.reset()
        return np.array(dirs)
