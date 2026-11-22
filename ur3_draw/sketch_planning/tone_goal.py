"""Goal darkness of a sketch from its target: relative tone mapped into the drawable range, with the detail inside
dark areas kept.

`ToneGoal(settings).goal(target, px_per_m)` -> (H, W) float64 darkness in [0, `top`]:
1. Mapping (`mapped`): I = clip((D - P_low) / (P_high - P_low), 0, 1), D the target darkness and P the `low_pct` and
   `high_pct` percentiles of D (a flat target, P_high - P_low below `FLAT_RANGE`, gives I = 0). The pencil's darkest
   tone is below the target's black, so the goal follows the target's relative tone.
2. Detail (with `detail_gain_max` > 1 or `base_gain` < 1): B = `GuidedFilter.smooth(I, I, radius, eps)` (radius
   max(1, `guided_radius` px_per_m) px), and I' = clip(`base_gain` B + g (I - B), 0, 1) with g = 1 + (`detail_gain_max` - 1) clip(B, 0, 1). A
   linear map puts dark areas at the top of the range, where their folds and strands are smaller than the darkness
   one hatch layer adds; the compressed base leaves room below the top and the gain lifts the dark detail above one
   layer. The guided filter keeps B sharp at strong edges, so the detail term has no halo there; with eps large
   compared with the local variance of strands and folds they go to the detail term.
3. goal = `top` x G(`noise_sigma`) * I' (`BlurredTone.blur`), px_per_m the target's pixels per metre on the paper.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.blurred_tone import BlurredTone
from sketch_targets.target_image import TargetImage
from ur3_draw.sketch_planning.guided_filter import GuidedFilter

FLAT_RANGE: float = 1e-6


@dataclass(frozen=True)
class ToneGoalSettings:
    low_pct: float  # percentile of the target darkness mapped to 0
    high_pct: float  # percentile mapped to 1
    top: float  # darkness of the goal's 1
    guided_radius: float  # m, half window of the guided filter
    guided_eps: float  # regulariser of the guided filter (darkness^2)
    base_gain: float  # (0, 1], factor of the base
    detail_gain_max: float  # >= 1, detail gain where the base is 1
    noise_sigma: float  # m, final blur against pixel noise

    @staticmethod
    def default() -> "ToneGoalSettings":
        return ToneGoalSettings(low_pct=0.5, high_pct=99.5, top=0.62, guided_radius=0.003, guided_eps=0.05,
                                base_gain=0.85, detail_gain_max=3.0, noise_sigma=0.00025)


class ToneGoal:
    def __init__(self, settings: ToneGoalSettings) -> None:
        s = settings
        if not 0.0 <= s.low_pct < s.high_pct <= 100.0 or not 0.0 < s.top <= 1.0:
            raise ValueError("0 <= low_pct < high_pct <= 100 and 0 < top <= 1 required")
        if s.guided_radius <= 0.0 or s.guided_eps <= 0.0 or not 0.0 < s.base_gain <= 1.0 or s.detail_gain_max < 1.0:
            raise ValueError("guided_radius > 0, guided_eps > 0, 0 < base_gain <= 1, detail_gain_max >= 1 required")
        if s.noise_sigma <= 0.0:
            raise ValueError("noise_sigma must be positive")
        self.settings = settings

    def mapped(self, target: TargetImage) -> np.ndarray:
        d = target.darkness.astype(np.float64)
        low, high = np.percentile(d, [self.settings.low_pct, self.settings.high_pct])
        if high - low < FLAT_RANGE:
            return np.zeros_like(d)
        return np.clip((d - low) / (high - low), 0.0, 1.0)

    def detail(self, mapped: np.ndarray, px_per_m: float) -> np.ndarray:
        s = self.settings
        base = GuidedFilter.smooth(mapped, mapped, max(1.0, s.guided_radius * px_per_m), s.guided_eps)
        gain = 1.0 + (s.detail_gain_max - 1.0) * np.clip(base, 0.0, 1.0)
        return np.clip(s.base_gain * base + gain * (mapped - base), 0.0, 1.0)

    def goal(self, target: TargetImage, px_per_m: float) -> np.ndarray:
        kept = self.detail(self.mapped(target), px_per_m)
        return self.settings.top * BlurredTone.blur(kept, self.settings.noise_sigma, px_per_m)
