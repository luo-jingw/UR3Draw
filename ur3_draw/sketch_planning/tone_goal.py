"""Goal darkness of a sketch from its target: the subject's tone mapped into the drawable range, the whole image's
grey levels kept as its base and the subject's own contrast added as its detail.

`ToneGoal(settings)`, with D the target darkness and px_per_m the target's pixels per metre on the paper:
1. Whole-image map (`mapped`): W = clip((D - P_low) / (P_high - P_low), 0, 1), P the `low_pct` and `high_pct`
   percentiles of D (a flat target, P_high - P_low below `FLAT_RANGE`, gives W = 0). The pencil's darkest tone is
   below the target's black, so the goal follows the target's relative tone.
2. Subject map (`subject_mapped`, needs `target.subject`): S = D mapped piecewise linearly through the
   `subject_pcts` percentiles of D inside the subject to 0, `subject_mid` and 1 (clipped outside them): the subject's
   lightest part is paper, its median a light grey, its darkest part the top. Then
       M = clip(G * W + `detail_factor` (S - G * S), 0, 1),   G a Gaussian of `mix_sigma` (`BlurredTone.blur`):
   the whole image's grey levels at the scale of `mix_sigma` (a dark coat stays dark) plus the subject's own contrast
   below it (folds and features of a few mm, which the whole-image map compresses where the subject is uniformly
   dark). With the guided filter as the split, the strong local contrast of S stayed in its base and was dropped.
3. Detail (`detail`): B = `GuidedFilter.smooth(I, I, radius, eps)` of the map I (radius max(1, `guided_radius`
   px_per_m) px), d = I - B, g = 1 + (`detail_gain_max` - 1) clip(B, 0, 1) and
       I' = clip(`base_gain` I + (g - 1) exp(-(d / `detail_limit`)^2) d, 0, 1).
   A linear map puts dark areas at the top of the range, where their folds and strands (|d| a few hundredths) are
   smaller than the darkness one hatch layer adds: the pointwise factor `base_gain` leaves room below the top and the
   gain lifts small detail, most where the base is dark. Differences of strong edges (|d| >> `detail_limit`, where
   B is smoothed across the edge) are not amplified: compressing the smoothed B instead of I and amplifying every
   difference made the goal up to 0.09–0.18 lighter than the flat tone beside strong edges (`docs/sketch_planning.md`
   → Loop planner → Goal halos).
4. `goal(target, px_per_m, top)` = `top` x G(`noise_sigma`) * I'(M) inside the subject, 0 outside;
   `whole(target, px_per_m, top)` = `top` x G(`noise_sigma`) * I'(W) everywhere (the background's tone, for the
   backdrop). The ceiling `top` is the planner's (`LoopPlanner`: the darkness of its darkest layers).

A target without a subject, or a subject whose `subject_pcts` percentiles are not strictly increasing (a flat
subject), raises `ValueError` in `goal`.
"""

from dataclasses import dataclass

import numpy as np

from draw_metrics.blurred_tone import BlurredTone
from sketch_targets.target_image import TargetImage
from ur3_draw.sketch_planning.guided_filter import GuidedFilter

FLAT_RANGE: float = 1e-6


@dataclass(frozen=True)
class ToneGoalSettings:
    low_pct: float  # percentile of the target darkness mapped to 0 (whole-image map)
    high_pct: float  # percentile mapped to 1
    subject_pcts: tuple[float, float, float]  # percentiles of the darkness inside the subject mapped to 0, mid, 1
    subject_mid: float  # map of the middle subject percentile
    mix_sigma: float  # m, Gaussian splitting the whole-image base from the subject's detail
    detail_factor: float  # factor of the subject's detail
    guided_radius: float  # m, half window of the guided filter
    guided_eps: float  # regulariser of the guided filter (darkness^2)
    base_gain: float  # (0, 1], factor of the base
    detail_gain_max: float  # >= 1, detail gain where the base is 1
    detail_limit: float  # detail amplitude above which the gain fades (strong edges are not amplified)
    noise_sigma: float  # m, final blur against pixel noise

    @staticmethod
    def default() -> "ToneGoalSettings":
        return ToneGoalSettings(low_pct=0.5, high_pct=99.5, subject_pcts=(15.0, 50.0, 95.0), subject_mid=0.3,
                                mix_sigma=0.004, detail_factor=1.8, guided_radius=0.003, guided_eps=0.05,
                                base_gain=0.85, detail_gain_max=3.0, detail_limit=0.06, noise_sigma=0.00025)


class ToneGoal:
    def __init__(self, settings: ToneGoalSettings) -> None:
        s = settings
        if not 0.0 <= s.low_pct < s.high_pct <= 100.0:
            raise ValueError("0 <= low_pct < high_pct <= 100 required")
        a, b, c = s.subject_pcts
        if not 0.0 <= a < b < c <= 100.0 or not 0.0 < s.subject_mid < 1.0:
            raise ValueError("increasing subject_pcts in [0, 100] and 0 < subject_mid < 1 required")
        if s.mix_sigma <= 0.0 or s.detail_factor < 0.0:
            raise ValueError("mix_sigma > 0 and detail_factor >= 0 required")
        if s.guided_radius <= 0.0 or s.guided_eps <= 0.0 or not 0.0 < s.base_gain <= 1.0 or s.detail_gain_max < 1.0:
            raise ValueError("guided_radius > 0, guided_eps > 0, 0 < base_gain <= 1, detail_gain_max >= 1 required")
        if s.noise_sigma <= 0.0 or s.detail_limit <= 0.0:
            raise ValueError("noise_sigma and detail_limit must be positive")
        self.settings = settings

    def mapped(self, target: TargetImage) -> np.ndarray:
        d = target.darkness.astype(np.float64)
        low, high = np.percentile(d, [self.settings.low_pct, self.settings.high_pct])
        if high - low < FLAT_RANGE:
            return np.zeros_like(d)
        return np.clip((d - low) / (high - low), 0.0, 1.0)

    def subject_mapped(self, target: TargetImage, px_per_m: float) -> np.ndarray:
        s = self.settings
        if target.subject is None:
            raise ValueError(f"target {target.name} has no subject")
        d = target.darkness.astype(np.float64)
        anchors = np.percentile(d[target.subject], s.subject_pcts)
        if not np.all(np.diff(anchors) > FLAT_RANGE):
            raise ValueError(f"target {target.name}: subject percentiles {anchors} are not increasing")
        own = np.interp(d, anchors, [0.0, s.subject_mid, 1.0])
        base = BlurredTone.blur(self.mapped(target), s.mix_sigma, px_per_m)
        return np.clip(base + s.detail_factor * (own - BlurredTone.blur(own, s.mix_sigma, px_per_m)), 0.0, 1.0)

    def detail(self, mapped: np.ndarray, px_per_m: float) -> np.ndarray:
        s = self.settings
        base = GuidedFilter.smooth(mapped, mapped, max(1.0, s.guided_radius * px_per_m), s.guided_eps)
        detail = mapped - base
        gain = 1.0 + (s.detail_gain_max - 1.0) * np.clip(base, 0.0, 1.0)
        fade = np.exp(-(detail / s.detail_limit) ** 2)
        return np.clip(s.base_gain * mapped + (gain - 1.0) * fade * detail, 0.0, 1.0)

    def goal(self, target: TargetImage, px_per_m: float, top: float) -> np.ndarray:
        kept = self.detail(self.subject_mapped(target, px_per_m), px_per_m)
        return top * BlurredTone.blur(kept, self.settings.noise_sigma, px_per_m) * target.subject

    def whole(self, target: TargetImage, px_per_m: float, top: float) -> np.ndarray:
        kept = self.detail(self.mapped(target), px_per_m)
        return top * BlurredTone.blur(kept, self.settings.noise_sigma, px_per_m)
