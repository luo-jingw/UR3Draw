"""The hatch region of one loop step: where the drawing still lacks tone, and the force each part of it takes.

`ForceRegions(forces, margin, detail_area, detail_delta, compare_eps).regions(step, goal, drawn, px_per_m, layer,
stalled=None)` -> `StepRegions`, for the pencil grade of `layer` (`PencilLayer`); maps (H, W) on the target grid,
darkness 0 paper: `goal` the goal darkness (`ToneGoal`), `drawn` the drawing's darkness (hatch texture included),
`stalled` (bool) pixels that may not take lines (the loop planner's stop rule, `LoopSettings.min_gain`), None: none.
`drawn` may leave [0, 1] (a camera's signed reading, `ArmCameraSource`; S below leaves it slightly even with ideal
feedback), and no step needs it inside: the deficit is clipped at 0, the headroom of the need is floored at
`MIN_HEADROOM` and exceeds 1 where S(drawn) < 0, and `gain` is linear in the readings.
1. Comparison at the step's scale without crossing the goal's edges: S(x) = `GuidedFilter.smooth(x, goal, scale px,
   compare_eps)` for x = goal and x = drawn, so that each side of a goal edge is averaged only with itself (a Gaussian
   of the drawing alone lets the dark side of an edge count as tone on the light side, which is then left light; a
   Gaussian of both lets the light side near an edge count as lacking tone, which is then drawn dark). Deficit =
   max(S(goal) - S(drawn), 0); need n = deficit / max(1 - S(drawn) / `layer.saturation`, `MIN_HEADROOM`), the
   darkness a layer must add on fresh paper to close it (`PencilLayer.darkness`).
2. Layer darkness of each force at the step's spacing: d_k = `layer.line_integral(forces[k])` / spacing.
3. Region: n smoothed with sigma = scale / 4 at least d_0 / 2 + `margin` (the lightest layer brings the drawing closer
   to the goal by more than the margin) and not `stalled`, opened with a disk of scale / 2 and closed with a disk of
   scale / 4 (`RegionMask`, px = m x px_per_m; the opening removes the slivers a stalled area leaves, the closing may
   fill a stalled hole narrower than about scale / 2). An 8-connected component smaller than `detail_area` (m^2) is
   kept only when its mean structure goal - G * goal is at least `detail_delta`: a small region is a detail of the
   target (darker than its surroundings at the step's scale), not a speck of a flat area whose drawing came out a
   little light.
4. Force: over the region, the index k of the force whose d_k is nearest to n smoothed with sigma = scale / 2 (one
   force per area; the bands tile the region without gaps); -1 outside.

`gain(step, goal, before, after, px_per_m)` -> (H, W): S(after) - S(before), S the comparison of step 1 at the step's
scale (the guided filter is linear in the image for a fixed guide, so this is S(after - before)): how much the drawing
from `before` to `after` lowered the step's deficit, before its clip at 0.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from draw_metrics.blurred_tone import BlurredTone
from ur3_draw.sketch_planning.guided_filter import GuidedFilter
from ur3_draw.sketch_planning.loop_schedule import LoopStep
from ur3_draw.sketch_planning.pencil_layer import PencilLayer
from ur3_draw.sketch_planning.region_mask import RegionMask

MIN_HEADROOM: float = 0.05  # smallest 1 - drawn / saturation in the need of step 1
EIGHT_CONNECTED: np.ndarray = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class StepRegions:
    region: np.ndarray  # (H, W) bool, where the step hatches
    band: np.ndarray  # (H, W) int, index into `forces` inside the region, -1 outside
    forces: tuple[float, ...]  # N
    deficit: np.ndarray  # (H, W) S(goal) - S(drawn), clipped at 0


class ForceRegions:
    def __init__(self, forces: tuple[float, ...], margin: float, detail_area: float, detail_delta: float,
                 compare_eps: float) -> None:
        if not forces or any(b <= a for a, b in zip(forces, forces[1:])):
            raise ValueError(f"forces {forces} must be non-empty and ascending")
        if margin < 0.0 or detail_area < 0.0:
            raise ValueError("margin and detail_area must be non-negative")
        self.forces = forces
        self.margin = margin
        self.detail_area = detail_area
        self.detail_delta = detail_delta
        self.compare_eps = compare_eps

    def regions(self, step: LoopStep, goal: np.ndarray, drawn: np.ndarray, px_per_m: float,
                layer: PencilLayer, stalled: np.ndarray | None = None) -> StepRegions:
        radius = step.scale * px_per_m
        drawn_s = GuidedFilter.smooth(drawn, goal, radius, self.compare_eps)
        deficit = np.clip(GuidedFilter.smooth(goal, goal, radius, self.compare_eps) - drawn_s, 0.0, None)
        need = deficit / np.maximum(1.0 - drawn_s / layer.saturation, MIN_HEADROOM)
        layers = np.array([layer.line_integral(f) / step.spacing for f in self.forces])
        region = BlurredTone.blur(need, step.scale / 4.0, px_per_m) >= 0.5 * layers[0] + self.margin
        if stalled is not None:
            region &= ~stalled
        region = RegionMask.open(region, 0.5 * step.scale * px_per_m)
        region = RegionMask.close(region, 0.25 * step.scale * px_per_m)
        structure = goal - BlurredTone.blur(goal, step.scale, px_per_m)
        region = self._details_only(region, structure, self.detail_area * px_per_m * px_per_m)
        smooth = BlurredTone.blur(need, step.scale / 2.0, px_per_m)
        band = np.argmin(np.abs(smooth[..., None] - layers[None, None, :]), axis=-1)
        return StepRegions(region=region, band=np.where(region, band, -1), forces=self.forces, deficit=deficit)

    def gain(self, step: LoopStep, goal: np.ndarray, before: np.ndarray, after: np.ndarray,
             px_per_m: float) -> np.ndarray:
        return GuidedFilter.smooth(after - before, goal, step.scale * px_per_m, self.compare_eps)

    def _details_only(self, mask: np.ndarray, structure: np.ndarray, min_px: float) -> np.ndarray:
        """`mask` without its components smaller than `min_px` whose mean structure is below `detail_delta`."""
        labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
        if count == 0:
            return mask
        index = np.arange(1, count + 1)
        sizes = ndimage.sum(np.ones_like(structure), labels, index=index)
        mean = ndimage.mean(structure, labels, index=index)
        keep = np.r_[False, (sizes >= min_px) | (mean >= self.detail_delta)]
        return keep[labels]
