"""Parameters of the k steps of the loop planner (`loop_planner.py`).

A `LoopStep` is one pass of the same procedure: compare the drawing with the goal at `scale`, partition the
remaining deficit into force regions cleaned at `scale` (`ForceRegions`), and hatch each region with lines of one
direction (zone base angle + `turn_deg`) at `spacing` and `offset` on the zone's lattice (`RegionLines`), dropping
runs shorter than `min_length`.

`LoopSchedule.geometric(k, scale_max, scale_min, spacing_max, spacing_min, turns)` -> k steps, s = 0 ... k - 1,
u = s / (k - 1) (0 for k = 1):
- scale: geometric from `scale_max` to `scale_min`, scale_max (scale_min / scale_max) ** u;
- spacing: linear from `spacing_max` to `spacing_min`;
- turn: `turns[s mod len(turns)]`; offset: frac(`OFFSET_START` + s `OFFSET_STEP`) (golden-ratio steps, so lines of
  steps that share a turn do not coincide);
- min_length: scale / 2 clipped to [`MIN_RUN`, `MAX_RUN`] (short runs only in the fine steps).
"""

from dataclasses import dataclass

TURNS: tuple[float, ...] = (0.0, 25.0, -25.0, 12.5, -12.5, 20.0, -20.0, 6.0)
OFFSET_START: float = 0.5
OFFSET_STEP: float = 0.382  # (3 - sqrt 5) / 2, rounded
MIN_RUN: float = 0.0005  # m
MAX_RUN: float = 0.002  # m


@dataclass(frozen=True)
class LoopStep:
    turn_deg: float  # view angle relative to the zone's base angle, counter-clockwise
    spacing: float  # m between the step's lines
    offset: float  # [0, 1) of the spacing
    scale: float  # m, comparison blur and region-cleaning scale
    min_length: float  # m, shorter runs are dropped


class LoopSchedule:
    @staticmethod
    def geometric(k: int, scale_max: float, scale_min: float, spacing_max: float, spacing_min: float,
                  turns: tuple[float, ...]) -> tuple[LoopStep, ...]:
        if k < 1 or not 0.0 < scale_min <= scale_max or not 0.0 < spacing_min <= spacing_max or not turns:
            raise ValueError("k >= 1, 0 < scale_min <= scale_max, 0 < spacing_min <= spacing_max and turns required")
        steps = []
        for s in range(k):
            u = 0.0 if k == 1 else s / (k - 1)
            scale = scale_max * (scale_min / scale_max) ** u
            steps.append(LoopStep(turn_deg=turns[s % len(turns)], spacing=spacing_max + (spacing_min - spacing_max) * u,
                                  offset=round((OFFSET_START + s * OFFSET_STEP) % 1.0, 3), scale=scale,
                                  min_length=min(MAX_RUN, max(MIN_RUN, 0.5 * scale))))
        return tuple(steps)
