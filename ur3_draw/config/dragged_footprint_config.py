"""Parameters of the dragged-contact footprint model (`ur3_draw.brush.DraggedFootprintModel`), the optional `dragged`
section of the brush JSON (`BrushConfig.dragged`).

Press depth d in metres (paper top minus tip-site z). Evidence keys are those of `docs/brush_reference_evidence.md`;
figure-read values are marked as such. The values in use and the reasons for them are in `configs/brush_dragged.json`
and `docs/ur3_brush.md` (Footprint model).

- `k_width`: dragged belly radius per depth; the steady dragged stroke width is 2 k_width d. Published width slopes
  W / d: about 1.17 (WANG20, figure-read), 0.8-1.1 just after pressing and 0.28-0.75 when steady (LIN20, brush pens),
  0.75-0.8 with a 2.7 mm jump at contact (ZIN23 / Gulzow 2018, painting brushes), about 2 with saturation (CALLI24).
- `lag_touch`, `k_lag`: lag r = lag_touch + k_lag d from the handle axis to the contact (belly centre) along the
  deflection. The steady footprint front, r minus the belly radius, sits 1.2-2.2 mm behind the handle at
  z = 1-3 mm (LIN20); the lag of a 90 deg re-alignment read as a tractrix is about 3 mm and 1-1.2 mm at z = 1 mm for
  two brush pens (LIN20 Fig. 18, figure-read); the handle-to-force-centre lag rises from about 3 mm at z = 0 to
  about 13 mm at z = 10 mm and the handle-to-tip distance from about 1 to 18 mm (KAR24 Fig. 10, figure-read,
  synthetic painting brush); the handle-to-tip lag of a painting brush is about 7 + 1.2 p mm (ZIN23, regression line
  read from the figure).
- `k_tip`: bristle tip beyond the contact per depth, along the deflection. Tip to centre of contact forces
  b = 0.52 z (KAR24 Eq. 26); tip to the widest point w(z) of 0.6-0.9 z for z = 2-10 mm (KAR24 Eq. 24); pressed
  footprints 1.4-1.7 times as long as wide, median 1.56, widest at 0.69-0.79 of the length from the tip (CCD-BSM
  samples). With a belly disc of radius k_width d the dragged footprint is (k_width + k_tip) / (2 k_width) times as
  long as wide.
- `press_ratio`: pressed / dragged belly radius at full press growth (press level 1). Pressed or unsettled footprints
  are 1.4-2.9 times as wide as the steady dragged footprint (LIN20 initial / steady width, derived); lowering a brush
  straight down leaves "a big blob" (ZIN23); a 0.3-0.6 s hold at a 横 end grows the end blob to 1.3-1.95 W (IJCAI18
  videos).
- `press_time`: seconds of contact without tension (held, or the handle moving into the bristles) from press level
  0 to 1; growth is linear in time. Evidence as for `press_ratio`: the end blob after a 0.28-0.56 s hold
  (1.31-1.95 W in five strokes of the IJCAI18 videos).
- `release_length`: metres of contact travel under tension over which the press level falls from 1 to 0 (linear in
  travel). After a press the footprint narrows and stabilises after 3, 5 and 6 mm of travel at z = 1, 2 and 3 mm
  (LIN20, checked).
- `init_angle_deg`: deflection direction at the start of an episode (after `reset`), the top-down view angle in the
  convention of `BrushConfig.tip_set_angle_deg` (view right = world +y, view up = world -x; 0 = view right,
  90 = view up). A vertical press leaves a teardrop pointing in a direction set by the brush's state (WM21 Fig. 2);
  at 起笔 the tip points left-front (WM21); deflection persists after a stroke (KAR24 hysteresis, up to 5 mm).
"""

import math
from dataclasses import dataclass

DRAGGED_KEYS: frozenset[str] = frozenset({
    "k_width", "lag_touch", "k_lag", "k_tip", "press_ratio", "press_time", "release_length", "init_angle_deg"})


@dataclass(frozen=True)
class DraggedFootprintConfig:
    k_width: float  # dragged belly radius per press depth
    lag_touch: float  # m, handle-to-contact lag as the depth goes to 0
    k_lag: float  # handle-to-contact lag per press depth
    k_tip: float  # bristle tip beyond the contact per press depth
    press_ratio: float  # pressed / dragged belly radius at press level 1
    press_time: float  # s of contact without tension from press level 0 to 1
    release_length: float  # m of contact travel under tension from press level 1 to 0
    init_angle_deg: float  # top-down view angle of the deflection after reset (0 = view right, 90 = view up)

    def __post_init__(self) -> None:
        if self.k_width <= 0.0 or self.lag_touch <= 0.0 or self.press_time <= 0.0 or self.release_length <= 0.0:
            raise ValueError("k_width, lag_touch, press_time and release_length must be positive")
        if self.k_lag < 0.0 or self.k_tip < 0.0:
            raise ValueError("k_lag and k_tip must be non-negative")
        if self.press_ratio < 1.0:
            raise ValueError(f"press_ratio {self.press_ratio}, expected >= 1")
        if not math.isfinite(self.init_angle_deg):
            raise ValueError(f"init_angle_deg {self.init_angle_deg}, expected a finite angle")

    @staticmethod
    def from_record(record: dict[str, float]) -> "DraggedFootprintConfig":
        """From the `dragged` object of a brush JSON; it must hold exactly `DRAGGED_KEYS`."""
        if set(record) != DRAGGED_KEYS:
            raise ValueError(f"dragged keys {sorted(record)}, expected {sorted(DRAGGED_KEYS)}")
        return DraggedFootprintConfig(
            k_width=float(record["k_width"]), lag_touch=float(record["lag_touch"]), k_lag=float(record["k_lag"]),
            k_tip=float(record["k_tip"]), press_ratio=float(record["press_ratio"]),
            press_time=float(record["press_time"]), release_length=float(record["release_length"]),
            init_angle_deg=float(record["init_angle_deg"]))
