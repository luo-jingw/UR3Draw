"""Parameters of the dragged-contact footprint model (`ur3_draw.brush.DraggedFootprintModel`), the optional `dragged`
section of the brush JSON (`BrushConfig.dragged`).

Press depth d in metres (paper top minus tip-site z). Evidence keys are those of `docs/brush_reference_evidence.md`;
figure-read values are marked as such. The values in use and the reasons for them are in `configs/brush_dragged.json`
and `docs/ur3_brush.md` (Footprint model).

Required fields (`REQUIRED_KEYS`):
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
- `k_tip`: bristle tip beyond the contact per depth, along the deflection (press level 0, no compression). Tip to
  centre of contact forces b = 0.52 z (KAR24 Eq. 26); tip to the widest point w(z) of 0.6-0.9 z for z = 2-10 mm
  (KAR24 Eq. 24); pressed footprints 1.4-1.7 times as long as wide, median 1.56, widest at 0.69-0.79 of the length
  from the tip (CCD-BSM samples). With a belly disc of radius k_width d the dragged footprint is
  (k_width + k_tip) / (2 k_width) times as long as wide.
- `press_ratio`: pressed / dragged belly radius at full press growth (press level 1). Pressed or unsettled footprints
  are 1.4-2.9 times as wide as the steady dragged footprint (LIN20 initial / steady width, derived); lowering a brush
  straight down leaves "a big blob" (ZIN23); a 0.3-0.6 s hold at a 横 end grows the end blob to 1.3-1.95 W (IJCAI18
  videos).
- `press_time`: seconds of growth at the full rate (a held handle) from press level 0 to 1; growth is linear in time.
  Evidence as for `press_ratio`: the end blob after a 0.28-0.56 s hold (1.31-1.95 W in five strokes of the IJCAI18
  videos).
- `release_length`: metres of contact travel under tension over which the press level falls from 1 to 0 (linear in
  travel), as the depth goes to 0; the release length at depth d is release_length + k_release d (`release_at`).
  After a press the footprint narrows and stabilises after 3, 5 and 6 mm of travel at z = 1, 2 and 3 mm (LIN20,
  checked).
- `init_angle_deg`: deflection direction at the start of an episode (after `reset`), the top-down view angle in the
  convention of `BrushConfig.tip_set_angle_deg` (view right = world +y, view up = world -x; 0 = view right,
  90 = view up). A vertical press leaves a teardrop pointing in a direction set by the brush's state (WM21 Fig. 2);
  at 起笔 the tip points left-front (WM21); deflection persists after a stroke (KAR24 hysteresis, up to 5 mm).

Optional fields (`OPTIONAL_KEYS`). A record without one takes its default, which reproduces the model before the field
existed, so records written before the field load and replay unchanged:
- `tip_growth` (default 0): share of the belly's press growth that the tip reach follows; the tip reach at press
  level p is k_tip d (1 + tip_growth (press_ratio - 1) p). At 1 the pressed footprint is the dragged teardrop scaled,
  so its length / width stays (k_width + k_tip) / (2 k_width) (CCD-BSM pressed footprints: teardrops of 1.56
  [1.4, 1.7]); at 0 the belly grows round the fixed tip and the pressed footprint rounds into a disc.
- `tip_compression` (default 0): shortening of the tip while the handle stands within the lag of the contact
  (q = |contact - handle| < r: the handle moved into the bristles, over or beside the held contact); the tip reach is
  multiplied by 1 - tip_compression (1 - min(1, q / r)). At 1 the tip folds into the belly as the handle reaches the
  contact. When the motion turns by more than 90 deg the bunch "loses tension and bends due to compressive forces",
  and KAR24's model blends the footprint toward the pressed footprint (KAR24 Sec. 2.2, checked).
- `k_release` (default 0): release length per depth (above). LIN20's stabilisation travel of 3 / 5 / 6 mm at
  z = 1 / 2 / 3 mm is 1.67 + 1.5 z mm (least squares).
- `swing_growth` (default 1): press growth rate of a handle step across the trail line (the handle swinging about a
  loose contact at the lag) relative to a held handle. The growth weight of a loose update whose handle step s is
  longer than the model's `HELD_STEP` is swing_growth + (1 - swing_growth) |s . u| / |s|, u the deflection before the
  step; a held handle grows at weight 1. The press-growth evidence comes from holds with the handle standing (IJCAI18
  end blobs); brush-written hook bends do not swell (BCSS 1.13 [1.04, 1.20] W, below the 1.32 W of a constant-width
  bend) and 横折 outer corners carry almost no shoulder (BCSS 0.06 W).
- `twist_gain` (default 1): rotation of a pressed contact about the handle axis per handle yaw change
  (`DraggedFootprintModel.set_yaw`). Rotating a running brush by 30 deg about its axis rotated the footprint by the
  same angle with its shape kept (LO06, one robot trial); GUO25 sets the tip angle through the handle's self-rotation
  (model assumption); writers twist the handle to keep 中锋 and to gather the tip (CS25, WM21: practice).
- `lean_footprint` (default None, a nested object, `LeanFootprintConfig`): the leaned footprint, whose tip reach,
  belly radius and belly outline respond to the handle's lean (`ur3_draw/config/lean_footprint_config.py`). None keeps
  the upright outline at every lean. `record` writes the key only when it is set, so a record without it round-trips
  unchanged.
"""

import math
from dataclasses import asdict, dataclass

from ur3_draw.config.lean_footprint_config import LeanFootprintConfig

LEAN_FOOTPRINT_KEY: str = "lean_footprint"  # optional nested object
REQUIRED_KEYS: frozenset[str] = frozenset({
    "k_width", "lag_touch", "k_lag", "k_tip", "press_ratio", "press_time", "release_length", "init_angle_deg"})
OPTIONAL_KEYS: frozenset[str] = frozenset({"tip_growth", "tip_compression", "k_release", "swing_growth", "twist_gain",
                                           LEAN_FOOTPRINT_KEY})


@dataclass(frozen=True)
class DraggedFootprintConfig:
    k_width: float  # dragged belly radius per press depth
    lag_touch: float  # m, handle-to-contact lag as the depth goes to 0
    k_lag: float  # handle-to-contact lag per press depth
    k_tip: float  # bristle tip beyond the contact per press depth (press level 0, no compression)
    press_ratio: float  # pressed / dragged belly radius at press level 1
    press_time: float  # s of growth at the full rate (held handle) from press level 0 to 1
    release_length: float  # m of contact travel under tension from press level 1 to 0, as the depth goes to 0
    init_angle_deg: float  # top-down view angle of the deflection after reset (0 = view right, 90 = view up)
    tip_growth: float = 0.0  # share of the belly's press growth followed by the tip reach, [0, 1]
    tip_compression: float = 0.0  # tip shortening as the handle reaches the contact, [0, 1]
    k_release: float = 0.0  # release length per press depth
    swing_growth: float = 1.0  # press growth rate of a handle step across the trail line, [0, 1]
    twist_gain: float = 1.0  # contact rotation about the handle axis per handle yaw change
    lean_footprint: LeanFootprintConfig | None = None  # None: the upright outline at every lean

    def __post_init__(self) -> None:
        if self.k_width <= 0.0 or self.lag_touch <= 0.0 or self.press_time <= 0.0 or self.release_length <= 0.0:
            raise ValueError("k_width, lag_touch, press_time and release_length must be positive")
        if self.k_lag < 0.0 or self.k_tip < 0.0 or self.k_release < 0.0:
            raise ValueError("k_lag, k_tip and k_release must be non-negative")
        if self.press_ratio < 1.0:
            raise ValueError(f"press_ratio {self.press_ratio}, expected >= 1")
        for name in ("tip_growth", "tip_compression", "swing_growth"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} {value}, expected [0, 1]")
        if not math.isfinite(self.init_angle_deg) or not math.isfinite(self.twist_gain):
            raise ValueError("init_angle_deg and twist_gain must be finite")

    def release_at(self, depth: float) -> float:
        """Release length (m) at press depth `depth` (m): release_length + k_release depth."""
        return self.release_length + self.k_release * depth

    def record(self) -> dict[str, object]:
        """The recorded form (the `dragged` object of a brush JSON): the fields, without `lean_footprint` when it is
        None."""
        record = asdict(self)
        if self.lean_footprint is None:
            del record[LEAN_FOOTPRINT_KEY]
        return record

    @staticmethod
    def from_record(record: dict[str, object]) -> "DraggedFootprintConfig":
        """From the `dragged` object of a brush JSON: every key of `REQUIRED_KEYS` and any of `OPTIONAL_KEYS`
        (`lean_footprint` an object of `LeanFootprintConfig.from_record`)."""
        keys = set(record)
        if not REQUIRED_KEYS <= keys or not keys <= REQUIRED_KEYS | OPTIONAL_KEYS:
            raise ValueError(f"dragged keys {sorted(record)}, expected {sorted(REQUIRED_KEYS)} and optionally "
                             f"{sorted(OPTIONAL_KEYS)}")
        lean: LeanFootprintConfig | None = None
        if LEAN_FOOTPRINT_KEY in record:
            nested = record[LEAN_FOOTPRINT_KEY]
            if not isinstance(nested, dict):
                raise ValueError(f"{LEAN_FOOTPRINT_KEY} {nested!r}, expected an object")
            lean = LeanFootprintConfig.from_record(nested)
        values = {key: float(value) for key, value in record.items() if key != LEAN_FOOTPRINT_KEY}
        return DraggedFootprintConfig(**values, lean_footprint=lean)
