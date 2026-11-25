"""The BCSS brush-written 楷书 statistics as the reference of the stroke-shape score (`StrokeShapeScorer`,
`draw_metrics/stroke_shape_score.py`): `BCSS_REFERENCE`.

Values: median and quartiles (n with a finite value) of the 100 BCSS sample images measured by
`scripts/report_stroke_shapes.py bcss` with `draw_metrics/stroke_shape.py` (`docs/stroke_shapes.md` -> BCSS sample
images; the `summary` of its `--out` JSON, rounded to 4 decimals): ends of skeleton branches classified by direction,
hooks of branches classified as hooks, 横折 outer corners of counters without the `--corner-exclude` list. Tapers are
measured from the tip (`EndShape.taper`, `HookShape.tip_taper`), as on ink. `report_stroke_shapes.py bcss --scores`
refits the reference from the images and prints the largest difference to these values.

Categories: the BCSS end classes by outward math angle theta (0 right, 90 up) with the glyph limb kinds they stand
for, and the BCSS hook and corner classes with the limb kinds whose geometry they measured:

| Category | Glyph parts | theta range (deg) | Features |
|---|---|---|---|
| 横 head | head of a 横 | 155 to 205 (\\|theta\\| >= 155) | widest, taper, overhang above / below |
| 横 tail | tail of a 横 or 横(折) | -15 to 30 | widest, taper, overhang above / below |
| 竖 head | head of a 竖 | 65 to 115 | widest, taper, overhang left / right |
| 竖 tail | tail of a 竖 or 竖(折) | -115 to -65 | widest, taper, overhang left / right |
| 撇 tail | tail of a 撇 | -155 to -115 | widest, taper |
| down-right | tail of a 点 | -60 to -15 | widest, taper, overhang above / below (37 of the 53 ends horizontal-ish) |
| 横折 corner | 横 -> 竖(折) | — | shoulder before / after, mitre inset |
| hook | 竖, 竖(折), 弯(下) -> 钩(左上); 斜, 卧 -> 钩(上) | — | bend ratio, tip taper |

Left out: the hook angle (it depends only on the median, which ink shares with its target), the 撇 tail overhang (14
horizontal-ish ends), 横 -> 钩(左下) and 弯(右) -> 钩(上) hooks (BCSS hooks are branches whose body runs downwards
into the bend: -150 <= theta <= -20), 弯(耳) hooks, and every end kind without a BCSS class (heads of 撇 / 点 / 捺 /
提, tails of 捺 and 提).

Caveats: the BCSS ends were separated geometrically (about 10-25 % of the heads misassigned), the images mix writers,
brush sizes are unknown, a whole character is one mask (crossing strokes widen chords), the images have 400 px per em
(ink at 7 cm has 280: pointed tapers read slightly shorter on the coarser raster), and the 撇 tail class requires a
taper of at least 1.5 W, which cuts its distribution below. The corner (n 18) and hook (n 15) quartiles rest on few
samples.
"""

from draw_metrics.stroke_shape import HEAD, TAIL
from draw_metrics.stroke_shape_score import EndCategory, FeatureReference, JointCategory, ShapeReference
from glyph_sources.stroke_types import LimbKind

F = FeatureReference

BCSS_REFERENCE: ShapeReference = ShapeReference(
    name="BCSS",
    ends=(
        EndCategory(name="横 head", end=HEAD, kinds=(LimbKind.HENG,), theta_deg=(155.0, 205.0), features=(
            F("widest", 152, 1.0385, 0.9197, 1.1702), F("taper", 152, 0.6667, 0.4479, 0.9639),
            F("overhang_above", 152, -0.0425, -0.2575, 0.4001), F("overhang_below", 152, 0.3812, 0.1354, 0.8755))),
        EndCategory(name="横 tail", end=TAIL, kinds=(LimbKind.HENG, LimbKind.FOLD_RIGHT), theta_deg=(-15.0, 30.0),
                    features=(
            F("widest", 105, 1.2391, 1.0976, 1.4400), F("taper", 105, 0.2432, 0.1600, 0.4615),
            F("overhang_above", 105, 0.3030, -0.0051, 0.6397), F("overhang_below", 105, 0.2179, -0.0183, 0.7106))),
        EndCategory(name="竖 head", end=HEAD, kinds=(LimbKind.SHU,), theta_deg=(65.0, 115.0), features=(
            F("widest", 43, 1.0328, 0.9357, 1.1553), F("taper", 43, 0.7040, 0.4468, 0.9359),
            F("overhang_left", 43, 0.7618, 0.2577, 1.1387), F("overhang_right", 43, 0.1436, -0.1237, 0.6814))),
        EndCategory(name="竖 tail", end=TAIL, kinds=(LimbKind.SHU, LimbKind.FOLD_DOWN), theta_deg=(-115.0, -65.0),
                    features=(
            F("widest", 45, 1.1628, 1.0615, 1.3585), F("taper", 45, 0.2881, 0.1940, 0.4237),
            F("overhang_left", 45, 0.1805, 0.0482, 0.8601), F("overhang_right", 45, 0.0072, -0.1179, 0.2248))),
        EndCategory(name="撇 tail", end=TAIL, kinds=(LimbKind.PIE,), theta_deg=(-155.0, -115.0), features=(
            F("widest", 51, 0.6857, 0.6168, 0.7351), F("taper", 51, 1.8966, 1.6525, 2.2083))),
        EndCategory(name="down-right", end=TAIL, kinds=(LimbKind.DIAN,), theta_deg=(-60.0, -15.0), features=(
            F("widest", 53, 1.5238, 1.3143, 1.7778), F("taper", 53, 0.2632, 0.1429, 0.3819),
            F("overhang_above", 37, -0.3798, -0.7906, -0.2353), F("overhang_below", 37, 1.3238, 0.9476, 1.5988))),
    ),
    corners=(
        JointCategory(name="横折 corner", kinds=((LimbKind.HENG, LimbKind.FOLD_DOWN),), features=(
            F("shoulder_before", 18, 0.0751, 0.0339, 0.4999), F("shoulder_after", 18, 0.0311, 0.0025, 0.1113),
            F("mitre_inset", 18, 0.5838, 0.2405, 0.8229))),
    ),
    hooks=(
        JointCategory(name="hook", kinds=((LimbKind.SHU, LimbKind.HOOK_UP_LEFT),
                                          (LimbKind.FOLD_DOWN, LimbKind.HOOK_UP_LEFT),
                                          (LimbKind.BEND_DOWN, LimbKind.HOOK_UP_LEFT),
                                          (LimbKind.SLANT, LimbKind.HOOK_UP), (LimbKind.LIE, LimbKind.HOOK_UP)),
                      features=(F("bend_ratio", 15, 1.1304, 1.0414, 1.1968),
                                F("tip_taper", 15, 0.9351, 0.8789, 1.1533))),
    ),
)
