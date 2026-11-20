# Brush Reference Evidence

What is known about how a real hairy brush deposits ink and how calligraphers move it, set against what the
kinematic footprint model (`ur3_draw/brush/footprint_model.py`, `configs/brush.json`) does under the same motions.
Snapshot of 2026-11-20. Literature records were read from full texts; items marked (checked) were re-read in the
source text for this document. Video and image observations come from public samples whose licences do not allow
redistribution: only measurements are recorded here, no frames.

Units: d is the press depth (mm), W the body width of the same stroke.

## Sources

| Key | Record | Brush |
|---|---|---|
| LO06 | Lo, Kwok, Wong, Yam, "Brush Footprint Acquisition and Preliminary Analysis for Chinese Calligraphy using a Robot Drawing Platform", IROS 2006, 10.1109/IROS.2006.281655 | Chinese brush, vertical, camera below glass |
| WANG20 | Wang, Chen, Deng, Hutchinson, Dellaert, "Robot Calligraphy using Pseudospectral Optimal Control in Conjunction with a Novel Dynamic Brush Model", IROS 2020, arXiv 1911.08002 | calligraphy brush |
| LIN20 | Lin, Chen, Lin, "Calligraphy Brush Trajectory Control of by a Robotic Arm", Appl. Sci. 10(23):8694, 2020, 10.3390/app10238694 | two brush pens, 8.5 mm bristles |
| WM21 | 王玉卓, 闵华松, "基于毛笔建模的机器人书法系统", 智能系统学报 16(4), 2021, 10.11992/tis.202006033 | brush not specified |
| ZIN23 | Zingrebe, Gülzow, Deussen, "Robotic Writing of Arbitrary Unicode Characters Using Paintbrushes", Robotics 12(3):72, 2023 | painting brush |
| KAR24 | Karimov et al., "Physically Motivated Model of a Painting Brush for Robotic Painting and Calligraphy", Robotics 13(6):94, 2024 | synthetic round painting brush |
| GUO25 | Guo, Fang, Yang, "Brush Stroke-Based Writing Trajectory Control Model for Robotic Chinese Calligraphy", Electronics 14(15):3000, 2025 | 狼毫, 48 mm × r 6 mm and 32 mm × r 4.5 mm |
| CALLI24 | Luo, Wu, Lian, "CalliRewrite", ICRA 2024, arXiv 2405.15776 (code MIT) | calligraphy brush |
| IJCAI18 videos | github.com/excitingx/Calligraphy-Evaluation: 4 public videos of human 颜体 writing (十, 不 at 50 fps; 上, 未 at 25 fps), fixed camera opposite the writer | human writing |
| BCSS samples | github.com/Rvosuke/BCSS: 100 public 400 × 400 brush-written 楷书 images | human writing |
| CCD-BSM samples | github.com/LeafThink/CCD-BSM: 10 photos of single robot-pressed footprints | 狼毫 |

LIN20, ZIN23 and KAR24 use brush pens or painting brushes; their constants transfer to a Chinese brush only loosely.

## Real-brush behaviour

| Behaviour | Evidence |
|---|---|
| Width against depth | Roughly proportional to depth with a brush-specific slope: about 1.17 (WANG20, up to 15 mm), 0.8–1.1 just after pressing (LIN20), 0.75–0.8 with a jump at first contact (ZIN23 / Gülzow 2018), about 2 with saturation (CALLI24). |
| Pressed against dragged footprint | A footprint pressed in place is wider than the dragged one (ZIN23: lowering straight down leaves "a big blob"); after the press the footprint narrows and "stabilizes after horizontal displacements of 3, 5, and 6 mm when z = 1, 2, and 3 mm" (LIN20, checked). |
| Contact position | The contact trails the handle and the trail grows with depth: the gap from the brush tip to the centre of forces fits b = 0.52 z (KAR24 Eq. 26, checked); the steady footprint front sits 1.2–2.2 mm behind the handle at z = 1–3 mm (LIN20). |
| Re-alignment after a turn | The bristles follow a pursuit (tractrix) curve whose length grows with the lag r(z) (KAR24). After a 90° turn at z = 1 mm, the footprint angle reads about 52° after 2 mm, 29° after 4 mm, about 0 by 12 mm for one pen and by 4 mm for the other (LIN20 Fig. 18, read from the figure). Following the centreline gives blunted corners (ZIN23). |
| Reversal | When the motion turns by more than 90°, "the bristle bunch loses tension and bends due to compressive forces" while the tip still points away from the root (KAR24 Sec. 2.2, checked); KAR24's model holds the contact still and blends the footprint toward the pressed footprint. No camera measurement of the folded bristles was found. |
| Tip direction | Rotating the running brush rotates the footprint by the same angle with its shape kept (LO06). Deflection persists after a stroke (KAR24: up to 5 mm across repeats; WANG20 reset the tip on an ink stone). |
| Speed | 7.5–19 mm/s "does not have much effect" on the footprint (LO06). |

## Technique kinematics

Published geometry (GUO25):
- 逆锋入笔: the handle overshoots the start point A by the tip lag d along the stroke, presses, then moves back from
  A′ to A while the descent eases (Eqs. 34–37, checked). d is not given as a number.
- 藏锋收笔: the tip runs back along the stroke while the brush lifts.
- 折笔: the tip stays planted and the handle swings an arc of radius d about it. 转笔 / 调锋: the handle runs on a
  circle of radius √(r² + d²) ahead of the tip.

Human writing in the IJCAI18 videos (handle end tracked by colour, events read frame by frame):
- Entries, 7 of 7 strokes: the brush comes in through the air against the stroke direction; the tip lands and curls
  or slides back 0.3–1.7 W; it is pressed in place for 0.2–1.8 s before moving forward. No ink is laid by a long
  backward move on the paper.
- 横 ends: the brush stops and presses for 0.3–0.6 s; the end blob grows to 1.3–1.95 W. In one stroke the handle then
  moves back about 2 W with the hair on the paper (回锋) before lifting; in others the back-move is 0.15–1.27 W.
- 悬针竖: the brush keeps moving for about 1 s while the contact narrows to a point (taper 1.5–2 W), then lifts fast.
  垂露竖: stop and lift, blunt end.
- 撇: pressed start, accelerating sweep, lift while still moving (0.12–0.24 s), no back-move.
- 捺: at the foot the handle moves back 0.4 W and pauses about 0.5 s (蓄势), then slides forward about 2.4 W while
  lifting (出锋).
- 点: one pressed footprint held about 1 s.
- The bristles bend over and trail the handle along the stroke while writing.
- The videos hold no 折 or 钩 strokes.

## Brush stroke shapes

From the 100 BCSS sample images (stroke ends separated geometrically, about 10–25 % of heads misassigned; mixed
writers; brush size unknown). Median [interquartile range], in W:

| End | n | Widest near the end | Taper length | Beyond the body outline |
|---|---|---|---|---|
| 横 head | 151 | 1.04 [0.92, 1.16] | 0.75 [0.54, 1.32] | below 0.41, top flush |
| 横 tail | 105 | 1.27 [1.10, 1.46] | 0.50 [0.39, 0.66] | above 0.34, below 0.22 |
| 竖 head | 44 | 1.02 [0.94, 1.17] | 0.71 [0.53, 1.16] | left 0.74 |
| 竖 tail | 46 | 1.17 [1.06, 1.34] | 0.52 [0.40, 0.65] | 2 of 46 needle-shaped |
| 撇 tail | 50 | 0.70 [0.62, 0.76] | 1.89 [1.63, 2.27] | — |
| down-right ends (mostly 点) | 53 | 1.50 [1.18, 1.87] | 0.50 [0.38, 0.64] | below 1.37 |

Taper lengths here run from the end of the traced skeleton, which stops short of a blunt tip. Measured from the tip
(`docs/stroke_shapes.md`), the blunt ends taper over 0.24 (横 tail), 0.29 (竖 tail) and 0.26 W (down-right).

- 横折 outer corners (n = 25): almost no shoulder (0.06 W above the 横, 0.03 W beyond the 竖); the outermost ink sits
  0.58 [0.36, 0.86] W inside the mitre point.
- Hooks (n = 15): the hook leaves at 66° [60°, 76°] from the limb; the hook tip tapers over 0.89 W. The bend's largest
  inscribed disc is 1.13 [1.04, 1.20] W (`docs/stroke_shapes.md`), below the 2 / (1 + sin(angle / 2)) = 1.32 W of a
  constant-width bend at 62°: the bend does not swell.
- CCD-BSM pressed footprints (10): teardrops 1.4–1.7 times as long as wide (median 1.56), widest at 0.69–0.79 of the
  length from the tip, tip half-angle 15–33°.

## Model behaviour against the evidence

The model was driven through canonical motions (0.25 mm per update, 20 px/mm raster) with `configs/brush.json`
(`tip_set_bias` b = 0.5) and with b = 0. All model values are measured.

| Behaviour | Model | Evidence |
|---|---|---|
| Width against depth | W = d dragged (b = 0); 1.0–1.57 d with b = 0.5 depending on heading | Slope inside the published range |
| Pressed footprint | Teardrop, length 1.6 d, width d (ratio 1.6), the same as the dragged footprint; a dwell or a pause leaves exactly the same ink | Shape ratio matches CCD-BSM (1.56); pressed footprints are wider than dragged ones, and a held press grows the end blob to 1.3–1.95 W |
| Contact position | Belly centred on the handle axis; the ink front leads the handle by 0.5 d | Contact trails the handle by an amount growing with depth |
| Re-alignment | Fixed 4 mm (`turn_length`), the same at every depth; pulled toward the fixed tip-set direction by `tip_set_bias` (up to 83° off trailing in steady drag at b = 0.5) | Pursuit length grows with depth; a vertical, non-rotating handle ends fully trailing |
| Reversal | The tip keeps its reach and swings across the stroke round the handle: after a 1 / 2 / 4 mm reverse at d = 8 mm the bristles point 136 / 124 / 105° (heading 0°), painting a sideways knob of 2.1 / 3.3 / 4.4 mm | Bristles compress; contact holds; footprint widens toward the pressed one |
| Lift | Bristle direction resets to the fixed tip-set direction at depth ≤ 0, and is fully kept at any depth above 0 | Deflection persists after lifting |
| 出锋 | Taper is a straight wedge ending at the handle's lift point | The tip trails, so ink continues behind the handle as it lifts |
| 回锋 | A 1–4 mm back-move while lifting leaves the tail unchanged (0 px at heading 0°) | Back-moves of 0.15–2 W at 横 ends with the hair on the paper |
| 提-转-按 at a corner | Ink is a subset of the plain turn; depth never steers the bristles | — |

The model therefore matches the scale of the stroke width and the static teardrop, and departs from the evidence in
the contact position, the depth dependence of re-alignment, reversal, pressing in place and lifting.

## Gaps

- No public data pairs a commanded brush trajectory (xy, depth, speed) with the real ink it produced. CCD-BSM's full
  set (depth and tilt to image) needs a signed agreement.
- No measurement of a reversal footprint, of taper length against lift rate, or of 逆锋 / 回锋 / 钩 sizes in
  millimetres was found; the video ratios above are relative to W.
