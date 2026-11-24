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
| CCD23 | Guo, Ye, Yan, "CCD-BSMG: Composite-Curve-Dilation-Based Brush Stroke Model Generator for Robotic Chinese Calligraphy", IEEE Access 11:129722, 2023, 10.1109/ACCESS.2023.3333558 | 狼毫, tilt 0 / 5 / 10° static presses |
| GUL24 | J. M. Gülzow, "Robotic Painting with Region-Based Techniques", Dr.-Ing. dissertation, Univ. Konstanz, 2024, urn:nbn:de:bsz:352-2-jup3m4ov9y553 | painting brushes, tilted tool |
| CS25 | Gong, Tao, Ma, "CalliSense: An Interactive Educational Tool for Process-based Learning in Chinese Calligraphy", CHI 2025, arXiv 2502.15883 | human writers, IMU on the handle |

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

## Trail direction

The trail is the direction from the handle axis through the contact to the bristle tip, projected on the paper. Its
deviation δ is the signed angle from the reversed motion direction −m to the tip direction, counter-clockwise positive
in the writer's frame (x to the writer's right, y up the page): for a 横 (m ≈ +x) δ < 0 points the tip up the page,
for a 竖 (m ≈ −y) δ > 0 points it to the writer's left. Tags: *measured* (a cited author's measurement), *measured
here* (measured for this document on the IJCAI18 videos, the BCSS images or font outlines), *practice* (a description
of calligraphic practice), *assumption* (a cited author's model assumption), *derived* (arithmetic or geometry from
cited numbers). The font and BCSS end shapes use every sixth character of GB2312 level 1 per source (free ends only,
626 characters; stroke types from cnchar) and the 100 BCSS images; angles are medians [interquartile range].

| Phase or factor | Deviation of the trail from −m | Tag |
|---|---|---|
| Steady drag, vertical non-rotating handle | 0: the contact is towed on a tractrix and ends exactly trailing. KAR24 Theorem 1, tan(α / 2) = tan(α₀ / 2) exp(−∫ ds / r), validated on a 90° corner at z = 10 mm, r = 13 mm with at most 2 % y error. WANG20: moving the brush in one direction moves the tip gradually towards the opposite direction | measured (KAR24); measured, qualitative (WANG20) |
| After a 折 without lift or twist | 90° → about 52° after 2 mm, 29° after 4 mm, 12° after 7 mm, 0 by 12 mm (LIN20 pen 1, z = 1 mm); 37° / 22° / 0 after 1 / 2 / 4 mm (pen 2) | measured (fig.) |
| Curve of radius ρ, steady pursuit | inward by asin(r / ρ): for r = 3 / 6 / 10 / 13 mm, 9 / 18 / 30 / 41° on a 20 mm radius and 4 / 9 / 14 / 19° on a 40 mm radius | derived (tractrix) |
| Press depth | the lag r(z) grows with depth (KAR24 about 3 → 13 mm over z 0–10 mm), so a fixed sideways offset of the contact gives a smaller angle at a larger depth | measured; consequence derived |
| Speed | 7.5–19 mm/s "does not have much effect" on the footprint (LO06); no source relates speed to the tip direction | measured |
| 横 entry (right-handed writers), pressed after touch-down, before travel | tip back and up the page, δ ≈ −13 to −31° in 4 strokes (bounds from the lying wedge's edges 0 to −59°) | measured here (IJCAI18 videos) |
| 竖 entry | tip to the writer's left: +45 to +58° at touch-down and +6 to +24° once pressed (上); +130 to +153° where the brush reached the head moving up the page with the hair touching (十, 未), a toe that stays as a spur on the left of the head | measured here (IJCAI18 videos) |
| 起笔 practice | after the entry press the tip points 左前; the writer turns the brush counter-clockwise so that it points 左 (调锋) | practice (WM21) |
| Head end shapes | 横 heads: end face slanted with the outermost point at the upper edge, Make Me a Hanzi +47° [+43, +54], LXGW WenKai +32° [+29, +34], Noto Serif SC +14° [+10, +18]; Ma Shan Zheng −11° [−35, +11] and BCSS +5° [−32, +27] (bimodal) with the press bulging below the body (0.2 W, 0.41 W). 竖 heads: left side higher in every source, +6 to +25° (BCSS +18° [−3, +31], 73 % positive), overhanging to the left (Kai faces 0.3–0.4 W, BCSS 0.74 W). A teardrop whose tip reaches 0.94–1.31 W beyond the belly centre (CCD-BSM shapes) puts the outermost point there for a tip rotated about 18–32° up the page (横) and 9–32° to the writer's left (竖) | measured here (fonts, BCSS); rotation derived |
| 横 tails | lower side further out in every source (−11 to −43°); BCSS overhangs 0.34 W above and 0.22 W below; a short change of motion direction at the tail rather than a trail bias | measured here |
| Handle lean during writing | the handle top leans to the writer's lower right, sideways component at least 20–26° (十), 10–14° (未), 2–9° (不); in the 十 竖 the stroke centre line runs about 1 W to the writer's left of the ferrule. The lean towards the writer is not separable in these side views | measured here (IJCAI18 videos) |
| Handle twist | rotating a running brush by 30° about its axis rotated the footprint by 30° with its shape kept (one trial) | measured (LO06) |
| | the tip angle is set jointly by the handle's self-rotation and its motion; 转笔: self-rotation equal to the arc angle; 折笔: equal to the turn angle | assumption (GUO25 Eqs. 10, 13) |
| | rotation keeps the tip on the stroke centre (中锋) and gathers a splayed tip; a teacher rotates clockwise while advancing (IMU, no angles printed) | practice (CS25, WM21) |
| Shape memory | the deflection is preserved after a stroke, up to 5 mm across repeats, strongly dependent on wetness | measured (KAR24) |
| | after a complicated stroke the tip is restored on an ink stone and then set along the first trajectory direction | procedure (WANG20) |
| World-fixed bias (the kinematic model's tip set) | no source: with a vertical handle steady drag ends trailing; the kinematic model is up to 83° off trailing in steady drag, against about 20–30° relative to the ferrule observed in the 十 竖 with a lean of at least 20° | derived |

With a vertical handle the measured trail behaviour (steady drag, re-alignment after a turn, curves) is pursuit
alone. The human entry asymmetries (横 heads pointed up-left, the 竖 spur on the left) and a sustained 侧锋 at a fixed
posture come with a leaning handle; with a vertical handle they have to come from the approach path (the direction of
the touch-down and of a 逆锋 back-move), from a twist of the handle, or from the deflection kept from the previous
stroke.

### Trail mechanisms of the dragged-contact model

| Mechanism | `DraggedFootprintModel` | Evidence |
|---|---|---|
| Pursuit of the contact at the lag r(d) | step 3 (tension); the steady trail on a handle circle is asin(r / ρ) (`docs/ur3_brush.md` → Canonical-motion probe) | KAR24, LIN20 |
| Deflection kept across lifts | kept unchanged, without decay: the hysteresis persists across repeats and depends on wetness (KAR24, no rate); WANG20 resets the tip only by an ink-stone routine; no source measures a decay over air travel or time | KAR24, WANG20 |
| Entry direction from the approach path | not a footprint-model mechanism: the contact lands along the kept deflection and then pursues the handle, so the planner sets the entry direction through the approach and back-moves | IJCAI18 videos (toes follow the approach); GUO25 逆锋入笔 |
| Twist | `set_yaw`: a yaw change Δψ rotates a pressed contact about the handle axis by twist_gain · Δψ and the deflection kept in the air by Δψ; the pursuit then pulls a twisted contact back towards trailing over about one lag of travel. `BrushInk` passes the tool's simulated yaw and the IK turns the tool by `BrushPlan.yaw`; the planners plan no twist yet, so episodes stay within 0.03° of `CanvasConfig.pen_yaw` | LO06 (gain about 1); GUO25 (assumption); CS25, WM21 (practice) |
| Lean | `set_lean`: the contact pursues the anchor where the leaned axis meets the paper, A = F − t k_o tan β with F the ferrule's xy and k_o its height above the paper from the scene's tuft geometry, and the deflection runs from F through the contact; steady deviation atan2(o⊥, r + o∥), 0.92 W beside the ferrule for a sideways lean of 20° at d 8 mm (`docs/ur3_brush.md` → Measurements → Handle lean). The IK leans the tool per row (`ToolOrientation`); the planners plan no lean yet | Mechanisms that need a tilted handle (below) |

### Mechanisms that need a tilted handle

The scene leans the handle per row and the dragged model pursues the lean anchor below (`docs/ur3_brush.md` →
Dragged-contact model, Lean). The evidence for a lean:
- the hair continues the handle axis, so leaning the top towards t̂ moves the contact and the tip towards −t̂: in the
  十 竖 the contact lies about 1 W to the left of the ferrule at a sideways lean of at least 20–26°, and entry tips
  point to −t̂ (measured here); static presses at tilts of 0–10° change the tip length as a function of the tilt
  (WM21 Eq. 3: 10° as much as 2 mm of depth, measured); the footprint as an oblique section of a cone is asymmetric
  along the tilt plane (CCD23, assumption); a sideways tilt of 15–45° places a painting-brush tip beside the tool path
  (GUL24, assumption used on a robot); a teacher tilts the brush against the writing direction to strengthen lines
  (CS25, practice);
- a form for the footprint model: the contact pursues an anchor A = h + o with o = −t̂ k_o tan β (β the lean from
  vertical, k_o about the ferrule height above the contact); the steady trail then deviates by atan2(o⊥, r + o∥), so a
  fixed lean gives 横 and 竖 different 侧锋 and the deviation falls as r(d) grows with depth. The 十 竖 gives
  k_o tan β ≈ 1 W (derived); k_o and the azimuth of the lean are not measured;
- the model takes the tilted handle of the scene (tuft geometry and IK pose): h at the ferrule and k_o the ferrule's
  height above the paper, 0.03 cos β − d for the scene's tuft, which gives k_o tan β = 0.92–1.16 W at 20–26° and
  d 8 mm (W = 8 mm).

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
- The tip direction during travel and at exits is hidden by the wet ink in side views. No measurement relates the lean
  angle and azimuth to the steady trail, gives the gain and the decay of a twist during travel (beyond LO06's one
  trial), the decay of a kept deflection, or the friction of hair along against across its length.
