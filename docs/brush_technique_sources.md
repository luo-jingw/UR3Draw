# Brush technique sources

External data and literature on brush technique (笔锋, 顿挫): recorded brush dynamics, stroke-level labels, stroke-type
label resources, and how published methods decompose a brush stroke. Snapshot of 2026-11-20. Titles, years and
arXiv ids / DOIs were read from primary pages (arXiv, publisher or Crossref records, the repository itself);
availability is what the repository or dataset page showed on that date.

Technique terms used below: 起笔 / 行笔 / 收笔 (entry / body / exit), 藏锋 / 露锋 (hidden / exposed tip), 逆锋 / 顺锋
入笔 (reverse / direct entry), 顿 (press and pause), 转 / 折 (rounded / folded corner), 钩 (hook), 出锋 (tapered exit),
回锋 (returning exit), 提按 (lift and press), 中锋 / 侧锋 (centred / side tip), 飞白 (dry-brush streaks), 散锋 (split
bristles).

## Recorded brush data

No public dataset records tip pressure, brush tilt or rotation and speed of real brush writing together, and no
dataset in any modality labels techniques (藏锋 / 露锋, 逆锋, 顿, 转 / 折, 出锋 / 回锋, 提按, 中锋 / 侧锋).

| Data | Paper | Content | Availability |
|---|---|---|---|
| IJCAI-18 brush-movement videos | "Evaluating Brush Movements for Chinese Calligraphy: A Computer Vision Based Approach", IJCAI 2018, 10.24963/ijcai.2018/146 | 1,540 videos (7 writers × 11 characters incl. 永 × 20), 颜体 楷书, 1080p at 50 fps; brush-state labels (start / writing / lift) | github.com/excitingx/Calligraphy-Evaluation holds 4 sample videos and score CSVs; no licence |
| CalliSense rig | arXiv 2502.15883 (CHI 2025) | IMU on the brush head (tilt, rotation), thumb force sensor, top and side cameras (trajectory, speed, segmentation) | No data release found |
| Under-glass footprint videos | Behavioral Sciences 2025, 10.3390/bs15040525 | Camera below a glass table filming the brush–paper contact; 2 writers × 48 characters, 楷书 (颜 / 柳 / 欧 / 赵) | On request to the authors |
| CCD-BSM robot strokes | IEEE Access 2023, 10.1109/access.2023.3333558 | Strokes written by an AUBO-i5 arm with a hairy brush, plus simulated strokes | github.com/LeafThink/CCD-BSM: samples only; full data for academic use after a signed agreement |
| BCSS (Stroke-Seg) | IET Image Processing 2024, 10.1049/ipr2.13255 | Brush-written 楷书 copies with per-stroke masks: 1,322 images, 10,653 strokes | github.com/Rvosuke/BCSS: 100 sample images; full set by email; no licence |
| CCSE-Kai / CCSE-HW | arXiv 2210.13826 | Stroke instance masks with 25 stroke categories: 9,523 font-rendered Kai images; 7,628 pen-handwriting images | Google Drive links live; no licence; not brush |
| RHSEDB | arXiv 2307.04341 (AAAI 2023) | 28,080 single-stroke label sets in stroke order from CASIA-OLHWDB pen data, 17 writers | Google Drive link live; not brush. The paper's 5,000-character calligraphy set (CCSEDB) is not released |
| Korean Handwriting Strokes | Hugging Face card only | Neo smartpen: force, tilt x / y, twist per point; 250,517 strokes, 1 writer, Hangul | huggingface.co/datasets/jbaudanza/korean-handwriting-strokes, CC BY-SA 4.0; hard pen |

The large Chinese online-handwriting corpora carry no pressure (CASIA-OLHWDB: x, y; SCUT-COUCH2009: x, y). Pressure
and time exist in DCOH-E (120 Hz, via github.com/SCUT-DLVCLab/DOLPHIN) and MSDS (signatures, application required,
CC BY-NC-ND 4.0); tablet azimuth and altitude in SVC2004 Task 2 (signatures). All are hard-pen data.

## Stroke-type label resources

Make Me a Hanzi has no stroke types. Resources that can tag its strokes:

| Resource | Content | Licence | Alignment with Make Me a Hanzi |
|---|---|---|---|
| Unicode CJK Strokes (U+31C0–U+31E5) | 38 stroke characters with abbreviation names (T, WG, HZWG, …); no per-character data | Unicode terms of use | Vocabulary only |
| cnchar (`theajack/cnchar`, order plugin) | 6,939 simplified characters as letter strings over 26 stroke codes, each with name, plain / folded type and fold count; 永 = `kresl` (点, 横折钩, 横撇 \| 横钩, 撇, 捺) | MIT | 6,811 shared characters; stroke counts agree for 6,807 (differences: 皙, 濛, 棻, 脩) |
| cjklib | 52 stroke abbreviations mapped onto 36 Unicode strokes; 616 component stroke orders | LGPL-3.0 | Not measured |
| `takushun-wu/han-ideographs-stroke-order` | 29,167 characters in the 5 basic classes (横竖撇点折) | CC0-1.0 | All 9,574 characters present; stroke counts agree for 9,370 (97.87 %) |
| KanjiVG | Per-stroke type attribute in Unicode stroke characters | CC BY-SA 3.0 | Japanese glyphs and stroke order |

Measured properties of cnchar against the local `graphics.txt`:
- 98.56 % of 48,612 横 / 竖 / 撇 / 捺 / 提 strokes point the same way as the Make Me a Hanzi median;
- at least 19 characters order 横 and 竖 differently (冉, 苒, 髯, 盖, 衙, 夔, …);
- 5 codes each cover two stroke types: x = 竖折撇 / 竖折折, w = 横折折折钩 / 横撇弯钩, y = 斜钩 / 卧钩, v = 横折折 / 横折弯,
  e = 横撇 / 横钩. 31.0 % of count-matched characters contain one of them (3.4 % of strokes);
- code `o` is named 横斜钩 but also encodes 乙 and the second stroke of 九.

The national stroke-order and folded-stroke standards (GB13000.1 笔顺规范, 折笔规范) are publications, not open data.

## Decomposition in the literature

Published methods decompose a brush stroke at five levels:

| Level | Unit and parameters | Examples |
|---|---|---|
| Character hierarchy | Components and typed strokes; shape only | Xu et al., IEEE Intelligent Systems 2005, 10.1109/MIS.2005.41; Xu et al., CGF 2008, 10.1111/j.1467-8659.2008.01335.x |
| Typed whole stroke | One trajectory per stroke, conditioned on or fitted per stroke | GANCCRobot, Inf. Sci. 2020, 10.1016/j.ins.2019.12.079; Wang et al., IROS 2020, arXiv 1911.08002 (Chebyshev x / y / z per Make Me a Hanzi stroke) |
| Phase segments 起笔 / 行笔 / 收笔 | A few tip and handle waypoints per stage, height and tilt per point, slow / fast sub-phases | Wang & Min, 智能系统学报 2021, 10.11992/tis.202006033; Guo, Fang & Yang, Electronics 2025, 10.3390/electronics14153000 |
| Footprint sequence | Footprint shape driven by depth, inclination, heading and optional lag, matched to the outline width | Lam & Yam, IROS 2009, 10.1109/IROS.2009.5354709; Zingrebe et al., Robotics 2023, 10.3390/robotics12030072; Artist Agent, arXiv 1206.4634; CalliRewrite, arXiv 2405.15776; OnOff, arXiv 2608.03198 |
| Bristle physics | 6-DOF brush pose, height, speed, ink load, plasticity | Chu & Tai, IEEE CG&A 2004, 10.1109/MCG.2004.37 |

This project's planner works at the footprint-sequence level. Techniques modelled by name in the literature:
- Wang & Min 2021 (full text): 起笔 presses to an almond-shaped head (杏仁点) and turns the tip counter-clockwise
  (逆时针调锋); 藏锋收笔 for 横 draws the tip back into the existing footprint while the height drops slowly; 露锋收笔
  for 撇 rises slowly so the bristles gather, then lifts fast. Per point: height 8–20 mm, tilt 0–10°. It defines a
  start–end similarity metric (S3).
- Guo, Fang & Yang 2025 (abstract): three stages (initiation, execution, completion) with separate brush-tip and
  handle paths; 逆锋 / 顺锋 entry and 藏锋 / 露锋 exit.
- Chu & Tai 2004 (full text): 侧锋 (biased tip), bristle splitting, dry texture and a blade-like 出锋 ending through
  paper-pore resistance, as effects of the bristle model rather than planned gestures.
- Wang et al. 2020 (full text): hair splitting "is not modeled"; the remaining errors are "near the stroke endings".
- CalliRewrite (ICRA 2024, code MIT): pen turning at stroke starts and ends emerges from RL fine-tuning, unlabelled.

No paper found models 转 versus 折 or the hook sequence (蓄势 then 出锋) as primitives, and no inverse method recovers
藏锋, 回锋 or brush direction from static images.
