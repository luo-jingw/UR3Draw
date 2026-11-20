# OPT-001

Status: proposed

Area: UR3 batch generation (Phase 7)

## Observation

The LeRobot export of the 132 UR3 SVG episodes took 437.6 s in one process (about 343 rows/s), against 158.2 s for
the generation with 9 workers.

## Opportunity

Export one category while the next category is generated.

## Expected Mechanism

Hypothesis: the export is single-process and CPU-bound, and it uses no GPU, so it can run beside the generation
workers within the CPU and GPU budgets.

## Required Evidence

Wall time of a batch with and without the overlap, and the per-worker generation throughput during the overlap.

## Promotion Condition

A batch wall time dominated by the export.

# OPT-002

Status: promoted

Area: UR3 generator inputs (Chinese characters, filled regions)

## Observation

Make Me a Hanzi `graphics.txt` gives 9,574 characters with strokes in PRC stroke order. Each stroke has an outline
path and a median polyline in a 1024 box, with display y = 900 − y. The file is licensed under the Arphic Public
License.

Converting the medians, or 45° hatch lines inside the stroke outlines, to BURGER line-path SVGs and running them
through `generate_ur3.py svg` needs no code change. The converter is `runs/demo_hanzi/make_hanzi_svgs.py`, and the
episodes are in `data/generated/ur3/demo_hanzi/`:

| Episode | Steps | Ink dots | Tip error p95 |
|---|---|---|---|
| 永, 15 cm box | 419 | 259 | 5.94 mm |
| 你好世界, 7.5 cm boxes | 1,873 | 1,128 | 5.66 mm |
| 永 hatch-filled | 1,035 | 392 | 5.77 mm |

- All three episodes have 0 IK non-convergence and 0 limit violations.
- BURGER's 1 cm connect threshold joins strokes 4 and 5 of 好 without a pen lift, so 27 strokes give 26 pen-down
  runs.
- The hatch-filled 永 uses a line spacing of 14 SVG px (3.1 mm on UR3), inset by the dot radius, with zigzag
  chains. Its edges are granular because the ink model places one dot of 2 mm radius per step.

## Opportunity

A character and fill target source: glyph medians in stroke order for writing, and hatch or cross-hatch chains
inside closed regions for colouring. It would feed the same SVG path into the UR3 generator.

## Expected Mechanism

Hypothesis: stroke-ordered glyph data gives writing demonstrations with a canonical stroke order per instruction.
Hatch chains give colouring demonstrations whose coverage depends on line spacing relative to the dot radius.

## Required Evidence

Stroke-order agreement between the ink and the source per character. Fill coverage against the region area for
several spacings. The share of strokes joined by the connect threshold across a character set.

## Promotion Condition

Chinese writing or region colouring becomes a project goal.

# OPT-003

Status: promoted

Area: UR3 ink model (line width, pen pressure)

## Observation

Ink is a fixed-radius dot of 2 mm (BURGER's 4 mm × the canvas scale 0.5), placed once per step while the pen tip is
below the paper top + 7.5 mm. The pen has no collision geometry and pen-down targets lie on the paper top, so there
is no contact force. Line width cannot vary within an episode.

## Opportunity

A width model driven by pressure, as either:

- a kinematic proxy: the commanded depth below the paper top maps to a dot radius set per dot through
  `model.geom_size`;
- a contact model: a compliant pen tip (a slide joint with a spring, and pen–paper collision) whose compression sets
  the width and is recorded as a force observation.

## Expected Mechanism

Hypothesis: a per-step pressure target becomes a fourth target dimension, and the contact model turns it into a
measured force that a policy can observe.

## Required Evidence

Width against commanded depth or measured force. Tracking error and limit counts with contact enabled. Contact
stability at 20 Hz control with 30 substeps.

## Promotion Condition

A task needs line-width variation, such as calligraphy, or force data.

# OPT-004

Status: proposed

Area: brush canonical output

## Observation

`arrays/paper_mask` is stored uncompressed by BURGER's canonical writer: 1.0 MB per episode, for a 1188 × 840 uint8
mask.

## Opportunity

Store the mask bit-packed or with HDF5 compression.

## Expected Mechanism

Hypothesis: the mask is binary and mostly empty, so bit-packing alone gives 8× and compression a further large factor.

## Required Evidence

Bytes per episode and write time with each storage option, on a glyph batch.

## Promotion Condition

Brush batches where `paper_mask` dominates storage once images are excluded.

# OPT-005

Status: proposed

Area: brush rendering

## Observation

Each texture change uploads the whole 1024 × 1024 texture to both camera contexts: 0.80–1.35 ms per upload. A step
changes only the footprint's neighbourhood.

## Opportunity

Upload only the changed sub-rectangle (`glTexSubImage2D`) through the GL texture ids held in `MjrContext`.

## Expected Mechanism

Hypothesis: the upload cost scales with the uploaded area, which is under 1 % of the texture per step.

## Required Evidence

Upload time per step and rendered images identical to a full upload.

## Promotion Condition

Upload time is a measurable share of the brush step time on an idle GPU (ISSUE-011).

# OPT-006

Status: proposed

Area: brush visuals

## Observation

The tuft visual shortens and widens with press depth but stays straight.

## Opportunity

Bend the tuft visual along the bristle direction.

## Expected Mechanism

Hypothesis: a bent tuft brings the camera view of the brush closer to a real pressed brush.

## Required Evidence

Frames of both cameras with and without bending.

## Promotion Condition

Camera realism of the brush becomes a goal.

# OPT-007

Status: proposed

Area: glyph sources

## Observation

- Registering one glyph takes about 0.34 s in one process. One font's 3,755 GB2312 level-1 characters take
  192–211 s with 7 processes.
- AnimCJK at `c63765b1`, under the Arphic licence, has stroke data in the same Kai style for:
  - traditional Chinese (1,839 characters);
  - Japanese (7,343);
  - Korean.
- KanjiVG (CC BY-SA 3.0) has stroke centrelines with stroke types for Japanese.
- Two Google Fonts brush fonts, Long Cang and Liu Jian Mao Cao, were not tested.

## Opportunity

- Cache registered glyphs on disk per font and pin version.
- Add the AnimCJK and KanjiVG sources for other stroke-order standards.

## Expected Mechanism

Hypothesis: cached glyphs remove registration from each batch run, and the extra sources add stroke orders that the
PRC template does not cover.

## Required Evidence

- Batch wall time with and without the cache.
- Coverage and licence of each added source.

## Promotion Condition

Repeated batch runs over the same fonts, or a need for non-PRC stroke orders.

# OPT-008

Status: proposed

Area: brush footprint model

## Observation

The kinematic footprint centres the belly on the handle axis. The MuJoCo flex tuft's footprint lies 2.5–8.2 mm
behind the axis, and its tail grows less than linearly with depth. Fitted to flex_qs, the lead residual stays at
7.6 mm RMS while the width residual drops to 0.47 mm.

## Opportunity

- Add a footprint offset behind the axis and a tail that saturates with depth.
- Calibrate against real brush strokes on the rig at known depths and headings.

## Expected Mechanism

Hypothesis: the offset and the saturating tail capture how a pressed tuft trails the handle.

## Required Evidence

Lead, tail and width residuals against a converged physical tuft or real strokes.

## Promotion Condition

A converged physical tuft (ISSUE-017) or real brush measurements are available.

# OPT-009

Status: proposed

Area: simulation throughput

## Observation

MuJoCo Warp reproduces MuJoCo CPU on the bristle tuft to 7.4e-7 m with the Newton solver. It runs 30,239
world-steps/s at 256 worlds in 1,034 MiB of GPU memory, against 1,284 steps/s for one CPU process.

## Opportunity

Run the UR3 robot scene in batches of MuJoCo Warp worlds.

## Expected Mechanism

Hypothesis: the same MJCF in Warp batches gives an order of magnitude more episodes per hour within the GPU budget.
Camera rendering and texture updates stay on the CPU path, so they need their own measurement.

## Required Evidence

- Episodes per hour.
- Determinism across worlds: identical Warp worlds drifted apart by up to 1.1e-4 in raw qpos units.
- Rendering cost.

## Promotion Condition

Batch generation throughput becomes the limit.

# OPT-010

Status: proposed

Area: brush episode metadata

## Observation

Glyph episodes use `TargetSource(kind="svg", path="glyph:<font>:<char>")`, because `TargetSource.kind` allows only
"svg" or "published". Each canonical file holds one language, so the per-character instruction exists only as the
`char` attribute.

## Opportunity

- Add a glyph kind to `TargetSource`.
- Build a per-episode instruction at export.

## Expected Mechanism

Hypothesis: an explicit glyph kind and per-episode instructions make the brush files self-describing.

## Required Evidence

Exported files that carry the instruction per episode, and readers of the canonical files that accept the new kind.

## Promotion Condition

Brush data is exported or shared.

