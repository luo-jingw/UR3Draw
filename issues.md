# ISSUE-001

Status: open

Area: published data (`burger_repro`, Phase 2)

## Observation

`maniskill/single` actions are 7-D `[x, y, z, π, 0, 0, end]` with targets in the robot-base frame, not the 8-D
painter-absolute-target-v1 layout. The six terminal rows of each inspected episode are not drawing targets:

| Row | Action xyz | end |
|---|---|---|
| T−7 | lift target, z = 0.11 | 0 |
| T−6 | equal to `state[:3]`, the world-frame TCP position (x about 0.615 m below the drawing range) | 0 |
| T−5 … T−1 | (0, 0, 0.35) | 1 |

## Impact

Phase 2 as approved required A == 8 in `TargetSequenceFactory.from_published` and built
`configs/burger_region.json` and the Phase 7 source from `maniskill/single`. Neither works on this data. Phase 2 is
blocked until the revised plan is approved.

## Evidence

- `maniskill/single/manifest.json` at revision `98ca7f88225faa7048769664db160c7d8af672e6`: state 8 / action 7 for all
  132 categories, no wrist camera. The dataset card: the LIBERO collection has 8-D actions, the other five
  collections have 7-D actions.
- `maniskill/single/guitar` episodes 0 and 1, read by HTTP range from the shard; every member's SHA-256 matches the
  shard's `_archive_manifest.json`:

  | Episode | T | Hold row | Hold row xyz | End rows |
  |---|---|---|---|---|
  | 0 | 657 | 651 | (0.016, 0.036, 0.038) | 652–656 |
  | 1 | 865 | 859 | (−0.232, 0.097, 0.043) | 860–864 |

  On drawing rows, the median distance between `action[:3] − (0.615, 0, 0)` and the next state is 3.20 mm and
  1.64 mm.
- The 10 selected shards have the same LFS SHA-256 as at revision `29bca61e`, which BURGER
  `docs/PUBLISHED_DATASET_REVIEW.md` audited ("Confirmed historical ManiSkill hold-frame defect": one episode from
  every `single`, `in_out` and `left_right` task, 344 ManiSkill episodes with the defect).
- `painter-libero-single-v6/guitar` episode 0 (T = 1179): dims 3–6 constant at (π, 0, 0, 1), end on exactly the last
  5 rows.
- Raw evidence: `runs/phase2/blocker_evidence/` (selection with sizes and LFS SHA-256, action dumps, the scripts that
  produced them).

## Hypotheses

Every `maniskill/single` episode ends with the same six rows. The upstream audit covered one episode per task.

## Next Experiment

Over all episodes of the 10 downloaded shards: count episodes with the six-row pattern (row T−6 equal to
`state[:3]`, rows T−5 … T−1 equal to (0, 0, 0.35) with end = 1), count episodes without it, and record the hold
row's z.

## Resolution
