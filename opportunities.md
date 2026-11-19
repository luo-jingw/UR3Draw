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
