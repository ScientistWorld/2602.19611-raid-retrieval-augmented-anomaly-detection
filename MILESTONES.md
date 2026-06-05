# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 04:27] - core_claim
- Implemented RAID's hierarchical retrieval, anomaly cost-volume construction, and guided MoE cost filter.
- Ran the flat retrieval baseline and RAID reproduction through the scheduler on the synthetic texture smoke benchmark.
- RAID improved pixel AUROC from 60.21 to 72.96 and pixel AP from 2.15 to 3.23 while reducing retrieval candidates from 9216 to 150 per patch.
- The reproduction uses synthetic textured anomaly data and compact deterministic patch features; real MVTec/VisA data with DINOv2 remains future scale-up work.

### [2026-06-05 04:31] - method_runs
- Continuation audit found the prior `core_claim` relied on synthetic data and deterministic feature statistics rather than the paper's DINOv2 feature setting.
- Added a real MVTec bottle experiment path with frozen DINOv2-small tokens and prepared a scheduler job to test the RAID pipeline on real industrial data.

## Stop Justification
- Continuing from audited milestone `method_runs`; next job targets `core_claim` on real MVTec bottle data.
