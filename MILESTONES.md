# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 04:27] - core_claim
- Implemented RAID's hierarchical retrieval, anomaly cost-volume construction, and guided MoE cost filter.
- Ran the flat retrieval baseline and RAID reproduction through the scheduler on the synthetic texture smoke benchmark.
- RAID improved pixel AUROC from 60.21 to 72.96 and pixel AP from 2.15 to 3.23 while reducing retrieval candidates from 9216 to 150 per patch.
- The reproduction uses synthetic textured anomaly data and compact deterministic patch features; real MVTec/VisA data with DINOv2 remains future scale-up work.

## Stop Justification
- Completed at milestone `core_claim`.
