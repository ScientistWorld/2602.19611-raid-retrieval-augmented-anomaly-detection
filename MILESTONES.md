# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 03:20] - none
- Read RAID paper and identified the retrieval hierarchy, cost volume, and guided MoE filter as the core algorithm.
- Cloned the official RAID repository and created a compact reproduction wrapper for a first scheduler smoke test.
- Prepared synthetic texture anomaly data, flat retrieval baseline, independent evaluator, and run scripts.

### [2026-06-05 03:35] - method_runs
- First scheduler job completed with exit code 0.
- Baseline and RAID prediction artifacts were generated and evaluated.
- RAID ran end to end, but its unanchored filter produced poor maps, so this does not support the core claim yet.

### [2026-06-05 03:45] - method_runs
- Second scheduler job completed with exit code 0.
- Residual anchoring fixed map calibration, but both baseline and RAID remained near random on subtler defects.
- Identified the compact random feature extractor as the main blocker and replaced it with deterministic patch statistics for the next run.
