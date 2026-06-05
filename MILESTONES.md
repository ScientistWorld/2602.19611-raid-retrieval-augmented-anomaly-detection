# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-05 03:55] - method_runs
- Third scheduler job completed with exit code 0.
- Deterministic features improved the flat retrieval baseline to 60.2 pixel AUROC, but RAID stayed at 45.4 pixel AUROC.
- Increased hierarchical retrieval to 64 instance candidates per patch and added sparse-mask Dice/positive-weighted focal loss for the next run.

### [2026-06-05 04:05] - method_runs
- Fourth scheduler job completed with exit code 0.
- Larger K and sparse loss did not improve RAID, which remained near 45.5 pixel AUROC.
- Switched filter training to on-the-fly synthetic anomalies from normal training images for the next run.

### [2026-06-05 04:15] - core_claim
- Fifth scheduler job completed with exit code 0.
- RAID reproduced the core retrieval/filter claim on the synthetic smoke setting: pixel AUROC 61.37 and pixel AP 2.46 versus flat retrieval 60.21 and 2.15.
- RAID used 64 retrieval candidates per patch versus the flat baseline's 9216 candidates.

### [2026-06-05 04:35] - core_claim
- Sixth scheduler job completed with exit code 0.
- With the paper-default 150 retrieved instances per patch and longer self-supervised filter training, RAID improved to 72.96 pixel AUROC and 3.23 pixel AP versus flat retrieval's 60.21 and 2.15.
- The reproduced method also improved image AUROC to 61.72 while preserving the retrieval constraint of 150 candidates per patch versus 9216 for exhaustive flat retrieval.
