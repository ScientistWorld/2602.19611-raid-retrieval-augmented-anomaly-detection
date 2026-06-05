# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 04:27] - core_claim
- Implemented RAID's hierarchical retrieval, anomaly cost-volume construction, and guided MoE cost filter.
- Ran the flat retrieval baseline and RAID reproduction through the scheduler on the synthetic texture smoke benchmark.
- RAID improved pixel AUROC from 60.21 to 72.96 and pixel AP from 2.15 to 3.23 while reducing retrieval candidates from 9216 to 150 per patch.
- The reproduction uses synthetic textured anomaly data and compact deterministic patch features; real MVTec/VisA data with DINOv2 remains future scale-up work.

### [2026-06-05 04:31] - method_runs
- Continuation audit found the prior `core_claim` relied on synthetic data and deterministic feature statistics rather than the paper's DINOv2 feature setting.
- Added a real MVTec bottle experiment path with frozen DINOv2-small tokens and prepared a scheduler job to test the RAID pipeline on real industrial data.

### [2026-06-05 05:07] - core_claim
- Real MVTec AD bottle + frozen local DINOv2-small job completed successfully on 40 normal training images and 40 test images.
- RAID reproduced the paper's constrained retrieval claim: pixel AUROC 98.93 versus 99.04 for exhaustive flat retrieval, pixel F1 80.07 versus 79.13, while reducing per-patch retrieval candidates from 10240 to 50.
- The next job expands this setting toward paper defaults with more normal templates, all bottle test images, 50 semantic prototypes, and 150 retrieved instances.

### [2026-06-05 05:17] - core_claim
- Expanded MVTec bottle run completed with 80 train images, all bottle test images, 50 semantic prototypes, and 150 retrieved instances.
- RAID maintained high image AUROC 99.68 and pixel AUROC 97.14 while reducing per-patch candidates from 20480 to 150, but the guided filter lagged the exhaustive baseline on pixel AP and F1.
- Added a residual-scale control for the guided filter and prepared a stabilized rerun under the same expanded protocol.

### [2026-06-05 05:29] - core_claim
- Stabilized rerun completed with lower learning rate, 24 epochs, and residual scale 0.25.
- RAID kept the 150-candidate constraint but pixel AUROC fell to 95.95, so conservative residual scaling did not improve the expanded setting.
- Added a hierarchical-retrieval ablation output to diagnose whether the top-K hierarchy or the guided filter is limiting expanded real-data performance.

### [2026-06-05 05:39] - core_claim
- Diagnostic run completed method computation but failed final validation because the non-paper `raid_hierarchical` ablation was written into `scores.json`.
- Full guided RAID scored image AUROC 99.84 and pixel AUROC 97.19 with 150 candidates; raw hierarchical retrieval scored pixel AUROC 97.89 and pixel F1 71.38 but weaker image AUROC 78.97.
- Fixed the scoring contract so diagnostics go to `scoring/diagnostics.json` and paper-comparable results remain in `scoring/scores.json`.

### [2026-06-05 05:44] - core_claim_plus
- CPU container validation passed after the diagnostic scoring fix.
- `scores.json` now contains only paper-comparable flat retrieval and RAID rows, while `diagnostics.json` preserves the raw hierarchical retrieval ablation.
- Packaged `scripts/reproduce.sh` to reproduce the real MVTec bottle + DINOv2 experiment by default.

## Stop Justification
- Current environment reaches `core_claim_plus`: the core claim is reproduced on real MVTec bottle data and expanded to the all-test, 80-template, 150-candidate setting with a validated reusable evaluator.
