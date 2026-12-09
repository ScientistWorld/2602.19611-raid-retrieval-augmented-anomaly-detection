# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 05:30] - none
- Continuation audit found that the previous runnable path was too simplified to count as RAID.
- Updated the active implementation toward the paper's class-to-semantic-to-instance retrieval and guided cost-filter computation.
- Submitting a scheduler validation job before claiming `method_runs`.

### [2026-06-05 05:41] - core_claim
- Job `515cd7bf-48e` completed the stricter class-aware RAID implementation on MVTec bottle with frozen DINOv2-small tokens.
- Reproduced high image-level detection and pixel localization while reducing retrieval candidates from 20480 per patch for flat retrieval to 150 per patch for RAID.
- Submitting a second MVTec category run to test generalization beyond the minimum core claim.

### [2026-06-05 05:58] - core_claim_plus
- Job `d2b2b1fe-b0f` completed the same RAID reproduction pipeline on MVTec bottle and hazelnut with accumulated scoring.
- Bottle remained strong: RAID reached 98.57 image AUROC and 96.41 pixel AUROC while using 150 retrieval candidates per patch instead of 20480.
- Hazelnut exposed weaker image ranking but still supported constrained pixel localization: RAID reached 96.11 pixel AUROC with the same 150-candidate retrieval budget.

### [2026-12-09] - core_claim_plus (hardening, final)
- Restored the paper's own setting and scale: unified 15-category MVTec AD, DINOv2-S at 448, 80 templates/class, K'=5, K=150, guided MoE filter as in the official code, 100 epochs.
- Hidden slice: RAID 67.96 P-AP / 98.30 P-AUROC / 94.16 AUPRO vs flat kNN 57.10 / 97.81 / 92.36 and retrieval-only (Table 6 ID0) 56.21 / 97.80 / 92.32; 3 seeds (P-AP std 0.69).
- The paper's direction holds on every metric (seed mean). The image-level gain is within seed noise on the hidden slice. Evaluator, splits, weights and shortcuts were hardened; see HARDENING.md.
