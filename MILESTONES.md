# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 05:30] - none
- Continuation audit found that the previous runnable path was too simplified to count as RAID.
- Updated the active implementation toward the paper's class-to-semantic-to-instance retrieval and guided cost-filter computation.
- Submitting a scheduler validation job before claiming `method_runs`.

### [2026-06-05 05:41] - core_claim
- Job `515cd7bf-48e` completed the stricter class-aware RAID implementation on MVTec bottle with frozen DINOv2-small tokens.
- Reproduced high image-level detection and pixel localization while reducing retrieval candidates from 20480 per patch for flat retrieval to 150 per patch for RAID.
- Submitting a second MVTec category run to test generalization beyond the minimum core claim.
