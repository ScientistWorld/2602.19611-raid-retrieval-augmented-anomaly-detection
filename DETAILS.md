# Overview

The paper proposes RAID, a retrieval-augmented anomaly detector for industrial visual inspection. RAID builds a hierarchical memory of normal patch features and uses retrieved semantic/instance evidence to guide a mixture-of-experts cost filter.

The current environment packages a reduced MVTec bottle reproduction with local DINOv2-small features, a flat retrieval baseline, a RAID implementation, independent evaluator, and scheduler entry points. A synthetic texture benchmark is retained only as a smoke/debug setting.

---

# Problem

Industrial anomaly detection learns from normal training images and identifies anomalous test images and anomalous pixels. The reusable task is to score test images with an anomaly map and an image-level anomaly score.

Inputs:
- Normal training images for one visual category.
- Test images containing normal and defective examples.
- Pixel masks for defective test images, used only by evaluation.

Outputs:
- A prediction artifact with one record per test image.
- Each record must contain the image path, an image-level anomaly score, and a dense anomaly score map.

The primary benchmark in this workspace uses the MVTec AD bottle category with a verified Hugging Face mirror of the public MVTec AD archive. A deterministic synthetic texture benchmark remains available as a lightweight smoke setting, but it is not the primary target.

---

# Method

RAID, Retrieval-Augmented Anomaly Detection, uses a frozen vision backbone to extract image-level and patch-level tokens from normal images. Normal features form a hierarchical vector database: class prototypes summarize image tokens, semantic prototypes cluster normal patch tokens, and instance tokens are stored under their semantic prototype.

For a query image, RAID retrieves the likely class prototype, then retrieves candidate semantic prototypes for each patch, searches only the corresponding instance-token groups, and constructs a patchwise cost volume from cosine distances. A guided mixture-of-experts filter processes this cost volume in two stages. First, sparse-routed experts fuse query patch tokens with retrieved semantic guidance. Second, dense-routed cost-volume experts combine a cross-attention branch and a confidence-aware convolution branch to produce the anomaly map. The image score is the mean of the highest scoring map cells.

This workspace includes the official RAID repository in `method/RAID` for reference and a compact runnable reproduction in `method/raid_repro`. The compact version preserves RAID's computation graph at reduced scale for a scheduler smoke job.

---

# Evaluation

Evaluation reads prediction artifacts and never imports the submitted method. `scripts/evaluate.sh` scores `outputs/*/predictions.jsonl` using `eval/evaluate_outputs.py`.

Metrics:
- `image_auroc`, `image_ap`, `image_f1max`: image-level detection quality.
- `pixel_auroc`, `pixel_ap`, `pixel_f1max`: pixel-level localization quality.
- `retrieval_candidates_per_patch`: hardware-independent retrieval-efficiency constraint.
- `train_images`: resource constraint for the active benchmark.

The primary metric is `pixel_auroc`. Benefit metrics should improve while keeping retrieval candidates and training images fixed or lower.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 25m | **GPU**: 0.7h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 0.5h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.3h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 17m | **GPU**: 0.0h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 32m | **GPU**: 0.0h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.4h
- **Jobs**: 16 total (14 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
