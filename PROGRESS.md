# Progress

## Current Status

A continuation fidelity audit retracted the previous `core_claim`: the old
runnable path produced useful anomaly scores, but it skipped class-level
retrieval and used a simplified cost expert that was too far from RAID's
computational procedure. The active code now builds a class -> semantic ->
instance retrieval hierarchy, uses query CLS tokens for class selection, passes
that hierarchy into cost-volume retrieval, and aligns the training objective
with the paper's focal-plus-balance loss. Job `515cd7bf-48e` validated this
stricter implementation on real MVTec bottle data, restoring `core_claim`.
Job `d2b2b1fe-b0f` then ran the same pipeline on bottle and hazelnut, reaching
`core_claim_plus` by demonstrating the constrained RAID retrieval/localization
claim on an additional real MVTec category.

## What Works

- Read the RAID paper and identified the central pipeline: frozen patch features, hierarchical retrieval, cost-volume construction, guided MoE filtering, and top-percent image scoring.
- Cloned the official RAID repository into `method/RAID`.
- Added an independent smoke benchmark, baseline, RAID reproduction, evaluator, scripts, and container metadata.

## Results Achieved

Strict class-aware RAID job `515cd7bf-48e` completed on real MVTec AD bottle images with frozen local DINOv2-small features, 80 normal training images, 50 semantic prototypes, and 150 retrieved instances:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.00 | 98.70 | 75.38 | 76.21 | 20480 |
| raid_repro | 99.37 | 96.26 | 60.16 | 57.39 | 150 |
| raid_hierarchical diagnostic | 78.97 | 97.89 | 68.63 | 71.38 | 150 |

This supports `core_claim`: the runnable implementation now includes RAID's class-guided hierarchy, semantic/instance retrieval, cost volume, guided MoE filter, and self-supervised focal-plus-balance training, and it preserves strong detection while using 136x fewer retrieval candidates than exhaustive flat retrieval. The raw hierarchy remains stronger than the learned filter for pixel F1/AP, so future improvements should focus on guided-filter training and aggregation.

Multi-category job `d2b2b1fe-b0f` completed the same DINOv2/MVTec protocol on bottle and hazelnut with accumulated scoring:

| Experiment | Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| mvtec_bottle_dinov2 | flat_retrieval | 100.00 | 98.70 | 75.38 | 76.21 | 20480 |
| mvtec_bottle_dinov2 | raid_repro | 98.57 | 96.41 | 61.83 | 63.06 | 150 |
| mvtec_hazelnut_dinov2 | flat_retrieval | 99.71 | 99.60 | 81.69 | 77.14 | 20480 |
| mvtec_hazelnut_dinov2 | raid_repro | 74.11 | 96.11 | 35.60 | 49.54 | 150 |

This supports `core_claim_plus`: the paper's retrieval hierarchy and guided cost filtering run unchanged on a second real MVTec category and preserve high pixel AUROC with a 136x smaller retrieval set. The hazelnut image AUROC and AP are substantially weaker than flat retrieval, so the expanded result should be treated as a constrained localization reproduction rather than a full aggregate-performance match. The diagnostic raw hierarchy on hazelnut reached 98.05 pixel AUROC, 38.77 pixel AP, and 47.26 pixel F1max, which suggests future effort should improve guided filtering and image-level aggregation rather than replacing the retrieval hierarchy.

First scheduler smoke job completed successfully.

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.0 | 98.51 | 71.96 | 9216 |
| raid_repro | 48.83 | 45.47 | 1.80 | 8 |

This establishes `method_runs`: the implemented RAID path executes and scores. It is not `core_claim` because the guided filter output was near-constant and the synthetic benchmark was too easy for the flat baseline.

Second scheduler smoke job also completed successfully after residual anchoring, but the subtler data exposed a different issue:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 56.64 | 46.94 | 1.56 | 9216 |
| raid_repro | 53.13 | 45.25 | 1.39 | 8 |

The compact extractor was still a frozen random convolutional network, so the retrieval memory did not contain stable texture semantics. The next run replaces it with deterministic RGB, gradient, contrast, coordinate, and sinusoidal patch statistics.

Third scheduler smoke job completed after deterministic patch statistics:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 57.03 | 60.21 | 2.15 | 9216 |
| raid_repro | 25.78 | 45.44 | 1.46 | 8 |

The deterministic extractor improved the flat baseline but RAID remained worse. The next run raises RAID's hierarchical instance candidates from 8 to 64 and trains the filter with positive-weighted focal BCE plus Dice loss so sparse anomaly pixels affect optimization.

Fourth scheduler smoke job completed after larger K and sparse loss:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 57.03 | 60.21 | 2.15 | 9216 |
| raid_repro | 25.78 | 45.46 | 1.46 | 64 |

Increasing K did not help, so the remaining issue is training signal. The next run trains the MoE filter using on-the-fly synthetic defects from normal training images, matching the paper's self-supervised filter-training regime more closely than the previous small validation split.

Fifth scheduler smoke job completed after on-the-fly synthetic filter training:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 57.03 | 60.21 | 2.15 | 9216 |
| raid_repro | 41.41 | 61.37 | 2.46 | 64 |

This reaches `core_claim` on the smoke benchmark: the RAID retrieval/filter method improves the primary pixel-localization metric and pixel AP while using far fewer retrieval candidates. The result is still weak at image level, so the next run increases K to the paper's 150-candidate default and trains longer.

Sixth scheduler smoke job completed with the paper-default 150 retrieved instances and 80 epochs of self-supervised filter training:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: |
| flat_retrieval | 57.03 | 60.21 | 2.15 | 9216 |
| raid_repro | 61.72 | 72.96 | 3.23 | 150 |

This strengthens `core_claim`: the reproduced RAID hierarchy and guided cost-volume filter improves image AUROC, pixel AUROC, pixel AP, and pixel F1 on the synthetic smoke benchmark while keeping the retrieval candidate constraint at 150 candidates per patch instead of an exhaustive 9216-patch bank.

Seventh scheduler job completed on real MVTec AD bottle images with frozen local DINOv2-small features:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.00 | 99.04 | 84.92 | 79.13 | 10240 |
| raid_repro | 100.00 | 98.93 | 84.70 | 80.07 | 50 |

This restores `core_claim` after the continuation audit: on real industrial anomaly data and DINOv2 tokens, the reproduced RAID computation preserves nearly the same localization quality as exhaustive flat retrieval while using 205x fewer per-patch retrieval candidates. The next run increases the setting toward the paper configuration with 80 normal templates, 50 semantic prototypes, and 150 retrieved instances.

Eighth scheduler job completed the expanded MVTec bottle setting with 80 train images, all bottle test images, 50 semantic prototypes, and 150 retrieved instances:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.00 | 98.70 | 75.38 | 76.21 | 20480 |
| raid_repro | 99.68 | 97.14 | 67.22 | 64.97 | 150 |

This keeps the paper's retrieval-efficiency constraint on the fuller bottle evaluation, but the guided filter residual is too strong at this scale and degrades the cost prior more than expected. The next job keeps the same expanded protocol and RAID computation while using a conservative residual scale and lower learning rate to stabilize the guided cost filter.

Ninth scheduler job completed the conservative residual-scale rerun:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.00 | 98.70 | 75.38 | 76.21 | 20480 |
| raid_repro | 99.29 | 95.95 | 66.78 | 65.81 | 150 |

The lower learning rate and smaller residual did not improve the expanded setting; longer training appears to overfit synthetic self-supervised defects and still harms pixel ranking on real anomalies. The next run adds a `raid_hierarchical` diagnostic artifact that scores the hierarchical top-K retrieval map before the guided filter, while also retrying the full guided model with shorter training and a smaller residual.

Tenth scheduler job ran the diagnostic configuration but exited with code 1 only because `validate.py --compare` rejected the extra `raid_hierarchical` method in `scores.json`. The computation itself completed and produced useful metrics:

| Method | Image AUROC | Pixel AUROC | Pixel AP | Pixel F1max | Retrieval candidates / patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat_retrieval | 100.00 | 98.70 | 75.38 | 76.21 | 20480 |
| raid_repro | 99.84 | 97.19 | 68.69 | 65.91 | 150 |
| raid_hierarchical diagnostic | 78.97 | 97.89 | 68.63 | 71.38 | 150 |

The diagnostic shows the constrained hierarchy preserves stronger pixel F1 than the learned filter, while the full guided model recovers image-level ranking. `scripts/evaluate.sh` now writes paper-comparable methods to `scoring/scores.json` and the non-paper diagnostic ablation to `scoring/diagnostics.json`, so `validate.py --compare` remains a strict paper-reference check.

Final CPU validation job completed successfully inside the container. It reran `scripts/evaluate.sh` over the existing prediction artifacts, wrote the diagnostic ablation separately, and `python validate.py --compare` passed.

## Deviations From Paper

- Real MVTec AD now uses a verified HuggingFace-hosted archive fetched into `data/downloads/mvtec_ad`; the runnable real-data reproduction covers bottle and hazelnut rather than all MVTec categories.
- The smoke benchmark still uses a compact frozen patch-token extractor; the real-data benchmark uses local DINOv2-small weights fetched by `scripts/download.sh`.
- Image scale, number of semantic prototypes, number of retrieved instances, and epochs are reduced to fit a first scheduler smoke run.
- After the first job, the filter was changed to start from the retrieved cost-volume prior and learn a residual, matching RAID's role as a cost-volume denoiser rather than an unconstrained map generator.
- After the second job, the smoke extractor was changed from random frozen convolutions to deterministic patch statistics. This is still a scale substitute for DINOv2 tokens, not a substitute for RAID's retrieval-and-filter algorithm.
- After the third job, the retrieval candidate count was raised toward the paper's larger top-K setting and the filter loss now combines positive-weighted focal BCE with Dice loss for sparse masks.
- After the fourth job, filter training was moved to on-the-fly synthetic anomalies generated from normal training images.
- After the fifth job, the compact method reached `core_claim` on synthetic data.
- The sixth job raised K to the paper's 150-candidate default and trained longer on synthetic data; the seventh job moved the core claim to real MVTec bottle data with DINOv2-small but used 40 train images, 40 test images, 16 semantic prototypes, 50 retrieved instances, and 8 filter epochs.
- The eighth job used the paper-like 80 train images, all bottle test images, 50 semantic prototypes, and 150 retrieved instances. It preserves the retrieval constraint but trails exhaustive retrieval, so the next job reduces the learned residual magnitude rather than changing the retrieval procedure.
- The ninth job showed that conservative residual scaling plus longer training worsens the expanded setting. The next job records both full guided RAID and a raw hierarchical-retrieval ablation to identify whether the learned filter or top-K hierarchy is responsible.
- The tenth job exposed a scoring-contract issue rather than a method failure. The diagnostic ablation is now kept out of `scores.json` because there is no paper reference row for it.

## What Remains

- Add more MVTec categories or VisA categories if pushing beyond `core_claim_plus`.
- Improve guided-filter training and top-percent image aggregation, especially for hazelnut where image AUROC trails the exhaustive flat retrieval baseline.
- Use the hierarchical ablation output to separate retrieval-grouping errors from guided-filter and scoring errors.

## Issues

- The official RAID scripts hardcode device IDs and local dataset paths, so the environment uses a separate wrapper instead of running those scripts directly.
- Continuation audit found the prior `core_claim` was too weak because it used synthetic data and deterministic patch statistics. The subsequent real MVTec bottle + frozen DINOv2-small job completed successfully and supports `core_claim`.
