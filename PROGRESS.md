# Progress

## What Works

- Read the RAID paper and identified the central pipeline: frozen patch features, hierarchical retrieval, cost-volume construction, guided MoE filtering, and top-percent image scoring.
- Cloned the official RAID repository into `method/RAID`.
- Added an independent smoke benchmark, baseline, RAID reproduction, evaluator, scripts, and container metadata.

## Results Achieved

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

## Deviations From Paper

- Real MVTec AD download is unresolved: a tested mydrive archive URL returned 404 on 2026-06-05. The first job therefore uses deterministic synthetic textured anomaly data.
- The runnable reproduction uses a compact frozen patch-token extractor for the smoke job while preserving RAID's retrieval and MoE computation. `scripts/download.sh` includes verified DINOv2-small URLs for future scale-up.
- Image scale, number of semantic prototypes, number of retrieved instances, and epochs are reduced to fit a first scheduler smoke run.
- After the first job, the filter was changed to start from the retrieved cost-volume prior and learn a residual, matching RAID's role as a cost-volume denoiser rather than an unconstrained map generator.
- After the second job, the smoke extractor was changed from random frozen convolutions to deterministic patch statistics. This is still a scale substitute for DINOv2 tokens, not a substitute for RAID's retrieval-and-filter algorithm.
- After the third job, the retrieval candidate count was raised toward the paper's larger top-K setting and the filter loss now combines positive-weighted focal BCE with Dice loss for sparse masks.
- After the fourth job, filter training was moved to on-the-fly synthetic anomalies generated from normal training images.
- After the fifth job, the compact method reached `core_claim` on synthetic data.
- The sixth job raised K to the paper's 150-candidate default and trained longer; this improved the core metric margin, but the reproduction still uses synthetic data and compact deterministic features rather than real MVTec/VisA images with DINOv2.

## What Remains

- Improve image-level AP and close the gap to full paper-scale performance.
- Acquire a verified public MVTec or VisA dataset URL and run the method on a real benchmark category.
- Replace the compact feature extractor with local DINOv2-small weights for a closer reproduction.
- Expand beyond `core_claim` by adding real-data categories, DINOv2 features, and additional paper baselines.

## Issues

- The official RAID scripts hardcode device IDs and local dataset paths, so the environment uses a separate wrapper instead of running those scripts directly.
- Continuation audit found the prior `core_claim` was too weak because it used synthetic data and deterministic patch statistics. The workspace now includes a real MVTec bottle + frozen DINOv2-small path, and the next scheduler job evaluates that setting.
