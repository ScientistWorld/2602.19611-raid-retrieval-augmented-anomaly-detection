# Progress

## What Works

- Read the RAID paper and identified the central pipeline: frozen patch features, hierarchical retrieval, cost-volume construction, guided MoE filtering, and top-percent image scoring.
- Cloned the official RAID repository into `method/RAID`.
- Added an independent smoke benchmark, baseline, RAID reproduction, evaluator, scripts, and container metadata.

## Results Achieved

No scheduler results yet. The current turn submits the first GPU smoke job to produce `scoring/scores.json`.

## Deviations From Paper

- Real MVTec AD download is unresolved: a tested mydrive archive URL returned 404 on 2026-06-05. The first job therefore uses deterministic synthetic textured anomaly data.
- The runnable reproduction uses a compact frozen patch-token extractor for the smoke job while preserving RAID's retrieval and MoE computation. `scripts/download.sh` includes verified DINOv2-small URLs for future scale-up.
- Image scale, number of semantic prototypes, number of retrieved instances, and epochs are reduced to fit a first scheduler smoke run.

## What Remains

- Acquire a verified public MVTec or VisA dataset URL and run the method on a real benchmark category.
- Replace the compact feature extractor with local DINOv2-small weights for a closer reproduction.
- Expand from `method_runs` toward `core_claim` once the smoke job returns valid metrics.

## Issues

- The official RAID scripts hardcode device IDs and local dataset paths, so the environment uses a separate wrapper instead of running those scripts directly.
