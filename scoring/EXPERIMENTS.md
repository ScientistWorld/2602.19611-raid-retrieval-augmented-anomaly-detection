# Experiments

## synthetic_texture_smoke

This experiment checks whether a method can localize and score localized defects on structured normal textures. It compares a flat nearest-neighbor retrieval baseline against the RAID reproduction under the same training images and output format. The efficiency constraint records how many candidate normal tokens each query patch searches.

## mvtec_bottle_dinov2

This experiment checks the same anomaly-localization goal on a real industrial category from MVTec AD using frozen DINOv2 image tokens. It is the primary path for restoring `core_claim` because it removes the synthetic-data and hand-built-feature substitutions from the smoke run.

## mvtec_hazelnut_dinov2

This experiment repeats the real-data evaluation on a second MVTec AD category with the same frozen DINOv2 tokenization, normal-only training setup, and output contract. It is intended to test whether improvements generalize beyond the bottle category.

`scoring/diagnostics.json` may also contain `raid_hierarchical`, an ablation that scores the constrained hierarchical retrieval map before the learned guided filter. It is diagnostic only and is not included in `scores.json` because the paper does not report a standalone reference row for this ablation.
