# Targets

Optimize `mvtec_bottle_dinov2` first, then `mvtec_hazelnut_dinov2`.

Primary target:
- Improve `pixel_auroc` on the real MVTec bottle and hazelnut test splits.

Secondary targets:
- Improve `pixel_ap`, `pixel_f1max`, `image_auroc`, `image_ap`, and `image_f1max`.
- Maintain or reduce `retrieval_candidates_per_patch`.
- Do not increase `train_images`.

Every target listed here appears in both `scoring/reference.json` and the evaluator-generated `scoring/scores.json`.
