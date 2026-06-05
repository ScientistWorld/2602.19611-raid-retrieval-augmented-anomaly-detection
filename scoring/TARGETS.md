# Targets

Optimize `synthetic_texture_smoke`.

Primary target:
- Improve `pixel_auroc` on the synthetic texture anomaly test set.

Secondary targets:
- Improve `pixel_ap`, `pixel_f1max`, `image_auroc`, `image_ap`, and `image_f1max`.
- Maintain or reduce `retrieval_candidates_per_patch`.
- Do not increase `train_images`.

Every target listed here appears in both `scoring/reference.json` and the evaluator-generated `scoring/scores.json`.
