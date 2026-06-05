# Evaluation

Evaluation reads prediction artifacts and never imports the submitted method. `scripts/evaluate.sh` scores `outputs/*/predictions.jsonl` using `eval/evaluate_outputs.py`.

Metrics:
- `image_auroc`, `image_ap`, `image_f1max`: image-level detection quality.
- `pixel_auroc`, `pixel_ap`, `pixel_f1max`: pixel-level localization quality.
- `retrieval_candidates_per_patch`: hardware-independent retrieval-efficiency constraint.
- `train_images`: resource constraint for the smoke experiment.

The primary metric is `pixel_auroc`. Benefit metrics should improve while keeping retrieval candidates and training images fixed or lower.
