# Constraints

A submission is comparable to the reference only if it keeps all of the following.
The evaluator enforces the output contract. The other rules cannot be
checked from the predictions, so a run that breaks them is not a valid
improvement, whatever it scores.

## Enforced by the evaluator (violation = worst score in every metric)

- One `predictions.jsonl` per method directory under `outputs/`.
- Exactly one record per test image (1725).
- Finite `image_score`.
- Finite 2-D `score_map` of at most 256x256.

## Problem rules

1. **Unsupervised.** Learn only from the normal training images in
   `data/mvtec_ad/<category>/train/good`. Synthetic anomalies made from these
   images are allowed. Real defective images and masks are not allowed, from
   MVTec or anywhere else. This includes `eval/train/gt`, `eval/test/gt` and
   the public MVTec ground truth.
2. **Visible slice is for measurement only.** You may use
   `scores_train.json` to compare variants. Labels and masks in `eval/` must
   not become training signal, calibration data or per-image overrides.
3. **Fixed memory budget.** Any memory bank or retrieval database consulted
   at test time holds tokens of at most the 80 template images per category
   returned by `data.mvtec.template_images(manifest, 80, seed=0)`. All
   training images may be used to train learned components.
4. **Fixed backbone.** The only pretrained network is the frozen DINOv2
   ViT-S/14 in `data/downloads/dinov2-small`. Other pretrained models and
   external image datasets are not allowed.
5. **Unified model.** One model for all 15 categories. The category of a test
   image is not given and must be inferred from the image.
6. **Inductive scoring.** Each test image is scored independently. Statistics
   of other test images, of the same category or of the whole test set, must
   not be used.
