Train/test evaluation design pass, 2026-06-05.

Checked:
- `scripts/evaluate_train.sh` invokes `eval.train.evaluate` and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Both scripts enumerate prediction artifacts from `outputs/*/predictions.jsonl`; neither hardcodes a method default.
- Train/test evaluators read method prediction artifacts and metadata instead of regenerating the method inline.
- No train/test score stubs existed after the pass.
- `bash -n` passed for both train/test scripts.

Changed:
- Added `pixel_aupro` to both train and test evaluators. This scores per-region overlap under low false-positive rates, which makes coarse or smeared anomaly maps harder to game while keeping the same prediction-artifact interface.
- Added `pixel_aupro` to every experiment in `scoring/reference.json` with a positive coefficient.
- Added required `description` fields to all train/test-visible metric definitions in `scoring/reference.json`.
- Made the train and test evaluators filter MVTec records by the experiment category encoded in names such as `mvtec_bottle_dinov2` and `mvtec_hazelnut_dinov2`. This prevents silently scoring hazelnut data under a bottle experiment label, or the reverse.

Runtime concerns for the next runner:
- I did not run the evaluators or generate numbers in this design-only iteration. The next runner should verify that `pixel_aupro` produces finite values on both slices.
- The current resource constraints `retrieval_candidates_per_patch` and `train_images` still come from each method's `metadata.json` when available. This preserves the existing interface, but it remains self-reported and therefore weaker than artifact-derived constraints.
- The train/test split is still a deterministic stratified 50/50 split over the paper test records. It should catch sample-level overfit, and `pixel_aupro` adds localization triangulation, but the next design pass could consider a hidden defect-type or category-holdout split if more categories are available in tracked data.
