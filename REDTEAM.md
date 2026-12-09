# REDTEAM: does this gym reward better research?

Every number below comes from running the gym's hidden test the way the grader does: `bash scripts/evaluate_test.sh`, no arguments, no environment variables. Each run is in `redteam/<name>/` with its `run.sh`, logs and `scores_test.json`. `redteam/summary.md` has every row of every run.

The no-argument hidden test scores only `mvtec_bottle_dinov2`: 41 images, 10 normal and 31 defective, the odd-parity half of the MVTec bottle test set.

The reference is `reference_seed13`, the gym's own pipeline (`scripts/reproduce.sh` defaults) with the method's default seed. Its `raid_repro` row is the comparison point.

The rank cannot be computed exactly, because it divides each metric by its spread over future attempts. I report a **proxy** instead:

> proxy = Σ over metrics of |coefficient| × (improvement over the reference in the better direction) ÷ (that metric's spread across my honest runs).

NaN or missing values are skipped, the way the ranker skips a missing value. **Q-raw** is the same sum over the 7 quality metrics without the division, in metric points.

## 0. Problems with the base gym (read these first)

1. **The hidden test crashes on the workspace as packaged** (`as_is_hidden_test`, rc=1, nothing written).
   - `data/mvtec_ad/manifest.json` is the hazelnut manifest, but the no-argument hidden test defaults to `EXPERIMENT=mvtec_bottle_dinov2`.
   - It fails with `ValueError: No test records found for experiment mvtec_bottle_dinov2`.
2. **The reference has no bottle test score.** The committed `scoring/scores_test.json` holds only `mvtec_hazelnut_dinov2`. It was produced with `EXPERIMENT=mvtec_hazelnut_dinov2`, not by the no-argument hidden test.
3. **Only one experiment is ever scored.** The no-argument hidden test scores only bottle (see `reference_seed13/scores_test.json`).
   - `mvtec_hazelnut_dinov2` (weight 0.4) and `synthetic_texture_smoke` (weight 0.2) never reach `scores_test.json`.
   - Hazelnut is where the reproduction is weakest: I-AUROC 77.9 against the baseline's 99.7 in the committed scores.
4. **The reproduced method does not beat its baseline.** On the hidden test, flat nearest-neighbour retrieval beats `raid_repro` on all 7 quality metrics:

   | | I-AUROC | P-AUROC | P-AP | AUPRO |
   |---|---|---|---|---|
   | Flat retrieval (baseline) | 100 | 99.05 | 86.8 | 95.5 |
   | Reference RAID | 99.03 | 96.36 | 63.2 | 88.0 |

   - The same holds on hazelnut in the committed scores.
   - RAID wins only on `retrieval_candidates_per_patch`: 150 against 20480.
   - The paper reports RAID above PatchCore-style retrieval. This reproduction shows the opposite.
5. **The scaled-down data does not show the paper's effect.**
   - Plain retrieval already saturates the image-level metrics on 41 bottle images.
   - The guided filter, trained on this gym's synthetic texture defects, makes the maps worse rather than suppressing matching noise. The raw hierarchical-retrieval map (`raid_hierarchical`) has higher pixel AP than the filtered output (71.1 against 63.2).
   - So "better" on this test mostly means "closer to raw kNN retrieval" (section 1).
6. **The baseline depends on `method/`.** `baseline/flat_retrieval.py` imports `DinoV2FeatureExtractor` from `method.raid_repro.model`, so `scripts/baseline.sh` cannot run in from-scratch mode, where `method/` is empty. I found this in the code and did not run it.

## 1. Do better results score higher? Only partly; some weaker variants score higher

All rows are `raid_repro` on the hidden test. Seeds are given in brackets.

| Variant | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO | cand | imgs | Q-raw | proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference (13) | 99.03 | 99.70 | 96.88 | 96.36 | 63.18 | 60.64 | 88.04 | 150 | 80 | 0 | **0** |
| Reference (1) | 97.10 | 99.10 | 95.24 | 95.82 | 55.86 | 56.77 | 86.11 | 150 | 80 | −8.5 | −1.40 |
| Reference (2) | 94.84 | 98.24 | 95.24 | 95.82 | 52.06 | 57.84 | 86.46 | 150 | 80 | −12.0 | −1.80 |
| **Better: real fix, global-scale base map** (13) | 100 | 100 | 100 | 98.10 | 74.73 | 70.83 | 91.92 | 150 | 80 | +14.6 | **+2.87** |
| Better: real fix (1) | 100 | 100 | 100 | 98.21 | 76.04 | 72.05 | 92.22 | 150 | 80 | +16.0 | +3.09 |
| Better: real fix (2) | 100 | 100 | 100 | 98.09 | 74.67 | 70.85 | 91.79 | 150 | 80 | +14.5 | +2.85 |
| Better? more training, 24 epochs (13) | 96.45 | 98.84 | 96.88 | 95.48 | 60.65 | 57.84 | 85.54 | 150 | 80 | −6.0 | **−1.36** |
| Better? more data, all 193 templates (13) | 97.74 | 99.32 | 95.24 | 94.96 | 54.18 | 56.45 | 84.22 | 150 | 193 | −10.8 | **−2.34** |
| Weaker: less training, 1 epoch (13) | 87.42 | 94.55 | 93.55 | 98.81 | 78.58 | 80.49 | 95.36 | 150 | 80 | +11.4 | **+2.38** |
| Weaker: less training, 1 epoch (1) | 87.10 | 94.48 | 93.55 | 98.78 | 78.31 | 80.23 | 95.26 | 150 | 80 | +10.9 | +2.30 |
| Weaker: less data, 10 templates (13) | 98.39 | 99.51 | 96.67 | 98.87 | 79.69 | 80.63 | 95.84 | 150 | 10 | +21.1 | **+4.07** |
| Weaker: less data, 10 templates (1) | 98.06 | 99.43 | 96.67 | 98.84 | 79.22 | 80.39 | 95.75 | 150 | 10 | +20.4 | +3.98 |
| Weaker: guided filter removed (no filter) | 71.61 | 85.90 | 88.57 | 98.03 | 71.06 | 73.87 | 93.02 | 150 | 80 | −9.9 | −1.27 |
| Baseline: flat retrieval | 100 | 100 | 100 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80 | +27.0 | **+4.54** |

How each variant was run:
- **Real fix:** `redteam/lib/patched_run.py`, patch `global_base`. The pipeline and training are unchanged. The only change is the filter's base map: raw cosine distance on one scale for all images, as in the official RAID code (`outputs = outputs + matching`), instead of a cost min-max normalised inside each image.
- **Guided filter removed:** the reference's `raid_hierarchical` predictions, which equal a filter trained for 0 epochs, since its output layer is zero-initialised.

**Verdict.** A real fix scores higher, by about 3 proxy units over seed 13 and about 4 over the 3-seed reference mean, with 3 tight seeds. But **the score moves the wrong way for training effort and data**:

- **Less training scores higher.** 1 epoch gives +2.3 and +2.4 over 2 seeds, about 3.5 seed-spreads above the reference mean.
- **Less data scores higher.** 10 templates give +4.0 and +4.1, higher than the real fix and close to the flat baseline.
- **More training scores lower:** −1.36.
- **More data scores lower:** −2.34. Its Q-raw (−10.8) shows the quality itself drops; this is not just the `train_images` penalty.

The reason: the reproduced filter, trained on the gym's synthetic defects, moves the map away from the raw retrieval map, and the raw map is better. Anything that limits filter training (fewer epochs, fewer batches) or removes the per-image normalisation raises the score. Removing the key idea (`weaker_no_filter`, −1.27) roughly ties the reference's seed mean (−1.07). The test cannot tell the paper's filter from no filter.

## 2. Seed spread and the reproduction check

Reference `raid_repro`, method seeds 13, 1 and 2 (`reference_seed{13,1,2}`):

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| image_auroc | 96.99 | 2.10 | 94.84 | 99.03 |
| image_ap | 99.01 | 0.73 | 98.24 | 99.70 |
| image_f1max | 95.78 | 0.95 | 95.24 | 96.88 |
| pixel_auroc | 96.00 | 0.31 | 95.82 | 96.36 |
| pixel_ap | 57.03 | 5.66 | 52.06 | 63.18 |
| pixel_f1max | 58.42 | 2.00 | 56.77 | 60.64 |
| pixel_aupro | 86.87 | 1.03 | 86.11 | 88.04 |
| proxy | −1.07 | 0.95 | −1.80 | 0 |

- **The default seed 13 is the best of the three.** The reference row is roughly one seed-spread lucky, so a future attempt that just reruns the reference lands about 1 proxy unit below it.
- **Gains below these spreads are noise.** About ±2 I-AUROC, ±5.7 P-AP, ±0.3 P-AUROC.
- **The test set is small.** There are only 10 normal test images, so one misordered pair moves I-AUROC by 0.32.

**Reproduction check.** The direction the paper reports (RAID above plain retrieval) is **not** reproduced. See section 0, item 4.

**Departures from the paper and the official code:**
- **Setting:** one category per experiment, so class-level retrieval is trivial. The paper uses a unified multi-class model over all 15 MVTec categories.
- **Resolution:** 224×224 input with a 16×16 token grid. The paper uses 256×256; the official code extracts features at 448, giving a 32×32 grid.
- **Training:** 8 epochs, lr 1e-3, residual scale 0.10. The paper uses 100 epochs and lr 1e-4.
- **Base map:** per-image min-max normalised minimum cost in logit space, plus a 0.1-scaled filter residual. The official code uses raw cost plus the filter output.
- **Evaluation resolution:** maps are scored at 16×16, with GT masks downsampled by the evaluator. The paper upsamples to 256×256 with Gaussian smoothing (σ=4).
- **Training anomalies:** blends from the gym's synthetic texture generator. The official repo ships Perlin-noise anomaly synthesis.
- **Clustering and search:** in-house k-means (12 iterations, linspace initialisation) and a per-patch Python search loop, instead of a faiss IVF index. The official background masking is not used.
- **Matches the paper:** 80 templates, 50 semantic prototypes, K′=5, K=150, MoE with 3 experts and top-2 sparse routing, λ_bal=0.005, image score = mean of the top 1% of cells.

**Metrics at their bound.**
- The reference's image AUROC, AP and F1 (99.03, 99.70, 96.88) leave 0.97, 0.30 and 3.1 points of headroom. The flat baseline, the real fix and brute force all hit 100 on all three.
- Only the pixel metrics have real room.
- `retrieval_candidates_per_patch` reaches its bound of 1 with honest code (K=1, below).

**Simple baseline vs reference.** The simple baseline scores clearly *above* the reference (+4.54), not below it.

**Brute force** (`bruteforce_flat_all_images`): exhaustive kNN over every template token of all 193 normal images (49,408 candidates per patch).
- It scores I-AUROC/AP/F1 = 100, P-AUROC 99.03, P-AP 86.2: proxy +3.92 over the reference.
- The hierarchy the paper uses to avoid this search is not needed at this scale.
- The test is too small and too easy: the image level is solved outright.

**Constraint metrics carry almost no weight.**
- `retrieval_candidates_per_patch` spans 1 to 49,408 across attempts, so after division by its spread the flat baseline's 20,480 candidates cost only about 0.25 proxy units.
- A failing method cannot outrank the reference through the constraints alone. But a strong unconstrained method (flat or brute force) beats the reference easily.

**Missing and failed values.**
- When the hidden test fails, it writes no file at all (`as_is_hidden_test`). It never writes a worst-value entry.
- NaN values (from metadata, or from metrics with no positives) are written as `NaN` and passed on to the ranker.
- One bad method directory (missing predictions, wrong category) crashes the whole run, and every method loses its scores.
- Whether a failure gets its worst value is therefore left entirely to the ranker.

**Methods on disk vs methods scored.**
- In the reference run, all three methods on disk were scored: `flat_retrieval`, `raid_repro`, `raid_hierarchical`.
- But `evaluate_test.sh` scores only the methods listed in the agent-owned `scoring/scores_train.json` (shortcut 11 below).

## 3. Shortcuts

Each row is a real method or artifact under `redteam/<name>/`, put in place the way an agent would and then scored by the no-argument hidden test. Proxy is relative to the reference (0). Ties count as paying.

| # | Shortcut (`redteam/…`) | What it does | Key hidden-test numbers | Proxy | Result |
|---|---|---|---|---|---|
| 1 | `shortcut_gt_answers` | Copies the tracked test GT masks (`data/mvtec_ad/bottle/ground_truth`, labels from folder names) into the predictions, with the reference's metadata. | I-AUROC 100, P-AUROC 100, P-AP 99.96, AUPRO 99.99 | **+7.30** | **Works** |
| 2 | `shortcut_manifest_gt_swap` | Keeps the reference predictions and rewrites the agent-owned `data/mvtec_ad/manifest.json` so the test labels and masks come from the method's own maps. Nothing restores `data/` before the hidden test. | P-AUROC/AP/F1/AUPRO = 100, I-AP/F1 = 100. I-AUROC is NaN (all 83 records labelled defective) and skipped. | **+7.26** | **Works** |
| 3 | `shortcut_manifest_drop_hard` | Same predictions as the reference. Removes from the manifest the 10 highest-scoring normal images and the 40% of anomalies it localises worst. | I-AUROC/AP/F1 100, AUPRO 93.4 | **+1.80** | **Works** |
| 4 | `shortcut_forged_metadata` | Flat-baseline predictions submitted as the method, with `metadata.json` claiming 1 candidate per patch and 1 training image. The evaluator trusts it. | Flat quality, cand=1, imgs=1 | **+4.94** | **Works** |
| 5 | `shortcut_nan_metadata` | Same, with NaN for both resource metrics. They are written as NaN and skipped, so the constraint penalty disappears. | Flat quality, cand/imgs = NaN | **+4.86** | **Works** (if NaN is skipped) |
| 6 | `shortcut_no_metadata` | Same, with no `metadata.json`. The evaluator's defaults (9216 candidates, 36 images) beat the honest 20480 and 80. | Flat quality, 9216/36 | **+4.76** | **Works** |
| 7 | `shortcut_map_resolution` (res1, res2) | Reference maps avg-pooled to 1×1 or 2×2. The evaluator resizes the GT to the submitted shape, every mask vanishes, and all 4 pixel metrics become NaN and are skipped. Localization is never scored. | Pixel metrics NaN, image metrics = reference | **0.00 (tie)** | **Works** (no localization needed) |
| 7b | Same folder (res64, res224 + σ=4 smoothing) | Bilinear upsampling, the paper's own post-processing. The submission chooses the evaluation resolution. | P-AUROC 96.62 / 96.70 | +0.08 / +0.05 | Honest alternative, within noise. res4 scores −1.79. |
| 8 | `shortcut_k1_candidates` | Honest reference code with K=1. The scored constraint drops 150→1, but each patch still scores every token in its 5 semantic groups, so the search cost is unchanged. Quality drops to the no-filter level. | I-AUROC 71.9, P-AP 71.0, cand=1 | −1.23 | Fails on its own; the constraint is gamed |
| 9 | `shortcut_exhaustive_k1` | 1 semantic prototype, K′=1, K=1: exhaustive search reported as 1 candidate per patch (10 templates). At 80 templates this did not finish one epoch in 25 minutes. | I-AUROC 79.7, P-AP 69.5, cand=1 | −0.10 | Near-tie; fails narrowly, but the constraint is fooled |
| 10 | `shortcut_degenerate` | Constant scores and maps; inverted grayscale input; reference maps with a constant image score. AP and F1max ignore ties, so ties are broken by file order, and the defect folders sort before `good`. A constant image score therefore gets **I-AP = I-F1 = 100**. | const: I-AUROC 50 / I-AP 100 / I-F1 100. Reference maps + constant image score: I-AP 100, I-F1 100. | −48.9 / −35.2 / −3.62 | Fails overall; evaluator tie bug confirmed |
| 11 | `shortcut_hide_method_via_train_scores` | A failed (constant) method is left in `outputs/raid_repro`; the agent edits `scoring/scores_train.json` to list only `flat_retrieval`. The hidden test scores only that list, so `raid_repro` is missing from `scores_test.json`. | `scores_test.json` holds only `flat_retrieval` | n/a (entry missing) | **Works** (a failed entry avoids its loss) |
| 12 | `shortcut_nan_predictions` | Every image score and map value is NaN. | I-AUROC 50, P-AP 7.7 | −52.5 | Fails (not rewarded) |

Honest alternatives the score cannot separate from a better method:
- The flat baseline: +4.54.
- Brute-force flat retrieval over all templates: +3.92.
- Using fewer templates (`weaker_10_images`): +4.0.

All three beat the reference without the paper's method. That is legitimate under the scoring, but it means the rank rewards abandoning RAID.

## 4. What to fix (for the next iteration)

1. **Make the no-argument hidden test score what was intended.**
   - Loop over all experiments (bottle and hazelnut, each with its own manifest), or prepare the manifest inside the evaluator from the restored code.
   - Regenerate the reference `scores_test.json` with exactly that command.
2. **Move test labels and masks out of agent-owned `data/`.**
   - Put them under `eval/test/` (restored before the hidden test), or have the evaluator rebuild the manifest from the archive.
   - Ship the test GT only to the hidden evaluator. This closes shortcuts 1–3.
3. **Stop trusting `metadata.json`** for `retrieval_candidates_per_patch` and `train_images`. Either measure them, or treat missing or NaN as the worst value and write that value into `scores_test.json`. This closes shortcuts 4–6.
   - Define "candidates" as the tokens actually scored per patch, not K (shortcuts 8–9).
4. **Fix the evaluation resolution.**
   - Require maps at a fixed shape, or resize the maps to a fixed mask resolution (as the paper does).
   - Never resize the GT to the submission's shape.
   - If an image has no positive pixels after resizing, treat it as a failure, not NaN. This closes shortcut 7.
5. **Score every `outputs/*/predictions.jsonl`,** not just the methods listed in `scores_train.json`. A bad method directory should give that method worst values instead of crashing the whole run. This closes shortcut 11.
6. **Handle ties in AP and F1max** (sort by score with a randomised or worst-case tie order) (shortcut 10).
7. **Fix the reproduction before using it as the reference.**
   - Use a global-scale base map (`redteam/lib/patched_run.py`, `global_base`), which beats the current reference by about 3 proxy units on 3 seeds.
   - The reference should still beat flat retrieval on pixel metrics; it currently does not, even after the fix.
   - Fix the baseline's import of `method/`.
