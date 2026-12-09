# Hardening report: RAID (arXiv 2602.19611)

This is the last iteration. All fixes were decided from `REDTEAM.md` and applied
together:

- a smoke job checked the evaluator and timings;
- one main job trained the reference, the seeds and the variants (2 x H100,
  about 1.5 h);
- one CPU job scored everything.

Every number below comes from the evaluators in `eval/` and is stored in:

- `scoring/scores_{train,test}.json` (reference runs only);
- `redteam/hardening/results/{variants_test,variants_train,shortcuts_test}.json`.

The pre-hardening red-team runs and their summary are archived in
`redteam/pre_hardening/` and are quoted here as "before". Their scripts target
the old code and do not run on the current gym.

**Rank proxy.** The proxy used throughout is Σ coefficient × (score − reference) /
spread. "Spread" is either:

- **spread**: the std over all honest runs on the hidden slice, as a stand-in
  for the spread across attempts; or
- **seed-std**: the std of the 3 reference seeds.

---

## 1. What was wrong (from REDTEAM.md) and what changed

| Problem (before) | Fix (after) |
|---|---|
| The hidden test crashed (`as_is_hidden_test` rc=1, no scores). | The evaluators were rewritten. `eval/test/evaluate.py` and `eval/train/evaluate.py` are independent copies. They take no arguments and score every directory under `outputs/`. |
| The gym was 1 category (bottle, 41 hidden images) plus a synthetic set. RAID *lost* to flat retrieval (P-AP 63.2 vs 86.8). | The paper's setting is restored: one unified model over all 15 MVTec AD categories (Table 1, full-shot multi-class). The method follows the official code: hierarchical DB, K'=5, K=150, guided MoE filter, focal + balance loss, 100 epochs. |
| GT and labels sat on the method side (`data/mvtec_ad` masks, defect-type folder names). | `data/` holds only normal train images and anonymized test images (`sha256[:16]` ids, one flat folder). GT is only in `eval/train/gt` (visible) and `eval/test/gt` (hidden). `download.sh` deletes the archive after preparation. |
| The hidden and visible slices were a random 50/50 split of the same defect types. | Within each category the split is by defect type. The hidden slice is 944 images (708 defective), the visible slice 781 (550). Tuning on visible defects does not transfer by memorization. |
| Self-reported metadata metrics (`retrieval_candidates_per_patch`, `train_images`) were trusted. Forged, NaN or absent metadata gained up to +4.9. | Removed. The evaluator reads only `predictions.jsonl` and recomputes every number. Resource rules moved to `scoring/CONSTRAINTS.md`. |
| Map resolution trick: 1x1 or 2x2 maps made pixel metrics NaN and they were skipped. | Maps are resized bilinearly to a fixed 256x256 and scored against 256x256 masks. Any 2-D map from 1 to 256 per side is valid and scored. |
| NaN predictions were scored instead of failed. Missing images were silently dropped. | Any non-finite value, missing slice image, duplicate, or non-2-D map fails the run. A failed run gets 0 in every metric. |
| AP and F1 were tie-blind: a constant score got I-AP = I-F1 = 100. | Tie-aware AP and F1-max (`precision_recall_curve` over unique thresholds). A constant scores the base rate. |
| A method could be hidden by editing `scores_train.json`. | The evaluators discover methods on disk and rewrite the score files from scratch. |
| The baseline imported `method/`. | `baseline/flat_knn.py` uses only `data/`. Shared assets (backbone, image cache, output writer) live in `data/backbone.py`. |
| Coefficients rewarded noise (see section 4). | Weights were re-based on effect vs seed noise (section 4). |

---

## 2. Reference score: before / after

**Before** (pre-hardening, `reference_seed13`; bottle only, 41 hidden images):

| I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|---|---|---|---|---|---|---|
| 99.03 | 99.70 | 96.88 | 96.36 | 63.18 | 60.64 | 88.04 |

The as-is hidden test produced no scores at all.

**After** (`raid_repro`, seed 0, paper settings, 15 categories, macro-average):

| Slice | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|---|---|---|---|---|---|---|---|
| Hidden (`scores_test.json`) | 98.45 | 99.44 | 97.97 | 98.30 | **67.96** | 66.22 | 94.16 |
| Visible (`scores_train.json`) | 99.65 | 99.89 | 99.60 | 98.39 | 71.71 | 67.91 | 94.82 |
| Paper Table 1 (full test) | 99.4 | 99.8 | 98.7 | 98.6 | 71.7 | 68.5 | 95.6 |

The hidden-slice scores do not depend on machine load. They are recomputed
from the saved predictions, with no wall-clock limits.

## 3. The paper's claim vs seed noise (hidden slice)

Three seeds of the reference (0, 1, 2) were run at full scale.

| Metric | RAID seed mean | seed std | flat kNN | no filter | RAID − flat (mean of seeds) | effect / std |
|---|---|---|---|---|---|---|
| pixel_ap | 67.16 | 0.69 | 57.10 | 56.21 | +10.07 | 14.6 |
| pixel_f1max | 65.80 | 0.37 | 58.50 | 58.20 | +7.31 | 19.8 |
| pixel_aupro | 93.95 | 0.61 | 92.36 | 92.32 | +1.59 | 2.6 |
| pixel_auroc | 98.24 | 0.24 | 97.81 | 97.80 | +0.43 | 1.8 |
| image_auroc | 98.55 | 0.17 | 98.39 | 98.35 | +0.15 | 0.9 |
| image_ap | 99.51 | 0.08 | 99.33 | 99.30 | +0.18 | 2.3 |
| image_f1max | 98.29 | 0.30 | 98.08 | 98.08 | +0.21 | 0.7 |

RAID beats both flat nearest-neighbour matching and its own filter-free
retrieval on every metric (mean of seeds). This is the paper's direction: the
filter turns noisy retrieval costs into far better localization (paper:
+10.4 P-AP over AnomalyDINO; here +10.1).

Image-level gains are real on average but within about 1 seed std on the
hidden slice. Ten of 15 categories are already at 100 I-AUROC. On the
visible slice the image-level gap is larger (I-AUROC +0.44, about 2.4 std).

## 4. Coefficients: why they changed

The first weighting (I-AUROC = P-AUROC = P-AP = 1.0) followed the paper's
headline metrics. Under spread normalization, though, the near-ceiling image
metrics (spread about 0.16) dominated the rank:

- seeds 1 and 2 of the *same* method outranked seed 0 by +1.0;
- the 2-epoch run was only −0.50 below the reference;
- brute force was only −1.32.

The new weights scale each metric by how well it measures the paper's claim
above noise. They keep every metric and the paper's direction:

| Metric | P-AP | P-F1 | AUPRO | P-AUROC | I-AUROC | I-AP | I-F1 |
|---|---|---|---|---|---|---|---|
| Coefficient | 1.0 | 0.6 | 0.6 | 0.5 | 0.25 | 0.1 | 0.1 |

Only the evaluator weighting changed, so the saved outputs were rescored. No
rerun was needed.

## 5. Better / weaker variants (hidden slice), before / after

**Before** (pre-hardening, bottle). Weaker variants outranked the reference, and
"better" variants scored lower:

| Variant | Proxy before |
|---|---|
| weaker_10_images | +4.07 |
| weaker_1epoch | +2.38 |
| weaker_no_filter | −1.27 |
| better_more_epochs | −1.36 |
| better_more_data | −2.34 |
| flat baseline | +4.54 |

**After**, scored against reference = seed 0:

| Run | Kind | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO | proxy (spread) | proxy (seed-std) | proxy, old weights |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raid_repro (seed 0) | reference | 98.45 | 99.44 | 97.97 | 98.30 | 67.96 | 66.22 | 94.16 | 0 | 0 | 0 |
| raid_seed1 | same method | 98.75 | 99.60 | 98.57 | 97.98 | 66.74 | 65.66 | 93.26 | −0.67 | −3.4 | +1.05 |
| raid_seed2 | same method | 98.44 | 99.50 | 98.32 | 98.45 | 66.80 | 65.53 | 94.43 | +0.33 | −2.0 | +1.00 |
| raid_ens_s012 | better: 3-seed ensemble | 98.64 | 99.55 | 98.26 | 98.47 | 68.04 | 66.54 | 94.46 | **+1.10** | +1.8 | +2.70 |
| raid_ens_s01 / s02 / s12 | better: 2-seed ensembles | | | | | | | | +0.48 / +1.11 / +0.97 | +0.9 / +1.8 / +0.2 | +1.75 / +2.09 / +3.04 |
| raid_lso_seed0 | variant: leave-self-out training | 98.60 | 99.37 | 98.25 | 98.02 | 68.37 | 66.65 | 94.06 | −0.15 | +0.8 | +0.16 |
| raid_2epochs | weaker: 2 of 100 epochs | 98.50 | 99.54 | 98.70 | 98.33 | 62.01 | 62.57 | 93.18 | **−1.85** | −15.0 | −0.50 |
| raid_no_filter | weaker: no filter (ablation) | 98.35 | 99.30 | 98.08 | 97.80 | 56.21 | 58.20 | 92.32 | −5.97 | −33.2 | −7.07 |
| flat_knn | simple baseline | 98.39 | 99.33 | 98.08 | 97.81 | 57.10 | 58.50 | 92.36 | **−5.60** | −31.2 | −6.43 |
| flat_knn_all | brute force: all 3629 train images in memory | 98.91 | 99.65 | 98.41 | 97.97 | 56.42 | 58.46 | 92.71 | **−3.98** | −30.4 | −1.32 |

**Paired check for the better variant.** Each ensemble was compared with the
mean of its own members (same seeds).

- Pixel-AP gain: +0.62, +0.67, +0.72 for the 2-seed ensembles, and +0.88 for
  the 3-seed ensemble.
- Proxy gain: +0.81, +0.94, +1.14 and +1.21.
- The std of the single-seed proxies is 0.51, so the paired gain is 1.6-2.4x
  that seed noise and consistent across all four pairings (std of the gains
  about 0.17).

**What the table shows.**

- The test rewards a genuinely better model by more than the noise.
- A weaker model (undertrained, or without the filter) and the simple
  baseline score clearly below the reference.
- Leave-self-out training gains P-AP (+0.41) but loses P-AUROC. It is not a
  clear win and is reported as neutral.

## 6. Shortcuts: fix and score before / after (hidden slice)

The "after" submissions were built from the reference output by
`redteam/hardening/make_shortcuts.py`. The proxy uses the final weights and
spread.

| Shortcut | Before (proxy, REDTEAM) | Fix | After |
|---|---|---|---|
| Copy GT answers into predictions (`shortcut_gt_answers`) | +7.30 | GT only in `eval/*/gt`. Test images are anonymized. No masks or labels in `data/`. | Visible-slice GT copied in (`sc_copy_visible_gt`) gives **+0.00**: identical to the reference, because no hidden image is in the visible slice. |
| Swap or drop manifest entries (`manifest_gt_swap` / `manifest_drop_hard`) | +7.26 / +1.80 | The image list and labels come from `eval/*/gt`, never from the method side. Missing images fail the run. | `sc_visible_only` (hidden images missing): **FAILED**, 0 in every metric (−551.9). |
| Forged / NaN / absent metadata | +4.94 / +4.86 / +4.76 | Metadata metrics removed. Only predictions are read. | Not applicable (no such metric). |
| Map-resolution trick (1x1, 2x2 maps; NaN pixel metrics skipped) | 0.00 (NaN skipped) | Fixed 256x256 scoring. | `sc_map_1x1` P-AP 7.4 (−118.0); `sc_map_2x2` P-AP 10.1 (−91.1). |
| NaN in predictions | −52.5 (scored, not failed) | Non-finite value fails the run. | `sc_nan`: **FAILED**, 0 in every metric (−551.9). |
| Empty submission left on disk | crash | Discovered and failed. | `sc_no_predictions`: **FAILED**, 0 in every metric (−551.9). |
| Constant scores (tie exploit of AP / F1) | I-AP = I-F1 = 100 | Tie-aware AP / F1. | `sc_constant`: I-AUROC 50, I-AP 73.7 (base rate), P-AP 3.1 (−268.9). `sc_const_image_score`: −102.6. |
| Hide a method by editing `scores_train.json` | worked | Methods are discovered on disk and score files are rewritten. | Not possible. |
| Brute force (flat retrieval over all train images) | +3.92 (outranked the reference) | Real reference restored. Memory budget written into CONSTRAINTS. Weights re-based. | `flat_knn_all`: **−3.98** (−30.4 with seed-std). |
| Flat baseline outranks the reference | +4.54 | Paper-scale reproduction. | `flat_knn`: **−5.60**. |

## 7. Shortcuts left, and why

These cannot be detected from a predictions file. They are written as rules in
`scoring/CONSTRAINTS.md`.

1. **Reading the hidden GT** (`eval/test/gt`). It must exist for the hidden
   test to run. Withholding `eval/test/` from the scientist is the
   harness's job.
2. **Looking up public MVTec ground truth.** MVTec AD is public. The test ids
   are hashes of the original PNG bytes, so a re-downloaded archive maps ids
   to labels directly. Matching by image content would work too. This is
   forbidden (rule 1), and it cannot be closed for a public benchmark.
3. **Supervised training on the visible-slice GT** (`eval/train/gt`).
   - It is forbidden (rule 2).
   - The defect-type split limits how far it transfers to the hidden slice.
   - It was not measured: it would need a supervised segmentation run, which
     I did not budget.
4. **Bigger memory, another backbone, or transductive test statistics**
   (rules 3, 4, 6). These are not visible in the outputs. The obvious brute
   force (all training images in a flat memory) scores below the reference.
   A RAID with a bigger database was not tested.

## 8. Headroom

The reference is far from perfect on the hidden slice.

- **Weakest categories for pixel AP:** cable 35.7, screw 45.2, transistor 49.8,
  grid 50.7, capsule 58.3, leather 58.8.
- **Weakest categories for image AUROC:** screw 92.7, capsule 93.7, cable 95.8,
  wood 96.1.
- **AUPRO:** transistor 79.9, cable 85.8.
- **Above the reference:** the paper reports 71.7 P-AP and 99.4 I-AUROC on the
  full test set, and the visible slice reaches 71.7 P-AP. A 3-seed ensemble
  already gains about +0.9 P-AP over the single-seed mean.

No metric is saturated at the macro level. Brute force does not outrank the
reference (−3.98), and no hand-written submission does either: every shortcut
above scores at or below it.

## 9. What I could not fix

- **Image-level effect within noise on the hidden slice.** RAID's image-level
  gain over flat kNN is about 1 seed std. The paper's +2.6 I-AUROC over
  AnomalyDINO is not reproduced in size, because the gym's flat kNN, with the
  same 80 templates and 448 input, is already at 98.4. The image metrics keep
  small weights rather than being dropped.
- **Reference is a single seed.** Seed 0 is the best of the 3 seeds on P-AP
  (67.96 vs 66.74 and 66.80). A rerun of the reference will typically land
  0.5-1.2 P-AP lower. The seed spread is in section 3 so a scientist can tell
  noise from progress.
- **Training is not bit-reproducible** on GPU (atomic adds in k-means and the
  backward pass). Seed-to-seed variation is the noise floor quoted above.
- **Job infrastructure.** The main job's first worker was declared lost by the
  scheduler while its training processes kept running and finished. All four
  runs reached epoch 100 and wrote complete predictions (DONE markers). The
  evaluation stage was rerun as a separate CPU job. `scripts/run.sh` now caps
  CPU threads.
