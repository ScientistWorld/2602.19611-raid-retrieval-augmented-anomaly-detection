# Progress

## Current status (final hardening iteration)

The gym reproduces RAID (arXiv 2602.19611) in the paper's own setting:

- full-shot, unified multi-class anomaly detection over all 15 MVTec AD
  categories;
- frozen DINOv2 ViT-S/14 features;
- the paper's training and inference settings (80 templates per class,
  50 semantic prototypes, K'=5, K=150, guided MoE filter with 3+3 experts,
  focal + 0.005 balance loss, Adam 1e-4, 100 epochs).

Earlier iterations (bottle and hazelnut only, a synthetic smoke set,
self-reported resource metrics) were replaced. See `HARDENING.md` for what
changed and why.

## Results (hidden slice, `scoring/scores_test.json`)

| Method | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|---|---|---|---|---|---|---|---|
| raid_repro (reference, seed 0) | 98.45 | 99.44 | 97.97 | 98.30 | 67.96 | 66.22 | 94.16 |
| raid_no_filter (retrieval only) | 98.35 | 99.30 | 98.08 | 97.80 | 56.21 | 58.20 | 92.32 |
| flat_knn (baseline) | 98.39 | 99.33 | 98.08 | 97.81 | 57.10 | 58.50 | 92.36 |

- **Visible slice:** RAID scores 99.65 I-AUROC, 98.39 P-AUROC and 71.71 P-AP
  (paper full test: 99.4 / 98.6 / 71.7).
- **Seed noise:** across 3 seeds the P-AP std is 0.69, against a RAID
  advantage of +10.1 P-AP over flat kNN.
- **Variants:** brute force, weaker variants, better variants and shortcuts
  are in `HARDENING.md`.

## Not reproduced

- Few-shot settings.
- VisA, MPDD and the multi-dataset (36-category) setting.
- The full Table 6 / Table 7 ablation grid. Only ID0 (no filter) vs ID7 (full)
  was run.
