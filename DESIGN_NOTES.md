# Design notes (final)

- **Experiment:** one experiment, `mvtec_ad_multiclass`, macro-averaged over
  the 15 MVTec AD categories.
- **Slices:** the visible slice (`eval/train/gt`, 781 images) and the hidden
  slice (`eval/test/gt`, 944 images) are split by defect type within each
  category. They are built by independent copies of `build_gt.py`.
- **Evaluators:**
  - `eval/train/evaluate.py` and `eval/test/evaluate.py` are independent copies.
  - They read only `outputs/*/predictions.jsonl` and score maps at a fixed
    256x256.
  - AP and F1 are tie-aware; AUPRO is integrated up to 30% FPR.
  - A failed run gets 0 in every metric.
- **Weights:** pixel AP 1.0, pixel F1 0.6, AUPRO 0.6, pixel AUROC 0.5,
  image AUROC 0.25, image AP 0.1, image F1 0.1. The rationale is in
  `HARDENING.md` section 4.
- **Rules that the outputs cannot show** are listed in
  `scoring/CONSTRAINTS.md`.
