# Checklist (final)

- [x] Paper's setting restored: unified 15-category MVTec AD, DINOv2-S, paper hyperparameters, 100 epochs.
- [x] Hierarchical DB + retrieval + guided MoE filter following the official code (`method/raid_repro`).
- [x] Flat kNN baseline independent of `method/` (`baseline/flat_knn.py`).
- [x] GT only in `eval/{train,test}/gt`; test images anonymized; split by defect type.
- [x] Evaluators recompute everything from predictions; failure -> 0 in every metric.
- [x] 3 reference seeds, better/weaker variants, brute force and shortcuts run through the hidden test (`HARDENING.md`).
- [x] `scores_{train,test}.json` regenerated from reference runs only; `validate.py --post-design` passes.
- [ ] Not done: few-shot, VisA/MPDD, multi-dataset, full Table 6/7 ablation grid.
