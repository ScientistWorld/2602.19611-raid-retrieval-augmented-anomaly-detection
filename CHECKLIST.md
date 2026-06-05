# Checklist

- [x] Read paper summary and identify method.
- [x] Clone official code.
- [x] Implement method wrapper with hierarchical retrieval and guided MoE filter.
- [x] Implement baseline.
- [x] Implement independent evaluator.
- [x] Add container and setup scripts.
- [x] Add scoring reference and target docs.
- [x] Run scheduler smoke job.
- [x] Run corrected RAID filter smoke job.
- [x] Run deterministic-feature RAID smoke job.
- [x] Run larger-K RAID smoke job with sparse-mask loss.
- [x] Run self-supervised synthetic training smoke job.
- [x] Run paper-default K=150 longer smoke job.
- [x] Run real MVTec bottle + DINOv2 core-claim job.
- [x] Analyze scores and update milestone to `core_claim`.
- [x] Run expanded MVTec bottle + DINOv2 job with paper-like K=150 settings.
- [x] Run stabilized expanded MVTec bottle + DINOv2 job with conservative guided-filter residual.
- [ ] Run expanded MVTec bottle diagnostic with raw hierarchical-retrieval ablation.
